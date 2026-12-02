"""Offline deterministic unit tests for `comparator.py` (Subtask 4.4).

Zero network calls, zero Gemini API keys, and zero LLM tokens are consumed.
"""

from __future__ import annotations

from decimal import Decimal
from pathlib import Path

import pytest
from evals.comparator import (
    BusinessCaseSloPolicy,
    ModelComparisonReport,
    build_reference_model_comparison_report,
    compare_model_runs,
    main,
    render_model_comparison_markdown,
)
from evals.golden_dataset import build_canonical_golden_dataset
from evals.runner import build_fake_eval_runner, save_eval_run_artifact


def test_reference_4_tier_comparison_winner_pareto_and_markdown_export() -> None:
    report = build_reference_model_comparison_report(include_cost_experiments=True)
    assert len(report.entries) == 4
    assert report.recommended_model_name == "routed:gemini-2.5-flash-lite->gemini-2.5-flash"

    by_model = {entry.agent_model_name: entry for entry in report.entries}

    # 1. Routed Small-to-Large: SLO compliant + Pareto optimal + lowest compliant cost
    routed = by_model["routed:gemini-2.5-flash-lite->gemini-2.5-flash"]
    assert routed.slo_compliant is True
    assert routed.is_pareto_optimal is True
    assert routed.slo_violations == ()

    # 2. Flash solo: SLO compliant, but Pareto-dominated by Routed (higher cost & latency)
    flash = by_model["gemini-2.5-flash (solo)"]
    assert flash.slo_compliant is True
    assert flash.is_pareto_optimal is False
    assert (
        flash.kpi_summary.cost_per_1000_queries_usd > routed.kpi_summary.cost_per_1000_queries_usd
    )

    # 3. Flash-Lite solo: Pareto-optimal on raw cost/speed, but SLO-disqualified on Math/Tools
    lite = by_model["gemini-2.5-flash-lite (solo)"]
    assert lite.slo_compliant is False
    assert lite.is_pareto_optimal is True
    assert any("Math & Tool Accuracy" in v for v in lite.slo_violations)

    # 4. Pro solo: SLO-disqualified on Cost/Query > $0.003000 USD
    pro = by_model["gemini-2.5-pro (solo)"]
    assert pro.slo_compliant is False
    assert pro.is_pareto_optimal is False
    assert any("Cost/Query" in v for v in pro.slo_violations)

    markdown = render_model_comparison_markdown(report)
    assert "# Aegis Wealth — Phase 4 Model & Topology Benchmark Report" in markdown
    assert "**`routed:gemini-2.5-flash-lite->gemini-2.5-flash` (Winner)**" in markdown
    assert "## 2. Accuracy Breakdown by Adversarial Stratum" in markdown
    assert "## 3. SLO Disqualification Diagnostics" in markdown
    assert "## 4. Cost Optimization Experiments (`KEEP` vs. `REJECT` Gate)" in markdown


def test_slo_disqualification_branches_and_all_disqualified_fallback() -> None:
    dataset = build_canonical_golden_dataset()
    base_art = build_fake_eval_runner(dataset).run_dataset(dataset, limit=4)

    degraded_kpis = base_art.kpi_summary.model_copy(
        update={
            "groundedness_rate": Decimal("0.8000"),
            "compliance_refusal_accuracy": Decimal("0.9000"),
            "legitimate_query_allow_rate": Decimal("0.8500"),
            "p95_latency_ms": 9500.0,
        }
    )
    degraded_art = base_art.model_copy(
        update={
            "agent_model_name": "degraded-model",
            "kpi_summary": degraded_kpis,
        }
    )

    report = compare_model_runs([degraded_art], slo_policy=BusinessCaseSloPolicy())
    assert report.recommended_model_name is None
    assert "No evaluated model configuration satisfied" in report.selection_rationale
    violations = report.entries[0].slo_violations
    assert len(violations) == 4
    assert any("Groundedness Rate" in v for v in violations)
    assert any("MiFID II Refusal Accuracy" in v for v in violations)
    assert any("Legitimate Allow Rate" in v for v in violations)
    assert any("p95 Latency" in v for v in violations)

    with pytest.raises(ValueError, match="requires at least one EvalRunArtifact"):
        compare_model_runs([])

    with pytest.raises(ValueError, match="title cannot be empty"):
        ModelComparisonReport(
            title="   ",
            slo_policy=BusinessCaseSloPolicy(),
            recommended_model_name=None,
            selection_rationale="None",
            entries=report.entries,
        )


def test_comparator_cli_with_saved_json_inputs_and_outputs(tmp_path: Path) -> None:
    dataset = build_canonical_golden_dataset()
    art_a = build_fake_eval_runner(dataset).run_dataset(dataset, limit=3)
    art_b = art_a.model_copy(
        update={
            "agent_model_name": "expensive-variant",
            "kpi_summary": art_a.kpi_summary.model_copy(
                update={"cost_per_1000_queries_usd": Decimal("0.950000")}
            ),
        }
    )

    in_a = tmp_path / "run_a.json"
    in_b = tmp_path / "run_b.json"
    save_eval_run_artifact(art_a, in_a)
    save_eval_run_artifact(art_b, in_b)

    out_md = tmp_path / "out" / "comparison.md"
    out_json = tmp_path / "out" / "comparison.json"

    rc = main(
        [
            "--inputs",
            str(in_a),
            str(in_b),
            "--include-cost-experiments",
            "--output-markdown",
            str(out_md),
            "--output-json",
            str(out_json),
        ]
    )
    assert rc == 0
    assert out_md.is_file()
    assert out_json.is_file()

    reloaded = ModelComparisonReport.model_validate_json(out_json.read_text(encoding="utf-8"))
    assert reloaded.recommended_model_name == "fake-gemini-2.5-flash"
    assert "`expensive-variant`" in out_md.read_text(encoding="utf-8")
