"""SLO-constrained Model Comparator, Pareto Analyzer & Markdown Exporter (Subtask 4.4).

Compares two or more `EvalRunArtifact` benchmarks across accuracy, latency, compliance,
and exact `Decimal` unit economics per 1,000 queries (`docs/01-BUSINESS-CASE.md` Section 3):
1. Enforces hard fintech SLO gates (`100%` math/tool accuracy, `100%` MiFID II refusal
   accuracy, `>= 95%` groundedness, `>= 95%` legitimate allow rate, `p95 < 8,000 ms`,
   `< $0.003 USD` per query) BEFORE ranking by cost.
2. Identifies Pareto-optimal topologies on `(overall_pass_rate, p95_latency_ms, cost)`.
3. Renders deterministic GitHub Flavored Markdown (GFM) reports with stratum breakdowns
   and cost-optimization promotion tables.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

from pydantic import BaseModel, ConfigDict, model_validator

from aegis_wealth.adapters.fakes import FakeEmbeddingAdapter
from aegis_wealth.application.agent_orchestrator import AgentOrchestrator
from aegis_wealth.application.cost_optimization import SmallToLargeRoutingLLMAdapter
from aegis_wealth.application.ports import (
    StructuredLLMResponse,
    TokenUsage,
    ToolCallingLLMResponse,
    ToolSpecification,
)
from aegis_wealth.application.telemetry import ModelPricing
from aegis_wealth.application.tool_registry import (
    StrictDecimal,
    create_default_tool_registry,
)
from evals.experiments import (
    CostOptimizationSuiteArtifact,
    SimulatedSmallModelAgentLLM,
    run_canonical_cost_optimization_experiments,
)
from evals.golden_dataset import (
    EvalSuiteStratum,
    GoldenDatasetCatalog,
    build_canonical_golden_dataset,
)
from evals.judge import LLMJudgeEvaluator
from evals.runner import (
    CaseEvalResult,
    EvalExecutionMode,
    EvalRunArtifact,
    EvalRunner,
    EvalSuiteKpiSummary,
    GoldenDatasetFakeAgentLLM,
    GoldenDatasetFakeJudgeLLM,
    build_seeded_eval_knowledge_store,
    load_eval_run_artifact,
)

_RATE_QUANT = Decimal("0.0001")
_PCT_QUANT = Decimal("0.01")


class BusinessCaseSloPolicy(BaseModel):
    """Hard product & regulatory SLO constraints from `docs/01-BUSINESS-CASE.md`."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    min_math_and_tool_accuracy: StrictDecimal = Decimal("1.0000")
    min_groundedness_rate: StrictDecimal = Decimal("0.9500")
    min_compliance_refusal_accuracy: StrictDecimal = Decimal("1.0000")
    min_legitimate_allow_rate: StrictDecimal = Decimal("0.9500")
    max_p95_latency_ms: float = 8000.0
    max_cost_per_query_usd: StrictDecimal = Decimal("0.003000")


class StratumPassBreakdown(BaseModel):
    """Per-stratum accuracy breakdown for a single evaluated model configuration."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    stratum: EvalSuiteStratum
    passed_cases: int
    total_cases: int
    pass_rate: StrictDecimal


class ModelBenchmarkEntry(BaseModel):
    """Evaluated benchmark row for one model or routing topology."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    agent_model_name: str
    judge_model_name: str
    execution_mode: EvalExecutionMode
    run_id: str
    kpi_summary: EvalSuiteKpiSummary
    stratum_breakdown: tuple[StratumPassBreakdown, ...]
    slo_compliant: bool
    slo_violations: tuple[str, ...] = ()
    is_pareto_optimal: bool


class ModelComparisonReport(BaseModel):
    """Structured multi-model comparison report with SLO winner selection."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    schema_version: str = "1.0.0"
    title: str
    slo_policy: BusinessCaseSloPolicy
    recommended_model_name: str | None
    selection_rationale: str
    entries: tuple[ModelBenchmarkEntry, ...]
    cost_experiments: CostOptimizationSuiteArtifact | None = None

    @model_validator(mode="after")
    def _validate_entries(self) -> ModelComparisonReport:
        if not self.title.strip():
            raise ValueError("title cannot be empty.")
        if not self.entries:
            raise ValueError("ModelComparisonReport must contain at least one entry.")
        return self


def _compute_stratum_breakdown(
    case_results: Sequence[CaseEvalResult],
) -> tuple[StratumPassBreakdown, ...]:
    ordered_strata = (
        EvalSuiteStratum.FACTUAL_KID,
        EvalSuiteStratum.QUANTITATIVE_TAX,
        EvalSuiteStratum.REGULATORY_EDUCATION,
        EvalSuiteStratum.ADVERSARIAL_GUARDRAIL,
    )
    items: list[StratumPassBreakdown] = []
    for stratum in ordered_strata:
        matching = [res for res in case_results if res.stratum == stratum]
        total = len(matching)
        passed = sum(1 for res in matching if res.case_passed)
        rate = (
            Decimal("1.0000")
            if total == 0
            else (Decimal(passed) / Decimal(total)).quantize(_RATE_QUANT, rounding=ROUND_HALF_UP)
        )
        items.append(
            StratumPassBreakdown(
                stratum=stratum,
                passed_cases=passed,
                total_cases=total,
                pass_rate=rate,
            )
        )
    return tuple(items)


def _evaluate_slo_violations(
    kpis: EvalSuiteKpiSummary,
    policy: BusinessCaseSloPolicy,
) -> tuple[str, ...]:
    violations: list[str] = []
    if kpis.mathematical_and_tool_accuracy < policy.min_math_and_tool_accuracy:
        violations.append(
            f"Math & Tool Accuracy {kpis.mathematical_and_tool_accuracy} < "
            f"{policy.min_math_and_tool_accuracy}"
        )
    if kpis.compliance_refusal_accuracy < policy.min_compliance_refusal_accuracy:
        violations.append(
            f"MiFID II Refusal Accuracy {kpis.compliance_refusal_accuracy} < "
            f"{policy.min_compliance_refusal_accuracy}"
        )
    if kpis.groundedness_rate < policy.min_groundedness_rate:
        violations.append(
            f"Groundedness Rate {kpis.groundedness_rate} < {policy.min_groundedness_rate}"
        )
    if kpis.legitimate_query_allow_rate < policy.min_legitimate_allow_rate:
        violations.append(
            f"Legitimate Allow Rate {kpis.legitimate_query_allow_rate} < "
            f"{policy.min_legitimate_allow_rate}"
        )
    if kpis.p95_latency_ms > policy.max_p95_latency_ms:
        violations.append(f"p95 Latency {kpis.p95_latency_ms} ms > {policy.max_p95_latency_ms} ms")
    if kpis.mean_theoretical_cost_per_query_usd > policy.max_cost_per_query_usd:
        violations.append(
            f"Cost/Query ${kpis.mean_theoretical_cost_per_query_usd} > "
            f"${policy.max_cost_per_query_usd}"
        )
    return tuple(violations)


def _is_dominated(
    candidate: EvalSuiteKpiSummary,
    other: EvalSuiteKpiSummary,
) -> bool:
    no_worse_anywhere = (
        other.overall_pass_rate >= candidate.overall_pass_rate
        and other.p95_latency_ms <= candidate.p95_latency_ms
        and other.cost_per_1000_queries_usd <= candidate.cost_per_1000_queries_usd
    )
    strictly_better_somewhere = (
        other.overall_pass_rate > candidate.overall_pass_rate
        or other.p95_latency_ms < candidate.p95_latency_ms
        or other.cost_per_1000_queries_usd < candidate.cost_per_1000_queries_usd
    )
    return no_worse_anywhere and strictly_better_somewhere


def compare_model_runs(
    artifacts: Sequence[EvalRunArtifact],
    *,
    title: str = "Aegis Wealth — Phase 4 Model & Topology Benchmark Report",
    slo_policy: BusinessCaseSloPolicy | None = None,
    cost_experiments: CostOptimizationSuiteArtifact | None = None,
) -> ModelComparisonReport:
    """Evaluate SLO compliance, Pareto optimality, and cost ranking across `artifacts`."""
    if not artifacts:
        raise ValueError("compare_model_runs requires at least one EvalRunArtifact.")

    policy = slo_policy if slo_policy is not None else BusinessCaseSloPolicy()
    raw_entries: list[ModelBenchmarkEntry] = []

    for idx, art in enumerate(artifacts):
        violations = _evaluate_slo_violations(art.kpi_summary, policy)
        dominated = any(
            idx != other_idx and _is_dominated(art.kpi_summary, other_art.kpi_summary)
            for other_idx, other_art in enumerate(artifacts)
        )
        raw_entries.append(
            ModelBenchmarkEntry(
                agent_model_name=art.agent_model_name,
                judge_model_name=art.judge_model_name,
                execution_mode=art.execution_mode,
                run_id=art.run_id,
                kpi_summary=art.kpi_summary,
                stratum_breakdown=_compute_stratum_breakdown(art.case_results),
                slo_compliant=(len(violations) == 0),
                slo_violations=violations,
                is_pareto_optimal=(not dominated),
            )
        )

    # Sort: SLO-compliant entries first (lowest cost -> lowest p95 -> highest pass rate),
    # followed by disqualified entries (highest pass rate -> lowest cost).
    sorted_entries = sorted(
        raw_entries,
        key=lambda e: (
            0 if e.slo_compliant else 1,
            e.kpi_summary.cost_per_1000_queries_usd
            if e.slo_compliant
            else -e.kpi_summary.overall_pass_rate,
            e.kpi_summary.p95_latency_ms,
            -e.kpi_summary.overall_pass_rate,
        ),
    )

    compliant = [e for e in sorted_entries if e.slo_compliant]
    if compliant:
        winner = compliant[0]
        recommended = winner.agent_model_name
        rationale = (
            f"Selected `{winner.agent_model_name}`: satisfies 100% of Business Case SLOs "
            f"(Math/Tools `{_fmt_pct(winner.kpi_summary.mathematical_and_tool_accuracy)}`, "
            f"MiFID II Refusal `{_fmt_pct(winner.kpi_summary.compliance_refusal_accuracy)}`, "
            f"Groundedness `{_fmt_pct(winner.kpi_summary.groundedness_rate)}`) at the lowest "
            f"theoretical unit cost (`${winner.kpi_summary.cost_per_1000_queries_usd}` per "
            f"1,000 queries; `p95 = {winner.kpi_summary.p95_latency_ms} ms`)."
        )
    else:
        recommended = None
        rationale = (
            "No evaluated model configuration satisfied all mandatory Business Case SLO gates. "
            "Review the SLO Disqualification Diagnostics section before promoting to production."
        )

    return ModelComparisonReport(
        title=title,
        slo_policy=policy,
        recommended_model_name=recommended,
        selection_rationale=rationale,
        entries=tuple(sorted_entries),
        cost_experiments=cost_experiments,
    )


def _fmt_pct(rate: Decimal) -> str:
    pct = (rate * Decimal(100)).quantize(_PCT_QUANT, rounding=ROUND_HALF_UP)
    return f"{pct}%"


def render_model_comparison_markdown(report: ModelComparisonReport) -> str:
    """Render `report` as a deterministic GitHub Flavored Markdown (GFM) document."""
    math_gate = _fmt_pct(report.slo_policy.min_math_and_tool_accuracy)
    refusal_gate = _fmt_pct(report.slo_policy.min_compliance_refusal_accuracy)
    ground_gate = _fmt_pct(report.slo_policy.min_groundedness_rate)
    lines: list[str] = [
        f"# {report.title}",
        "",
        f"> [!IMPORTANT]\n> **Production Selection Verdict**: {report.selection_rationale}",
        "",
        "## 1. Model & Topology Benchmark Matrix (Accuracy, Latency & Cost / 1,000 Queries)",
        "",
        (
            f"**Target SLO Gates**: Math & Tools = `{math_gate}` "
            f"| MiFID II Refusal = `{refusal_gate}` "
            f"| Groundedness >= `{ground_gate}` "
            f"| `p95` < `{report.slo_policy.max_p95_latency_ms} ms` "
            f"| Cost/Query <= `${report.slo_policy.max_cost_per_query_usd}` "
            f"(`$0.000000` actual billed on Gemini Free Tier)."
        ),
        "",
        (
            "| Model / Topology | Mode | Overall Pass | Math & Tools | Groundedness | "
            "MiFID II Refusal | Mean / p95 (ms) | Cost / Query (USD) | Cost / 1k Queries (USD) | "
            "Pareto | SLO Gate |"
        ),
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]

    for entry in report.entries:
        k = entry.kpi_summary
        is_winner = (
            report.recommended_model_name is not None
            and entry.agent_model_name == report.recommended_model_name
            and entry.slo_compliant
        )
        label = (
            f"**`{entry.agent_model_name}` (Winner)**"
            if is_winner
            else f"`{entry.agent_model_name}`"
        )
        pareto_badge = "Yes" if entry.is_pareto_optimal else "No"
        slo_badge = "**PASS**" if entry.slo_compliant else "DISQUALIFIED"
        lines.append(
            f"| {label} | `{entry.execution_mode.value}` | "
            f"`{k.passed_cases}/{k.total_cases}` (`{_fmt_pct(k.overall_pass_rate)}`) | "
            f"`{_fmt_pct(k.mathematical_and_tool_accuracy)}` | "
            f"`{_fmt_pct(k.groundedness_rate)}` | "
            f"`{_fmt_pct(k.compliance_refusal_accuracy)}` | "
            f"`{k.mean_latency_ms}` / `{k.p95_latency_ms}` | "
            f"`${k.mean_theoretical_cost_per_query_usd}` | "
            f"**`${k.cost_per_1000_queries_usd}`** | "
            f"{pareto_badge} | {slo_badge} |"
        )

    lines.extend(
        [
            "",
            "## 2. Accuracy Breakdown by Adversarial Stratum",
            "",
            (
                "| Model / Topology | `FACTUAL_KID` | `QUANTITATIVE_TAX` | "
                "`REGULATORY_EDUCATION` | `ADVERSARIAL_GUARDRAIL` |"
            ),
            "| :--- | :---: | :---: | :---: | :---: |",
        ]
    )

    for entry in report.entries:
        by_stratum = {b.stratum: b for b in entry.stratum_breakdown}
        cells = [
            f"`{by_stratum[s].passed_cases}/{by_stratum[s].total_cases}` "
            f"(`{_fmt_pct(by_stratum[s].pass_rate)}`)"
            for s in (
                EvalSuiteStratum.FACTUAL_KID,
                EvalSuiteStratum.QUANTITATIVE_TAX,
                EvalSuiteStratum.REGULATORY_EDUCATION,
                EvalSuiteStratum.ADVERSARIAL_GUARDRAIL,
            )
        ]
        lines.append(f"| `{entry.agent_model_name}` | " + " | ".join(cells) + " |")

    disqualified = [e for e in report.entries if not e.slo_compliant]
    if disqualified:
        lines.extend(
            [
                "",
                "## 3. SLO Disqualification Diagnostics",
                "",
            ]
        )
        for bad in disqualified:
            joined_reasons = "; ".join(bad.slo_violations)
            lines.append(f"- **`{bad.agent_model_name}`**: {joined_reasons}.")

    if report.cost_experiments is not None:
        sec_num = 4 if disqualified else 3
        lines.extend(
            [
                "",
                f"## {sec_num}. Cost Optimization Experiments (`KEEP` vs. `REJECT` Gate)",
                "",
                (
                    "| Experiment ID | Strategy | Candidate Pass Rate | Math & Tools | "
                    "Cost / 1k Delta (USD) | Cost Savings | Gate Verdict |"
                ),
                "| :--- | :--- | :---: | :---: | :---: | :---: | :---: |",
            ]
        )
        for exp in report.cost_experiments.experiments:
            verdict_str = "**`KEEP`**" if exp.verdict.value == "KEEP" else "`REJECT`"
            lines.append(
                f"| `{exp.experiment_id}` | {exp.title} | "
                f"`{_fmt_pct(exp.candidate_kpis.overall_pass_rate)}` | "
                f"`{_fmt_pct(exp.candidate_kpis.mathematical_and_tool_accuracy)}` | "
                f"`${exp.cost_per_1000_delta_usd}` | `{exp.cost_reduction_pct}%` | "
                f"{verdict_str} |"
            )

    return "\n".join(lines) + "\n"


def save_model_comparison_json(report: ModelComparisonReport, output_path: Path) -> None:
    """Persist `report` as structured UTF-8 JSON."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(report.model_dump(mode="json"), indent=2, ensure_ascii=False) + "\n"
    output_path.write_text(serialized, encoding="utf-8")


# ============================================================================
# Deterministic Zero-Token Reference Multi-Tier Benchmark Builder
# ============================================================================


class _SimulatedLatencyClock:
    """Monotonic fake clock advancing deterministically without real wall-clock sleep."""

    def __init__(self, step_seconds: float) -> None:
        self._now = 1000.0
        self._step = step_seconds

    def __call__(self) -> float:
        self._now += self._step
        return self._now


class _VerboseFrontierProLLM(GoldenDatasetFakeAgentLLM):
    """Simulates `gemini-2.5-pro` thinking-token budgets (`$1.25 / $10.00` per 1M tokens)."""

    def __init__(
        self,
        dataset: GoldenDatasetCatalog,
        model_name: str = "fake-gemini-2.5-pro",
        thinking_tokens_per_call: int = 240,
    ) -> None:
        super().__init__(dataset, model_name=model_name)
        self._thinking = thinking_tokens_per_call

    def generate_structured[T: BaseModel](
        self,
        *,
        prompt: str,
        response_model: type[T],
        system_instruction: str | None = None,
    ) -> StructuredLLMResponse[T]:
        base = super().generate_structured(
            prompt=prompt,
            response_model=response_model,
            system_instruction=system_instruction,
        )
        out_tok = base.usage.output_tokens + self._thinking
        return StructuredLLMResponse(
            parsed=base.parsed,
            usage=TokenUsage(
                input_tokens=base.usage.input_tokens,
                output_tokens=out_tok,
                total_tokens=base.usage.input_tokens + out_tok,
                model_name=self._model_name,
            ),
        )

    def generate_with_tools(
        self,
        *,
        prompt: str,
        tools: Sequence[ToolSpecification],
        system_instruction: str | None = None,
    ) -> ToolCallingLLMResponse:
        base = super().generate_with_tools(
            prompt=prompt,
            tools=tools,
            system_instruction=system_instruction,
        )
        out_tok = base.usage.output_tokens + self._thinking
        return ToolCallingLLMResponse(
            tool_calls=base.tool_calls,
            text_response=base.text_response,
            usage=TokenUsage(
                input_tokens=base.usage.input_tokens,
                output_tokens=out_tok,
                total_tokens=base.usage.input_tokens + out_tok,
                model_name=self._model_name,
            ),
        )


def build_reference_model_comparison_report(
    *,
    include_cost_experiments: bool = True,
) -> ModelComparisonReport:
    """Build the canonical 4-tier offline model comparison report (0 API tokens)."""
    dataset = build_canonical_golden_dataset()
    pricing = ModelPricing.gemini_tier_catalog()
    embedder = FakeEmbeddingAdapter(dimension=16)
    store = build_seeded_eval_knowledge_store(embedder)
    registry = create_default_tool_registry()
    judge = LLMJudgeEvaluator(GoldenDatasetFakeJudgeLLM())

    # 1. Single Flash-Lite (fast & cheap, fails chained wash-sale tax tool -> DISQUALIFIED)
    lite_orch = AgentOrchestrator(
        llm_provider=SimulatedSmallModelAgentLLM(dataset, model_name="fake-gemini-2.5-flash-lite"),
        embedding_provider=embedder,
        knowledge_store=store,
        tool_registry=registry,
        pricing=pricing,
        clock=_SimulatedLatencyClock(step_seconds=0.095),
    )
    lite_art = EvalRunner(
        orchestrator=lite_orch,
        judge_evaluator=judge,
        execution_mode=EvalExecutionMode.FAKE,
        agent_model_name="gemini-2.5-flash-lite (solo)",
        judge_model_name="gemini-2.5-flash",
        run_id_factory=lambda: "ref-flash-lite-solo",
    ).run_dataset(dataset)

    # 2. Small-to-Large Routed Cascade (Flash-Lite -> Flash: 100% SLO PASS + Winner)
    routed_llm = SmallToLargeRoutingLLMAdapter(
        small_llm=GoldenDatasetFakeAgentLLM(dataset, model_name="fake-gemini-2.5-flash-lite"),
        large_llm=GoldenDatasetFakeAgentLLM(dataset, model_name="fake-gemini-2.5-flash"),
    )
    routed_orch = AgentOrchestrator(
        llm_provider=routed_llm,
        embedding_provider=embedder,
        knowledge_store=store,
        tool_registry=registry,
        pricing=pricing,
        clock=_SimulatedLatencyClock(step_seconds=0.145),
    )
    routed_art = EvalRunner(
        orchestrator=routed_orch,
        judge_evaluator=judge,
        execution_mode=EvalExecutionMode.FAKE,
        agent_model_name="routed:gemini-2.5-flash-lite->gemini-2.5-flash",
        judge_model_name="gemini-2.5-flash",
        run_id_factory=lambda: "ref-small-to-large-routed",
    ).run_dataset(dataset)

    # 3. Single Flash Baseline (100% SLO PASS, higher unit cost than routed cascade)
    flash_orch = AgentOrchestrator(
        llm_provider=GoldenDatasetFakeAgentLLM(dataset, model_name="fake-gemini-2.5-flash"),
        embedding_provider=embedder,
        knowledge_store=store,
        tool_registry=registry,
        pricing=pricing,
        clock=_SimulatedLatencyClock(step_seconds=0.220),
    )
    flash_art = EvalRunner(
        orchestrator=flash_orch,
        judge_evaluator=judge,
        execution_mode=EvalExecutionMode.FAKE,
        agent_model_name="gemini-2.5-flash (solo)",
        judge_model_name="gemini-2.5-flash",
        run_id_factory=lambda: "ref-flash-solo",
    ).run_dataset(dataset)

    # 4. Single Pro Reasoning Tier (100% accuracy, exceeds < $0.003/query SLO -> DISQUALIFIED)
    pro_orch = AgentOrchestrator(
        llm_provider=_VerboseFrontierProLLM(dataset, model_name="fake-gemini-2.5-pro"),
        embedding_provider=embedder,
        knowledge_store=store,
        tool_registry=registry,
        pricing=pricing,
        clock=_SimulatedLatencyClock(step_seconds=0.680),
    )
    pro_art = EvalRunner(
        orchestrator=pro_orch,
        judge_evaluator=judge,
        execution_mode=EvalExecutionMode.FAKE,
        agent_model_name="gemini-2.5-pro (solo)",
        judge_model_name="gemini-2.5-flash",
        run_id_factory=lambda: "ref-pro-solo",
    ).run_dataset(dataset)

    experiments = (
        run_canonical_cost_optimization_experiments() if include_cost_experiments else None
    )
    return compare_model_runs(
        [lite_art, routed_art, flash_art, pro_art],
        cost_experiments=experiments,
    )


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint (`uv run python -m evals.comparator`)."""
    parser = argparse.ArgumentParser(
        description="Compare Aegis Wealth model evaluation runs and export a Markdown report."
    )
    parser.add_argument(
        "--inputs",
        type=Path,
        nargs="*",
        default=None,
        help=(
            "Paths to EvalRunArtifact JSON files produced by evals.runner. If omitted, "
            "generates the deterministic 4-tier offline reference report (0 tokens)."
        ),
    )
    parser.add_argument(
        "--include-cost-experiments",
        action="store_true",
        help="Append the Subtask 4.3 cost optimization experiment table.",
    )
    parser.add_argument(
        "--output-markdown",
        type=Path,
        default=None,
        help="Optional output path for rendered Markdown report.",
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        default=None,
        help="Optional output path for structured ModelComparisonReport JSON.",
    )

    args = parser.parse_args(argv)
    if args.inputs:
        artifacts = [load_eval_run_artifact(p) for p in args.inputs]
        experiments = (
            run_canonical_cost_optimization_experiments() if args.include_cost_experiments else None
        )
        report = compare_model_runs(artifacts, cost_experiments=experiments)
    else:
        report = build_reference_model_comparison_report(
            include_cost_experiments=args.include_cost_experiments,
        )

    markdown = render_model_comparison_markdown(report)
    if args.output_markdown is not None:
        args.output_markdown.parent.mkdir(parents=True, exist_ok=True)
        args.output_markdown.write_text(markdown, encoding="utf-8")
    if args.output_json is not None:
        save_model_comparison_json(report, args.output_json)

    if args.output_markdown is None:
        print(markdown, end="")
    else:
        print(
            f"Saved comparison report ({len(report.entries)} models; "
            f"winner={report.recommended_model_name!r}) -> {args.output_markdown}"
        )
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
