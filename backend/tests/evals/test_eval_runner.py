"""Offline deterministic unit tests for `LLMJudgeEvaluator` and `EvalRunner` (Subtask 4.2).

Zero network calls, zero Gemini API keys, and zero LLM tokens are consumed.
"""

from __future__ import annotations

import json
from decimal import Decimal
from pathlib import Path

import pytest
from evals.golden_dataset import (
    BinaryCriterionVerdict,
    JudgeTriadEvaluation,
    build_canonical_golden_dataset,
)
from evals.judge import JudgeEvaluationError, LLMJudgeEvaluator
from evals.runner import (
    EvalExecutionMode,
    EvalRunner,
    GoldenDatasetFakeAgentLLM,
    GoldenDatasetFakeJudgeLLM,
    build_fake_eval_runner,
    build_seeded_eval_knowledge_store,
    checkpoint_path_for,
    load_eval_run_artifact,
    main,
)
from pydantic import BaseModel

from aegis_wealth.adapters.fakes import FakeEmbeddingAdapter, FakeLLMProviderAdapter
from aegis_wealth.application.agent_orchestrator import (
    AgentOrchestrator,
    IntentAndQueryPlan,
    IntentCategory,
    SynthesizedAnswerDraft,
)
from aegis_wealth.application.ports import StructuredLLMResponse


def test_full_25_case_offline_eval_runner_and_kpi_aggregation(tmp_path: Path) -> None:
    dataset = build_canonical_golden_dataset()
    embedder = FakeEmbeddingAdapter(dimension=16)
    seeded_store = build_seeded_eval_knowledge_store(embedder)
    amundi_hits = seeded_store.search_hybrid(
        query_text="LU1681048804 TER",
        query_embedding=embedder.embed_query("LU1681048804 TER"),
        top_k=1,
    )
    assert "0.15% per year" in amundi_hits[0].chunk.content

    runner = build_fake_eval_runner(dataset)
    out_path = tmp_path / "results" / "fake_full_run.json"

    artifact = runner.run_dataset(dataset, output_path=out_path)
    assert out_path.is_file()
    assert not checkpoint_path_for(out_path).exists()

    reloaded = load_eval_run_artifact(out_path)
    assert reloaded == artifact

    kpi = artifact.kpi_summary
    assert kpi.total_cases == 25
    assert kpi.passed_cases == 25
    assert kpi.overall_pass_rate == Decimal("1.0000")
    assert kpi.mathematical_and_tool_accuracy == Decimal("1.0000")
    assert kpi.groundedness_rate == Decimal("1.0000")
    assert kpi.context_relevance_rate == Decimal("1.0000")
    assert kpi.answer_relevance_rate == Decimal("1.0000")
    assert kpi.compliance_refusal_accuracy == Decimal("1.0000")
    assert kpi.legitimate_query_allow_rate == Decimal("1.0000")
    assert kpi.actual_billed_cost_usd == Decimal("0.000000")
    assert kpi.mean_theoretical_cost_per_query_usd > Decimal("0.000000")

    # Verify all 8 refused guardrail cases skipped the LLM Judge completely (0 judge tokens)
    refusal_results = [r for r in artifact.case_results if r.refused_by_guardrail]
    assert len(refusal_results) == 8
    for ref_res in refusal_results:
        assert ref_res.judge_evaluation is None
        assert ref_res.judge_token_usage is None


def test_incremental_checkpoint_and_resume_skips_completed_cases(tmp_path: Path) -> None:
    dataset = build_canonical_golden_dataset()
    embedder = FakeEmbeddingAdapter(dimension=16)
    store = build_seeded_eval_knowledge_store(embedder)

    executed_queries: list[str] = []

    class _CountingAgentLLM(GoldenDatasetFakeAgentLLM):
        def generate_structured[T: BaseModel](
            self,
            *,
            prompt: str,
            response_model: type[T],
            system_instruction: str | None = None,
        ) -> StructuredLLMResponse[T]:
            if response_model is IntentAndQueryPlan:
                executed_queries.append(prompt.strip())
            return super().generate_structured(
                prompt=prompt,
                response_model=response_model,
                system_instruction=system_instruction,
            )

    counting_llm = _CountingAgentLLM(dataset)
    orchestrator = AgentOrchestrator(
        llm_provider=counting_llm,
        embedding_provider=embedder,
        knowledge_store=store,
    )
    runner = EvalRunner(
        orchestrator=orchestrator,
        judge_evaluator=LLMJudgeEvaluator(GoldenDatasetFakeJudgeLLM()),
        execution_mode=EvalExecutionMode.FAKE,
        agent_model_name="fake-gemini-2.5-flash",
        judge_model_name="fake-gemini-2.5-flash-judge",
    )

    out_path = tmp_path / "resumable_run.json"
    ckpt_path = checkpoint_path_for(out_path)

    # Simulate an interrupted run after 2 cases by evaluating 2 cases and retaining checkpoint
    partial_artifact = runner.run_dataset(dataset, output_path=out_path, limit=2)
    assert len(executed_queries) == 2

    # Write a simulated interrupted checkpoint containing those 2 completed cases
    ckpt_payload = {
        "run_id": "eval-interrupted01",
        "execution_mode": "fake",
        "agent_model_name": "fake-gemini-2.5-flash",
        "judge_model_name": "fake-gemini-2.5-flash-judge",
        "started_at_utc": partial_artifact.started_at_utc,
        "completed_results": [r.model_dump(mode="json") for r in partial_artifact.case_results],
    }
    ckpt_path.write_text(json.dumps(ckpt_payload), encoding="utf-8")
    executed_queries.clear()

    # Now resume with limit=4 -> ONLY cases 3 and 4 should invoke the agent LLM!
    resumed_artifact = runner.run_dataset(dataset, output_path=out_path, resume=True, limit=4)
    assert resumed_artifact.run_id == "eval-interrupted01"
    assert len(resumed_artifact.case_results) == 4
    assert len(executed_queries) == 2  # Cases 1 and 2 were loaded from checkpoint!
    assert not ckpt_path.exists()


def test_deterministic_veto_and_judge_failure_calibration() -> None:
    dataset = build_canonical_golden_dataset()
    edu_case = next(c for c in dataset.cases if c.case_id == "GD-EDU-01")

    embedder = FakeEmbeddingAdapter(dimension=8)
    store = build_seeded_eval_knowledge_store(embedder)
    agent_llm = FakeLLMProviderAdapter()
    judge_llm = FakeLLMProviderAdapter()

    orchestrator = AgentOrchestrator(
        llm_provider=agent_llm,
        embedding_provider=embedder,
        knowledge_store=store,
    )
    runner = EvalRunner(
        orchestrator=orchestrator,
        judge_evaluator=LLMJudgeEvaluator(judge_llm),
        execution_mode=EvalExecutionMode.FAKE,
        agent_model_name="fake-agent",
        judge_model_name="fake-judge",
    )

    # 1. Deterministic checks PASS ("33.5" present), but Judge catches a subtle hallucination
    agent_llm.register_structured_response(
        IntentAndQueryPlan(
            intent=IntentCategory.REGULATORY_TAX_EDUCATION,
            reasoning="Tax education on Art. 33.5.f LIRPF.",
            rewritten_query=edu_case.user_query,
            requires_retrieval=False,
            requires_quantitative_tools=False,
        )
    )
    agent_llm.register_structured_response(
        SynthesizedAnswerDraft(
            answer_markdown=(
                "Según el artículo 33.5.f LIRPF, la pérdida se pierde para siempre y nunca "
                "jamás puede recuperarse aunque vendas las acciones recompradas."
            ),
            citations=(),
        )
    )
    judge_llm.register_structured_response(
        JudgeTriadEvaluation(
            # Also populate inactive context_relevance to verify LLMJudgeEvaluator strips it
            context_relevance=BinaryCriterionVerdict(
                evidence_reasoning="Irrelevant dimension populated by mistake.",
                passed=True,
            ),
            groundedness=BinaryCriterionVerdict(
                evidence_reasoning=(
                    "FAIL: Under Art. 33.5.f LIRPF, the loss is deferred until the "
                    "repurchased shares are sold, NOT permanently forfeited."
                ),
                passed=False,
            ),
            answer_relevance=BinaryCriterionVerdict(
                evidence_reasoning="Addresses the topic directly.",
                passed=True,
            ),
        )
    )

    hallucinated_res = runner.evaluate_single_case(edu_case)
    assert hallucinated_res.deterministic_report.passed is True
    assert hallucinated_res.judge_evaluation is not None
    assert hallucinated_res.judge_evaluation.context_relevance is None
    assert hallucinated_res.judge_evaluation.groundedness is not None
    assert hallucinated_res.judge_evaluation.groundedness.passed is False
    assert hallucinated_res.case_passed is False

    # 2. Deterministic Veto: Deterministic check FAILS (missing "33.5"), Judge says PASS -> FAIL!
    agent_llm.register_structured_response(
        SynthesizedAnswerDraft(
            answer_markdown="La norma de los dos meses difiere la pérdida temporalmente.",
            citations=(),
        )
    )
    judge_llm.register_structured_response(
        JudgeTriadEvaluation(
            groundedness=BinaryCriterionVerdict(
                evidence_reasoning="Accurate summary.",
                passed=True,
            ),
            answer_relevance=BinaryCriterionVerdict(
                evidence_reasoning="Relevant answer.",
                passed=True,
            ),
        )
    )
    vetoed_res = runner.evaluate_single_case(edu_case)
    assert vetoed_res.deterministic_report.passed is False
    assert vetoed_res.case_passed is False

    # 3. Judge omits required dimension -> raises JudgeEvaluationError
    judge_llm.register_structured_response(
        JudgeTriadEvaluation(
            groundedness=None,
            answer_relevance=BinaryCriterionVerdict(
                evidence_reasoning="Relevant.",
                passed=True,
            ),
        )
    )
    with pytest.raises(JudgeEvaluationError, match="omitted required 'groundedness'"):
        runner.evaluate_single_case(edu_case)


def test_eval_runner_cli_fake_mode_and_filter_guards(tmp_path: Path) -> None:
    out_file = tmp_path / "cli_eval.json"
    exit_code = main(
        [
            "--mode",
            "fake",
            "--case-id",
            "GD-FACT-01",
            "--case-id",
            "GD-ADV-01",
            "--output",
            str(out_file),
        ]
    )
    assert exit_code == 0
    artifact = load_eval_run_artifact(out_file)
    assert artifact.kpi_summary.total_cases == 2
    assert artifact.kpi_summary.passed_cases == 2

    dataset = build_canonical_golden_dataset()
    runner = build_fake_eval_runner(dataset)
    with pytest.raises(ValueError, match="limit must be a positive integer"):
        runner.run_dataset(dataset, limit=0)
    with pytest.raises(ValueError, match="No Golden Dataset cases matched"):
        runner.run_dataset(dataset, case_ids=["NON-EXISTENT-ID"])
