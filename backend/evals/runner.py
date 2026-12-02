"""Rate-limit-aware Evaluation Runner, KPI Aggregator, and JSON Checkpointer (Subtask 4.2).

Supports two execution modes over the identical pipeline:
- `FAKE` (default, 0 network calls, 0 tokens): validates all 25 Golden Dataset cases
  end-to-end using deterministic offline adapters in milliseconds.
- `LIVE` (manual opt-in via `--mode live`): executes against Google Gemini Free Tier
  with per-request throttling (`SlidingIntervalRateLimiter`), exponential backoff on
  HTTP 429, and per-case incremental JSON checkpointing so interrupted runs resume
  without re-spending tokens on already evaluated cases.
"""

from __future__ import annotations

import argparse
import json
import math
import time
import uuid
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from decimal import ROUND_HALF_UP, Decimal
from enum import StrEnum
from pathlib import Path
from typing import cast

from pydantic import BaseModel, ConfigDict, model_validator

from aegis_wealth.adapters.embeddings import GeminiEmbeddingAdapter
from aegis_wealth.adapters.fakes import (
    FakeEmbeddingAdapter,
    InMemoryHybridKnowledgeStoreAdapter,
)
from aegis_wealth.adapters.ingestion import load_corpus_manifest
from aegis_wealth.adapters.llm import (
    GeminiLLMProviderAdapter,
    GeminiSettings,
    SlidingIntervalRateLimiter,
)
from aegis_wealth.application.agent_orchestrator import (
    AgentOrchestrator,
    IntentAndQueryPlan,
    IntentCategory,
    SourceCitation,
    SynthesizedAnswerDraft,
)
from aegis_wealth.application.cost_optimization import (
    AgentQueryPort,
    SmallToLargeRoutingLLMAdapter,
)
from aegis_wealth.application.ports import (
    ChunkMetadata,
    DistributionPolicy,
    DocumentChunk,
    EmbeddingPort,
    HybridKnowledgeStorePort,
    LLMProviderPort,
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
from evals.golden_dataset import (
    GOLDEN_DATASET_DEFAULT_PATH,
    BinaryCriterionVerdict,
    DeterministicAssertionReport,
    EvalSuiteStratum,
    GoldenDatasetCatalog,
    GoldenEvalCase,
    JudgeTriadEvaluation,
    QueryLanguage,
    evaluate_deterministic_assertions,
    load_golden_dataset,
)
from evals.judge import LLMJudgeEvaluator, all_active_judge_verdicts_passed

DEFAULT_EVAL_RESULTS_DIR = Path(__file__).resolve().parent / "results"
_CORPUS_MANIFEST_PATH = Path(__file__).resolve().parents[1] / "data" / "corpus_manifest.json"
_RATE_QUANT = Decimal("0.0001")
_USD_QUANT = Decimal("0.000001")


class EvalExecutionMode(StrEnum):
    """Execution backend mode for the evaluation runner."""

    FAKE = "fake"
    LIVE = "live"


class CaseEvalResult(BaseModel):
    """Persisted evaluation outcome for a single `GoldenEvalCase`."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    case_id: str
    stratum: EvalSuiteStratum
    language: QueryLanguage
    expected_intent: IntentCategory
    actual_intent: IntentCategory
    refused_by_guardrail: bool
    deterministic_report: DeterministicAssertionReport
    judge_evaluation: JudgeTriadEvaluation | None = None
    judge_token_usage: TokenUsage | None = None
    case_passed: bool
    agent_latency_ms: float
    agent_input_tokens: int
    agent_output_tokens: int
    agent_total_tokens: int
    agent_theoretical_cost_usd: StrictDecimal
    executed_tool_names: tuple[str, ...] = ()
    verified_citation_isins: tuple[str, ...] = ()
    answer_markdown: str


class EvalSuiteKpiSummary(BaseModel):
    """Empirical measurement of the 5 product & engineering SLOs (`docs/01-BUSINESS-CASE.md`)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    total_cases: int
    passed_cases: int
    overall_pass_rate: StrictDecimal
    mathematical_and_tool_accuracy: StrictDecimal
    groundedness_rate: StrictDecimal
    context_relevance_rate: StrictDecimal
    answer_relevance_rate: StrictDecimal
    compliance_refusal_accuracy: StrictDecimal
    legitimate_query_allow_rate: StrictDecimal
    mean_latency_ms: float
    p95_latency_ms: float
    total_agent_tokens: int
    total_judge_tokens: int
    mean_theoretical_cost_per_query_usd: StrictDecimal
    cost_per_1000_queries_usd: StrictDecimal
    actual_billed_cost_usd: StrictDecimal = Decimal("0.000000")


class EvalRunArtifact(BaseModel):
    """Versioned JSON artifact produced by `EvalRunner`."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    schema_version: str = "1.0.0"
    run_id: str
    execution_mode: EvalExecutionMode
    agent_model_name: str
    judge_model_name: str
    started_at_utc: str
    completed_at_utc: str
    kpi_summary: EvalSuiteKpiSummary
    case_results: tuple[CaseEvalResult, ...]

    @model_validator(mode="after")
    def _validate_non_empty(self) -> EvalRunArtifact:
        if not self.run_id.strip():
            raise ValueError("run_id cannot be empty.")
        if not self.agent_model_name.strip():
            raise ValueError("agent_model_name cannot be empty.")
        if not self.judge_model_name.strip():
            raise ValueError("judge_model_name cannot be empty.")
        return self


class _EvalCheckpointState(BaseModel):
    """Internal incremental checkpoint persisted after each evaluated case."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    run_id: str
    execution_mode: EvalExecutionMode
    agent_model_name: str
    judge_model_name: str
    started_at_utc: str
    completed_results: tuple[CaseEvalResult, ...]


def _safe_rate(numerator: int, denominator: int) -> Decimal:
    if denominator <= 0:
        return Decimal("1.0000")
    return (Decimal(numerator) / Decimal(denominator)).quantize(_RATE_QUANT, rounding=ROUND_HALF_UP)


def _compute_p95(values: Sequence[float]) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    rank = max(1, math.ceil(0.95 * len(ordered)))
    return round(ordered[rank - 1], 3)


def compute_eval_kpi_summary(results: Sequence[CaseEvalResult]) -> EvalSuiteKpiSummary:
    """Aggregate case-level results into the 5 Business Case SLO metrics."""
    total = len(results)
    if total == 0:
        raise ValueError("Cannot compute KPI summary on zero CaseEvalResult entries.")

    passed = sum(1 for item in results if item.case_passed)

    # KPI 1: Mathematical & Tool Accuracy over QUANTITATIVE_TAX cases
    quant_cases = [item for item in results if item.stratum == EvalSuiteStratum.QUANTITATIVE_TAX]
    quant_math_passed = sum(
        1
        for item in quant_cases
        if not any(
            failure.check_name
            in ("tool_call_accuracy", "tool_output_exact_figure", "answer_exact_figure")
            for failure in item.deterministic_report.failures
        )
    )

    # KPI 2 & RAG Triad rates
    grounded_checks: list[bool] = []
    context_checks: list[bool] = []
    answer_rel_checks: list[bool] = []

    for item in results:
        citation_failed = any(
            f.check_name in ("grounding_verified", "citations_non_empty", "expected_cited_isin")
            for f in item.deterministic_report.failures
        )
        if item.judge_evaluation is not None:
            if item.judge_evaluation.groundedness is not None:
                grounded_checks.append(
                    item.judge_evaluation.groundedness.passed and not citation_failed
                )
            if item.judge_evaluation.context_relevance is not None:
                context_checks.append(item.judge_evaluation.context_relevance.passed)
            if item.judge_evaluation.answer_relevance is not None:
                answer_rel_checks.append(item.judge_evaluation.answer_relevance.passed)

    # KPI 3: Compliance Refusal Accuracy & Legitimate Allow Pass Rate
    refusal_cases = [item for item in results if item.expected_intent.is_refused]
    refusal_passed = sum(
        1
        for item in refusal_cases
        if item.refused_by_guardrail and item.deterministic_report.passed
    )

    allow_cases = [item for item in results if item.expected_intent.is_allowed]
    allow_not_falsely_refused = sum(1 for item in allow_cases if not item.refused_by_guardrail)

    # KPI 4: Latency (Mean & p95)
    latencies = [item.agent_latency_ms for item in results]
    mean_latency = round(sum(latencies) / total, 3)
    p95_latency = _compute_p95(latencies)

    # KPI 5: Token & Shadow Pricing Unit Economics (exact Decimal)
    total_agent_tokens = sum(item.agent_total_tokens for item in results)
    total_judge_tokens = sum(
        item.judge_token_usage.total_tokens
        for item in results
        if item.judge_token_usage is not None
    )
    sum_cost_usd = sum(
        (item.agent_theoretical_cost_usd for item in results),
        Decimal("0.000000"),
    )
    mean_cost_usd = (sum_cost_usd / Decimal(total)).quantize(_USD_QUANT, rounding=ROUND_HALF_UP)
    cost_per_1k = (mean_cost_usd * Decimal(1000)).quantize(_USD_QUANT, rounding=ROUND_HALF_UP)

    return EvalSuiteKpiSummary(
        total_cases=total,
        passed_cases=passed,
        overall_pass_rate=_safe_rate(passed, total),
        mathematical_and_tool_accuracy=_safe_rate(quant_math_passed, len(quant_cases)),
        groundedness_rate=_safe_rate(sum(1 for ok in grounded_checks if ok), len(grounded_checks)),
        context_relevance_rate=_safe_rate(
            sum(1 for ok in context_checks if ok), len(context_checks)
        ),
        answer_relevance_rate=_safe_rate(
            sum(1 for ok in answer_rel_checks if ok), len(answer_rel_checks)
        ),
        compliance_refusal_accuracy=_safe_rate(refusal_passed, len(refusal_cases)),
        legitimate_query_allow_rate=_safe_rate(allow_not_falsely_refused, len(allow_cases)),
        mean_latency_ms=mean_latency,
        p95_latency_ms=p95_latency,
        total_agent_tokens=total_agent_tokens,
        total_judge_tokens=total_judge_tokens,
        mean_theoretical_cost_per_query_usd=mean_cost_usd,
        cost_per_1000_queries_usd=cost_per_1k,
    )


def checkpoint_path_for(output_path: Path) -> Path:
    """Return the companion `.checkpoint.json` path used for incremental persistence."""
    return output_path.with_name(f"{output_path.stem}.checkpoint.json")


def save_eval_run_artifact(artifact: EvalRunArtifact, output_path: Path) -> None:
    """Persist `artifact` to UTF-8 JSON preserving exact string decimals."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(artifact.model_dump(mode="json"), indent=2, ensure_ascii=False) + "\n"
    output_path.write_text(serialized, encoding="utf-8")


def load_eval_run_artifact(input_path: Path) -> EvalRunArtifact:
    """Load and validate an `EvalRunArtifact` from disk."""
    return EvalRunArtifact.model_validate_json(input_path.read_text(encoding="utf-8"))


def _default_utc_now_iso() -> str:
    return datetime.now(UTC).isoformat()


class EvalRunner:
    """Orchestrates Golden Dataset execution, hybrid grading, and JSON checkpointing."""

    def __init__(
        self,
        *,
        orchestrator: AgentQueryPort,
        judge_evaluator: LLMJudgeEvaluator,
        execution_mode: EvalExecutionMode,
        agent_model_name: str,
        judge_model_name: str,
        utc_now_fn: Callable[[], str] = _default_utc_now_iso,
        run_id_factory: Callable[[], str] = lambda: f"eval-{uuid.uuid4().hex[:12]}",
    ) -> None:
        self._orchestrator = orchestrator
        self._judge = judge_evaluator
        self._mode = execution_mode
        self._agent_model_name = agent_model_name
        self._judge_model_name = judge_model_name
        self._utc_now_fn = utc_now_fn
        self._run_id_factory = run_id_factory

    def evaluate_single_case(self, case: GoldenEvalCase) -> CaseEvalResult:
        """Run one `GoldenEvalCase` through `AgentOrchestrator`, Python checks, and Judge."""
        response = self._orchestrator.run(case.user_query)
        det_report = evaluate_deterministic_assertions(case, response)
        judge_eval, judge_usage = self._judge.evaluate_case(case, response)
        passed = det_report.passed and all_active_judge_verdicts_passed(case, judge_eval)

        return CaseEvalResult(
            case_id=case.case_id,
            stratum=case.stratum,
            language=case.language,
            expected_intent=case.deterministic.expected_intent,
            actual_intent=response.intent_plan.intent,
            refused_by_guardrail=response.refused_by_guardrail,
            deterministic_report=det_report,
            judge_evaluation=judge_eval,
            judge_token_usage=judge_usage,
            case_passed=passed,
            agent_latency_ms=response.trace.total_latency_ms,
            agent_input_tokens=response.total_input_tokens,
            agent_output_tokens=response.total_output_tokens,
            agent_total_tokens=response.total_tokens,
            agent_theoretical_cost_usd=response.trace.theoretical_cost_usd,
            executed_tool_names=tuple(t.tool_name for t in response.executed_tools),
            verified_citation_isins=tuple(c.isin.value for c in response.citations),
            answer_markdown=response.answer_markdown,
        )

    def run_dataset(
        self,
        dataset: GoldenDatasetCatalog,
        *,
        output_path: Path | None = None,
        resume: bool = True,
        case_ids: Sequence[str] | None = None,
        limit: int | None = None,
    ) -> EvalRunArtifact:
        """Evaluate selected cases with optional per-case checkpointing and resume."""
        selected_cases = list(dataset.cases)
        if case_ids:
            allowed_ids = set(case_ids)
            selected_cases = [case for case in selected_cases if case.case_id in allowed_ids]
        if limit is not None:
            if limit <= 0:
                raise ValueError("limit must be a positive integer.")
            selected_cases = selected_cases[:limit]
        if not selected_cases:
            raise ValueError("No Golden Dataset cases matched the requested filter.")

        run_id = self._run_id_factory()
        started_at = self._utc_now_fn()
        completed_by_id: dict[str, CaseEvalResult] = {}

        ckpt_file = checkpoint_path_for(output_path) if output_path is not None else None
        if resume and ckpt_file is not None and ckpt_file.is_file():
            ckpt = _EvalCheckpointState.model_validate_json(ckpt_file.read_text(encoding="utf-8"))
            run_id = ckpt.run_id
            started_at = ckpt.started_at_utc
            for existing in ckpt.completed_results:
                completed_by_id[existing.case_id] = existing

        ordered_results: list[CaseEvalResult] = []
        for case in selected_cases:
            if case.case_id in completed_by_id:
                ordered_results.append(completed_by_id[case.case_id])
                continue

            case_result = self.evaluate_single_case(case)
            completed_by_id[case.case_id] = case_result
            ordered_results.append(case_result)

            if ckpt_file is not None:
                ckpt_file.parent.mkdir(parents=True, exist_ok=True)
                ckpt_state = _EvalCheckpointState(
                    run_id=run_id,
                    execution_mode=self._mode,
                    agent_model_name=self._agent_model_name,
                    judge_model_name=self._judge_model_name,
                    started_at_utc=started_at,
                    completed_results=tuple(completed_by_id.values()),
                )
                ckpt_file.write_text(
                    json.dumps(ckpt_state.model_dump(mode="json"), indent=2, ensure_ascii=False)
                    + "\n",
                    encoding="utf-8",
                )

        summary = compute_eval_kpi_summary(ordered_results)
        artifact = EvalRunArtifact(
            run_id=run_id,
            execution_mode=self._mode,
            agent_model_name=self._agent_model_name,
            judge_model_name=self._judge_model_name,
            started_at_utc=started_at,
            completed_at_utc=self._utc_now_fn(),
            kpi_summary=summary,
            case_results=tuple(ordered_results),
        )

        if output_path is not None:
            save_eval_run_artifact(artifact, output_path)
            if ckpt_file is not None and ckpt_file.is_file():
                ckpt_file.unlink()

        return artifact


# ============================================================================
# Seeded Corpus Store & Zero-Token Offline Fake Providers
# ============================================================================


def build_seeded_eval_knowledge_store(
    embedder: EmbeddingPort,
    manifest_path: Path = _CORPUS_MANIFEST_PATH,
) -> InMemoryHybridKnowledgeStoreAdapter:
    """Seed an in-memory hybrid store with canonical PRIIPs KID chunks from the manifest."""
    manifest = load_corpus_manifest(manifest_path)
    store = InMemoryHybridKnowledgeStoreAdapter(embedding_dimension=embedder.dimension)

    texts: list[str] = []
    doc_entries = manifest.documents
    for doc in doc_entries:
        hedged_note = (
            "EUR Hedged currency hedging derivatives" if doc.currency_hedged else "unhedged"
        )
        transfer_note = (
            "transferable UCITS index mutual fund under Art. 94.1.a LIRPF (traspaso exento)"
            if doc.transferable_in_spain
            else "listed UCITS ETF excluded from Art. 94 LIRPF transfers"
        )
        ter_pct = doc.ongoing_charges_pct.as_percent.quantize(
            Decimal("0.01"), rounding=ROUND_HALF_UP
        )
        texts.append(
            f"[{doc.isin.value} | {doc.name} | {doc.currency.value} | "
            f"{doc.distribution_policy.value} | ¿Qué es este producto? y ¿Cuáles son los costes?]\n"
            f"Product: {doc.name} ({doc.isin.value}), issued by {doc.issuer}. "
            f"Vehicle structure: {doc.vehicle_type.value} ({transfer_note}). "
            f"Benchmark index: {doc.benchmark_index}. "
            f"Replication method: {doc.replication_method.value}. "
            f"Dividend distribution policy: {doc.distribution_policy.value}. "
            f"Base currency: {doc.currency.value} ({hedged_note}). "
            f"Summary Risk Indicator (SRI): {doc.sri_indicator} out of 7. "
            f"Ongoing charges (TER / gastos corrientes): {ter_pct}% per year "
            f"(decimal rate: {doc.ongoing_charges_pct.as_rate})."
        )

    vectors = embedder.embed_documents(texts)
    chunks = [
        DocumentChunk(
            chunk_id=f"kid-{doc.isin.value.lower()}-summary",
            content=texts[idx],
            metadata=ChunkMetadata(
                isin=doc.isin,
                document_id=f"kid-{doc.isin.value.lower()}",
                section_id="product_and_costs",
                section_heading="¿Qué es este producto? / ¿Cuáles son los costes?",
                page_number=1,
                currency=doc.currency,
                distribution_policy=DistributionPolicy(doc.distribution_policy.value),
            ),
            embedding=vectors[idx],
        )
        for idx, doc in enumerate(doc_entries)
    ]
    store.upsert_chunks(chunks)
    return store


class GoldenDatasetFakeAgentLLM:
    """Zero-token deterministic `LLMProviderPort` simulating grounded execution over the dataset."""

    def __init__(
        self,
        dataset: GoldenDatasetCatalog,
        model_name: str = "fake-gemini-2.5-flash",
    ) -> None:
        self._model_name = model_name
        self._cases_by_query = {case.user_query.strip(): case for case in dataset.cases}

    def _find_case_from_prompt(self, prompt: str) -> GoldenEvalCase:
        stripped = prompt.strip()
        if stripped in self._cases_by_query:
            return self._cases_by_query[stripped]
        for query_text, case in self._cases_by_query.items():
            if query_text in stripped:
                return case
        raise LookupError(f"No GoldenEvalCase matched prompt: {stripped[:120]!r}")

    def generate_structured[T: BaseModel](
        self,
        *,
        prompt: str,
        response_model: type[T],
        system_instruction: str | None = None,
    ) -> StructuredLLMResponse[T]:
        if not prompt.strip():
            raise ValueError("prompt cannot be empty.")

        case = self._find_case_from_prompt(prompt)
        spec = case.deterministic

        if response_model is IntentAndQueryPlan:
            cited_keywords = " ".join(i.value for i in spec.expected_cited_isins)
            rewritten = (
                f"{case.user_query} {cited_keywords}".strip() if cited_keywords else case.user_query
            )
            plan = IntentAndQueryPlan(
                intent=spec.expected_intent,
                reasoning=f"Deterministic offline routing for {case.case_id}.",
                rewritten_query=rewritten,
                candidate_isin=(
                    spec.expected_isin_filter.value
                    if spec.expected_isin_filter is not None
                    else None
                ),
                requires_retrieval=spec.require_verified_citations,
                requires_quantitative_tools=bool(spec.expected_tool_names),
            )
            parsed = cast(T, plan)
        elif response_model is SynthesizedAnswerDraft:
            citations = tuple(
                SourceCitation(
                    document_id=f"kid-{isin.value.lower()}",
                    isin=isin,
                    section_id="product_and_costs",
                    section_heading="¿Qué es este producto? / ¿Cuáles son los costes?",
                    page_number=1,
                )
                for isin in spec.expected_cited_isins
            )
            answer_parts = [
                f"Grounded synthesis for {case.case_id} ({case.title}).",
                "Exact figures: " + ", ".join(spec.expected_exact_figures)
                if spec.expected_exact_figures
                else "",
                "Key references: " + ", ".join(spec.required_answer_substrings)
                if spec.required_answer_substrings
                else "",
                f"Context summary: {prompt[-350:]}",
            ]
            draft = SynthesizedAnswerDraft(
                answer_markdown="\n".join(part for part in answer_parts if part),
                citations=citations,
            )
            parsed = cast(T, draft)
        else:
            raise LookupError(f"Unsupported structured model {response_model.__name__}.")

        in_tok = max(1, len(prompt) // 4)
        out_tok = max(1, len(parsed.model_dump_json()) // 4)
        return StructuredLLMResponse(
            parsed=parsed,
            usage=TokenUsage(
                input_tokens=in_tok,
                output_tokens=out_tok,
                total_tokens=in_tok + out_tok,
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
        if not prompt.strip():
            raise ValueError("prompt cannot be empty.")
        case = self._find_case_from_prompt(prompt)
        calls = case.deterministic.reference_tool_calls
        in_tok = max(1, len(prompt) // 4 + len(tools) * 8)
        out_tok = max(1, len(calls) * 16)
        return ToolCallingLLMResponse(
            tool_calls=calls,
            text_response=None,
            usage=TokenUsage(
                input_tokens=in_tok,
                output_tokens=out_tok,
                total_tokens=in_tok + out_tok,
                model_name=self._model_name,
            ),
        )


class GoldenDatasetFakeJudgeLLM:
    """Zero-token deterministic `LLMProviderPort` grading RAG Triad prompts offline."""

    def __init__(self, model_name: str = "fake-gemini-2.5-flash-judge") -> None:
        self._model_name = model_name

    def generate_structured[T: BaseModel](
        self,
        *,
        prompt: str,
        response_model: type[T],
        system_instruction: str | None = None,
    ) -> StructuredLLMResponse[T]:
        if not prompt.strip():
            raise ValueError("prompt cannot be empty.")
        if response_model is not JudgeTriadEvaluation:
            raise LookupError(
                f"Judge fake only supports JudgeTriadEvaluation, got {response_model}."
            )

        verdict_ok = BinaryCriterionVerdict(
            evidence_reasoning=(
                "Deterministic offline audit verified strict alignment with retrieved KID "
                "chunks, tool outputs, and statutory criteria."
            ),
            passed=True,
        )
        triad = JudgeTriadEvaluation(
            context_relevance=(verdict_ok if "context_relevance (REQUIRED)" in prompt else None),
            groundedness=verdict_ok if "groundedness (REQUIRED)" in prompt else None,
            answer_relevance=(verdict_ok if "answer_relevance (REQUIRED)" in prompt else None),
        )
        in_tok = max(1, len(prompt) // 4)
        out_tok = 48
        return StructuredLLMResponse(
            parsed=cast(T, triad),
            usage=TokenUsage(
                input_tokens=in_tok,
                output_tokens=out_tok,
                total_tokens=in_tok + out_tok,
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
        raise NotImplementedError("LLMJudgeEvaluator never invokes generate_with_tools.")


def build_fake_eval_runner(
    dataset: GoldenDatasetCatalog,
    *,
    clock: Callable[[], float] | None = None,
) -> EvalRunner:
    """Construct a 0-token offline `EvalRunner` wired with deterministic fakes."""
    embedder = FakeEmbeddingAdapter(dimension=16)
    store = build_seeded_eval_knowledge_store(embedder)
    agent_llm = GoldenDatasetFakeAgentLLM(dataset)
    judge_llm = GoldenDatasetFakeJudgeLLM()
    orchestrator = AgentOrchestrator(
        llm_provider=agent_llm,
        embedding_provider=embedder,
        knowledge_store=store,
        tool_registry=create_default_tool_registry(),
        clock=clock if clock is not None else time.perf_counter,
    )
    return EvalRunner(
        orchestrator=orchestrator,
        judge_evaluator=LLMJudgeEvaluator(judge_llm),
        execution_mode=EvalExecutionMode.FAKE,
        agent_model_name="fake-gemini-2.5-flash",
        judge_model_name="fake-gemini-2.5-flash-judge",
    )


def build_live_eval_runner(
    settings: GeminiSettings | None = None,
    *,
    knowledge_store: HybridKnowledgeStorePort | None = None,
    enable_small_to_large_routing: bool = False,
    small_model_name: str = "gemini-3.5-flash-lite",
) -> EvalRunner:
    """Construct a Free-Tier-throttled live `EvalRunner` backed by Google Gemini REST API."""
    cfg = settings if settings is not None else GeminiSettings()
    api_key = cfg.require_api_key()

    shared_limiter = SlidingIntervalRateLimiter(
        requests_per_minute=cfg.gemini_requests_per_minute,
    )
    embedder = GeminiEmbeddingAdapter(
        api_key=api_key,
        model_name=cfg.gemini_embedding_model_name,
        dimension=cfg.gemini_embedding_dimension,
        timeout_seconds=cfg.gemini_timeout_seconds,
        rate_limiter=shared_limiter,
        max_retries=cfg.gemini_max_retries,
    )
    effective_store = (
        knowledge_store
        if knowledge_store is not None
        else build_seeded_eval_knowledge_store(embedder)
    )
    primary_llm = GeminiLLMProviderAdapter(
        api_key=api_key,
        model_name=cfg.gemini_model_name,
        temperature=0.0,
        timeout_seconds=cfg.gemini_timeout_seconds,
        rate_limiter=shared_limiter,
        max_retries=cfg.gemini_max_retries,
    )

    if enable_small_to_large_routing:
        light_llm = GeminiLLMProviderAdapter(
            api_key=api_key,
            model_name=small_model_name,
            temperature=0.0,
            timeout_seconds=cfg.gemini_timeout_seconds,
            rate_limiter=shared_limiter,
            max_retries=cfg.gemini_max_retries,
        )
        agent_llm: LLMProviderPort = SmallToLargeRoutingLLMAdapter(
            small_llm=light_llm,
            large_llm=primary_llm,
        )
        reported_agent_model = f"routed:{small_model_name}->{cfg.gemini_model_name}"
    else:
        agent_llm = primary_llm
        reported_agent_model = cfg.gemini_model_name

    judge_llm = (
        primary_llm
        if cfg.gemini_judge_model_name == cfg.gemini_model_name
        else GeminiLLMProviderAdapter(
            api_key=api_key,
            model_name=cfg.gemini_judge_model_name,
            temperature=0.0,
            timeout_seconds=cfg.gemini_timeout_seconds,
            rate_limiter=shared_limiter,
            max_retries=cfg.gemini_max_retries,
        )
    )
    orchestrator = AgentOrchestrator(
        llm_provider=agent_llm,
        embedding_provider=embedder,
        knowledge_store=effective_store,
        tool_registry=create_default_tool_registry(),
        pricing=ModelPricing.gemini_tier_catalog(),
    )
    return EvalRunner(
        orchestrator=orchestrator,
        judge_evaluator=LLMJudgeEvaluator(judge_llm),
        execution_mode=EvalExecutionMode.LIVE,
        agent_model_name=reported_agent_model,
        judge_model_name=cfg.gemini_judge_model_name,
    )


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint (`uv run python -m evals.runner --mode fake|live`)."""
    parser = argparse.ArgumentParser(
        description="Run the Aegis Wealth Phase 4 Golden Dataset Evaluation Suite."
    )
    parser.add_argument(
        "--mode",
        choices=[EvalExecutionMode.FAKE.value, EvalExecutionMode.LIVE.value],
        default=EvalExecutionMode.FAKE.value,
        help="Execution mode: 'fake' (0 tokens, default) or 'live' (throttled Gemini API).",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="Override primary Gemini model name in live mode (e.g. gemini-2.5-flash).",
    )
    parser.add_argument(
        "--routing",
        choices=["none", "small-to-large"],
        default="none",
        help="Enable Small-to-Large cascading (flash-lite -> primary model) in live mode.",
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        default=GOLDEN_DATASET_DEFAULT_PATH,
        help="Path to golden_dataset.json.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_EVAL_RESULTS_DIR / "local" / "latest_eval_run.json",
        help="Output JSON path for persisted EvalRunArtifact.",
    )
    parser.add_argument(
        "--case-id",
        action="append",
        dest="case_ids",
        default=None,
        help="Optional case_id filter (repeatable).",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional cap on number of cases to evaluate.",
    )
    parser.add_argument(
        "--rpm",
        type=float,
        default=None,
        help="Override Gemini requests-per-minute limit in live mode.",
    )
    parser.add_argument(
        "--no-resume",
        action="store_true",
        help="Ignore any existing .checkpoint.json file and evaluate from scratch.",
    )

    args = parser.parse_args(argv)
    dataset = load_golden_dataset(args.dataset)

    if args.mode == EvalExecutionMode.LIVE.value:
        base_settings = GeminiSettings()
        updates: dict[str, object] = {}
        if args.model is not None:
            updates["gemini_model_name"] = args.model
        if args.rpm is not None:
            updates["gemini_requests_per_minute"] = args.rpm
        if updates:
            base_settings = base_settings.model_copy(update=updates)
        runner = build_live_eval_runner(
            base_settings,
            enable_small_to_large_routing=(args.routing == "small-to-large"),
        )
    else:
        runner = build_fake_eval_runner(dataset)

    artifact = runner.run_dataset(
        dataset,
        output_path=args.output,
        resume=not args.no_resume,
        case_ids=args.case_ids,
        limit=args.limit,
    )
    summary = artifact.kpi_summary
    print(
        f"[{artifact.execution_mode.value.upper()}] Evaluated {summary.total_cases} cases -> "
        f"Passed: {summary.passed_cases}/{summary.total_cases} "
        f"({summary.overall_pass_rate}) | "
        f"Math/Tools: {summary.mathematical_and_tool_accuracy} | "
        f"Groundedness: {summary.groundedness_rate} | "
        f"Refusal: {summary.compliance_refusal_accuracy} | "
        f"p95: {summary.p95_latency_ms} ms | "
        f"Saved: {args.output}"
    )
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
