"""Unit tests for white-box agent telemetry and OpenTelemetry GenAI (`gen_ai.*`) export."""

from __future__ import annotations

from decimal import Decimal
from typing import cast

import pytest

from aegis_wealth.adapters.fakes import (
    FakeEmbeddingAdapter,
    FakeLLMProviderAdapter,
    InMemoryHybridKnowledgeStoreAdapter,
)
from aegis_wealth.application.agent_orchestrator import (
    AgentOrchestrator,
    AgentStateNode,
    IntentAndQueryPlan,
    IntentCategory,
    SourceCitation,
    SynthesizedAnswerDraft,
)
from aegis_wealth.application.ports import (
    ChunkMetadata,
    DistributionPolicy,
    DocumentChunk,
    TokenUsage,
    ToolCallRequest,
)
from aegis_wealth.application.telemetry import (
    AgentExecutionTrace,
    GenAIOperationName,
    ModelPricing,
    StepTelemetrySpan,
    ToolCallTelemetry,
)
from aegis_wealth.domain.value_objects import Currency, Isin


class _SteppingFakeClock:
    """Deterministic fake monotonic clock advancing by explicit second deltas."""

    def __init__(self, deltas_seconds: list[float]) -> None:
        self._current = 100.0
        self._deltas = list(deltas_seconds)
        self._idx = 0

    def __call__(self) -> float:
        if self._idx < len(self._deltas):
            self._current += self._deltas[self._idx]
            self._idx += 1
        return self._current


def test_model_pricing_exact_decimal_unit_economics_and_guards() -> None:
    pricing = ModelPricing(
        input_cost_per_million_usd="0.15",
        output_cost_per_million_usd="0.60",
    )

    # 1,000 input tokens ($0.000150) + 500 output tokens ($0.000300) = $0.000450 USD
    cost = pricing.calculate_theoretical_cost_usd(input_tokens=1000, output_tokens=500)
    assert cost == Decimal("0.000450")
    assert cost < Decimal("0.003000")  # Proves < $0.003 USD SLO

    dumped = pricing.model_dump(mode="json")
    assert dumped == {
        "input_cost_per_million_usd": "0.15",
        "output_cost_per_million_usd": "0.60",
    }

    with pytest.raises(ValueError, match="Float and boolean values are forbidden"):
        ModelPricing(input_cost_per_million_usd=0.15)  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="Token pricing rates cannot be negative"):
        ModelPricing(input_cost_per_million_usd="-0.01")

    with pytest.raises(ValueError, match="Token counts cannot be negative"):
        pricing.calculate_theoretical_cost_usd(input_tokens=-1, output_tokens=10)


def test_orchestrator_records_deterministic_step_spans_rrf_scores_and_otel_export() -> None:
    llm = FakeLLMProviderAdapter(model_name="gemini-2.5-flash")
    embedder = FakeEmbeddingAdapter(dimension=8)
    store = InMemoryHybridKnowledgeStoreAdapter()

    isin = Isin(value="IE00BK5BQT80")
    store.upsert_chunks(
        [
            DocumentChunk(
                chunk_id="kid-vwce-costs-1",
                content="Vanguard FTSE All-WorldIE00BK5BQT80 costes TER 0.22%",
                metadata=ChunkMetadata(
                    isin=isin,
                    document_id="kid-vanguard-ftse-all-world-acc",
                    section_id="what_are_the_costs",
                    section_heading="¿Cuáles son los costes?",
                    page_number=2,
                    currency=Currency.EUR,
                    distribution_policy=DistributionPolicy.ACC,
                ),
                embedding=embedder.embed_query("IE00BK5BQT80 costes TER 0.22%"),
            )
        ]
    )

    llm.register_structured_response(
        IntentAndQueryPlan(
            intent=IntentCategory.QUANTITATIVE_TAX_SIMULATION,
            reasoning="Simulate TER drag for IE00BK5BQT80.",
            rewritten_query="IE00BK5BQT80 costes TER 0.22%",
            candidate_isin="IE00BK5BQT80",
            requires_retrieval=True,
            requires_quantitative_tools=True,
        )
    )
    llm.register_tool_response(
        tool_calls=(
            ToolCallRequest(
                tool_name="calculate_ter_drag",
                arguments={
                    "initial_capital_amount": "10000.00",
                    "annual_gross_return_rate": "0.07",
                    "annual_ter_rate": "0.0022",
                    "years": 20,
                },
            ),
        )
    )
    llm.register_structured_response(
        SynthesizedAnswerDraft(
            answer_markdown="Patrimonio neto final: 37.136,27 EUR.",
            citations=(
                SourceCitation(
                    document_id="kid-vanguard-ftse-all-world-acc",
                    isin=isin,
                    section_id="what_are_the_costs",
                    section_heading="¿Cuáles son los costes?",
                    page_number=2,
                ),
            ),
        )
    )

    # Clock calls:
    # 1. State 1 start (+0.000) -> end (+0.012s = 12.0 ms)
    # 2. State 2 start (+0.000) -> end (+0.004s = 4.0 ms)
    # 3. State 3 start (+0.000) -> single tool start (+0.008) -> single tool end (+0.001 = 1.0 ms)
    #    -> State 3 end (+0.000 = 9.0 ms total for State 3)
    # 4. State 4 synthesis start (+0.000) -> end (+0.015s = 15.0 ms)
    # 5. State 4 verification start (+0.000) -> end (+0.0005s = 0.5 ms)
    fake_clock = _SteppingFakeClock(
        [0.0, 0.012, 0.0, 0.004, 0.0, 0.008, 0.001, 0.0, 0.0, 0.015, 0.0, 0.0005]
    )

    orchestrator = AgentOrchestrator(
        llm_provider=llm,
        embedding_provider=embedder,
        knowledge_store=store,
        clock=fake_clock,
        trace_id_factory=lambda: "trace-deterministic-001",
    )

    response = orchestrator.run("Simula 10.000 EUR en IE00BK5BQT80 a 20 años.")
    trace = response.trace

    assert trace.trace_id == "trace-deterministic-001"
    assert trace.actual_billed_cost_usd == Decimal("0.000000")
    assert trace.theoretical_cost_usd > Decimal("0.000000")
    assert trace.theoretical_cost_usd < Decimal("0.003000")

    assert len(trace.spans) == 5
    assert [s.step_name for s in trace.spans] == [
        str(AgentStateNode.INTENT_CLASSIFICATION_AND_GUARDRAIL),
        str(AgentStateNode.HYBRID_RETRIEVAL),
        str(AgentStateNode.DETERMINISTIC_TOOL_EXECUTION),
        str(AgentStateNode.STRUCTURED_ANSWER_SYNTHESIS),
        str(AgentStateNode.CITATION_AND_GROUNDING_VERIFICATION),
    ]
    assert [s.latency_ms for s in trace.spans] == [12.0, 4.0, 9.0, 15.0, 0.5]
    assert trace.total_latency_ms == 40.5

    # Verify per-tool telemetry
    assert len(trace.tool_calls) == 1
    assert trace.tool_calls[0].tool_name == "calculate_ter_drag"
    assert trace.tool_calls[0].latency_ms == 1.0
    assert trace.tool_calls[0].serialized_output["net_terminal_wealth"] == {
        "amount": "37136.27",
        "currency": "EUR",
    }

    # Verify hybrid retrieval score telemetry
    assert len(trace.retrieved_chunks) == 1
    chunk_tel = trace.retrieved_chunks[0]
    assert chunk_tel.chunk_id == "kid-vwce-costs-1"
    assert chunk_tel.isin == isin
    assert chunk_tel.rrf_score > 0.0
    assert chunk_tel.bm25_rank == 1
    assert chunk_tel.vector_rank == 1

    # Verify OpenTelemetry gen_ai.* export contract
    otel_dict = trace.to_otel_trace_dict()
    assert otel_dict["trace_id"] == "trace-deterministic-001"
    top_attrs = cast(dict[str, object], otel_dict["attributes"])
    assert top_attrs["gen_ai.system"] == "google_gemini"
    assert top_attrs["gen_ai.usage.total_tokens"] == trace.total_tokens
    assert top_attrs["aegis.trace.actual_billed_cost_usd"] == "0.000000"
    assert top_attrs["aegis.retrieval.chunk_count"] == 1
    assert top_attrs["aegis.tools.call_count"] == 1

    otel_spans = cast(list[dict[str, object]], otel_dict["spans"])
    first_span_attrs = cast(dict[str, object], otel_spans[0]["attributes"])
    assert first_span_attrs["gen_ai.operation.name"] == "chat"
    assert first_span_attrs["gen_ai.request.model"] == "gemini-2.5-flash"
    assert first_span_attrs["gen_ai.agent.step"] == str(
        AgentStateNode.INTENT_CLASSIFICATION_AND_GUARDRAIL
    )


def test_telemetry_domain_invariants_and_validation_guards() -> None:
    with pytest.raises(ValueError, match="latency_ms cannot be negative"):
        ToolCallTelemetry(
            tool_name="inspect_isin",
            normalized_arguments={},
            serialized_output={},
            latency_ms=-0.1,
        )

    with pytest.raises(ValueError, match="span_id cannot be empty"):
        StepTelemetrySpan(
            span_id="   ",
            step_name="HYBRID_RETRIEVAL",
            operation_name=GenAIOperationName.RETRIEVAL,
            latency_ms=1.0,
        )

    with pytest.raises(ValueError, match="step_name cannot be empty"):
        StepTelemetrySpan(
            span_id="span-1",
            step_name="   ",
            operation_name=GenAIOperationName.RETRIEVAL,
            latency_ms=1.0,
        )

    with pytest.raises(ValueError, match="latency_ms cannot be negative"):
        StepTelemetrySpan(
            span_id="span-1",
            step_name="HYBRID_RETRIEVAL",
            operation_name=GenAIOperationName.RETRIEVAL,
            latency_ms=-2.0,
        )

    valid_span = StepTelemetrySpan(
        span_id="span-1",
        step_name="INTENT",
        operation_name=GenAIOperationName.CHAT,
        latency_ms=5.0,
        token_usage=TokenUsage(
            input_tokens=10,
            output_tokens=5,
            total_tokens=15,
            model_name="gemini-2.5-flash",
        ),
    )

    with pytest.raises(ValueError, match="trace_id cannot be empty"):
        AgentExecutionTrace(
            trace_id="  ",
            spans=(valid_span,),
            total_latency_ms=5.0,
            total_input_tokens=10,
            total_output_tokens=5,
            total_tokens=15,
            theoretical_cost_usd=Decimal("0.000005"),
        )

    with pytest.raises(ValueError, match="total_latency_ms cannot be negative"):
        AgentExecutionTrace(
            trace_id="trace-1",
            spans=(valid_span,),
            total_latency_ms=-1.0,
            total_input_tokens=10,
            total_output_tokens=5,
            total_tokens=15,
            theoretical_cost_usd=Decimal("0.000005"),
        )

    with pytest.raises(ValueError, match="USD cost cannot be negative"):
        AgentExecutionTrace(
            trace_id="trace-1",
            spans=(valid_span,),
            total_latency_ms=5.0,
            total_input_tokens=10,
            total_output_tokens=5,
            total_tokens=15,
            theoretical_cost_usd=Decimal("-0.000001"),
        )

    with pytest.raises(ValueError, match="Token totals cannot be negative"):
        AgentExecutionTrace(
            trace_id="trace-1",
            spans=(valid_span,),
            total_latency_ms=5.0,
            total_input_tokens=-1,
            total_output_tokens=5,
            total_tokens=4,
            theoretical_cost_usd=Decimal("0.000005"),
        )

    with pytest.raises(
        ValueError,
        match="total_tokens must equal total_input_tokens \\+ total_output_tokens",
    ):
        AgentExecutionTrace(
            trace_id="trace-1",
            spans=(valid_span,),
            total_latency_ms=5.0,
            total_input_tokens=10,
            total_output_tokens=5,
            total_tokens=99,
            theoretical_cost_usd=Decimal("0.000005"),
        )
