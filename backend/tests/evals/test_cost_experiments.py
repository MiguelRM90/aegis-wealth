"""Offline unit & contract tests for Semantic Caching, Routing & Promotion Gates (Subtask 4.3).

Zero network calls, zero API keys, and zero LLM tokens are consumed.
"""

from __future__ import annotations

from collections.abc import Sequence
from decimal import Decimal
from pathlib import Path

import pytest
from evals.experiments import (
    PromotionVerdict,
    evaluate_promotion_gate,
    load_cost_optimization_suite,
    run_canonical_cost_optimization_experiments,
    save_cost_optimization_suite,
)
from evals.runner import build_seeded_eval_knowledge_store

from aegis_wealth.adapters.fakes import FakeEmbeddingAdapter, FakeLLMProviderAdapter
from aegis_wealth.application.agent_orchestrator import (
    AgentOrchestrator,
    AgentStateNode,
    IntentAndQueryPlan,
    IntentCategory,
    SourceCitation,
    SynthesizedAnswerDraft,
)
from aegis_wealth.application.cost_optimization import (
    AgentQueryPort,
    CachedAgentOrchestrator,
    SemanticResponseCache,
    SmallToLargeRoutingLLMAdapter,
    extract_query_entity_signature,
)
from aegis_wealth.application.ports import LLMProviderPort, TokenUsage, ToolCallRequest
from aegis_wealth.application.telemetry import ModelPricing
from aegis_wealth.domain.value_objects import Isin
from tests.contracts.port_contracts import (
    LLMProviderPortContractSuite,
    SampleExtractionSchema,
)


class TestSmallToLargeRoutingContract(LLMProviderPortContractSuite):
    """Verify `SmallToLargeRoutingLLMAdapter` passes `LLMProviderPortContractSuite`."""

    def make_configured_llm_adapter(self) -> LLMProviderPort:
        small = FakeLLMProviderAdapter(model_name="fake-gemini-2.5-flash-lite")
        large = FakeLLMProviderAdapter(model_name="fake-gemini-2.5-flash")
        sample = SampleExtractionSchema(isin="IE00B5BMR087", ter_percent="0.07")
        small.register_structured_response(sample)
        large.register_structured_response(sample)
        large.register_tool_response(
            tool_calls=[
                ToolCallRequest(
                    tool_name="inspect_isin",
                    arguments={"raw_code": "IE00B5BMR087"},
                )
            ]
        )
        return SmallToLargeRoutingLLMAdapter(small_llm=small, large_llm=large)


def test_entity_signature_normalizes_european_and_anglo_numbers_and_isolates_isins() -> None:
    sig_es = extract_query_entity_signature(
        "Simula 10.000,00 EUR durante 20 años al 7,00% en IE00B5BMR087 desde 2025-03-15"
    )
    sig_en = extract_query_entity_signature(
        "Calculate 10,000.00 EUR over 20 years at 7% in ie00b5bmr087 starting 2025-03-15"
    )
    sig_plain = extract_query_entity_signature(
        "Calcula 10000 euros a 20 años con 7% en IE00B5BMR087 fecha 2025-03-15"
    )
    assert sig_es == sig_en == sig_plain
    assert sig_es.isin_codes == ("IE00B5BMR087",)
    assert sig_es.iso_dates == ("2025-03-15",)
    assert sig_es.canonical_numbers == ("10000", "20", "7")

    # Changing capital or ISIN produces a distinct signature
    sig_20k = extract_query_entity_signature(
        "Simula 20.000,00 EUR durante 20 años al 7,00% en IE00B5BMR087 desde 2025-03-15"
    )
    sig_other_isin = extract_query_entity_signature(
        "Simula 10.000,00 EUR durante 20 años al 7,00% en LU1681048804 desde 2025-03-15"
    )
    assert sig_es != sig_20k
    assert sig_es != sig_other_isin


def test_small_to_large_routing_splits_calls_and_prices_each_tier_accurately() -> None:
    pricing = ModelPricing.gemini_tier_catalog()
    usages = (
        TokenUsage(
            input_tokens=1000,
            output_tokens=200,
            total_tokens=1200,
            model_name="gemini-2.5-flash-lite",
        ),
        TokenUsage(
            input_tokens=1000,
            output_tokens=200,
            total_tokens=1200,
            model_name="gemini-2.5-flash",
        ),
    )
    # flash-lite: (1000*0.075 + 200*0.30)/1e6 = 0.000135 USD
    # flash:      (1000*0.15  + 200*0.60)/1e6 = 0.000270 USD -> sum = 0.000405 USD
    mixed_cost = pricing.calculate_usages_theoretical_cost_usd(usages)
    assert mixed_cost == Decimal("0.000405")

    embedder = FakeEmbeddingAdapter(dimension=8)
    store = build_seeded_eval_knowledge_store(embedder)
    small = FakeLLMProviderAdapter(model_name="fake-gemini-2.5-flash-lite")
    large = FakeLLMProviderAdapter(model_name="fake-gemini-2.5-flash")
    router = SmallToLargeRoutingLLMAdapter(small_llm=small, large_llm=large)
    orch = AgentOrchestrator(
        llm_provider=router,
        embedding_provider=embedder,
        knowledge_store=store,
        pricing=pricing,
    )

    # Quantitative turn: State 1 -> small (1), State 3 Tools -> large (1), State 4 -> large (2)
    small.register_structured_response(
        IntentAndQueryPlan(
            intent=IntentCategory.QUANTITATIVE_TAX_SIMULATION,
            reasoning="TER simulation.",
            rewritten_query="IE00B5BMR087 TER",
            candidate_isin="IE00B5BMR087",
            requires_retrieval=False,
            requires_quantitative_tools=True,
        )
    )
    large.register_tool_response(
        tool_calls=(
            ToolCallRequest(
                tool_name="calculate_ter_drag",
                arguments={
                    "initial_capital_amount": "10000.00",
                    "annual_gross_return_rate": "0.07",
                    "annual_ter_rate": "0.0007",
                    "years": 20,
                },
            ),
        )
    )
    large.register_structured_response(
        SynthesizedAnswerDraft(answer_markdown="Resultado calculado.", citations=())
    )
    orch.run("Simula 10000 EUR al 7% con TER 0.07% a 20 años.")
    assert router.small_call_count == 1
    assert router.large_call_count == 2


def test_semantic_cache_hits_blocks_collisions_and_skips_unverified_responses() -> None:
    # Constant unit vector embedder so every query has cosine similarity 1.0, isolating
    # the deterministic entity/number guard and grounding verification checks!
    class _ConstantEmbedder:
        @property
        def dimension(self) -> int:
            return 4

        def embed_query(self, text: str) -> tuple[float, ...]:
            if not text.strip():
                raise ValueError("Cannot embed empty text.")
            return (0.5, 0.5, 0.5, 0.5)

        def embed_documents(self, texts: Sequence[str]) -> list[tuple[float, ...]]:
            return [self.embed_query(t) for t in texts]

    embedder = _ConstantEmbedder()
    store = build_seeded_eval_knowledge_store(embedder)
    llm = FakeLLMProviderAdapter()
    base_orch = AgentOrchestrator(
        llm_provider=llm,
        embedding_provider=embedder,
        knowledge_store=store,
    )
    cache = SemanticResponseCache(
        embedder=embedder,
        similarity_threshold=0.95,
        strict_entity_guard=True,
        max_entries=2,
    )
    cached_orch = CachedAgentOrchestrator(delegate=base_orch, cache=cache)
    assert isinstance(cached_orch, AgentQueryPort)

    # 1. Unverified hallucinated citation must NOT be stored in cache
    llm.register_structured_response(
        IntentAndQueryPlan(
            intent=IntentCategory.FACTUAL_KID_RETRIEVAL,
            reasoning="KID lookup.",
            rewritten_query="LU1681048804",
            candidate_isin="LU1681048804",
            requires_retrieval=True,
            requires_quantitative_tools=False,
        )
    )
    llm.register_structured_response(
        SynthesizedAnswerDraft(
            answer_markdown="Hallucinated citation.",
            citations=(
                SourceCitation(
                    document_id="non-existent-doc-id",
                    isin=Isin(value="LU1681048804"),
                    section_id="fake-sec",
                    section_heading="Fake",
                    page_number=99,
                ),
            ),
        )
    )
    unverified_resp = cached_orch.run("Consulta KID de LU1681048804")
    assert unverified_resp.grounding_report.grounding_verified is False
    assert cache.size == 0

    # 2. Verified response IS stored, paraphrase hits at 0 tokens, and number change is blocked
    llm.register_structured_response(
        SynthesizedAnswerDraft(
            answer_markdown="TER oficial 0,15%.",
            citations=(
                SourceCitation(
                    document_id="kid-lu1681048804",
                    isin=Isin(value="LU1681048804"),
                    section_id="product_and_costs",
                    section_heading="¿Qué es este producto? / ¿Cuáles son los costes?",
                    page_number=1,
                ),
            ),
        )
    )
    first_ok = cached_orch.run("¿Cuál es el TER de LU1681048804?")
    assert first_ok.total_tokens > 0
    assert cache.size == 1

    # Paraphrase with same ISIN -> CACHE HIT (0 tokens, $0.000000)
    hit_resp = cached_orch.run("Dime los gastos corrientes anuales del ETF LU1681048804")
    assert hit_resp.total_tokens == 0
    assert hit_resp.trace.theoretical_cost_usd == Decimal("0.000000")
    assert AgentStateNode.SEMANTIC_CACHE_HIT in hit_resp.visited_states
    assert cache.hit_count == 1

    # Different ISIN (even with cosine similarity == 1.0!) -> BLOCKED by entity guard!
    llm.register_structured_response(
        IntentAndQueryPlan(
            intent=IntentCategory.REGULATORY_TAX_EDUCATION,
            reasoning="Education.",
            rewritten_query="Art 94",
            requires_retrieval=False,
            requires_quantitative_tools=False,
        )
    )
    llm.register_structured_response(
        SynthesizedAnswerDraft(answer_markdown="Explicación Art 94.", citations=())
    )
    miss_resp = cached_orch.run("¿Cuál es el TER de IE00B5BMR087?")
    assert miss_resp.total_tokens > 0
    assert cache.guard_blocked_count == 1
    assert cache.size == 2

    # Third distinct entry evicts oldest entry when max_entries == 2
    cached_orch.run("Explica el artículo 33.5 LIRPF")
    assert cache.size == 2

    with pytest.raises(ValueError, match="similarity_threshold must be in"):
        SemanticResponseCache(embedder=embedder, similarity_threshold=0.0)
    with pytest.raises(ValueError, match="max_entries must be a positive integer"):
        SemanticResponseCache(embedder=embedder, max_entries=0)


def test_canonical_cost_optimization_experiments_and_promotion_gate(tmp_path: Path) -> None:
    suite = run_canonical_cost_optimization_experiments()
    assert len(suite.experiments) == 4
    by_id = {exp.experiment_id: exp for exp in suite.experiments}

    # 1. Calibrated Small-to-Large Routing -> KEEP (100% accuracy + real cost savings)
    exp1 = by_id["exp-01-small-to-large-routing"]
    assert exp1.verdict == PromotionVerdict.KEEP
    assert exp1.rejection_reasons == ()
    assert exp1.candidate_kpis.overall_pass_rate == Decimal("1.0000")
    assert exp1.cost_reduction_pct > Decimal("15.00")

    # 2. Uncalibrated Small-Only Routing -> REJECT (breaks multi-step tax math accuracy)
    exp2 = by_id["exp-02-small-only-uncalibrated"]
    assert exp2.verdict == PromotionVerdict.REJECT
    assert exp2.candidate_kpis.mathematical_and_tool_accuracy < Decimal("1.0000")
    assert any("Mathematical/tool accuracy dropped" in r for r in exp2.rejection_reasons)

    # 3. Naive Unguarded Semantic Cache -> REJECT (poisons 20,000 EUR & swapped ISIN cases!)
    exp3 = by_id["exp-03-naive-vector-semantic-cache"]
    assert exp3.verdict == PromotionVerdict.REJECT
    assert exp3.candidate_kpis.overall_pass_rate < Decimal("1.0000")
    assert len(exp3.rejection_reasons) >= 1

    # 4. Entity-Guarded Semantic Cache + Routing -> KEEP (100% accuracy + highest savings!)
    exp4 = by_id["exp-04-entity-guarded-cache-plus-routing"]
    assert exp4.verdict == PromotionVerdict.KEEP
    assert exp4.rejection_reasons == ()
    assert exp4.candidate_kpis.overall_pass_rate == Decimal("1.0000")
    assert exp4.candidate_kpis.mathematical_and_tool_accuracy == Decimal("1.0000")
    assert exp4.candidate_kpis.compliance_refusal_accuracy == Decimal("1.0000")
    assert exp4.cost_reduction_pct > Decimal("35.00")

    # Verify efficiency-gain requirement rejects a no-op candidate with 0% savings & 0ms gain
    noop_report = evaluate_promotion_gate(
        experiment_id="exp-noop",
        title="Identical Baseline Copy",
        strategy_description="No optimization applied.",
        baseline_kpis=exp1.baseline_kpis,
        candidate_kpis=exp1.baseline_kpis,
    )
    assert noop_report.verdict == PromotionVerdict.REJECT
    assert any("neither a unit-cost reduction" in r for r in noop_report.rejection_reasons)

    # Round-trip JSON persistence
    out_file = tmp_path / "experiments" / "cost_suite.json"
    save_cost_optimization_suite(suite, out_file)
    reloaded = load_cost_optimization_suite(out_file)
    assert reloaded == suite
