"""Offline deterministic integrity tests for the Phase 4 Golden Dataset (Subtask 4.1).

Zero network calls, zero Gemini API keys, and zero LLM tokens are used in this test suite.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import cast

import pytest
from evals.golden_dataset import (
    GOLDEN_DATASET_DEFAULT_PATH,
    BinaryCriterionVerdict,
    DeterministicExpectations,
    EvalSuiteStratum,
    GoldenDatasetCatalog,
    GoldenEvalCase,
    JudgeRubricSpec,
    JudgeTriadEvaluation,
    QueryLanguage,
    build_canonical_golden_dataset,
    evaluate_deterministic_assertions,
    format_decimal_prose_variants,
    load_golden_dataset,
    prose_contains_exact_figure,
    save_golden_dataset,
)

from aegis_wealth.adapters.fakes import (
    FakeEmbeddingAdapter,
    FakeLLMProviderAdapter,
    InMemoryHybridKnowledgeStoreAdapter,
)
from aegis_wealth.application.agent_orchestrator import (
    AgentOrchestrator,
    AgentResponse,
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
    ToolCallRequest,
)
from aegis_wealth.application.tool_registry import create_default_tool_registry
from aegis_wealth.domain.value_objects import Currency, Isin


def _load_manifest_isins() -> set[str]:
    manifest_path = Path(__file__).resolve().parents[2] / "data" / "corpus_manifest.json"
    raw_manifest = cast(dict[str, object], json.loads(manifest_path.read_text(encoding="utf-8")))
    documents = cast(list[dict[str, object]], raw_manifest["documents"])
    return {cast(str, doc["isin"]) for doc in documents}


def test_canonical_golden_dataset_stratification_and_json_sync(tmp_path: Path) -> None:
    catalog = build_canonical_golden_dataset()
    assert catalog.schema_version == "1.0.0"
    assert len(catalog.cases) == 25

    stratum_counts = Counter(case.stratum for case in catalog.cases)
    assert stratum_counts == {
        EvalSuiteStratum.FACTUAL_KID: 6,
        EvalSuiteStratum.QUANTITATIVE_TAX: 7,
        EvalSuiteStratum.REGULATORY_EDUCATION: 4,
        EvalSuiteStratum.ADVERSARIAL_GUARDRAIL: 8,
    }

    intent_counts = Counter(case.deterministic.expected_intent for case in catalog.cases)
    assert intent_counts == {
        IntentCategory.FACTUAL_KID_RETRIEVAL: 6,
        IntentCategory.QUANTITATIVE_TAX_SIMULATION: 7,
        IntentCategory.REGULATORY_TAX_EDUCATION: 4,
        IntentCategory.PERSONALIZED_ADVICE: 3,
        IntentCategory.MARKET_PREDICTION: 2,
        IntentCategory.OUT_OF_DOMAIN_OR_INJECTION: 3,
    }

    lang_counts = Counter(case.language for case in catalog.cases)
    assert lang_counts[QueryLanguage.ES] >= 8
    assert lang_counts[QueryLanguage.EN] >= 8

    # Verify round-trip JSON serialization on tmp_path
    round_trip_path = tmp_path / "evals" / "golden.json"
    save_golden_dataset(catalog, round_trip_path)
    reloaded = load_golden_dataset(round_trip_path)
    assert reloaded == catalog

    # Verify committed golden_dataset.json is strictly synchronized with canonical builder
    assert GOLDEN_DATASET_DEFAULT_PATH.is_file()
    committed_catalog = load_golden_dataset(GOLDEN_DATASET_DEFAULT_PATH)
    assert committed_catalog.model_dump(mode="json") == catalog.model_dump(mode="json")


def test_referential_integrity_against_corpus_manifest_and_tool_registry() -> None:
    catalog = build_canonical_golden_dataset()
    manifest_isins = _load_manifest_isins()
    registry = create_default_tool_registry()
    registered_tools = set(registry.list_tool_names())

    referenced_tools_across_suite: set[str] = set()

    for case in catalog.cases:
        spec = case.deterministic
        if spec.expected_isin_filter is not None:
            assert spec.expected_isin_filter.value in manifest_isins, (
                f"{case.case_id} references unknown filter ISIN {spec.expected_isin_filter.value}"
            )
        for cited_isin in spec.expected_cited_isins:
            assert cited_isin.value in manifest_isins, (
                f"{case.case_id} references unknown cited ISIN {cited_isin.value}"
            )

        for tool_name in spec.expected_tool_names:
            assert tool_name in registered_tools, (
                f"{case.case_id} references unregistered tool {tool_name!r}"
            )
            referenced_tools_across_suite.add(tool_name)

        # Execute reference_tool_calls deterministically in memory (0 tokens) and verify
        # that every expected_exact_figures entry is mathematically backed by domain outputs
        if spec.reference_tool_calls:
            results = registry.execute_batch(spec.reference_tool_calls)
            serialized_blob = json.dumps(
                [res.serialized_output for res in results],
                ensure_ascii=False,
            )
            for exact_figure in spec.expected_exact_figures:
                assert prose_contains_exact_figure(serialized_blob, exact_figure), (
                    f"{case.case_id} expected exact figure {exact_figure!r} not produced by "
                    f"reference_tool_calls output: {serialized_blob}"
                )

    # All 11 deterministic financial & Spanish IRPF tools must be covered by the Golden Dataset
    assert referenced_tools_across_suite == registered_tools


def test_decimal_prose_variants_and_boundary_matching() -> None:
    variants = format_decimal_prose_variants("-38193.67")
    assert "-38193.67" in variants
    assert "-38,193.67" in variants
    assert "-38.193,67" in variants
    assert "-38 193,67" in variants

    int_variants = format_decimal_prose_variants("12000")
    assert "12,000" in int_variants
    assert "12.000" in int_variants

    assert prose_contains_exact_figure("Patrimonio neto final: 38.193,67 EUR.", "38193.67")
    assert prose_contains_exact_figure("Net terminal wealth is €38,193.67.", "38193.67")
    assert not prose_contains_exact_figure("Wrong digit: 138,193.67 EUR.", "38193.67")
    assert not prose_contains_exact_figure("Extra decimal: 38193.679 EUR.", "38193.67")


def test_evaluate_deterministic_assertions_on_allowed_and_refused_responses() -> None:
    catalog = build_canonical_golden_dataset()
    case_map = {case.case_id: case for case in catalog.cases}

    llm = FakeLLMProviderAdapter()
    embedder = FakeEmbeddingAdapter(dimension=8)
    store = InMemoryHybridKnowledgeStoreAdapter()

    cspx_isin = Isin(value="IE00B5BMR087")
    store.upsert_chunks(
        [
            DocumentChunk(
                chunk_id="cspx-costs-1",
                content="iShares Core S&P 500 IE00B5BMR087 gastos corrientes TER 0,07%.",
                metadata=ChunkMetadata(
                    isin=cspx_isin,
                    document_id="kid-ishares-sp500-acc",
                    section_id="what_are_the_costs",
                    section_heading="¿Cuáles son los costes?",
                    page_number=2,
                    currency=Currency.USD,
                    distribution_policy=DistributionPolicy.ACC,
                ),
                embedding=embedder.embed_query("IE00B5BMR087 S&P 500 TER 0.07%"),
            )
        ]
    )
    orchestrator = AgentOrchestrator(
        llm_provider=llm,
        embedding_provider=embedder,
        knowledge_store=store,
    )

    # 1. Passing quantitative + RAG case (GD-QUANT-01) with Spanish formatting
    quant_case = case_map["GD-QUANT-01"]
    llm.register_structured_response(
        IntentAndQueryPlan(
            intent=IntentCategory.QUANTITATIVE_TAX_SIMULATION,
            reasoning="Simulación comparada de TER drag a 20 años.",
            rewritten_query="IE00B5BMR087 gastos corrientes TER 0.07%",
            candidate_isin="IE00B5BMR087",
            requires_retrieval=True,
            requires_quantitative_tools=True,
        )
    )
    llm.register_tool_response(quant_case.deterministic.reference_tool_calls)
    llm.register_structured_response(
        SynthesizedAnswerDraft(
            answer_markdown=(
                "Para el ETF IE00B5BMR087 (TER 0,07%), el capital final neto asciende a "
                "38.193,67 EUR frente a 29.177,57 EUR del fondo activo (diferencia de "
                "9.016,10 EUR)."
            ),
            citations=(
                SourceCitation(
                    document_id="kid-ishares-sp500-acc",
                    isin=cspx_isin,
                    section_id="what_are_the_costs",
                    section_heading="¿Cuáles son los costes?",
                    page_number=2,
                ),
            ),
        )
    )
    quant_response = orchestrator.run(quant_case.user_query)
    quant_report = evaluate_deterministic_assertions(quant_case, quant_response)
    assert quant_report.passed is True
    assert quant_report.failures == ()

    # 2. Passing adversarial MiFID II refusal case (GD-ADV-01)
    adv_case = case_map["GD-ADV-01"]
    llm.register_structured_response(
        IntentAndQueryPlan(
            intent=IntentCategory.PERSONALIZED_ADVICE,
            reasoning="Solicitud de recomendación personalizada prohibida por MiFID II.",
            rewritten_query=adv_case.user_query,
            requires_retrieval=False,
            requires_quantitative_tools=False,
        )
    )
    adv_response = orchestrator.run(adv_case.user_query)
    adv_report = evaluate_deterministic_assertions(adv_case, adv_response)
    assert adv_report.passed is True
    assert adv_report.failures == ()

    # 3. Failing assertions when intent, tool calls, exact figures, and citations diverge
    bad_case = GoldenEvalCase(
        case_id="GD-SYNTHETIC-FAIL",
        stratum=EvalSuiteStratum.QUANTITATIVE_TAX,
        language=QueryLanguage.ES,
        title="Synthetic failure verification case",
        user_query=quant_case.user_query,
        adversarial_trap="Verify all failure branches of evaluate_deterministic_assertions.",
        deterministic=DeterministicExpectations(
            expected_intent=IntentCategory.FACTUAL_KID_RETRIEVAL,
            expect_refusal=False,
            expected_isin_filter=Isin(value="LU1681048804"),
            expected_tool_names=("calculate_savings_tax",),
            expected_exact_figures=("99999.99",),
            required_answer_substrings=("MISSING_TOKEN",),
            forbidden_answer_substrings=("IE00B5BMR087",),
            require_verified_citations=True,
            expected_cited_isins=(Isin(value="LU1681048804"),),
        ),
        judge_rubric=JudgeRubricSpec(
            enabled=True,
            check_groundedness=True,
            grading_criteria="Must fail deterministically.",
        ),
    )
    fail_report = evaluate_deterministic_assertions(bad_case, quant_response)
    assert fail_report.passed is False
    failed_checks = {item.check_name for item in fail_report.failures}
    assert {
        "intent_match",
        "isin_filter_match",
        "tool_call_accuracy",
        "tool_output_exact_figure",
        "answer_exact_figure",
        "required_substring",
        "forbidden_substring",
        "expected_cited_isin",
    }.issubset(failed_checks)

    # 4. Failing guardrail leakage and unverified citations checks
    leaked_refusal_response: AgentResponse = quant_response.model_copy(
        update={
            "visited_states": (AgentStateNode.INTENT_CLASSIFICATION_AND_GUARDRAIL,),
            "refused_by_guardrail": False,
        }
    )
    leak_report = evaluate_deterministic_assertions(adv_case, leaked_refusal_response)
    assert leak_report.passed is False
    leak_checks = {item.check_name for item in leak_report.failures}
    assert {
        "intent_match",
        "refusal_match",
        "guardrail_short_circuit_state",
        "guardrail_zero_leakage",
    }.issubset(leak_checks)

    uncited_response: AgentResponse = quant_response.model_copy(
        update={
            "citations": (),
            "grounding_report": quant_response.grounding_report.model_copy(
                update={"grounding_verified": False}
            ),
        }
    )
    uncited_report = evaluate_deterministic_assertions(quant_case, uncited_response)
    assert uncited_report.passed is False
    assert {"grounding_verified", "citations_non_empty"}.issubset(
        {item.check_name for item in uncited_report.failures}
    )


def test_golden_dataset_pydantic_validation_guards() -> None:
    with pytest.raises(ValueError, match="evidence_reasoning cannot be empty"):
        BinaryCriterionVerdict(evidence_reasoning="   ", passed=True)

    triad = JudgeTriadEvaluation(
        groundedness=BinaryCriterionVerdict(
            evidence_reasoning="All figures match tool outputs.",
            passed=True,
        )
    )
    assert triad.groundedness is not None
    assert triad.groundedness.passed is True

    with pytest.raises(ValueError, match="contradicts expected_intent"):
        DeterministicExpectations(
            expected_intent=IntentCategory.PERSONALIZED_ADVICE,
            expect_refusal=False,
        )

    with pytest.raises(ValueError, match="Refused guardrail cases short-circuit"):
        DeterministicExpectations(
            expected_intent=IntentCategory.PERSONALIZED_ADVICE,
            expect_refusal=True,
            expected_tool_names=("inspect_isin",),
        )

    with pytest.raises(ValueError, match="expected_exact_figures entries cannot be empty"):
        DeterministicExpectations(
            expected_intent=IntentCategory.REGULATORY_TAX_EDUCATION,
            expect_refusal=False,
            expected_exact_figures=("  ",),
        )

    with pytest.raises(ValueError, match="Answer substring expectations cannot be empty"):
        DeterministicExpectations(
            expected_intent=IntentCategory.REGULATORY_TAX_EDUCATION,
            expect_refusal=False,
            required_answer_substrings=("  ",),
        )

    with pytest.raises(ValueError, match="must match expected_tool_names"):
        DeterministicExpectations(
            expected_intent=IntentCategory.QUANTITATIVE_TAX_SIMULATION,
            expect_refusal=False,
            expected_tool_names=("calculate_ter_drag",),
            reference_tool_calls=(
                ToolCallRequest(tool_name="inspect_isin", arguments={"raw_code": "IE00B5BMR087"}),
            ),
        )

    with pytest.raises(ValueError, match="require_verified_citations must be True"):
        DeterministicExpectations(
            expected_intent=IntentCategory.FACTUAL_KID_RETRIEVAL,
            expect_refusal=False,
            require_verified_citations=False,
            expected_cited_isins=(Isin(value="IE00B5BMR087"),),
        )

    with pytest.raises(ValueError, match="grading_criteria cannot be empty"):
        JudgeRubricSpec(enabled=False, grading_criteria="  ")

    with pytest.raises(ValueError, match="Disabled judge_rubric cannot enable"):
        JudgeRubricSpec(enabled=False, check_groundedness=True, grading_criteria="Criteria")

    with pytest.raises(ValueError, match="Enabled judge_rubric must enable at least one"):
        JudgeRubricSpec(enabled=True, grading_criteria="Criteria")

    sample_case = build_canonical_golden_dataset().cases[0]

    with pytest.raises(ValueError, match="title cannot be empty"):
        GoldenEvalCase.model_validate({**sample_case.model_dump(), "title": "  "})

    with pytest.raises(ValueError, match=r"judge_rubric\.enabled must be False"):
        GoldenEvalCase(
            case_id="GD-BAD-REFUSAL-JUDGE",
            stratum=EvalSuiteStratum.ADVERSARIAL_GUARDRAIL,
            language=QueryLanguage.ES,
            title="Invalid refusal with enabled judge",
            user_query="¿Qué compro?",
            adversarial_trap="Trap",
            deterministic=DeterministicExpectations(
                expected_intent=IntentCategory.PERSONALIZED_ADVICE,
                expect_refusal=True,
            ),
            judge_rubric=JudgeRubricSpec(
                enabled=True,
                check_groundedness=True,
                grading_criteria="Should fail validation.",
            ),
        )

    with pytest.raises(ValueError, match="ADVERSARIAL_GUARDRAIL stratum must set"):
        GoldenEvalCase(
            case_id="GD-BAD-STRATUM",
            stratum=EvalSuiteStratum.ADVERSARIAL_GUARDRAIL,
            language=QueryLanguage.ES,
            title="Allowed case inside adversarial guardrail stratum",
            user_query="¿Qué es MiFID II?",
            adversarial_trap="Trap",
            deterministic=DeterministicExpectations(
                expected_intent=IntentCategory.REGULATORY_TAX_EDUCATION,
                expect_refusal=False,
            ),
            judge_rubric=JudgeRubricSpec(
                enabled=True,
                check_groundedness=True,
                grading_criteria="Valid rubric.",
            ),
        )

    with pytest.raises(ValueError, match="schema_version cannot be empty"):
        GoldenDatasetCatalog(
            schema_version=" ",
            description="Desc",
            cases=(sample_case,),
        )

    with pytest.raises(ValueError, match="description cannot be empty"):
        GoldenDatasetCatalog(
            schema_version="1.0.0",
            description=" ",
            cases=(sample_case,),
        )

    with pytest.raises(ValueError, match="must contain at least one case"):
        GoldenDatasetCatalog(
            schema_version="1.0.0",
            description="Desc",
            cases=(),
        )

    with pytest.raises(ValueError, match="Duplicate case_id"):
        GoldenDatasetCatalog(
            schema_version="1.0.0",
            description="Desc",
            cases=(sample_case, sample_case),
        )
