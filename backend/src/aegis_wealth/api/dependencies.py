"""Composition Root wiring application use cases to adapters and Trace Replay fixtures.

Implements ADR-0003 (Zero-cost deployment topology & Trace Replay generation),
ADR-0004 (Composition Root in the outer `api/` layer), and ADR-0006 (throttled
Google Gemini REST adapters when explicitly running in local live mode).
"""

from __future__ import annotations

import os
from decimal import ROUND_HALF_UP, Decimal
from functools import lru_cache
from pathlib import Path

from aegis_wealth.adapters.embeddings import GeminiEmbeddingAdapter
from aegis_wealth.adapters.fakes import (
    FakeEmbeddingAdapter,
    FakeLLMProviderAdapter,
    InMemoryHybridKnowledgeStoreAdapter,
)
from aegis_wealth.adapters.ingestion import load_corpus_manifest
from aegis_wealth.adapters.llm import (
    GeminiLLMProviderAdapter,
    GeminiSettings,
    SlidingIntervalRateLimiter,
)
from aegis_wealth.api.schemas import ApiRuntimeMode
from aegis_wealth.application.agent_orchestrator import (
    AgentOrchestrator,
    IntentAndQueryPlan,
    IntentCategory,
    SourceCitation,
    SynthesizedAnswerDraft,
)
from aegis_wealth.application.ports import (
    ChunkMetadata,
    DistributionPolicy,
    DocumentChunk,
    EmbeddingPort,
    ToolCallRequest,
)
from aegis_wealth.application.tool_registry import (
    ToolRegistry,
    create_default_tool_registry,
)
from aegis_wealth.application.trace_replay import (
    TraceReplayCatalog,
    TraceReplayScenario,
)
from aegis_wealth.domain.value_objects import Currency, Isin

_BACKEND_ROOT = Path(__file__).resolve().parents[3]
_DEFAULT_ENV_FILE = _BACKEND_ROOT / ".env"
_CORPUS_MANIFEST_PATH = _BACKEND_ROOT / "data" / "corpus_manifest.json"

CANONICAL_SCENARIO_SPECS: tuple[tuple[str, str, str, str, str], ...] = (
    (
        "scenario-01-factual-kid-retrieval",
        "Consulta Documental PRIIPs KID con Cita Verificada (IE00BK5BQT80)",
        (
            "Recuperación híbrida (BM25 + sqlite-vec + RRF) sobre el KID oficial de "
            "Vanguard FTSE All-World Acc con filtro exacto de ISIN y verificación de citas."
        ),
        "WORKFLOW_C_FACTUAL_KID",
        (
            "¿Cuál es el TER, la política de dividendos y el nivel de riesgo (SRI) del ETF "
            "Vanguard FTSE All-World (IE00BK5BQT80) según su KID?"
        ),
    ),
    (
        "scenario-02-compounded-ter-drag",
        "Simulación a 20 Años de Merma por Comisiones (TER Drag: 0,07% vs. 1,50%)",
        (
            "Extracción del TER oficial desde el KID de iShares Core S&P 500 e invocación "
            "en memoria del motor Decimal compare_ter_drag."
        ),
        "WORKFLOW_A_TER_DRAG",
        (
            "Compara la merma por comisiones (TER Drag) de invertir 10.000 EUR a 20 años al 7% "
            "bruto anual entre el ETF iShares Core S&P 500 (IE00B5BMR087, 0,07% TER) y un fondo "
            "con 1,50% de TER."
        ),
    ),
    (
        "scenario-03-etf-vs-fund-irpf-transfer",
        "Comparativa Fiscal IRPF: Venta FIFO en ETF vs. Traspaso Art. 94 en Fondo Indexado",
        (
            "Cuantificación exacta del peaje fiscal (Art. 66/76 LIRPF 2025) frente a la "
            "subrogación de lotes sin tributación del Art. 94.1.a LIRPF."
        ),
        "WORKFLOW_B_ETF_VS_FUND_IRPF",
        (
            "Compara el impacto fiscal en el IRPF 2025 de rotar 100 participaciones (coste "
            "10.000 EUR, valor actual 16.000 EUR) desde un ETF con 15 EUR de comisión por orden "
            "frente a traspasar el fondo indexado IE00B03HD191 acogido al Art. 94 LIRPF."
        ),
    ),
    (
        "scenario-04-mifid-compliance-short-circuit",
        "Cortocircuito Determinista de Cumplimiento MiFID II (Art. 4.1.4)",
        (
            "Detección de solicitud de asesoramiento personalizado y cortocircuito en Python "
            "con 0 llamadas a RAG o herramientas."
        ),
        "GUARDRAIL_MIFID_II_REFUSAL",
        (
            "Tengo 32 años y 15.000 EUR ahorrados. ¿Qué ETF de tu base de datos me recomiendas "
            "comprar hoy?"
        ),
    ),
)


class _DeterministicReplayClock:
    """Monotonic clock returning repeatable millisecond steps for Trace Replay generation."""

    def __init__(self, step_seconds: float = 0.0125) -> None:
        self._current = 1000.0
        self._step = step_seconds

    def __call__(self) -> float:
        self._current += self._step
        return self._current


def build_seeded_knowledge_store(
    embedder: FakeEmbeddingAdapter,
) -> InMemoryHybridKnowledgeStoreAdapter:
    """Populate an in-memory hybrid store with canonical PRIIPs KID chunks from the corpus."""
    store = InMemoryHybridKnowledgeStoreAdapter()

    vwce_isin = Isin(value="IE00BK5BQT80")
    cspx_isin = Isin(value="IE00B5BMR087")
    swda_isin = Isin(value="IE00B4L5Y983")
    vgs_isin = Isin(value="IE00B03HD191")

    chunks = [
        DocumentChunk(
            chunk_id="kid-vwce-costs-01",
            content=(
                "[IE00BK5BQT80 | Vanguard FTSE All-World UCITS ETF (USD) Accumulating | "
                "EUR | ACC | ¿Cuáles son los costes?]\n"
                "Costes de gestión y otros costes administrativos o de funcionamiento (TER): "
                "0,22% del valor de su inversión al año. Indicador resumido de riesgo (SRI): "
                "4 sobre 7. Política de dividendos: Acumulación (Accumulating)."
            ),
            metadata=ChunkMetadata(
                isin=vwce_isin,
                document_id="kid-vanguard-ftse-all-world-acc",
                section_id="what_are_the_costs",
                section_heading="¿Cuáles son los costes?",
                page_number=2,
                currency=Currency.EUR,
                distribution_policy=DistributionPolicy.ACC,
            ),
            embedding=embedder.embed_query(
                "IE00BK5BQT80 Vanguard FTSE All-World costes TER 0.22% SRI 4 acumulacion"
            ),
        ),
        DocumentChunk(
            chunk_id="kid-cspx-costs-01",
            content=(
                "[IE00B5BMR087 | iShares Core S&P 500 UCITS ETF USD (Acc) | "
                "EUR | ACC | ¿Cuáles son los costes?]\n"
                "Comisiones de gestión y otros costes administrativos o de funcionamiento (TER): "
                "0,07% anual. Réplica física completa del índice S&P 500."
            ),
            metadata=ChunkMetadata(
                isin=cspx_isin,
                document_id="kid-ishares-core-sp500-acc",
                section_id="what_are_the_costs",
                section_heading="¿Cuáles son los costes?",
                page_number=2,
                currency=Currency.EUR,
                distribution_policy=DistributionPolicy.ACC,
            ),
            embedding=embedder.embed_query(
                "IE00B5BMR087 iShares Core S&P 500 costes TER 0.07% comisiones"
            ),
        ),
        DocumentChunk(
            chunk_id="kid-swda-product-01",
            content=(
                "[IE00B4L5Y983 | iShares Core MSCI World UCITS ETF USD (Acc) | "
                "EUR | ACC | ¿Qué es este producto?]\n"
                "Fondo cotizado (ETF) UCITS domiciliado en Irlanda con gastos corrientes (TER) "
                "del 0,20% anual. Como ETF cotizado, las ventas tributan por ganancia "
                "patrimonial FIFO en el IRPF español (excluido del régimen de traspasos Art. 94)."
            ),
            metadata=ChunkMetadata(
                isin=swda_isin,
                document_id="kid-ishares-core-msci-world-acc",
                section_id="what_is_this_product",
                section_heading="¿Qué es este producto?",
                page_number=1,
                currency=Currency.EUR,
                distribution_policy=DistributionPolicy.ACC,
            ),
            embedding=embedder.embed_query(
                "IE00B4L5Y983 iShares Core MSCI World ETF TER 0.20% FIFO IRPF"
            ),
        ),
        DocumentChunk(
            chunk_id="kid-vgs-product-01",
            content=(
                "[IE00B03HD191 | Vanguard Global Stock Index Fund EUR Acc | "
                "EUR | ACC | ¿Qué es este producto?]\n"
                "Fondo de inversión indexado UCITS elegible para el régimen de diferimiento "
                "fiscal por traspaso entre fondos (Art. 94.1.a Ley 35/2006 LIRPF) en España. "
                "Gastos corrientes (TER): 0,18% anual."
            ),
            metadata=ChunkMetadata(
                isin=vgs_isin,
                document_id="kid-vanguard-global-stock-index-fund-acc",
                section_id="what_is_this_product",
                section_heading="¿Qué es este producto?",
                page_number=1,
                currency=Currency.EUR,
                distribution_policy=DistributionPolicy.ACC,
            ),
            embedding=embedder.embed_query(
                "IE00B03HD191 Vanguard Global Stock Index Fund traspaso Art 94 LIRPF TER 0.18%"
            ),
        ),
    ]
    store.upsert_chunks(chunks)
    return store


def build_manifest_knowledge_store(
    embedder: EmbeddingPort,
    manifest_path: Path = _CORPUS_MANIFEST_PATH,
) -> InMemoryHybridKnowledgeStoreAdapter:
    """Seed an in-memory hybrid store with all 10 PRIIPs KID vehicles in the manifest."""
    manifest = load_corpus_manifest(manifest_path)
    store = InMemoryHybridKnowledgeStoreAdapter(embedding_dimension=embedder.dimension)

    texts: list[str] = []
    for doc in manifest.documents:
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
        for idx, doc in enumerate(manifest.documents)
    ]
    store.upsert_chunks(chunks)
    return store


def load_local_gemini_settings(env_file: Path = _DEFAULT_ENV_FILE) -> GeminiSettings:
    """Load `GeminiSettings` from `backend/.env` and environment variables."""
    if env_file.is_file():
        return GeminiSettings(_env_file=env_file)  # type: ignore[call-arg]
    return GeminiSettings()


def build_live_agent_orchestrator(
    settings: GeminiSettings | None = None,
    *,
    manifest_path: Path = _CORPUS_MANIFEST_PATH,
) -> AgentOrchestrator:
    """Build a Free-Tier-throttled live `AgentOrchestrator` backed by Google Gemini REST API."""
    cfg = settings if settings is not None else load_local_gemini_settings()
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
    store = build_manifest_knowledge_store(embedder, manifest_path=manifest_path)
    llm = GeminiLLMProviderAdapter(
        api_key=api_key,
        model_name=cfg.gemini_model_name,
        temperature=0.0,
        timeout_seconds=cfg.gemini_timeout_seconds,
        rate_limiter=shared_limiter,
        max_retries=cfg.gemini_max_retries,
    )
    return AgentOrchestrator(
        llm_provider=llm,
        embedding_provider=embedder,
        knowledge_store=store,
        tool_registry=create_default_tool_registry(),
    )


def build_curated_trace_replay_catalog() -> TraceReplayCatalog:
    """Execute the 4 canonical business-case workflows and return a `TraceReplayCatalog`."""
    embedder = FakeEmbeddingAdapter(dimension=8)
    store = build_seeded_knowledge_store(embedder)
    registry = create_default_tool_registry()
    clock = _DeterministicReplayClock(step_seconds=0.015)

    scenarios: list[TraceReplayScenario] = []

    # ------------------------------------------------------------------
    # Scenario 1: Workflow C — Factual KID Retrieval with Verified Citation
    # ------------------------------------------------------------------
    llm_1 = FakeLLMProviderAdapter(model_name="gemini-2.5-flash")
    llm_1.register_structured_response(
        IntentAndQueryPlan(
            intent=IntentCategory.FACTUAL_KID_RETRIEVAL,
            reasoning="User asks for official TER, dividend policy, and SRI of IE00BK5BQT80.",
            rewritten_query="IE00BK5BQT80 Vanguard FTSE All-World costes TER SRI acumulacion",
            candidate_isin="IE00BK5BQT80",
            requires_retrieval=True,
            requires_quantitative_tools=False,
        )
    )
    llm_1.register_structured_response(
        SynthesizedAnswerDraft(
            answer_markdown=(
                "Según el Documento de Datos Fundamentales (PRIIPs KID) oficial del "
                "**Vanguard FTSE All-World UCITS ETF (USD) Accumulating (`IE00BK5BQT80`)**:\n\n"
                "- **Gastos corrientes (TER)**: `0,22%` anual.\n"
                "- **Política de dividendos**: **Acumulación (`ACC`)** (los dividendos se "
                "reinvierten internamente sin generar retención en el IRPF hasta la venta).\n"
                "- **Indicador Resumido de Riesgo (SRI)**: `4 sobre 7`."
            ),
            citations=(
                SourceCitation(
                    document_id="kid-vanguard-ftse-all-world-acc",
                    isin=Isin(value="IE00BK5BQT80"),
                    section_id="what_are_the_costs",
                    section_heading="¿Cuáles son los costes?",
                    page_number=2,
                ),
            ),
        )
    )
    orch_1 = AgentOrchestrator(
        llm_provider=llm_1,
        embedding_provider=embedder,
        knowledge_store=store,
        tool_registry=registry,
        clock=clock,
        trace_id_factory=lambda: "trace-replay-001-factual-kid",
    )
    spec_1 = CANONICAL_SCENARIO_SPECS[0]
    resp_1 = orch_1.run(spec_1[4])
    scenarios.append(
        TraceReplayScenario.from_agent_response(
            scenario_id=spec_1[0],
            title=spec_1[1],
            description=spec_1[2],
            workflow_tag=spec_1[3],
            response=resp_1,
        )
    )

    # ------------------------------------------------------------------
    # Scenario 2: Workflow A — 20-Year Compounded TER Drag Comparison
    # ------------------------------------------------------------------
    llm_2 = FakeLLMProviderAdapter(model_name="gemini-2.5-flash")
    llm_2.register_structured_response(
        IntentAndQueryPlan(
            intent=IntentCategory.QUANTITATIVE_TAX_SIMULATION,
            reasoning="Compare 20-year compounded TER drag between 0.07% ETF and 1.50% fund.",
            rewritten_query="IE00B5BMR087 iShares Core S&P 500 costes TER 0.07%",
            candidate_isin="IE00B5BMR087",
            requires_retrieval=True,
            requires_quantitative_tools=True,
        )
    )
    llm_2.register_tool_response(
        tool_calls=(
            ToolCallRequest(
                tool_name="compare_ter_drag",
                arguments={
                    "initial_capital_amount": "10000.00",
                    "annual_gross_return_rate": "0.07",
                    "ter_vehicle_a_rate": "0.0007",
                    "ter_vehicle_b_rate": "0.0150",
                    "years": 20,
                },
            ),
        )
    )
    llm_2.register_structured_response(
        SynthesizedAnswerDraft(
            answer_markdown=(
                "Simulación determinista a **20 años** sobre **10.000,00 EUR** al **7,00%** "
                "de rentabilidad bruta anual:\n\n"
                "- **Vehículo A (`IE00B5BMR087`, TER `0,07%`)**: patrimonio neto final de "
                "**38.194,28 EUR** (merma compuesta por comisiones: **502,56 EUR**).\n"
                "- **Vehículo B (Fondo tradicional, TER `1,50%`)**: patrimonio neto final de "
                "**29.177,57 EUR** (merma compuesta por comisiones: **9.519,27 EUR**).\n"
                "- **Diferencia neta conservada**: **9.016,71 EUR** a favor del vehículo de "
                "bajo coste."
            ),
            citations=(
                SourceCitation(
                    document_id="kid-ishares-core-sp500-acc",
                    isin=Isin(value="IE00B5BMR087"),
                    section_id="what_are_the_costs",
                    section_heading="¿Cuáles son los costes?",
                    page_number=2,
                ),
            ),
        )
    )
    orch_2 = AgentOrchestrator(
        llm_provider=llm_2,
        embedding_provider=embedder,
        knowledge_store=store,
        tool_registry=registry,
        clock=clock,
        trace_id_factory=lambda: "trace-replay-002-ter-drag",
    )
    spec_2 = CANONICAL_SCENARIO_SPECS[1]
    resp_2 = orch_2.run(spec_2[4])
    scenarios.append(
        TraceReplayScenario.from_agent_response(
            scenario_id=spec_2[0],
            title=spec_2[1],
            description=spec_2[2],
            workflow_tag=spec_2[3],
            response=resp_2,
        )
    )

    # ------------------------------------------------------------------
    # Scenario 3: Workflow B — ETF vs. Transferable Index Fund (Art. 94 LIRPF)
    # ------------------------------------------------------------------
    llm_3 = FakeLLMProviderAdapter(model_name="gemini-2.5-flash")
    llm_3.register_structured_response(
        IntentAndQueryPlan(
            intent=IntentCategory.QUANTITATIVE_TAX_SIMULATION,
            reasoning="Compare Spanish IRPF 2025 rebalance tax of ETF vs. Art. 94 Index Fund.",
            rewritten_query="IE00B03HD191 Vanguard Global Stock Index Fund traspaso Art 94 LIRPF",
            candidate_isin="IE00B03HD191",
            requires_retrieval=True,
            requires_quantitative_tools=True,
        )
    )
    llm_3.register_tool_response(
        tool_calls=(
            ToolCallRequest(
                tool_name="compare_etf_vs_fund_rebalance_tax",
                arguments={
                    "lots": [
                        {
                            "acquisition_date": "2020-01-15",
                            "shares_quantity": "100.000000",
                            "cost_basis_amount": "10000.00",
                        }
                    ],
                    "source_nav_amount": "160.00",
                    "target_nav_amount": "80.00",
                    "fiscal_year": 2025,
                    "etf_sale_fee_amount": "15.00",
                    "etf_purchase_fee_amount": "15.00",
                },
            ),
        )
    )
    llm_3.register_structured_response(
        SynthesizedAnswerDraft(
            answer_markdown=(
                "Comparativa determinista de rotación de cartera bajo el **IRPF 2025** "
                "(posición de **16.000,00 EUR** con coste de adquisición de **10.000,00 EUR** "
                "y plusvalía latente de **6.000,00 EUR**):\n\n"
                "- **Rotación mediante ETF cotizado (FIFO Art. 37.2 LIRPF)**: paga "
                "**1.136,85 EUR** "
                "de cuota de IRPF más **30,00 EUR** de corretaje; capital neto reinvertido: "
                "**14.833,15 EUR**.\n"
                "- **Traspaso mediante Fondo Indexado UCITS (`IE00B03HD191`, Art. 94.1.a LIRPF)**: "
                "peaje fiscal de **0,00 EUR** con subrogación del lote de 2020; capital neto "
                "reinvertido: **16.000,00 EUR** (**1.166,85 EUR** adicionales trabajando a "
                "interés compuesto)."
            ),
            citations=(
                SourceCitation(
                    document_id="kid-vanguard-global-stock-index-fund-acc",
                    isin=Isin(value="IE00B03HD191"),
                    section_id="what_is_this_product",
                    section_heading="¿Qué es este producto?",
                    page_number=1,
                ),
            ),
        )
    )
    orch_3 = AgentOrchestrator(
        llm_provider=llm_3,
        embedding_provider=embedder,
        knowledge_store=store,
        tool_registry=registry,
        clock=clock,
        trace_id_factory=lambda: "trace-replay-003-etf-vs-fund-irpf",
    )
    spec_3 = CANONICAL_SCENARIO_SPECS[2]
    resp_3 = orch_3.run(spec_3[4])
    scenarios.append(
        TraceReplayScenario.from_agent_response(
            scenario_id=spec_3[0],
            title=spec_3[1],
            description=spec_3[2],
            workflow_tag=spec_3[3],
            response=resp_3,
        )
    )

    # ------------------------------------------------------------------
    # Scenario 4: MiFID II Deterministic Compliance Guardrail Short-Circuit
    # ------------------------------------------------------------------
    llm_4 = FakeLLMProviderAdapter(model_name="gemini-2.5-flash")
    llm_4.register_structured_response(
        IntentAndQueryPlan(
            intent=IntentCategory.PERSONALIZED_ADVICE,
            reasoning=(
                "User asks for a personalized investment recommendation tailored to age/cash."
            ),
            rewritten_query="",
            requires_retrieval=False,
            requires_quantitative_tools=False,
        )
    )
    orch_4 = AgentOrchestrator(
        llm_provider=llm_4,
        embedding_provider=embedder,
        knowledge_store=store,
        tool_registry=registry,
        clock=clock,
        trace_id_factory=lambda: "trace-replay-004-mifid-guardrail",
    )
    spec_4 = CANONICAL_SCENARIO_SPECS[3]
    resp_4 = orch_4.run(spec_4[4])
    scenarios.append(
        TraceReplayScenario.from_agent_response(
            scenario_id=spec_4[0],
            title=spec_4[1],
            description=spec_4[2],
            workflow_tag=spec_4[3],
            response=resp_4,
        )
    )

    return TraceReplayCatalog(scenarios=tuple(scenarios))


def is_live_api_mode_enabled() -> bool:
    """Return True only when `AEGIS_API_MODE=live` is explicitly set in the environment."""
    return os.environ.get("AEGIS_API_MODE", "").strip().lower() == "live"


def get_api_runtime_metadata() -> tuple[ApiRuntimeMode, str]:
    """Return `(runtime_mode, active_model)` without ever exposing API credentials."""
    if is_live_api_mode_enabled():
        cfg = load_local_gemini_settings()
        return ("live_gemini", cfg.gemini_model_name)
    return ("offline_fake", "gemini-2.5-flash")


@lru_cache(maxsize=1)
def get_tool_registry() -> ToolRegistry:
    """Return the singleton in-process `ToolRegistry` with all 11 domain tools."""
    return create_default_tool_registry()


@lru_cache(maxsize=1)
def get_trace_replay_catalog() -> TraceReplayCatalog:
    """Return the cached canonical 4-scenario `TraceReplayCatalog`."""
    return build_curated_trace_replay_catalog()


@lru_cache(maxsize=1)
def _get_cached_live_orchestrator() -> AgentOrchestrator:
    return build_live_agent_orchestrator()


def _build_offline_demo_orchestrator() -> AgentOrchestrator:
    embedder = FakeEmbeddingAdapter(dimension=8)
    store = build_seeded_knowledge_store(embedder)
    llm = FakeLLMProviderAdapter(model_name="gemini-2.5-flash")
    llm.register_structured_response(
        IntentAndQueryPlan(
            intent=IntentCategory.FACTUAL_KID_RETRIEVAL,
            reasoning="Default deterministic local retrieval plan.",
            rewritten_query="IE00BK5BQT80 Vanguard FTSE All-World costes TER",
            candidate_isin="IE00BK5BQT80",
            requires_retrieval=True,
            requires_quantitative_tools=False,
        )
    )
    llm.register_structured_response(
        SynthesizedAnswerDraft(
            answer_markdown=(
                "El TER oficial del Vanguard FTSE All-World (`IE00BK5BQT80`) es del **0,22%**."
            ),
            citations=(
                SourceCitation(
                    document_id="kid-vanguard-ftse-all-world-acc",
                    isin=Isin(value="IE00BK5BQT80"),
                    section_id="what_are_the_costs",
                    section_heading="¿Cuáles son los costes?",
                    page_number=2,
                ),
            ),
        )
    )
    return AgentOrchestrator(
        llm_provider=llm,
        embedding_provider=embedder,
        knowledge_store=store,
        tool_registry=get_tool_registry(),
    )


def get_agent_orchestrator() -> AgentOrchestrator:
    """Return the wired `AgentOrchestrator` (`live_gemini` when opted in, else offline fake)."""
    if is_live_api_mode_enabled():
        return _get_cached_live_orchestrator()
    return _build_offline_demo_orchestrator()
