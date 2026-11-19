# 03 — Hexagonal Architecture, Domain Engines & Hybrid RAG Pipeline

> **Scope**: Technical architecture reference for **Aegis Wealth** (`backend/src/aegis_wealth/`). Implements [ADR-0004](./adr/0004-layered-hexagonal-package-structure.md), [ADR-0005](./adr/0005-pydantic-across-all-layers.md), [ADR-0006](./adr/0006-gemini-llm-and-embeddings.md), [ADR-0007](./adr/0007-lightweight-pdf-ingestion.md), [ADR-0010](./adr/0010-decimal-precision-rounding-and-serialization.md), and [ADR-0012](./adr/0012-market-data-and-document-corpus.md).

---

## 1. Hexagonal Dependency Rule & Layer Boundaries

All dependencies point strictly inward toward `domain`:

```mermaid
flowchart TD
    subgraph Outer["Driving & Driven Boundaries"]
        API["api/\n(FastAPI Routers & Composition Root)"]
        ADAPTERS["adapters/\n(SQLite FTS5 + sqlite-vec, pdfplumber, CSV, Gemini, Fakes)"]
    end

    subgraph App["Application Layer (Orchestration, Telemetry & Ports)"]
        PORTS["application/ports.py\n(LLMProviderPort, EmbeddingPort, DocumentParserPort,\nHybridKnowledgeStorePort, MarketDataPort)"]
        USECASES["application/\n(AgentOrchestrator, ToolRegistry,\nAgentExecutionTrace, TraceReplayCatalog)"]
    end

    subgraph Core["Domain Layer (Zero I/O, Zero SDKs, 100% Branch Coverage)"]
        VO["domain/value_objects.py\n(Money, Percentage, Shares, Isin, TaxYearParameters)"]
        QUANT["domain/quantitative_engines.py\n(ISIN Inspector, TER Drag, DCA vs. DVA, Rebalancing)"]
        TAX["domain/tax_engines.py\n(Savings Tax Scale, FIFO Lots, 2-Month Rule,\nArt. 94 Fund Transfers, Art. 49 Netting)"]
    end

    API --> USECASES
    API --> ADAPTERS
    ADAPTERS --> PORTS
    ADAPTERS --> VO
    USECASES --> PORTS
    USECASES --> QUANT
    USECASES --> TAX
    PORTS --> VO
    QUANT --> VO
    TAX --> VO
```

### Architectural Invariants (Enforced by `import-linter` & `Pyright strict`)
1. **`aegis_wealth.domain` Purity**: Imports only the Python standard library (`decimal`, `datetime`, `enum`, `re`, `typing`) and `pydantic`. Zero web frameworks (`fastapi`), HTTP clients (`httpx`), PDF parsers (`pdfplumber`), or database drivers (`sqlite3`, `sqlite_vec`).
2. **Always-Valid Value Objects**: `Money`, `Percentage`, `Shares`, `Isin`, and `TaxYearParameters` use `ConfigDict(frozen=True, extra="forbid")` and reject binary `float` and `bool` both at compile time (`type DecimalInput = Decimal | int | str`) and at runtime (`@field_validator(mode="before")`).
3. **Boundary Quantization ([ADR-0010](./adr/0010-decimal-precision-rounding-and-serialization.md))**: Intermediate multi-step calculations preserve full 28-digit `Decimal` precision; rounding (`0.01 EUR` and `0.000001` shares via `ROUND_HALF_UP`, Council Regulation (EC) No 1103/97) happens strictly at output DTO boundaries.

---

## 2. Application Ports & Reusable Contract Test Suites

Ports are owned by the consuming `application` layer using `@runtime_checkable` `typing.Protocol`. Every port is paired with a reusable contract test suite in `backend/tests/contracts/port_contracts.py` that both deterministic in-memory fakes and production infrastructure adapters must pass:

```mermaid
classDiagram
    class LLMProviderPort {
        <<Protocol>>
        +generate_structured(prompt, response_model, system_instruction) StructuredLLMResponse~T~
        +generate_with_tools(prompt, tools, system_instruction) ToolCallingLLMResponse
    }

    class EmbeddingPort {
        <<Protocol>>
        +dimension int
        +embed_query(text) tuple~float~
        +embed_documents(texts) list~tuple~float~~
    }

    class DocumentParserPort {
        <<Protocol>>
        +parse_kid_pdf(pdf_path, isin, document_id) ParsedKidDocument
    }

    class HybridKnowledgeStorePort {
        <<Protocol>>
        +upsert_chunks(chunks) None
        +search_hybrid(query_text, query_embedding, top_k, isin_filter) list~ScoredChunk~
    }

    class MarketDataPort {
        <<Protocol>>
        +get_nav_series(isin, start_date, end_date) tuple~NavDataPoint~
        +get_latest_nav(isin) NavDataPoint
    }

    DocumentParserPort <|.. FakeDocumentParserAdapter
    DocumentParserPort <|.. PdfplumberDocumentParserAdapter
    HybridKnowledgeStorePort <|.. InMemoryHybridKnowledgeStoreAdapter
    HybridKnowledgeStorePort <|.. SqliteHybridKnowledgeStoreAdapter
    MarketDataPort <|.. InMemoryMarketDataAdapter
    MarketDataPort <|.. CsvMarketDataAdapter
    LLMProviderPort <|.. FakeLLMProviderAdapter
    EmbeddingPort <|.. FakeEmbeddingAdapter
```

---

## 3. 2nd-Generation Hybrid RAG Pipeline (Ingestion & Retrieval)

### 3.1 Structure-Aware Ingestion with Contextual Header Injection
Standard PRIIPs KID documents share identical regulatory section headings across all issuers (`"¿Qué es este producto?"`, `"¿Cuáles son los riesgos?"`, `"¿Cuáles son los costes?"`). Naive character chunking causes **context collapse** and splits fee tables across chunks.

Our ingestion pipeline (`adapters/ingestion/`) preserves structural integrity:

```mermaid
sequenceDiagram
    participant M as CorpusManifest (JSON)
    participant P as PdfplumberDocumentParserAdapter
    participant C as Structure-Aware Chunker
    participant E as EmbeddingPort
    participant S as SqliteHybridKnowledgeStoreAdapter

    M->>P: Verify SHA-256 & pass pdf_path + Isin
    P->>P: Extract text lines & geometric tables per page
    P->>P: Convert tables to GFM Markdown (ParsedTable)
    P-->>C: ParsedKidDocument (PRIIPs sections + tables)
    C->>C: Prepend Contextual Header [ISIN | Product | Currency | Policy | Section]
    C->>C: Group atomic paragraph & Markdown table blocks (never split tables)
    C->>E: embed_documents(chunk_texts)
    E-->>C: L2-normalized vectors
    C->>S: upsert_chunks(DocumentChunk[])
```

### 3.2 Hybrid Retrieval (`SQLite FTS5` + `sqlite-vec` + Reciprocal Rank Fusion)
When querying the knowledge store (`SqliteHybridKnowledgeStoreAdapter.search_hybrid`):

```mermaid
flowchart LR
    Q["User / Rewritten Query\n+ Optional ISIN Filter"] --> FTS["SQLite FTS5\n(unicode61 + remove_diacritics)\nBM25 Lexical Ranking"]
    Q --> EMB["EmbeddingPort\nQuery Vector"]
    EMB --> VEC["sqlite-vec (vec0)\nCosine Distance KNN\nSemantic Ranking"]

    FTS -->|"bm25_rank (1..N)\nbm25_score"| RRF["Reciprocal Rank Fusion (RRF)\nscore = 1/(60 + rank_bm25) + 1/(60 + rank_vec)"]
    VEC -->|"vector_rank (1..N)\nvector_score (1 - dist)"| RRF

    RRF --> OUT["Top-K ScoredChunk[]\n(Full White-Box Telemetry)"]
```

- **Lexical Precision (`FTS5` BM25)**: Disambiguates exact alphanumeric identifiers (`IE00BK5BQT80` vs. `IE00B3RBWM25`), regulatory citations (`Art. 94`), and fee percentages (`0.07%`).
- **Semantic Recall (`sqlite-vec` Cosine Similarity)**: Captures conceptual paraphrases even when zero literal keywords overlap (`bm25_rank=None` fallback).
- **Scale-Invariant Fusion (`RRF`, $k=60$)**: Combines unbound `BM25` scores and bounded $[-1, 1]$ cosine similarities via ordinal ranks without fragile score normalization weights.

---

## 4. Deterministic Agent State Machine, ToolRegistry & White-Box Telemetry

### 4.1 Neuro-Symbolic State Graph (`AgentOrchestrator`)
Rather than an unconstrained ReAct loop, `application/agent_orchestrator.py` implements an explicit directed acyclic state machine where Python controls every transition and guardrail check:

```mermaid
stateDiagram-v2
    [*] --> INTENT_CLASSIFICATION_AND_GUARDRAIL
    INTENT_CLASSIFICATION_AND_GUARDRAIL --> COMPLIANCE_SHORT_CIRCUIT: "intent.is_refused (MiFID II / Scope / Injection)"
    COMPLIANCE_SHORT_CIRCUIT --> [*]: "Deterministic Refusal Template (1 LLM call, 0 RAG/Tools)"

    INTENT_CLASSIFICATION_AND_GUARDRAIL --> HYBRID_RETRIEVAL: "intent.is_allowed & requires_retrieval"
    INTENT_CLASSIFICATION_AND_GUARDRAIL --> DETERMINISTIC_TOOL_EXECUTION: "intent.is_allowed & !requires_retrieval & requires_tools"
    INTENT_CLASSIFICATION_AND_GUARDRAIL --> STRUCTURED_ANSWER_SYNTHESIS: "intent.is_allowed & !requires_retrieval & !requires_tools"

    HYBRID_RETRIEVAL --> DETERMINISTIC_TOOL_EXECUTION: "requires_quantitative_tools"
    HYBRID_RETRIEVAL --> STRUCTURED_ANSWER_SYNTHESIS: "!requires_quantitative_tools"

    DETERMINISTIC_TOOL_EXECUTION --> STRUCTURED_ANSWER_SYNTHESIS: "ToolRegistry.execute_batch (Exact Decimal)"
    STRUCTURED_ANSWER_SYNTHESIS --> CITATION_AND_GROUNDING_VERIFICATION: "verify_citations_against_chunks"
    CITATION_AND_GROUNDING_VERIFICATION --> [*]: "AgentResponse + AgentExecutionTrace (OTel gen_ai.*)"
```

### 4.2 Single-Source-of-Truth `ToolRegistry` & Dual Delivery ([ADR-0008](./adr/0008-mcp-as-driving-adapter.md))
All 11 financial and Spanish IRPF domain engines are registered once in `application/tool_registry.py` (`create_default_tool_registry()`) using flat Pydantic v2 boundary models with `StrictDecimal` (`{"type": "string"}` JSON Schema + runtime rejection of `float`/`bool`). The registry serves three consumers without code duplication:
1. **In-Process `AgentOrchestrator`**: zero-latency in-memory dispatch (`ToolRegistry.execute`).
2. **FastAPI Driving Adapter (`api/app.py`)**: `GET /api/v1/tools` and `POST /api/v1/tools/execute`.
3. **MCP Server Driving Adapter (`adapters/mcp_server/server.py`)**: JSON-RPC 2.0 over `stdio` (`initialize`, `ping`, `tools/list`, `tools/call`) for external MCP clients (Claude Desktop, Cursor, IDEs).

### 4.3 OpenTelemetry `gen_ai.*` Trace Schema & Static Trace Replay ([ADR-0003](./adr/0003-zero-cost-deployment-topology.md))
Every `AgentResponse` embeds an `AgentExecutionTrace` (`application/telemetry.py`) recording per-node `StepTelemetrySpan` latencies via an injectable monotonic clock, `RetrievedChunkTelemetry` (BM25/vector/RRF scores and ranks), `ToolCallTelemetry`, and exact `Decimal` unit economics (`actual_billed_cost_usd = "0.000000"` vs. `theoretical_cost_usd`). `build_curated_trace_replay_catalog()` exports the 4 canonical business-case traces to `backend/data/trace_replay_catalog.json` for zero-cost static replay on GitHub Pages.
