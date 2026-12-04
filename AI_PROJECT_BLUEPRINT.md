# Aegis Wealth — Engineering Blueprint

> Agentic AI & Hybrid RAG platform for the European (Spanish-market) retail investment ecosystem: ETFs, index funds, PRIIPs/KID documents, UCITS, and deterministic investment & tax math.
>
> This document is the product and engineering roadmap. Agent behaviour and coding rules live in [`AGENTS.md`](./AGENTS.md) and [`.agents/rules/`](./.agents/rules/). Every significant decision is recorded as an ADR in [`docs/adr/`](./docs/adr/).

---

## 1. Mission

1. **Learning first**: build deep, first-principles mastery of Agentic AI, 2nd-generation Hybrid RAG, LLMOps, quantitative finance, and modern typed Python, by building a production-grade open-source system.
2. **Fintech-grade portfolio**: demonstrate the engineering rigor, regulatory awareness, and mathematical precision expected by R&D teams at European neobrokers and investment platforms.
3. **Zero cost**: every component runs on free tiers or locally. No paid hosting, no paid APIs ([ADR-0003](./docs/adr/0003-zero-cost-deployment-topology.md)).

---

## 2. Engineering Principles

1. **Hexagonal / Clean Architecture**: business logic never depends on an AI SDK, a specific model, or a database engine. All infrastructure is reached through ports (`typing.Protocol`) defined by the application layer ([ADR-0004](./docs/adr/0004-layered-hexagonal-package-structure.md)).
2. **Determinism over probability**: the LLM classifies intent, extracts parameters, rewrites queries, and synthesizes grounded answers. It **never** computes numbers. All financial and tax math runs in pure Python with `decimal.Decimal` ([ADR-0010](./docs/adr/0010-decimal-precision-rounding-and-serialization.md)).
3. **Regulatory grounding**: every factual claim about a fund cites the source document and section. Requests for personalized investment advice or price predictions are refused deterministically.
4. **Measured, not claimed**: business KPIs are hypotheses until the evaluation suite (Phase 4) measures them.

---

## 3. Technology Stack

| Concern | Choice | ADR |
| :--- | :--- | :--- |
| Language & tooling | Python 3.12+, `uv`, `Ruff`, `Pyright` (strict), `pytest` + `Hypothesis`, `import-linter` | [0009](./docs/adr/0009-python-quality-toolchain.md) |
| Data contracts | `Pydantic v2` across all layers | [0005](./docs/adr/0005-pydantic-across-all-layers.md) |
| API | `FastAPI` | [0004](./docs/adr/0004-layered-hexagonal-package-structure.md) |
| Agent tools | In-process `ToolRegistry` + MCP server as an outbound-facing adapter | [0008](./docs/adr/0008-mcp-as-driving-adapter.md) |
| LLM & embeddings | Google Gemini API (free tier) behind `LLMProviderPort` / `EmbeddingPort`; deterministic fakes for tests | [0006](./docs/adr/0006-gemini-llm-and-embeddings.md) |
| PDF ingestion | `pdfplumber` (Docling as optional future adapter) | [0007](./docs/adr/0007-lightweight-pdf-ingestion.md) |
| Knowledge store | SQLite `FTS5` (BM25) + `sqlite-vec` + Reciprocal Rank Fusion | [0004](./docs/adr/0004-layered-hexagonal-package-structure.md) |
| Market data & corpus | `MarketDataPort` + CSV adapter; KID manifest (URL + SHA-256), PDFs not committed | [0012](./docs/adr/0012-market-data-and-document-corpus.md) |
| Tax jurisdiction | Spain (IRPF), parameters versioned per fiscal year | [0002](./docs/adr/0002-spain-tax-jurisdiction.md) |
| Frontend | Angular 22 standalone PWA, Signals, `OnPush`, `pwa-ui-core` | [0011](./docs/adr/0011-pwa-ui-core-consumption.md) |
| Hosting | GitHub Pages (Trace Replay only); live mode runs locally | [0003](./docs/adr/0003-zero-cost-deployment-topology.md) |

---

## 4. Repository Layout

```text
aegis-wealth/
├── AGENTS.md / AI_PROJECT_BLUEPRINT.md / LICENSE / README.md
├── .agents/rules/                 # Agent rules (English)
├── docs/                          # Public documentation & ADRs (English)
├── learning/                      # Private study notes (Spanish, git-ignored)
├── backend/
│   ├── pyproject.toml
│   ├── src/aegis_wealth/
│   │   ├── domain/                # Entities, value objects, pure quantitative & tax engines
│   │   ├── application/           # Use cases, agent state machine, ports (Protocols), ToolRegistry
│   │   ├── adapters/              # llm/, embeddings/, knowledge_store/, ingestion/, market_data/, mcp_server/
│   │   └── api/                   # FastAPI routers, schemas, composition root (DI wiring)
│   ├── tests/                     # Unit + contract tests (deterministic, run in CI)
│   ├── evals/                     # Golden dataset + eval runner (real LLM calls, run manually)
│   └── data/                      # Corpus manifest, synthetic sample datasets (raw downloads git-ignored)
└── frontend/                      # Angular 22 PWA ("White-Box Engineering Inspector")
```

**Dependency rule**: `domain` ← `application` ← `adapters` / `api`. `domain` imports only the standard library and `pydantic`. Enforced in CI with `import-linter`.

---

## 5. Scope

### MVP (in scope)
- Spanish-market corpus of 8–12 KIDs (ETFs and index funds, accumulating and distributing, at least one transferable index fund).
- Hybrid retrieval (BM25 + vectors + RRF) with document/section citations.
- Deterministic engines: ISIN validation, compounded TER drag, DCA vs. DVA simulation, FIFO capital gains under Spanish IRPF (including the two-month rule and fund transfers), portfolio rebalancing.
- Deterministic agent state machine with compliance guardrail and telemetry.
- Evaluation suite with golden dataset and model comparison report.
- Angular PWA with Trace Replay on GitHub Pages and live mode locally.

### Out of scope / backlog
- Publicly hosted backend or BYOK through a hosted service (BYOK = clone the repo and set your own key in `.env`).
- PostgreSQL + pgvector adapter (candidate for a later phase to prove adapter interchangeability through shared contract tests).
- Docling ingestion adapter, local models (Ollama), additional LLM providers.
- Tax jurisdictions other than Spain; real user portfolios or personal data.

---

## 6. Roadmap

Each phase is executed one atomic subtask at a time, following the didactic protocol in [`.agents/rules/01-socratic-mentorship.md`](./.agents/rules/01-socratic-mentorship.md).

### Phase 0 — Project Bootstrap ✅
Agent rules, blueprint, ADRs, repository hygiene, first commit.

### Phase 1 — Business Case, Domain Research & Environment Setup ✅
- **Learning goal**: PRIIPs/KID, UCITS, MiFID II (information vs. personal recommendation), EU AI Act transparency duties, Spanish IRPF for investment income, AI product metrics (Time-to-Insight, Groundedness, token unit economics), `uv` and `Ruff`.
- **1.1 Operational inefficiency audit**: high-friction workflows that combine regulatory documents with exact calculations (e.g., ETF vs. transferable index fund after tax, TER drag over 20 years, accumulating vs. distributing under IRPF).
- **1.2 KPI hypotheses**: Time-to-Insight, groundedness rate, refusal accuracy, cost per resolved query. Stated as hypotheses with the method that will measure them in Phase 4.
- **1.3 Compliance taxonomy**: allowed vs. refused intents (information, education, calculation vs. personal recommendation, price prediction).
- **1.4 Spanish tax rules specification**: verified against BOE sources (see [ADR-0002](./docs/adr/0002-spain-tax-jurisdiction.md)).
- **1.5 Corpus selection**: the 8–12 KIDs and their manifest.
- **1.6 Backend scaffolding**: `uv` project, `src/` layout, Ruff, Pyright strict, pytest, import-linter, pre-commit, CI workflow.
- **Deliverables**: `docs/01-BUSINESS-CASE.md`, `docs/02-DOMAIN-RULES.md`, scaffolded backend, study notes in `learning/`.

### Phase 2 — Domain Engines, Ports & Hybrid Data Pipeline ✅
- **Learning goal**: `typing.Protocol`, Pydantic v2, `Decimal` contexts and rounding, property-based testing, embeddings, cosine similarity vs. dot product, BM25 and inverted indexes, chunking, RRF.
- **2.1 Domain value objects**: `Money`, `Isin`, `Percentage`, `Shares`, `TaxYearParameters`.
- **2.2 Quantitative & tax engines**: ISIN Luhn check, TER drag, DCA vs. DVA, FIFO lots with the two-month rule and fund transfers, rebalancing. 100% branch coverage + Hypothesis invariants.
- **2.3 Ports**: `LLMProviderPort`, `EmbeddingPort`, `HybridKnowledgeStorePort`, `MarketDataPort`, `DocumentParserPort`, plus reusable contract test suites.
- **2.4 Ingestion pipeline**: KID download (manifest + checksum), `pdfplumber` parsing preserving tables and section hierarchy, structure-aware chunking, metadata (ISIN, currency, distribution policy).
- **2.5 SQLite hybrid adapter**: FTS5 + sqlite-vec + RRF, validated by the contract tests.
- **Deliverables**: `docs/03-ARCHITECTURE.md` with Mermaid diagrams.

### Phase 3 — Agent Orchestration, Tools, Guardrails & Telemetry ✅
- **Learning goal**: deterministic state machines vs. ReAct loops, structured outputs, tool calling, query rewriting, prompt injection mitigation, grounding verification, OpenTelemetry GenAI semantic conventions, MCP specification.
- **3.1 ToolRegistry**: domain engines exposed as typed tools with Pydantic-generated JSON schemas.
- **3.2 Agent state machine** (hand-rolled, no agent framework): `Intent Classification & Compliance Guardrail` → `Query Rewriting & Parameter Extraction` → `Hybrid Retrieval + Tool Execution` → `Citation & Grounding Verification` → `Structured Answer`.
- **3.3 Telemetry**: per-step latency, tokens, retrieved chunks with BM25/vector/RRF scores, tool calls; trace schema mappable to OTel `gen_ai.*` attributes.
- **3.4 FastAPI endpoints** and **Trace Replay export** (JSON traces committed to the frontend).
- **3.5 MCP server adapter** exposing the same tools to external MCP clients.

### Phase 4 — Evaluation Suite (LLMOps) ✅
- **Learning goal**: RAG Triad (context relevance, groundedness, answer relevance), LLM-as-a-judge with binary rubrics, golden dataset design, regression testing, rate-limit-aware runners.
- **4.1 Golden dataset**: ~25 adversarial cases split into deterministic assertions (tool-call accuracy, refusals, exact figures) and judge-based checks (groundedness, relevance).
- **4.2 Eval runner**: throttled to fit the Gemini free tier; results persisted as JSON.
- **4.3 Cost optimization experiments**: semantic caching and small-to-large model routing, kept only if the evals prove they hold accuracy.
- **4.4 Model comparator**: Markdown report comparing models on accuracy, latency, and cost per 1,000 queries.

### Phase 5 — White-Box Angular PWA & Executive Documentation ✅
- **Learning goal**: communicating AI architecture and measured ROI to technical and executive audiences.
- **5.1 Investor UI + Engineering Inspector**: decision graph, hybrid retrieval scores, tool calls, cost and latency per step.
- **5.2 Operating modes**: Trace Replay (default, GitHub Pages) and Live (local backend).
- **5.3 GitHub Pages deployment** via GitHub Actions.
- **5.4 Product- and engineering-oriented `README.md`**: business case, architecture, how to plug a new adapter, benchmark table, demo link.
