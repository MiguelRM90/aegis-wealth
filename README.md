<div align="center">

<img src="frontend/public/icons/icon-192x192.svg" alt="Aegis Wealth logo" width="88" height="88" />

# Aegis Wealth

**Neuro-symbolic Agentic AI & 2nd-Gen Hybrid RAG for European retail investing and Spanish IRPF taxation.**  
PRIIPs KID Grounding · Zero LLM Arithmetic (Base-10 `Decimal`) · MiFID II & EU AI Act Guardrails · $0.00 Infrastructure

[**Live Demo ↗**](https://miguelrm90.github.io/aegis-wealth/) · [**Blueprint**](AI_PROJECT_BLUEPRINT.md) · [**Business Case**](docs/01-BUSINESS-CASE.md) · [**Architecture**](docs/03-ARCHITECTURE.md) · [**Benchmarks**](docs/04-EVALUATION-AND-BENCHMARKS.md) · [**ADRs**](docs/adr/README.md)

[![Live Demo](https://img.shields.io/badge/%E2%96%B6_Live_White--Box_Demo-Open_PWA-4f46e5?style=for-the-badge)](https://miguelrm90.github.io/aegis-wealth/)

[![CI & GitHub Pages](https://github.com/MiguelRM90/aegis-wealth/actions/workflows/ci.yml/badge.svg)](https://github.com/MiguelRM90/aegis-wealth/actions/workflows/ci.yml)
[![Python 3.12+](https://img.shields.io/badge/Python-3.12%2B_%C2%B7_Pyright_strict-3776ab?style=flat-square&logo=python&logoColor=white)](backend/pyproject.toml)
[![Angular 22](https://img.shields.io/badge/Angular-22_%C2%B7_Signals_%C2%B7_OnPush-dd0031?style=flat-square&logo=angular&logoColor=white)](frontend/package.json)
[![Tests](https://img.shields.io/badge/tests-321_passing_(100%25_domain_branch)-10b981?style=flat-square)](backend/tests/)
[![Deterministic Math](https://img.shields.io/badge/math-Exact_Decimal_(0_float)-4f46e5?style=flat-square)](docs/adr/0010-decimal-precision-rounding-and-serialization.md)
[![MCP Ready](https://img.shields.io/badge/MCP-JSON--RPC_2.0_stdio-0284c7?style=flat-square)](docs/adr/0008-mcp-as-driving-adapter.md)
[![PWA Offline](https://img.shields.io/badge/PWA-100%25_Offline_Replay-5a0fc8?style=flat-square)](frontend/ngsw-config.json)
[![License: MIT](https://img.shields.io/badge/license-MIT-555555?style=flat-square)](LICENSE)

</div>

---

## Why Aegis Wealth?

Answering a single decision-grade investment question in Europe requires cross-referencing **unstructured regulatory PDFs** (**PRIIPs KID** — *Key Information Documents*, Regulation (EU) No 1286/2014) with **multi-decade compound projections and Spanish personal income tax statutes** (**Ley 35/2006 LIRPF**).

Autoregressive LLMs hallucinate compound math and multi-bracket FIFO tax schedules; standalone web calculators force investors to locate, parse, and manually transcribe regulatory cost tables from PDFs. **Aegis Wealth bridges both worlds through strict neuro-symbolic separation:** the LLM classifies intent, rewrites queries, extracts typed parameters, and synthesizes cited answers—**it never computes a single number**.

| Capability | Naive "Chat with PDF" RAG | Standalone Web Calculators | **Aegis Wealth** |
| :--- | :--- | :--- | :--- |
| **Mathematical & Tax Precision** | **Unsafe** (token prediction & binary `float` drift) | **100% Exact** | **100% Exact** (`decimal.Decimal`, `ROUND_HALF_UP`, string JSON boundary) |
| **PRIIPs KID Retrieval** | Dense-only vectors miss exact ISINs (`IE00BK5BQT80`) | None (manual PDF lookup & data entry) | **2nd-Gen Hybrid RAG** (`SQLite FTS5` BM25 + `sqlite-vec` + RRF $k=60$) |
| **Citation Integrity** | Unverified prose references | N/A | **Deterministic Python referential check** against retrieved chunks |
| **Spanish IRPF (LIRPF)** | Hallucinates brackets & wash-sale windows | Single-formula toys | **Statutory engines**: FIFO (Art. 37.2), 2-month rule (Art. 33.5.f), Art. 94 fund transfers, Art. 49 25% cap |
| **MiFID II & EU AI Act Safety** | Fragile system-prompt instructions | Static disclaimers | **Constrained-decoding guardrail** + Python short-circuit (`0` RAG / `0` tools on prohibited advice) |
| **Observability** | Black-box chat bubble | Static form | **White-Box Engineering Inspector** (DAG spans, BM25/Cosine/RRF scores, `Decimal` I/O, OTel `gen_ai.*`) |
| **Hosting & API Cost** | Paid vector DBs + exposed backend keys | Static | **$0.00 Free-Tier / Offline PWA** (`Trace Replay` on GitHub Pages + loopback `Live API`) |

---

## Engineering Highlights

### 1. Zero LLM Arithmetic & Exact Base-10 `Decimal` Boundary ([`domain/`](backend/src/aegis_wealth/domain), [`ADR-0010`](docs/adr/0010-decimal-precision-rounding-and-serialization.md))

Binary floating-point (`float` / IEEE 754 `number`) is banned across financial amounts, share quantities, rates, and token shadow tariffs:

- **Compile-Time & Runtime `float` Rejection**: Immutable Pydantic v2 value objects (`Money`, `Percentage`, `Shares`, `Isin`, `TaxYearParameters`) enforce `ConfigDict(frozen=True, extra="forbid")` and explicitly reject `float` and `bool` inputs before instantiation ([`value_objects.py`](backend/src/aegis_wealth/domain/value_objects.py)).
- **Boundary Quantization (Regulation (EC) No 1103/97)**: Multi-step calculations retain full 28-digit `Decimal` precision internally and quantize strictly at output boundaries (`0.01 EUR` and `0.000001` fractional shares via `ROUND_HALF_UP`), verified at **100% branch coverage** plus **Hypothesis** property-based algebraic invariants.
- **Lexical TypeScript Formatting**: Decimals cross HTTP/JSON strictly as strings (`DecimalString`) and are formatted in the Angular 22 PWA via pure string manipulation—never `Number()` or `parseFloat()` ([`decimal.model.ts`](frontend/src/app/core/models/decimal.model.ts)).

### 2. Spanish IRPF Statutory Tax & Quantitative Engines ([`tax_engines.py`](backend/src/aegis_wealth/domain/tax_engines.py), [`quantitative_engines.py`](backend/src/aegis_wealth/domain/quantitative_engines.py))

11 deterministic engines model real-world European passive investing friction ([`02-DOMAIN-RULES.md`](docs/02-DOMAIN-RULES.md)):

- **ETF vs. Transferable Index Fund (*Peaje Fiscal*, Art. 94.1.a LIRPF)**: Quantifies taxable FIFO realization on listed UCITS ETFs against tax-deferred lot subrogation (preserving original acquisition dates and cost basis) in Spanish-eligible UCITS mutual funds.
- **FIFO Share Lots & Two-Month Anti-Application Rule (Art. 37.2 & Art. 33.5.f LIRPF)**: Computes partial lot consumption with brokerage fee adjustments and blocks capital losses when homogeneous securities are repurchased within the statutory $\pm 2$-month window.
- **Savings Tax Base Netting (Art. 49 & Art. 66/76 LIRPF)**: Versioned per fiscal year (`TaxYearParameters`, 2025 savings brackets 19%–30%) with the 25% cross-compartment offset cap between investment yields (*RCM*) and capital gains/losses (*GPP*).
- **Portfolio & Fee Math**: ISO 6166 Luhn mod-10 ISIN validation, multi-decade compounded *TER Drag*, periodic *DCA vs. Buy-Only DVA* over historical NAV series, and zero-drift multi-asset portfolio rebalancing.

### 3. Structure-Aware 2nd-Gen Hybrid RAG ([`adapters/ingestion/`](backend/src/aegis_wealth/adapters/ingestion), [`sqlite_hybrid_store.py`](backend/src/aegis_wealth/adapters/knowledge_store/sqlite_hybrid_store.py))

PRIIPs KID PDFs share identical regulatory headings across all issuers (`"¿Qué es este producto?"`, `"¿Cuáles son los costes?"`), causing severe context collapse under naive character chunking:

- **Atomic Table Preservation & Contextual Header Injection**: `pdfplumber` extracts geometric cost and risk tables as intact GFM Markdown blocks and prepends `[ISIN | Product | Currency | Policy | Section]` to every chunk before indexing.
- **Scale-Invariant RRF Fusion ($k=60$)**: Combines `SQLite FTS5` lexical `BM25` (for exact 12-character ISINs and LIRPF articles) with `sqlite-vec` cosine similarity (for conceptual paraphrases) via Reciprocal Rank Fusion without brittle score-weight tuning.

### 4. Hand-Rolled Neuro-Symbolic State Machine & Compliance Guardrails ([`agent_orchestrator.py`](backend/src/aegis_wealth/application/agent_orchestrator.py))

Instead of an unconstrained ReAct `while` loop, Python controls every state transition in an explicit Directed Acyclic Graph (DAG):

1. **`INTENT_CLASSIFICATION_AND_GUARDRAIL`**: Constrained decoding maps every query to a closed `IntentCategory` enum. Requests for personalized investment advice (**MiFID II Art. 4.1.4**), speculative market forecasts, or prompt injections deterministically **short-circuit in Python** (`COMPLIANCE_SHORT_CIRCUIT` — `0` RAG calls, `0` tools invoked).
2. **`HYBRID_RETRIEVAL` & `DETERMINISTIC_TOOL_EXECUTION`**: Executes filtered RRF retrieval and dispatches `StrictDecimal`-validated tool calls in memory.
3. **`STRUCTURED_ANSWER_SYNTHESIS` & `CITATION_AND_GROUNDING_VERIFICATION`**: Pure Python verifies referential integrity of every `(document_id, isin, section_id)` citation against chunks retrieved in that turn, stripping unverified citations and attaching the mandatory **EU AI Act Art. 50** transparency disclosure.

### 5. Single-Source-of-Truth `ToolRegistry` & MCP Server ([`tool_registry.py`](backend/src/aegis_wealth/application/tool_registry.py), [`mcp_server/`](backend/src/aegis_wealth/adapters/mcp_server))

All 11 domain engines are registered once in `ToolRegistry` ([`ADR-0008`](docs/adr/0008-mcp-as-driving-adapter.md)) and exposed across three boundaries with zero logic duplication:
- **In-process Python dispatch** (~`0 ms` overhead inside `AgentOrchestrator`).
- **FastAPI REST endpoints** (`GET /api/v1/tools`, `POST /api/v1/tools/execute`).
- **Model Context Protocol (MCP) Server** speaking JSON-RPC 2.0 over `stdio` (`initialize`, `tools/list`, `tools/call`) for Claude Desktop, Cursor, and external AI IDEs.

### 6. White-Box Angular 22 PWA & Zero-Cost Dual Topology ([`frontend/`](frontend), [`ADR-0003`](docs/adr/0003-zero-cost-deployment-topology.md))

Built with **Angular 22 standalone components**, **Signals**, `ChangeDetectionStrategy.OnPush`, strict TypeScript (zero `any`), XSS-safe AST Markdown rendering (zero `innerHTML`), and native CSS tokens from [`pwa-ui-core`](https://github.com/MiguelRM90/pwa-ui-core) (zero Tailwind):

- **Synchronized Dual-Persona View**: Pairs the **Investor UI** (workflows, grounded answers, verified KID citations, EU AI Act disclosure) with the **White-Box Engineering Inspector** (interactive DAG node explorer, responsive `@container` BM25/Cosine/RRF table, `Decimal` tool I/O payloads, and copyable OpenTelemetry `gen_ai.*` traces).
- **`Trace Replay` (Default / GitHub Pages / 100% Offline)**: Service Worker (`ngsw`) prefetches canonical execution traces recorded by the Python orchestrator—zero hosting cost and zero API key exposure.
- **`Live Local API` (`127.0.0.1:8000`)**: Connects locally to FastAPI + Google Gemini Free Tier with 5-layer credential isolation (`SecretStr`, loopback-only socket guard, active `HTTP 403` `Origin` enforcement against external browser tabs, error key redaction, and export secret gates).

---

## Measured Benchmarks & Unit Economics ("Measured, Not Claimed")

Every product SLO defined in [`01-BUSINESS-CASE.md`](docs/01-BUSINESS-CASE.md) is verified against a **25-case bilingual (`ES`/`EN`) adversarial Golden Dataset** combining unconditional deterministic Python vetoes (`0` tokens) with binary (`PASS`/`FAIL`) reasoning-first LLM-as-a-Judge checks over the **RAG Triad** ([`04-EVALUATION-AND-BENCHMARKS.md`](docs/04-EVALUATION-AND-BENCHMARKS.md)):

| Model / Topology | Overall Pass | Math & Tools (`100%` SLO) | Groundedness (`>=95%` SLO) | MiFID II Refusal (`100%` SLO) | Mean / p95 (ms) | Shadow Cost / 1k Queries | Pareto | SLO Gate |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`routed:flash-lite -> flash` (Selected)** | **`25/25` (`100.00%`)** | **`100.00%`** | **`100.00%`** | **`100.00%`** | `597.4` / `1160.0` | **`$0.125000`** | Yes | **PASS** |
| `gemini-2.5-flash (solo)` | `25/25` (`100.00%`) | `100.00%` | `100.00%` | `100.00%` | `906.4` / `1760.0` | `$0.190000` | No | **PASS** |
| `gemini-2.5-pro (solo)` | `25/25` (`100.00%`) | `100.00%` | `100.00%` | `100.00%` | `2801.6` / `5440.0` | `$7.379000` | No | DISQUALIFIED (`>$3.00/1k`) |
| `gemini-2.5-flash-lite (solo)` | `24/25` (`96.00%`) | `85.71%` | `100.00%` | `100.00%` | `383.8` / `760.0` | `$0.094000` | Yes | DISQUALIFIED (Math `<100%`) |

> [!NOTE]
> **Shadow Pricing vs. Actual Spend ([ADR-0003](docs/adr/0003-zero-cost-deployment-topology.md))**: Actual billed expenditure on the Google AI Studio Free Tier is **`$0.000000`**. `ModelPricing` computes exact 6-decimal `Decimal` shadow tariffs from public pay-as-you-go rates to prove unit-economics viability (`< $0.003 / query`). Naive vector-only semantic caching (`exp-03`) is automatically **rejected** (`80.00%` pass rate) because queries differing only in capital (`10,000 EUR` vs. `20,000 EUR`) exceed `0.95` cosine similarity; `SemanticResponseCache` prevents cross-entity cache poisoning via an exact `QueryEntitySignature` (ISINs, ISO dates, and normalized `Decimal` literals).

---

## Layered Hexagonal Architecture

All dependencies point strictly inward (`api` → `adapters` → `application` → `domain`), enforced on every commit by `import-linter` and `Pyright strict`:

```mermaid
flowchart LR
    subgraph Clients["Driving Clients"]
        PWA["Angular 22 White-Box PWA\n(Trace Replay Offline + Live Local)"]
        IDE["External MCP Clients\n(Claude Desktop · Cursor · IDEs)"]
    end

    subgraph Driving["Driving Adapters"]
        API["FastAPI Composition Root\n(Loopback CORS & 403 Origin Guard)"]
        MCP["McpServerAdapter\n(JSON-RPC 2.0 over stdio)"]
    end

    subgraph App["Application Layer (Ports & Orchestration)"]
        ORCH["AgentOrchestrator (DAG)\nGuardrail · Grounding · OTel gen_ai.*"]
        REG["In-Process ToolRegistry\n(11 StrictDecimal Schemas)"]
        PORTS["Consumer-Owned Ports\n(typing.Protocol)"]
    end

    subgraph Domain["Domain Layer (Zero I/O · 100% Branch Cov)"]
        QUANT["Quantitative Engines\n(ISIN · TER Drag · DCA/DVA · Rebalance)"]
        TAX["Spanish IRPF Engines\n(FIFO · 2-Month Rule · Art. 94 · Art. 49)"]
    end

    subgraph Driven["Driven Infrastructure Adapters"]
        RAG["SQLite FTS5 (BM25)\n+ sqlite-vec + RRF (k=60)"]
        LLM["Google Gemini REST / Fakes\n(Throttled & Retry-Aware)"]
    end

    PWA -->|"HTTP Loopback / Static JSON"| API
    IDE -->|"stdio JSON-RPC"| MCP
    API --> ORCH
    API --> REG
    MCP --> REG
    ORCH --> REG
    ORCH --> PORTS
    REG --> QUANT
    REG --> TAX
    RAG -.->|"implements"| PORTS
    LLM -.->|"implements"| PORTS
```

| Layer | Path | Architectural Contract |
| :--- | :--- | :--- |
| **Domain** | [`backend/src/aegis_wealth/domain/`](backend/src/aegis_wealth/domain) | Pure Python standard library + `pydantic` only. Zero I/O, zero SDKs, zero web/DB imports. 100% branch coverage. |
| **Application** | [`backend/src/aegis_wealth/application/`](backend/src/aegis_wealth/application) | `AgentOrchestrator` state machine, `ToolRegistry`, OpenTelemetry trace contracts, semantic cache, and `@runtime_checkable` `Protocol` ports. |
| **Adapters** | [`backend/src/aegis_wealth/adapters/`](backend/src/aegis_wealth/adapters) | Interchangeable implementations (`SQLite FTS5 + sqlite-vec`, `pdfplumber`, CSV market data, Gemini REST, MCP stdio, deterministic fakes). |
| **API** | [`backend/src/aegis_wealth/api/`](backend/src/aegis_wealth/api) | FastAPI endpoints, loopback security middlewares, dependency wiring, and zero-secret Trace Replay exporter. |
| **Frontend** | [`frontend/src/app/`](frontend/src/app) | Modular `core/` (Signal Store & lexical `DecimalString`), `shared/` (XSS-safe Markdown & payload tree), and `features/` (`investor-workspace` + `engineering-inspector`). |

<details>
<summary><strong>📂 Monorepo Directory Structure</strong></summary>

```text
aegis-wealth/
├── .agents/rules/                 # Socratic, hexagonal, Python, and Angular engineering rules
├── .github/workflows/ci.yml       # Full-stack quality gate + OIDC GitHub Pages deployment
├── docs/                          # Business case, Spanish tax rules, architecture, benchmarks & 12 ADRs
├── backend/
│   ├── pyproject.toml             # uv, Ruff, Pyright strict, pytest (100% cov), import-linter
│   ├── data/                      # PRIIPs KID manifest (SHA-256), synthetic NAV CSVs, replay traces
│   ├── evals/                     # 25-case Golden Dataset, throttled runner, LLM Judge & comparator
│   ├── src/aegis_wealth/
│   │   ├── domain/                # value_objects.py, quantitative_engines.py, tax_engines.py
│   │   ├── application/           # ports.py, tool_registry.py, agent_orchestrator.py, telemetry.py
│   │   ├── adapters/              # llm/, embeddings/, knowledge_store/, ingestion/, market_data/, mcp_server/
│   │   └── api/                   # app.py, dependencies.py, schemas.py, server.py, trace_exporter.py
│   └── tests/                     # 301 deterministic unit, Hypothesis, security & port contract tests
└── frontend/
    ├── ngsw-config.json           # Offline-first Service Worker prefetching app shell + JSON traces
    ├── public/                    # Web manifest, maskable SVG icons, synced trace_replay_catalog.json
    └── src/app/                   # Angular 22 standalone PWA (core/, shared/, features/) + 20 unit tests
```

</details>

---

## How to Plug a New Adapter in 3 Steps

Because ports are owned by `application/` via structural `typing.Protocol` and paired with reusable **Consumer-Driven Contract Suites** ([`port_contracts.py`](backend/tests/contracts/port_contracts.py)), swapping `SQLite` for `PostgreSQL + pgvector`—or `Gemini` for `Ollama`—requires **zero edits to `domain/` or `application/`**:

1. **Implement the Port Protocol** in `backend/src/aegis_wealth/adapters/`:
   ```python
   from collections.abc import Sequence
   from aegis_wealth.application.ports import DocumentChunk, ScoredChunk
   from aegis_wealth.domain.value_objects import Isin


   class PostgresPgvectorKnowledgeStoreAdapter:
       """Drop-in `HybridKnowledgeStorePort` backed by PostgreSQL tsvector + pgvector."""

       def upsert_chunks(self, chunks: Sequence[DocumentChunk]) -> None: ...

       def search_hybrid(
           self,
           query_text: str,
           query_embedding: Sequence[float],
           *,
           top_k: int = 5,
           isin_filter: Isin | None = None,
       ) -> list[ScoredChunk]: ...
   ```

2. **Inherit the Reusable Contract Test Suite** in `backend/tests/contracts/` to prove Liskov Substitutability (idempotent upserts, RRF ordering, exact ISIN filtering):
   ```python
   from aegis_wealth.adapters.fakes import FakeEmbeddingAdapter
   from aegis_wealth.application.ports import EmbeddingPort, HybridKnowledgeStorePort
   from tests.contracts.port_contracts import HybridKnowledgeStorePortContractSuite


   class TestPostgresKnowledgeStoreContract(HybridKnowledgeStorePortContractSuite):
       def make_knowledge_store_and_embedder(
           self,
       ) -> tuple[HybridKnowledgeStorePort, EmbeddingPort]:
           embedder = FakeEmbeddingAdapter(dimension=8)
           return PostgresPgvectorKnowledgeStoreAdapter(dsn="..."), embedder
   ```

3. **Wire It in the Composition Root** ([`api/dependencies.py`](backend/src/aegis_wealth/api/dependencies.py)) and run `uv run lint-imports && uv run pytest`.

---

## Try It in One Click & Local Development

### 1. Instant Browser Demo (`Trace Replay` Mode — Zero Setup)

Open **[miguelrm90.github.io/aegis-wealth](https://miguelrm90.github.io/aegis-wealth/)** on desktop or mobile:
- Explore the 4 canonical European retail investment workflows (*PRIIPs KID Retrieval*, *20-Year TER Drag*, *IRPF Art. 94 vs. ETF FIFO*, and *MiFID II Guardrail Short-Circuit*).
- Click any node in the **Deterministic State Graph (DAG)**, inspect `BM25` / `Cosine` / `RRF` fusion ranks, verify exact `DecimalString` tool inputs/outputs, or install it as an **Offline PWA**.

### 2. Local Full-Stack & Live Gemini Mode (`127.0.0.1` Loopback)

**Prerequisites:** Python 3.12+ with [`uv`](https://docs.astral.sh/uv/) · Node.js 24 with `pnpm` · sibling checkout of [`pwa-ui-core`](https://github.com/MiguelRM90/pwa-ui-core) at `../pwa-ui-core` ([`ADR-0011`](docs/adr/0011-pwa-ui-core-consumption.md)).

```bash
# 1. Clone pwa-ui-core and aegis-wealth side by side
git clone https://github.com/MiguelRM90/pwa-ui-core.git
git clone https://github.com/MiguelRM90/aegis-wealth.git
cd aegis-wealth

# 2. Backend setup & optional Free-Tier Gemini key (https://aistudio.google.com/apikey)
cd backend
uv sync --dev
cp .env.example .env   # Paste GEMINI_API_KEY into backend/.env (git-ignored)
uv run python -m aegis_wealth.api.server --live   # Binds strictly to 127.0.0.1:8000

# 3. In a second terminal: start the Angular 22 White-Box PWA on http://localhost:4200
cd ../frontend
pnpm install
pnpm run start         # Toggle "Live API" in the top header to run custom queries
```

| Workspace | Command | Description |
| :--- | :--- | :--- |
| `backend/` | `uv run pytest` | Run 301 deterministic unit, Hypothesis, security & port contract tests (`0` network calls) |
| `backend/` | `uv run ruff check . && uv run pyright && uv run lint-imports` | Enforce lint, strict static types, and hexagonal layer boundaries |
| `backend/` | `uv run python -m aegis_wealth.api.server --live` | Launch loopback-guarded FastAPI server (`127.0.0.1:8000`) in Live Gemini mode |
| `backend/` | `uv run python -m aegis_wealth.api.trace_exporter --mode live --sync-frontend` | Re-record the 4 Trace Replay scenarios against live Gemini with zero-secret verification |
| `backend/` | `uv run python -m evals.comparator --include-cost-experiments` | Generate the multi-tier model & cost-optimization benchmark report |
| `frontend/` | `pnpm run typecheck && pnpm run test` | Run strict TypeScript + Angular template checks and 20 unit/contract tests (`node --test`) |
| `frontend/` | `pnpm run build:gh-pages` | Sync static traces and build production offline PWA bundle (`--base-href /aegis-wealth/`) |

### 3. External MCP Client Integration (Claude Desktop / Cursor / IDEs)

Expose all 11 exact `Decimal` quantitative and Spanish IRPF engines directly to any MCP-compatible client over `stdio`:

```json
{
  "mcpServers": {
    "aegis-wealth": {
      "command": "uv",
      "args": [
        "--directory",
        "/absolute/path/to/aegis-wealth/backend",
        "run",
        "python",
        "-m",
        "aegis_wealth.adapters.mcp_server"
      ]
    }
  }
}
```

---

## Documentation & ADR Catalog

- [**Engineering Blueprint & Roadmap**](AI_PROJECT_BLUEPRINT.md) — Mission, architectural principles, MVP scope, and 5-phase delivery plan.
- [**01 — Business Case, KPIs & MiFID II / EU AI Act Taxonomy**](docs/01-BUSINESS-CASE.md) — Operational friction audit, target SLOs, and closed intent compliance gates.
- [**02 — Spanish Tax & Financial Domain Rules**](docs/02-DOMAIN-RULES.md) — Statutory LIRPF equations (BOE), FIFO, two-month rule, Art. 94 transfers, and corpus manifest.
- [**03 — Hexagonal Architecture & Hybrid RAG Pipeline**](docs/03-ARCHITECTURE.md) — Layer invariants, structure-aware PRIIPs chunking, RRF fusion, and DAG orchestration.
- [**04 — LLMOps Evaluation Suite & Model Benchmarks**](docs/04-EVALUATION-AND-BENCHMARKS.md) — 25-case adversarial Golden Dataset, RAG Triad Judge, semantic cache guard, and Pareto matrix.
- [**Architecture Decision Records (`ADR-0001` – `ADR-0012`)**](docs/adr/README.md) — Immutable records covering Spain IRPF scope, zero-cost topology, `Pydantic v2`, Gemini Free Tier, MCP, `Decimal` rounding, and `pwa-ui-core`.

---

## Security, Privacy & Regulatory Disclaimer

- **Zero API Key Exposure**: `GEMINI_API_KEY` lives exclusively in `backend/.env` (`SecretStr`, git-ignored), `server.py` refuses non-loopback `0.0.0.0` binds, FastAPI rejects non-loopback `Origin` headers with `HTTP 403`, and CI scans static bundles against credential patterns before every deployment.
- **No Personal Data**: Never enter personal identity information or real brokerage account data when running against the Google Gemini Free Tier ([`ADR-0003`](docs/adr/0003-zero-cost-deployment-topology.md)).
- **Educational Scope (MiFID II & EU AI Act Art. 50)**: Aegis Wealth is an open-source engineering and educational simulation platform. Nothing in this repository or its demo constitutes personalized investment, legal, or tax advice.

---

## License

[MIT](LICENSE) © [MiguelRM90](https://github.com/MiguelRM90)
