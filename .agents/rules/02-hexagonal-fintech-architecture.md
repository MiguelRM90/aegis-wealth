---
trigger: always_on
---

# Rule 02: Hexagonal Architecture & Fintech Determinism

## 1. Layers and Dependency Rule

```text
backend/src/aegis_wealth/
├── domain/        # Entities, value objects, pure quantitative & tax engines
├── application/   # Use cases, agent state machine, ports (typing.Protocol), ToolRegistry
├── adapters/      # Port implementations: llm, embeddings, knowledge_store, ingestion, market_data, mcp_server
└── api/           # FastAPI routers and composition root (dependency wiring)
backend/tests/     # Deterministic unit + contract tests (CI)
backend/evals/     # Golden dataset + eval runner (real LLM, manual)
```

- Dependencies point inward: `domain` ← `application` ← `adapters` / `api`.
- `domain` imports only the standard library and `pydantic`. No I/O, no clock or randomness without injection, no SDKs, no database drivers, no web frameworks.
- **Ports are defined in `application/`** by the code that consumes them: `LLMProviderPort`, `EmbeddingPort`, `HybridKnowledgeStorePort`, `MarketDataPort`, `DocumentParserPort`.
- Every port has a reusable **contract test suite**; every adapter must pass it. Tests use deterministic fakes, never real APIs.
- Boundaries are enforced by `import-linter` in CI.
- Tools: domain engines are registered in an in-process `ToolRegistry`; the MCP server is an adapter exposing the same tools externally (ADR-0008). Do not route internal calls through MCP.

## 2. Mathematical Determinism (ADR-0010)

1. **No `float`** for money, percentages, share quantities, prices, or taxes. Use `decimal.Decimal` wrapped in domain value objects (`Money`, `Percentage`, `Shares`).
2. **Rounding policy**:
   - EUR amounts: 2 decimals, `ROUND_HALF_UP` (euro rounding convention, Regulation (EC) 1103/97).
   - Share quantities: 6 decimals, `ROUND_HALF_UP` unless the use case states otherwise.
   - Quantize only at boundaries (presentation, persistence, legal output); never in intermediate steps.
3. **Serialization**: decimals travel as JSON strings; the frontend formats them and never converts them to `number`.
4. **The LLM never does arithmetic.** It classifies intent, extracts parameters, rewrites queries, and synthesizes grounded answers.

## 3. Spanish Tax Domain (ADR-0002)

- Tax brackets and thresholds are data versioned per fiscal year (`TaxYearParameters`), never hardcoded in engines.
- Model FIFO for homogeneous securities, the two-month loss deferral rule, tax-free transfers between investment funds (not ETFs), and accumulating vs. distributing income treatment.
- Each rule cites its legal source (article of Ley 35/2006 LIRPF) in a docstring.

## 4. Regulatory Grounding & Compliance

- Every factual claim about a fund (ISIN, TER, replication, distribution policy, SRI) cites document ID and section.
- Requests for personal recommendations or price predictions are refused deterministically by the compliance guardrail, following the intent taxonomy defined in Phase 1.
