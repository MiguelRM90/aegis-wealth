# 0006. Gemini API for LLM and embeddings

- **Status**: Accepted
- **Date**: 2026-11-11

## Context

The project must be free and the development machine (8 GB RAM, no usable GPU) cannot run local models. Embeddings were missing from the original design, and KIDs for the Spanish market are written in Spanish, requiring multilingual embeddings.

## Decision

- Google Gemini API (free tier) is the default provider for both inference and embeddings.
- Two ports: `LLMProviderPort` (generation, structured outputs, tool calls) and `EmbeddingPort` (text to vectors).
- Model identifiers and embedding dimensions are configuration, not code.
- Deterministic fake adapters are used in `tests/`; no real API calls in CI.
- Eval runs are throttled to respect free-tier rate limits.

## Consequences

- Zero cost and no local hardware requirements.
- Free-tier prompts may be used by Google: never send personal data.
- Changing the embedding model requires re-indexing (dimension and vector space change).
- Ports keep the door open for other providers without touching domain or application code.
