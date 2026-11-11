# Architecture Decision Records

Lightweight ADRs ([Michael Nygard format](https://cognitect.com/blog/2011/11/15/documenting-architecture-decisions)). One decision per file, immutable once accepted: to change a decision, add a new ADR that supersedes the old one.

| ADR | Title | Status |
| :--- | :--- | :--- |
| [0001](./0001-record-architecture-decisions.md) | Record architecture decisions | Accepted |
| [0002](./0002-spain-tax-jurisdiction.md) | Spain (IRPF) as tax jurisdiction | Accepted |
| [0003](./0003-zero-cost-deployment-topology.md) | Zero-cost deployment topology | Accepted |
| [0004](./0004-layered-hexagonal-package-structure.md) | Layered hexagonal package structure | Accepted |
| [0005](./0005-pydantic-across-all-layers.md) | Pydantic v2 across all layers | Accepted |
| [0006](./0006-gemini-llm-and-embeddings.md) | Gemini API for LLM and embeddings | Accepted |
| [0007](./0007-lightweight-pdf-ingestion.md) | Lightweight PDF ingestion with pdfplumber | Accepted |
| [0008](./0008-mcp-as-driving-adapter.md) | MCP server as an adapter, in-process ToolRegistry | Accepted |
| [0009](./0009-python-quality-toolchain.md) | Python quality toolchain | Accepted |
| [0010](./0010-decimal-precision-rounding-and-serialization.md) | Decimal precision, rounding, and serialization | Accepted |
| [0011](./0011-pwa-ui-core-consumption.md) | Consuming `pwa-ui-core` | Accepted |
| [0012](./0012-market-data-and-document-corpus.md) | Market data and document corpus | Accepted |

## Template

```markdown
# NNNN. Title

- **Status**: Proposed | Accepted | Superseded by NNNN
- **Date**: YYYY-MM-DD

## Context
## Decision
## Consequences
```
