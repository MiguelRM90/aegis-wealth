# 0012. Market data and document corpus

- **Status**: Accepted
- **Date**: 2026-11-11

## Context

DCA/DVA simulations, tracking difference, and rebalancing need historical prices. Free market data APIs often have terms of service that forbid redistribution. KID PDFs are copyrighted by fund managers.

## Decision

- **Market data**: `MarketDataPort` with a CSV adapter. The repository ships a small **synthetic** dataset for tests and demos. Real series (e.g. NAV history downloaded manually from the fund manager's website) are stored locally in a git-ignored folder.
- **Corpus**: 8–12 Spanish-language KIDs of ETFs and index funds popular in Spain (accumulating and distributing, at least one transferable index fund). The repository stores a manifest (URL, ISIN, SHA-256) and a download script; PDFs are never committed.

## Consequences

- No licensing issues and fully reproducible pipelines (checksums detect document changes).
- Demo figures from synthetic data must be labelled as illustrative.
