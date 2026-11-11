# 0003. Zero-cost deployment topology

- **Status**: Accepted
- **Date**: 2026-11-11

## Context

The project must cost nothing. GitHub Pages hosts only static files, free serverless tiers either sleep, require a credit card, or would expose the owner's API key to anonymous visitors. Bring-Your-Own-Key in the browser would require duplicating the orchestrator in TypeScript.

## Decision

- **Monorepo** with `backend/` and `frontend/`.
- **GitHub Pages** serves the Angular PWA in **Trace Replay** mode: pre-recorded JSON execution traces, generated locally against the real Gemini API and committed to the frontend.
- **Live mode runs locally only**: FastAPI backend + Angular dev server, using the developer's free-tier Gemini key from `.env`.
- **BYOK** means cloning the repository and providing your own key in `.env`. No public backend exists.

```mermaid
flowchart LR
    subgraph Local
        API["FastAPI + Agent"] --> GEM["Gemini API free tier"]
        API --> DB[("SQLite FTS5 + sqlite-vec")]
        API -- "export traces" --> TR["frontend/public/traces"]
        UI1["Angular dev server"] -- "Live" --> API
    end
    subgraph Pages["GitHub Pages"]
        UI2["Angular PWA"] -- "Trace Replay" --> TRS["static traces"]
    end
    TR -- "commit + CI" --> Pages
```

## Consequences

- Zero hosting cost and zero risk of quota abuse.
- Reviewers see the full reasoning pipeline without any API key.
- The public demo cannot answer arbitrary new questions; that requires running locally.
- The Gemini free tier may use prompts to improve Google products: never send personal or real portfolio data.
