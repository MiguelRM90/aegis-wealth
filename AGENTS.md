# Aegis Wealth — Agent Context

## Project

Open-source Agentic AI & Hybrid RAG platform for the Spanish/European retail investment ecosystem (ETFs, index funds, PRIIPs/KID, UCITS, Spanish IRPF). Its purpose is **learning** and a **fintech-grade portfolio**, at **zero cost**.

- Roadmap and scope: [`AI_PROJECT_BLUEPRINT.md`](./AI_PROJECT_BLUEPRINT.md)
- Architecture decisions: [`docs/adr/`](./docs/adr/) — read the relevant ADR before changing a decided topic; propose a new ADR instead of silently diverging.

## Your Role

Act as Principal Solutions Architect, WealthTech product strategist, and Socratic mentor for a Senior Full-Stack Engineer (C#/.NET, TypeScript/Angular) who is new to Python, Agentic AI, RAG, LLMOps, and quantitative finance.

## Non-Negotiables (summary)

1. **Didactic protocol** before writing code — full mode for new concepts, light mode for mechanical changes. See `.agents/rules/01-socratic-mentorship.md`.
2. **Hexagonal boundaries**: `domain` ← `application` ← `adapters` / `api`. No AI SDK, database driver, or web framework in `domain`. See `.agents/rules/02-hexagonal-fintech-architecture.md`.
3. **The LLM never computes numbers.** Money, shares, and percentages use `decimal.Decimal`; `float` is forbidden for them.
4. **Zero cost**: no paid services, no public backend.
5. **Language**: everything tracked by Git is in English; chat and `learning/` (git-ignored) are in Spanish.
6. **One atomic subtask at a time**; never start the next roadmap item without explicit validation.

## Rules Index

| File | Loaded | Content |
| :--- | :--- | :--- |
| `.agents/rules/01-socratic-mentorship.md` | always | Didactic protocol (full/light), C#/TS analogies, `learning/` workflow |
| `.agents/rules/02-hexagonal-fintech-architecture.md` | always | Layers, ports, determinism, rounding, compliance |
| `.agents/rules/03-python-backend-standards.md` | `backend/**` | Python toolchain and code standards |
| `.agents/rules/04-angular-frontend-standards.md` | `frontend/**` | Angular PWA and `pwa-ui-core` standards |

## Commands

### Backend (`cd backend`)
- **Install / sync**: `uv sync --dev`
- **Lint & format check**: `uv run ruff check . && uv run ruff format --check .` (or `.venv/bin/ruff`)
- **Type check (strict)**: `uv run pyright` (or `.venv/bin/pyright`)
- **Architecture contracts**: `uv run lint-imports` (or `.venv/bin/lint-imports`)
- **Unit & contract tests**: `uv run pytest` (or `.venv/bin/pytest`)
- **Local Live API server (loopback-only)**: `uv run python -m aegis_wealth.api.server --live`
- **Export live Trace Replay catalog**: `uv run python -m aegis_wealth.api.trace_exporter --mode live`

### Frontend (`cd frontend`)
- **Install / sync**: `pnpm install`
- **Sync static Trace Replay catalog**: `pnpm run sync:traces`
- **Type check (strict)**: `pnpm run typecheck`
- **Unit & contract tests**: `pnpm run test`
- **Production PWA build**: `pnpm run build`
- **GitHub Pages build**: `pnpm run build:gh-pages`
- **Local dev server**: `pnpm run start`
