# 0004. Layered hexagonal package structure

- **Status**: Accepted
- **Date**: 2026-11-11

## Context

The original layout (`core/`, `ports/`, `adapters/`) had no place for use cases or the agent orchestrator, which needs ports but cannot live in a dependency-free core. Placing ports in their own top-level package that imports domain models while the core imports ports creates a cycle. Generic top-level package names (`core`, `api`) also risk import collisions.

## Decision

```text
backend/src/aegis_wealth/
├── domain/        # entities, value objects, pure engines
├── application/   # use cases, agent state machine, ports, ToolRegistry
├── adapters/      # port implementations
└── api/           # FastAPI + composition root
backend/tests/     # deterministic tests
backend/evals/     # LLM evaluation suite
```

- `src/` layout with a single installable package `aegis_wealth`.
- Dependencies point inward: `domain` ← `application` ← `adapters` / `api`.
- Ports live in `application/` (Dependency Inversion: the consumer owns the contract).
- `import-linter` enforces the layering in CI.
- Every port ships a reusable contract test suite that all adapters must pass.
- The agent orchestrator is a hand-rolled deterministic state machine (no LangGraph or similar) to maximize understanding.

## Consequences

- No circular imports; clear testing seams.
- Architecture rules are verified by tooling, not only by documentation.
- Slightly more packages than a flat layout.
