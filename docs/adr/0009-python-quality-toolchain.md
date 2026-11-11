# 0009. Python quality toolchain

- **Status**: Accepted
- **Date**: 2026-11-11

## Context

The developer expects compile-time safety comparable to C# and TypeScript strict mode. Running both Pyright and Mypy duplicates work and produces conflicting diagnostics.

## Decision

- `uv` for Python versions, environments, dependencies, and lockfile.
- `Ruff` for linting and formatting.
- `Pyright` in strict mode as the only type checker.
- `pytest` for tests, `Hypothesis` for property-based testing of financial invariants, `pytest-cov` with 100% branch coverage required for `domain/`.
- `import-linter` for layer contracts.
- `pre-commit` hooks and a GitHub Actions CI workflow running all of the above (excluding evals).

## Consequences

- Fast feedback and strong guarantees from day one.
- Strict typing slows initial progress with untyped third-party libraries; narrow them at the boundary.
