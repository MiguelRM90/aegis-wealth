---
trigger: glob
globs: "**/backend/**"
---

# Rule 03: Python Backend Standards

## 1. General

- Clean Code and SOLID: small single-purpose functions, intention-revealing English names, high cohesion, low coupling.
- Minimal comments: only for formulas, regulatory rules (cite the article), edge cases, or non-obvious decisions.
- All code, tests, docstrings, comments, and commit messages in English (Conventional Commits).

## 2. Toolchain (ADR-0009)

- `uv` only (`uv add`, `uv sync`, `uv run`). Never `pip` or `poetry`.
- `Ruff` for linting and formatting; `Pyright` in strict mode (no Mypy).
- `pytest` + `Hypothesis`; 100% **branch** coverage for `domain/`.
- `import-linter` contracts for layer boundaries.

## 3. Typing

- Python 3.12+ syntax: `list[str]`, `X | None`, `type` aliases, PEP 695 generics (`class Box[T]:`), `typing.Protocol`.
- Every function, method, and attribute is annotated.
- No `Any`. At untyped third-party boundaries, narrow immediately with Pydantic validation or type guards.

## 4. Data Contracts (ADR-0005)

- Pydantic v2 in all layers. Domain models use `ConfigDict(frozen=True, extra="forbid")`.
- Settings via `pydantic-settings`, secrets only from `.env` (never committed).

## 5. Tests vs. Evals

- `tests/`: deterministic, offline, fast; run in CI on every push.
- `evals/`: real LLM calls, rate-limited for the Gemini free tier; run manually and never in default CI.
