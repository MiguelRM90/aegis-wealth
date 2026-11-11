# 0005. Pydantic v2 across all layers

- **Status**: Accepted
- **Date**: 2026-11-11

## Context

Domain models could use either standard-library `dataclasses` (maximum purity) or Pydantic. The developer is new to Python; learning two modelling approaches adds cognitive load without clear benefit.

## Decision

Use Pydantic v2 in all layers, including `domain`. Domain models use `ConfigDict(frozen=True, extra="forbid")`. Pydantic is a pure data library (no I/O), comparable to C# records with validation attributes.

Domain purity is protected by forbidding I/O, SDKs, drivers, and frameworks in `domain`, not by forbidding Pydantic.

## Consequences

- One modelling tool: validation, immutability, JSON schema generation for LLM structured outputs and tools.
- The domain depends on a third-party library; acceptable given Pydantic's stability and ubiquity.
