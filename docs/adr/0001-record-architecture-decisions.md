# 0001. Record architecture decisions

- **Status**: Accepted
- **Date**: 2026-11-11

## Context

The project is a learning vehicle and a public portfolio. Design choices must be deliberate, explainable to reviewers, and stable across AI-assisted sessions that have no memory of previous conversations.

## Decision

Record every significant architectural or domain decision as a short ADR in `docs/adr/`. AI agents must read the relevant ADR before working on a decided topic and propose a new ADR instead of silently diverging.

## Consequences

- Decisions become reviewable, versioned, and searchable.
- Small overhead per decision; superseding requires a new file rather than editing history.
