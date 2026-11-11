# 0011. Consuming `pwa-ui-core`

- **Status**: Accepted
- **Date**: 2026-11-11

## Context

`pwa-ui-core` is the owner's shared design system, used by other PWAs as a sibling repository (`file:../pwa-ui-core`). In this monorepo the frontend lives one level deeper, and CI runners do not have the sibling checkout.

## Decision

Follow the pattern already used by other projects (e.g. `bleep-sync`):

- Dependency: `"pwa-ui-core": "file:../../pwa-ui-core"` in `frontend/package.json`.
- CI step before install: `git clone --depth 1 https://github.com/MiguelRM90/pwa-ui-core.git ../pwa-ui-core`.

## Consequences

- No package publishing required; consistent with the owner's other projects.
- Builds track the library's default branch; breaking changes there can break this build.
