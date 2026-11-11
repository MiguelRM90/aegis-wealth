---
trigger: glob
globs: "**/frontend/**"
---

# Rule 04: Angular Frontend Standards

## 1. Tooling

- `pnpm` only (`pnpm install`, `pnpm add`, `pnpm run`).
- Angular 22 standalone application, `@angular/build:application`, TypeScript `strict: true`, no `any`.

## 2. Components

- Separate `.component.ts`, `.component.html`, and `.component.css` files; no inline templates.
- `ChangeDetectionStrategy.OnPush` and Signals (`signal`, `computed`, `effect`, `input`, `output`).
- Structure: `core/`, `shared/`, `features/<feature>/`, with barrel `index.ts` files.

## 3. Design System (ADR-0011)

- Dependency: `"pwa-ui-core": "file:../../pwa-ui-core"` (the library is a sibling of the repository root).
- CI clones it before installing: `git clone --depth 1 https://github.com/MiguelRM90/pwa-ui-core.git ../pwa-ui-core`.
- `@import "pwa-ui-core/styles";`, brand colors via `--pwa-brand-500` / `--pwa-brand-600`. No Tailwind.
- Reuse `pwa-ui-core/components` and `pwa-ui-core/services` before creating new UI primitives.

## 4. Domain Data

- Decimal values arrive as strings and are only formatted for display; never convert them to `number` for arithmetic.

## 5. PWA

- `@angular/service-worker` with `ngsw-config.json`, `public/manifest.webmanifest`, safe-area insets, mobile-first layout.
- Trace Replay is the default mode and must work fully offline with the bundled traces.
