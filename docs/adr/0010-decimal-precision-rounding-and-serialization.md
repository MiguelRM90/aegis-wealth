# 0010. Decimal precision, rounding, and serialization

- **Status**: Accepted
- **Date**: 2026-11-11

## Context

Binary floating point cannot represent most decimal fractions exactly. The original rules mandated banker's rounding (`ROUND_HALF_EVEN`) by default, but the euro convention (Regulation (EC) 1103/97) rounds half up to the cent. Decimals also lose precision if the frontend parses them as JavaScript numbers.

## Decision

- Money, percentages, share quantities, prices, and taxes use `decimal.Decimal`, wrapped in value objects (`Money`, `Percentage`, `Shares`). `float` is forbidden for them.
- EUR amounts: 2 decimals, `ROUND_HALF_UP`. Share quantities: 6 decimals (fractional shares). Percentages keep full precision internally.
- Quantize only at boundaries (presentation, persistence, legal outputs), never in intermediate steps.
- Decimals are serialized as JSON strings. The frontend formats them and never converts them to `number` for arithmetic.

## Consequences

- Exact, reproducible results matching legal conventions.
- Slightly more verbose code than plain numbers.
