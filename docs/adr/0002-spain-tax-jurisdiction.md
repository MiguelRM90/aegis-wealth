# 0002. Spain (IRPF) as tax jurisdiction

- **Status**: Accepted
- **Date**: 2026-11-11

## Context

Capital gains calculations are meaningless without a jurisdiction. The target market is Spanish retail investors using neobrokers, where the ETF vs. index fund choice has large tax consequences.

## Decision

Model Spanish personal income tax (IRPF, Ley 35/2006) for investment income. Rules in scope, to be verified against BOE sources during Phase 1:

- **FIFO** for homogeneous securities (art. 37.2).
- **Savings income brackets** (currently 19% to 30%), stored as `TaxYearParameters` data per fiscal year, never hardcoded.
- **Two-month loss deferral rule** for listed homogeneous securities repurchased within two months before or after a loss-making sale (art. 33.5).
- **Tax-free transfers between investment funds** (*traspasos*, art. 94); listed ETFs are excluded.
- **Accumulating vs. distributing**: dividends from distributing funds are taxed yearly as capital income (19% withholding); accumulating funds defer taxation until sale.
- Netting of gains and losses and four-year carry-forward.

Out of scope: regional variations, wealth tax, foreign tax credits, reporting forms (Modelo 720/721).

## Consequences

- Enables a differentiating use case: ETF vs. transferable index fund after tax.
- Legal parameters change yearly; versioned data keeps engines stable.
- Each rule implementation cites its legal article in a docstring.
- The project provides educational calculations, not tax advice; the UI must say so.
