"""Pure quantitative financial engines (ISIN inspector, TER drag, DCA vs. DVA, rebalancing).

Implements Section 2 of `docs/02-DOMAIN-RULES.md` and ADR-0010 (exact Decimal
arithmetic with boundary quantization).
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from decimal import Decimal
from enum import StrEnum

from pydantic import BaseModel, ConfigDict

from aegis_wealth.domain.value_objects import (
    Isin,
    Money,
    Percentage,
    Shares,
    validate_isin_checksum,
)

_COUNTRY_PATTERN = re.compile(r"^[A-Z]{2}$")
_NSIN_PATTERN = re.compile(r"^[A-Z0-9]{9}$")
_PREFIX_11_PATTERN = re.compile(r"^[A-Z]{2}[A-Z0-9]{9}$")


def compute_isin_check_digit(prefix_11: str) -> str:
    """Compute the ISO 6166 Luhn mod-10 check digit for an 11-character ISIN prefix."""
    normalized = prefix_11.strip().upper()
    if not _PREFIX_11_PATTERN.match(normalized):
        raise ValueError(
            f"Invalid 11-character ISIN prefix {prefix_11!r}: expected 2 letters + 9 alphanumerics."
        )

    expanded_digits = "".join(ch if ch.isdigit() else str(ord(ch) - 55) for ch in normalized)

    # In the full 12-char ISIN, the rightmost digit of the 11-char prefix sits at index 1
    # (second from right), so even indices (0, 2, 4...) in reversed(expanded_digits) are doubled.
    total = 0
    for idx, digit_char in enumerate(reversed(expanded_digits)):
        digit = int(digit_char)
        if idx % 2 == 0:
            doubled = digit * 2
            total += doubled - 9 if doubled >= 10 else doubled
        else:
            total += digit

    return str((10 - (total % 10)) % 10)


class IsinInspectionResult(BaseModel):
    """Structured diagnostic result for ISIN validation tools."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    normalized_input: str
    is_valid: bool
    country_code: str | None = None
    nsin: str | None = None
    provided_check_digit: str | None = None
    expected_check_digit: str | None = None
    error_reason: str | None = None


def inspect_isin(raw_code: str) -> IsinInspectionResult:
    """Inspect a candidate ISIN string and return a structured diagnostic without raising."""
    normalized = raw_code.strip().upper()
    if len(normalized) != 12:
        return IsinInspectionResult(
            normalized_input=normalized,
            is_valid=False,
            error_reason=f"Expected length 12, got {len(normalized)}.",
        )

    country_code = normalized[:2]
    nsin = normalized[2:11]
    provided_check = normalized[11]

    if not _COUNTRY_PATTERN.match(country_code):
        return IsinInspectionResult(
            normalized_input=normalized,
            is_valid=False,
            error_reason="First 2 characters must be ISO 3166-1 alpha-2 letters (A-Z).",
        )

    if not _NSIN_PATTERN.match(nsin):
        return IsinInspectionResult(
            normalized_input=normalized,
            is_valid=False,
            country_code=country_code,
            error_reason="Characters 3-11 (NSIN) must be alphanumeric (A-Z, 0-9).",
        )

    expected_check = compute_isin_check_digit(normalized[:11])
    if not provided_check.isdigit():
        return IsinInspectionResult(
            normalized_input=normalized,
            is_valid=False,
            country_code=country_code,
            nsin=nsin,
            provided_check_digit=provided_check,
            expected_check_digit=expected_check,
            error_reason="Character 12 (check digit) must be numeric (0-9).",
        )

    if not validate_isin_checksum(normalized):
        return IsinInspectionResult(
            normalized_input=normalized,
            is_valid=False,
            country_code=country_code,
            nsin=nsin,
            provided_check_digit=provided_check,
            expected_check_digit=expected_check,
            error_reason=(
                f"Luhn mod-10 checksum mismatch: got {provided_check!r}, "
                f"expected {expected_check!r}."
            ),
        )

    return IsinInspectionResult(
        normalized_input=normalized,
        is_valid=True,
        country_code=country_code,
        nsin=nsin,
        provided_check_digit=provided_check,
        expected_check_digit=expected_check,
    )


class TerDragResult(BaseModel):
    """Compounded fee erosion result over an investment horizon (Section 2.2)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    initial_capital: Money
    annual_gross_return: Percentage
    annual_ter: Percentage
    years: int
    gross_terminal_wealth: Money
    net_terminal_wealth: Money
    total_fee_drag: Money
    fee_drag_share_of_gross: Percentage


class TerComparisonResult(BaseModel):
    """Side-by-side compounded TER comparison between two investment vehicles."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    vehicle_a: TerDragResult
    vehicle_b: TerDragResult
    net_wealth_difference: Money


def calculate_ter_drag(
    *,
    initial_capital: Money,
    annual_gross_return: Percentage,
    annual_ter: Percentage,
    years: int,
) -> TerDragResult:
    """Compute compounded gross wealth, net wealth, and total fee drag over `years`."""
    if initial_capital.amount <= Decimal(0):
        raise ValueError("initial_capital must be strictly positive.")
    if years <= 0:
        raise ValueError("years must be a positive integer.")
    if annual_ter.as_rate < Decimal(0):
        raise ValueError("annual_ter cannot be negative.")

    gross_base = Decimal(1) + annual_gross_return.as_rate
    net_base = gross_base - annual_ter.as_rate
    if net_base <= Decimal(0):
        raise ValueError("Net annual growth factor (1 + r - TER) must be positive.")

    gross_factor = gross_base**years
    net_factor = net_base**years

    raw_gross = initial_capital.multiply(gross_factor)
    raw_net = initial_capital.multiply(net_factor)
    raw_drag = raw_gross - raw_net

    gross_quantized = raw_gross.quantize()
    net_quantized = raw_net.quantize()
    drag_quantized = (gross_quantized - net_quantized).quantize()
    drag_share = Percentage(rate=raw_drag.amount / raw_gross.amount)

    return TerDragResult(
        initial_capital=initial_capital.quantize(),
        annual_gross_return=annual_gross_return,
        annual_ter=annual_ter,
        years=years,
        gross_terminal_wealth=gross_quantized,
        net_terminal_wealth=net_quantized,
        total_fee_drag=drag_quantized,
        fee_drag_share_of_gross=drag_share,
    )


def compare_ter_drag(
    *,
    initial_capital: Money,
    annual_gross_return: Percentage,
    ter_vehicle_a: Percentage,
    ter_vehicle_b: Percentage,
    years: int,
) -> TerComparisonResult:
    """Compare compounded fee erosion between Vehicle A and Vehicle B over `years`."""
    res_a = calculate_ter_drag(
        initial_capital=initial_capital,
        annual_gross_return=annual_gross_return,
        annual_ter=ter_vehicle_a,
        years=years,
    )
    res_b = calculate_ter_drag(
        initial_capital=initial_capital,
        annual_gross_return=annual_gross_return,
        annual_ter=ter_vehicle_b,
        years=years,
    )
    return TerComparisonResult(
        vehicle_a=res_a,
        vehicle_b=res_b,
        net_wealth_difference=(res_a.net_terminal_wealth - res_b.net_terminal_wealth).quantize(),
    )


class PeriodStep(BaseModel):
    """Single period state in a DCA or DVA investment simulation."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    period: int
    nav: Money
    contribution: Money
    shares_delta: Decimal
    cumulative_shares: Shares
    cumulative_invested: Money
    portfolio_value: Money


class StrategySummary(BaseModel):
    """Aggregated outcome of a periodic investment strategy (DCA or DVA)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    total_invested: Money
    final_shares: Shares
    final_portfolio_value: Money
    profit_loss: Money
    average_cost_per_share: Money
    steps: tuple[PeriodStep, ...]


class DcaVsDvaResult(BaseModel):
    """Comparison between Dollar-Cost Averaging (DCA) and Dollar-Value Averaging (DVA)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    periodic_amount: Money
    allow_selling: bool
    dca: StrategySummary
    dva: StrategySummary


def simulate_dca_vs_dva(
    *,
    periodic_amount: Money,
    nav_series: Sequence[Money],
    allow_selling: bool = False,
) -> DcaVsDvaResult:
    """Simulate DCA vs. DVA across `nav_series` (Section 2.3 of `docs/02-DOMAIN-RULES.md`).

    When `allow_selling=False` (default for Spanish retail investors avoiding taxable sales),
    DVA contributions are floored at 0.00 EUR whenever the portfolio exceeds the target path.
    """
    if periodic_amount.amount <= Decimal(0):
        raise ValueError("periodic_amount must be strictly positive.")
    if not nav_series:
        raise ValueError("nav_series cannot be empty.")

    currency = periodic_amount.currency
    for nav in nav_series:
        if nav.currency != currency:
            raise ValueError("All NAV prices must match periodic_amount currency.")
        if nav.amount <= Decimal(0):
            raise ValueError("All NAV prices must be strictly positive.")

    dca_shares = Decimal(0)
    dca_invested = Money.zero(currency=currency)
    dca_steps: list[PeriodStep] = []

    dva_shares = Decimal(0)
    dva_invested = Money.zero(currency=currency)
    dva_steps: list[PeriodStep] = []

    for period, nav in enumerate(nav_series, start=1):
        # 1. DCA step: fixed contribution P
        dca_contrib = periodic_amount
        dca_delta = dca_contrib.amount / nav.amount
        dca_shares += dca_delta
        dca_invested = dca_invested + dca_contrib
        dca_value = nav.multiply(dca_shares)

        dca_steps.append(
            PeriodStep(
                period=period,
                nav=nav.quantize(),
                contribution=dca_contrib.quantize(),
                shares_delta=dca_delta,
                cumulative_shares=Shares(quantity=dca_shares).quantize(),
                cumulative_invested=dca_invested.quantize(),
                portfolio_value=dca_value.quantize(),
            )
        )

        # 2. DVA step: target value V_t = t * P
        target_value = periodic_amount.multiply(period)
        pre_contrib_value = nav.multiply(dva_shares)
        raw_needed = target_value - pre_contrib_value

        if not allow_selling and raw_needed.amount < Decimal(0):
            dva_contrib = Money.zero(currency=currency)
            dva_delta = Decimal(0)
        else:
            dva_contrib = raw_needed
            dva_delta = dva_contrib.amount / nav.amount

        dva_shares += dva_delta
        dva_invested = dva_invested + dva_contrib
        dva_value = nav.multiply(dva_shares)

        dva_steps.append(
            PeriodStep(
                period=period,
                nav=nav.quantize(),
                contribution=dva_contrib.quantize(),
                shares_delta=dva_delta,
                cumulative_shares=Shares(quantity=dva_shares).quantize(),
                cumulative_invested=dva_invested.quantize(),
                portfolio_value=dva_value.quantize(),
            )
        )

    final_nav = nav_series[-1]
    dca_final_val = final_nav.multiply(dca_shares).quantize()
    dca_total_inv = dca_invested.quantize()
    dca_avg_cost = Money(amount=dca_invested.amount / dca_shares, currency=currency).quantize()

    dva_final_val = final_nav.multiply(dva_shares).quantize()
    dva_total_inv = dva_invested.quantize()
    dva_avg_cost = Money(amount=dva_invested.amount / dva_shares, currency=currency).quantize()

    return DcaVsDvaResult(
        periodic_amount=periodic_amount.quantize(),
        allow_selling=allow_selling,
        dca=StrategySummary(
            total_invested=dca_total_inv,
            final_shares=Shares(quantity=dca_shares).quantize(),
            final_portfolio_value=dca_final_val,
            profit_loss=(dca_final_val - dca_total_inv).quantize(),
            average_cost_per_share=dca_avg_cost,
            steps=tuple(dca_steps),
        ),
        dva=StrategySummary(
            total_invested=dva_total_inv,
            final_shares=Shares(quantity=dva_shares).quantize(),
            final_portfolio_value=dva_final_val,
            profit_loss=(dva_final_val - dva_total_inv).quantize(),
            average_cost_per_share=dva_avg_cost,
            steps=tuple(dva_steps),
        ),
    )


class RebalanceTradeAction(StrEnum):
    """Direction of a portfolio rebalancing adjustment."""

    BUY = "BUY"
    SELL = "SELL"
    HOLD = "HOLD"


class PortfolioHolding(BaseModel):
    """Current valuation and target allocation weight for a single portfolio holding."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    isin: Isin
    current_value: Money
    target_weight: Percentage


class RebalanceTrade(BaseModel):
    """Computed rebalancing instruction for a single portfolio holding."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    isin: Isin
    current_value: Money
    current_weight: Percentage
    target_weight: Percentage
    target_value: Money
    weight_drift: Percentage
    trade_delta: Money
    action: RebalanceTradeAction


class RebalancingPlan(BaseModel):
    """Complete portfolio rebalancing plan preserving exact capital conservation."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    total_portfolio_value: Money
    trades: tuple[RebalanceTrade, ...]


def calculate_rebalancing(holdings: Sequence[PortfolioHolding]) -> RebalancingPlan:
    """Compute exact buy/sell deltas to restore `holdings` to their target weights."""
    if not holdings:
        raise ValueError("holdings cannot be empty.")

    seen_isins: set[str] = set()
    currency = holdings[0].current_value.currency
    total_weight = Decimal(0)
    raw_total_value = Money.zero(currency=currency)

    for item in holdings:
        if item.isin.value in seen_isins:
            raise ValueError(f"Duplicate ISIN in portfolio holdings: {item.isin.value}")
        seen_isins.add(item.isin.value)

        if item.current_value.currency != currency:
            raise ValueError("All holdings must share the same currency.")
        if item.current_value.amount < Decimal(0):
            raise ValueError("Holding current_value cannot be negative.")
        if item.target_weight.as_rate < Decimal(0) or item.target_weight.as_rate > Decimal(1):
            raise ValueError("Holding target_weight must be between 0% and 100%.")

        total_weight += item.target_weight.as_rate
        raw_total_value = raw_total_value + item.current_value

    if total_weight != Decimal(1):
        raise ValueError(
            f"Target weights must sum to 100% (1.0), got {total_weight * Decimal(100)}%."
        )
    if raw_total_value.amount <= Decimal(0):
        raise ValueError("Total portfolio value must be strictly positive.")

    quantized_currents = [h.current_value.quantize() for h in holdings]
    total_value = Money.zero(currency=currency)
    for qc in quantized_currents:
        total_value = total_value + qc

    quantized_targets = [total_value.multiply(h.target_weight).quantize() for h in holdings]

    # Reconcile any cent rounding residual on the largest target weight slice so sum(deltas) == 0.00
    sum_targets = Money.zero(currency=currency)
    for qt in quantized_targets:
        sum_targets = sum_targets + qt
    residual = total_value - sum_targets
    if residual.amount != Decimal(0):
        anchor_idx = max(range(len(holdings)), key=lambda i: holdings[i].target_weight.as_rate)
        quantized_targets[anchor_idx] = (quantized_targets[anchor_idx] + residual).quantize()

    trades: list[RebalanceTrade] = []
    for idx, item in enumerate(holdings):
        curr_val = quantized_currents[idx]
        targ_val = quantized_targets[idx]
        curr_weight = Percentage(rate=curr_val.amount / total_value.amount)
        drift = curr_weight - item.target_weight
        delta = (targ_val - curr_val).quantize()

        if delta.amount > Decimal(0):
            action = RebalanceTradeAction.BUY
        elif delta.amount < Decimal(0):
            action = RebalanceTradeAction.SELL
        else:
            action = RebalanceTradeAction.HOLD

        trades.append(
            RebalanceTrade(
                isin=item.isin,
                current_value=curr_val,
                current_weight=curr_weight,
                target_weight=item.target_weight,
                target_value=targ_val,
                weight_drift=drift,
                trade_delta=delta,
                action=action,
            )
        )

    return RebalancingPlan(
        total_portfolio_value=total_value,
        trades=tuple(trades),
    )
