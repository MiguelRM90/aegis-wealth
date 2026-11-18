"""Pure Spanish Personal Income Tax (IRPF — Ley 35/2006) domain engines.

Implements Section 3 of `docs/02-DOMAIN-RULES.md`, ADR-0002 (Spanish IRPF tax
jurisdiction), and ADR-0010 (exact Decimal arithmetic with boundary quantization).
"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import date
from decimal import Decimal
from enum import StrEnum
from typing import Self

from pydantic import BaseModel, ConfigDict, model_validator

from aegis_wealth.domain.value_objects import (
    Money,
    Percentage,
    Shares,
    TaxYearParameters,
)


class VehicleType(StrEnum):
    """Legal classification of collective investment vehicles for Spanish IRPF purposes."""

    ETF = "ETF"
    INDEX_FUND = "INDEX_FUND"


class TaxBracketBreakdown(BaseModel):
    """Marginal tax computation for a single savings bracket (Art. 66 & 76 LIRPF)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    lower_bound: Money
    upper_bound: Money | None = None
    marginal_rate: Percentage
    taxable_slice: Money
    tax_due: Money


class SavingsTaxResult(BaseModel):
    """Complete progressive savings base tax calculation for a fiscal year."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    fiscal_year: int
    taxable_base: Money
    total_tax: Money
    net_after_tax: Money
    effective_rate: Percentage
    withholding_amount: Money
    breakdown: tuple[TaxBracketBreakdown, ...]


def calculate_savings_tax(
    *,
    taxable_base: Money,
    params: TaxYearParameters,
    apply_withholding: bool = False,
) -> SavingsTaxResult:
    """Compute progressive Spanish IRPF savings tax across versioned brackets.

    Legal source: Ley 35/2006 (LIRPF) Art. 66, Art. 76, and Art. 101 (19% withholding).
    """
    if taxable_base.amount < Decimal(0):
        raise ValueError("taxable_base cannot be negative.")

    currency = params.savings_brackets[0].lower_bound.currency
    if taxable_base.currency != currency:
        raise ValueError("taxable_base currency must match TaxYearParameters currency.")

    quantized_base = taxable_base.quantize()
    raw_total_tax = Money.zero(currency=currency)
    breakdown_items: list[TaxBracketBreakdown] = []

    for bracket in params.savings_brackets:
        if quantized_base.amount <= bracket.lower_bound.amount:
            break

        if bracket.upper_bound is None:
            slice_amount = quantized_base.amount - bracket.lower_bound.amount
        else:
            capped_top = min(quantized_base.amount, bracket.upper_bound.amount)
            slice_amount = capped_top - bracket.lower_bound.amount

        slice_money = Money(amount=slice_amount, currency=currency)
        slice_tax = slice_money.multiply(bracket.rate)
        raw_total_tax = raw_total_tax + slice_tax

        breakdown_items.append(
            TaxBracketBreakdown(
                lower_bound=bracket.lower_bound.quantize(),
                upper_bound=(
                    bracket.upper_bound.quantize() if bracket.upper_bound is not None else None
                ),
                marginal_rate=bracket.rate,
                taxable_slice=slice_money.quantize(),
                tax_due=slice_tax.quantize(),
            )
        )

    total_tax = raw_total_tax.quantize()
    net_after_tax = (quantized_base - total_tax).quantize()
    effective_rate = (
        Percentage(rate=Decimal(0))
        if quantized_base.amount == Decimal(0)
        else Percentage(rate=total_tax.amount / quantized_base.amount)
    )
    withholding = (
        quantized_base.multiply(params.withholding_rate).quantize()
        if apply_withholding
        else Money.zero(currency=currency)
    )

    return SavingsTaxResult(
        fiscal_year=params.fiscal_year,
        taxable_base=quantized_base,
        total_tax=total_tax,
        net_after_tax=net_after_tax,
        effective_rate=effective_rate,
        withholding_amount=withholding,
        breakdown=tuple(breakdown_items),
    )


class TaxLot(BaseModel):
    """Immutable FIFO acquisition lot for homogeneous securities (Art. 35 & 37.2 LIRPF)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    acquisition_date: date
    shares: Shares
    cost_basis: Money

    @model_validator(mode="after")
    def _validate_positive_shares_and_non_negative_cost(self) -> Self:
        if self.shares.quantity <= Decimal(0):
            raise ValueError("TaxLot shares must be strictly positive.")
        if self.cost_basis.amount < Decimal(0):
            raise ValueError("TaxLot cost_basis cannot be negative.")
        return self

    @classmethod
    def from_purchase(
        cls,
        *,
        acquisition_date: date,
        shares: Shares,
        unit_price: Money,
        purchase_fee: Money | None = None,
    ) -> Self:
        """Create a TaxLot including ancillary purchase brokerage fees (Art. 35 LIRPF)."""
        if unit_price.amount <= Decimal(0):
            raise ValueError("unit_price must be strictly positive.")
        fee = purchase_fee if purchase_fee is not None else Money.zero(currency=unit_price.currency)
        if fee.currency != unit_price.currency:
            raise ValueError("purchase_fee currency must match unit_price currency.")
        if fee.amount < Decimal(0):
            raise ValueError("purchase_fee cannot be negative.")

        total_cost = unit_price.multiply(shares.quantity) + fee
        return cls(
            acquisition_date=acquisition_date,
            shares=shares,
            cost_basis=total_cost,
        )


class ConsumedLotSlice(BaseModel):
    """Portion of a FIFO TaxLot consumed during a sale."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    acquisition_date: date
    shares_sold: Shares
    allocated_cost_basis: Money


class FifoSaleResult(BaseModel):
    """Outcome of a partial or full FIFO sale of homogeneous securities (Art. 37.2 LIRPF)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    shares_sold: Shares
    gross_proceeds: Money
    sale_fee: Money
    net_transmission_value: Money
    allocated_cost_basis: Money
    realized_gain_loss: Money
    consumed_slices: tuple[ConsumedLotSlice, ...]
    remaining_lots: tuple[TaxLot, ...]


def process_fifo_sale(
    *,
    lots: Sequence[TaxLot],
    shares_to_sell: Shares,
    sale_unit_price: Money,
    sale_fee: Money | None = None,
) -> FifoSaleResult:
    """Transmit shares in chronological FIFO order and compute capital gain or loss.

    Legal source: Ley 35/2006 (LIRPF) Art. 35 (ancillary fees) & Art. 37.2 (FIFO rule).
    """
    if not lots:
        raise ValueError("lots cannot be empty.")
    if shares_to_sell.quantity <= Decimal(0):
        raise ValueError("shares_to_sell must be strictly positive.")
    if sale_unit_price.amount <= Decimal(0):
        raise ValueError("sale_unit_price must be strictly positive.")

    currency = sale_unit_price.currency
    effective_fee = sale_fee if sale_fee is not None else Money.zero(currency=currency)
    if effective_fee.currency != currency:
        raise ValueError("sale_fee currency must match sale_unit_price currency.")
    if effective_fee.amount < Decimal(0):
        raise ValueError("sale_fee cannot be negative.")

    total_available = Decimal(0)
    for lot in lots:
        if lot.cost_basis.currency != currency:
            raise ValueError("All lots must share the same currency as sale_unit_price.")
        total_available += lot.shares.quantity

    if shares_to_sell.quantity > total_available:
        raise ValueError("Cannot sell more shares than total available across FIFO lots.")

    ordered_lots = sorted(lots, key=lambda item: item.acquisition_date)
    remaining_to_sell = shares_to_sell.quantity
    total_allocated_cost = Money.zero(currency=currency)
    consumed_slices: list[ConsumedLotSlice] = []
    remaining_lots: list[TaxLot] = []

    for lot in ordered_lots:
        if remaining_to_sell == Decimal(0):
            remaining_lots.append(lot)
            continue

        if lot.shares.quantity <= remaining_to_sell:
            remaining_to_sell -= lot.shares.quantity
            total_allocated_cost = total_allocated_cost + lot.cost_basis
            consumed_slices.append(
                ConsumedLotSlice(
                    acquisition_date=lot.acquisition_date,
                    shares_sold=lot.shares.quantize(),
                    allocated_cost_basis=lot.cost_basis.quantize(),
                )
            )
        else:
            fraction = remaining_to_sell / lot.shares.quantity
            consumed_cost = lot.cost_basis.multiply(fraction)
            leftover_cost = lot.cost_basis - consumed_cost
            leftover_shares = Shares(quantity=lot.shares.quantity - remaining_to_sell)

            total_allocated_cost = total_allocated_cost + consumed_cost
            consumed_slices.append(
                ConsumedLotSlice(
                    acquisition_date=lot.acquisition_date,
                    shares_sold=Shares(quantity=remaining_to_sell).quantize(),
                    allocated_cost_basis=consumed_cost.quantize(),
                )
            )
            remaining_lots.append(
                TaxLot(
                    acquisition_date=lot.acquisition_date,
                    shares=leftover_shares,
                    cost_basis=leftover_cost,
                )
            )
            remaining_to_sell = Decimal(0)

    raw_gross = sale_unit_price.multiply(shares_to_sell.quantity)
    raw_net_transmission = raw_gross - effective_fee
    quantized_net = raw_net_transmission.quantize()
    quantized_cost = total_allocated_cost.quantize()
    quantized_gain_loss = (quantized_net - quantized_cost).quantize()

    return FifoSaleResult(
        shares_sold=shares_to_sell.quantize(),
        gross_proceeds=raw_gross.quantize(),
        sale_fee=effective_fee.quantize(),
        net_transmission_value=quantized_net,
        allocated_cost_basis=quantized_cost,
        realized_gain_loss=quantized_gain_loss,
        consumed_slices=tuple(consumed_slices),
        remaining_lots=tuple(remaining_lots),
    )


class TwoMonthDeferralResult(BaseModel):
    """Evaluation of the 2-month homogeneous repurchase rule (Art. 33.5.f LIRPF)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    total_capital_loss: Money
    repurchased_shares_in_window: Shares
    blocked_ratio: Percentage
    deferred_loss: Money
    deductible_loss: Money


def evaluate_two_month_rule(
    *,
    realized_gain_loss: Money,
    shares_sold: Shares,
    sale_date: date,
    repurchased_lots: Sequence[TaxLot],
    params: TaxYearParameters,
) -> TwoMonthDeferralResult:
    """Evaluate proportional capital loss deferral under the +/- 2-month window.

    Legal source: Ley 35/2006 (LIRPF) Art. 33.5.f. If homogeneous securities are
    acquired within `params.two_month_window_days` (60 calendar days) before or after
    a loss-making sale, the proportional fraction of the loss is deferred.
    """
    if shares_sold.quantity <= Decimal(0):
        raise ValueError("shares_sold must be strictly positive.")

    currency = realized_gain_loss.currency
    if realized_gain_loss.amount >= Decimal(0):
        return TwoMonthDeferralResult(
            total_capital_loss=Money.zero(currency=currency),
            repurchased_shares_in_window=Shares.zero().quantize(),
            blocked_ratio=Percentage(rate=Decimal(0)),
            deferred_loss=Money.zero(currency=currency),
            deductible_loss=Money.zero(currency=currency),
        )

    repurchased_qty = Decimal(0)
    for lot in repurchased_lots:
        day_diff = abs((lot.acquisition_date - sale_date).days)
        if day_diff <= params.two_month_window_days:
            repurchased_qty += lot.shares.quantity

    ratio_decimal = min(Decimal(1), repurchased_qty / shares_sold.quantity)
    total_loss = (-realized_gain_loss).quantize()
    deferred = total_loss.multiply(ratio_decimal).quantize()
    deductible = (total_loss - deferred).quantize()

    return TwoMonthDeferralResult(
        total_capital_loss=total_loss,
        repurchased_shares_in_window=Shares(quantity=repurchased_qty).quantize(),
        blocked_ratio=Percentage(rate=ratio_decimal),
        deferred_loss=deferred,
        deductible_loss=deductible,
    )


class FundTransferResult(BaseModel):
    """Outcome of a tax-deferred UCITS mutual/index fund transfer (Art. 94.1.a LIRPF)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    transferred_lots: tuple[TaxLot, ...]
    total_market_value_transferred: Money
    total_preserved_cost_basis: Money
    total_target_shares: Shares
    tax_triggered: Money


def execute_fund_transfer(
    *,
    source_lots: Sequence[TaxLot],
    source_vehicle_type: VehicleType,
    target_vehicle_type: VehicleType,
    source_nav: Money,
    target_nav: Money,
) -> FundTransferResult:
    """Execute a tax-neutral subrogation transfer between two eligible UCITS index funds.

    Legal source: Ley 35/2006 (LIRPF) Art. 94.1.a. Listed ETFs (`VehicleType.ETF`) are
    explicitly excluded from the tax-deferred transfer regime.
    """
    if (
        source_vehicle_type != VehicleType.INDEX_FUND
        or target_vehicle_type != VehicleType.INDEX_FUND
    ):
        raise ValueError(
            "Tax-deferred transfers under Art. 94.1.a LIRPF require both source and target "
            "vehicles to be INDEX_FUND; listed ETFs are excluded."
        )
    if not source_lots:
        raise ValueError("source_lots cannot be empty.")
    if source_nav.amount <= Decimal(0) or target_nav.amount <= Decimal(0):
        raise ValueError("source_nav and target_nav must be strictly positive.")

    currency = source_nav.currency
    if target_nav.currency != currency:
        raise ValueError("source_nav and target_nav must share the same currency.")

    conversion_ratio = source_nav.amount / target_nav.amount
    new_lots: list[TaxLot] = []
    total_source_shares = Decimal(0)
    total_target_shares = Decimal(0)
    total_cost_basis = Money.zero(currency=currency)

    for lot in source_lots:
        if lot.cost_basis.currency != currency:
            raise ValueError("All source_lots must share the same currency as source_nav.")
        converted_qty = lot.shares.quantity * conversion_ratio
        total_source_shares += lot.shares.quantity
        total_target_shares += converted_qty
        total_cost_basis = total_cost_basis + lot.cost_basis

        new_lots.append(
            TaxLot(
                acquisition_date=lot.acquisition_date,
                shares=Shares(quantity=converted_qty).quantize(),
                cost_basis=lot.cost_basis.quantize(),
            )
        )

    market_value = source_nav.multiply(total_source_shares).quantize()
    return FundTransferResult(
        transferred_lots=tuple(new_lots),
        total_market_value_transferred=market_value,
        total_preserved_cost_basis=total_cost_basis.quantize(),
        total_target_shares=Shares(quantity=total_target_shares).quantize(),
        tax_triggered=Money.zero(currency=currency),
    )


class EtfVsFundRebalanceComparison(BaseModel):
    """Side-by-side comparison of rotating an ETF (taxable) vs. an Index Fund (Art. 94 LIRPF)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    gross_position_value: Money
    original_cost_basis: Money
    latent_capital_gain: Money
    etf_tax_paid: Money
    etf_brokerage_fees: Money
    etf_reinvested_capital: Money
    fund_tax_paid: Money
    fund_reinvested_capital: Money
    capital_preserved_by_fund_transfer: Money


def compare_etf_vs_fund_rebalance_tax(
    *,
    lots: Sequence[TaxLot],
    source_nav: Money,
    target_nav: Money,
    params: TaxYearParameters,
    etf_sale_fee: Money | None = None,
    etf_purchase_fee: Money | None = None,
) -> EtfVsFundRebalanceComparison:
    """Compare the tax and brokerage drag of rotating an ETF vs. a transferable Index Fund."""
    if not lots:
        raise ValueError("lots cannot be empty.")

    currency = source_nav.currency
    sell_fee = etf_sale_fee if etf_sale_fee is not None else Money.zero(currency=currency)
    buy_fee = etf_purchase_fee if etf_purchase_fee is not None else Money.zero(currency=currency)
    if sell_fee.currency != currency or buy_fee.currency != currency:
        raise ValueError("Brokerage fee currencies must match source_nav currency.")
    if sell_fee.amount < Decimal(0) or buy_fee.amount < Decimal(0):
        raise ValueError("Brokerage fees cannot be negative.")

    total_shares = Shares(quantity=sum((lot.shares.quantity for lot in lots), Decimal(0)))
    sale_result = process_fifo_sale(
        lots=lots,
        shares_to_sell=total_shares,
        sale_unit_price=source_nav,
        sale_fee=sell_fee,
    )

    taxable_gain = (
        sale_result.realized_gain_loss
        if sale_result.realized_gain_loss.amount > Decimal(0)
        else Money.zero(currency=currency)
    )
    tax_result = calculate_savings_tax(taxable_base=taxable_gain, params=params)

    total_etf_fees = (sell_fee + buy_fee).quantize()
    etf_reinvested = (
        sale_result.net_transmission_value - tax_result.total_tax - buy_fee
    ).quantize()

    fund_transfer = execute_fund_transfer(
        source_lots=lots,
        source_vehicle_type=VehicleType.INDEX_FUND,
        target_vehicle_type=VehicleType.INDEX_FUND,
        source_nav=source_nav,
        target_nav=target_nav,
    )

    return EtfVsFundRebalanceComparison(
        gross_position_value=sale_result.gross_proceeds,
        original_cost_basis=sale_result.allocated_cost_basis,
        latent_capital_gain=(
            sale_result.gross_proceeds - sale_result.allocated_cost_basis
        ).quantize(),
        etf_tax_paid=tax_result.total_tax,
        etf_brokerage_fees=total_etf_fees,
        etf_reinvested_capital=etf_reinvested,
        fund_tax_paid=fund_transfer.tax_triggered,
        fund_reinvested_capital=fund_transfer.total_market_value_transferred,
        capital_preserved_by_fund_transfer=(
            fund_transfer.total_market_value_transferred - etf_reinvested
        ).quantize(),
    )


class SavingsBaseCompensatedResult(BaseModel):
    """Cross-compartment compensation between RCM and GPP (Art. 49 LIRPF)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    rcm_net_balance: Money
    gpp_net_balance: Money
    cross_compartment_offset: Money
    net_taxable_savings_base: Money
    carried_forward_rcm_loss: Money
    carried_forward_gpp_loss: Money
    carryforward_max_years: int


def compensate_savings_base(
    *,
    rcm_net_balance: Money,
    gpp_net_balance: Money,
    params: TaxYearParameters,
) -> SavingsBaseCompensatedResult:
    """Net RCM and GPP balances applying the 25% cross-compartment offset limit.

    Legal source: Ley 35/2006 (LIRPF) Art. 49. A negative balance in one savings
    compartment offsets up to 25% of the positive balance of the other compartment,
    carrying forward any remaining loss for 4 fiscal years.
    """
    currency = rcm_net_balance.currency
    if gpp_net_balance.currency != currency:
        raise ValueError("rcm_net_balance and gpp_net_balance must share the same currency.")

    rcm = rcm_net_balance.quantize()
    gpp = gpp_net_balance.quantize()
    zero = Money.zero(currency=currency)

    if rcm.amount >= Decimal(0) and gpp.amount >= Decimal(0):
        return SavingsBaseCompensatedResult(
            rcm_net_balance=rcm,
            gpp_net_balance=gpp,
            cross_compartment_offset=zero,
            net_taxable_savings_base=(rcm + gpp).quantize(),
            carried_forward_rcm_loss=zero,
            carried_forward_gpp_loss=zero,
            carryforward_max_years=params.loss_carryforward_years,
        )

    if rcm.amount < Decimal(0) and gpp.amount < Decimal(0):
        return SavingsBaseCompensatedResult(
            rcm_net_balance=rcm,
            gpp_net_balance=gpp,
            cross_compartment_offset=zero,
            net_taxable_savings_base=zero,
            carried_forward_rcm_loss=(-rcm).quantize(),
            carried_forward_gpp_loss=(-gpp).quantize(),
            carryforward_max_years=params.loss_carryforward_years,
        )

    if rcm.amount >= Decimal(0):
        max_offset = rcm.multiply(params.cross_compartment_offset_limit).quantize()
        gpp_loss = (-gpp).quantize()
        offset = Money(amount=min(gpp_loss.amount, max_offset.amount), currency=currency)
        return SavingsBaseCompensatedResult(
            rcm_net_balance=rcm,
            gpp_net_balance=gpp,
            cross_compartment_offset=offset,
            net_taxable_savings_base=(rcm - offset).quantize(),
            carried_forward_rcm_loss=zero,
            carried_forward_gpp_loss=(gpp_loss - offset).quantize(),
            carryforward_max_years=params.loss_carryforward_years,
        )

    # Remaining case: rcm < 0 and gpp >= 0
    max_offset = gpp.multiply(params.cross_compartment_offset_limit).quantize()
    rcm_loss = (-rcm).quantize()
    offset = Money(amount=min(rcm_loss.amount, max_offset.amount), currency=currency)
    return SavingsBaseCompensatedResult(
        rcm_net_balance=rcm,
        gpp_net_balance=gpp,
        cross_compartment_offset=offset,
        net_taxable_savings_base=(gpp - offset).quantize(),
        carried_forward_rcm_loss=(rcm_loss - offset).quantize(),
        carried_forward_gpp_loss=zero,
        carryforward_max_years=params.loss_carryforward_years,
    )
