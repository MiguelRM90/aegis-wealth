"""Unit and Hypothesis property-based tests for Spanish IRPF tax engines."""

from __future__ import annotations

from datetime import date
from decimal import Decimal

import pytest
from hypothesis import given
from hypothesis import strategies as st
from pydantic import ValidationError

from aegis_wealth.domain import (
    Currency,
    Money,
    Shares,
    TaxLot,
    TaxYearParameters,
    VehicleType,
    calculate_savings_tax,
    compare_etf_vs_fund_rebalance_tax,
    compensate_savings_base,
    evaluate_two_month_rule,
    execute_fund_transfer,
    process_fifo_sale,
)


def test_calculate_savings_tax_across_brackets_2024_vs_2025() -> None:
    params_2024 = TaxYearParameters.for_year(2024)
    params_2025 = TaxYearParameters.for_year(2025)

    # Zero base
    zero_res = calculate_savings_tax(taxable_base=Money.zero(), params=params_2025)
    assert zero_res.total_tax == Money.zero()
    assert zero_res.effective_rate.as_rate == Decimal("0")
    assert zero_res.breakdown == ()

    # 10,000 EUR: first 6,000 at 19% (1,140) + next 4,000 at 21% (840) = 1,980 EUR (19.80%)
    res_10k = calculate_savings_tax(
        taxable_base=Money(amount="10000.00"),
        params=params_2025,
        apply_withholding=True,
    )
    assert res_10k.total_tax == Money(amount="1980.00")
    assert res_10k.net_after_tax == Money(amount="8020.00")
    assert res_10k.effective_rate.as_percent == Decimal("19.80")
    assert res_10k.withholding_amount == Money(amount="1900.00")
    assert len(res_10k.breakdown) == 2

    # 400,000 EUR: tests all 5 slices and Ley 7/2024 top bracket (28% in 2024 vs 30% in 2025)
    # Slice 1 (6,000 * 0.19) = 1,140
    # Slice 2 (44,000 * 0.21) = 9,240
    # Slice 3 (150,000 * 0.23) = 34,500
    # Slice 4 (100,000 * 0.27) = 27,000
    # Subtotal first 300k = 71,880 EUR
    # Top 100k slice: 28,000 EUR in 2024 (total 99,880) vs 30,000 EUR in 2025 (total 101,880)
    res_400k_2024 = calculate_savings_tax(
        taxable_base=Money(amount="400000.00"), params=params_2024
    )
    res_400k_2025 = calculate_savings_tax(
        taxable_base=Money(amount="400000.00"), params=params_2025
    )
    assert res_400k_2024.total_tax == Money(amount="99880.00")
    assert res_400k_2025.total_tax == Money(amount="101880.00")


@given(
    base_a=st.decimals(
        min_value=Decimal("0.01"),
        max_value=Decimal("500000.00"),
        places=2,
        allow_nan=False,
        allow_infinity=False,
    ),
    delta=st.decimals(
        min_value=Decimal("0.00"),
        max_value=Decimal("200000.00"),
        places=2,
        allow_nan=False,
        allow_infinity=False,
    ),
)
def test_property_savings_tax_monotonicity_and_bounds(base_a: Decimal, delta: Decimal) -> None:
    params = TaxYearParameters.for_year(2025)
    res_a = calculate_savings_tax(taxable_base=Money(amount=base_a), params=params)
    res_b = calculate_savings_tax(taxable_base=Money(amount=base_a + delta), params=params)

    assert res_a.total_tax <= res_b.total_tax
    assert res_a.net_after_tax <= res_b.net_after_tax
    assert res_a.taxable_base - res_a.total_tax == res_a.net_after_tax
    assert Decimal("0.00") <= res_a.effective_rate.as_rate <= Decimal("1.00")
    if base_a >= Decimal("1.00"):
        assert Decimal("0.18") <= res_a.effective_rate.as_rate <= Decimal("0.30")


def test_calculate_savings_tax_validation_errors() -> None:
    params = TaxYearParameters.for_year(2025)
    with pytest.raises(ValueError, match="taxable_base cannot be negative"):
        calculate_savings_tax(taxable_base=Money(amount="-1.00"), params=params)

    with pytest.raises(ValueError, match="taxable_base currency must match"):
        calculate_savings_tax(
            taxable_base=Money(amount="100.00", currency=Currency.USD),
            params=params,
        )


def test_fifo_sale_chronological_ordering_and_partial_lot_allocation() -> None:
    # Pass lots out of chronological order to verify strict FIFO sorting (Art. 37.2 LIRPF)
    lot_2 = TaxLot.from_purchase(
        acquisition_date=date(2023, 6, 15),
        shares=Shares(quantity="20"),
        unit_price=Money(amount="120.00"),
    )
    lot_1 = TaxLot.from_purchase(
        acquisition_date=date(2022, 1, 10),
        shares=Shares(quantity="10"),
        unit_price=Money(amount="100.00"),
        purchase_fee=Money(amount="5.00"),
    )
    lot_3 = TaxLot.from_purchase(
        acquisition_date=date(2024, 3, 1),
        shares=Shares(quantity="15"),
        unit_price=Money(amount="140.00"),
    )

    # Sell 15 shares at 150.00 EUR with 10.00 EUR sale brokerage fee:
    # - Consumes all 10 shares of lot_1 (cost = 1,005.00 EUR)
    # - Consumes 5 of 20 shares (25%) of lot_2 (cost = 600.00 EUR; remaining 15 keep 1,800.00 EUR)
    # - Leaves lot_3 untouched (15 shares, 2,100.00 EUR)
    sale = process_fifo_sale(
        lots=[lot_2, lot_1, lot_3],
        shares_to_sell=Shares(quantity="15"),
        sale_unit_price=Money(amount="150.00"),
        sale_fee=Money(amount="10.00"),
    )

    assert sale.gross_proceeds == Money(amount="2250.00")
    assert sale.net_transmission_value == Money(amount="2240.00")
    assert sale.allocated_cost_basis == Money(amount="1605.00")
    assert sale.realized_gain_loss == Money(amount="635.00")

    assert len(sale.consumed_slices) == 2
    assert sale.consumed_slices[0].acquisition_date == date(2022, 1, 10)
    assert sale.consumed_slices[0].shares_sold == Shares(quantity="10.000000")
    assert sale.consumed_slices[0].allocated_cost_basis == Money(amount="1005.00")
    assert sale.consumed_slices[1].acquisition_date == date(2023, 6, 15)
    assert sale.consumed_slices[1].shares_sold == Shares(quantity="5.000000")
    assert sale.consumed_slices[1].allocated_cost_basis == Money(amount="600.00")

    assert len(sale.remaining_lots) == 2
    assert sale.remaining_lots[0].acquisition_date == date(2023, 6, 15)
    assert sale.remaining_lots[0].shares == Shares(quantity="15")
    assert sale.remaining_lots[0].cost_basis == Money(amount="1800.00")
    assert sale.remaining_lots[1].acquisition_date == date(2024, 3, 1)
    assert sale.remaining_lots[1].shares == Shares(quantity="15")


@given(
    q1=st.decimals(
        min_value=Decimal("1"),
        max_value=Decimal("100"),
        places=4,
        allow_nan=False,
        allow_infinity=False,
    ),
    q2=st.decimals(
        min_value=Decimal("1"),
        max_value=Decimal("100"),
        places=4,
        allow_nan=False,
        allow_infinity=False,
    ),
    sell_ratio=st.decimals(
        min_value=Decimal("0.05"),
        max_value=Decimal("1.00"),
        places=2,
        allow_nan=False,
        allow_infinity=False,
    ),
)
def test_property_fifo_sale_conserves_shares_and_cost_basis(
    q1: Decimal, q2: Decimal, sell_ratio: Decimal
) -> None:
    lot_a = TaxLot(
        acquisition_date=date(2023, 1, 1),
        shares=Shares(quantity=q1),
        cost_basis=Money(amount="1000.00"),
    )
    lot_b = TaxLot(
        acquisition_date=date(2023, 6, 1),
        shares=Shares(quantity=q2),
        cost_basis=Money(amount="2000.00"),
    )
    total_qty = q1 + q2
    sell_qty = (total_qty * sell_ratio).quantize(Decimal("0.000001"))
    if sell_qty <= Decimal(0):
        sell_qty = Decimal("0.000001")

    result = process_fifo_sale(
        lots=[lot_a, lot_b],
        shares_to_sell=Shares(quantity=sell_qty),
        sale_unit_price=Money(amount="50.00"),
    )

    rem_qty = sum((lot.shares.quantity for lot in result.remaining_lots), Decimal(0))
    assert (result.shares_sold.quantity + rem_qty).quantize(
        Decimal("0.000001")
    ) == total_qty.quantize(Decimal("0.000001"))

    rem_cost = sum((lot.cost_basis.amount for lot in result.remaining_lots), Decimal(0))
    assert (result.allocated_cost_basis.amount + rem_cost).quantize(Decimal("0.01")) == Decimal(
        "3000.00"
    )


def test_tax_lot_and_fifo_sale_validation_errors() -> None:
    with pytest.raises(ValidationError, match="TaxLot shares must be strictly positive"):
        TaxLot(
            acquisition_date=date(2024, 1, 1),
            shares=Shares(quantity="0"),
            cost_basis=Money(amount="100.00"),
        )

    with pytest.raises(ValidationError, match="TaxLot cost_basis cannot be negative"):
        TaxLot(
            acquisition_date=date(2024, 1, 1),
            shares=Shares(quantity="1"),
            cost_basis=Money(amount="-10.00"),
        )

    with pytest.raises(ValueError, match="unit_price must be strictly positive"):
        TaxLot.from_purchase(
            acquisition_date=date(2024, 1, 1),
            shares=Shares(quantity="1"),
            unit_price=Money(amount="0.00"),
        )

    with pytest.raises(ValueError, match="purchase_fee currency must match"):
        TaxLot.from_purchase(
            acquisition_date=date(2024, 1, 1),
            shares=Shares(quantity="1"),
            unit_price=Money(amount="100.00", currency=Currency.EUR),
            purchase_fee=Money(amount="1.00", currency=Currency.USD),
        )

    with pytest.raises(ValueError, match="purchase_fee cannot be negative"):
        TaxLot.from_purchase(
            acquisition_date=date(2024, 1, 1),
            shares=Shares(quantity="1"),
            unit_price=Money(amount="100.00"),
            purchase_fee=Money(amount="-1.00"),
        )

    valid_lot = TaxLot(
        acquisition_date=date(2024, 1, 1),
        shares=Shares(quantity="10"),
        cost_basis=Money(amount="1000.00"),
    )

    with pytest.raises(ValueError, match="lots cannot be empty"):
        process_fifo_sale(
            lots=[],
            shares_to_sell=Shares(quantity="1"),
            sale_unit_price=Money(amount="100.00"),
        )

    with pytest.raises(ValueError, match="shares_to_sell must be strictly positive"):
        process_fifo_sale(
            lots=[valid_lot],
            shares_to_sell=Shares(quantity="0"),
            sale_unit_price=Money(amount="100.00"),
        )

    with pytest.raises(ValueError, match="sale_unit_price must be strictly positive"):
        process_fifo_sale(
            lots=[valid_lot],
            shares_to_sell=Shares(quantity="1"),
            sale_unit_price=Money(amount="0.00"),
        )

    with pytest.raises(ValueError, match="sale_fee currency must match"):
        process_fifo_sale(
            lots=[valid_lot],
            shares_to_sell=Shares(quantity="1"),
            sale_unit_price=Money(amount="100.00", currency=Currency.EUR),
            sale_fee=Money(amount="1.00", currency=Currency.USD),
        )

    with pytest.raises(ValueError, match="sale_fee cannot be negative"):
        process_fifo_sale(
            lots=[valid_lot],
            shares_to_sell=Shares(quantity="1"),
            sale_unit_price=Money(amount="100.00"),
            sale_fee=Money(amount="-1.00"),
        )

    with pytest.raises(ValueError, match="All lots must share the same currency"):
        process_fifo_sale(
            lots=[valid_lot],
            shares_to_sell=Shares(quantity="1"),
            sale_unit_price=Money(amount="100.00", currency=Currency.USD),
        )

    with pytest.raises(ValueError, match="Cannot sell more shares than total available"):
        process_fifo_sale(
            lots=[valid_lot],
            shares_to_sell=Shares(quantity="11"),
            sale_unit_price=Money(amount="100.00"),
        )


def test_evaluate_two_month_rule_gain_partial_and_full_deferral() -> None:
    params = TaxYearParameters.for_year(2025)
    sale_dt = date(2025, 6, 1)

    with pytest.raises(ValueError, match="shares_sold must be strictly positive"):
        evaluate_two_month_rule(
            realized_gain_loss=Money(amount="-100.00"),
            shares_sold=Shares(quantity="0"),
            sale_date=sale_dt,
            repurchased_lots=[],
            params=params,
        )

    # Capital gain -> no deferral
    on_gain = evaluate_two_month_rule(
        realized_gain_loss=Money(amount="500.00"),
        shares_sold=Shares(quantity="10"),
        sale_date=sale_dt,
        repurchased_lots=[],
        params=params,
    )
    assert on_gain.total_capital_loss == Money.zero()
    assert on_gain.deferred_loss == Money.zero()
    assert on_gain.deductible_loss == Money.zero()

    # Capital loss of -1,000.00 EUR selling 100 shares on 2025-06-01:
    # - 40 shares repurchased on 2025-06-20 (+19 days, inside 60-day window)
    # - 30 shares purchased on 2025-09-10 (+101 days, outside 60-day window)
    repurchases = [
        TaxLot(
            acquisition_date=date(2025, 6, 20),
            shares=Shares(quantity="40"),
            cost_basis=Money(amount="4000.00"),
        ),
        TaxLot(
            acquisition_date=date(2025, 9, 10),
            shares=Shares(quantity="30"),
            cost_basis=Money(amount="3000.00"),
        ),
    ]
    partial = evaluate_two_month_rule(
        realized_gain_loss=Money(amount="-1000.00"),
        shares_sold=Shares(quantity="100"),
        sale_date=sale_dt,
        repurchased_lots=repurchases,
        params=params,
    )
    assert partial.repurchased_shares_in_window == Shares(quantity="40.000000")
    assert partial.blocked_ratio.as_percent == Decimal("40")
    assert partial.deferred_loss == Money(amount="400.00")
    assert partial.deductible_loss == Money(amount="600.00")


def test_execute_fund_transfer_and_etf_vs_fund_rebalance_comparison() -> None:
    params = TaxYearParameters.for_year(2025)
    lots = [
        TaxLot(
            acquisition_date=date(2021, 5, 10),
            shares=Shares(quantity="100"),
            cost_basis=Money(amount="10000.00"),
        )
    ]

    # Position grew from 10,000 EUR to 15,000 EUR (source_nav = 150 EUR, target_nav = 75 EUR)
    transfer = execute_fund_transfer(
        source_lots=lots,
        source_vehicle_type=VehicleType.INDEX_FUND,
        target_vehicle_type=VehicleType.INDEX_FUND,
        source_nav=Money(amount="150.00"),
        target_nav=Money(amount="75.00"),
    )
    assert transfer.tax_triggered == Money.zero()
    assert transfer.total_market_value_transferred == Money(amount="15000.00")
    assert transfer.total_preserved_cost_basis == Money(amount="10000.00")
    assert transfer.total_target_shares == Shares(quantity="200.000000")
    assert transfer.transferred_lots[0].acquisition_date == date(2021, 5, 10)
    assert transfer.transferred_lots[0].cost_basis == Money(amount="10000.00")

    # Side-by-side comparison with ETF:
    # 5,000 EUR capital gain (first 6,000 bracket @ 19%) -> 950.00 EUR IRPF tax!
    comp = compare_etf_vs_fund_rebalance_tax(
        lots=lots,
        source_nav=Money(amount="150.00"),
        target_nav=Money(amount="75.00"),
        params=params,
        etf_sale_fee=Money(amount="2.00"),
        etf_purchase_fee=Money(amount="2.00"),
    )
    assert comp.latent_capital_gain == Money(amount="5000.00")
    # Net gain after 2.00 EUR sale fee = 4,998.00 EUR * 19% = 949.62 EUR tax
    assert comp.etf_tax_paid == Money(amount="949.62")
    assert comp.etf_brokerage_fees == Money(amount="4.00")
    assert comp.etf_reinvested_capital == Money(amount="14046.38")
    assert comp.fund_tax_paid == Money.zero()
    assert comp.fund_reinvested_capital == Money(amount="15000.00")
    assert comp.capital_preserved_by_fund_transfer == Money(amount="953.62")

    # Also verify loss-making position in compare_etf_vs_fund_rebalance_tax (0.00 EUR tax)
    comp_loss = compare_etf_vs_fund_rebalance_tax(
        lots=lots,
        source_nav=Money(amount="80.00"),
        target_nav=Money(amount="40.00"),
        params=params,
    )
    assert comp_loss.etf_tax_paid == Money.zero()


def test_fund_transfer_and_comparison_validation_errors() -> None:
    params = TaxYearParameters.for_year(2025)
    valid_lot = TaxLot(
        acquisition_date=date(2022, 1, 1),
        shares=Shares(quantity="10"),
        cost_basis=Money(amount="1000.00"),
    )

    with pytest.raises(ValueError, match="listed ETFs are excluded"):
        execute_fund_transfer(
            source_lots=[valid_lot],
            source_vehicle_type=VehicleType.ETF,
            target_vehicle_type=VehicleType.INDEX_FUND,
            source_nav=Money(amount="100.00"),
            target_nav=Money(amount="100.00"),
        )

    with pytest.raises(ValueError, match="source_lots cannot be empty"):
        execute_fund_transfer(
            source_lots=[],
            source_vehicle_type=VehicleType.INDEX_FUND,
            target_vehicle_type=VehicleType.INDEX_FUND,
            source_nav=Money(amount="100.00"),
            target_nav=Money(amount="100.00"),
        )

    with pytest.raises(ValueError, match="source_nav and target_nav must be strictly positive"):
        execute_fund_transfer(
            source_lots=[valid_lot],
            source_vehicle_type=VehicleType.INDEX_FUND,
            target_vehicle_type=VehicleType.INDEX_FUND,
            source_nav=Money(amount="0.00"),
            target_nav=Money(amount="100.00"),
        )

    with pytest.raises(ValueError, match="source_nav and target_nav must share the same currency"):
        execute_fund_transfer(
            source_lots=[valid_lot],
            source_vehicle_type=VehicleType.INDEX_FUND,
            target_vehicle_type=VehicleType.INDEX_FUND,
            source_nav=Money(amount="100.00", currency=Currency.EUR),
            target_nav=Money(amount="100.00", currency=Currency.USD),
        )

    with pytest.raises(ValueError, match="All source_lots must share the same currency"):
        execute_fund_transfer(
            source_lots=[valid_lot],
            source_vehicle_type=VehicleType.INDEX_FUND,
            target_vehicle_type=VehicleType.INDEX_FUND,
            source_nav=Money(amount="100.00", currency=Currency.USD),
            target_nav=Money(amount="100.00", currency=Currency.USD),
        )

    with pytest.raises(ValueError, match="lots cannot be empty"):
        compare_etf_vs_fund_rebalance_tax(
            lots=[],
            source_nav=Money(amount="100.00"),
            target_nav=Money(amount="100.00"),
            params=params,
        )

    with pytest.raises(ValueError, match="Brokerage fee currencies must match"):
        compare_etf_vs_fund_rebalance_tax(
            lots=[valid_lot],
            source_nav=Money(amount="100.00", currency=Currency.EUR),
            target_nav=Money(amount="100.00", currency=Currency.EUR),
            params=params,
            etf_sale_fee=Money(amount="1.00", currency=Currency.USD),
        )

    with pytest.raises(ValueError, match="Brokerage fees cannot be negative"):
        compare_etf_vs_fund_rebalance_tax(
            lots=[valid_lot],
            source_nav=Money(amount="100.00"),
            target_nav=Money(amount="100.00"),
            params=params,
            etf_purchase_fee=Money(amount="-1.00"),
        )


def test_compensate_savings_base_all_quadrants_and_25_percent_cap() -> None:
    params = TaxYearParameters.for_year(2025)

    with pytest.raises(ValueError, match="must share the same currency"):
        compensate_savings_base(
            rcm_net_balance=Money(amount="100.00", currency=Currency.EUR),
            gpp_net_balance=Money(amount="100.00", currency=Currency.USD),
            params=params,
        )

    # 1. Both positive: RCM 1,000 + GPP 2,000 = 3,000 EUR
    both_pos = compensate_savings_base(
        rcm_net_balance=Money(amount="1000.00"),
        gpp_net_balance=Money(amount="2000.00"),
        params=params,
    )
    assert both_pos.net_taxable_savings_base == Money(amount="3000.00")
    assert both_pos.cross_compartment_offset == Money.zero()

    # 2. Both negative: RCM -500, GPP -800 -> 0 taxable base, both carried forward
    both_neg = compensate_savings_base(
        rcm_net_balance=Money(amount="-500.00"),
        gpp_net_balance=Money(amount="-800.00"),
        params=params,
    )
    assert both_neg.net_taxable_savings_base == Money.zero()
    assert both_neg.carried_forward_rcm_loss == Money(amount="500.00")
    assert both_neg.carried_forward_gpp_loss == Money(amount="800.00")

    # 3. RCM +1,000 and GPP -400: max offset = 25% of 1,000 = 250 EUR; 150 carried forward
    rcm_pos_gpp_neg = compensate_savings_base(
        rcm_net_balance=Money(amount="1000.00"),
        gpp_net_balance=Money(amount="-400.00"),
        params=params,
    )
    assert rcm_pos_gpp_neg.cross_compartment_offset == Money(amount="250.00")
    assert rcm_pos_gpp_neg.net_taxable_savings_base == Money(amount="750.00")
    assert rcm_pos_gpp_neg.carried_forward_gpp_loss == Money(amount="150.00")

    # 4. GPP +2,000 and RCM -300: max offset = 25% of 2,000 = 500 EUR -> full 300 offset
    gpp_pos_rcm_neg = compensate_savings_base(
        rcm_net_balance=Money(amount="-300.00"),
        gpp_net_balance=Money(amount="2000.00"),
        params=params,
    )
    assert gpp_pos_rcm_neg.cross_compartment_offset == Money(amount="300.00")
    assert gpp_pos_rcm_neg.net_taxable_savings_base == Money(amount="1700.00")
    assert gpp_pos_rcm_neg.carried_forward_rcm_loss == Money.zero()


@given(
    rcm=st.decimals(
        min_value=Decimal("-50000.00"),
        max_value=Decimal("50000.00"),
        places=2,
        allow_nan=False,
        allow_infinity=False,
    ),
    gpp=st.decimals(
        min_value=Decimal("-50000.00"),
        max_value=Decimal("50000.00"),
        places=2,
        allow_nan=False,
        allow_infinity=False,
    ),
)
def test_property_compensate_savings_base_invariants(rcm: Decimal, gpp: Decimal) -> None:
    params = TaxYearParameters.for_year(2025)
    res = compensate_savings_base(
        rcm_net_balance=Money(amount=rcm),
        gpp_net_balance=Money(amount=gpp),
        params=params,
    )
    assert res.net_taxable_savings_base >= Money.zero()
    assert res.carried_forward_rcm_loss >= Money.zero()
    assert res.carried_forward_gpp_loss >= Money.zero()
    positive_compartment = Money(amount=max(rcm, gpp, Decimal(0)))
    max_legal_offset = positive_compartment.multiply(
        params.cross_compartment_offset_limit
    ).quantize()
    assert res.cross_compartment_offset <= max_legal_offset
