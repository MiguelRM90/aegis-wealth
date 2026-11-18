"""Unit and Hypothesis property-based tests for quantitative financial engines."""

from __future__ import annotations

from decimal import Decimal

import pytest
from hypothesis import given
from hypothesis import strategies as st

from aegis_wealth.domain import (
    Currency,
    Isin,
    Money,
    Percentage,
    PortfolioHolding,
    RebalanceTradeAction,
    calculate_rebalancing,
    calculate_ter_drag,
    compare_ter_drag,
    compute_isin_check_digit,
    inspect_isin,
    simulate_dca_vs_dva,
)

CORPUS_ISINS: tuple[str, ...] = (
    "LU1681048804",
    "IE00B5BMR087",
    "IE00B3XXRP09",
    "LU0908500753",
    "LU1437017350",
    "LU0659580079",
    "IE0007201266",
    "IE00B4L5Y983",
    "IE00B03HD191",
    "IE00BK5BQT80",
    "IE00B3RBWM25",
    "IE00B18GC888",
)


@pytest.mark.parametrize("isin_code", CORPUS_ISINS)
def test_inspect_isin_and_compute_check_digit_for_corpus(isin_code: str) -> None:
    expected_digit = compute_isin_check_digit(isin_code[:11])
    assert expected_digit == isin_code[11]

    result = inspect_isin(f" {isin_code.lower()} ")
    assert result.is_valid is True
    assert result.normalized_input == isin_code
    assert result.country_code == isin_code[:2]
    assert result.nsin == isin_code[2:11]
    assert result.provided_check_digit == isin_code[11]
    assert result.expected_check_digit == isin_code[11]
    assert result.error_reason is None


def test_inspect_isin_and_compute_check_digit_error_diagnostics() -> None:
    with pytest.raises(ValueError, match="Invalid 11-character ISIN prefix"):
        compute_isin_check_digit("INVALID")

    too_short = inspect_isin("IE00B5BMR")
    assert too_short.is_valid is False
    assert too_short.error_reason == "Expected length 12, got 9."

    bad_country = inspect_isin("1200B5BMR087")
    assert bad_country.is_valid is False
    assert "First 2 characters" in (bad_country.error_reason or "")

    bad_nsin = inspect_isin("IE00B5B-R087")
    assert bad_nsin.is_valid is False
    assert "Characters 3-11 (NSIN)" in (bad_nsin.error_reason or "")

    non_numeric_check = inspect_isin("IE00B5BMR08X")
    assert non_numeric_check.is_valid is False
    assert non_numeric_check.expected_check_digit == "7"
    assert "Character 12 (check digit) must be numeric" in (non_numeric_check.error_reason or "")

    wrong_checksum = inspect_isin("IE00B5BMR088")
    assert wrong_checksum.is_valid is False
    assert wrong_checksum.provided_check_digit == "8"
    assert wrong_checksum.expected_check_digit == "7"
    assert "Luhn mod-10 checksum mismatch" in (wrong_checksum.error_reason or "")


def test_ter_drag_sp500_contrast_pair_over_20_years() -> None:
    # Contrast pair #2 (iShares S&P 500, 0.07% TER) vs #1 (Amundi S&P 500, 0.15% TER)
    comparison = compare_ter_drag(
        initial_capital=Money(amount="10000.00"),
        annual_gross_return=Percentage.from_percent("8.0"),
        ter_vehicle_a=Percentage.from_percent("0.07"),
        ter_vehicle_b=Percentage.from_percent("0.15"),
        years=20,
    )

    assert comparison.vehicle_a.gross_terminal_wealth == Money(amount="46609.57")
    assert comparison.vehicle_a.net_terminal_wealth == Money(amount="46009.08")
    assert comparison.vehicle_a.total_fee_drag == Money(amount="600.49")

    assert comparison.vehicle_b.net_terminal_wealth == Money(amount="45331.80")
    assert comparison.vehicle_b.total_fee_drag == Money(amount="1277.77")
    assert comparison.net_wealth_difference == Money(amount="677.28")


@given(
    capital=st.decimals(
        min_value=Decimal("100.00"),
        max_value=Decimal("1000000.00"),
        places=2,
        allow_nan=False,
        allow_infinity=False,
    ),
    gross_pct=st.decimals(
        min_value=Decimal("2.00"),
        max_value=Decimal("15.00"),
        places=2,
        allow_nan=False,
        allow_infinity=False,
    ),
    ter_low_pct=st.decimals(
        min_value=Decimal("0.01"),
        max_value=Decimal("0.50"),
        places=2,
        allow_nan=False,
        allow_infinity=False,
    ),
    ter_spread_pct=st.decimals(
        min_value=Decimal("0.01"),
        max_value=Decimal("1.00"),
        places=2,
        allow_nan=False,
        allow_infinity=False,
    ),
    years=st.integers(min_value=1, max_value=35),
)
def test_property_ter_drag_monotonicity_and_zero_ter_identity(
    capital: Decimal,
    gross_pct: Decimal,
    ter_low_pct: Decimal,
    ter_spread_pct: Decimal,
    years: int,
) -> None:
    initial = Money(amount=capital)
    gross = Percentage.from_percent(gross_pct)

    zero_ter = calculate_ter_drag(
        initial_capital=initial,
        annual_gross_return=gross,
        annual_ter=Percentage.from_percent("0"),
        years=years,
    )
    assert zero_ter.net_terminal_wealth == zero_ter.gross_terminal_wealth
    assert zero_ter.total_fee_drag == Money.zero()
    assert zero_ter.fee_drag_share_of_gross.as_rate == Decimal("0")

    ter_a = Percentage.from_percent(ter_low_pct)
    ter_b = Percentage.from_percent(ter_low_pct + ter_spread_pct)
    comp = compare_ter_drag(
        initial_capital=initial,
        annual_gross_return=gross,
        ter_vehicle_a=ter_a,
        ter_vehicle_b=ter_b,
        years=years,
    )
    assert comp.vehicle_a.net_terminal_wealth >= comp.vehicle_b.net_terminal_wealth
    assert comp.net_wealth_difference >= Money.zero()
    assert (
        comp.vehicle_a.gross_terminal_wealth - comp.vehicle_a.net_terminal_wealth
        == comp.vehicle_a.total_fee_drag
    )


def test_ter_drag_validation_errors() -> None:
    with pytest.raises(ValueError, match="initial_capital must be strictly positive"):
        calculate_ter_drag(
            initial_capital=Money(amount="0.00"),
            annual_gross_return=Percentage.from_percent("7"),
            annual_ter=Percentage.from_percent("0.10"),
            years=10,
        )

    with pytest.raises(ValueError, match="years must be a positive integer"):
        calculate_ter_drag(
            initial_capital=Money(amount="1000.00"),
            annual_gross_return=Percentage.from_percent("7"),
            annual_ter=Percentage.from_percent("0.10"),
            years=0,
        )

    with pytest.raises(ValueError, match="annual_ter cannot be negative"):
        calculate_ter_drag(
            initial_capital=Money(amount="1000.00"),
            annual_gross_return=Percentage.from_percent("7"),
            annual_ter=Percentage.from_percent("-0.05"),
            years=10,
        )

    with pytest.raises(ValueError, match="Net annual growth factor"):
        calculate_ter_drag(
            initial_capital=Money(amount="1000.00"),
            annual_gross_return=Percentage.from_percent("-50"),
            annual_ter=Percentage.from_percent("60"),
            years=5,
        )


def test_simulate_dca_vs_dva_buy_only_and_allow_selling_modes() -> None:
    # Period 1: NAV = 100 -> both invest 1000 (10 shares)
    # Period 2: NAV drops to 50 -> 10 shares worth 500; DVA target 2000 -> invests 1500
    # Period 3: NAV rallies to 100 -> 40 DVA shares worth 4000 (> target 3000)
    navs = [Money(amount="100.00"), Money(amount="50.00"), Money(amount="100.00")]

    buy_only = simulate_dca_vs_dva(
        periodic_amount=Money(amount="1000.00"),
        nav_series=navs,
        allow_selling=False,
    )
    assert buy_only.dca.total_invested == Money(amount="3000.00")
    assert buy_only.dca.final_shares.quantity == Decimal("40.000000")
    assert buy_only.dca.final_portfolio_value == Money(amount="4000.00")
    assert buy_only.dca.profit_loss == Money(amount="1000.00")

    # Buy-only DVA: period 2 buys 1500 EUR at 50; period 3 floors contribution at 0.00 EUR
    assert buy_only.dva.steps[1].contribution == Money(amount="1500.00")
    assert buy_only.dva.steps[2].contribution == Money(amount="0.00")
    assert buy_only.dva.total_invested == Money(amount="2500.00")
    assert buy_only.dva.final_shares.quantity == Decimal("40.000000")
    assert buy_only.dva.final_portfolio_value == Money(amount="4000.00")
    assert buy_only.dva.profit_loss == Money(amount="1500.00")

    # With allow_selling=True: period 3 sells 1000 EUR (10 shares) to hit target 3000.00 EUR
    with_selling = simulate_dca_vs_dva(
        periodic_amount=Money(amount="1000.00"),
        nav_series=navs,
        allow_selling=True,
    )
    assert with_selling.dva.steps[2].contribution == Money(amount="-1000.00")
    assert with_selling.dva.final_portfolio_value == Money(amount="3000.00")
    assert with_selling.dva.total_invested == Money(amount="1500.00")


@given(
    periodic=st.decimals(
        min_value=Decimal("50.00"),
        max_value=Decimal("5000.00"),
        places=2,
        allow_nan=False,
        allow_infinity=False,
    ),
    prices=st.lists(
        st.decimals(
            min_value=Decimal("10.00"),
            max_value=Decimal("500.00"),
            places=2,
            allow_nan=False,
            allow_infinity=False,
        ),
        min_size=1,
        max_size=12,
    ),
)
def test_property_dca_vs_dva_invariants(periodic: Decimal, prices: list[Decimal]) -> None:
    amount = Money(amount=periodic)
    nav_series = [Money(amount=p) for p in prices]

    res_buy_only = simulate_dca_vs_dva(
        periodic_amount=amount,
        nav_series=nav_series,
        allow_selling=False,
    )
    for step in res_buy_only.dva.steps:
        assert step.contribution >= Money.zero()
        assert step.shares_delta >= Decimal(0)

    # Flat NAV invariant: when price is constant, DCA and DVA are identical
    flat_navs = [Money(amount=prices[0]) for _ in range(len(prices))]
    flat_res = simulate_dca_vs_dva(periodic_amount=amount, nav_series=flat_navs)
    assert flat_res.dca.total_invested == flat_res.dva.total_invested
    assert flat_res.dca.final_shares == flat_res.dva.final_shares
    assert flat_res.dca.final_portfolio_value == flat_res.dva.final_portfolio_value


def test_simulate_dca_vs_dva_validation_errors() -> None:
    with pytest.raises(ValueError, match="periodic_amount must be strictly positive"):
        simulate_dca_vs_dva(
            periodic_amount=Money(amount="0.00"),
            nav_series=[Money(amount="100.00")],
        )

    with pytest.raises(ValueError, match="nav_series cannot be empty"):
        simulate_dca_vs_dva(
            periodic_amount=Money(amount="100.00"),
            nav_series=[],
        )

    with pytest.raises(ValueError, match="All NAV prices must match periodic_amount currency"):
        simulate_dca_vs_dva(
            periodic_amount=Money(amount="100.00", currency=Currency.EUR),
            nav_series=[Money(amount="100.00", currency=Currency.USD)],
        )

    with pytest.raises(ValueError, match="All NAV prices must be strictly positive"):
        simulate_dca_vs_dva(
            periodic_amount=Money(amount="100.00"),
            nav_series=[Money(amount="0.00")],
        )


def test_calculate_rebalancing_actions_and_rounding_residual_reconciliation() -> None:
    # 10.00 EUR with weights 0.3333, 0.3333, 0.3334 -> 3.33 + 3.33 + 3.33 = 9.99 (+0.01 residual)
    holdings = [
        PortfolioHolding(
            isin=Isin(value="LU1681048804"),
            current_value=Money(amount="5.00"),
            target_weight=Percentage(rate="0.3333"),
        ),
        PortfolioHolding(
            isin=Isin(value="LU0908500753"),
            current_value=Money(amount="3.33"),
            target_weight=Percentage(rate="0.3333"),
        ),
        PortfolioHolding(
            isin=Isin(value="LU1437017350"),
            current_value=Money(amount="1.67"),
            target_weight=Percentage(rate="0.3334"),
        ),
    ]

    plan = calculate_rebalancing(holdings)
    assert plan.total_portfolio_value == Money(amount="10.00")

    # Holding 0: 5.00 -> 3.33 (SELL -1.67)
    # Holding 1: 3.33 -> 3.33 (HOLD 0.00)
    # Holding 2 (largest weight 0.3334): 1.67 -> 3.34 after +0.01 residual adjustment (BUY +1.67)
    assert plan.trades[0].action == RebalanceTradeAction.SELL
    assert plan.trades[0].trade_delta == Money(amount="-1.67")
    assert plan.trades[1].action == RebalanceTradeAction.HOLD
    assert plan.trades[1].trade_delta == Money(amount="0.00")
    assert plan.trades[2].action == RebalanceTradeAction.BUY
    assert plan.trades[2].trade_delta == Money(amount="1.67")

    sum_deltas = Money.zero()
    for trade in plan.trades:
        sum_deltas = sum_deltas + trade.trade_delta
    assert sum_deltas == Money.zero()


@given(
    v1=st.decimals(
        min_value=Decimal("100.00"),
        max_value=Decimal("50000.00"),
        places=2,
        allow_nan=False,
        allow_infinity=False,
    ),
    v2=st.decimals(
        min_value=Decimal("100.00"),
        max_value=Decimal("50000.00"),
        places=2,
        allow_nan=False,
        allow_infinity=False,
    ),
    v3=st.decimals(
        min_value=Decimal("100.00"),
        max_value=Decimal("50000.00"),
        places=2,
        allow_nan=False,
        allow_infinity=False,
    ),
    w1_bps=st.integers(min_value=1000, max_value=5000),
    w2_bps=st.integers(min_value=1000, max_value=4000),
)
def test_property_rebalancing_conserves_capital(
    v1: Decimal, v2: Decimal, v3: Decimal, w1_bps: int, w2_bps: int
) -> None:
    w3_bps = 10000 - w1_bps - w2_bps
    holdings = [
        PortfolioHolding(
            isin=Isin(value="LU1681048804"),
            current_value=Money(amount=v1),
            target_weight=Percentage(rate=Decimal(w1_bps) / Decimal(10000)),
        ),
        PortfolioHolding(
            isin=Isin(value="LU0908500753"),
            current_value=Money(amount=v2),
            target_weight=Percentage(rate=Decimal(w2_bps) / Decimal(10000)),
        ),
        PortfolioHolding(
            isin=Isin(value="LU1437017350"),
            current_value=Money(amount=v3),
            target_weight=Percentage(rate=Decimal(w3_bps) / Decimal(10000)),
        ),
    ]

    plan = calculate_rebalancing(holdings)
    sum_targets = Money.zero()
    sum_deltas = Money.zero()
    for trade in plan.trades:
        sum_targets = sum_targets + trade.target_value
        sum_deltas = sum_deltas + trade.trade_delta

    assert sum_targets == plan.total_portfolio_value
    assert sum_deltas == Money.zero()


def test_calculate_rebalancing_validation_errors() -> None:
    with pytest.raises(ValueError, match="holdings cannot be empty"):
        calculate_rebalancing([])

    with pytest.raises(ValueError, match="Duplicate ISIN"):
        calculate_rebalancing(
            [
                PortfolioHolding(
                    isin=Isin(value="LU1681048804"),
                    current_value=Money(amount="500.00"),
                    target_weight=Percentage.from_percent("50"),
                ),
                PortfolioHolding(
                    isin=Isin(value="LU1681048804"),
                    current_value=Money(amount="500.00"),
                    target_weight=Percentage.from_percent("50"),
                ),
            ]
        )

    with pytest.raises(ValueError, match="All holdings must share the same currency"):
        calculate_rebalancing(
            [
                PortfolioHolding(
                    isin=Isin(value="LU1681048804"),
                    current_value=Money(amount="500.00", currency=Currency.EUR),
                    target_weight=Percentage.from_percent("50"),
                ),
                PortfolioHolding(
                    isin=Isin(value="LU0908500753"),
                    current_value=Money(amount="500.00", currency=Currency.USD),
                    target_weight=Percentage.from_percent("50"),
                ),
            ]
        )

    with pytest.raises(ValueError, match="current_value cannot be negative"):
        calculate_rebalancing(
            [
                PortfolioHolding(
                    isin=Isin(value="LU1681048804"),
                    current_value=Money(amount="-10.00"),
                    target_weight=Percentage.from_percent("100"),
                )
            ]
        )

    with pytest.raises(ValueError, match="target_weight must be between 0% and 100%"):
        calculate_rebalancing(
            [
                PortfolioHolding(
                    isin=Isin(value="LU1681048804"),
                    current_value=Money(amount="100.00"),
                    target_weight=Percentage.from_percent("-10"),
                ),
                PortfolioHolding(
                    isin=Isin(value="LU0908500753"),
                    current_value=Money(amount="100.00"),
                    target_weight=Percentage.from_percent("110"),
                ),
            ]
        )

    with pytest.raises(ValueError, match="Target weights must sum to 100%"):
        calculate_rebalancing(
            [
                PortfolioHolding(
                    isin=Isin(value="LU1681048804"),
                    current_value=Money(amount="100.00"),
                    target_weight=Percentage.from_percent("60"),
                )
            ]
        )

    with pytest.raises(ValueError, match="Total portfolio value must be strictly positive"):
        calculate_rebalancing(
            [
                PortfolioHolding(
                    isin=Isin(value="LU1681048804"),
                    current_value=Money(amount="0.00"),
                    target_weight=Percentage.from_percent("100"),
                )
            ]
        )
