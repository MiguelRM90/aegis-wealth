"""Unit and Hypothesis property-based tests for domain value objects."""

from __future__ import annotations

from decimal import Decimal

import pytest
from hypothesis import given
from hypothesis import strategies as st
from pydantic import ValidationError

from aegis_wealth.domain import (
    Currency,
    Isin,
    Money,
    Percentage,
    Shares,
    TaxBracket,
    TaxYearParameters,
    validate_isin_checksum,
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

FINITE_DECIMALS = st.decimals(
    min_value=Decimal("-1000000000"),
    max_value=Decimal("1000000000"),
    allow_nan=False,
    allow_infinity=False,
    places=6,
)

NON_NEGATIVE_DECIMALS = st.decimals(
    min_value=Decimal("0"),
    max_value=Decimal("1000000000"),
    allow_nan=False,
    allow_infinity=False,
    places=8,
)


def test_money_accepts_decimal_int_str_and_serializes_as_string() -> None:
    from_str = Money(amount="1234.5678")
    from_int = Money(amount=100)
    from_dec = Money(amount=Decimal("0.005"))

    assert from_str.amount == Decimal("1234.5678")
    assert from_str.currency == Currency.EUR
    assert from_int.amount == Decimal("100")
    assert from_dec.quantize() == Money(amount="0.01")
    assert from_str.model_dump(mode="json") == {"amount": "1234.5678", "currency": "EUR"}


@pytest.mark.parametrize(
    "invalid_input",
    [
        0.1,
        -99.95,
        True,
        False,
        "",
        "   ",
        "not-a-number",
        "NaN",
        "Infinity",
        "-Infinity",
        Decimal("NaN"),
        Decimal("Infinity"),
        [1, 2],
        None,
    ],
)
def test_strict_decimal_parsing_rejects_invalid_inputs(invalid_input: object) -> None:
    with pytest.raises((ValidationError, ValueError)):
        Money(amount=invalid_input)  # type: ignore[arg-type]


@given(flt=st.floats(allow_nan=True, allow_infinity=True))
def test_property_float_is_always_rejected_across_value_objects(flt: float) -> None:
    with pytest.raises(ValidationError):
        Money(amount=flt)  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        Percentage(rate=flt)  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        Shares(quantity=flt)  # type: ignore[arg-type]


@given(a=FINITE_DECIMALS, b=FINITE_DECIMALS, c=FINITE_DECIMALS)
def test_property_money_algebraic_invariants(a: Decimal, b: Decimal, c: Decimal) -> None:
    ma = Money(amount=a)
    mb = Money(amount=b)
    mc = Money(amount=c)
    zero = Money.zero()

    assert ma + mb == mb + ma
    assert (ma + mb) + mc == ma + (mb + mc)
    assert ma + zero == ma
    assert ma - ma == zero
    neg_ma = -ma
    assert -neg_ma == ma


def test_money_rounding_half_up_and_operations() -> None:
    # Regulation (EC) 1103/97: 0.005 EUR rounds half up to 0.01 EUR (not banker's 0.00)
    assert Money(amount="0.005").quantize() == Money(amount="0.01")
    assert Money(amount="2.675").quantize() == Money(amount="2.68")

    base = Money(amount="10000.00")
    ter = Percentage.from_percent("0.07")
    fee = base.multiply(ter)
    assert fee == Money(amount="7.000000")
    assert fee.quantize() == Money(amount="7.00")
    assert base.multiply(2) == Money(amount="20000.00")
    assert base.multiply("1.5") == Money(amount="15000.000")

    low = Money(amount="10.00")
    high = Money(amount="20.00")
    assert low < high
    assert low <= high
    assert low <= Money(amount="10.00")
    assert high > low
    assert high >= low
    assert high >= Money(amount="20.00")


def test_money_rejects_currency_mismatch_and_mutation() -> None:
    eur = Money(amount="100.00", currency=Currency.EUR)
    usd = Money(amount="100.00", currency=Currency.USD)

    with pytest.raises(ValueError, match="Cannot operate on different currencies"):
        _ = eur + usd
    with pytest.raises(ValueError, match="Cannot operate on different currencies"):
        _ = eur - usd
    with pytest.raises(ValueError, match="Cannot operate on different currencies"):
        _ = eur < usd
    with pytest.raises(ValidationError):
        eur.amount = Decimal("200.00")  # type: ignore[misc]


@given(pct=FINITE_DECIMALS)
def test_property_percentage_roundtrip_conversions(pct: Decimal) -> None:
    p_from_pct = Percentage.from_percent(pct)
    assert p_from_pct.as_percent == pct
    assert p_from_pct.as_rate == pct / Decimal("100")

    p_from_rate = Percentage.from_rate(pct)
    assert p_from_rate.as_rate == pct


def test_percentage_arithmetic_and_serialization() -> None:
    p1 = Percentage.from_percent("0.15")
    p2 = Percentage.from_percent("0.07")
    diff = p1 - p2
    total = p1 + p2

    assert diff.as_percent == Decimal("0.08")
    assert total.as_percent == Decimal("0.22")
    assert p2.model_dump(mode="json") == {"rate": "0.0007"}


@given(q1=NON_NEGATIVE_DECIMALS, q2=NON_NEGATIVE_DECIMALS)
def test_property_shares_addition_and_subtraction(q1: Decimal, q2: Decimal) -> None:
    s1 = Shares(quantity=q1)
    s2 = Shares(quantity=q2)
    combined = s1 + s2
    assert combined.quantity == q1 + q2
    assert (combined - s2).quantity == q1


def test_shares_validation_quantization_and_serialization() -> None:
    zero = Shares.zero()
    assert zero.quantity == Decimal("0")

    fractional = Shares(quantity="12.3456785")
    assert fractional.quantize() == Shares(quantity="12.345679")
    assert fractional.quantize().model_dump(mode="json") == {"quantity": "12.345679"}

    with pytest.raises(ValidationError, match="Share quantity cannot be negative"):
        Shares(quantity="-0.000001")

    with pytest.raises(ValueError, match="Cannot subtract more shares than currently held"):
        _ = Shares(quantity="5") - Shares(quantity="5.000001")


@pytest.mark.parametrize("raw_isin", CORPUS_ISINS)
def test_all_12_corpus_isins_are_valid(raw_isin: str) -> None:
    isin = Isin(value=f"  {raw_isin.lower()} ")
    assert isin.value == raw_isin
    assert isin.country_code == raw_isin[:2]
    assert isin.nsin == raw_isin[2:11]
    assert isin.check_digit == raw_isin[11]
    assert validate_isin_checksum(raw_isin) is True


@pytest.mark.parametrize("raw_isin", CORPUS_ISINS)
@pytest.mark.parametrize("wrong_digit", ["0", "1", "2", "3", "4", "5", "6", "7", "8", "9"])
def test_isin_rejects_any_corrupted_check_digit(raw_isin: str, wrong_digit: str) -> None:
    if wrong_digit == raw_isin[-1]:
        return
    corrupted = raw_isin[:-1] + wrong_digit
    assert validate_isin_checksum(corrupted) is False
    with pytest.raises(ValidationError, match="failed ISO 6166 Luhn mod-10 checksum"):
        Isin(value=corrupted)


@pytest.mark.parametrize(
    "invalid_isin",
    [
        123456789012,
        "SHORT",
        "1200B5BMR087",
        "IE00B5BMR08A",
        "IE00B5BMR08!",
    ],
)
def test_isin_rejects_malformed_inputs(invalid_isin: object) -> None:
    if isinstance(invalid_isin, str):
        assert validate_isin_checksum(invalid_isin) is False
    with pytest.raises(ValidationError):
        Isin(value=invalid_isin)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("year", "expected_top_rate"),
    [
        (2024, Decimal("0.28")),
        (2025, Decimal("0.30")),
        (2026, Decimal("0.30")),
    ],
)
def test_tax_year_parameters_presets_for_2024_2025_2026(
    year: int, expected_top_rate: Decimal
) -> None:
    params = TaxYearParameters.for_year(year)
    assert params.fiscal_year == year
    assert len(params.savings_brackets) == 5
    assert params.savings_brackets[0].lower_bound == Money(amount="0.00")
    assert params.savings_brackets[-1].upper_bound is None
    assert params.savings_brackets[-1].rate.as_rate == expected_top_rate
    assert params.withholding_rate.as_percent == Decimal("19")
    assert params.cross_compartment_offset_limit.as_percent == Decimal("25")
    assert params.loss_carryforward_years == 4
    assert params.two_month_window_days == 60


def test_tax_bracket_and_tax_year_parameters_validation_errors() -> None:
    with pytest.raises(ValueError, match="Unsupported Spanish IRPF fiscal year"):
        TaxYearParameters.for_year(2020)

    with pytest.raises(ValidationError, match="lower_bound cannot be negative"):
        TaxBracket(
            lower_bound=Money(amount="-1.00"),
            upper_bound=Money(amount="6000.00"),
            rate=Percentage(rate="0.19"),
        )

    with pytest.raises(ValidationError, match="marginal rate must be between 0% and 100%"):
        TaxBracket(
            lower_bound=Money(amount="0.00"),
            upper_bound=Money(amount="6000.00"),
            rate=Percentage(rate="1.05"),
        )

    with pytest.raises(ValidationError, match="bounds must share the same currency"):
        TaxBracket(
            lower_bound=Money(amount="0.00", currency=Currency.EUR),
            upper_bound=Money(amount="6000.00", currency=Currency.USD),
            rate=Percentage(rate="0.19"),
        )

    with pytest.raises(
        ValidationError, match="upper_bound must be strictly greater than lower_bound"
    ):
        TaxBracket(
            lower_bound=Money(amount="6000.00"),
            upper_bound=Money(amount="6000.00"),
            rate=Percentage(rate="0.19"),
        )

    with pytest.raises(ValidationError, match="savings_brackets cannot be empty"):
        TaxYearParameters(fiscal_year=2025, savings_brackets=())

    with pytest.raises(ValidationError, match=r"First tax bracket must start at 0\.00 EUR"):
        TaxYearParameters(
            fiscal_year=2025,
            savings_brackets=(
                TaxBracket(
                    lower_bound=Money(amount="100.00"),
                    upper_bound=None,
                    rate=Percentage(rate="0.19"),
                ),
            ),
        )

    with pytest.raises(
        ValidationError,
        match="Only the final tax bracket may have an unbounded upper_bound",
    ):
        TaxYearParameters(
            fiscal_year=2025,
            savings_brackets=(
                TaxBracket(
                    lower_bound=Money(amount="0.00"),
                    upper_bound=None,
                    rate=Percentage(rate="0.19"),
                ),
                TaxBracket(
                    lower_bound=Money(amount="6000.00"),
                    upper_bound=None,
                    rate=Percentage(rate="0.21"),
                ),
            ),
        )

    with pytest.raises(ValidationError, match="Tax brackets must be contiguous"):
        TaxYearParameters(
            fiscal_year=2025,
            savings_brackets=(
                TaxBracket(
                    lower_bound=Money(amount="0.00"),
                    upper_bound=Money(amount="6000.00"),
                    rate=Percentage(rate="0.19"),
                ),
                TaxBracket(
                    lower_bound=Money(amount="7000.00"),
                    upper_bound=None,
                    rate=Percentage(rate="0.21"),
                ),
            ),
        )

    with pytest.raises(ValidationError, match="Final tax bracket must have upper_bound=None"):
        TaxYearParameters(
            fiscal_year=2025,
            savings_brackets=(
                TaxBracket(
                    lower_bound=Money(amount="0.00"),
                    upper_bound=Money(amount="6000.00"),
                    rate=Percentage(rate="0.19"),
                ),
            ),
        )

    with pytest.raises(
        ValidationError, match="Carry-forward years and window days must be positive"
    ):
        TaxYearParameters(
            fiscal_year=2025,
            savings_brackets=(
                TaxBracket(
                    lower_bound=Money(amount="0.00"),
                    upper_bound=None,
                    rate=Percentage(rate="0.19"),
                ),
            ),
            loss_carryforward_years=0,
        )
