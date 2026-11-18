"""Immutable domain value objects for financial and Spanish IRPF tax calculations.

Implements ADR-0002 (Spanish IRPF versioned parameters), ADR-0005 (Pydantic v2
frozen models), and ADR-0010 (exact Decimal arithmetic, boundary quantization,
and string serialization).
"""

from __future__ import annotations

import re
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation
from enum import StrEnum
from typing import Self

from pydantic import BaseModel, ConfigDict, field_serializer, field_validator, model_validator

EUR_QUANTUM = Decimal("0.01")
SHARES_QUANTUM = Decimal("0.000001")
HUNDRED = Decimal("100")

type DecimalInput = Decimal | int | str

_ISIN_PATTERN = re.compile(r"^[A-Z]{2}[A-Z0-9]{9}[0-9]$")


def _parse_strict_decimal(value: object) -> Decimal:
    """Parse an exact Decimal from Decimal, int, or str; strictly reject float and bool."""
    if isinstance(value, (float, bool)):
        raise ValueError("Float and boolean values are forbidden for exact financial decimals.")
    if isinstance(value, Decimal):
        if not value.is_finite():
            raise ValueError("Decimal value must be finite.")
        return value
    if isinstance(value, int):
        return Decimal(value)
    if isinstance(value, str):
        stripped = value.strip()
        if not stripped:
            raise ValueError("Decimal string cannot be empty.")
        try:
            parsed = Decimal(stripped)
        except InvalidOperation as exc:
            raise ValueError(f"Invalid decimal string: {value!r}") from exc
        if not parsed.is_finite():
            raise ValueError("Decimal value must be finite.")
        return parsed
    raise ValueError(f"Unsupported type for Decimal conversion: {type(value).__name__}")


def validate_isin_checksum(code: str) -> bool:
    """Validate an ISO 6166 12-character ISIN using the Luhn mod-10 double-add-double check."""
    normalized = code.strip().upper()
    if not _ISIN_PATTERN.match(normalized):
        return False

    # Convert A-Z to 10-35 (ord('A') == 65 -> 65 - 55 == 10) and expand into single digits
    expanded_digits = "".join(ch if ch.isdigit() else str(ord(ch) - 55) for ch in normalized)

    total = 0
    for idx, digit_char in enumerate(reversed(expanded_digits)):
        digit = int(digit_char)
        if idx % 2 == 1:
            doubled = digit * 2
            total += doubled - 9 if doubled >= 10 else doubled
        else:
            total += digit

    return total % 10 == 0


class Currency(StrEnum):
    """ISO 4217 currency codes supported by the domain."""

    EUR = "EUR"
    USD = "USD"
    GBP = "GBP"
    JPY = "JPY"


class Money(BaseModel):
    """Monetary value object preserving full internal Decimal precision (ADR-0010).

    Quantizes to 0.01 EUR with ROUND_HALF_UP only at boundaries per Council
    Regulation (EC) No 1103/97.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    amount: Decimal
    currency: Currency = Currency.EUR

    def __init__(
        self,
        *,
        amount: DecimalInput,
        currency: Currency = Currency.EUR,
    ) -> None:
        super().__init__(amount=amount, currency=currency)  # type: ignore[arg-type]

    @field_validator("amount", mode="before")
    @classmethod
    def _validate_amount(cls, value: object) -> Decimal:
        return _parse_strict_decimal(value)

    @field_serializer("amount")
    def _serialize_amount(self, value: Decimal) -> str:
        return str(value)

    @classmethod
    def zero(cls, currency: Currency = Currency.EUR) -> Self:
        """Return a zero monetary amount in the given currency."""
        return cls(amount=Decimal("0.00"), currency=currency)

    def quantize(self) -> Self:
        """Quantize the amount to 2 decimal places using ROUND_HALF_UP (Reg. EC 1103/97)."""
        quantized = self.amount.quantize(EUR_QUANTUM, rounding=ROUND_HALF_UP)
        return type(self)(amount=quantized, currency=self.currency)

    def _assert_same_currency(self, other: Money) -> None:
        if self.currency != other.currency:
            raise ValueError(
                f"Cannot operate on different currencies: {self.currency} vs {other.currency}"
            )

    def __add__(self, other: Money) -> Money:
        self._assert_same_currency(other)
        return Money(amount=self.amount + other.amount, currency=self.currency)

    def __sub__(self, other: Money) -> Money:
        self._assert_same_currency(other)
        return Money(amount=self.amount - other.amount, currency=self.currency)

    def __neg__(self) -> Money:
        return Money(amount=-self.amount, currency=self.currency)

    def multiply(self, factor: Decimal | int | str | Percentage) -> Money:
        """Multiply money by an exact scalar or Percentage without intermediate rounding."""
        scalar = factor.rate if isinstance(factor, Percentage) else _parse_strict_decimal(factor)
        return Money(amount=self.amount * scalar, currency=self.currency)

    def __lt__(self, other: Money) -> bool:
        self._assert_same_currency(other)
        return self.amount < other.amount

    def __le__(self, other: Money) -> bool:
        self._assert_same_currency(other)
        return self.amount <= other.amount

    def __gt__(self, other: Money) -> bool:
        self._assert_same_currency(other)
        return self.amount > other.amount

    def __ge__(self, other: Money) -> bool:
        self._assert_same_currency(other)
        return self.amount >= other.amount


class Percentage(BaseModel):
    """Exact percentage value object storing the decimal fraction (`rate`) internally.

    For example, 19% is stored as `rate = Decimal('0.19')` and a 0.07% TER is stored
    as `rate = Decimal('0.0007')`.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    rate: Decimal

    def __init__(self, *, rate: DecimalInput) -> None:
        super().__init__(rate=rate)  # type: ignore[arg-type]

    @field_validator("rate", mode="before")
    @classmethod
    def _validate_rate(cls, value: object) -> Decimal:
        return _parse_strict_decimal(value)

    @field_serializer("rate")
    def _serialize_rate(self, value: Decimal) -> str:
        return str(value)

    @classmethod
    def from_rate(cls, value: Decimal | int | str) -> Self:
        """Create a Percentage directly from a decimal fraction (e.g. '0.0007' for 0.07%)."""
        return cls(rate=_parse_strict_decimal(value))

    @classmethod
    def from_percent(cls, value: Decimal | int | str) -> Self:
        """Create a Percentage from percentage points (e.g. '0.07' -> rate '0.0007')."""
        parsed = _parse_strict_decimal(value)
        return cls(rate=parsed / HUNDRED)

    @property
    def as_rate(self) -> Decimal:
        """Return the decimal multiplier (e.g. Decimal('0.19') for 19%)."""
        return self.rate

    @property
    def as_percent(self) -> Decimal:
        """Return the percentage points value (e.g. Decimal('19') for 19%)."""
        return self.rate * HUNDRED

    def __add__(self, other: Percentage) -> Percentage:
        return Percentage(rate=self.rate + other.rate)

    def __sub__(self, other: Percentage) -> Percentage:
        return Percentage(rate=self.rate - other.rate)


class Shares(BaseModel):
    """Non-negative fund or ETF share quantity, quantized to 6 decimal places at boundaries."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    quantity: Decimal

    def __init__(self, *, quantity: DecimalInput) -> None:
        super().__init__(quantity=quantity)  # type: ignore[arg-type]

    @field_validator("quantity", mode="before")
    @classmethod
    def _validate_quantity(cls, value: object) -> Decimal:
        parsed = _parse_strict_decimal(value)
        if parsed < Decimal(0):
            raise ValueError("Share quantity cannot be negative.")
        return parsed

    @field_serializer("quantity")
    def _serialize_quantity(self, value: Decimal) -> str:
        return str(value)

    @classmethod
    def zero(cls) -> Self:
        """Return a zero share quantity."""
        return cls(quantity=Decimal("0"))

    def quantize(self) -> Self:
        """Quantize the share quantity to 6 decimal places using ROUND_HALF_UP (ADR-0010)."""
        quantized = self.quantity.quantize(SHARES_QUANTUM, rounding=ROUND_HALF_UP)
        return type(self)(quantity=quantized)

    def __add__(self, other: Shares) -> Shares:
        return Shares(quantity=self.quantity + other.quantity)

    def __sub__(self, other: Shares) -> Shares:
        if other.quantity > self.quantity:
            raise ValueError("Cannot subtract more shares than currently held.")
        return Shares(quantity=self.quantity - other.quantity)


class Isin(BaseModel):
    """ISO 6166 International Securities Identification Number validated via Luhn mod-10."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    value: str

    @field_validator("value", mode="before")
    @classmethod
    def _validate_isin(cls, raw: object) -> str:
        if not isinstance(raw, str):
            raise ValueError("ISIN must be a string.")
        normalized = raw.strip().upper()
        if not _ISIN_PATTERN.match(normalized):
            raise ValueError(
                f"Invalid ISIN format {raw!r}: expected 2 country letters, 9 alphanumeric "
                "NSIN characters, and 1 numeric check digit."
            )
        if not validate_isin_checksum(normalized):
            raise ValueError(f"ISIN {normalized!r} failed ISO 6166 Luhn mod-10 checksum check.")
        return normalized

    @property
    def country_code(self) -> str:
        """Return the ISO 3166-1 alpha-2 country of domicile (e.g. 'IE', 'LU')."""
        return self.value[:2]

    @property
    def nsin(self) -> str:
        """Return the 9-character National Securities Identifying Number."""
        return self.value[2:11]

    @property
    def check_digit(self) -> str:
        """Return the terminal Luhn check digit."""
        return self.value[11]


class TaxBracket(BaseModel):
    """Single marginal slice of the Spanish IRPF savings tax base (Art. 66 & 76 LIRPF)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    lower_bound: Money
    upper_bound: Money | None = None
    rate: Percentage

    @model_validator(mode="after")
    def _validate_bounds_and_rate(self) -> Self:
        if self.lower_bound.amount < Decimal(0):
            raise ValueError("Tax bracket lower_bound cannot be negative.")
        if self.rate.rate < Decimal(0) or self.rate.rate > Decimal(1):
            raise ValueError("Tax bracket marginal rate must be between 0% and 100%.")
        if self.upper_bound is not None:
            if self.upper_bound.currency != self.lower_bound.currency:
                raise ValueError("Tax bracket bounds must share the same currency.")
            if self.upper_bound.amount <= self.lower_bound.amount:
                raise ValueError(
                    "Tax bracket upper_bound must be strictly greater than lower_bound."
                )
        return self


class TaxYearParameters(BaseModel):
    """Versioned Spanish IRPF savings tax parameters per fiscal year (Ley 35/2006 LIRPF).

    Cites:
    - Art. 66 & Art. 76 LIRPF (and Ley 7/2024 for 2025+ top bracket): savings tax scale.
    - Art. 101 LIRPF: 19% withholding rate on capital income and fund redemptions.
    - Art. 49 LIRPF: 25% cross-compartment offset limit and 4-year loss carry-forward.
    - Art. 33.5.f LIRPF: 2-month (60-day) homogeneous security loss deferral window.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    fiscal_year: int
    savings_brackets: tuple[TaxBracket, ...]
    withholding_rate: Percentage = Percentage(rate=Decimal("0.19"))
    cross_compartment_offset_limit: Percentage = Percentage(rate=Decimal("0.25"))
    loss_carryforward_years: int = 4
    two_month_window_days: int = 60

    @model_validator(mode="after")
    def _validate_brackets_continuity(self) -> Self:
        if not self.savings_brackets:
            raise ValueError("savings_brackets cannot be empty.")
        if self.savings_brackets[0].lower_bound.amount != Decimal(0):
            raise ValueError("First tax bracket must start at 0.00 EUR.")

        for idx in range(len(self.savings_brackets) - 1):
            current_bracket = self.savings_brackets[idx]
            next_bracket = self.savings_brackets[idx + 1]
            if current_bracket.upper_bound is None:
                raise ValueError("Only the final tax bracket may have an unbounded upper_bound.")
            if current_bracket.upper_bound != next_bracket.lower_bound:
                raise ValueError(
                    "Tax brackets must be contiguous: each upper_bound must match the next "
                    "bracket's lower_bound."
                )

        if self.savings_brackets[-1].upper_bound is not None:
            raise ValueError("Final tax bracket must have upper_bound=None.")

        if self.loss_carryforward_years <= 0 or self.two_month_window_days <= 0:
            raise ValueError("Carry-forward years and window days must be positive integers.")

        return self

    @classmethod
    def for_year(cls, fiscal_year: int) -> Self:
        """Return official AEAT Common Territory IRPF parameters for 2024, 2025, or 2026."""
        if fiscal_year not in (2024, 2025, 2026):
            raise ValueError(f"Unsupported Spanish IRPF fiscal year: {fiscal_year}")

        top_rate = Decimal("0.28") if fiscal_year == 2024 else Decimal("0.30")
        brackets = (
            TaxBracket(
                lower_bound=Money(amount="0.00"),
                upper_bound=Money(amount="6000.00"),
                rate=Percentage(rate="0.19"),
            ),
            TaxBracket(
                lower_bound=Money(amount="6000.00"),
                upper_bound=Money(amount="50000.00"),
                rate=Percentage(rate="0.21"),
            ),
            TaxBracket(
                lower_bound=Money(amount="50000.00"),
                upper_bound=Money(amount="200000.00"),
                rate=Percentage(rate="0.23"),
            ),
            TaxBracket(
                lower_bound=Money(amount="200000.00"),
                upper_bound=Money(amount="300000.00"),
                rate=Percentage(rate="0.27"),
            ),
            TaxBracket(
                lower_bound=Money(amount="300000.00"),
                upper_bound=None,
                rate=Percentage(rate=top_rate),
            ),
        )
        return cls(fiscal_year=fiscal_year, savings_brackets=brackets)
