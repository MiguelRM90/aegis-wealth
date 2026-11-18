"""CSV-backed historical market data adapter implementing `MarketDataPort` (ADR-0012)."""

from __future__ import annotations

import csv
from datetime import date
from pathlib import Path

from aegis_wealth.application.ports import NavDataPoint
from aegis_wealth.domain.value_objects import Currency, Isin, Money


class CsvMarketDataAdapter:
    """Read historical NAV series from a local CSV file with exact Decimal `Money` values."""

    def __init__(self, csv_path: Path) -> None:
        if not csv_path.exists():
            raise FileNotFoundError(f"Market data CSV file not found: {csv_path}")

        self._series: dict[str, dict[date, NavDataPoint]] = {}
        with csv_path.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            required_cols = {"isin", "valuation_date", "nav", "currency"}
            fieldnames = set(reader.fieldnames or ())
            if not required_cols.issubset(fieldnames):
                raise ValueError(
                    f"CSV must contain columns {sorted(required_cols)}, got {sorted(fieldnames)}."
                )

            for row in reader:
                isin = Isin(value=row["isin"])
                val_date = date.fromisoformat(row["valuation_date"].strip())
                currency = Currency(row["currency"].strip().upper())
                nav_money = Money(amount=row["nav"].strip(), currency=currency)
                point = NavDataPoint(isin=isin, valuation_date=val_date, nav=nav_money)
                by_date = self._series.setdefault(isin.value, {})
                by_date[val_date] = point

    def get_nav_series(
        self,
        isin: Isin,
        *,
        start_date: date | None = None,
        end_date: date | None = None,
    ) -> tuple[NavDataPoint, ...]:
        if start_date is not None and end_date is not None and start_date > end_date:
            raise ValueError("start_date cannot be after end_date.")
        if isin.value not in self._series or not self._series[isin.value]:
            raise KeyError(f"No market data found for ISIN {isin.value}.")

        ordered = sorted(self._series[isin.value].values(), key=lambda p: p.valuation_date)
        filtered = [
            p
            for p in ordered
            if (start_date is None or p.valuation_date >= start_date)
            and (end_date is None or p.valuation_date <= end_date)
        ]
        return tuple(filtered)

    def get_latest_nav(self, isin: Isin) -> NavDataPoint:
        series = self.get_nav_series(isin)
        return series[-1]
