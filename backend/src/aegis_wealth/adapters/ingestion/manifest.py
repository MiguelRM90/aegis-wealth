"""Corpus manifest loader and SHA-256 integrity verifier (ADR-0012)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Self

from pydantic import BaseModel, ConfigDict, field_validator, model_validator

from aegis_wealth.application.ports import DistributionPolicy, ReplicationMethod
from aegis_wealth.domain.tax_engines import VehicleType
from aegis_wealth.domain.value_objects import Currency, Isin, Percentage


class ManifestDocumentEntry(BaseModel):
    """Metadata and checksum specification for a single KID in `corpus_manifest.json`."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    isin: Isin
    ticker: str | None = None
    name: str
    issuer: str
    vehicle_type: VehicleType
    asset_class: str
    benchmark_index: str
    distribution_policy: DistributionPolicy
    replication_method: ReplicationMethod
    currency: Currency
    currency_hedged: bool
    domicile: str
    sri_indicator: int
    ongoing_charges_pct: Percentage
    transferable_in_spain: bool
    language: str
    local_filename: str
    source_url: str
    sha256: str | None = None

    @field_validator("isin", mode="before")
    @classmethod
    def _coerce_isin(cls, value: object) -> Isin:
        if isinstance(value, Isin):
            return value
        if isinstance(value, str):
            return Isin(value=value)
        raise ValueError("isin must be a string or Isin instance.")

    @field_validator("ongoing_charges_pct", mode="before")
    @classmethod
    def _coerce_ter_percent(cls, value: object) -> Percentage:
        if isinstance(value, Percentage):
            return value
        if isinstance(value, str):
            return Percentage.from_percent(value)
        raise ValueError("ongoing_charges_pct must be a percentage string or Percentage.")

    @model_validator(mode="after")
    def _validate_sri_and_transferability(self) -> Self:
        if not (1 <= self.sri_indicator <= 7):
            raise ValueError("PRIIPs SRI indicator must be between 1 and 7.")
        if self.vehicle_type == VehicleType.ETF and self.transferable_in_spain:
            raise ValueError("Listed ETFs cannot be marked transferable_in_spain (Art. 94 LIRPF).")
        return self


class CorpusManifest(BaseModel):
    """Typed representation of `backend/data/corpus_manifest.json`."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    schema_version: str
    description: str
    documents: tuple[ManifestDocumentEntry, ...]

    def get_by_isin(self, isin: Isin) -> ManifestDocumentEntry:
        """Return the manifest entry for `isin` or raise `KeyError`."""
        for doc in self.documents:
            if doc.isin == isin:
                return doc
        raise KeyError(f"ISIN {isin.value} not found in corpus manifest.")


def load_corpus_manifest(manifest_path: Path) -> CorpusManifest:
    """Load and validate `corpus_manifest.json` from `manifest_path`."""
    raw_text = manifest_path.read_text(encoding="utf-8")
    payload = json.loads(raw_text)
    return CorpusManifest.model_validate(payload)


def compute_file_sha256(file_path: Path) -> str:
    """Compute the lowercase hex SHA-256 digest of `file_path`."""
    hasher = hashlib.sha256()
    with file_path.open("rb") as handle:
        while chunk := handle.read(65536):
            hasher.update(chunk)
    return hasher.hexdigest()


def verify_pdf_checksum(file_path: Path, expected_sha256: str | None) -> bool:
    """Verify `file_path` against `expected_sha256` (returns True if expected is None)."""
    if not file_path.exists():
        raise FileNotFoundError(f"PDF file not found for checksum check: {file_path}")
    if expected_sha256 is None:
        return True
    actual = compute_file_sha256(file_path)
    return actual.lower() == expected_sha256.strip().lower()
