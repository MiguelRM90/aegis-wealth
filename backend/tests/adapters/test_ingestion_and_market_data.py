"""Contract and unit tests for the KID ingestion pipeline and CSV market data adapter."""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from aegis_wealth.adapters import (
    CsvMarketDataAdapter,
    FakeEmbeddingAdapter,
    ManifestDocumentEntry,
    PdfplumberDocumentParserAdapter,
    chunk_kid_document,
    compute_file_sha256,
    load_corpus_manifest,
    verify_pdf_checksum,
)
from aegis_wealth.application import (
    DistributionPolicy,
    DocumentParserPort,
    MarketDataPort,
    ParsedKidDocument,
    ParsedKidSection,
    ParsedTable,
)
from aegis_wealth.domain import Currency, Isin, Percentage
from tests.contracts.port_contracts import (
    DocumentParserPortContractSuite,
    MarketDataPortContractSuite,
)

REPO_BACKEND_DATA_DIR = Path(__file__).resolve().parents[2] / "data"


def write_synthetic_priips_kid_pdf(target_path: Path) -> None:
    """Generate a minimal, deterministic 1-page PDF with PRIIPs headings and a bordered table."""
    stream = (
        b"BT\n"
        b"/F1 12 Tf\n"
        b"1 0 0 1 50 750 Tm (iShares Core S&P 500 UCITS ETF) Tj\n"
        b"1 0 0 1 50 720 Tm (Que es este producto?) Tj\n"
        b"1 0 0 1 50 700 Tm (Fondo cotizado UCITS con ISIN IE00B5BMR087.) Tj\n"
        b"1 0 0 1 50 670 Tm (Cuales son los costes?) Tj\n"
        b"1 0 0 1 50 650 Tm (Gastos corrientes anuales del fondo.) Tj\n"
        b"ET\n"
        b"0.5 w\n"
        b"50 600 m 450 600 l S\n"
        b"50 570 m 450 570 l S\n"
        b"50 540 m 450 540 l S\n"
        b"50 600 m 50 540 l S\n"
        b"250 600 m 250 540 l S\n"
        b"450 600 m 450 540 l S\n"
        b"BT\n"
        b"/F1 10 Tf\n"
        b"1 0 0 1 60 580 Tm (Cost Category) Tj\n"
        b"1 0 0 1 260 580 Tm (Annual Impact) Tj\n"
        b"1 0 0 1 60 550 Tm (Ongoing charges TER) Tj\n"
        b"1 0 0 1 260 550 Tm (0.07%) Tj\n"
        b"ET"
    )
    objs = [
        b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n",
        b"2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n",
        (
            b"3 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 595 842] "
            b"/Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >>\nendobj\n"
        ),
        b"4 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\nendobj\n",
        f"5 0 obj\n<< /Length {len(stream)} >>\nstream\n".encode("ascii")
        + stream
        + b"\nendstream\nendobj\n",
    ]
    out = bytearray(b"%PDF-1.4\n")
    offsets: list[int] = []
    for obj in objs:
        offsets.append(len(out))
        out.extend(obj)
    xref_pos = len(out)
    out.extend(f"xref\n0 {len(objs) + 1}\n0000000000 65535 f \n".encode("ascii"))
    for off in offsets:
        out.extend(f"{off:010d} 00000 n \n".encode("ascii"))
    out.extend(
        f"trailer\n<< /Size {len(objs) + 1} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n".encode(
            "ascii"
        )
    )
    target_path.write_bytes(bytes(out))


class TestPdfplumberDocumentParserContract(DocumentParserPortContractSuite):
    """Verify `PdfplumberDocumentParserAdapter` against `DocumentParserPortContractSuite`."""

    def make_document_parser_and_sample_pdf(
        self, tmp_path: Path
    ) -> tuple[DocumentParserPort, Path]:
        pdf_path = tmp_path / "IE00B5BMR087_KID_ES.pdf"
        write_synthetic_priips_kid_pdf(pdf_path)
        return PdfplumberDocumentParserAdapter(), pdf_path


class TestCsvMarketDataContract(MarketDataPortContractSuite):
    """Verify `CsvMarketDataAdapter` against `MarketDataPortContractSuite`."""

    def make_populated_market_data_adapter(self) -> MarketDataPort:
        csv_path = REPO_BACKEND_DATA_DIR / "sample_market_data.csv"
        tmp_filtered = CsvMarketDataAdapter(csv_path)
        # Verify the real CSV file has data for IE00B5BMR087; remove LU0659580079 in a copy
        # only if needed by the contract's unknown-ISIN test, or pass a subset CSV:
        assert len(tmp_filtered.get_nav_series(Isin(value="IE00B5BMR087"))) == 6
        return _SubsetCsvMarketDataFactory.create()


class _SubsetCsvMarketDataFactory:
    @staticmethod
    def create() -> MarketDataPort:
        csv_path = REPO_BACKEND_DATA_DIR / "sample_market_data.csv"
        lines = csv_path.read_text(encoding="utf-8").splitlines()
        # Filter out LU0659580079 so the contract test can use it as an unknown ISIN
        filtered_lines = [line for line in lines if not line.startswith("LU0659580079,")]
        subset_path = Path("/tmp/aegis_wealth_contract_subset_market_data.csv")
        subset_path.write_text("\n".join(filtered_lines) + "\n", encoding="utf-8")
        return CsvMarketDataAdapter(subset_path)


def test_full_sample_market_data_csv_covers_all_12_corpus_isins() -> None:
    manifest = load_corpus_manifest(REPO_BACKEND_DATA_DIR / "corpus_manifest.json")
    adapter = CsvMarketDataAdapter(REPO_BACKEND_DATA_DIR / "sample_market_data.csv")

    assert len(manifest.documents) == 12
    for doc in manifest.documents:
        series = adapter.get_nav_series(doc.isin)
        assert len(series) == 6
        latest = adapter.get_latest_nav(doc.isin)
        assert latest == series[-1]


def test_csv_market_data_adapter_error_handling(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        CsvMarketDataAdapter(tmp_path / "missing.csv")

    bad_csv = tmp_path / "bad_headers.csv"
    bad_csv.write_text("isin,price\nIE00B5BMR087,100.00\n", encoding="utf-8")
    with pytest.raises(ValueError, match="CSV must contain columns"):
        CsvMarketDataAdapter(bad_csv)


def test_corpus_manifest_loading_and_checksum_verification(tmp_path: Path) -> None:
    manifest_path = REPO_BACKEND_DATA_DIR / "corpus_manifest.json"
    manifest = load_corpus_manifest(manifest_path)

    sp500_ishares = manifest.get_by_isin(Isin(value="IE00B5BMR087"))
    assert sp500_ishares.ongoing_charges_pct == Percentage.from_percent("0.07")
    assert sp500_ishares.distribution_policy == DistributionPolicy.ACC
    assert sp500_ishares.transferable_in_spain is False

    vanguard_world = manifest.get_by_isin(Isin(value="IE00B03HD191"))
    assert vanguard_world.transferable_in_spain is True

    with pytest.raises(KeyError):
        manifest.get_by_isin(Isin(value="US0378331005"))

    sample_pdf = tmp_path / "sample.pdf"
    write_synthetic_priips_kid_pdf(sample_pdf)
    digest = compute_file_sha256(sample_pdf)

    assert verify_pdf_checksum(sample_pdf, None) is True
    assert verify_pdf_checksum(sample_pdf, digest.upper()) is True
    assert verify_pdf_checksum(sample_pdf, "0" * 64) is False

    with pytest.raises(FileNotFoundError):
        verify_pdf_checksum(tmp_path / "nope.pdf", digest)


def test_manifest_document_entry_validation_rules() -> None:
    base_payload: dict[str, object] = {
        "isin": "IE00B5BMR087",
        "ticker": "CSPX",
        "name": "iShares Core S&P 500",
        "issuer": "BlackRock",
        "vehicle_type": "ETF",
        "asset_class": "EQUITY_US",
        "benchmark_index": "S&P 500",
        "distribution_policy": "ACC",
        "replication_method": "PHYSICAL",
        "currency": "USD",
        "currency_hedged": False,
        "domicile": "IE",
        "sri_indicator": 5,
        "ongoing_charges_pct": "0.07",
        "transferable_in_spain": False,
        "language": "es",
        "local_filename": "IE00B5BMR087.pdf",
        "source_url": "https://example.com/kid.pdf",
        "sha256": None,
    }

    with pytest.raises(ValidationError, match="SRI indicator must be between 1 and 7"):
        ManifestDocumentEntry.model_validate({**base_payload, "sri_indicator": 8})

    with pytest.raises(ValidationError, match="Listed ETFs cannot be marked transferable_in_spain"):
        ManifestDocumentEntry.model_validate({**base_payload, "transferable_in_spain": True})


def test_structure_aware_chunking_preserves_headers_and_tables(tmp_path: Path) -> None:
    pdf_path = tmp_path / "IE00B5BMR087.pdf"
    write_synthetic_priips_kid_pdf(pdf_path)

    parser = PdfplumberDocumentParserAdapter()
    parsed_doc = parser.parse_kid_pdf(pdf_path=pdf_path, isin=Isin(value="IE00B5BMR087"))
    embedder = FakeEmbeddingAdapter(dimension=8)

    chunks = chunk_kid_document(
        document=parsed_doc,
        embedding_port=embedder,
        currency=Currency.USD,
        distribution_policy=DistributionPolicy.ACC,
        max_chunk_chars=600,
    )

    assert len(chunks) >= 2
    for chunk in chunks:
        assert "[ISIN: IE00B5BMR087 |" in chunk.content
        assert "Divisa: USD | Política: ACC" in chunk.content
        assert chunk.metadata.isin == Isin(value="IE00B5BMR087")
        assert chunk.metadata.currency == Currency.USD
        assert chunk.metadata.distribution_policy == DistributionPolicy.ACC
        assert len(chunk.embedding) == 8

    costs_chunks = [c for c in chunks if c.metadata.section_id == "costs"]
    assert len(costs_chunks) == 1
    assert "| Cost Category | Annual Impact |" in costs_chunks[0].content
    assert "| Ongoing charges TER | 0.07% |" in costs_chunks[0].content


def test_chunk_kid_document_splits_large_sections_and_validates_max_chars() -> None:
    embedder = FakeEmbeddingAdapter(dimension=8)
    isin = Isin(value="IE00B5BMR087")

    long_para_1 = "Parrafo uno sobre riesgos de mercado. " * 10
    long_para_2 = "Parrafo dos sobre volatilidad historica. " * 10
    table = ParsedTable(
        page_number=2,
        headers=("Escenario", "Rentabilidad"),
        rows=(("Tensión", "-45%"), ("Moderado", "+8%")),
        markdown=(
            "| Escenario | Rentabilidad |\n| --- | --- |\n| Tensión | -45% |\n| Moderado | +8% |"
        ),
    )
    doc = ParsedKidDocument(
        document_id="kid-ie00b5bmr087",
        isin=isin,
        product_name="iShares Core S&P 500 UCITS ETF",
        sections=(
            ParsedKidSection(
                section_id="risks",
                heading="¿Cuáles son los riesgos?",
                page_number=2,
                text=f"{long_para_1}\n\n{long_para_2}",
                tables=(table,),
            ),
        ),
    )

    chunks = chunk_kid_document(
        document=doc,
        embedding_port=embedder,
        max_chunk_chars=450,
    )
    assert len(chunks) >= 2
    assert chunks[0].chunk_id == "kid-ie00b5bmr087:risks:1"
    assert chunks[1].chunk_id == "kid-ie00b5bmr087:risks:2"
    assert any("| Escenario | Rentabilidad |" in c.content for c in chunks)

    with pytest.raises(ValueError, match="max_chunk_chars must be at least 200"):
        chunk_kid_document(document=doc, embedding_port=embedder, max_chunk_chars=100)
