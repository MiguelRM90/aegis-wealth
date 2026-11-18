"""PRIIPs KID PDF parser adapter using `pdfplumber` (ADR-0007)."""

from __future__ import annotations

import re
from collections.abc import Sequence
from pathlib import Path

import pdfplumber

from aegis_wealth.application.ports import (
    ParsedKidDocument,
    ParsedKidSection,
    ParsedTable,
)
from aegis_wealth.domain.value_objects import Isin

_PRIIPS_SECTION_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "product",
        re.compile(r"(qu[eé]\s+es\s+este\s+producto|what\s+is\s+this\s+product)", re.IGNORECASE),
    ),
    (
        "risks",
        re.compile(
            r"(cu[aá]les\s+son\s+los\s+riesgos|what\s+are\s+the\s+risks)",
            re.IGNORECASE,
        ),
    ),
    (
        "scenarios",
        re.compile(
            r"(escenarios\s+de\s+rentabilidad|performance\s+scenarios)",
            re.IGNORECASE,
        ),
    ),
    (
        "insolvency",
        re.compile(
            r"(qu[eé]\s+pasa\s+si.*no\s+puede\s+pagar|what\s+happens\s+if.*unable\s+to\s+pay)",
            re.IGNORECASE,
        ),
    ),
    (
        "costs",
        re.compile(
            r"(cu[aá]les\s+son\s+los\s+costes|what\s+are\s+the\s+costs)",
            re.IGNORECASE,
        ),
    ),
    (
        "holding_period",
        re.compile(
            r"(cu[aá]nto\s+tiempo\s+debo\s+mantener|how\s+long\s+should\s+i\s+hold)",
            re.IGNORECASE,
        ),
    ),
    (
        "complaints",
        re.compile(
            r"(c[oó]mo\s+puedo\s+reclamar|how\s+can\s+i\s+complain)",
            re.IGNORECASE,
        ),
    ),
    (
        "other",
        re.compile(
            r"(otros\s+datos\s+de\s+inter[eé]s|other\s+relevant\s+information)",
            re.IGNORECASE,
        ),
    ),
)


def _clean_cell(cell: str | None) -> str:
    if cell is None:
        return ""
    return " ".join(cell.split())


def _rows_to_parsed_table(
    page_number: int,
    raw_rows: Sequence[Sequence[str | None]],
) -> ParsedTable | None:
    cleaned_rows: list[tuple[str, ...]] = []
    for row in raw_rows:
        cleaned = tuple(_clean_cell(cell) for cell in row)
        if any(cell != "" for cell in cleaned):
            cleaned_rows.append(cleaned)

    if len(cleaned_rows) < 2:
        return None

    headers = cleaned_rows[0]
    body_rows = tuple(cleaned_rows[1:])
    header_line = "| " + " | ".join(headers) + " |"
    separator_line = "| " + " | ".join("---" for _ in headers) + " |"
    body_lines = ["| " + " | ".join(r) + " |" for r in body_rows]
    markdown = "\n".join([header_line, separator_line, *body_lines])

    return ParsedTable(
        page_number=page_number,
        headers=headers,
        rows=body_rows,
        markdown=markdown,
    )


def _match_priips_heading(line: str) -> str | None:
    stripped = line.strip()
    if len(stripped) > 140:
        return None
    for section_id, pattern in _PRIIPS_SECTION_PATTERNS:
        if pattern.search(stripped):
            return section_id
    return None


class _MutableSectionAccumulator:
    def __init__(self, section_id: str, heading: str, page_number: int) -> None:
        self.section_id = section_id
        self.heading = heading
        self.page_number = page_number
        self.lines: list[str] = []
        self.tables: list[ParsedTable] = []

    def to_section(self) -> ParsedKidSection:
        return ParsedKidSection(
            section_id=self.section_id,
            heading=self.heading,
            page_number=self.page_number,
            text="\n".join(self.lines).strip(),
            tables=tuple(self.tables),
        )


class PdfplumberDocumentParserAdapter:
    """Deterministic `pdfplumber` implementation of `DocumentParserPort` (ADR-0007)."""

    def parse_kid_pdf(
        self,
        *,
        pdf_path: Path,
        isin: Isin,
        document_id: str | None = None,
    ) -> ParsedKidDocument:
        if not pdf_path.exists():
            raise FileNotFoundError(f"KID PDF file not found: {pdf_path}")

        doc_id = document_id or f"kid-{isin.value.lower()}"
        accumulators: list[_MutableSectionAccumulator] = []
        current_acc: _MutableSectionAccumulator | None = None
        detected_product_name: str | None = None

        with pdfplumber.open(pdf_path) as pdf:
            for page_idx, page in enumerate(pdf.pages, start=1):
                raw_text = page.extract_text() or ""
                raw_tables = page.extract_tables() or []

                page_tables: list[ParsedTable] = []
                for raw_tbl in raw_tables:
                    parsed_tbl = _rows_to_parsed_table(page_idx, raw_tbl)
                    if parsed_tbl is not None:
                        page_tables.append(parsed_tbl)

                for raw_line in raw_text.splitlines():
                    line = raw_line.strip()
                    if not line:
                        continue
                    if detected_product_name is None and len(line) > 3:
                        detected_product_name = line

                    matched_section_id = _match_priips_heading(line)
                    if matched_section_id is not None:
                        current_acc = _MutableSectionAccumulator(
                            section_id=matched_section_id,
                            heading=line,
                            page_number=page_idx,
                        )
                        accumulators.append(current_acc)
                    else:
                        if current_acc is None:
                            current_acc = _MutableSectionAccumulator(
                                section_id="overview",
                                heading="Resumen del Documento",
                                page_number=page_idx,
                            )
                            accumulators.append(current_acc)
                        current_acc.lines.append(line)

                if page_tables:
                    if current_acc is None:
                        current_acc = _MutableSectionAccumulator(
                            section_id="overview",
                            heading="Resumen del Documento",
                            page_number=page_idx,
                        )
                        accumulators.append(current_acc)
                    current_acc.tables.extend(page_tables)

        sections = tuple(acc.to_section() for acc in accumulators if acc.lines or acc.tables)
        if not sections:
            sections = (
                ParsedKidSection(
                    section_id="overview",
                    heading="Resumen del Documento",
                    page_number=1,
                    text=f"Documento KID para {isin.value}.",
                ),
            )

        return ParsedKidDocument(
            document_id=doc_id,
            isin=isin,
            product_name=detected_product_name or f"UCITS Vehicle {isin.value}",
            sections=sections,
        )
