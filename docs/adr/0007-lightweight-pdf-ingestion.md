# 0007. Lightweight PDF ingestion with pdfplumber

- **Status**: Accepted
- **Date**: 2026-11-11

## Context

KIDs are short (about 3 pages), standardized PDFs with fee and performance-scenario tables. Candidates:

- **Docling** (MIT): excellent layout analysis but requires PyTorch and multi-GB models; slow and memory-hungry on an 8 GB machine without GPU.
- **PyMuPDF4LLM**: good quality but AGPL-licensed, incompatible with a permissively licensed repository.
- **LLM-based parsing**: non-deterministic and consumes quota.
- **pdfplumber** (MIT): lightweight, deterministic, good table extraction.

## Decision

Use `pdfplumber` behind a `DocumentParserPort`. Docling remains a possible future adapter.

## Consequences

- Fast, reproducible ingestion on modest hardware.
- More manual work to reconstruct section hierarchy; mitigated by the standardized KID structure mandated by PRIIPs.
