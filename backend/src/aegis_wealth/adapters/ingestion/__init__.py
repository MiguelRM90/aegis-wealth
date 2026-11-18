"""PDF ingestion, manifest verification, and structure-aware chunking adapters."""

from aegis_wealth.adapters.ingestion.chunker import chunk_kid_document
from aegis_wealth.adapters.ingestion.manifest import (
    CorpusManifest,
    ManifestDocumentEntry,
    compute_file_sha256,
    load_corpus_manifest,
    verify_pdf_checksum,
)
from aegis_wealth.adapters.ingestion.pdfplumber_parser import (
    PdfplumberDocumentParserAdapter,
)

__all__ = [
    "CorpusManifest",
    "ManifestDocumentEntry",
    "PdfplumberDocumentParserAdapter",
    "chunk_kid_document",
    "compute_file_sha256",
    "load_corpus_manifest",
    "verify_pdf_checksum",
]
