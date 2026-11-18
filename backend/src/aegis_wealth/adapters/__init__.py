"""Infrastructure adapters implementing application ports."""

from aegis_wealth.adapters.fakes import (
    FakeDocumentParserAdapter,
    FakeEmbeddingAdapter,
    FakeLLMProviderAdapter,
    InMemoryHybridKnowledgeStoreAdapter,
    InMemoryMarketDataAdapter,
)
from aegis_wealth.adapters.ingestion import (
    CorpusManifest,
    ManifestDocumentEntry,
    PdfplumberDocumentParserAdapter,
    chunk_kid_document,
    compute_file_sha256,
    load_corpus_manifest,
    verify_pdf_checksum,
)
from aegis_wealth.adapters.knowledge_store import SqliteHybridKnowledgeStoreAdapter
from aegis_wealth.adapters.market_data import CsvMarketDataAdapter

__all__ = [
    "CorpusManifest",
    "CsvMarketDataAdapter",
    "FakeDocumentParserAdapter",
    "FakeEmbeddingAdapter",
    "FakeLLMProviderAdapter",
    "InMemoryHybridKnowledgeStoreAdapter",
    "InMemoryMarketDataAdapter",
    "ManifestDocumentEntry",
    "PdfplumberDocumentParserAdapter",
    "SqliteHybridKnowledgeStoreAdapter",
    "chunk_kid_document",
    "compute_file_sha256",
    "load_corpus_manifest",
    "verify_pdf_checksum",
]
