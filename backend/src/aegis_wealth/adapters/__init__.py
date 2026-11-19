"""Infrastructure adapters implementing application ports and outbound MCP server."""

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
from aegis_wealth.adapters.mcp_server import (
    JSONRPC_VERSION,
    MCP_PROTOCOL_VERSION,
    JsonRpcErrorCode,
    McpCallToolResult,
    McpServerAdapter,
    McpTextContent,
    McpToolDescriptor,
)

__all__ = [
    "JSONRPC_VERSION",
    "MCP_PROTOCOL_VERSION",
    "CorpusManifest",
    "CsvMarketDataAdapter",
    "FakeDocumentParserAdapter",
    "FakeEmbeddingAdapter",
    "FakeLLMProviderAdapter",
    "InMemoryHybridKnowledgeStoreAdapter",
    "InMemoryMarketDataAdapter",
    "JsonRpcErrorCode",
    "ManifestDocumentEntry",
    "McpCallToolResult",
    "McpServerAdapter",
    "McpTextContent",
    "McpToolDescriptor",
    "PdfplumberDocumentParserAdapter",
    "SqliteHybridKnowledgeStoreAdapter",
    "chunk_kid_document",
    "compute_file_sha256",
    "load_corpus_manifest",
    "verify_pdf_checksum",
]
