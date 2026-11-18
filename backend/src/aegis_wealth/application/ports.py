"""Application layer ports (`typing.Protocol`) and boundary DTOs.

Implements ADR-0004 (Ports owned by the application layer), ADR-0005 (Pydantic v2
frozen contracts), ADR-0006 (LLM & Embedding ports), ADR-0007 (Document parser
port), and ADR-0012 (Market data port).
"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import date
from enum import StrEnum
from pathlib import Path
from typing import Protocol, Self, runtime_checkable

from pydantic import BaseModel, ConfigDict, model_validator

from aegis_wealth.domain.value_objects import Currency, Isin, Money


class DistributionPolicy(StrEnum):
    """Dividend distribution policy of a UCITS ETF or index fund."""

    ACC = "ACC"
    DIST = "DIST"


class ReplicationMethod(StrEnum):
    """Index replication method of a UCITS vehicle."""

    PHYSICAL = "PHYSICAL"
    SYNTHETIC = "SYNTHETIC"


class TokenUsage(BaseModel):
    """Telemetry record for LLM or embedding token consumption."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    input_tokens: int
    output_tokens: int
    total_tokens: int
    model_name: str

    @model_validator(mode="after")
    def _validate_tokens(self) -> Self:
        if self.input_tokens < 0 or self.output_tokens < 0:
            raise ValueError("Token counts cannot be negative.")
        if self.total_tokens != self.input_tokens + self.output_tokens:
            raise ValueError("total_tokens must equal input_tokens + output_tokens.")
        if not self.model_name.strip():
            raise ValueError("model_name cannot be empty.")
        return self


class StructuredLLMResponse[T: BaseModel](BaseModel):
    """Generic container pairing a validated Pydantic output with token telemetry."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    parsed: T
    usage: TokenUsage


class ToolSpecification(BaseModel):
    """Metadata and JSON Schema describing an executable deterministic tool."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str
    description: str
    parameters_json_schema: dict[str, object]


class ToolCallRequest(BaseModel):
    """Structured tool invocation requested by an LLM."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    tool_name: str
    arguments: dict[str, object]


class ToolCallingLLMResponse(BaseModel):
    """LLM response containing zero or more requested tool calls and token telemetry."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    tool_calls: tuple[ToolCallRequest, ...] = ()
    text_response: str | None = None
    usage: TokenUsage


@runtime_checkable
class LLMProviderPort(Protocol):
    """Port for structured LLM generation and deterministic tool calling (ADR-0006)."""

    def generate_structured[T: BaseModel](
        self,
        *,
        prompt: str,
        response_model: type[T],
        system_instruction: str | None = None,
    ) -> StructuredLLMResponse[T]:
        """Generate an output constrained to the Pydantic `response_model` schema."""
        ...

    def generate_with_tools(
        self,
        *,
        prompt: str,
        tools: Sequence[ToolSpecification],
        system_instruction: str | None = None,
    ) -> ToolCallingLLMResponse:
        """Select and parameterize zero or more tools from `tools` for `prompt`."""
        ...


@runtime_checkable
class EmbeddingPort(Protocol):
    """Port for converting text queries and document chunks into dense vectors (ADR-0006)."""

    @property
    def dimension(self) -> int:
        """Return the fixed dimensionality of the embedding vector space."""
        ...

    def embed_query(self, text: str) -> tuple[float, ...]:
        """Embed a single search query into a vector of length `self.dimension`."""
        ...

    def embed_documents(self, texts: Sequence[str]) -> list[tuple[float, ...]]:
        """Embed a batch of document texts into vectors of length `self.dimension`."""
        ...


class ParsedTable(BaseModel):
    """Structured representation of a table extracted from a regulatory KID PDF."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    page_number: int
    headers: tuple[str, ...]
    rows: tuple[tuple[str, ...], ...]
    markdown: str


class ParsedKidSection(BaseModel):
    """Hierarchical section extracted from a PRIIPs KID PDF document."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    section_id: str
    heading: str
    page_number: int
    text: str
    tables: tuple[ParsedTable, ...] = ()


class ParsedKidDocument(BaseModel):
    """Complete structured output of parsing a regulatory PRIIPs KID PDF."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    document_id: str
    isin: Isin
    product_name: str
    sections: tuple[ParsedKidSection, ...]


@runtime_checkable
class DocumentParserPort(Protocol):
    """Port for parsing PRIIPs KID PDFs into structured sections and tables (ADR-0007)."""

    def parse_kid_pdf(
        self,
        *,
        pdf_path: Path,
        isin: Isin,
        document_id: str | None = None,
    ) -> ParsedKidDocument:
        """Parse the PDF at `pdf_path` preserving section hierarchy and tables."""
        ...


class ChunkMetadata(BaseModel):
    """Regulatory and structural metadata attached to every indexed KID chunk."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    isin: Isin
    document_id: str
    section_id: str
    section_heading: str
    page_number: int
    currency: Currency = Currency.EUR
    distribution_policy: DistributionPolicy | None = None


class DocumentChunk(BaseModel):
    """Indexed unit of knowledge combining text, regulatory metadata, and embedding."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    chunk_id: str
    content: str
    metadata: ChunkMetadata
    embedding: tuple[float, ...]

    @model_validator(mode="after")
    def _validate_non_empty(self) -> Self:
        if not self.chunk_id.strip():
            raise ValueError("chunk_id cannot be empty.")
        if not self.content.strip():
            raise ValueError("content cannot be empty.")
        if not self.embedding:
            raise ValueError("embedding vector cannot be empty.")
        return self


class ScoredChunk(BaseModel):
    """Retrieved chunk annotated with white-box lexical, vector, and RRF fusion scores."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    chunk: DocumentChunk
    bm25_score: float
    vector_score: float
    rrf_score: float
    bm25_rank: int | None = None
    vector_rank: int | None = None


@runtime_checkable
class HybridKnowledgeStorePort(Protocol):
    """Port for indexing and retrieving chunks via BM25 + Vector + RRF fusion (ADR-0004)."""

    def upsert_chunks(self, chunks: Sequence[DocumentChunk]) -> None:
        """Insert or update `chunks` idempotently by `chunk_id`."""
        ...

    def search_hybrid(
        self,
        *,
        query_text: str,
        query_embedding: Sequence[float],
        top_k: int = 5,
        isin_filter: Isin | None = None,
    ) -> list[ScoredChunk]:
        """Execute hybrid retrieval (lexical + dense + RRF) and return up to `top_k` chunks."""
        ...


class NavDataPoint(BaseModel):
    """Historical Net Asset Value (NAV) observation for an investment vehicle."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    isin: Isin
    valuation_date: date
    nav: Money

    @model_validator(mode="after")
    def _validate_positive_nav(self) -> Self:
        if self.nav.amount <= 0:
            raise ValueError("NAV price must be strictly positive.")
        return self


@runtime_checkable
class MarketDataPort(Protocol):
    """Port for querying historical and latest Net Asset Values (ADR-0012)."""

    def get_nav_series(
        self,
        isin: Isin,
        *,
        start_date: date | None = None,
        end_date: date | None = None,
    ) -> tuple[NavDataPoint, ...]:
        """Return chronological NAV observations for `isin` within `[start_date, end_date]`."""
        ...

    def get_latest_nav(self, isin: Isin) -> NavDataPoint:
        """Return the most recent NAV observation available for `isin`."""
        ...
