"""Deterministic, offline in-memory fake adapters for all application ports.

Implements ADR-0004 and ADR-0006 (deterministic fakes in `tests/`, zero external
API calls in CI).
"""

from __future__ import annotations

import hashlib
import math
import re
from collections.abc import Sequence
from datetime import date
from pathlib import Path
from typing import cast

from pydantic import BaseModel

from aegis_wealth.application.ports import (
    DocumentChunk,
    NavDataPoint,
    ParsedKidDocument,
    ParsedKidSection,
    ParsedTable,
    ScoredChunk,
    StructuredLLMResponse,
    TokenUsage,
    ToolCallingLLMResponse,
    ToolCallRequest,
    ToolSpecification,
)
from aegis_wealth.domain.value_objects import Isin

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def _tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


def _cosine_similarity(vec_a: Sequence[float], vec_b: Sequence[float]) -> float:
    dot = sum(a * b for a, b in zip(vec_a, vec_b, strict=True))
    norm_a = math.sqrt(sum(a * a for a in vec_a))
    norm_b = math.sqrt(sum(b * b for b in vec_b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


class FakeLLMProviderAdapter:
    """In-memory deterministic fake implementing `LLMProviderPort`."""

    def __init__(self, model_name: str = "fake-gemini-2.5-flash") -> None:
        self._model_name = model_name
        self._structured_registry: dict[type[BaseModel], BaseModel] = {}
        self._tool_calls: tuple[ToolCallRequest, ...] = ()
        self._tool_text_response: str | None = "Deterministic fake tool response."

    def register_structured_response(self, response_instance: BaseModel) -> None:
        """Register a canned Pydantic model instance to return for its class type."""
        self._structured_registry[type(response_instance)] = response_instance

    def register_tool_response(
        self,
        tool_calls: Sequence[ToolCallRequest],
        text_response: str | None = None,
    ) -> None:
        """Register canned tool call requests for `generate_with_tools`."""
        self._tool_calls = tuple(tool_calls)
        self._tool_text_response = text_response

    def generate_structured[T: BaseModel](
        self,
        *,
        prompt: str,
        response_model: type[T],
        system_instruction: str | None = None,
    ) -> StructuredLLMResponse[T]:
        if not prompt.strip():
            raise ValueError("prompt cannot be empty.")
        if response_model not in self._structured_registry:
            raise LookupError(
                f"No canned structured response registered for {response_model.__name__}."
            )
        instance = cast(T, self._structured_registry[response_model])
        in_tokens = len(_tokenize(prompt)) + (
            len(_tokenize(system_instruction)) if system_instruction else 0
        )
        out_tokens = max(1, len(instance.model_dump_json()) // 4)
        usage = TokenUsage(
            input_tokens=in_tokens,
            output_tokens=out_tokens,
            total_tokens=in_tokens + out_tokens,
            model_name=self._model_name,
        )
        return StructuredLLMResponse(parsed=instance, usage=usage)

    def generate_with_tools(
        self,
        *,
        prompt: str,
        tools: Sequence[ToolSpecification],
        system_instruction: str | None = None,
    ) -> ToolCallingLLMResponse:
        if not prompt.strip():
            raise ValueError("prompt cannot be empty.")
        allowed_names = {tool.name for tool in tools}
        for call in self._tool_calls:
            if call.tool_name not in allowed_names:
                raise ValueError(
                    f"Registered tool call {call.tool_name!r} is not in provided tools."
                )
        in_tokens = len(_tokenize(prompt)) + len(tools) * 10
        out_tokens = max(1, len(self._tool_calls) * 8)
        usage = TokenUsage(
            input_tokens=in_tokens,
            output_tokens=out_tokens,
            total_tokens=in_tokens + out_tokens,
            model_name=self._model_name,
        )
        return ToolCallingLLMResponse(
            tool_calls=self._tool_calls,
            text_response=self._tool_text_response,
            usage=usage,
        )


class FakeEmbeddingAdapter:
    """Deterministic token-bucketed unit-norm embedding adapter implementing `EmbeddingPort`."""

    def __init__(self, dimension: int = 8) -> None:
        if dimension <= 0:
            raise ValueError("Embedding dimension must be strictly positive.")
        self._dimension = dimension

    @property
    def dimension(self) -> int:
        return self._dimension

    def embed_query(self, text: str) -> tuple[float, ...]:
        stripped = text.strip()
        if not stripped:
            raise ValueError("Cannot embed empty text.")

        buckets = [0.0] * self._dimension
        tokens = _tokenize(stripped)
        if not tokens:
            tokens = [stripped]

        for token in tokens:
            digest = hashlib.sha256(token.encode("utf-8")).digest()
            bucket_idx = digest[0] % self._dimension
            sign = 1.0 if (digest[1] % 2 == 0) else -0.5
            buckets[bucket_idx] += 1.0 + (digest[2] / 255.0) * 0.25 * sign

        norm = math.sqrt(sum(val * val for val in buckets))
        if norm == 0.0:
            buckets[0] = 1.0
            norm = 1.0
        return tuple(round(val / norm, 8) for val in buckets)

    def embed_documents(self, texts: Sequence[str]) -> list[tuple[float, ...]]:
        if not texts:
            return []
        return [self.embed_query(text) for text in texts]


class FakeDocumentParserAdapter:
    """Deterministic in-memory parser implementing `DocumentParserPort`."""

    def __init__(self) -> None:
        self._custom_documents: dict[str, ParsedKidDocument] = {}

    def register_document(self, document: ParsedKidDocument) -> None:
        """Register a custom parsed KID document for a specific ISIN."""
        self._custom_documents[document.isin.value] = document

    def parse_kid_pdf(
        self,
        *,
        pdf_path: Path,
        isin: Isin,
        document_id: str | None = None,
    ) -> ParsedKidDocument:
        if not pdf_path.exists():
            raise FileNotFoundError(f"KID PDF file not found: {pdf_path}")

        if isin.value in self._custom_documents:
            return self._custom_documents[isin.value]

        doc_id = document_id or f"kid-{isin.value.lower()}"
        cost_table = ParsedTable(
            page_number=2,
            headers=("Cost Category", "Annual Impact"),
            rows=(
                ("Ongoing charges (TER)", "0.07%"),
                ("Transaction costs", "0.01%"),
            ),
            markdown=(
                "| Cost Category | Annual Impact |\n"
                "| --- | --- |\n"
                "| Ongoing charges (TER) | 0.07% |"
            ),
        )
        sections = (
            ParsedKidSection(
                section_id="product",
                heading="¿Qué es este producto?",
                page_number=1,
                text=f"Fondo cotizado UCITS con ISIN {isin.value}.",
            ),
            ParsedKidSection(
                section_id="costs",
                heading="¿Cuáles son los costes?",
                page_number=2,
                text=f"Gastos corrientes anuales para {isin.value}.",
                tables=(cost_table,),
            ),
        )
        return ParsedKidDocument(
            document_id=doc_id,
            isin=isin,
            product_name=f"UCITS Vehicle {isin.value}",
            sections=sections,
        )


class InMemoryHybridKnowledgeStoreAdapter:
    """In-memory hybrid retrieval store implementing `HybridKnowledgeStorePort`."""

    def __init__(self, embedding_dimension: int = 8, rrf_k: int = 60) -> None:
        if embedding_dimension <= 0:
            raise ValueError("embedding_dimension must be strictly positive.")
        if rrf_k <= 0:
            raise ValueError("rrf_k must be strictly positive.")
        self._dimension = embedding_dimension
        self._rrf_k = rrf_k
        self._chunks: dict[str, DocumentChunk] = {}

    def upsert_chunks(self, chunks: Sequence[DocumentChunk]) -> None:
        for chunk in chunks:
            if len(chunk.embedding) != self._dimension:
                raise ValueError(
                    f"Chunk {chunk.chunk_id!r} embedding length {len(chunk.embedding)} "
                    f"does not match store dimension {self._dimension}."
                )
            self._chunks[chunk.chunk_id] = chunk

    def search_hybrid(
        self,
        *,
        query_text: str,
        query_embedding: Sequence[float],
        top_k: int = 5,
        isin_filter: Isin | None = None,
    ) -> list[ScoredChunk]:
        if not query_text.strip():
            raise ValueError("query_text cannot be empty.")
        if len(query_embedding) != self._dimension:
            raise ValueError(
                f"query_embedding length {len(query_embedding)} does not match "
                f"store dimension {self._dimension}."
            )
        if top_k <= 0:
            raise ValueError("top_k must be a positive integer.")

        candidates = [
            chunk
            for chunk in self._chunks.values()
            if isin_filter is None or chunk.metadata.isin == isin_filter
        ]
        if not candidates:
            return []

        query_tokens = set(_tokenize(query_text))
        lexical_scores: dict[str, float] = {}
        vector_scores: dict[str, float] = {}

        for chunk in candidates:
            chunk_tokens = _tokenize(chunk.content)
            if not query_tokens or not chunk_tokens:
                lexical_scores[chunk.chunk_id] = 0.0
            else:
                matches = sum(1 for tok in chunk_tokens if tok in query_tokens)
                lexical_scores[chunk.chunk_id] = matches / math.sqrt(len(chunk_tokens))

            vector_scores[chunk.chunk_id] = _cosine_similarity(query_embedding, chunk.embedding)

        bm25_order = sorted(
            candidates,
            key=lambda c: (lexical_scores[c.chunk_id], c.chunk_id),
            reverse=True,
        )
        vec_order = sorted(
            candidates,
            key=lambda c: (vector_scores[c.chunk_id], c.chunk_id),
            reverse=True,
        )

        bm25_ranks = {c.chunk_id: rank for rank, c in enumerate(bm25_order, start=1)}
        vec_ranks = {c.chunk_id: rank for rank, c in enumerate(vec_order, start=1)}

        scored: list[ScoredChunk] = []
        for chunk in candidates:
            cid = chunk.chunk_id
            b_rank = bm25_ranks[cid]
            v_rank = vec_ranks[cid]
            rrf = (1.0 / (self._rrf_k + b_rank)) + (1.0 / (self._rrf_k + v_rank))
            scored.append(
                ScoredChunk(
                    chunk=chunk,
                    bm25_score=round(lexical_scores[cid], 6),
                    vector_score=round(vector_scores[cid], 6),
                    rrf_score=round(rrf, 8),
                    bm25_rank=b_rank,
                    vector_rank=v_rank,
                )
            )

        scored.sort(
            key=lambda item: (item.rrf_score, item.vector_score, item.bm25_score), reverse=True
        )
        return scored[:top_k]


class InMemoryMarketDataAdapter:
    """Deterministic in-memory historical NAV store implementing `MarketDataPort`."""

    def __init__(self, initial_points: Sequence[NavDataPoint] = ()) -> None:
        self._series: dict[str, dict[date, NavDataPoint]] = {}
        if initial_points:
            self.add_data_points(initial_points)

    def add_data_points(self, points: Sequence[NavDataPoint]) -> None:
        """Add or update historical NAV observations sorted by valuation_date."""
        for point in points:
            by_date = self._series.setdefault(point.isin.value, {})
            by_date[point.valuation_date] = point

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
