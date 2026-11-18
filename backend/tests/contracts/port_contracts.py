"""Reusable contract test base classes that every port adapter must pass.

Each contract suite defines the behavioral invariants of one application port
(`LLMProviderPort`, `EmbeddingPort`, `DocumentParserPort`,
`HybridKnowledgeStorePort`, `MarketDataPort`). Concrete test classes provide an
`adapter` fixture (or factory method) and inherit all contract tests.
"""

from __future__ import annotations

import math
from datetime import date
from pathlib import Path

import pytest
from pydantic import BaseModel, ConfigDict

from aegis_wealth.application import (
    ChunkMetadata,
    DistributionPolicy,
    DocumentChunk,
    DocumentParserPort,
    EmbeddingPort,
    HybridKnowledgeStorePort,
    LLMProviderPort,
    MarketDataPort,
    NavDataPoint,
    ToolCallRequest,
    ToolSpecification,
)
from aegis_wealth.domain import Isin


class SampleExtractionSchema(BaseModel):
    """Sample Pydantic schema used to verify `LLMProviderPort.generate_structured`."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    isin: str
    ter_percent: str


class LLMProviderPortContractSuite:
    """Reusable contract test suite for any `LLMProviderPort` implementation."""

    def make_configured_llm_adapter(self) -> LLMProviderPort:
        """Return an `LLMProviderPort` configured for `SampleExtractionSchema`."""
        raise NotImplementedError

    def test_contract_runtime_protocol_conformance(self) -> None:
        adapter = self.make_configured_llm_adapter()
        assert isinstance(adapter, LLMProviderPort)

    def test_contract_generate_structured_returns_validated_model_and_telemetry(self) -> None:
        adapter = self.make_configured_llm_adapter()
        result = adapter.generate_structured(
            prompt="Extract the ISIN and TER for iShares Core S&P 500 UCITS ETF.",
            response_model=SampleExtractionSchema,
            system_instruction="Extract exact regulatory fields.",
        )
        assert isinstance(result.parsed, SampleExtractionSchema)
        assert result.parsed.isin == "IE00B5BMR087"
        assert result.usage.input_tokens > 0
        assert result.usage.output_tokens > 0
        assert result.usage.total_tokens == result.usage.input_tokens + result.usage.output_tokens
        assert len(result.usage.model_name) > 0

    def test_contract_generate_with_tools_returns_valid_tool_calls(self) -> None:
        adapter = self.make_configured_llm_adapter()
        tools = [
            ToolSpecification(
                name="inspect_isin",
                description="Validate an ISIN code via Luhn mod-10.",
                parameters_json_schema={
                    "type": "object",
                    "properties": {"raw_code": {"type": "string"}},
                },
            )
        ]
        response = adapter.generate_with_tools(
            prompt="Check if IE00B5BMR087 is a valid ISIN.",
            tools=tools,
        )
        assert len(response.tool_calls) >= 1
        assert response.tool_calls[0].tool_name == "inspect_isin"
        assert (
            response.usage.total_tokens
            == response.usage.input_tokens + response.usage.output_tokens
        )

    def test_contract_rejects_empty_prompt(self) -> None:
        adapter = self.make_configured_llm_adapter()
        with pytest.raises(ValueError, match="prompt cannot be empty"):
            adapter.generate_structured(prompt="   ", response_model=SampleExtractionSchema)


class EmbeddingPortContractSuite:
    """Reusable contract test suite for any `EmbeddingPort` implementation."""

    def make_embedding_adapter(self) -> EmbeddingPort:
        """Return an `EmbeddingPort` instance under test."""
        raise NotImplementedError

    def test_contract_runtime_protocol_conformance(self) -> None:
        adapter = self.make_embedding_adapter()
        assert isinstance(adapter, EmbeddingPort)
        assert adapter.dimension > 0

    def test_contract_embed_query_is_deterministic_and_matches_dimension(self) -> None:
        adapter = self.make_embedding_adapter()
        vec_a = adapter.embed_query("Gastos corrientes TER 0.07% S&P 500")
        vec_b = adapter.embed_query("Gastos corrientes TER 0.07% S&P 500")
        assert len(vec_a) == adapter.dimension
        assert vec_a == vec_b
        norm = math.sqrt(sum(x * x for x in vec_a))
        assert math.isclose(norm, 1.0, rel_tol=1e-4)

    def test_contract_embed_documents_preserves_batch_order(self) -> None:
        adapter = self.make_embedding_adapter()
        texts = ["Amundi S&P 500 Swap", "iShares Core MSCI World"]
        batch = adapter.embed_documents(texts)
        assert len(batch) == 2
        assert batch[0] == adapter.embed_query(texts[0])
        assert batch[1] == adapter.embed_query(texts[1])
        assert adapter.embed_documents([]) == []

    def test_contract_rejects_empty_query_text(self) -> None:
        adapter = self.make_embedding_adapter()
        with pytest.raises(ValueError, match="Cannot embed empty text"):
            adapter.embed_query("   ")


class DocumentParserPortContractSuite:
    """Reusable contract test suite for any `DocumentParserPort` implementation."""

    def make_document_parser_and_sample_pdf(
        self, tmp_path: Path
    ) -> tuple[DocumentParserPort, Path]:
        """Return a `(DocumentParserPort, sample_pdf_path)` pair under test."""
        raise NotImplementedError

    def test_contract_runtime_protocol_conformance(self, tmp_path: Path) -> None:
        parser, _ = self.make_document_parser_and_sample_pdf(tmp_path)
        assert isinstance(parser, DocumentParserPort)

    def test_contract_parse_kid_pdf_extracts_sections_and_tables(self, tmp_path: Path) -> None:
        parser, pdf_path = self.make_document_parser_and_sample_pdf(tmp_path)
        isin = Isin(value="IE00B5BMR087")
        doc = parser.parse_kid_pdf(pdf_path=pdf_path, isin=isin)

        assert doc.isin == isin
        assert len(doc.document_id) > 0
        assert len(doc.product_name) > 0
        assert len(doc.sections) >= 1
        assert any(len(sec.text) > 0 for sec in doc.sections)
        assert any(len(sec.tables) > 0 for sec in doc.sections)

    def test_contract_parse_kid_pdf_raises_file_not_found(self, tmp_path: Path) -> None:
        parser, _ = self.make_document_parser_and_sample_pdf(tmp_path)
        missing_path = tmp_path / "non_existent_kid.pdf"
        with pytest.raises(FileNotFoundError):
            parser.parse_kid_pdf(pdf_path=missing_path, isin=Isin(value="IE00B5BMR087"))


class HybridKnowledgeStorePortContractSuite:
    """Reusable contract test suite for any `HybridKnowledgeStorePort` implementation."""

    def make_knowledge_store_and_embedder(
        self,
    ) -> tuple[HybridKnowledgeStorePort, EmbeddingPort]:
        """Return an empty `(HybridKnowledgeStorePort, EmbeddingPort)` pair."""
        raise NotImplementedError

    def _sample_chunks(self, embedder: EmbeddingPort) -> list[DocumentChunk]:
        text_sp500 = (
            "iShares Core S&P 500 UCITS ETF IE00B5BMR087 gastos corrientes TER 0.07% acumulacion"
        )
        text_world = (
            "Vanguard Global Stock Index Fund IE00B03HD191 fondo indexado traspasable TER 0.18%"
        )
        text_bonds = "Vanguard Euro Government Bond Index Fund IE00B18GC888 renta fija soberana"

        vecs = embedder.embed_documents([text_sp500, text_world, text_bonds])
        return [
            DocumentChunk(
                chunk_id="chunk-sp500-costs",
                content=text_sp500,
                metadata=ChunkMetadata(
                    isin=Isin(value="IE00B5BMR087"),
                    document_id="kid-ie00b5bmr087",
                    section_id="costs",
                    section_heading="¿Cuáles son los costes?",
                    page_number=2,
                    distribution_policy=DistributionPolicy.ACC,
                ),
                embedding=vecs[0],
            ),
            DocumentChunk(
                chunk_id="chunk-world-overview",
                content=text_world,
                metadata=ChunkMetadata(
                    isin=Isin(value="IE00B03HD191"),
                    document_id="kid-ie00b03hd191",
                    section_id="product",
                    section_heading="¿Qué es este producto?",
                    page_number=1,
                    distribution_policy=DistributionPolicy.ACC,
                ),
                embedding=vecs[1],
            ),
            DocumentChunk(
                chunk_id="chunk-bonds-overview",
                content=text_bonds,
                metadata=ChunkMetadata(
                    isin=Isin(value="IE00B18GC888"),
                    document_id="kid-ie00b18gc888",
                    section_id="product",
                    section_heading="¿Qué es este producto?",
                    page_number=1,
                    distribution_policy=DistributionPolicy.ACC,
                ),
                embedding=vecs[2],
            ),
        ]

    def test_contract_runtime_protocol_conformance(self) -> None:
        store, _ = self.make_knowledge_store_and_embedder()
        assert isinstance(store, HybridKnowledgeStorePort)

    def test_contract_upsert_is_idempotent_and_search_ranks_relevant_chunk_first(self) -> None:
        store, embedder = self.make_knowledge_store_and_embedder()
        chunks = self._sample_chunks(embedder)
        store.upsert_chunks(chunks)
        # Re-upserting the same chunk_ids must overwrite cleanly without duplicates
        store.upsert_chunks(chunks)

        query = "IE00B5BMR087 gastos corrientes TER 0.07% S&P 500"
        q_vec = embedder.embed_query(query)
        results = store.search_hybrid(query_text=query, query_embedding=q_vec, top_k=2)

        assert len(results) == 2
        assert results[0].chunk.chunk_id == "chunk-sp500-costs"
        assert results[0].rrf_score >= results[1].rrf_score
        assert results[0].bm25_rank is not None
        assert results[0].bm25_rank >= 1
        assert results[0].vector_rank is not None
        assert results[0].vector_rank >= 1

    def test_contract_search_hybrid_respects_isin_filter(self) -> None:
        store, embedder = self.make_knowledge_store_and_embedder()
        store.upsert_chunks(self._sample_chunks(embedder))

        target_isin = Isin(value="IE00B03HD191")
        query = "gastos corrientes TER"
        results = store.search_hybrid(
            query_text=query,
            query_embedding=embedder.embed_query(query),
            top_k=5,
            isin_filter=target_isin,
        )
        assert len(results) == 1
        assert results[0].chunk.metadata.isin == target_isin

    def test_contract_validates_dimension_and_query_arguments(self) -> None:
        store, embedder = self.make_knowledge_store_and_embedder()
        bad_vec = (0.5,) * (embedder.dimension + 1)

        with pytest.raises(ValueError, match="dimension"):
            store.search_hybrid(query_text="test", query_embedding=bad_vec)

        with pytest.raises(ValueError, match="query_text cannot be empty"):
            store.search_hybrid(
                query_text="   ",
                query_embedding=embedder.embed_query("valid"),
            )

        with pytest.raises(ValueError, match="top_k must be a positive integer"):
            store.search_hybrid(
                query_text="valid",
                query_embedding=embedder.embed_query("valid"),
                top_k=0,
            )


class MarketDataPortContractSuite:
    """Reusable contract test suite for any `MarketDataPort` implementation."""

    def make_populated_market_data_adapter(self) -> MarketDataPort:
        """Return a `MarketDataPort` populated with at least 3 dates for `IE00B5BMR087`."""
        raise NotImplementedError

    def test_contract_runtime_protocol_conformance(self) -> None:
        adapter = self.make_populated_market_data_adapter()
        assert isinstance(adapter, MarketDataPort)

    def test_contract_get_nav_series_chronological_order_and_date_filtering(self) -> None:
        adapter = self.make_populated_market_data_adapter()
        isin = Isin(value="IE00B5BMR087")

        full_series = adapter.get_nav_series(isin)
        assert len(full_series) >= 3
        dates = [pt.valuation_date for pt in full_series]
        assert dates == sorted(dates)

        filtered = adapter.get_nav_series(
            isin,
            start_date=dates[1],
            end_date=dates[1],
        )
        assert len(filtered) == 1
        assert filtered[0].valuation_date == dates[1]

        latest = adapter.get_latest_nav(isin)
        assert latest == full_series[-1]

    def test_contract_market_data_error_handling(self) -> None:
        adapter = self.make_populated_market_data_adapter()
        isin = Isin(value="IE00B5BMR087")
        unknown_isin = Isin(value="LU0659580079")

        with pytest.raises(ValueError, match="start_date cannot be after end_date"):
            adapter.get_nav_series(
                isin,
                start_date=date(2025, 6, 1),
                end_date=date(2025, 1, 1),
            )

        with pytest.raises(KeyError):
            adapter.get_nav_series(unknown_isin)


__all__ = [
    "DocumentParserPortContractSuite",
    "EmbeddingPortContractSuite",
    "HybridKnowledgeStorePortContractSuite",
    "LLMProviderPortContractSuite",
    "MarketDataPortContractSuite",
    "NavDataPoint",
    "SampleExtractionSchema",
    "ToolCallRequest",
]
