"""Concrete contract tests running the 5 port contract suites against deterministic fakes."""

from __future__ import annotations

from datetime import date
from pathlib import Path

import pytest
from pydantic import ValidationError

from aegis_wealth.adapters import (
    FakeDocumentParserAdapter,
    FakeEmbeddingAdapter,
    FakeLLMProviderAdapter,
    InMemoryHybridKnowledgeStoreAdapter,
    InMemoryMarketDataAdapter,
)
from aegis_wealth.application import (
    ChunkMetadata,
    DocumentChunk,
    DocumentParserPort,
    EmbeddingPort,
    HybridKnowledgeStorePort,
    LLMProviderPort,
    MarketDataPort,
    NavDataPoint,
    TokenUsage,
    ToolCallRequest,
)
from aegis_wealth.domain import Isin, Money
from tests.contracts.port_contracts import (
    DocumentParserPortContractSuite,
    EmbeddingPortContractSuite,
    HybridKnowledgeStorePortContractSuite,
    LLMProviderPortContractSuite,
    MarketDataPortContractSuite,
    SampleExtractionSchema,
)


class TestFakeLLMProviderContract(LLMProviderPortContractSuite):
    """Verify `FakeLLMProviderAdapter` against `LLMProviderPortContractSuite`."""

    def make_configured_llm_adapter(self) -> LLMProviderPort:
        adapter = FakeLLMProviderAdapter()
        adapter.register_structured_response(
            SampleExtractionSchema(isin="IE00B5BMR087", ter_percent="0.07")
        )
        adapter.register_tool_response(
            tool_calls=[
                ToolCallRequest(
                    tool_name="inspect_isin",
                    arguments={"raw_code": "IE00B5BMR087"},
                )
            ]
        )
        return adapter


class TestFakeEmbeddingContract(EmbeddingPortContractSuite):
    """Verify `FakeEmbeddingAdapter` against `EmbeddingPortContractSuite`."""

    def make_embedding_adapter(self) -> EmbeddingPort:
        return FakeEmbeddingAdapter(dimension=8)


class TestFakeDocumentParserContract(DocumentParserPortContractSuite):
    """Verify `FakeDocumentParserAdapter` against `DocumentParserPortContractSuite`."""

    def make_document_parser_and_sample_pdf(
        self, tmp_path: Path
    ) -> tuple[DocumentParserPort, Path]:
        pdf_path = tmp_path / "IE00B5BMR087.pdf"
        pdf_path.write_bytes(b"%PDF-1.4 deterministic fake KID content")
        return FakeDocumentParserAdapter(), pdf_path


class TestInMemoryHybridKnowledgeStoreContract(HybridKnowledgeStorePortContractSuite):
    """Verify `InMemoryHybridKnowledgeStoreAdapter` against the store contract suite."""

    def make_knowledge_store_and_embedder(
        self,
    ) -> tuple[HybridKnowledgeStorePort, EmbeddingPort]:
        embedder = FakeEmbeddingAdapter(dimension=8)
        store = InMemoryHybridKnowledgeStoreAdapter(embedding_dimension=8)
        return store, embedder


class TestInMemoryMarketDataContract(MarketDataPortContractSuite):
    """Verify `InMemoryMarketDataAdapter` against `MarketDataPortContractSuite`."""

    def make_populated_market_data_adapter(self) -> MarketDataPort:
        isin = Isin(value="IE00B5BMR087")
        points = (
            NavDataPoint(
                isin=isin,
                valuation_date=date(2025, 3, 1),
                nav=Money(amount="510.25"),
            ),
            NavDataPoint(
                isin=isin,
                valuation_date=date(2025, 1, 1),
                nav=Money(amount="495.10"),
            ),
            NavDataPoint(
                isin=isin,
                valuation_date=date(2025, 2, 1),
                nav=Money(amount="502.40"),
            ),
        )
        return InMemoryMarketDataAdapter(initial_points=points)


def test_port_dto_validators_reject_invalid_states() -> None:
    with pytest.raises(ValidationError, match="Token counts cannot be negative"):
        TokenUsage(
            input_tokens=-1,
            output_tokens=10,
            total_tokens=9,
            model_name="gemini-2.5-flash",
        )

    with pytest.raises(ValidationError, match="total_tokens must equal"):
        TokenUsage(
            input_tokens=5,
            output_tokens=5,
            total_tokens=99,
            model_name="gemini-2.5-flash",
        )

    with pytest.raises(ValidationError, match="model_name cannot be empty"):
        TokenUsage(
            input_tokens=5,
            output_tokens=5,
            total_tokens=10,
            model_name="   ",
        )

    meta = ChunkMetadata(
        isin=Isin(value="IE00B5BMR087"),
        document_id="doc-1",
        section_id="sec-1",
        section_heading="Heading",
        page_number=1,
    )
    with pytest.raises(ValidationError, match="chunk_id cannot be empty"):
        DocumentChunk(chunk_id=" ", content="valid", metadata=meta, embedding=(0.1, 0.2))

    with pytest.raises(ValidationError, match="content cannot be empty"):
        DocumentChunk(chunk_id="c1", content="   ", metadata=meta, embedding=(0.1, 0.2))

    with pytest.raises(ValidationError, match="embedding vector cannot be empty"):
        DocumentChunk(chunk_id="c1", content="valid", metadata=meta, embedding=())

    with pytest.raises(ValidationError, match="NAV price must be strictly positive"):
        NavDataPoint(
            isin=Isin(value="IE00B5BMR087"),
            valuation_date=date(2025, 1, 1),
            nav=Money(amount="0.00"),
        )
