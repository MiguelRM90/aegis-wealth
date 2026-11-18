"""Contract and integration tests for `SqliteHybridKnowledgeStoreAdapter`."""

from __future__ import annotations

from pathlib import Path

import pytest

from aegis_wealth.adapters import (
    FakeEmbeddingAdapter,
    PdfplumberDocumentParserAdapter,
    SqliteHybridKnowledgeStoreAdapter,
    chunk_kid_document,
)
from aegis_wealth.application import (
    ChunkMetadata,
    DistributionPolicy,
    DocumentChunk,
    EmbeddingPort,
    HybridKnowledgeStorePort,
)
from aegis_wealth.domain import Currency, Isin
from tests.adapters.test_ingestion_and_market_data import write_synthetic_priips_kid_pdf
from tests.contracts.port_contracts import HybridKnowledgeStorePortContractSuite


class TestSqliteHybridKnowledgeStoreContract(HybridKnowledgeStorePortContractSuite):
    """Verify `SqliteHybridKnowledgeStoreAdapter` against the store contract suite."""

    def make_knowledge_store_and_embedder(
        self,
    ) -> tuple[HybridKnowledgeStorePort, EmbeddingPort]:
        embedder = FakeEmbeddingAdapter(dimension=8)
        store = SqliteHybridKnowledgeStoreAdapter(db_path=":memory:", embedding_dimension=8)
        return store, embedder


def test_sqlite_hybrid_store_disambiguates_vwce_vs_vwrl_twins_via_rrf() -> None:
    store = SqliteHybridKnowledgeStoreAdapter(db_path=":memory:", embedding_dimension=4)
    # Give both twins identical dense embeddings to simulate semantic collision
    shared_vec = (0.5, 0.5, 0.5, 0.5)

    vwce_chunk = DocumentChunk(
        chunk_id="vwce-overview",
        content="[ISIN: IE00BK5BQT80 | Producto: Vanguard FTSE All-World Acc] TER 0.22%",
        metadata=ChunkMetadata(
            isin=Isin(value="IE00BK5BQT80"),
            document_id="kid-vwce",
            section_id="product",
            section_heading="¿Qué es este producto?",
            page_number=1,
            distribution_policy=DistributionPolicy.ACC,
        ),
        embedding=shared_vec,
    )
    vwrl_chunk = DocumentChunk(
        chunk_id="vwrl-overview",
        content="[ISIN: IE00B3RBWM25 | Producto: Vanguard FTSE All-World Dist] TER 0.22%",
        metadata=ChunkMetadata(
            isin=Isin(value="IE00B3RBWM25"),
            document_id="kid-vwrl",
            section_id="product",
            section_heading="¿Qué es este producto?",
            page_number=1,
            distribution_policy=DistributionPolicy.DIST,
        ),
        embedding=shared_vec,
    )

    store.upsert_chunks([vwce_chunk, vwrl_chunk])

    # Query mentions IE00B3RBWM25: FTS5 BM25 ranks vwrl #1 even though vector scores are tied
    results = store.search_hybrid(
        query_text="Vanguard FTSE All-World IE00B3RBWM25",
        query_embedding=shared_vec,
        top_k=2,
    )
    assert len(results) == 2
    assert results[0].chunk.chunk_id == "vwrl-overview"
    assert results[0].bm25_rank == 1
    assert results[0].rrf_score > results[1].rrf_score
    store.close()


def test_sqlite_hybrid_store_semantic_fallback_when_no_lexical_match(tmp_path: Path) -> None:
    db_file = tmp_path / "knowledge.db"
    store = SqliteHybridKnowledgeStoreAdapter(db_path=db_file, embedding_dimension=4)

    # Empty store search returns empty list
    assert store.search_hybrid(query_text="anything", query_embedding=(1.0, 0.0, 0.0, 0.0)) == []

    chunk = DocumentChunk(
        chunk_id="c-1",
        content="Comisiones de gestion y custodia anuales.",
        metadata=ChunkMetadata(
            isin=Isin(value="IE00B5BMR087"),
            document_id="kid-1",
            section_id="costs",
            section_heading="Costes",
            page_number=2,
        ),
        embedding=(1.0, 0.0, 0.0, 0.0),
    )
    store.upsert_chunks([chunk])

    # Query has zero overlapping words with chunk.content, so FTS5 returns 0 matches
    results = store.search_hybrid(
        query_text="xyznonexistentword",
        query_embedding=(1.0, 0.0, 0.0, 0.0),
        top_k=3,
    )
    assert len(results) == 1
    assert results[0].bm25_rank is None
    assert results[0].bm25_score == 0.0
    assert results[0].vector_rank == 1
    assert results[0].vector_score == pytest.approx(1.0)
    assert results[0].rrf_score == pytest.approx(1.0 / 61.0)
    store.close()


def test_end_to_end_pdf_to_sqlite_hybrid_retrieval(tmp_path: Path) -> None:
    pdf_path = tmp_path / "IE00B5BMR087.pdf"
    write_synthetic_priips_kid_pdf(pdf_path)

    parser = PdfplumberDocumentParserAdapter()
    embedder = FakeEmbeddingAdapter(dimension=8)
    store = SqliteHybridKnowledgeStoreAdapter(db_path=":memory:", embedding_dimension=8)

    doc = parser.parse_kid_pdf(pdf_path=pdf_path, isin=Isin(value="IE00B5BMR087"))
    chunks = chunk_kid_document(
        document=doc,
        embedding_port=embedder,
        currency=Currency.USD,
        distribution_policy=DistributionPolicy.ACC,
    )
    store.upsert_chunks(chunks)

    query = "Ongoing charges TER 0.07% Cuales son los costes"
    hits = store.search_hybrid(
        query_text=query,
        query_embedding=embedder.embed_query(query),
        top_k=2,
    )
    assert len(hits) >= 1
    assert hits[0].chunk.metadata.section_id == "costs"
    assert "0.07%" in hits[0].chunk.content
    store.close()


def test_sqlite_hybrid_store_validation_errors() -> None:
    with pytest.raises(ValueError, match="embedding_dimension must be strictly positive"):
        SqliteHybridKnowledgeStoreAdapter(embedding_dimension=0)

    with pytest.raises(ValueError, match="rrf_k must be strictly positive"):
        SqliteHybridKnowledgeStoreAdapter(embedding_dimension=4, rrf_k=0)

    store = SqliteHybridKnowledgeStoreAdapter(embedding_dimension=4)
    store.upsert_chunks([])

    bad_chunk = DocumentChunk(
        chunk_id="bad-dim",
        content="Texto de prueba",
        metadata=ChunkMetadata(
            isin=Isin(value="IE00B5BMR087"),
            document_id="doc-1",
            section_id="sec-1",
            section_heading="Heading",
            page_number=1,
        ),
        embedding=(0.5, 0.5),
    )
    with pytest.raises(ValueError, match="does not match store dimension"):
        store.upsert_chunks([bad_chunk])
    store.close()
