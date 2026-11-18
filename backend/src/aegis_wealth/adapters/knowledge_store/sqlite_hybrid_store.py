"""SQLite hybrid knowledge store (`FTS5` BM25 + `sqlite-vec` cosine + RRF).

Implements `HybridKnowledgeStorePort` per ADR-0004.
"""

from __future__ import annotations

import json
import re
import sqlite3
from collections.abc import Sequence
from pathlib import Path

import sqlite_vec
from sqlite_vec import serialize_float32

from aegis_wealth.application.ports import (
    ChunkMetadata,
    DocumentChunk,
    ScoredChunk,
)
from aegis_wealth.domain.value_objects import Isin

_FTS_TOKEN_RE = re.compile(r"[0-9a-zA-ZáéíóúüñÁÉÍÓÚÜÑ]+")


def _build_fts5_or_query(raw_query: str) -> str | None:
    tokens = _FTS_TOKEN_RE.findall(raw_query.lower())
    if not tokens:
        return None
    seen: list[str] = []
    for tok in tokens:
        if tok not in seen:
            seen.append(tok)
    return " OR ".join(f'"{tok}"' for tok in seen)


class SqliteHybridKnowledgeStoreAdapter:
    """SQLite `FTS5` (BM25) + `sqlite-vec` (`vec0` cosine) + RRF hybrid store."""

    def __init__(
        self,
        *,
        db_path: Path | str = ":memory:",
        embedding_dimension: int = 8,
        rrf_k: int = 60,
    ) -> None:
        if embedding_dimension <= 0:
            raise ValueError("embedding_dimension must be strictly positive.")
        if rrf_k <= 0:
            raise ValueError("rrf_k must be strictly positive.")

        self._dimension = embedding_dimension
        self._rrf_k = rrf_k
        self._conn = sqlite3.connect(str(db_path))
        self._conn.enable_load_extension(True)
        sqlite_vec.load(self._conn)  # type: ignore[attr-defined]
        self._conn.enable_load_extension(False)
        self._initialize_schema()

    def _initialize_schema(self) -> None:
        with self._conn:
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS document_chunks (
                    rowid INTEGER PRIMARY KEY AUTOINCREMENT,
                    chunk_id TEXT NOT NULL UNIQUE,
                    isin TEXT NOT NULL,
                    content TEXT NOT NULL,
                    metadata_json TEXT NOT NULL,
                    embedding_json TEXT NOT NULL
                )
                """
            )
            self._conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_document_chunks_isin
                ON document_chunks(isin)
                """
            )
            self._conn.execute(
                """
                CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
                    chunk_id UNINDEXED,
                    content,
                    tokenize='unicode61 remove_diacritics 2'
                )
                """
            )
            self._conn.execute(
                f"""
                CREATE VIRTUAL TABLE IF NOT EXISTS chunks_vec USING vec0(
                    rowid INTEGER PRIMARY KEY,
                    embedding float[{self._dimension}] distance_metric=cosine
                )
                """
            )

    def close(self) -> None:
        """Close the underlying SQLite connection."""
        self._conn.close()

    def upsert_chunks(self, chunks: Sequence[DocumentChunk]) -> None:
        if not chunks:
            return

        for chunk in chunks:
            if len(chunk.embedding) != self._dimension:
                raise ValueError(
                    f"Chunk {chunk.chunk_id!r} embedding length {len(chunk.embedding)} "
                    f"does not match store dimension {self._dimension}."
                )

        with self._conn:
            for chunk in chunks:
                meta_json = chunk.metadata.model_dump_json()
                emb_json = json.dumps(list(chunk.embedding))
                vec_bytes = serialize_float32(list(chunk.embedding))

                existing = self._conn.execute(
                    "SELECT rowid FROM document_chunks WHERE chunk_id = ?",
                    (chunk.chunk_id,),
                ).fetchone()

                if existing is not None:
                    rowid = int(existing[0])
                    self._conn.execute("DELETE FROM chunks_fts WHERE rowid = ?", (rowid,))
                    self._conn.execute("DELETE FROM chunks_vec WHERE rowid = ?", (rowid,))
                    self._conn.execute(
                        """
                        UPDATE document_chunks
                        SET isin = ?, content = ?, metadata_json = ?, embedding_json = ?
                        WHERE rowid = ?
                        """,
                        (chunk.metadata.isin.value, chunk.content, meta_json, emb_json, rowid),
                    )
                else:
                    cursor = self._conn.execute(
                        """
                        INSERT INTO document_chunks (
                            chunk_id, isin, content, metadata_json, embedding_json
                        ) VALUES (?, ?, ?, ?, ?)
                        """,
                        (
                            chunk.chunk_id,
                            chunk.metadata.isin.value,
                            chunk.content,
                            meta_json,
                            emb_json,
                        ),
                    )
                    rowid = int(cursor.lastrowid or 0)

                self._conn.execute(
                    "INSERT INTO chunks_fts (rowid, chunk_id, content) VALUES (?, ?, ?)",
                    (rowid, chunk.chunk_id, chunk.content),
                )
                self._conn.execute(
                    "INSERT INTO chunks_vec (rowid, embedding) VALUES (?, ?)",
                    (rowid, vec_bytes),
                )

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

        if isin_filter is not None:
            rows = self._conn.execute(
                """
                SELECT rowid, chunk_id, content, metadata_json, embedding_json
                FROM document_chunks
                WHERE isin = ?
                """,
                (isin_filter.value,),
            ).fetchall()
        else:
            rows = self._conn.execute(
                """
                SELECT rowid, chunk_id, content, metadata_json, embedding_json
                FROM document_chunks
                """
            ).fetchall()

        if not rows:
            return []

        candidates_by_rowid: dict[int, DocumentChunk] = {}
        candidates_by_id: dict[str, DocumentChunk] = {}
        for rowid_raw, cid_raw, content_raw, meta_raw, emb_raw in rows:
            r_id = int(rowid_raw)
            cid = str(cid_raw)
            emb_tuple = tuple(float(x) for x in json.loads(str(emb_raw)))
            chunk_obj = DocumentChunk(
                chunk_id=cid,
                content=str(content_raw),
                metadata=ChunkMetadata.model_validate_json(str(meta_raw)),
                embedding=emb_tuple,
            )
            candidates_by_rowid[r_id] = chunk_obj
            candidates_by_id[cid] = chunk_obj

        # 1. Lexical FTS5 (BM25) ranking
        bm25_scores: dict[str, float] = {cid: 0.0 for cid in candidates_by_id}
        bm25_ranks: dict[str, int | None] = {cid: None for cid in candidates_by_id}
        fts_expr = _build_fts5_or_query(query_text)
        if fts_expr is not None:
            fts_rows = self._conn.execute(
                """
                SELECT rowid, chunk_id, -bm25(chunks_fts) AS score
                FROM chunks_fts
                WHERE chunks_fts MATCH ?
                ORDER BY bm25(chunks_fts) ASC, chunk_id DESC
                """,
                (fts_expr,),
            ).fetchall()

            rank_counter = 1
            for fts_rowid, fts_cid_raw, score_raw in fts_rows:
                if int(fts_rowid) in candidates_by_rowid:
                    cid = str(fts_cid_raw)
                    bm25_scores[cid] = max(0.0, float(score_raw))
                    bm25_ranks[cid] = rank_counter
                    rank_counter += 1

        # 2. Vector KNN (`sqlite-vec` cosine distance -> cosine similarity = 1 - distance)
        total_count_row = self._conn.execute("SELECT COUNT(*) FROM document_chunks").fetchone()
        total_count = int(total_count_row[0]) if total_count_row is not None else len(rows)

        vec_bytes = serialize_float32([float(x) for x in query_embedding])
        vec_rows = self._conn.execute(
            """
            SELECT rowid, distance
            FROM chunks_vec
            WHERE embedding MATCH ? AND k = ?
            ORDER BY distance ASC
            """,
            (vec_bytes, total_count),
        ).fetchall()

        vector_scores: dict[str, float] = {cid: 0.0 for cid in candidates_by_id}
        for vec_rowid_raw, dist_raw in vec_rows:
            v_rowid = int(vec_rowid_raw)
            if v_rowid in candidates_by_rowid:
                chunk_obj = candidates_by_rowid[v_rowid]
                similarity = 1.0 - float(dist_raw)
                vector_scores[chunk_obj.chunk_id] = similarity

        vec_sorted = sorted(
            candidates_by_id.values(),
            key=lambda c: (vector_scores[c.chunk_id], c.chunk_id),
            reverse=True,
        )
        vec_ranks = {c.chunk_id: idx for idx, c in enumerate(vec_sorted, start=1)}

        # 3. Reciprocal Rank Fusion (RRF, k = self._rrf_k)
        scored_results: list[ScoredChunk] = []
        for cid, chunk_obj in candidates_by_id.items():
            b_rank = bm25_ranks[cid]
            v_rank = vec_ranks[cid]
            rrf_lex = (1.0 / (self._rrf_k + b_rank)) if b_rank is not None else 0.0
            rrf_vec = 1.0 / (self._rrf_k + v_rank)
            rrf_total = rrf_lex + rrf_vec

            scored_results.append(
                ScoredChunk(
                    chunk=chunk_obj,
                    bm25_score=round(bm25_scores[cid], 6),
                    vector_score=round(vector_scores[cid], 6),
                    rrf_score=round(rrf_total, 8),
                    bm25_rank=b_rank,
                    vector_rank=v_rank,
                )
            )

        scored_results.sort(
            key=lambda item: (item.rrf_score, item.vector_score, item.bm25_score),
            reverse=True,
        )
        return scored_results[:top_k]
