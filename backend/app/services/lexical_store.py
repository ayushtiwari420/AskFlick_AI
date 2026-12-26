"""SQLite FTS5 lexical retrieval and chunk metadata store for AskFlick."""

from __future__ import annotations

import logging
import re
from contextlib import closing
from typing import Any, Sequence

from app.services.document_registry import get_connection, initialize_registry
from app.services.retrieval_schemas import RetrievalCandidate

logger = logging.getLogger(__name__)

# Preserve technical identifier punctuation inside tokens while splitting whitespace.
_TOKEN_EXTRACT_RE = re.compile(r"[A-Za-z0-9]+(?:[-_.:/][A-Za-z0-9]+)*")
_PUNCT_SPLIT_RE = re.compile(r"[-_.:/]+")
_STOP_WORDS = frozenset({
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from",
    "has", "have", "he", "in", "is", "it", "its", "of", "on", "or",
    "that", "the", "to", "was", "were", "what", "when", "where", "which",
    "who", "why", "will", "with", "how",
})


def _normalize_for_subtokens(text: str) -> str:
    """Expand identifier punctuation into spaces so both exact and sub-token queries match."""
    return _PUNCT_SPLIT_RE.sub(" ", text)


def _build_fts5_match_query(query: str) -> str | None:
    """Build a safe, deterministic FTS5 MATCH expression from a raw user query."""
    if not isinstance(query, str) or not query.strip():
        return None

    raw_tokens = _TOKEN_EXTRACT_RE.findall(query)
    if not raw_tokens:
        return None

    non_stop = [t for t in raw_tokens if t.lower() not in _STOP_WORDS]
    selected_tokens = non_stop if non_stop else raw_tokens

    deduped_tokens: list[str] = []
    seen: set[str] = set()
    for token in selected_tokens:
        lowered = token.lower()
        if lowered not in seen:
            seen.add(lowered)
            # Quote each token to neutralize FTS5 operators (AND, OR, NOT, -, *).
            escaped = token.replace('"', '""')
            deduped_tokens.append(f'"{escaped}"')

    if not deduped_tokens:
        return None
    if len(deduped_tokens) == 1:
        return deduped_tokens[0]
    return " OR ".join(deduped_tokens)


def initialize_lexical_index() -> None:
    """Create lexical FTS5, chunk metadata, parent chunk, and sync state tables if absent."""
    initialize_registry()
    with closing(get_connection()) as conn:
        with conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS chunks_metadata (
                    document_id TEXT NOT NULL,
                    chunk_id TEXT NOT NULL,
                    parent_chunk_id TEXT,
                    filename TEXT NOT NULL,
                    page_number INTEGER NOT NULL,
                    text TEXT NOT NULL,
                    chunking_strategy TEXT NOT NULL DEFAULT 'recursive',
                    chunking_version TEXT NOT NULL DEFAULT 'v1',
                    PRIMARY KEY (document_id, chunk_id)
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS parent_chunks (
                    document_id TEXT NOT NULL,
                    parent_chunk_id TEXT NOT NULL,
                    filename TEXT NOT NULL,
                    page_number INTEGER NOT NULL,
                    text TEXT NOT NULL,
                    PRIMARY KEY (document_id, parent_chunk_id)
                )
                """
            )
            conn.execute(
                """
                CREATE VIRTUAL TABLE IF NOT EXISTS lexical_chunks_fts USING fts5(
                    document_id UNINDEXED,
                    chunk_id UNINDEXED,
                    filename UNINDEXED,
                    page_number UNINDEXED,
                    parent_chunk_id UNINDEXED,
                    text,
                    normalized_text,
                    tokenize="unicode61 tokenchars '-_.:/'"
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS index_sync_state (
                    document_id TEXT PRIMARY KEY,
                    lexical_status TEXT NOT NULL
                        CHECK(lexical_status IN ('pending', 'synced', 'failed')),
                    vector_status TEXT NOT NULL
                        CHECK(vector_status IN ('pending', 'synced', 'failed')),
                    chunk_count INTEGER NOT NULL DEFAULT 0,
                    chunking_strategy TEXT NOT NULL DEFAULT 'recursive',
                    chunking_version TEXT NOT NULL DEFAULT 'v1',
                    updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
                )
                """
            )


def upsert_lexical_chunks(
    *,
    document_id: str,
    filename: str,
    chunks: Sequence[dict[str, Any]],
    parent_chunks: Sequence[dict[str, Any]] | None = None,
    chunking_strategy: str = "recursive",
    chunking_version: str = "v1",
) -> int:
    """Replace lexical index entries and chunk metadata for a single document atomically."""
    if not isinstance(document_id, str) or not document_id.strip():
        raise ValueError("document_id must be a non-empty string.")
    if not chunks:
        raise ValueError("chunks cannot be empty.")

    initialize_lexical_index()

    with closing(get_connection()) as conn:
        with conn:
            conn.execute("DELETE FROM lexical_chunks_fts WHERE document_id = ?", (document_id,))
            conn.execute("DELETE FROM chunks_metadata WHERE document_id = ?", (document_id,))
            conn.execute("DELETE FROM parent_chunks WHERE document_id = ?", (document_id,))

            if parent_chunks:
                parent_rows = [
                    (
                        document_id,
                        str(parent["parent_chunk_id"]),
                        str(parent.get("source") or filename),
                        int(parent.get("page_number") or 0),
                        str(parent["text"]),
                    )
                    for parent in parent_chunks
                ]
                conn.executemany(
                    """
                    INSERT OR REPLACE INTO parent_chunks (
                        document_id, parent_chunk_id, filename, page_number, text
                    )
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    parent_rows,
                )

            meta_rows = []
            fts_rows = []
            for chunk in chunks:
                chunk_id_str = str(chunk["chunk_id"])
                parent_id = (
                    str(chunk["parent_chunk_id"])
                    if chunk.get("parent_chunk_id") is not None
                    else None
                )
                chunk_filename = str(chunk.get("source") or filename)
                page_number = int(chunk.get("page_number") or 0)
                text = str(chunk["text"])

                meta_rows.append(
                    (
                        document_id,
                        chunk_id_str,
                        parent_id,
                        chunk_filename,
                        page_number,
                        text,
                        chunking_strategy,
                        chunking_version,
                    )
                )
                fts_rows.append(
                    (
                        document_id,
                        chunk_id_str,
                        chunk_filename,
                        page_number,
                        parent_id,
                        text,
                        _normalize_for_subtokens(text),
                    )
                )

            conn.executemany(
                """
                INSERT INTO chunks_metadata (
                    document_id, chunk_id, parent_chunk_id, filename, page_number,
                    text, chunking_strategy, chunking_version
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                meta_rows,
            )
            conn.executemany(
                """
                INSERT INTO lexical_chunks_fts (
                    document_id, chunk_id, filename, page_number,
                    parent_chunk_id, text, normalized_text
                )
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                fts_rows,
            )

    return len(chunks)


def delete_lexical_document(document_id: str) -> int:
    """Remove all lexical index entries, chunk metadata, and sync state for a document."""
    if not isinstance(document_id, str) or not document_id.strip():
        raise ValueError("document_id must be a non-empty string.")

    initialize_lexical_index()
    with closing(get_connection()) as conn:
        with conn:
            cur = conn.execute(
                "DELETE FROM lexical_chunks_fts WHERE document_id = ?",
                (document_id,),
            )
            conn.execute("DELETE FROM chunks_metadata WHERE document_id = ?", (document_id,))
            conn.execute("DELETE FROM parent_chunks WHERE document_id = ?", (document_id,))
            conn.execute("DELETE FROM index_sync_state WHERE document_id = ?", (document_id,))
            return cur.rowcount


def search_lexical(
    query: str,
    *,
    document_id: str | None = None,
    allowed_document_ids: Sequence[str] | set[str] | frozenset[str] | None = None,
    top_k: int = 10,
) -> list[RetrievalCandidate]:
    """Execute deterministic BM25 keyword retrieval via SQLite FTS5 with strict scope enforcement."""
    if not isinstance(query, str) or not query.strip():
        return []
    if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k <= 0:
        raise ValueError("top_k must be a positive integer.")

    if allowed_document_ids is not None:
        normalized_allowed = sorted({str(d).strip() for d in allowed_document_ids if str(d).strip()})
        if not normalized_allowed:
            return []
    else:
        normalized_allowed = None

    if document_id is not None:
        clean_doc_id = document_id.strip()
        if not clean_doc_id:
            raise ValueError("document_id must be a non-empty string.")
        if normalized_allowed is not None and clean_doc_id not in normalized_allowed:
            raise ValueError("Requested document_id is outside the allowed document scope.")
        target_doc_ids: list[str] | None = [clean_doc_id]
    else:
        target_doc_ids = normalized_allowed

    match_expr = _build_fts5_match_query(query)
    if match_expr is None:
        return []

    initialize_lexical_index()

    sql = """
        SELECT
            f.document_id,
            f.chunk_id,
            f.filename,
            f.page_number,
            f.parent_chunk_id,
            f.text,
            -bm25(lexical_chunks_fts, 0.0, 0.0, 0.0, 0.0, 0.0, 2.0, 1.0) AS bm25_score
        FROM lexical_chunks_fts AS f
        INNER JOIN documents AS d
            ON d.document_id = f.document_id
        WHERE lexical_chunks_fts MATCH ?
          AND d.status = 'indexed'
    """
    params: list[Any] = [match_expr]

    if target_doc_ids is not None:
        placeholders = ", ".join("?" for _ in target_doc_ids)
        sql += f" AND f.document_id IN ({placeholders})"
        params.extend(target_doc_ids)

    sql += """
        ORDER BY bm25_score DESC, f.document_id ASC, CAST(f.chunk_id AS INTEGER) ASC, f.chunk_id ASC
        LIMIT ?
    """
    params.append(top_k)

    with closing(get_connection()) as conn:
        rows = conn.execute(sql, params).fetchall()

    candidates: list[RetrievalCandidate] = []
    for rank_idx, row in enumerate(rows, start=1):
        raw_chunk_id = row["chunk_id"]
        parsed_chunk_id: int | str = (
            int(raw_chunk_id) if isinstance(raw_chunk_id, str) and raw_chunk_id.isdigit() else raw_chunk_id
        )
        candidates.append(
            RetrievalCandidate(
                document_id=str(row["document_id"]),
                chunk_id=parsed_chunk_id,
                parent_chunk_id=row["parent_chunk_id"],
                filename=row["filename"],
                page_number=int(row["page_number"]) if row["page_number"] is not None else None,
                text=str(row["text"]),
                retrieval_strategy="lexical",
                lexical_score=round(float(row["bm25_score"]), 6),
                rank=rank_idx,
            )
        )

    return candidates


def get_parent_chunks_by_ids(
    keys: Sequence[tuple[str, str]],
    *,
    allowed_document_ids: Sequence[str] | set[str] | frozenset[str] | None = None,
) -> dict[tuple[str, str], dict[str, Any]]:
    """Fetch authorized parent chunks by (document_id, parent_chunk_id) pairs."""
    if not keys:
        return {}

    allowed_set = (
        {str(d).strip() for d in allowed_document_ids if str(d).strip()}
        if allowed_document_ids is not None
        else None
    )
    if allowed_set is not None and not allowed_set:
        return {}

    filtered_keys = [
        (str(doc_id), str(parent_id))
        for doc_id, parent_id in keys
        if allowed_set is None or str(doc_id) in allowed_set
    ]
    if not filtered_keys:
        return {}

    initialize_lexical_index()
    doc_ids = sorted({doc_id for doc_id, _ in filtered_keys})
    placeholders = ", ".join("?" for _ in doc_ids)
    key_set = set(filtered_keys)

    with closing(get_connection()) as conn:
        rows = conn.execute(
            f"""
            SELECT p.document_id, p.parent_chunk_id, p.filename, p.page_number, p.text
            FROM parent_chunks AS p
            INNER JOIN documents AS d
                ON d.document_id = p.document_id
            WHERE d.status = 'indexed'
              AND p.document_id IN ({placeholders})
            """,
            doc_ids,
        ).fetchall()

    result: dict[tuple[str, str], dict[str, Any]] = {}
    for row in rows:
        pair = (str(row["document_id"]), str(row["parent_chunk_id"]))
        if pair in key_set:
            result[pair] = dict(row)
    return result
