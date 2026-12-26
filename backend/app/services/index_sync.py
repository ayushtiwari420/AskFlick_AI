"""Index synchronization, idempotent backfill, and failure reconciliation for lexical + vector stores."""

from __future__ import annotations

import logging
from contextlib import closing
from typing import Any, Sequence

from app.services.document_registry import get_connection
from app.services.lexical_store import (
    delete_lexical_document,
    initialize_lexical_index,
    upsert_lexical_chunks,
)
from app.services.vector_store import (
    delete_document_chunks,
    get_document_chunks,
    list_documents as list_vector_documents,
)

logger = logging.getLogger(__name__)


def record_index_sync_state(
    *,
    document_id: str,
    lexical_status: str,
    vector_status: str,
    chunk_count: int = 0,
    chunking_strategy: str = "recursive",
    chunking_version: str = "v1",
) -> None:
    """Persist synchronization status for a document's lexical and vector indexes."""
    initialize_lexical_index()
    with closing(get_connection()) as conn:
        with conn:
            conn.execute(
                """
                INSERT INTO index_sync_state (
                    document_id, lexical_status, vector_status,
                    chunk_count, chunking_strategy, chunking_version, updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, CURRENT_TIMESTAMP)
                ON CONFLICT(document_id) DO UPDATE SET
                    lexical_status = excluded.lexical_status,
                    vector_status = excluded.vector_status,
                    chunk_count = excluded.chunk_count,
                    chunking_strategy = excluded.chunking_strategy,
                    chunking_version = excluded.chunking_version,
                    updated_at = CURRENT_TIMESTAMP
                """,
                (
                    document_id,
                    lexical_status,
                    vector_status,
                    chunk_count,
                    chunking_strategy,
                    chunking_version,
                ),
            )


def sync_lexical_index_for_document(
    *,
    document_id: str,
    filename: str,
    chunks: Sequence[dict[str, Any]],
    parent_chunks: Sequence[dict[str, Any]] | None = None,
    chunking_strategy: str = "recursive",
    chunking_version: str = "v1",
    vector_status: str = "synced",
) -> int:
    """Synchronize the lexical FTS5 index with ingested chunks and record sync state."""
    record_index_sync_state(
        document_id=document_id,
        lexical_status="pending",
        vector_status=vector_status,
        chunk_count=len(chunks),
        chunking_strategy=chunking_strategy,
        chunking_version=chunking_version,
    )
    try:
        count = upsert_lexical_chunks(
            document_id=document_id,
            filename=filename,
            chunks=chunks,
            parent_chunks=parent_chunks,
            chunking_strategy=chunking_strategy,
            chunking_version=chunking_version,
        )
        record_index_sync_state(
            document_id=document_id,
            lexical_status="synced",
            vector_status=vector_status,
            chunk_count=count,
            chunking_strategy=chunking_strategy,
            chunking_version=chunking_version,
        )
        return count
    except Exception:
        record_index_sync_state(
            document_id=document_id,
            lexical_status="failed",
            vector_status=vector_status,
            chunk_count=len(chunks),
            chunking_strategy=chunking_strategy,
            chunking_version=chunking_version,
        )
        raise


def delete_document_indexes(document_id: str) -> dict[str, int]:
    """Delete both vector and lexical index artifacts for a document."""
    vector_deleted = delete_document_chunks(document_id)
    lexical_deleted = delete_lexical_document(document_id)
    return {
        "vector_deleted": vector_deleted,
        "lexical_deleted": lexical_deleted,
    }


def backfill_lexical_index(
    *,
    document_ids: Sequence[str] | None = None,
    force: bool = False,
) -> dict[str, Any]:
    """Idempotently backfill the FTS5 lexical index from existing ChromaDB chunks.

    Does not regenerate embeddings or modify ChromaDB.
    """
    initialize_lexical_index()
    target_filter = (
        {str(d).strip() for d in document_ids if str(d).strip()}
        if document_ids is not None
        else None
    )

    with closing(get_connection()) as conn:
        rows = conn.execute(
            """
            SELECT d.document_id, d.filename, s.lexical_status, s.chunk_count
            FROM documents AS d
            LEFT JOIN index_sync_state AS s
                ON s.document_id = d.document_id
            WHERE d.status = 'indexed'
            ORDER BY d.uploaded_at ASC
            """
        ).fetchall()

    backfilled = 0
    skipped = 0
    failed: list[str] = []

    for row in rows:
        doc_id = str(row["document_id"])
        if target_filter is not None and doc_id not in target_filter:
            continue
        if not force and row["lexical_status"] == "synced" and int(row["chunk_count"] or 0) > 0:
            skipped += 1
            continue

        try:
            existing_chunks = get_document_chunks(doc_id)
            if not existing_chunks:
                record_index_sync_state(
                    document_id=doc_id,
                    lexical_status="failed",
                    vector_status="failed",
                    chunk_count=0,
                )
                failed.append(doc_id)
                continue

            enriched = [
                {
                    "document_id": doc_id,
                    "source": row["filename"],
                    "page_number": chunk["page_number"],
                    "chunk_id": chunk["chunk_id"],
                    "text": chunk["text"],
                }
                for chunk in existing_chunks
            ]
            sync_lexical_index_for_document(
                document_id=doc_id,
                filename=str(row["filename"]),
                chunks=enriched,
                chunking_strategy="recursive",
                chunking_version="v1",
                vector_status="synced",
            )
            backfilled += 1
        except Exception:
            logger.exception("INDEX_SYNC: Backfill failed for document_id=%s", doc_id)
            failed.append(doc_id)

    return {
        "backfilled_documents": backfilled,
        "skipped_documents": skipped,
        "failed_documents": failed,
    }


def reconcile_indexes() -> dict[str, int]:
    """Clean up partially indexed, failed, deleting, or orphaned chunks across lexical and vector stores."""
    initialize_lexical_index()

    with closing(get_connection()) as conn:
        doc_rows = conn.execute(
            "SELECT document_id, status FROM documents"
        ).fetchall()
        fts_doc_rows = conn.execute(
            "SELECT DISTINCT document_id FROM lexical_chunks_fts"
        ).fetchall()
        meta_doc_rows = conn.execute(
            "SELECT DISTINCT document_id FROM chunks_metadata"
        ).fetchall()

    status_by_id = {str(r["document_id"]): str(r["status"]) for r in doc_rows}
    lexical_doc_ids = {str(r["document_id"]) for r in fts_doc_rows} | {
        str(r["document_id"]) for r in meta_doc_rows
    }

    vector_docs = list_vector_documents()
    vector_doc_ids = {str(d["document_id"]) for d in vector_docs}

    cleaned_lexical = 0
    cleaned_vector = 0

    for doc_id in lexical_doc_ids:
        status = status_by_id.get(doc_id)
        if status != "indexed":
            delete_lexical_document(doc_id)
            cleaned_lexical += 1

    for doc_id in vector_doc_ids:
        status = status_by_id.get(doc_id)
        if status in {"failed", "deleting", "processing", "uploaded"}:
            delete_document_chunks(doc_id)
            cleaned_vector += 1

    return {
        "cleaned_lexical_documents": cleaned_lexical,
        "cleaned_vector_documents": cleaned_vector,
    }
