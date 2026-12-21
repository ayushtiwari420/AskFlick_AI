
import sqlite3
from contextlib import closing
from pathlib import Path

from app.core.config import settings

# Configurable storage directory (defaults to backend/storage)
STORAGE_DIR = settings.STORAGE_DIR
DB_PATH = STORAGE_DIR / "documents.db"

VALID_STATUSES = {
    "uploaded",
    "processing",
    "indexed",
    "failed",
    "deleting"
}


def get_connection():
    STORAGE_DIR.mkdir(parents=True, exist_ok=True)

    connection = sqlite3.connect(
        str(DB_PATH),
        timeout=10
    )

    connection.row_factory = sqlite3.Row
    return connection


def initialize_registry():
    """Create the document registry and its indexes."""

    with closing(get_connection()) as conn:
        with conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS documents (
                    document_id TEXT PRIMARY KEY,
                    tenant_id TEXT NOT NULL DEFAULT 'local',
                    filename TEXT NOT NULL,
                    file_hash TEXT NOT NULL,
                    file_path TEXT NOT NULL,

                    status TEXT NOT NULL
                        CHECK(status IN (
                            'uploaded',
                            'processing',
                            'indexed',
                            'failed',
                            'deleting'
                        )),

                    total_pages INTEGER NOT NULL DEFAULT 0,
                    total_chunks INTEGER NOT NULL DEFAULT 0,

                    uploaded_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                    updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,

                    error_message TEXT
                )
            """)

            conn.execute("""
                CREATE INDEX IF NOT EXISTS idx_documents_hash
                ON documents(tenant_id, file_hash)
            """)

            conn.execute("""
                CREATE INDEX IF NOT EXISTS idx_documents_status
                ON documents(status)
            """)


def create_document_record(
    document_id: str,
    filename: str,
    file_hash: str,
    file_path: str,
    tenant_id: str = "local"
):
    """Register a newly uploaded document."""

    with closing(get_connection()) as conn:
        with conn:
            conn.execute("""
                INSERT INTO documents (
                    document_id,
                    tenant_id,
                    filename,
                    file_hash,
                    file_path,
                    status
                )
                VALUES (?, ?, ?, ?, ?, 'uploaded')
            """, (
                document_id,
                tenant_id,
                filename,
                file_hash,
                file_path
            ))


def update_document_status(
    document_id: str,
    status: str,
    total_pages: int = None,
    total_chunks: int = None,
    error_message: str = None
):
    """Update processing status and ingestion metadata."""

    if status not in VALID_STATUSES:
        raise ValueError(f"Invalid document status: {status}")

    with closing(get_connection()) as conn:
        with conn:
            cursor = conn.execute("""
                UPDATE documents
                SET
                    status = ?,
                    total_pages = COALESCE(?, total_pages),
                    total_chunks = COALESCE(?, total_chunks),
                    error_message = ?,
                    updated_at = CURRENT_TIMESTAMP
                WHERE document_id = ?
            """, (
                status,
                total_pages,
                total_chunks,
                error_message,
                document_id
            ))

            return cursor.rowcount == 1


def get_document_by_hash(
    file_hash: str,
    tenant_id: str = "local"
):
    """Find an existing active document with the same content hash."""

    with closing(get_connection()) as conn:
        row = conn.execute("""
            SELECT *
            FROM documents
            WHERE file_hash = ?
              AND tenant_id = ?
              AND status IN ('uploaded', 'processing', 'indexed')
            LIMIT 1
        """, (file_hash, tenant_id)).fetchone()

        return dict(row) if row else None


def list_document_records(tenant_id: str = "local"):
    """Return registered documents."""

    with closing(get_connection()) as conn:
        rows = conn.execute("""
            SELECT *
            FROM documents
            WHERE tenant_id = ?
            ORDER BY uploaded_at DESC
        """, (tenant_id,)).fetchall()

        return [dict(row) for row in rows]


def delete_document_record(document_id: str):
    """Remove a document's registry record."""

    with closing(get_connection()) as conn:
        with conn:
            cursor = conn.execute("""
                DELETE FROM documents
                WHERE document_id = ?
            """, (document_id,))

            return cursor.rowcount == 1



def migrate_existing_documents():
    """
    Register existing PDFs that are already indexed in ChromaDB.
    Safe to run multiple times.
    """

    import hashlib
    from app.services.vector_store import list_documents as get_indexed_documents
    from app.services.pdf_info_extracter import extract_pdf_text

    indexed_documents = get_indexed_documents()
    migrated_count = 0

    with closing(get_connection()) as conn:
        with conn:
            for document in indexed_documents:

                document_id = document["document_id"]
                file_path = STORAGE_DIR / f"{document_id}.pdf"

                if not file_path.exists():
                    print(f"Skipping missing PDF: {document_id}")
                    continue

                try:
                    extracted_document = extract_pdf_text(str(file_path))

                    file_hash = hashlib.sha256(
                        file_path.read_bytes()
                    ).hexdigest()

                    cursor = conn.execute("""
                        INSERT OR IGNORE INTO documents (
                            document_id,
                            tenant_id,
                            filename,
                            file_hash,
                            file_path,
                            status,
                            total_pages,
                            total_chunks
                        )
                        VALUES (?, 'local', ?, ?, ?, 'indexed', ?, ?)
                    """, (
                        document_id,
                        extracted_document["filename"],
                        file_hash,
                        str(file_path),
                        extracted_document["total_pages"],
                        document["total_chunks"]
                    ))

                    if cursor.rowcount == 1:
                        migrated_count += 1

                except Exception as e:
                    print(
                        f"Migration failed for {document_id}: {e}"
                    )

    return migrated_count



def repair_existing_document_metadata():
    """Update page counts for documents already registered in SQLite."""

    from app.services.pdf_info_extracter import extract_pdf_text

    records = list_document_records()
    updated_count = 0

    with closing(get_connection()) as conn:
        with conn:
            for record in records:
                file_path = Path(record["file_path"])

                if not file_path.exists():
                    print(f"Missing PDF: {record['document_id']}")
                    continue

                try:
                    extracted = extract_pdf_text(str(file_path))

                    conn.execute("""
                        UPDATE documents
                        SET total_pages = ?,
                            updated_at = CURRENT_TIMESTAMP
                        WHERE document_id = ?
                    """, (
                        extracted["total_pages"],
                        record["document_id"]
                    ))

                    updated_count += 1

                except Exception as e:
                    print(
                        f"Could not update {record['document_id']}: {e}"
                    )

    return updated_count

def get_document_by_id(document_id: str):
    """Retrieve a document using its ID."""

    with closing(get_connection()) as conn:
        row = conn.execute("""
            SELECT *
            FROM documents
            WHERE document_id = ?
        """, (document_id,)).fetchone()

        return dict(row) if row else None
    
    

def restore_document_source(
    document_id: str,
    file_path: str,
    filename: str = None
):
    """
    Restore the source PDF for an existing document.

    Calculates the real file hash and updates the existing registry
    record without changing its document ID or indexed chunks.
    """

    import hashlib

    source_path = Path(file_path).resolve()

    # 1. Verify that the recovered PDF exists.
    if not source_path.exists() or not source_path.is_file():
        raise FileNotFoundError(
            f"Recovered PDF not found: {source_path}"
        )
        
    with source_path.open("rb") as pdf_file:
     if pdf_file.read(5) != b"%PDF-":
        raise ValueError("The recovered file is not a valid PDF.")

    # 2. Calculate the actual SHA-256 hash.
    file_hash = hashlib.sha256(
        source_path.read_bytes()
    ).hexdigest()

    with closing(get_connection()) as conn:
        with conn:
            # 3. Find the existing document.
            record = conn.execute("""
                SELECT document_id, tenant_id, status
                FROM documents
                WHERE document_id = ?
            """, (document_id,)).fetchone()

            if not record:
                raise ValueError(
                    f"Document not found: {document_id}"
                )

            # 4. Prevent restoring content already registered
            # under another active document ID.
            duplicate = conn.execute("""
                SELECT document_id
                FROM documents
                WHERE tenant_id = ?
                  AND file_hash = ?
                  AND document_id != ?
                  AND status IN ('uploaded', 'processing', 'indexed')
                LIMIT 1
            """, (
                record["tenant_id"],
                file_hash,
                document_id
            )).fetchone()

            if duplicate:
                raise ValueError(
                    "This PDF is already registered under "
                    f"document ID: {duplicate['document_id']}"
                )

            # 5. Update the existing record.
            cursor = conn.execute("""
                UPDATE documents
                SET
                    filename = ?,
                    file_hash = ?,
                    file_path = ?,
                    error_message = NULL,
                    updated_at = CURRENT_TIMESTAMP
                WHERE document_id = ?
            """, (
                filename or source_path.name,
                file_hash,
                str(source_path),
                document_id
            ))

            if cursor.rowcount != 1:
                raise RuntimeError(
                    "Failed to restore document metadata."
                )

    return {
        "document_id": document_id,
        "filename": filename or source_path.name,
        "file_hash": file_hash,
        "file_path": str(source_path),
        "status": "restored"
    }
