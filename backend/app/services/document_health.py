
from pathlib import Path

from app.services.document_registry import list_document_records
from app.services.vector_store import (
    list_documents as list_indexed_documents
)


BACKEND_DIR = Path(__file__).resolve().parents[2]
STORAGE_DIR = BACKEND_DIR / "storage"


def inspect_document_health():
    """
    Compare SQLite, ChromaDB and PDF storage.

    This function is read-only.
    It does not modify or delete any data.
    """

    # Step 1: Retrieve records from all storage layers
    registry_records = list_document_records()
    indexed_documents = list_indexed_documents()

    # Step 2: Create lookup dictionaries
    registry_by_id = {
        doc["document_id"]: doc
        for doc in registry_records
    }

    vectors_by_id = {
        doc["document_id"]: doc
        for doc in indexed_documents
    }

    pdf_files = {
        file.stem: file
        for file in STORAGE_DIR.glob("*.pdf")
    }

    issues = []

    # Step 3: Inspect registered documents
    for document_id, record in registry_by_id.items():

        vector_record = vectors_by_id.get(document_id)
        pdf_file = pdf_files.get(document_id)

        # Check original PDF
        if not pdf_file or not pdf_file.exists():
            issues.append({
                "document_id": document_id,
                "filename": record["filename"],
                "issue": "missing_pdf",
                "message": "Original PDF is missing from storage."
            })

        # Check vector records
        if record["status"] == "indexed":

            if not vector_record:
                issues.append({
                    "document_id": document_id,
                    "filename": record["filename"],
                    "issue": "missing_vectors",
                    "message": "Document is indexed in SQLite but missing from ChromaDB."
                })

            elif (
                record["total_chunks"]
                != vector_record["total_chunks"]
            ):
                issues.append({
                    "document_id": document_id,
                    "filename": record["filename"],
                    "issue": "chunk_count_mismatch",
                    "message": "SQLite and ChromaDB chunk counts do not match.",
                    "sqlite_chunks": record["total_chunks"],
                    "chromadb_chunks": vector_record["total_chunks"]
                })

        # Check incomplete or non-indexed states
        if record["status"] != "indexed":
            issues.append({
                "document_id": document_id,
                "filename": record["filename"],
                "issue": "non_indexed_status",
                "status": record["status"],
                "message": "Document is not currently marked as indexed."
            })

        # Check unexpected vector records
        if vector_record and record["status"] != "indexed":
            issues.append({
                "document_id": document_id,
                "filename": record["filename"],
                "issue": "unexpected_vectors",
                "message": "ChromaDB contains vectors for a document not marked as indexed."
            })

    # Step 4: Find vector records without SQLite records
    for document_id, vector_record in vectors_by_id.items():

        if document_id not in registry_by_id:
            issues.append({
                "document_id": document_id,
                "filename": vector_record["filename"],
                "issue": "unregistered_vectors",
                "message": "Document exists in ChromaDB but not in SQLite."
            })

    # Step 5: Find PDFs without SQLite records
    for document_id in pdf_files:

        if document_id not in registry_by_id:
            issues.append({
                "document_id": document_id,
                "filename": pdf_files[document_id].name,
                "issue": "unregistered_pdf",
                "message": "PDF exists in storage but not in SQLite."
            })

    
    total_indexed_documents = sum(
        1 for record in registry_records
        if record["status"] == "indexed"
    )

    total_failed_documents = sum(
        1 for record in registry_records
        if record["status"] == "failed"
    )

    return {
        "status": "healthy" if not issues else "degraded",
        "summary": {
            "total_registered_documents": len(registry_records),
            "total_indexed_documents": total_indexed_documents,
            "total_failed_documents": total_failed_documents,
            "total_vector_documents": len(indexed_documents),
            "total_pdf_files": len(pdf_files),
            "total_issues": len(issues)
        },
        "issues": issues
    }
