
from fastapi import APIRouter, UploadFile, File, HTTPException
from pathlib import Path
from uuid import uuid4
from app.services.ingestion import (
    ingest_document,
    verify_document_content
)
from starlette.concurrency import run_in_threadpool
from app.services.vector_store import delete_document_chunks
from app.services.lexical_store import delete_lexical_document
from uuid import UUID
import hashlib
import logging
from app.services.document_registry import (
    create_document_record,
    update_document_status,
    get_document_by_hash,
    list_document_records,
    delete_document_record,
    get_document_by_id,
    restore_document_source
)
from app.core.config import settings
from app.services.document_health import inspect_document_health



logger = logging.getLogger(__name__)

router = APIRouter(prefix="/documents", tags=["Documents"])

STORAGE_DIR = settings.STORAGE_DIR
MAX_FILE_SIZE = 10 * 1024 * 1024  # 10 MB

STORAGE_DIR.mkdir(parents=True, exist_ok=True)


@router.get("/health")
async def document_health_check():

    try:
        report = inspect_document_health()
        return report

    except Exception:
        logger.exception("Document health check failed")

        raise HTTPException(
            status_code=500,
            detail="Failed to inspect document storage."
        )


@router.post("/upload")
async def upload_document(file: UploadFile = File(...)):

    # 1. Validate filename
    if not file.filename:
        raise HTTPException(
            status_code=400,
            detail="Filename is required."
        )

    # 2. Validate extension
    if Path(file.filename).suffix.lower() != ".pdf":
        raise HTTPException(
            status_code=400,
            detail="Only PDF files are allowed."
        )

    # 3. Read content
    content = await file.read()

    # 4. Validate size and content
    if not content:
        raise HTTPException(
            status_code=400,
            detail="Uploaded file is empty."
        )

    if len(content) > MAX_FILE_SIZE:
        raise HTTPException(
            status_code=413,
            detail="File size exceeds the 10 MB limit."
        )

    if not content.startswith(b"%PDF-"):
        raise HTTPException(
            status_code=400,
            detail="Invalid PDF file."
        )

    # 5. Calculate SHA-256
    file_hash = hashlib.sha256(content).hexdigest()

    # 6. Check SQLite for duplicate content
    existing_document = get_document_by_hash(file_hash)

    if existing_document:
        raise HTTPException(
            status_code=409,
            detail={
                "message": "This document has already been uploaded.",
                "existing_document_id": existing_document["document_id"],
                "status": existing_document["status"]
            }
        )

    # 7. Generate document ID and storage path
    document_id = str(uuid4())
    file_path = STORAGE_DIR / f"{document_id}.pdf"

    # 8. Save PDF
    try:
        file_path.write_bytes(content)
    except OSError:
        logger.exception("Failed to save uploaded PDF")
        raise HTTPException(
            status_code=500,
            detail="Failed to save the uploaded document."
        )

    # 9. Register document in SQLite
    try:
        create_document_record(
            document_id=document_id,
            filename=file.filename,
            file_hash=file_hash,
            file_path=str(file_path.resolve())
        )

        update_document_status(
            document_id=document_id,
            status="processing"
        )

    except Exception:
        logger.exception(
            "Failed to register document %s",
            document_id
        )

        file_path.unlink(missing_ok=True)

        raise HTTPException(
            status_code=500,
            detail="Failed to register uploaded document."
        )

    # 10. Run ingestion
    try:
        ingestion_result = await run_in_threadpool(
            ingest_document,
            str(file_path),
            document_id
        )

        # 11. Update registry after successful ingestion
        update_document_status(
            document_id=document_id,
            status="indexed",
            total_pages=ingestion_result["total_pages"],
            total_chunks=ingestion_result["stored_chunks"]
        )

    except Exception:
        logger.exception(
            "Document ingestion failed for document_id=%s",
            document_id
        )

        # Remove partially indexed chunks
        try:
            delete_document_chunks(document_id)
        except Exception:
            logger.exception(
                "Failed to clean ChromaDB chunks for %s",
                document_id
            )
        try:
            delete_lexical_document(document_id)
        except Exception:
            logger.exception(
                "Failed to clean lexical chunks for %s",
                document_id
            )

        # Remove uploaded PDF
        try:
            file_path.unlink(missing_ok=True)
        except OSError:
            logger.exception(
                "Failed to remove uploaded PDF: %s",
                file_path
            )

        # Mark registry record as failed
        try:
            update_document_status(
                document_id=document_id,
                status="failed",
                error_message="Document ingestion failed."
            )
        except Exception:
            logger.exception(
                "Failed to update registry status for %s",
                document_id
            )

        raise HTTPException(
            status_code=500,
            detail="Document processing failed. Please try uploading again."
        )

    # 12. Return response
    return {
        "message": "Document uploaded and indexed successfully.",
        "document_id": document_id,
        "filename": file.filename,
        "size": len(content),
        "status": ingestion_result["status"],
        "ingestion": ingestion_result
    }


@router.get("/")
async def get_documents():

    try:
        records = list_document_records()

        # Return only fields needed by the API.
        documents = [
            {
                "document_id": record["document_id"],
                "filename": record["filename"],
                "total_pages": record["total_pages"],
                "total_chunks": record["total_chunks"],
                "status": record["status"],
                "uploaded_at": record["uploaded_at"],
                "updated_at": record["updated_at"]
            }
            for record in records
        ]

        return {
            "total_documents": len(documents),
            "documents": documents
        }

    except Exception:
        logger.exception("Failed to retrieve documents")

        raise HTTPException(
            status_code=500,
            detail="Failed to retrieve documents."
        )

        
        
# This endpoint allows deletion of a document 
# and its associated chunks from the vector store and the original PDF file from storage.

@router.delete("/{document_id}")
async def delete_document(document_id: UUID):

    document_id = str(document_id)

    # Step 1: Find document in SQLite
    document = get_document_by_id(document_id)

    if not document:
        raise HTTPException(
            status_code=404,
            detail="Document not found in registry."
        )

    file_path = Path(document["file_path"])

    # Step 2: Mark document as deleting
    try:
        update_document_status(
            document_id=document_id,
            status="deleting"
        )
    except Exception:
        logger.exception(
            "Failed to update deletion status for %s",
            document_id
        )
        raise HTTPException(
            status_code=500,
            detail="Failed to update document status."
        )

    # Step 3: Delete chunks from ChromaDB and lexical FTS5 index
    try:
        deleted_chunks = delete_document_chunks(document_id)
        delete_lexical_document(document_id)
    except Exception:
        logger.exception(
            "Failed to delete ChromaDB chunks for %s",
            document_id
        )
        raise HTTPException(
            status_code=500,
            detail="Failed to delete document chunks. Registry record retained."
        )

    # Step 4: Delete original PDF
    try:
        file_deleted = file_path.exists()

        if file_deleted:
            file_path.unlink()

    except OSError:
        logger.exception(
            "Failed to delete PDF for %s",
            document_id
        )
        raise HTTPException(
            status_code=500,
            detail="Chunks were deleted, but the PDF could not be deleted. Registry record retained."
        )

    # Step 5: Delete registry record only after other cleanup succeeds
    try:
        record_deleted = delete_document_record(document_id)

        if not record_deleted:
            raise RuntimeError("Registry record was not deleted.")

    except Exception:
        logger.exception(
            "Failed to delete registry record for %s",
            document_id
        )
        raise HTTPException(
            status_code=500,
            detail="PDF and chunks were deleted, but registry cleanup failed."
        )

    # Step 6: Return deletion summary
    return {
        "message": "Document deleted successfully.",
        "document_id": document_id,
        "deleted_chunks": deleted_chunks,
        "file_deleted": file_deleted,
        "registry_deleted": record_deleted,
        "status": "deleted"
    }


@router.post("/{document_id}/restore")
async def restore_document(
    document_id: UUID,
    file: UploadFile = File(...)
):
    document_id = str(document_id)

    # 1. Find the existing document
    document = get_document_by_id(document_id)

    if not document:
        raise HTTPException(
            status_code=404,
            detail="Document not found in registry."
        )

    if document["status"] != "indexed":
        raise HTTPException(
            status_code=409,
            detail="Only indexed documents can be recovered."
        )

    # 2. Check whether the source PDF is actually missing
    existing_path = Path(document["file_path"])

    if not existing_path.is_absolute():
        existing_path = (Path.cwd() / existing_path).resolve()

    canonical_path = STORAGE_DIR / f"{document_id}.pdf"

    if existing_path.exists() or canonical_path.exists():
        raise HTTPException(
            status_code=409,
            detail="The original document file already exists."
        )

    # 3. Validate filename
    if not file.filename:
        raise HTTPException(
            status_code=400,
            detail="Filename is required."
        )

    if Path(file.filename).suffix.lower() != ".pdf":
        raise HTTPException(
            status_code=400,
            detail="Only PDF files are allowed."
        )

    # 4. Read and validate uploaded content
    content = await file.read()

    if not content:
        raise HTTPException(
            status_code=400,
            detail="Uploaded file is empty."
        )

    if len(content) > MAX_FILE_SIZE:
        raise HTTPException(
            status_code=413,
            detail="File size exceeds the 10 MB limit."
        )

    if not content.startswith(b"%PDF-"):
        raise HTTPException(
            status_code=400,
            detail="Invalid PDF file."
        )

    # 5. Save to a temporary file first
    temp_path = STORAGE_DIR / (
        f".{document_id}.restore-{uuid4().hex}.pdf"
    )

    try:
        temp_path.write_bytes(content)
    except OSError:
        logger.exception("Failed to save recovery upload")

        raise HTTPException(
            status_code=500,
            detail="Failed to save recovery file."
        )

    # 6. Verify replacement content against ChromaDB
    try:
        verification = await run_in_threadpool(
            verify_document_content,
            str(temp_path),
            document_id
        )

    except Exception:
        logger.exception(
            "Document verification failed for %s",
            document_id
        )

        temp_path.unlink(missing_ok=True)

        raise HTTPException(
            status_code=500,
            detail="Failed to verify replacement document."
        )

    if not verification["matches"]:
        temp_path.unlink(missing_ok=True)

        raise HTTPException(
            status_code=409,
            detail={
                "message": "Replacement PDF does not match the indexed document.",
                "verification": verification
            }
        )

    # 7. Move verified PDF into permanent storage
    try:
        temp_path.replace(canonical_path)

    except OSError:
        logger.exception(
            "Failed to move recovered PDF for %s",
            document_id
        )

        temp_path.unlink(missing_ok=True)

        raise HTTPException(
            status_code=500,
            detail="Failed to restore PDF in storage."
        )

    # 8. Update existing SQLite record
    try:
        restoration = await run_in_threadpool(
            restore_document_source,
            document_id,
            str(canonical_path.resolve()),
            file.filename
        )

    except ValueError as error:
        canonical_path.unlink(missing_ok=True)

        raise HTTPException(
            status_code=409,
            detail=str(error)
        )

    except Exception:
        logger.exception(
            "Failed to update registry during recovery for %s",
            document_id
        )

        canonical_path.unlink(missing_ok=True)

        raise HTTPException(
            status_code=500,
            detail="PDF was verified but registry restoration failed."
        )

    # 9. Return recovery summary
    return {
        "message": "Document recovered successfully.",
        "document_id": document_id,
        "filename": file.filename,
        "status": "restored",
        "total_pages": verification["total_pages"],
        "preserved_chunks": verification["total_chunks"],
        "vectors_regenerated": False,
        "registry_status": restoration["status"]
    }
