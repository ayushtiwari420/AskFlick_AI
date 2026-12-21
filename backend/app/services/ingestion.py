from pathlib import Path

from app.services.pdf_info_extracter import extract_pdf_text
from app.services.text_splitter import split_document
from app.services.embedding_service import generate_chunks_embeddings
from app.services.vector_store import (
    add_documents,
    get_document_chunks
)



def create_document_chunks(
    extracted_document: dict,
    document_id: str,
    chunk_size: int = 500,
    chunk_overlap: int = 100
) -> list[dict]:

    if not isinstance(extracted_document, dict):
        raise TypeError("extracted_document must be a dictionary.")

    filename = extracted_document.get("filename")
    pages = extracted_document.get("pages")

    if not isinstance(filename, str) or not filename.strip():
        raise ValueError("Document filename is required.")

    if not isinstance(pages, list) or not pages:
        raise ValueError("Document must contain extracted pages.")

    if not isinstance(document_id, str) or not document_id.strip():
        raise ValueError("document_id must be a non-empty string.")

    all_chunks = []
    global_chunk_id = 0

    for page in pages:

        page_number = page["page_number"]
        page_text = page["text"]

        page_chunks = split_document(
            {
                "source": filename,
                "text": page_text
            },
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap
        )

        for chunk in page_chunks:
            all_chunks.append({
                "document_id": document_id,
                "source": filename,
                "page_number": page_number,
                "chunk_id": global_chunk_id,
                "text": chunk["text"]
            })

            global_chunk_id += 1

    return all_chunks


def ingest_document(
    file_path: str,
    document_id: str,
    chunk_size: int = 500,
    chunk_overlap: int = 100
) -> dict:
    """
    Complete document ingestion pipeline:
    PDF extraction -> Chunking -> Embeddings -> Vector storage.
    """

    if not isinstance(document_id, str) or not document_id.strip():
        raise ValueError("document_id must be a non-empty string.")

    path = Path(file_path)

    if not path.exists() or not path.is_file():
        raise FileNotFoundError("PDF file does not exist.")

    # Step 1: Extract PDF text
    extracted_document = extract_pdf_text(str(path))

    # Step 2: Create chunks
    chunks = create_document_chunks(
        extracted_document=extracted_document,
        document_id=document_id,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap
    )

    if not chunks:
        raise ValueError("No chunks were generated from the document.")

    # Step 3: Generate embeddings
    embedded_chunks = generate_chunks_embeddings(chunks)

    # Step 4: Store chunks in ChromaDB
    stored_count = add_documents(embedded_chunks)

    # Step 5: Return ingestion summary
    return {
        "document_id": document_id,
        "filename": extracted_document["filename"],
        "total_pages": extracted_document["total_pages"],
        "extracted_pages": extracted_document["extracted_pages"],
        "total_chunks": len(chunks),
        "stored_chunks": stored_count,
        "status": "indexed"
    }


def verify_document_content(
    file_path: str,
    document_id: str
) -> dict:
    """
    Verify whether a replacement PDF matches an existing
    document's indexed chunks.

    Does not generate embeddings or modify ChromaDB.
    """

    # 1. Extract replacement PDF
    extracted_document = extract_pdf_text(file_path)

    # 2. Generate chunks using the original chunking logic
    replacement_chunks = create_document_chunks(
        extracted_document=extracted_document,
        document_id=document_id
    )

    # 3. Retrieve existing indexed chunks
    existing_chunks = get_document_chunks(document_id)

    if not existing_chunks:
        return {
            "matches": False,
            "reason": "No existing indexed chunks found."
        }

    # 4. Compare chunk counts
    if len(replacement_chunks) != len(existing_chunks):
        return {
            "matches": False,
            "reason": "Chunk count does not match.",
            "expected_chunks": len(existing_chunks),
            "received_chunks": len(replacement_chunks)
        }

    # 5. Compare actual content and page metadata
    for new_chunk, old_chunk in zip(
        replacement_chunks,
        existing_chunks
    ):
        if (
            new_chunk["chunk_id"] != old_chunk["chunk_id"]
            or new_chunk["page_number"] != old_chunk["page_number"]
            or new_chunk["text"] != old_chunk["text"]
        ):
            return {
                "matches": False,
                "reason": "Document content does not match indexed data.",
                "mismatched_chunk_id": old_chunk["chunk_id"]
            }

    return {
        "matches": True,
        "total_chunks": len(existing_chunks),
        "total_pages": extracted_document["total_pages"],
        "filename": extracted_document["filename"]
    }
