from pathlib import Path
from typing import Callable

from app.core.config import get_settings
from app.services.pdf_info_extracter import extract_pdf_text
from app.services.text_splitter import (
    split_document,
    split_document_parent_child,
    split_document_semantic,
)
from app.services.embedding_service import generate_chunks_embeddings
from app.services.index_sync import sync_lexical_index_for_document
from app.services.vector_store import (
    add_documents,
    delete_document_chunks,
    get_document_chunks,
)



def _default_sentence_embed_fn(texts: list[str]) -> list[list[float]]:
    temp_chunks = [{"text": t} for t in texts]
    embedded = generate_chunks_embeddings(temp_chunks)
    return [item["embedding"] for item in embedded]


def create_document_chunks(
    extracted_document: dict,
    document_id: str,
    chunk_size: int = 500,
    chunk_overlap: int = 100,
    *,
    chunking_strategy: str = "recursive",
    parent_chunk_size: int = 1200,
    parent_chunk_overlap: int = 150,
    child_chunk_size: int = 300,
    child_chunk_overlap: int = 50,
    semantic_threshold: float = 0.75,
    embed_fn: Callable[[list[str]], list[list[float]]] | None = None,
    return_parents: bool = False,
) -> list[dict] | tuple[list[dict], list[dict]]:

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
    all_parents = []
    global_chunk_id = 0

    for page in pages:

        page_number = page["page_number"]
        page_text = page["text"]

        if chunking_strategy == "parent_child":
            page_children, page_parents = split_document_parent_child(
                {"source": filename, "text": page_text},
                parent_chunk_size=parent_chunk_size,
                parent_chunk_overlap=parent_chunk_overlap,
                child_chunk_size=child_chunk_size,
                child_chunk_overlap=child_chunk_overlap,
                parent_id_prefix=f"p{page_number}_",
            )
            for parent in page_parents:
                all_parents.append(
                    {
                        "document_id": document_id,
                        "source": filename,
                        "page_number": page_number,
                        "parent_chunk_id": parent["parent_chunk_id"],
                        "text": parent["text"],
                    }
                )
            for chunk in page_children:
                all_chunks.append(
                    {
                        "document_id": document_id,
                        "source": filename,
                        "page_number": page_number,
                        "chunk_id": global_chunk_id,
                        "parent_chunk_id": chunk["parent_chunk_id"],
                        "text": chunk["text"],
                    }
                )
                global_chunk_id += 1
        elif chunking_strategy == "semantic":
            active_embed_fn = embed_fn or _default_sentence_embed_fn
            page_chunks = split_document_semantic(
                {"source": filename, "text": page_text},
                embed_fn=active_embed_fn,
                similarity_threshold=semantic_threshold,
                max_chunk_size=max(chunk_size, 500),
            )
            for chunk in page_chunks:
                all_chunks.append(
                    {
                        "document_id": document_id,
                        "source": filename,
                        "page_number": page_number,
                        "chunk_id": global_chunk_id,
                        "text": chunk["text"],
                    }
                )
                global_chunk_id += 1
        else:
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

    if return_parents:
        return all_chunks, all_parents
    return all_chunks


def ingest_document(
    file_path: str,
    document_id: str,
    chunk_size: int = 500,
    chunk_overlap: int = 100,
    *,
    chunking_strategy: str | None = None,
) -> dict:
    """
    Complete document ingestion pipeline:
    PDF extraction -> Chunking -> Embeddings -> Vector storage -> Lexical FTS5 sync.
    """

    if not isinstance(document_id, str) or not document_id.strip():
        raise ValueError("document_id must be a non-empty string.")

    path = Path(file_path)

    if not path.exists() or not path.is_file():
        raise FileNotFoundError("PDF file does not exist.")

    cfg = get_settings()
    active_strategy = chunking_strategy or cfg.CHUNKING_STRATEGY

    # Step 1: Extract PDF text
    extracted_document = extract_pdf_text(str(path))

    # Step 2: Create chunks
    chunks_result = create_document_chunks(
        extracted_document=extracted_document,
        document_id=document_id,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        chunking_strategy=active_strategy,
        parent_chunk_size=cfg.PARENT_CHUNK_SIZE,
        parent_chunk_overlap=cfg.PARENT_CHUNK_OVERLAP,
        child_chunk_size=cfg.CHILD_CHUNK_SIZE,
        child_chunk_overlap=cfg.CHILD_CHUNK_OVERLAP,
        semantic_threshold=cfg.SEMANTIC_CHUNKING_THRESHOLD,
        return_parents=True,
    )
    chunks, parent_chunks = chunks_result

    if not chunks:
        raise ValueError("No chunks were generated from the document.")

    # Step 3: Generate embeddings
    embedded_chunks = generate_chunks_embeddings(chunks)

    # Step 4: Store chunks in ChromaDB
    stored_count = add_documents(embedded_chunks)

    # Step 5: Synchronize lexical FTS5 index (clean up vector store if lexical sync fails)
    try:
        sync_lexical_index_for_document(
            document_id=document_id,
            filename=extracted_document["filename"],
            chunks=chunks,
            parent_chunks=parent_chunks or None,
            chunking_strategy=active_strategy,
            chunking_version="v1",
            vector_status="synced",
        )
    except Exception:
        try:
            delete_document_chunks(document_id)
        except Exception:
            pass
        raise

    # Step 6: Return ingestion summary
    return {
        "document_id": document_id,
        "filename": extracted_document["filename"],
        "total_pages": extracted_document["total_pages"],
        "extracted_pages": extracted_document["extracted_pages"],
        "total_chunks": len(chunks),
        "stored_chunks": stored_count,
        "chunking_strategy": active_strategy,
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
