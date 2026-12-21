
from pathlib import Path
import chromadb

from app.core.config import settings
from app.services.embedding_service import generate_query_embedding


# Persistent database location
STORAGE_PATH = settings.STORAGE_DIR / "chroma_db"

STORAGE_PATH.mkdir(parents=True, exist_ok=True)


# Initialize persistent ChromaDB client
client = chromadb.PersistentClient(
    path=str(STORAGE_PATH)
)


# Create or retrieve the collection
collection = client.get_or_create_collection(
    name="knowledge_base",
    metadata={"hnsw:space": "cosine"}
)


def add_documents(chunks: list[dict]) -> int:
    """
    Store embedded document chunks in ChromaDB.
    """

    if not isinstance(chunks, list) or not chunks:
        raise ValueError("chunks must be a non-empty list.")

    ids = []
    documents = []
    embeddings = []
    metadatas = []

    for chunk in chunks:

        required_fields = [
            "document_id",
            "source",
            "page_number",
            "chunk_id",
            "text",
            "embedding"
        ]

        for field in required_fields:
            if field not in chunk:
                raise ValueError(f"Missing chunk field: {field}")

        if not chunk["text"].strip():
            raise ValueError("Chunk text cannot be empty.")

        if not chunk["embedding"]:
            raise ValueError("Chunk embedding cannot be empty.")

        # Generate a unique ID for each chunk
        vector_id = f"{chunk['document_id']}:{chunk['chunk_id']}"

        ids.append(vector_id)
        documents.append(chunk["text"])
        embeddings.append(chunk["embedding"])

        # ChromaDB metadata supports scalar values
        metadatas.append({
            "document_id": chunk["document_id"],
            "source": chunk["source"],
            "page_number": chunk["page_number"],
            "chunk_id": chunk["chunk_id"]
        })

    # Upsert makes repeated ingestion of the same chunk IDs idempotent
    collection.upsert(
        ids=ids,
        documents=documents,
        embeddings=embeddings,
        metadatas=metadatas
    )

    return len(ids)


def search_documents(
    query: str,
    document_id: str = None,
    top_k: int = 3
) -> list[dict]:
    """
    Retrieve the most relevant document chunks.
    """

    if not isinstance(query, str) or not query.strip():
        raise ValueError("Query must be a non-empty string.")

    if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k <= 0:
        raise ValueError("top_k must be a positive integer.")

    total_chunks = collection.count()

    if total_chunks == 0:
        return []

    # Convert user query into an embedding
    query_embedding = generate_query_embedding(query)

    # Optionally restrict retrieval to one document
    where = None

    if document_id is not None:
        if not isinstance(document_id, str) or not document_id.strip():
            raise ValueError("document_id must be a non-empty string.")

        where = {"document_id": document_id}

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=min(top_k, total_chunks),
        where=where,
        include=["documents", "metadatas", "distances"]
    )

    retrieved_chunks = []

    for i, text in enumerate(results["documents"][0]):

        metadata = results["metadatas"][0][i]
        distance = results["distances"][0][i]

        retrieved_chunks.append({
            "document_id": metadata["document_id"],
            "source": metadata["source"],
            "page_number": metadata["page_number"],
            "chunk_id": metadata["chunk_id"],
            "text": text,
            "distance": float(distance),
            "similarity": float(1 - distance)
        })

    return retrieved_chunks


# This function retrieves a list of all indexed documents in the vector store, along with their metadata.

def list_documents() -> list[dict]:
    """
    Retrieve all indexed documents from ChromaDB.
    """

    total_chunks = collection.count()

    if total_chunks == 0:
        return []

    results = collection.get(
        include=["metadatas"]
    )

    documents = {}

    for metadata in results["metadatas"]:

        document_id = metadata["document_id"]

        if document_id not in documents:
            documents[document_id] = {
                "document_id": document_id,
                "filename": metadata["source"],
                "total_chunks": 0,
                "status": "indexed"
            }

        documents[document_id]["total_chunks"] += 1

    return list(documents.values())


# this function is for deleting all the chunks of a document from the vector store. 
# It takes the document_id as input and returns the number of deleted chunks.


def delete_document_chunks(document_id: str) -> int:
    """
    Delete all chunks belonging to a document from ChromaDB.
    Returns the number of deleted chunks.
    """

    if not isinstance(document_id, str) or not document_id.strip():
        raise ValueError("document_id must be a non-empty string.")

    # Find all chunks belonging to this document
    results = collection.get(
        where={"document_id": document_id},
        include=["metadatas"]
    )

    chunk_ids = results["ids"]

    # Document does not exist in the vector store
    if not chunk_ids:
        return 0

    # Delete all matching chunks
    collection.delete(ids=chunk_ids)

    return len(chunk_ids)



def get_document_chunks(document_id: str) -> list[dict]:
    """
    Retrieve all stored chunks for a specific document.
    """

    if not isinstance(document_id, str) or not document_id.strip():
        raise ValueError("document_id must be a non-empty string.")

    results = collection.get(
        where={"document_id": document_id},
        include=["documents", "metadatas"]
    )

    stored_chunks = []

    for text, metadata in zip(
        results["documents"],
        results["metadatas"]
    ):
        stored_chunks.append({
            "document_id": metadata["document_id"],
            "page_number": metadata["page_number"],
            "chunk_id": metadata["chunk_id"],
            "text": text
        })

    return sorted(
        stored_chunks,
        key=lambda chunk: chunk["chunk_id"]
    )
