
import sys
from pathlib import Path
from uuid import uuid4

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from app.services.pdf_info_extracter import extract_pdf_text
from app.services.ingestion import create_document_chunks
from app.services.embedding_service import generate_query_embedding, generate_chunks_embeddings
from app.services.vector_store import add_documents, search_documents


# 1. Extract PDF
pdf_path = input("Enter PDF path: ").strip().strip('"')

document = extract_pdf_text(pdf_path)

document_id = str(uuid4())

# 2. Create chunks
chunks = create_document_chunks(
    extracted_document=document,
    document_id=document_id
)

# 3. Generate embeddings
chunks = generate_chunks_embeddings(chunks)

# 4. Store in ChromaDB
stored_count = add_documents(chunks)

print("\n========== STORAGE RESULTS ==========")
print("Document ID:", document_id)
print("Chunks generated:", len(chunks))
print("Chunks stored:", stored_count)

# 5. Search the knowledge base
query = input("\nEnter your search query: ")

results = search_documents(
    query=query,
    document_id=document_id,
    top_k=3
)

print("\n========== SEARCH RESULTS ==========")

for index, result in enumerate(results, start=1):

    print(f"\nResult {index}")
    print("Source:", result["source"])
    print("Page:", result["page_number"])
    print("Chunk ID:", result["chunk_id"])
    print("Similarity:", round(result["similarity"], 4))
    print("Text:", result["text"][:300])

assert len(results) > 0
assert all(result["document_id"] == document_id for result in results)

print("\nSUCCESS: Vector storage and retrieval test passed!")
