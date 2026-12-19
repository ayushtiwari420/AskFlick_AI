import sys
from pathlib import Path
from uuid import uuid4

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from app.services.pdf_info_extracter import extract_pdf_text
from app.services.ingestion import create_document_chunks
from app.services.embedding_service import generate_embeddings

pdf_path = input("Enter PDF path: ").strip().strip('"')

document = extract_pdf_text(pdf_path)

chunks = create_document_chunks(
    extracted_document=document,
    document_id=str(uuid4())
)

chunks = generate_embeddings(chunks, batch_size=16)

print("\nTotal chunks:", len(chunks))
print("Embedding dimensions:", len(chunks[0]["embedding"]))
print("First chunk:", chunks[0]["text"][:100])
print("First embedding:", chunks[0]["embedding"][:5])

assert all("embedding" in chunk for chunk in chunks)
assert all(len(chunk["embedding"]) > 0 for chunk in chunks)

print("\nSUCCESS: Embedding generation completed!")