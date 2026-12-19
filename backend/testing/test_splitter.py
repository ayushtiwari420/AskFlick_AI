
import sys
from pathlib import Path
from uuid import uuid4

# Add project root to Python import path
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from app.services.pdf_info_extracter import extract_pdf_text
from app.services.ingestion import create_document_chunks


pdf_path = input("Enter PDF path: ").strip().strip('"')

# Extract PDF text
extracted_document = extract_pdf_text(pdf_path)

# Generate a temporary document ID for testing
document_id = str(uuid4())

# Create chunks
chunks = create_document_chunks(
    extracted_document=extracted_document,
    document_id=document_id,
    chunk_size=500,
    chunk_overlap=100
)

# Display results
print("\n========== INGESTION RESULTS ==========")

print("Document:", extracted_document["filename"])
print("Total pages:", extracted_document["total_pages"])
print("Extracted pages:", extracted_document["extracted_pages"])
print("Total chunks:", len(chunks))

print("\n========== CHUNK DETAILS ==========")

for chunk in chunks:
    print("\nChunk ID:", chunk["chunk_id"])
    print("Page:", chunk["page_number"])
    print("Source:", chunk["source"])
    print("Size:", len(chunk["text"]))
    print("Text:", chunk["text"][:150])

# Basic validation
assert len(chunks) > 0
assert [c["chunk_id"] for c in chunks] == list(range(len(chunks)))
assert all(c["document_id"] == document_id for c in chunks)
assert all(c["page_number"] > 0 for c in chunks)

print("\nSUCCESS: Document ingestion test passed!")
