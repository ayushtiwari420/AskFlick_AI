
import sys
from pathlib import Path
from uuid import uuid4

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from app.services.ingestion import ingest_document


pdf_path = input("Enter PDF path: ").strip().strip('"')

document_id = str(uuid4())

print("\nStarting document ingestion...")

result = ingest_document(
    file_path=pdf_path,
    document_id=document_id
)

print("\n========== INGESTION SUMMARY ==========")

for key, value in result.items():
    print(f"{key}: {value}")

assert result["status"] == "indexed"
assert result["stored_chunks"] == result["total_chunks"]

print("\nSUCCESS: Complete document ingestion!")
