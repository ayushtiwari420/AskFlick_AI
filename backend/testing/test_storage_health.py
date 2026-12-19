
from app.services.system_health import check_storage_health

result = check_storage_health()

print("Storage health:", result)

assert result["status"] == "healthy"

for key in (
    "sqlite_size_bytes",
    "chromadb_size_bytes",
    "pdf_storage_size_bytes",
    "total_storage_size_bytes"
):
    assert isinstance(result[key], int)
    assert result[key] >= 0

assert result["total_storage_size_bytes"] == (
    result["sqlite_size_bytes"]
    + result["chromadb_size_bytes"]
    + result["pdf_storage_size_bytes"]
)

print("Storage health test passed.")
