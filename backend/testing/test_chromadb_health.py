
from app.services.system_health import check_chromadb_health

result = check_chromadb_health()

print("ChromaDB health:", result)

assert result["status"] == "healthy"
assert result["collection"] == "knowledge_base"
assert isinstance(result["total_chunks"], int)
assert "latency_ms" in result

print("ChromaDB health test passed.")
