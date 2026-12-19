
from app.services.system_health import check_document_integrity

result = check_document_integrity()

print("Document integrity:", result)

assert result["status"] in (
    "healthy",
    "degraded",
    "unhealthy"
)

if result["status"] != "unhealthy":
    assert "total_documents" in result
    assert "indexed_documents" in result
    assert "failed_documents" in result
    assert "integrity_issues" in result
    assert "issues" in result

print("Document integrity test passed.")
