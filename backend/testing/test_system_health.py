from app.services.system_health import get_system_health


result = get_system_health()

print("\nSystem Health:")
print(result)

assert result["status"] in {
    "healthy",
    "degraded",
    "unhealthy"
}

assert "last_checked" in result
assert "services" in result
assert "sqlite" in result["services"]
assert "chromadb" in result["services"]
assert "ollama" in result["services"]
assert "document_integrity" in result
assert "storage" in result

print("\nSystem health aggregation test passed.")