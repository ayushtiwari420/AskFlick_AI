from app.services.system_health import check_sqlite_health

result = check_sqlite_health()

print(result)

assert result["status"] == "healthy"
assert "latency_ms" in result

print("SQLite health test passed.")