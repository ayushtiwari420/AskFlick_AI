
from app.services.system_health import check_ollama_health

result = check_ollama_health()

print("Ollama health:", result)

assert result["status"] == "healthy"
assert result["provider"] == "ollama"
assert result["model"] == "qwen3:4b"
assert isinstance(result["latency_ms"], (int, float))

print("Ollama health test passed.")
