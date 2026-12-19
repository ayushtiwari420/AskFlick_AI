
import json
from io import BytesIO
from unittest.mock import patch

from urllib.error import URLError

from app.services.system_health import check_ollama_health

import socket

class MockResponse:
    def __init__(self, payload):
        self.payload = payload
        self.status = 200

    def __enter__(self):
        return self

    def __exit__(self, *args):
        pass

    def read(self):
        return json.dumps(self.payload).encode("utf-8")


# TEST 1: Ollama server unavailable
with patch(
    "app.services.system_health.urlopen",
    side_effect=URLError("Connection refused")
):
    result = check_ollama_health()

    print("Server unavailable:", result)

    assert result["status"] == "unhealthy"
    assert "unavailable" in result["message"].lower()

print("Server unavailable test passed.")


# TEST 2: Configured model missing
with patch(
    "app.services.system_health.urlopen",
    return_value=MockResponse({
        "models": [
            {"name": "llama3:8b"}
        ]
    })
):
    result = check_ollama_health()

    print("Model missing:", result)

    assert result["status"] == "unhealthy"
    assert result["model"] == "qwen3:4b"

print("Model missing test passed.")


# TEST 3: Invalid JSON response
class InvalidResponse(MockResponse):
    def read(self):
        return b"invalid-json"


with patch(
    "app.services.system_health.urlopen",
    return_value=InvalidResponse({})
):
    result = check_ollama_health()

    print("Invalid response:", result)

    assert result["status"] == "unhealthy"
    assert "invalid" in result["message"].lower()

print("Invalid response test passed.")

print("All Ollama failure tests passed.")


# TEST 4: Ollama request timeout

with patch(
    "app.services.system_health.urlopen",
    side_effect=socket.timeout("Request timed out")
) as mock_urlopen:

    result = check_ollama_health()

    print("Request timeout:", result)

    assert result["status"] == "unhealthy"
    assert "timed out" in result["message"].lower()

    mock_urlopen.assert_called_once()

print("Request timeout test passed.")