import asyncio
import json
import os
import sys
import tempfile
import unittest
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch
from urllib.error import HTTPError, URLError

import httpx
from openai import (
    APIConnectionError,
    APITimeoutError,
    AuthenticationError,
    NotFoundError,
    RateLimitError,
)
from pydantic import ValidationError

TESTING_DIR = Path(__file__).resolve().parent
BACKEND_DIR = TESTING_DIR.parent
PROJECT_ROOT = BACKEND_DIR.parent
for path in (str(PROJECT_ROOT), str(BACKEND_DIR)):
    if path not in sys.path:
        sys.path.insert(0, path)

from app.agent.model_adapter import ModelAdapter
from app.core.config import Settings
from app.core.errors import (
    ModelAuthenticationError,
    ModelConnectionError,
    ModelNotFoundError,
    ModelRateLimitError,
    ModelResponseError,
    ModelTimeoutError,
)
from app.core.model_clients import close_model_clients, init_model_clients
from app.main import app as fastapi_app
import app.api.chat as chat_mod
import app.services.embedding_service as embedding_service
import app.services.llm_service as llm_service
import app.services.system_health as system_health


def _make_httpx_request() -> httpx.Request:
    return httpx.Request("POST", "https://example.invalid/v1/chat/completions")


def _make_httpx_response(status_code: int) -> httpx.Response:
    return httpx.Response(status_code=status_code, request=_make_httpx_request())


def _make_chunk(text: str, finish_reason: str | None = None):
    return SimpleNamespace(
        choices=[
            SimpleNamespace(
                delta=SimpleNamespace(content=text),
                finish_reason=finish_reason,
            )
        ]
    )


class FakeAsyncStream:
    def __init__(
        self,
        tokens: list[str],
        fail_after: int | None = None,
        finish_reason: str | None = None,
    ):
        self._tokens = list(tokens)
        self._index = 0
        self._fail_after = fail_after
        self._finish_reason = finish_reason
        self.closed = False

    def __aiter__(self):
        return self

    async def __anext__(self):
        if self._fail_after is not None and self._index >= self._fail_after:
            raise APIConnectionError(request=_make_httpx_request())
        if self._index >= len(self._tokens):
            raise StopAsyncIteration
        token = self._tokens[self._index]
        is_last = self._index == len(self._tokens) - 1
        self._index += 1
        return _make_chunk(token, finish_reason=self._finish_reason if is_last else None)

    async def close(self):
        self.closed = True


class FakeHTTPResponse:
    def __init__(self, payload: dict, status: int = 200):
        self.payload = payload
        self.status = status

    def __enter__(self):
        return self

    def __exit__(self, *args):
        pass

    def read(self):
        return json.dumps(self.payload).encode("utf-8")


class ConfigurationTests(unittest.TestCase):
    def test_local_ollama_config(self):
        cfg = Settings(
            _env_file=None,
            LLM_PROVIDER="ollama",
            LLM_BASE_URL="http://localhost:11434/v1",
            LLM_API_KEY="ollama",
            LLM_MODEL="qwen3:4b",
            EMBEDDING_PROVIDER="ollama",
            EMBEDDING_BASE_URL="http://localhost:11434/v1",
            EMBEDDING_API_KEY="ollama",
            EMBEDDING_MODEL="nomic-embed-text:latest",
        )
        self.assertEqual(cfg.LLM_PROVIDER, "ollama")
        self.assertEqual(cfg.LLM_BASE_URL, "http://localhost:11434/v1")
        self.assertEqual(cfg.EMBEDDING_MODEL, "nomic-embed-text:latest")
        self.assertEqual(cfg.APP_ENV, "development")

    def test_cloud_vllm_and_independent_embedding_config(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            cfg = Settings(
                _env_file=None,
                APP_ENV="production",
                STORAGE_DIR=tmpdir,
                CORS_ORIGINS="https://askflick.app, https://admin.askflick.app",
                LLM_PROVIDER="vllm",
                LLM_BASE_URL="https://api.runpod.ai/v2/abc123/openai/v1/",
                LLM_API_KEY="rp-secret-key",
                LLM_MODEL="Qwen/Qwen2.5-7B-Instruct",
                LLM_TIMEOUT=90,
                EMBEDDING_PROVIDER="ollama",
                EMBEDDING_BASE_URL="http://127.0.0.1:11434/v1",
                EMBEDDING_API_KEY="ollama",
                EMBEDDING_MODEL="nomic-embed-text:latest",
                EMBEDDING_TIMEOUT=45,
            )
            self.assertEqual(cfg.APP_ENV, "production")
            self.assertEqual(cfg.STORAGE_DIR, Path(tmpdir))
            self.assertEqual(
                cfg.CORS_ORIGINS,
                ["https://askflick.app", "https://admin.askflick.app"],
            )
            self.assertEqual(cfg.LLM_PROVIDER, "vllm")
            self.assertEqual(
                cfg.LLM_BASE_URL, "https://api.runpod.ai/v2/abc123/openai/v1"
            )
            self.assertEqual(cfg.EMBEDDING_PROVIDER, "ollama")
            self.assertNotEqual(cfg.LLM_BASE_URL, cfg.EMBEDDING_BASE_URL)
            self.assertEqual(cfg.LLM_TIMEOUT, 90.0)
            self.assertEqual(cfg.EMBEDDING_TIMEOUT, 45.0)

    def test_backward_compatibility_legacy_env_vars(self):
        cfg = Settings(
            _env_file=None,
            base_url="http://localhost:11434/v1",
            API_KEY="ollama",
            model_name="qwen3:4b",
            EMBED_MODEL="nomic-embed-text:latest",
        )
        self.assertEqual(cfg.LLM_BASE_URL, "http://localhost:11434/v1")
        self.assertEqual(cfg.LLM_API_KEY, "ollama")
        self.assertEqual(cfg.LLM_MODEL, "qwen3:4b")
        self.assertEqual(cfg.EMBEDDING_BASE_URL, "http://localhost:11434/v1")
        self.assertEqual(cfg.EMBEDDING_MODEL, "nomic-embed-text:latest")

    def test_cloud_provider_requires_api_key_and_valid_url(self):
        with self.assertRaises(ValidationError):
            Settings(
                _env_file=None,
                LLM_PROVIDER="vllm",
                LLM_BASE_URL="https://vllm.example.com/v1",
                LLM_MODEL="Qwen/Qwen2.5-7B-Instruct",
                EMBEDDING_MODEL="nomic-embed-text:latest",
            )
        with self.assertRaises(ValidationError):
            Settings(
                _env_file=None,
                LLM_PROVIDER="vllm",
                LLM_BASE_URL="ftp://invalid-scheme",
                LLM_API_KEY="secret",
                LLM_MODEL="Qwen/Qwen2.5-7B-Instruct",
                EMBEDDING_MODEL="nomic-embed-text:latest",
            )


class ClientLifecycleAndServiceTests(unittest.TestCase):
    def test_client_lifecycle_init_and_close(self):
        cfg = Settings(
            _env_file=None,
            LLM_PROVIDER="vllm",
            LLM_BASE_URL="https://vllm.example.com/v1",
            LLM_API_KEY="test-key",
            LLM_MODEL="Qwen/Qwen2.5-7B-Instruct",
            EMBEDDING_PROVIDER="ollama",
            EMBEDDING_BASE_URL="http://localhost:11434/v1",
            EMBEDDING_API_KEY="ollama",
            EMBEDDING_MODEL="nomic-embed-text:latest",
        )
        init_model_clients(cfg)
        asyncio.run(close_model_clients())
        # Re-initialize default clients for subsequent tests in the same process
        init_model_clients()

    def test_sync_chat_request_and_citations(self):
        fake_chunks = [
            {
                "document_id": "d1",
                "source": "architecture.pdf",
                "page_number": 3,
                "chunk_id": 2,
                "text": "AskFlick uses ChromaDB for vector search.",
                "similarity": 0.92,
            }
        ]
        mock_completion = SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(
                        content="AskFlick uses ChromaDB [Source 1]."
                    )
                )
            ],
            usage=SimpleNamespace(
                prompt_tokens=20, completion_tokens=8, total_tokens=28
            ),
        )
        with (
            patch.object(chat_mod, "search_documents", return_value=fake_chunks),
            patch.object(
                llm_service.client.chat.completions,
                "create",
                return_value=mock_completion,
            ),
        ):
            res = chat_mod.chat_with_documents(
                chat_mod.ChatRequest(query="What vector DB does AskFlick use?")
            )
        self.assertEqual(res["answer"], "AskFlick uses ChromaDB [Source 1].")
        self.assertEqual(res["total_sources"], 1)
        self.assertEqual(res["sources"][0]["source_id"], 1)
        self.assertEqual(res["sources"][0]["filename"], "architecture.pdf")

    def test_sse_streaming_and_cancellation(self):
        fake_chunks = [
            {
                "document_id": "d1",
                "source": "guide.pdf",
                "page_number": 1,
                "chunk_id": 0,
                "text": "RunPod hosts vLLM.",
                "similarity": 0.9,
            }
        ]
        fake_stream = FakeAsyncStream(["RunPod ", "hosts ", "vLLM."])
        mock_create = AsyncMock(return_value=fake_stream)

        class NeverDisconnectRequest:
            async def is_disconnected(self) -> bool:
                return False

        async def run():
            collected = []
            with (
                patch.object(chat_mod, "search_documents", return_value=fake_chunks),
                patch.object(
                    llm_service.async_client.chat.completions,
                    "create",
                    mock_create,
                ),
            ):
                response = await chat_mod.chat_with_documents_stream(
                    chat_mod.ChatRequest(query="Where is vLLM hosted?"),
                    NeverDisconnectRequest(),
                )
                async for chunk in response.body_iterator:
                    collected.append(chunk)
            return collected

        chunks = asyncio.run(run())
        joined = "".join(chunks)
        self.assertIn("event: sources", joined)
        self.assertIn("event: token", joined)
        self.assertIn("event: done", joined)
        self.assertIn("RunPod hosts vLLM.", joined)
        self.assertTrue(fake_stream.closed)

    def test_interrupted_async_stream_raises_sanitized_error_and_closes(self):
        fake_stream = FakeAsyncStream(["Partial "], fail_after=1)
        mock_create = AsyncMock(return_value=fake_stream)

        async def run():
            with patch.object(
                llm_service.async_client.chat.completions,
                "create",
                mock_create,
            ):
                async for _ in llm_service.async_stream_answer("Q?", "Secret context"):
                    pass

        with self.assertRaises(ModelConnectionError) as ctx:
            asyncio.run(run())
        self.assertTrue(fake_stream.closed)
        self.assertNotIn("Secret context", str(ctx.exception))


class FailureHandlingTests(unittest.TestCase):
    def test_llm_provider_failures_are_sanitized(self):
        cases = [
            (
                APIConnectionError(request=_make_httpx_request()),
                ModelConnectionError,
            ),
            (
                AuthenticationError(
                    "Invalid key sk-secret-123",
                    response=_make_httpx_response(401),
                    body=None,
                ),
                ModelAuthenticationError,
            ),
            (
                NotFoundError(
                    "Model missing",
                    response=_make_httpx_response(404),
                    body=None,
                ),
                ModelNotFoundError,
            ),
            (
                RateLimitError(
                    "Rate limit exceeded",
                    response=_make_httpx_response(429),
                    body=None,
                ),
                ModelRateLimitError,
            ),
            (
                APITimeoutError(request=_make_httpx_request()),
                ModelTimeoutError,
            ),
        ]

        for sdk_exc, expected_cls in cases:
            with patch.object(
                llm_service.client.chat.completions,
                "create",
                side_effect=sdk_exc,
            ):
                with self.assertRaises(expected_cls) as ctx:
                    llm_service.generate_answer("Question?", "Sensitive doc text")
                self.assertNotIn("sk-secret-123", str(ctx.exception))
                self.assertNotIn("Sensitive doc text", str(ctx.exception))

    def test_empty_model_response_raises_model_response_error(self):
        empty_completion = SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content="   "))],
            usage=None,
        )
        with patch.object(
            llm_service.client.chat.completions,
            "create",
            return_value=empty_completion,
        ):
            with self.assertRaises(ModelResponseError):
                llm_service.generate_answer("Question?", "Context")

        mock_adapter_client = MagicMock()
        mock_adapter_client.chat.completions.create.return_value = empty_completion
        with self.assertRaises(ModelResponseError):
            ModelAdapter(client=mock_adapter_client).generate(
                [{"role": "user", "content": "Hello"}]
            )

    def test_invalid_embedding_responses(self):
        # Empty data
        with patch.object(
            embedding_service.client.embeddings,
            "create",
            return_value=SimpleNamespace(data=[]),
        ):
            with self.assertRaises(ModelResponseError):
                embedding_service.generate_query_embedding("hello")

        # Count mismatch in batch
        with patch.object(
            embedding_service.client.embeddings,
            "create",
            return_value=SimpleNamespace(
                data=[SimpleNamespace(index=0, embedding=[0.1, 0.2])]
            ),
        ):
            with self.assertRaises(ModelResponseError):
                embedding_service.generate_chunks_embeddings(
                    [{"text": "one"}, {"text": "two"}],
                    batch_size=2,
                )

        # Non-numeric embedding vector
        with patch.object(
            embedding_service.client.embeddings,
            "create",
            return_value=SimpleNamespace(
                data=[SimpleNamespace(index=0, embedding=["bad"])]
            ),
        ):
            with self.assertRaises(ModelResponseError):
                embedding_service.generate_query_embedding("hello")


class SystemHealthTests(unittest.TestCase):
    def test_vllm_health_distinguishes_availability_and_readiness(self):
        # Available endpoint, model ready
        with patch.object(
            system_health,
            "urlopen",
            return_value=FakeHTTPResponse(
                {"data": [{"id": "Qwen/Qwen2.5-7B-Instruct"}]}
            ),
        ):
            ready = system_health.check_provider_health(
                provider="vllm",
                base_url="https://vllm.example.com/v1",
                model_name="Qwen/Qwen2.5-7B-Instruct",
                api_key="secret-key",
            )
        self.assertEqual(ready["status"], "healthy")
        self.assertTrue(ready["available"])
        self.assertTrue(ready["ready"])
        self.assertNotIn("secret-key", json.dumps(ready))

        # Available endpoint, model NOT loaded
        with patch.object(
            system_health,
            "urlopen",
            return_value=FakeHTTPResponse({"data": [{"id": "other-model"}]}),
        ):
            not_ready = system_health.check_provider_health(
                provider="vllm",
                base_url="https://vllm.example.com/v1",
                model_name="Qwen/Qwen2.5-7B-Instruct",
                api_key="secret-key",
            )
        self.assertEqual(not_ready["status"], "unhealthy")
        self.assertTrue(not_ready["available"])
        self.assertFalse(not_ready["ready"])

        # Unavailable endpoint
        with patch.object(
            system_health,
            "urlopen",
            side_effect=URLError("Connection refused"),
        ):
            down = system_health.check_provider_health(
                provider="vllm",
                base_url="https://vllm.example.com/v1",
                model_name="Qwen/Qwen2.5-7B-Instruct",
                api_key="secret-key",
            )
        self.assertEqual(down["status"], "unhealthy")
        self.assertFalse(down["available"])
        self.assertFalse(down["ready"])

        # Invalid credentials
        with patch.object(
            system_health,
            "urlopen",
            side_effect=HTTPError(
                url="https://vllm.example.com/v1/models",
                code=401,
                msg="Unauthorized",
                hdrs=None,
                fp=BytesIO(b""),
            ),
        ):
            unauth = system_health.check_provider_health(
                provider="vllm",
                base_url="https://vllm.example.com/v1",
                model_name="Qwen/Qwen2.5-7B-Instruct",
                api_key="bad-key",
            )
        self.assertEqual(unauth["status"], "unhealthy")
        self.assertTrue(unauth["available"])
        self.assertFalse(unauth["ready"])
        self.assertNotIn("bad-key", json.dumps(unauth))

    def test_system_health_router_registered_and_payload_compatible(self):
        from fastapi.testclient import TestClient

        with (
            patch.object(
                system_health,
                "check_sqlite_health",
                return_value={"status": "healthy", "latency_ms": 1.0},
            ),
            patch.object(
                system_health,
                "check_chromadb_health",
                return_value={"status": "healthy", "total_chunks": 5, "latency_ms": 1.5},
            ),
            patch.object(
                system_health,
                "check_llm_health",
                return_value={
                    "status": "healthy",
                    "available": True,
                    "ready": True,
                    "provider": "vllm",
                    "model": "Qwen/Qwen2.5-7B-Instruct",
                    "latency_ms": 12.0,
                },
            ),
            patch.object(
                system_health,
                "check_embedding_health",
                return_value={
                    "status": "healthy",
                    "available": True,
                    "ready": True,
                    "provider": "ollama",
                    "model": "nomic-embed-text:latest",
                    "latency_ms": 5.0,
                },
            ),
            patch.object(
                system_health,
                "check_document_integrity",
                return_value={
                    "status": "healthy",
                    "total_documents": 1,
                    "indexed_documents": 1,
                    "failed_documents": 0,
                    "integrity_issues": 0,
                    "issues": [],
                },
            ),
            patch.object(
                system_health,
                "check_storage_health",
                return_value={"status": "healthy", "total_storage_size_bytes": 100},
            ),
        ):
            with TestClient(fastapi_app) as test_client:
                resp = test_client.get("/system/health")
                self.assertEqual(resp.status_code, 200)
                payload = resp.json()

        self.assertEqual(payload["status"], "healthy")
        self.assertIn("llm", payload["services"])
        self.assertIn("embedding", payload["services"])
        self.assertIn("ollama", payload["services"])
        self.assertEqual(payload["services"]["llm"]["provider"], "vllm")
        self.assertEqual(payload["services"]["embedding"]["provider"], "ollama")


class OpenRouterIntegrationTests(unittest.TestCase):
    def test_openrouter_config_with_ollama_embeddings(self):
        cfg = Settings(
            _env_file=None,
            LLM_PROVIDER="openai_compatible",
            LLM_BASE_URL="https://openrouter.ai/api/v1",
            LLM_API_KEY="or-test-key",
            LLM_MODEL="openrouter/free",
            LLM_TIMEOUT=120,
            EMBEDDING_PROVIDER="ollama",
            EMBEDDING_BASE_URL="http://localhost:11434/v1",
            EMBEDDING_API_KEY="ollama",
            EMBEDDING_MODEL="nomic-embed-text:latest",
        )
        self.assertEqual(cfg.LLM_PROVIDER, "openai_compatible")
        self.assertEqual(cfg.LLM_BASE_URL, "https://openrouter.ai/api/v1")
        self.assertEqual(cfg.LLM_MODEL, "openrouter/free")
        self.assertEqual(cfg.LLM_TIMEOUT, 120.0)
        self.assertEqual(cfg.EMBEDDING_PROVIDER, "ollama")

    def test_truncated_sync_and_stream_responses_raise_error(self):
        truncated_completion = SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(content="Partial answer"),
                    finish_reason="length",
                )
            ],
            usage=None,
        )
        with patch.object(
            llm_service.client.chat.completions,
            "create",
            return_value=truncated_completion,
        ):
            with self.assertRaises(ModelResponseError):
                llm_service.generate_answer("Question?", "Context")

        mock_adapter_client = MagicMock()
        mock_adapter_client.chat.completions.create.return_value = truncated_completion
        with self.assertRaises(ModelResponseError):
            ModelAdapter(client=mock_adapter_client).generate(
                [{"role": "user", "content": "Hello"}]
            )

        truncated_stream = FakeAsyncStream(["Partial "], finish_reason="length")
        mock_create = AsyncMock(return_value=truncated_stream)

        async def run_truncated_stream():
            with patch.object(
                llm_service.async_client.chat.completions,
                "create",
                mock_create,
            ):
                async for _ in llm_service.async_stream_answer("Q?", "Context"):
                    pass

        with self.assertRaises(ModelResponseError):
            asyncio.run(run_truncated_stream())
        self.assertTrue(truncated_stream.closed)

    def test_openrouter_dynamic_router_health_distinguishes_availability_and_readiness(self):
        def fake_urlopen_ready(req, timeout=5):
            if req.full_url.endswith("/models"):
                return FakeHTTPResponse({"data": [{"id": "openrouter/free"}]})
            if req.full_url.endswith("/auth/key"):
                return FakeHTTPResponse({"data": {"is_free_tier": True}})
            raise AssertionError(f"Unexpected URL: {req.full_url}")

        with patch.object(system_health, "urlopen", side_effect=fake_urlopen_ready):
            ready = system_health.check_provider_health(
                provider="openai_compatible",
                base_url="https://openrouter.ai/api/v1",
                model_name="openrouter/free",
                api_key="or-secret-key",
            )
        self.assertEqual(ready["status"], "healthy")
        self.assertTrue(ready["available"])
        self.assertTrue(ready["model_discovered"])
        self.assertTrue(ready["ready"])
        self.assertTrue(ready["dynamic_router"])
        self.assertEqual(ready["inference_readiness"], "ready_via_router")
        self.assertNotIn("or-secret-key", json.dumps(ready))

        # Invalid API key: /models succeeds (200) but /auth/key returns 401
        def fake_urlopen_auth_fail(req, timeout=5):
            if req.full_url.endswith("/models"):
                return FakeHTTPResponse({"data": [{"id": "openrouter/free"}]})
            if req.full_url.endswith("/auth/key"):
                raise HTTPError(
                    url=req.full_url,
                    code=401,
                    msg="Unauthorized",
                    hdrs=None,
                    fp=BytesIO(b""),
                )
            raise AssertionError(f"Unexpected URL: {req.full_url}")

        with patch.object(system_health, "urlopen", side_effect=fake_urlopen_auth_fail):
            unauth = system_health.check_provider_health(
                provider="openai_compatible",
                base_url="https://openrouter.ai/api/v1",
                model_name="openrouter/free",
                api_key="bad-or-key",
            )
        self.assertEqual(unauth["status"], "unhealthy")
        self.assertTrue(unauth["available"])
        self.assertTrue(unauth["model_discovered"])
        self.assertFalse(unauth["ready"])
        self.assertEqual(unauth["inference_readiness"], "unavailable")
        self.assertNotIn("bad-or-key", json.dumps(unauth))

        # Key verification unreachable -> degraded (endpoint available, readiness unverified)
        def fake_urlopen_key_timeout(req, timeout=5):
            if req.full_url.endswith("/models"):
                return FakeHTTPResponse({"data": [{"id": "openrouter/free"}]})
            if req.full_url.endswith("/auth/key"):
                raise URLError("timed out")
            raise AssertionError(f"Unexpected URL: {req.full_url}")

        with patch.object(system_health, "urlopen", side_effect=fake_urlopen_key_timeout):
            degraded = system_health.check_provider_health(
                provider="openai_compatible",
                base_url="https://openrouter.ai/api/v1",
                model_name="openrouter/free",
                api_key="or-secret-key",
            )
        self.assertEqual(degraded["status"], "degraded")
        self.assertTrue(degraded["available"])
        self.assertFalse(degraded["ready"])
        self.assertEqual(degraded["inference_readiness"], "unverified")


if __name__ == "__main__":
    unittest.main(verbosity=2)
