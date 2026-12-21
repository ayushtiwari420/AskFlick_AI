"""Backend integration tests for AskFlick Agentic RAG, FastAPI /agents/run, and RAG regression."""

from __future__ import annotations

import json
import sys
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch
from uuid import uuid4

from fastapi.testclient import TestClient
import httpx
from langchain_core.messages import AIMessage, ToolMessage

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.agent.agent_runtime import run_agent_rag  # noqa: E402
from app.agent.agent_state import _merge_sources  # noqa: E402
from app.agent.tool_registry import ToolRegistry, execute_document_search  # noqa: E402
from app.core.config import Settings  # noqa: E402
from app.core.errors import (  # noqa: E402
    ModelConnectionError,
    ModelRateLimitError,
    ModelResponseError,
    ModelTimeoutError,
    translate_provider_error,
)
from app.core.model_clients import (  # noqa: E402
    DEFAULT_AGENT_FREE_MODEL,
    create_agent_chat_model,
    resolve_agent_model_name,
)
from app.main import app  # noqa: E402


class ScriptedChatModel:
    """Deterministic mock chat model supporting bind_tools() and scripted responses."""

    def __init__(self, responder):
        self._responder = responder
        self.invocations: list[list[Any]] = []

    def bind_tools(self, tools):
        return self

    def invoke(self, messages):
        self.invocations.append(list(messages))
        return self._responder(messages, len(self.invocations))


class TestAgentStateAndRegistry(unittest.TestCase):
    """Tests for AgentState reducers, ToolRegistry scope, and unauthorized tool blocking."""

    def test_merge_sources_deduplicates_concurrent_results(self):
        existing = [{"document_id": "d1", "chunk_id": 0, "filename": "a.pdf"}]
        incoming = [
            {"document_id": "d1", "chunk_id": 0, "filename": "a.pdf"},
            {"document_id": "d1", "chunk_id": 1, "filename": "a.pdf"},
        ]
        merged = _merge_sources(existing, incoming)
        self.assertEqual(len(merged), 2)
        self.assertEqual([m["chunk_id"] for m in merged], [0, 1])

    def test_registry_blocks_unauthorized_tools(self):
        registry = ToolRegistry()
        self.assertTrue(registry.is_authorized("search_documents_tool"))
        self.assertTrue(registry.is_authorized("add"))
        self.assertFalse(registry.is_authorized("exec_shell"))
        unauthorized = registry.find_unauthorized_calls(
            [{"name": "exec_shell", "args": {}, "id": "c1"}]
        )
        self.assertEqual(len(unauthorized), 1)

    def test_scope_enforcement_rejects_out_of_scope_document(self):
        search_mock = MagicMock()
        res = json.loads(
            execute_document_search(
                query="revenue",
                document_id="doc-forbidden",
                allowed_document_ids={"doc-allowed"},
                search_fn=search_mock,
            )
        )
        self.assertEqual(res["status"], "error")
        self.assertEqual(res["error_type"], "scope_violation")
        search_mock.assert_not_called()

    def test_resolve_agent_model_blocks_paid_model_default(self):
        cfg = Settings(
            LLM_PROVIDER="openai_compatible",
            LLM_BASE_URL="https://openrouter.ai/api/v1",
            LLM_API_KEY="test-key",
            LLM_MODEL="openai/gpt-4o",
            AGENT_LLM_MODEL="anthropic/claude-3.5-sonnet",
            EMBEDDING_PROVIDER="ollama",
            EMBEDDING_MODEL="nomic-embed-text:latest",
        )
        self.assertEqual(resolve_agent_model_name(cfg), DEFAULT_AGENT_FREE_MODEL)


class TestOpenRouterTimeoutRetryAndErrors(unittest.TestCase):
    """Tests for timeout unit conversion, retry disabling, and SDK/transport error mapping."""

    def test_create_agent_chat_model_converts_seconds_to_ms_and_disables_retries(self):
        cfg = Settings(
            LLM_PROVIDER="openai_compatible",
            LLM_BASE_URL="https://openrouter.ai/api/v1",
            LLM_API_KEY="sk-or-v1-test-secret",
            LLM_MODEL="openrouter/free",
            AGENT_LLM_MODEL="nvidia/nemotron-3.5-super-vl:free",
            AGENT_LLM_TIMEOUT=30.0,
            EMBEDDING_PROVIDER="ollama",
            EMBEDDING_MODEL="nomic-embed-text:latest",
        )
        chat_model = create_agent_chat_model(cfg)
        sdk_cfg = chat_model.client.sdk_configuration

        self.assertEqual(chat_model.model_name, "nvidia/nemotron-3.5-super-vl:free")
        self.assertEqual(sdk_cfg.timeout_ms, 30000)
        self.assertIsNotNone(sdk_cfg.retry_config)
        self.assertEqual(sdk_cfg.retry_config.strategy, "none")
        self.assertFalse(sdk_cfg.retry_config.retry_connection_errors)

    def test_provider_error_mapping_for_429_503_504_502(self):
        class TooManyRequestsResponseError(Exception):
            status_code = 429

        class ServiceUnavailableResponseError(Exception):
            status_code = 503

        class BadGatewayResponseError(Exception):
            status_code = 502

        err_429 = translate_provider_error(TooManyRequestsResponseError("rate limited"))
        self.assertIsInstance(err_429, ModelRateLimitError)
        self.assertEqual(err_429.status_code, 429)

        err_503 = translate_provider_error(ServiceUnavailableResponseError("unavailable"))
        self.assertIsInstance(err_503, ModelConnectionError)
        self.assertEqual(err_503.status_code, 503)

        err_net = translate_provider_error(httpx.ConnectError("connection refused"))
        self.assertIsInstance(err_net, ModelConnectionError)
        self.assertEqual(err_net.status_code, 503)

        err_timeout = translate_provider_error(httpx.ReadTimeout("timed out"))
        self.assertIsInstance(err_timeout, ModelTimeoutError)
        self.assertEqual(err_timeout.status_code, 504)

        err_502 = translate_provider_error(BadGatewayResponseError("bad gateway"))
        self.assertIsInstance(err_502, ModelResponseError)
        self.assertEqual(err_502.status_code, 502)

    def test_execution_deadline_stops_graph_gracefully(self):
        cfg = Settings(
            LLM_PROVIDER="openai_compatible",
            LLM_BASE_URL="https://openrouter.ai/api/v1",
            LLM_API_KEY="sk-or-v1-test-secret",
            LLM_MODEL="openrouter/free",
            AGENT_EXECUTION_DEADLINE_SECONDS=0.05,
            EMBEDDING_PROVIDER="ollama",
            EMBEDDING_MODEL="nomic-embed-text:latest",
        )

        def slow_responder(msgs, step):
            import time

            time.sleep(0.08)
            return AIMessage(
                content="",
                tool_calls=[{"name": "add", "args": {"a": 1, "b": 2}, "id": f"c_{step}"}],
            )

        res = run_agent_rag(
            "Slow loop",
            cfg=cfg,
            llm=ScriptedChatModel(slow_responder),
            search_fn=MagicMock(),
        )
        self.assertEqual(res["status"], "limit_reached")


class TestAgentRuntimeBehavior(unittest.TestCase):
    """Tests for Agentic RAG runtime behavior, limits, citations, and failures."""

    def test_direct_answer_without_retrieval(self):
        search_mock = MagicMock()
        llm = ScriptedChatModel(
            lambda msgs, step: AIMessage(content="Hello! I am AskFlick.")
        )
        res = run_agent_rag("Hi!", llm=llm, search_fn=search_mock)
        self.assertEqual(res["status"], "completed")
        self.assertEqual(res["metrics"]["tool_calls"], 0)
        self.assertEqual(res["sources"], [])
        search_mock.assert_not_called()

    def test_retrieval_plus_calculator_and_citation_consistency(self):
        doc_id = str(uuid4())
        search_mock = MagicMock(
            return_value=[
                {
                    "document_id": doc_id,
                    "source": "budget.pdf",
                    "page_number": 2,
                    "chunk_id": 4,
                    "text": "Q1 budget is 1000 and Q2 budget is 1500.",
                    "distance": 0.1,
                    "similarity": 0.9,
                }
            ]
        )

        def responder(msgs, step):
            if step == 1:
                return AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "search_documents_tool",
                            "args": {"query": "Q1 and Q2 budget", "top_k": 3},
                            "id": "t1",
                        }
                    ],
                )
            if step == 2:
                return AIMessage(
                    content="",
                    tool_calls=[
                        {"name": "add", "args": {"a": 1000, "b": 1500}, "id": "t2"}
                    ],
                )
            return AIMessage(
                content="The combined Q1+Q2 budget is 2500.0 [budget.pdf, p. 2, chunk 4]."
            )

        res = run_agent_rag(
            "What is the total Q1 and Q2 budget?",
            document_id=doc_id,
            llm=ScriptedChatModel(responder),
            search_fn=search_mock,
        )
        self.assertEqual(res["status"], "completed")
        self.assertEqual(res["metrics"]["tool_calls"], 2)
        self.assertEqual(res["total_sources"], 1)
        self.assertTrue(res["sources"][0]["cited"])
        self.assertEqual(res["sources"][0]["filename"], "budget.pdf")
        self.assertNotIn("untrusted_text", res["sources"][0])

    def test_unauthorized_tool_blocked_before_execution(self):
        def responder(msgs, step):
            if step == 1:
                return AIMessage(
                    content="",
                    tool_calls=[
                        {"name": "delete_database", "args": {}, "id": "bad_1"}
                    ],
                )
            tool_msg = next(m for m in msgs if isinstance(m, ToolMessage))
            payload = json.loads(tool_msg.content)
            self.assertEqual(payload["error_type"], "unauthorized_tool")
            return AIMessage(content="I cannot execute unauthorized tools.")

        res = run_agent_rag(
            "Delete the database",
            llm=ScriptedChatModel(responder),
            search_fn=MagicMock(),
        )
        self.assertEqual(res["status"], "completed")
        self.assertIn("cannot execute", res["answer"])

    def test_execution_limit_enforced_before_tool_execution(self):
        search_mock = MagicMock(return_value=[])

        def endless(msgs, step):
            return AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "search_documents_tool",
                        "args": {"query": "loop", "top_k": 1},
                        "id": f"c_{step}",
                    }
                ],
            )

        res = run_agent_rag(
            "Loop forever",
            max_iterations=2,
            max_tool_calls=1,
            llm=ScriptedChatModel(endless),
            search_fn=search_mock,
        )
        self.assertEqual(res["status"], "limit_reached")
        self.assertEqual(res["metrics"]["tool_calls"], 1)
        self.assertEqual(search_mock.call_count, 1)

    def test_truncated_model_response(self):
        llm = ScriptedChatModel(
            lambda msgs, step: AIMessage(
                content="Partial answer...",
                response_metadata={"finish_reason": "length"},
            )
        )
        res = run_agent_rag("Explain everything", llm=llm, search_fn=MagicMock())
        self.assertEqual(res["status"], "truncated")

    def test_provider_failure_raises_sanitized_error(self):
        def failing_invoke(msgs, step):
            raise RuntimeError("Upstream error with secret sk-or-v1-should-not-leak")

        with self.assertRaises(Exception) as ctx:
            run_agent_rag(
                "Hello",
                llm=ScriptedChatModel(failing_invoke),
                search_fn=MagicMock(),
            )
        self.assertNotIn("sk-or-v1", str(ctx.exception))


class TestAgentFastAPIEndpoint(unittest.TestCase):
    """Tests for POST /agents/run validation, isolation, errors, and RAG regression."""

    def setUp(self):
        self.client = TestClient(app)

    def test_request_validation_rejects_blank_query_and_bad_uuid(self):
        resp_blank = self.client.post("/agents/run", json={"query": "   "})
        self.assertEqual(resp_blank.status_code, 422)

        resp_uuid = self.client.post(
            "/agents/run",
            json={"query": "Hi", "document_id": "not-a-uuid"},
        )
        self.assertEqual(resp_uuid.status_code, 422)

    def test_endpoint_returns_structured_response(self):
        mock_result = {
            "agent_id": "askflick_rag",
            "agent_name": "AskFlick Agentic RAG",
            "query": "Hello",
            "answer": "Hi! How can I help?",
            "status": "completed",
            "total_sources": 0,
            "sources": [],
            "metrics": {"llm_calls": 1, "tool_calls": 0, "latency_ms": 12.5},
        }
        with patch("app.api.agent.run_agent_rag", return_value=mock_result) as mock_run:
            resp = self.client.post("/agents/run", json={"query": "Hello"})

        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self.assertEqual(body["status"], "completed")
        self.assertEqual(body["answer"], "Hi! How can I help?")
        self.assertEqual(body["metrics"]["llm_calls"], 1)
        mock_run.assert_called_once()

    def test_endpoint_maps_provider_errors(self):
        with patch(
            "app.api.agent.run_agent_rag",
            side_effect=ModelRateLimitError("Rate limit exceeded."),
        ):
            resp = self.client.post("/agents/run", json={"query": "Test"})
        self.assertEqual(resp.status_code, 429)

        with patch(
            "app.api.agent.run_agent_rag",
            side_effect=ModelTimeoutError("Timed out."),
        ):
            resp2 = self.client.post("/agents/run", json={"query": "Test"})
        self.assertEqual(resp2.status_code, 504)

    def test_concurrent_request_isolation(self):
        doc_a = str(uuid4())
        doc_b = str(uuid4())

        def fake_search(query: str, document_id: str | None = None, top_k: int = 3):
            return [
                {
                    "document_id": document_id,
                    "source": f"{document_id}.pdf",
                    "page_number": 1,
                    "chunk_id": 0,
                    "text": f"Fact for {document_id}",
                    "distance": 0.1,
                    "similarity": 0.9,
                }
            ]

        def responder(msgs, step):
            if step == 1:
                return AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "search_documents_tool",
                            "args": {"query": "fact", "top_k": 1},
                            "id": "c1",
                        }
                    ],
                )
            tool_msg = next(m for m in msgs if isinstance(m, ToolMessage))
            payload = json.loads(tool_msg.content)
            doc = payload["results"][0]["document_id"]
            return AIMessage(content=f"Answer from {doc}.pdf")

        def make_llm(_cfg=None):
            return ScriptedChatModel(responder)

        def call_endpoint(doc_id: str):
            return self.client.post(
                "/agents/run",
                json={"query": "Get fact", "document_id": doc_id},
            )

        with patch(
            "app.agent.agent_runtime.get_agent_chat_model",
            side_effect=make_llm,
        ), patch(
            "app.agent.tool_registry.search_documents",
            side_effect=fake_search,
        ):
            with ThreadPoolExecutor(max_workers=2) as pool:
                f1 = pool.submit(call_endpoint, doc_a)
                f2 = pool.submit(call_endpoint, doc_b)
                r1, r2 = f1.result(), f2.result()

        self.assertEqual(r1.status_code, 200)
        self.assertEqual(r2.status_code, 200)
        self.assertEqual(r1.json()["sources"][0]["document_id"], doc_a)
        self.assertEqual(r2.json()["sources"][0]["document_id"], doc_b)

    def test_traditional_rag_regression(self):
        health = self.client.get("/health")
        self.assertEqual(health.status_code, 200)

        fake_chunks = [
            {
                "document_id": str(uuid4()),
                "source": "guide.pdf",
                "page_number": 1,
                "chunk_id": 0,
                "text": "Traditional RAG still works.",
                "distance": 0.1,
                "similarity": 0.9,
            }
        ]
        with patch("app.api.chat.search_documents", return_value=fake_chunks), patch(
            "app.api.chat.generate_answer", return_value="Traditional RAG still works."
        ):
            chat_resp = self.client.post("/chat/", json={"query": "Does RAG work?"})

        self.assertEqual(chat_resp.status_code, 200)
        self.assertEqual(chat_resp.json()["answer"], "Traditional RAG still works.")
        self.assertEqual(chat_resp.json()["total_sources"], 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
