"""Automated tests for AskFlick Streaming Agentic RAG (POST /agents/stream & SSE)."""

from __future__ import annotations

import asyncio
import json
import sys
import tempfile
import threading
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch
from uuid import uuid4

from fastapi.testclient import TestClient
import httpx
from langchain_core.messages import AIMessage, AIMessageChunk, HumanMessage

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.agent.agent_streaming import format_sse_event, stream_agent_rag  # noqa: E402
from app.agent.memory import (  # noqa: E402
    close_checkpoint_service,
    get_conversation_checkpoint_state,
    init_checkpoint_service,
)
from app.core.config import Settings  # noqa: E402
from app.main import app  # noqa: E402
from app.services import conversation_store, document_registry  # noqa: E402


class ScriptedStreamingChatModel:
    """Deterministic mock chat model supporting both invoke() and stream()."""

    def __init__(self, stream_responder=None, invoke_responder=None):
        self._stream_responder = stream_responder
        self._invoke_responder = invoke_responder
        self.invocations: list[list[Any]] = []
        self.closed_streams = 0

    def bind_tools(self, tools):
        return self

    def invoke(self, messages):
        self.invocations.append(list(messages))
        if self._invoke_responder is not None:
            return self._invoke_responder(messages, len(self.invocations))
        chunks = list(self._stream_responder(messages, len(self.invocations)))
        acc = None
        for ch in chunks:
            acc = ch if acc is None else acc + ch
        return AIMessage(
            content=acc.content if acc is not None else "",
            tool_calls=list(getattr(acc, "tool_calls", None) or []),
            response_metadata=dict(getattr(acc, "response_metadata", None) or {}),
        )

    def stream(self, messages):
        self.invocations.append(list(messages))
        model_ref = self

        class _ClosableIter:
            def __init__(self, inner):
                self._inner = iter(inner)

            def __iter__(self):
                return self

            def __next__(self):
                return next(self._inner)

            def close(self):
                model_ref.closed_streams += 1

        return _ClosableIter(self._stream_responder(messages, len(self.invocations)))


def _parse_sse_text(raw_text: str) -> list[tuple[str, dict[str, Any]]]:
    events: list[tuple[str, dict[str, Any]]] = []
    for block in raw_text.split("\n\n"):
        block = block.strip()
        if not block or block.startswith(":"):
            continue
        event_name = "message"
        data_line = None
        for line in block.splitlines():
            if line.startswith("event:"):
                event_name = line[6:].strip()
            elif line.startswith("data:"):
                data_line = line[5:].strip()
        if data_line is not None:
            events.append((event_name, json.loads(data_line)))
    return events


async def _collect_stream(async_iter) -> list[tuple[str, dict[str, Any]]]:
    raw_chunks: list[str] = []
    async for chunk in async_iter:
        raw_chunks.append(chunk)
    return _parse_sse_text("".join(raw_chunks))


class TestAgentStreaming(unittest.TestCase):
    """Comprehensive tests for streaming Agentic RAG, SSE protocol, memory, and cancellation."""

    def setUp(self):
        self._tmp_dir = tempfile.TemporaryDirectory()
        self.storage_dir = Path(self._tmp_dir.name)
        self.db_path = self.storage_dir / "agent_checkpoints.db"
        self.cfg = Settings(
            APP_ENV="test",
            STORAGE_DIR=self.storage_dir,
            LLM_PROVIDER="openai_compatible",
            LLM_BASE_URL="https://openrouter.ai/api/v1",
            LLM_API_KEY="sk-or-v1-secret-must-never-leak",
            LLM_MODEL="openrouter/free",
            AGENT_LLM_MODEL="nvidia/nemotron-3.5-super-vl:free",
            AGENT_MEMORY_ENABLED=True,
            AGENT_CHECKPOINT_DB_PATH=self.db_path,
            EMBEDDING_PROVIDER="ollama",
            EMBEDDING_MODEL="nomic-embed-text:latest",
        )
        close_checkpoint_service()
        init_checkpoint_service(self.cfg)

    def tearDown(self):
        close_checkpoint_service()
        self._tmp_dir.cleanup()

    def test_01_02_basic_streaming_response_and_event_ordering(self):
        formatted = format_sse_event("token", {"content": "hi"})
        self.assertTrue(formatted.startswith("event: token\ndata: "))
        self.assertTrue(formatted.endswith("\n\n"))

        llm = ScriptedStreamingChatModel(
            stream_responder=lambda msgs, step: [
                AIMessageChunk(content="Hello "),
                AIMessageChunk(content="world!"),
            ]
        )
        events = asyncio.run(
            _collect_stream(
                stream_agent_rag("Say hello", cfg=self.cfg, llm=llm, search_fn=MagicMock())
            )
        )
        names = [e[0] for e in events]
        self.assertEqual(names[0], "agent_started")
        self.assertEqual(names[-2], "citations")
        self.assertEqual(names[-1], "completed")
        self.assertEqual([d["seq"] for _, d in events], list(range(1, len(events) + 1)))
        self.assertEqual(len({d["run_id"] for _, d in events}), 1)
        self.assertEqual(events[-1][1]["answer"], "Hello world!")
        self.assertEqual(events[-1][1]["total_sources"], 0)
        self.assertEqual(events[-1][1]["sources"], [])

    def test_03_llm_text_chunk_handling_filters_reasoning_blocks(self):
        llm = ScriptedStreamingChatModel(
            stream_responder=lambda msgs, step: [
                AIMessageChunk(
                    content=[
                        {"type": "thinking", "thinking": "SECRET_PRIVATE_REASONING"},
                        {"type": "text", "text": "Visible "},
                    ]
                ),
                AIMessageChunk(content="answer."),
            ]
        )
        events = asyncio.run(
            _collect_stream(
                stream_agent_rag("Question", cfg=self.cfg, llm=llm, search_fn=MagicMock())
            )
        )
        tokens = [d["content"] for name, d in events if name == "token"]
        self.assertEqual(tokens, ["Visible ", "answer."])
        joined_all = json.dumps(events)
        self.assertNotIn("SECRET_PRIVATE_REASONING", joined_all)
        self.assertEqual(events[-1][1]["answer"], "Visible answer.")

    def test_04_single_tool_execution(self):
        def responder(msgs, step):
            if step == 1:
                return [
                    AIMessageChunk(
                        content="",
                        tool_call_chunks=[
                            {
                                "name": "add",
                                "args": '{"a": 4, "b": 6}',
                                "id": "tc_1",
                                "index": 0,
                            }
                        ],
                    )
                ]
            return [AIMessageChunk(content="The sum is 10.0.")]

        events = asyncio.run(
            _collect_stream(
                stream_agent_rag(
                    "Add 4 and 6",
                    cfg=self.cfg,
                    llm=ScriptedStreamingChatModel(responder),
                    search_fn=MagicMock(),
                )
            )
        )
        names = [e[0] for e in events]
        self.assertIn("tool_started", names)
        self.assertIn("tool_completed", names)
        tool_start = next(d for n, d in events if n == "tool_started")
        self.assertEqual(tool_start["tool"], "add")
        self.assertEqual(events[-1][1]["metrics"]["tool_calls"], 1)

    def test_05_multiple_sequential_tool_calls(self):
        def responder(msgs, step):
            if step == 1:
                return [
                    AIMessageChunk(
                        content="",
                        tool_call_chunks=[
                            {"name": "add", "args": '{"a": 2, "b": 3}', "id": "t1", "index": 0}
                        ],
                    )
                ]
            if step == 2:
                return [
                    AIMessageChunk(
                        content="",
                        tool_call_chunks=[
                            {
                                "name": "multiply",
                                "args": '{"a": 5, "b": 4}',
                                "id": "t2",
                                "index": 0,
                            }
                        ],
                    )
                ]
            return [AIMessageChunk(content="Result is 20.0.")]

        events = asyncio.run(
            _collect_stream(
                stream_agent_rag(
                    "Add 2 and 3, then multiply by 4",
                    cfg=self.cfg,
                    llm=ScriptedStreamingChatModel(responder),
                    search_fn=MagicMock(),
                )
            )
        )
        started_tools = [d["tool"] for n, d in events if n == "tool_started"]
        self.assertEqual(started_tools, ["add", "multiply"])
        self.assertEqual(events[-1][1]["metrics"]["tool_calls"], 2)

    def test_06_07_document_retrieval_and_validated_citation_events(self):
        doc_id = str(uuid4())
        search_mock = MagicMock(
            return_value=[
                {
                    "document_id": doc_id,
                    "source": "annual_report.pdf",
                    "page_number": 3,
                    "chunk_id": 7,
                    "text": "RAW_UNTRUSTED_DOCUMENT_TEXT Revenue was 42M.",
                    "similarity": 0.94,
                }
            ]
        )

        def responder(msgs, step):
            if step == 1:
                return [
                    AIMessageChunk(
                        content="",
                        tool_call_chunks=[
                            {
                                "name": "search_documents_tool",
                                "args": '{"query": "revenue", "top_k": 2}',
                                "id": "ret_1",
                                "index": 0,
                            }
                        ],
                    )
                ]
            return [AIMessageChunk(content="Revenue was 42M [annual_report.pdf, p. 3].")]

        events = asyncio.run(
            _collect_stream(
                stream_agent_rag(
                    "What was revenue?",
                    document_id=doc_id,
                    cfg=self.cfg,
                    llm=ScriptedStreamingChatModel(responder),
                    search_fn=search_mock,
                )
            )
        )
        names = [e[0] for e in events]
        self.assertIn("retrieval_started", names)
        self.assertIn("retrieval_completed", names)
        self.assertIn("citations", names)
        cit_data = next(d for n, d in events if n == "citations")
        self.assertEqual(cit_data["total_sources"], 1)
        self.assertTrue(cit_data["sources"][0]["cited"])
        self.assertNotIn("RAW_UNTRUSTED_DOCUMENT_TEXT", json.dumps(events))

    def test_08_09_10_11_memory_followup_restart_isolation_and_counter_reset(self):
        conv_a = str(uuid4())
        conv_b = str(uuid4())

        def responder_a(msgs, step):
            human_msgs = [m.content for m in msgs if isinstance(m, HumanMessage)]
            if len(human_msgs) == 1:
                if step == 1:
                    return [
                        AIMessageChunk(
                            content="",
                            tool_call_chunks=[
                                {"name": "add", "args": '{"a": 1, "b": 2}', "id": "m1", "index": 0}
                            ],
                        )
                    ]
                return [AIMessageChunk(content="Stored code Zeta-7 and sum 3.")]
            self.assertTrue(any("Zeta-7" in str(m.content) for m in msgs))
            return [AIMessageChunk(content="Your code is Zeta-7.")]

        e1 = asyncio.run(
            _collect_stream(
                stream_agent_rag(
                    "Remember Zeta-7 and add 1+2",
                    conversation_id=conv_a,
                    cfg=self.cfg,
                    llm=ScriptedStreamingChatModel(responder_a),
                    search_fn=MagicMock(),
                )
            )
        )
        self.assertEqual(e1[-1][1]["metrics"]["tool_calls"], 1)

        # Restart checkpoint service
        close_checkpoint_service()
        init_checkpoint_service(self.cfg)

        e2 = asyncio.run(
            _collect_stream(
                stream_agent_rag(
                    "What is my code?",
                    conversation_id=conv_a,
                    cfg=self.cfg,
                    llm=ScriptedStreamingChatModel(responder_a),
                    search_fn=MagicMock(),
                )
            )
        )
        self.assertEqual(e2[-1][1]["answer"], "Your code is Zeta-7.")
        # Counters reset between turns
        self.assertEqual(e2[-1][1]["metrics"]["llm_calls"], 1)
        self.assertEqual(e2[-1][1]["metrics"]["tool_calls"], 0)

        # Independent conversation B cannot see Zeta-7
        def responder_b(msgs, step):
            self.assertNotIn("Zeta-7", " ".join(str(m.content) for m in msgs))
            return [AIMessageChunk(content="No code known.")]

        eb = asyncio.run(
            _collect_stream(
                stream_agent_rag(
                    "What is my code?",
                    conversation_id=conv_b,
                    cfg=self.cfg,
                    llm=ScriptedStreamingChatModel(responder_b),
                    search_fn=MagicMock(),
                )
            )
        )
        self.assertEqual(eb[-1][1]["answer"], "No code known.")

    def test_12_final_answer_consistency_excludes_provisional_tool_turn_text(self):
        def responder(msgs, step):
            if step == 1:
                # Model emits provisional text before tool call
                return [
                    AIMessageChunk(content="Let me calculate that... "),
                    AIMessageChunk(
                        content="",
                        tool_call_chunks=[
                            {"name": "add", "args": '{"a": 5, "b": 5}', "id": "p1", "index": 0}
                        ],
                    ),
                ]
            return [AIMessageChunk(content="The final answer is 10.0.")]

        events = asyncio.run(
            _collect_stream(
                stream_agent_rag(
                    "5+5?",
                    cfg=self.cfg,
                    llm=ScriptedStreamingChatModel(responder),
                    search_fn=MagicMock(),
                )
            )
        )
        self.assertEqual(events[-1][0], "completed")
        self.assertEqual(events[-1][1]["answer"], "The final answer is 10.0.")

    def test_13_no_duplicate_persisted_messages_and_history_persistence_failure(self):
        with patch.object(document_registry, "STORAGE_DIR", self.storage_dir), patch.object(
            document_registry, "DB_PATH", self.storage_dir / "documents.db"
        ):
            conversation_store.initialize_conversation_tables()
            conv = conversation_store.create_conversation(title="New Chat")
            conv_id = conv["id"]

            def responder(msgs, step):
                return [AIMessageChunk(content="Persisted reply.")]

            with TestClient(app) as client:
                with patch(
                    "app.agent.agent_runtime.get_agent_chat_model",
                    side_effect=lambda _cfg=None: ScriptedStreamingChatModel(responder),
                ), patch("app.agent.agent_runtime.get_settings", return_value=self.cfg):
                    resp = client.post(
                        "/agents/stream",
                        json={"query": "Hello stream", "conversation_id": conv_id},
                    )
                self.assertEqual(resp.status_code, 200)
                events = _parse_sse_text(resp.text)
                self.assertEqual(events[-1][0], "completed")

                saved = conversation_store.get_messages_for_conversation(conv_id)
                self.assertEqual(len(saved), 2)

                # Simulate checkpoint succeeding while commit_agent_run_turn fails
                with patch(
                    "app.agent.agent_runtime.get_agent_chat_model",
                    side_effect=lambda _cfg=None: ScriptedStreamingChatModel(responder),
                ), patch("app.agent.agent_runtime.get_settings", return_value=self.cfg), patch(
                    "app.services.conversation_store.commit_agent_run_turn",
                    side_effect=RuntimeError("DB write failed"),
                ):
                    resp_fail = client.post(
                        "/agents/stream",
                        json={"query": "Second turn", "conversation_id": conv_id},
                    )
                fail_events = _parse_sse_text(resp_fail.text)
                self.assertEqual(fail_events[-1][0], "error")
                self.assertEqual(fail_events[-1][1]["error_type"], "persistence_error")
                self.assertNotIn("completed", [e[0] for e in fail_events])
                # Checkpoint was NOT promoted on persistence failure (remains at 2 messages)
                cp_state = get_conversation_checkpoint_state(conv_id)
                self.assertEqual(cp_state["message_count"], 2)

    def test_14_same_thread_concurrency_protection(self):
        conv_id = str(uuid4())
        lock = threading.Lock()
        active = 0
        max_active = 0

        def make_llm():
            def _stream(msgs, step):
                nonlocal active, max_active
                with lock:
                    active += 1
                    max_active = max(max_active, active)
                try:
                    time.sleep(0.05)
                    yield AIMessageChunk(content="Concurrent ok")
                finally:
                    with lock:
                        active -= 1

            return ScriptedStreamingChatModel(_stream)

        def run_one():
            return asyncio.run(
                _collect_stream(
                    stream_agent_rag(
                        "Concurrent ping",
                        conversation_id=conv_id,
                        cfg=self.cfg,
                        llm=make_llm(),
                        search_fn=MagicMock(),
                    )
                )
            )

        with ThreadPoolExecutor(max_workers=2) as pool:
            f1 = pool.submit(run_one)
            f2 = pool.submit(run_one)
            e1, e2 = f1.result(), f2.result()

        self.assertEqual(max_active, 1)
        self.assertEqual(e1[-1][0], "completed")
        self.assertEqual(e2[-1][0], "completed")

    def test_15_client_cancellation_and_disconnect(self):
        conv_id = str(uuid4())

        def slow_stream(msgs, step):
            yield AIMessageChunk(content="First ")
            time.sleep(0.1)
            yield AIMessageChunk(content="Second")

        llm = ScriptedStreamingChatModel(slow_stream)
        checks = 0

        async def fake_disconnected() -> bool:
            nonlocal checks
            checks += 1
            return checks >= 3

        async def run_cancelled():
            received = []
            gen = stream_agent_rag(
                "Cancel me",
                conversation_id=conv_id,
                cfg=self.cfg,
                llm=llm,
                search_fn=MagicMock(),
                is_disconnected=fake_disconnected,
            )
            with self.assertRaises(asyncio.CancelledError):
                async for item in gen:
                    received.append(item)
            return received

        raw = asyncio.run(run_cancelled())
        events = _parse_sse_text("".join(raw))
        self.assertNotIn("completed", [e[0] for e in events])
        self.assertGreaterEqual(llm.closed_streams, 1)

    def test_16_provider_timeout_and_rate_limit_failures(self):
        class TooManyRequestsResponseError(Exception):
            status_code = 429

        def rate_limit_stream(msgs, step):
            raise TooManyRequestsResponseError("429 sk-or-v1-secret")
            yield  # pragma: no cover

        events_429 = asyncio.run(
            _collect_stream(
                stream_agent_rag(
                    "Rate limit",
                    cfg=self.cfg,
                    llm=ScriptedStreamingChatModel(rate_limit_stream),
                    search_fn=MagicMock(),
                )
            )
        )
        self.assertEqual(events_429[-1][0], "error")
        self.assertEqual(events_429[-1][1]["status_code"], 429)
        self.assertNotIn("completed", [e[0] for e in events_429])
        self.assertNotIn("sk-or-v1-secret", json.dumps(events_429))

        def timeout_stream(msgs, step):
            raise httpx.ReadTimeout("timed out")
            yield  # pragma: no cover

        events_504 = asyncio.run(
            _collect_stream(
                stream_agent_rag(
                    "Timeout",
                    cfg=self.cfg,
                    llm=ScriptedStreamingChatModel(timeout_stream),
                    search_fn=MagicMock(),
                )
            )
        )
        self.assertEqual(events_504[-1][0], "error")
        self.assertEqual(events_504[-1][1]["status_code"], 504)

    def test_17_execution_budget_enforcement(self):
        def endless(msgs, step):
            return [
                AIMessageChunk(
                    content="",
                    tool_call_chunks=[
                        {"name": "add", "args": '{"a": 1, "b": 1}', "id": f"b_{step}", "index": 0}
                    ],
                )
            ]

        events = asyncio.run(
            _collect_stream(
                stream_agent_rag(
                    "Loop",
                    max_iterations=2,
                    max_tool_calls=1,
                    cfg=self.cfg,
                    llm=ScriptedStreamingChatModel(endless),
                    search_fn=MagicMock(),
                )
            )
        )
        self.assertEqual(events[-1][0], "completed")
        self.assertEqual(events[-1][1]["status"], "limit_reached")
        self.assertEqual(events[-1][1]["metrics"]["tool_calls"], 1)

    def test_18_no_sensitive_metadata_leakage(self):
        llm = ScriptedStreamingChatModel(
            stream_responder=lambda msgs, step: [AIMessageChunk(content="Safe response.")]
        )
        events = asyncio.run(
            _collect_stream(
                stream_agent_rag("Test", cfg=self.cfg, llm=llm, search_fn=MagicMock())
            )
        )
        dumped = json.dumps(events)
        self.assertNotIn("sk-or-v1", dumped)
        self.assertNotIn("Authorization", dumped)
        self.assertNotIn("execution_deadline", dumped)

    def test_19_20_run_endpoint_and_traditional_rag_regression(self):
        with TestClient(app) as client:
            # Pre-stream validation (422 & 404 before headers)
            bad_req = client.post("/agents/stream", json={"query": "   "})
            self.assertEqual(bad_req.status_code, 422)

            missing_conv = client.post(
                "/agents/stream",
                json={"query": "Hi", "conversation_id": str(uuid4())},
            )
            self.assertEqual(missing_conv.status_code, 404)

            # POST /agents/run still works
            with patch(
                "app.agent.agent_runtime.get_agent_chat_model",
                return_value=ScriptedStreamingChatModel(
                    stream_responder=lambda msgs, step: [AIMessageChunk(content="Run OK.")]
                ),
            ), patch("app.agent.agent_runtime.get_settings", return_value=self.cfg):
                run_resp = client.post("/agents/run", json={"query": "Ping"})
            self.assertEqual(run_resp.status_code, 200)
            self.assertEqual(run_resp.json()["answer"], "Run OK.")

            # Traditional /chat/ still works
            fake_chunks = [
                {
                    "document_id": str(uuid4()),
                    "source": "guide.pdf",
                    "page_number": 1,
                    "chunk_id": 0,
                    "text": "RAG ok.",
                    "distance": 0.1,
                    "similarity": 0.9,
                }
            ]
            with patch("app.api.chat.search_documents", return_value=fake_chunks), patch(
                "app.api.chat.generate_answer", return_value="RAG ok."
            ):
                chat_resp = client.post("/chat/", json={"query": "RAG?"})
            self.assertEqual(chat_resp.status_code, 200)
            self.assertEqual(chat_resp.json()["answer"], "RAG ok.")


if __name__ == "__main__":
    unittest.main(verbosity=2)
