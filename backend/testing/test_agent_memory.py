"""Automated tests for persistent LangGraph SQLite checkpoint memory in AskFlick."""

from __future__ import annotations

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
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.agent.agent_runtime import run_agent_rag  # noqa: E402
from app.agent.agent_state import RESET_SOURCES, _merge_sources  # noqa: E402
from app.agent.memory import (  # noqa: E402
    build_thread_id,
    close_checkpoint_service,
    delete_conversation_checkpoints,
    get_checkpointer,
    get_conversation_checkpoint_state,
    init_checkpoint_service,
)
from app.core.config import Settings  # noqa: E402
from app.core.errors import ModelRateLimitError, ModelServiceError  # noqa: E402
from app.main import app  # noqa: E402
from app.services import conversation_store, document_registry  # noqa: E402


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


class TestAgentPersistentMemory(unittest.TestCase):
    """Comprehensive tests for LangGraph SQLite checkpointing, isolation, and API integration."""

    def setUp(self):
        self._tmp_dir = tempfile.TemporaryDirectory()
        self.storage_dir = Path(self._tmp_dir.name)
        self.db_path = self.storage_dir / "agent_checkpoints.db"
        self.cfg = Settings(
            APP_ENV="test",
            STORAGE_DIR=self.storage_dir,
            LLM_PROVIDER="openai_compatible",
            LLM_BASE_URL="https://openrouter.ai/api/v1",
            LLM_API_KEY="sk-or-v1-test-secret",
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

    def test_01_first_conversation_request(self):
        conv_id = str(uuid4())
        llm = ScriptedChatModel(
            lambda msgs, step: AIMessage(content="Nice to meet you, Alice!")
        )
        res = run_agent_rag(
            "My name is Alice.",
            conversation_id=conv_id,
            cfg=self.cfg,
            llm=llm,
            search_fn=MagicMock(),
        )
        self.assertEqual(res["status"], "completed")
        self.assertEqual(res["conversation_id"], conv_id)
        self.assertEqual(res["answer"], "Nice to meet you, Alice!")

        state = get_conversation_checkpoint_state(conv_id)
        self.assertIsNotNone(state)
        self.assertEqual(state["thread_id"], build_thread_id(conv_id))
        self.assertEqual(state["message_count"], 2)

    def test_02_followup_context_recall(self):
        conv_id = str(uuid4())

        def responder(msgs, step):
            human_texts = [m.content for m in msgs if isinstance(m, HumanMessage)]
            if "What is my name?" in human_texts[-1]:
                self.assertTrue(any("Bob" in t for t in human_texts[:-1]))
                return AIMessage(content="Your name is Bob.")
            return AIMessage(content="Got it, Bob.")

        res1 = run_agent_rag(
            "My name is Bob.",
            conversation_id=conv_id,
            cfg=self.cfg,
            llm=ScriptedChatModel(responder),
            search_fn=MagicMock(),
        )
        res2 = run_agent_rag(
            "What is my name?",
            conversation_id=conv_id,
            cfg=self.cfg,
            llm=ScriptedChatModel(responder),
            search_fn=MagicMock(),
        )
        self.assertEqual(res1["answer"], "Got it, Bob.")
        self.assertEqual(res2["answer"], "Your name is Bob.")

    def test_03_conversation_restoration_after_service_restart(self):
        conv_id = str(uuid4())

        run_agent_rag(
            "Remember code alpha-99.",
            conversation_id=conv_id,
            cfg=self.cfg,
            llm=ScriptedChatModel(lambda msgs, step: AIMessage(content="Stored alpha-99.")),
            search_fn=MagicMock(),
        )

        # Simulate server/service restart: close SQLite connection and re-initialize.
        close_checkpoint_service()
        self.assertIsNone(get_checkpointer())
        init_checkpoint_service(self.cfg)
        self.assertIsNotNone(get_checkpointer())

        def recall_responder(msgs, step):
            all_text = " ".join(
                m.content for m in msgs if isinstance(m, (HumanMessage, AIMessage))
            )
            self.assertIn("alpha-99", all_text)
            return AIMessage(content="The code is alpha-99.")

        res2 = run_agent_rag(
            "What code did I ask you to remember?",
            conversation_id=conv_id,
            cfg=self.cfg,
            llm=ScriptedChatModel(recall_responder),
            search_fn=MagicMock(),
        )
        self.assertEqual(res2["answer"], "The code is alpha-99.")

    def test_04_independent_conversation_isolation(self):
        conv_a = str(uuid4())
        conv_b = str(uuid4())

        run_agent_rag(
            "Secret A is pineapple.",
            conversation_id=conv_a,
            cfg=self.cfg,
            llm=ScriptedChatModel(lambda msgs, step: AIMessage(content="Saved A.")),
            search_fn=MagicMock(),
        )

        def check_b_isolation(msgs, step):
            joined = " ".join(
                str(m.content) for m in msgs if not isinstance(m, SystemMessage)
            )
            self.assertNotIn("pineapple", joined)
            return AIMessage(content="I do not know Secret A.")

        res_b = run_agent_rag(
            "What is Secret A?",
            conversation_id=conv_b,
            cfg=self.cfg,
            llm=ScriptedChatModel(check_b_isolation),
            search_fn=MagicMock(),
        )
        self.assertEqual(res_b["answer"], "I do not know Secret A.")

    def test_05_multi_turn_calculator_tool_calling(self):
        conv_id = str(uuid4())

        def turn1_responder(msgs, step):
            if step == 1:
                return AIMessage(
                    content="",
                    tool_calls=[{"name": "add", "args": {"a": 10, "b": 15}, "id": "c1"}],
                )
            return AIMessage(content="10 + 15 = 25.0")

        def turn2_responder(msgs, step):
            if step == 1:
                # Recall 25 from turn 1 and multiply by 2
                self.assertTrue(
                    any("25" in str(m.content) for m in msgs if isinstance(m, AIMessage))
                )
                return AIMessage(
                    content="",
                    tool_calls=[
                        {"name": "multiply", "args": {"a": 25, "b": 2}, "id": "c2"}
                    ],
                )
            return AIMessage(content="25 * 2 = 50.0")

        r1 = run_agent_rag(
            "Add 10 and 15.",
            conversation_id=conv_id,
            cfg=self.cfg,
            llm=ScriptedChatModel(turn1_responder),
            search_fn=MagicMock(),
        )
        r2 = run_agent_rag(
            "Multiply that result by 2.",
            conversation_id=conv_id,
            cfg=self.cfg,
            llm=ScriptedChatModel(turn2_responder),
            search_fn=MagicMock(),
        )
        self.assertEqual(r1["answer"], "10 + 15 = 25.0")
        self.assertEqual(r2["answer"], "25 * 2 = 50.0")
        self.assertEqual(r2["metrics"]["tool_calls"], 1)

    def test_06_multi_turn_document_retrieval(self):
        conv_id = str(uuid4())
        doc_id = str(uuid4())

        def fake_search(query: str, document_id: str | None = None, top_k: int = 3):
            if "q1" in query.lower():
                return [
                    {
                        "document_id": doc_id,
                        "source": "report.pdf",
                        "page_number": 1,
                        "chunk_id": 1,
                        "text": "Q1 revenue was 100M.",
                        "similarity": 0.91,
                    }
                ]
            return [
                {
                    "document_id": doc_id,
                    "source": "report.pdf",
                    "page_number": 2,
                    "chunk_id": 2,
                    "text": "Q2 revenue was 150M.",
                    "similarity": 0.93,
                }
            ]

        def turn1(msgs, step):
            if step == 1:
                return AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "search_documents_tool",
                            "args": {"query": "Q1 revenue", "top_k": 1},
                            "id": "r1",
                        }
                    ],
                )
            return AIMessage(content="Q1 revenue was 100M [report.pdf, p. 1, chunk 1].")

        def turn2(msgs, step):
            if step == 1:
                return AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "search_documents_tool",
                            "args": {"query": "Q2 revenue", "top_k": 1},
                            "id": "r2",
                        }
                    ],
                )
            return AIMessage(
                content="Q2 revenue was 150M [report.pdf, p. 2, chunk 2], up from 100M in Q1."
            )

        res1 = run_agent_rag(
            "What was Q1 revenue?",
            conversation_id=conv_id,
            cfg=self.cfg,
            llm=ScriptedChatModel(turn1),
            search_fn=fake_search,
        )
        res2 = run_agent_rag(
            "What about Q2 revenue?",
            conversation_id=conv_id,
            cfg=self.cfg,
            llm=ScriptedChatModel(turn2),
            search_fn=fake_search,
        )
        self.assertEqual(res1["sources"][0]["chunk_id"], 1)
        self.assertEqual(res2["sources"][0]["chunk_id"], 2)
        self.assertEqual(res2["total_sources"], 1)

    def test_07_reset_llm_and_tool_counters_between_turns(self):
        conv_id = str(uuid4())

        def two_step_tool(msgs, step):
            if step == 1:
                return AIMessage(
                    content="",
                    tool_calls=[{"name": "add", "args": {"a": 1, "b": 2}, "id": "t1"}],
                )
            return AIMessage(content="3")

        r1 = run_agent_rag(
            "1+2?",
            conversation_id=conv_id,
            cfg=self.cfg,
            llm=ScriptedChatModel(two_step_tool),
            search_fn=MagicMock(),
        )
        self.assertEqual(r1["metrics"]["llm_calls"], 2)
        self.assertEqual(r1["metrics"]["tool_calls"], 1)

        r2 = run_agent_rag(
            "Hello again",
            conversation_id=conv_id,
            cfg=self.cfg,
            llm=ScriptedChatModel(lambda msgs, step: AIMessage(content="Hi!")),
            search_fn=MagicMock(),
        )
        self.assertEqual(r2["metrics"]["llm_calls"], 1)
        self.assertEqual(r2["metrics"]["tool_calls"], 0)

    def test_08_reset_current_turn_citations(self):
        # Verify directly that passing [] does NOT clear, whereas RESET_SOURCES DOES clear.
        existing = [{"document_id": "d1", "chunk_id": 0, "filename": "old.pdf"}]
        self.assertEqual(_merge_sources(existing, []), existing)
        self.assertEqual(_merge_sources(existing, RESET_SOURCES), [])

        conv_id = str(uuid4())
        doc_id = str(uuid4())
        search_mock = MagicMock(
            return_value=[
                {
                    "document_id": doc_id,
                    "source": "turn1.pdf",
                    "page_number": 1,
                    "chunk_id": 10,
                    "text": "Turn 1 fact.",
                    "similarity": 0.9,
                }
            ]
        )

        def turn1(msgs, step):
            if step == 1:
                return AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "search_documents_tool",
                            "args": {"query": "fact", "top_k": 1},
                            "id": "s1",
                        }
                    ],
                )
            return AIMessage(content="Fact from turn1.pdf.")

        r1 = run_agent_rag(
            "Find fact",
            conversation_id=conv_id,
            cfg=self.cfg,
            llm=ScriptedChatModel(turn1),
            search_fn=search_mock,
        )
        self.assertEqual(r1["total_sources"], 1)

        # Turn 2 does no retrieval -> sources must be empty, not leaked from turn 1.
        r2 = run_agent_rag(
            "Thanks!",
            conversation_id=conv_id,
            cfg=self.cfg,
            llm=ScriptedChatModel(lambda msgs, step: AIMessage(content="You're welcome!")),
            search_fn=search_mock,
        )
        self.assertEqual(r2["total_sources"], 0)
        self.assertEqual(r2["sources"], [])

    def test_09_reset_execution_deadline_and_status(self):
        conv_id = str(uuid4())
        tight_cfg = self.cfg.model_copy(update={"AGENT_EXECUTION_DEADLINE_SECONDS": 0.05})

        def slow_turn(msgs, step):
            time.sleep(0.08)
            return AIMessage(
                content="",
                tool_calls=[{"name": "add", "args": {"a": 1, "b": 1}, "id": "slow_1"}],
            )

        r1 = run_agent_rag(
            "Slow turn",
            conversation_id=conv_id,
            cfg=tight_cfg,
            llm=ScriptedChatModel(slow_turn),
            search_fn=MagicMock(),
        )
        self.assertEqual(r1["status"], "limit_reached")

        # Next turn gets a fresh deadline and resets status to completed.
        normal_cfg = self.cfg.model_copy(update={"AGENT_EXECUTION_DEADLINE_SECONDS": 5.0})
        r2 = run_agent_rag(
            "Fast follow-up",
            conversation_id=conv_id,
            cfg=normal_cfg,
            llm=ScriptedChatModel(lambda msgs, step: AIMessage(content="Fresh turn succeeded.")),
            search_fn=MagicMock(),
        )
        self.assertEqual(r2["status"], "completed")
        self.assertEqual(r2["answer"], "Fresh turn succeeded.")

    def test_10_failed_request_recovery(self):
        conv_id = str(uuid4())

        # Turn 1 succeeds
        run_agent_rag(
            "Remember project Apollo.",
            conversation_id=conv_id,
            cfg=self.cfg,
            llm=ScriptedChatModel(lambda msgs, step: AIMessage(content="Noted Apollo.")),
            search_fn=MagicMock(),
        )

        # Turn 2 fails mid-way after issuing a tool call
        def failing_after_tool(msgs, step):
            if step == 1:
                return AIMessage(
                    content="",
                    tool_calls=[{"name": "add", "args": {"a": 2, "b": 3}, "id": "fail_tc"}],
                )
            raise ModelRateLimitError("Rate limit exceeded.")

        with self.assertRaises(ModelServiceError) as err_ctx:
            run_agent_rag(
                "Compute 2+3 and fail",
                conversation_id=conv_id,
                cfg=self.cfg,
                llm=ScriptedChatModel(failing_after_tool),
                search_fn=MagicMock(),
            )
        self.assertEqual(err_ctx.exception.status_code, 429)

        # Turn 3 must recover cleanly with valid message sequence (no dangling tool_calls)
        def verify_clean_history(msgs, step):
            for idx, m in enumerate(msgs):
                if isinstance(m, AIMessage) and getattr(m, "tool_calls", None):
                    next_msg = msgs[idx + 1] if idx + 1 < len(msgs) else None
                    self.assertIsInstance(next_msg, ToolMessage)
            all_text = " ".join(str(m.content) for m in msgs)
            self.assertIn("Apollo", all_text)
            self.assertNotIn("Compute 2+3 and fail", all_text)
            return AIMessage(content="Recovered cleanly for Apollo.")

        r3 = run_agent_rag(
            "Are we still talking about Apollo?",
            conversation_id=conv_id,
            cfg=self.cfg,
            llm=ScriptedChatModel(verify_clean_history),
            search_fn=MagicMock(),
        )
        self.assertEqual(r3["status"], "completed")
        self.assertEqual(r3["answer"], "Recovered cleanly for Apollo.")

    def test_11_concurrent_same_thread_execution_protection(self):
        conv_id = str(uuid4())
        active_lock = threading.Lock()
        active_count = 0
        max_concurrent = 0

        def slow_model(label: str):
            def _respond(msgs, step):
                nonlocal active_count, max_concurrent
                with active_lock:
                    active_count += 1
                    max_concurrent = max(max_concurrent, active_count)
                try:
                    time.sleep(0.05)
                    return AIMessage(content=f"Done {label}")
                finally:
                    with active_lock:
                        active_count -= 1

            return ScriptedChatModel(_respond)

        with ThreadPoolExecutor(max_workers=2) as pool:
            f1 = pool.submit(
                run_agent_rag,
                "First concurrent",
                conversation_id=conv_id,
                cfg=self.cfg,
                llm=slow_model("1"),
                search_fn=MagicMock(),
            )
            f2 = pool.submit(
                run_agent_rag,
                "Second concurrent",
                conversation_id=conv_id,
                cfg=self.cfg,
                llm=slow_model("2"),
                search_fn=MagicMock(),
            )
            r1, r2 = f1.result(), f2.result()

        self.assertEqual(max_concurrent, 1)
        self.assertEqual(r1["status"], "completed")
        self.assertEqual(r2["status"], "completed")
        state = get_conversation_checkpoint_state(conv_id)
        self.assertEqual(state["message_count"], 4)

    def test_12_document_scope_isolation(self):
        conv_id = str(uuid4())
        doc_a = str(uuid4())
        doc_b = str(uuid4())

        def fake_search(query: str, document_id: str | None = None, top_k: int = 3):
            target = document_id or doc_a
            return [
                {
                    "document_id": target,
                    "source": f"{target}.pdf",
                    "page_number": 1,
                    "chunk_id": 0,
                    "text": f"SECRET_CONTENT_{target}",
                    "similarity": 0.95,
                }
            ]

        def turn1(msgs, step):
            if step == 1:
                return AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "search_documents_tool",
                            "args": {"query": "secret", "top_k": 1},
                            "id": "sc1",
                        }
                    ],
                )
            return AIMessage(content="Read doc A.")

        run_agent_rag(
            "Read doc A",
            conversation_id=conv_id,
            allowed_document_ids=[doc_a],
            cfg=self.cfg,
            llm=ScriptedChatModel(turn1),
            search_fn=fake_search,
        )

        # Turn 2 narrows scope to doc_b only: cached ToolMessage for doc_a must be redacted.
        def turn2(msgs, step):
            for m in msgs:
                if isinstance(m, ToolMessage):
                    self.assertNotIn(f"SECRET_CONTENT_{doc_a}", str(m.content))
            return AIMessage(content="Only doc B is in scope.")

        r2 = run_agent_rag(
            "What was in doc A?",
            conversation_id=conv_id,
            allowed_document_ids=[doc_b],
            cfg=self.cfg,
            llm=ScriptedChatModel(turn2),
            search_fn=fake_search,
        )
        self.assertEqual(r2["answer"], "Only doc B is in scope.")

    def test_13_no_duplicate_persisted_messages(self):
        conv_id = str(uuid4())
        llm = ScriptedChatModel(lambda msgs, step: AIMessage(content="Reply 1"))
        run_agent_rag(
            "User message 1",
            conversation_id=conv_id,
            cfg=self.cfg,
            llm=llm,
            search_fn=MagicMock(),
        )
        # SystemMessage must never be persisted into state.messages
        state = get_conversation_checkpoint_state(conv_id)
        self.assertEqual(state["message_count"], 2)
        self.assertFalse(any(isinstance(m, SystemMessage) for m in state["messages"]))

        # On turn 2, prompt_messages sent to LLM has exactly 1 SystemMessage + 3 chat messages
        llm2 = ScriptedChatModel(lambda msgs, step: AIMessage(content="Reply 2"))
        run_agent_rag(
            "User message 2",
            conversation_id=conv_id,
            cfg=self.cfg,
            llm=llm2,
            search_fn=MagicMock(),
        )
        sent = llm2.invocations[0]
        self.assertEqual(sum(1 for m in sent if isinstance(m, SystemMessage)), 1)
        self.assertEqual(sum(1 for m in sent if isinstance(m, HumanMessage)), 2)
        self.assertEqual(sum(1 for m in sent if isinstance(m, AIMessage)), 1)

        # Checkpoint deletion cleans up thread
        self.assertTrue(delete_conversation_checkpoints(conv_id))
        self.assertIsNone(get_conversation_checkpoint_state(conv_id))

    def test_14_backward_compatible_stateless_requests(self):
        r1 = run_agent_rag(
            "My favorite color is blue.",
            cfg=self.cfg,
            llm=ScriptedChatModel(lambda msgs, step: AIMessage(content="Noted blue.")),
            search_fn=MagicMock(),
        )
        self.assertIsNone(r1["conversation_id"])

        def check_stateless(msgs, step):
            joined = " ".join(
                str(m.content) for m in msgs if not isinstance(m, SystemMessage)
            )
            self.assertNotIn("blue", joined)
            return AIMessage(content="I have no prior context.")

        r2 = run_agent_rag(
            "What is my favorite color?",
            cfg=self.cfg,
            llm=ScriptedChatModel(check_stateless),
            search_fn=MagicMock(),
        )
        self.assertEqual(r2["answer"], "I have no prior context.")

    def test_15_fastapi_conversation_endpoint_and_traditional_rag_regression(self):
        # Point document_registry / conversation_store to temp storage for isolated API test.
        with patch.object(document_registry, "STORAGE_DIR", self.storage_dir), patch.object(
            document_registry, "DB_PATH", self.storage_dir / "documents.db"
        ):
            conversation_store.initialize_conversation_tables()
            conv = conversation_store.create_conversation(title="New Chat")
            conv_id = conv["id"]

            with TestClient(app) as client:
                # Invalid / non-existent conversation_id -> 404
                not_found = client.post(
                    "/agents/run",
                    json={"query": "Hi", "conversation_id": str(uuid4())},
                )
                self.assertEqual(not_found.status_code, 404)

                # Mock LLM + search inside run_agent_rag via get_agent_chat_model
                def responder(msgs, step):
                    human_msgs = [m.content for m in msgs if isinstance(m, HumanMessage)]
                    if len(human_msgs) == 1:
                        return AIMessage(content="Hello! Remembered.")
                    return AIMessage(content="Second turn recalled!")

                with patch(
                    "app.agent.agent_runtime.get_agent_chat_model",
                    side_effect=lambda _cfg=None: ScriptedChatModel(responder),
                ), patch(
                    "app.agent.agent_runtime.get_settings",
                    return_value=self.cfg,
                ):
                    r1 = client.post(
                        "/agents/run",
                        json={"query": "First question", "conversation_id": conv_id},
                    )
                    self.assertEqual(r1.status_code, 200)
                    self.assertEqual(r1.json()["conversation_id"], conv_id)

                    r2 = client.post(
                        "/agents/run",
                        json={"query": "Second question", "conversation_id": conv_id},
                    )
                    self.assertEqual(r2.status_code, 200)
                    self.assertEqual(r2.json()["answer"], "Second turn recalled!")

                # Verify conversation_store has exactly 4 messages (no duplicates)
                saved = conversation_store.get_messages_for_conversation(conv_id)
                self.assertEqual(len(saved), 4)

                # Traditional RAG regression check
                fake_chunks = [
                    {
                        "document_id": str(uuid4()),
                        "source": "guide.pdf",
                        "page_number": 1,
                        "chunk_id": 0,
                        "text": "Traditional RAG works.",
                        "distance": 0.1,
                        "similarity": 0.9,
                    }
                ]
                with patch("app.api.chat.search_documents", return_value=fake_chunks), patch(
                    "app.api.chat.generate_answer", return_value="Traditional RAG works."
                ):
                    chat_resp = client.post("/chat/", json={"query": "Does RAG work?"})
                self.assertEqual(chat_resp.status_code, 200)
                self.assertEqual(chat_resp.json()["answer"], "Traditional RAG works.")

                # Deleting conversation also deletes its LangGraph checkpoints
                del_resp = client.delete(f"/conversations/{conv_id}")
                self.assertEqual(del_resp.status_code, 200)


if __name__ == "__main__":
    unittest.main(verbosity=2)
