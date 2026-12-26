"""Automated tests for transactional conversation memory consistency in AskFlick."""

from __future__ import annotations

import asyncio
from contextlib import closing
import json
import sqlite3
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
from langchain_core.messages import AIMessage, AIMessageChunk, HumanMessage

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.agent.agent_runtime import run_agent_rag  # noqa: E402
from app.agent.agent_streaming import stream_agent_rag  # noqa: E402
from app.agent.memory import (  # noqa: E402
    close_checkpoint_service,
    commit_transactional_turn,
    delete_conversation_checkpoints,
    get_committed_checkpoint_ref,
    init_checkpoint_service,
    recover_interrupted_executions,
    restore_committed_context,
)
from app.core.config import Settings  # noqa: E402
from app.core.errors import ModelRateLimitError  # noqa: E402
from app.main import app  # noqa: E402
from app.services import conversation_store, document_registry  # noqa: E402


class ScriptedModel:
    """Deterministic mock chat model supporting both invoke() and stream()."""

    def __init__(self, stream_responder=None, invoke_responder=None):
        self._stream_responder = stream_responder
        self._invoke_responder = invoke_responder
        self.invocations: list[list[Any]] = []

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
        return iter(self._stream_responder(messages, len(self.invocations)))


def _parse_sse(raw_chunks: list[str]) -> list[tuple[str, dict[str, Any]]]:
    events: list[tuple[str, dict[str, Any]]] = []
    for block in "".join(raw_chunks).split("\n\n"):
        block = block.strip()
        if not block or block.startswith(":"):
            continue
        ev = "message"
        data_line = None
        for line in block.splitlines():
            if line.startswith("event:"):
                ev = line[6:].strip()
            elif line.startswith("data:"):
                data_line = line[5:].strip()
        if data_line is not None:
            events.append((ev, json.loads(data_line)))
    return events


class TestTransactionalMemory(unittest.TestCase):
    """Tests 1–19 for transactional conversation memory consistency."""

    def setUp(self):
        self._tmp_dir = tempfile.TemporaryDirectory()
        self.storage_dir = Path(self._tmp_dir.name)
        self.cp_db_path = self.storage_dir / "agent_checkpoints.db"
        self.doc_db_path = self.storage_dir / "documents.db"
        self.cfg = Settings(
            APP_ENV="test",
            STORAGE_DIR=self.storage_dir,
            LLM_PROVIDER="openai_compatible",
            LLM_BASE_URL="https://openrouter.ai/api/v1",
            LLM_API_KEY="sk-or-v1-test-secret",
            LLM_MODEL="openrouter/free",
            AGENT_LLM_MODEL="nvidia/nemotron-3.5-super-vl:free",
            AGENT_MEMORY_ENABLED=True,
            AGENT_CHECKPOINT_DB_PATH=self.cp_db_path,
            EMBEDDING_PROVIDER="ollama",
            EMBEDDING_MODEL="nomic-embed-text:latest",
        )
        self._patch_storage = patch.object(document_registry, "STORAGE_DIR", self.storage_dir)
        self._patch_db = patch.object(document_registry, "DB_PATH", self.doc_db_path)
        self._patch_storage.start()
        self._patch_db.start()
        document_registry.initialize_registry()
        conversation_store.initialize_conversation_tables()
        close_checkpoint_service()
        init_checkpoint_service(self.cfg)

    def tearDown(self):
        close_checkpoint_service()
        self._patch_db.stop()
        self._patch_storage.stop()
        self._tmp_dir.cleanup()

    def _new_conv(self) -> str:
        return conversation_store.create_conversation(title="New Chat")["id"]

    def test_01_successfully_committed_first_turn(self):
        conv_id = self._new_conv()
        llm = ScriptedModel(lambda msgs, step: [AIMessageChunk(content="8820")])
        chunks: list[str] = []

        async def run():
            async for ch in stream_agent_rag(
                "Multiply 245 by 36",
                conversation_id=conv_id,
                cfg=self.cfg,
                llm=llm,
                search_fn=MagicMock(),
            ):
                chunks.append(ch)

        asyncio.run(run())
        events = _parse_sse(chunks)
        self.assertEqual(events[-1][0], "completed")
        self.assertIsNotNone(get_committed_checkpoint_ref(conv_id))
        msgs = conversation_store.get_messages_for_conversation(conv_id)
        self.assertEqual(len(msgs), 2)
        self.assertEqual(msgs[1]["content"], "8820")

    def test_02_cancellation_before_llm_execution(self):
        conv_id = self._new_conv()
        llm_called = threading.Event()

        def responder(msgs, step):
            llm_called.set()
            return [AIMessageChunk(content="Should not run")]

        async def always_disconnected():
            return True

        async def run():
            gen = stream_agent_rag(
                "Hello",
                conversation_id=conv_id,
                cfg=self.cfg,
                llm=ScriptedModel(responder),
                search_fn=MagicMock(),
                is_disconnected=always_disconnected,
            )
            with self.assertRaises(asyncio.CancelledError):
                async for _ in gen:
                    pass

        asyncio.run(run())
        self.assertIsNone(get_committed_checkpoint_ref(conv_id))
        self.assertEqual(conversation_store.get_messages_for_conversation(conv_id), [])

    def test_03_cancellation_during_token_streaming(self):
        conv_id = self._new_conv()
        first_token_sent = threading.Event()
        disconnect_flag = threading.Event()

        def slow_tokens(msgs, step):
            yield AIMessageChunk(content="Part1 ")
            first_token_sent.set()
            time.sleep(0.08)
            yield AIMessageChunk(content="Part2")

        async def is_disc():
            return disconnect_flag.is_set()

        async def run():
            gen = stream_agent_rag(
                "Stream slow",
                conversation_id=conv_id,
                cfg=self.cfg,
                llm=ScriptedModel(slow_tokens),
                search_fn=MagicMock(),
                is_disconnected=is_disc,
            )
            with self.assertRaises(asyncio.CancelledError):
                async for ch in gen:
                    if "Part1" in ch:
                        disconnect_flag.set()

        asyncio.run(run())
        self.assertIsNone(get_committed_checkpoint_ref(conv_id))
        self.assertEqual(conversation_store.get_messages_for_conversation(conv_id), [])

    def test_04_cancellation_after_tool_execution(self):
        conv_id = self._new_conv()
        disconnect_flag = threading.Event()

        def responder(msgs, step):
            if step == 1:
                return [
                    AIMessageChunk(
                        content="",
                        tool_call_chunks=[
                            {"name": "add", "args": '{"a": 8820, "b": 1000}', "id": "t1", "index": 0}
                        ],
                    )
                ]
            time.sleep(0.08)
            return [AIMessageChunk(content="9820")]

        async def is_disc():
            return disconnect_flag.is_set()

        async def run():
            gen = stream_agent_rag(
                "Add 1000",
                conversation_id=conv_id,
                cfg=self.cfg,
                llm=ScriptedModel(responder),
                search_fn=MagicMock(),
                is_disconnected=is_disc,
            )
            with self.assertRaises(asyncio.CancelledError):
                async for ch in gen:
                    if "tool_completed" in ch:
                        disconnect_flag.set()

        asyncio.run(run())
        self.assertIsNone(get_committed_checkpoint_ref(conv_id))
        self.assertEqual(conversation_store.get_messages_for_conversation(conv_id), [])

    def test_05_cancellation_after_answer_generation_before_commit(self):
        conv_id = self._new_conv()
        commit_entered = threading.Event()
        allow_commit = threading.Event()
        disconnect_flag = threading.Event()

        # Turn 1 committed: 8820
        run_agent_rag(
            "245 * 36",
            conversation_id=conv_id,
            cfg=self.cfg,
            llm=ScriptedModel(invoke_responder=lambda m, s: AIMessage(content="8820")),
            search_fn=MagicMock(),
        )
        cp1 = get_committed_checkpoint_ref(conv_id)

        # Turn 2 generates 9820, then client disconnects before commit executes
        def turn2_commit_gate(result, cand_cp):
            commit_entered.set()
            allow_commit.wait(timeout=2.0)

        def turn2_stream(msgs, step):
            yield AIMessageChunk(content="9820")

        async def is_disc():
            return disconnect_flag.is_set()

        async def run_t2():
            gen = stream_agent_rag(
                "Add 1000",
                conversation_id=conv_id,
                cfg=self.cfg,
                llm=ScriptedModel(turn2_stream),
                search_fn=MagicMock(),
                is_disconnected=is_disc,
                on_complete_commit=turn2_commit_gate,
            )
            with self.assertRaises(asyncio.CancelledError):
                async for ch in gen:
                    if '"9820"' in ch:
                        disconnect_flag.set()

        asyncio.run(run_t2())
        self.assertEqual(get_committed_checkpoint_ref(conv_id), cp1)

        # Turn 3 must recall 8820, NOT 9820
        def turn3_check(msgs, step):
            joined = " ".join(str(m.content) for m in msgs)
            self.assertIn("8820", joined)
            self.assertNotIn("9820", joined)
            return AIMessage(content="Last committed result was 8820.")

        r3 = run_agent_rag(
            "What was my last result?",
            conversation_id=conv_id,
            cfg=self.cfg,
            llm=ScriptedModel(invoke_responder=turn3_check),
            search_fn=MagicMock(),
        )
        self.assertEqual(r3["answer"], "Last committed result was 8820.")

    def test_06_failed_provider_execution(self):
        conv_id = self._new_conv()
        run_agent_rag(
            "Save alpha",
            conversation_id=conv_id,
            cfg=self.cfg,
            llm=ScriptedModel(invoke_responder=lambda m, s: AIMessage(content="Alpha saved.")),
            search_fn=MagicMock(),
        )
        cp1 = get_committed_checkpoint_ref(conv_id)

        def fail_provider(msgs, step):
            raise ModelRateLimitError("429")

        with self.assertRaises(Exception):
            run_agent_rag(
                "Fail turn",
                conversation_id=conv_id,
                cfg=self.cfg,
                llm=ScriptedModel(invoke_responder=fail_provider),
                search_fn=MagicMock(),
            )
        self.assertEqual(get_committed_checkpoint_ref(conv_id), cp1)
        self.assertEqual(len(conversation_store.get_messages_for_conversation(conv_id)), 2)

    def test_07_failure_during_conversation_persistence(self):
        conv_id = self._new_conv()
        run_agent_rag(
            "Turn 1",
            conversation_id=conv_id,
            cfg=self.cfg,
            llm=ScriptedModel(invoke_responder=lambda m, s: AIMessage(content="Answer 1")),
            search_fn=MagicMock(),
        )
        cp1 = get_committed_checkpoint_ref(conv_id)

        chunks: list[str] = []

        async def run():
            with patch(
                "app.services.conversation_store.commit_agent_run_turn",
                side_effect=RuntimeError("Disk full"),
            ):
                async for ch in stream_agent_rag(
                    "Turn 2 uncommitted",
                    conversation_id=conv_id,
                    cfg=self.cfg,
                    llm=ScriptedModel(lambda m, s: [AIMessageChunk(content="Answer 2")]),
                    search_fn=MagicMock(),
                ):
                    chunks.append(ch)

        asyncio.run(run())
        events = _parse_sse(chunks)
        self.assertEqual(events[-1][0], "error")
        self.assertEqual(get_committed_checkpoint_ref(conv_id), cp1)

        # Turn 3 must NOT see Turn 2's uncommitted "Answer 2"
        def verify(msgs, step):
            joined = " ".join(str(m.content) for m in msgs)
            self.assertNotIn("Answer 2", joined)
            return AIMessage(content="Only Answer 1 exists.")

        r3 = run_agent_rag(
            "Recall",
            conversation_id=conv_id,
            cfg=self.cfg,
            llm=ScriptedModel(invoke_responder=verify),
            search_fn=MagicMock(),
        )
        self.assertEqual(r3["answer"], "Only Answer 1 exists.")

    def test_08_restoration_of_previous_committed_result(self):
        conv_id = self._new_conv()
        run_agent_rag(
            "245 * 36",
            conversation_id=conv_id,
            cfg=self.cfg,
            llm=ScriptedModel(invoke_responder=lambda m, s: AIMessage(content="8820")),
            search_fn=MagicMock(),
        )
        ctx = restore_committed_context(conv_id)
        self.assertIsNotNone(ctx)
        self.assertEqual(ctx["message_count"], 2)
        self.assertEqual(ctx["messages"][-1].content, "8820")

    def test_09_application_restart_after_interrupted_execution(self):
        conv_id = self._new_conv()
        run_agent_rag(
            "Turn 1",
            conversation_id=conv_id,
            cfg=self.cfg,
            llm=ScriptedModel(invoke_responder=lambda m, s: AIMessage(content="Committed 1")),
            search_fn=MagicMock(),
        )
        cp1 = get_committed_checkpoint_ref(conv_id)
        # Simulate crash leaving a 'running' row in agent_runs
        stale_run = str(uuid4())
        conversation_store.create_agent_run(stale_run, conv_id, cp1)

        close_checkpoint_service()
        init_checkpoint_service(self.cfg)
        reconciled = recover_interrupted_executions()
        self.assertEqual(reconciled, 1)
        self.assertEqual(conversation_store.get_agent_run(stale_run)["status"], "failed")
        self.assertEqual(get_committed_checkpoint_ref(conv_id), cp1)

    def test_10_application_restart_during_commit(self):
        conv_id = self._new_conv()
        run_id = str(uuid4())
        conversation_store.create_agent_run(run_id, conv_id, None)
        res = commit_transactional_turn(
            run_id=run_id,
            conversation_id=conv_id,
            candidate_checkpoint_id="cp-commit-1",
            user_content="Q1",
            assistant_content="A1",
        )
        self.assertFalse(res["already_committed"])
        # Restart and reconcile: committed run stays committed
        close_checkpoint_service()
        init_checkpoint_service(self.cfg)
        self.assertEqual(recover_interrupted_executions(), 0)
        self.assertEqual(get_committed_checkpoint_ref(conv_id), "cp-commit-1")

    def test_11_repeated_commit_attempts_without_duplicate_messages(self):
        conv_id = self._new_conv()
        run_id = str(uuid4())
        conversation_store.create_agent_run(run_id, conv_id, None)
        r1 = commit_transactional_turn(
            run_id=run_id,
            conversation_id=conv_id,
            candidate_checkpoint_id="cp-1",
            user_content="Hello",
            assistant_content="World",
        )
        r2 = commit_transactional_turn(
            run_id=run_id,
            conversation_id=conv_id,
            candidate_checkpoint_id="cp-1",
            user_content="Hello",
            assistant_content="World",
        )
        self.assertFalse(r1["already_committed"])
        self.assertTrue(r2["already_committed"])
        self.assertEqual(len(conversation_store.get_messages_for_conversation(conv_id)), 2)

    def test_12_13_same_thread_concurrency_and_blocked_worker_beyond_5s(self):
        conv_id = self._new_conv()
        worker_entered = threading.Event()
        release_worker = threading.Event()
        second_started = threading.Event()

        def slow_blocking_stream(msgs, step):
            worker_entered.set()
            release_worker.wait(timeout=3.0)
            yield AIMessageChunk(content="Late finish")

        # Run 1: disconnects while worker is still blocked; worker_join_timeout=0.1 simulates
        # a worker staying blocked beyond join timeout. Lock must remain held until worker exits!
        async def run_cancelled_slow():
            gen = stream_agent_rag(
                "Slow blocked",
                conversation_id=conv_id,
                cfg=self.cfg,
                llm=ScriptedModel(slow_blocking_stream),
                search_fn=MagicMock(),
                worker_join_timeout=0.05,
            )
            async for _ in gen:
                # Cancel right after agent_started once worker entered
                worker_entered.wait(timeout=1.0)
                await gen.aclose()
                break

        asyncio.run(run_cancelled_slow())

        # Start Run 2 on the SAME conversation_id in a background thread;
        # it must wait for Run 1's worker to release the conversation lock.
        def run_second():
            second_started.set()
            return run_agent_rag(
                "Second after cancel",
                conversation_id=conv_id,
                cfg=self.cfg,
                llm=ScriptedModel(invoke_responder=lambda m, s: AIMessage(content="Clean second")),
                search_fn=MagicMock(),
            )

        with ThreadPoolExecutor(max_workers=1) as pool:
            fut = pool.submit(run_second)
            second_started.wait(timeout=1.0)
            time.sleep(0.08)
            # Run 2 is still waiting on lock while Run 1 worker is blocked
            self.assertFalse(fut.done())
            release_worker.set()
            res2 = fut.result(timeout=3.0)

        self.assertEqual(res2["answer"], "Clean second")
        # Run 1 was cancelled so only Run 2's 2 messages exist
        self.assertEqual(len(conversation_store.get_messages_for_conversation(conv_id)), 2)

    def test_14_queue_saturation_followed_by_client_disconnection(self):
        conv_id = self._new_conv()
        disconnect_flag = threading.Event()

        def many_tokens(msgs, step):
            for i in range(20):
                yield AIMessageChunk(content=f"t{i} ")

        async def is_disc():
            return disconnect_flag.is_set()

        async def run():
            gen = stream_agent_rag(
                "Flood queue",
                conversation_id=conv_id,
                cfg=self.cfg,
                llm=ScriptedModel(many_tokens),
                search_fn=MagicMock(),
                is_disconnected=is_disc,
                queue_maxsize=2,
            )
            with self.assertRaises(asyncio.CancelledError):
                async for ch in gen:
                    if "t0" in ch:
                        disconnect_flag.set()

        asyncio.run(run())
        self.assertIsNone(get_committed_checkpoint_ref(conv_id))

    def test_15_no_stale_tool_results_or_citations_after_rollback(self):
        conv_id = self._new_conv()
        doc_id = str(uuid4())
        search_mock = MagicMock(
            return_value=[
                {
                    "document_id": doc_id,
                    "source": "secret.pdf",
                    "page_number": 1,
                    "chunk_id": 1,
                    "text": "ROLLBACK_SECRET_FACT",
                    "similarity": 0.9,
                }
            ]
        )

        def fail_after_retrieval(msgs, step):
            if step == 1:
                return AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "search_documents_tool",
                            "args": {"query": "secret", "top_k": 1},
                            "id": "r1",
                        }
                    ],
                )
            raise ModelRateLimitError("429")

        with self.assertRaises(Exception):
            run_agent_rag(
                "Get secret",
                conversation_id=conv_id,
                cfg=self.cfg,
                llm=ScriptedModel(invoke_responder=fail_after_retrieval),
                search_fn=search_mock,
            )

        def check_no_stale(msgs, step):
            self.assertNotIn("ROLLBACK_SECRET_FACT", " ".join(str(m.content) for m in msgs))
            return AIMessage(content="No prior retrieval.")

        r2 = run_agent_rag(
            "What did you find?",
            conversation_id=conv_id,
            cfg=self.cfg,
            llm=ScriptedModel(invoke_responder=check_no_stale),
            search_fn=search_mock,
        )
        self.assertEqual(r2["total_sources"], 0)
        self.assertEqual(r2["sources"], [])

    def test_16_successful_commit_followed_by_client_disconnection(self):
        conv_id = self._new_conv()
        committed_event = threading.Event()

        def responder(msgs, step):
            return [AIMessageChunk(content="Committed before disconnect")]

        def commit_hook(result, cand_cp):
            commit_transactional_turn(
                run_id=result["run_id"],
                conversation_id=conv_id,
                candidate_checkpoint_id=cand_cp,
                user_content="Q",
                assistant_content=result["answer"],
                sources=result["sources"],
            )
            committed_event.set()

        async def run():
            gen = stream_agent_rag(
                "Q",
                conversation_id=conv_id,
                cfg=self.cfg,
                llm=ScriptedModel(responder),
                search_fn=MagicMock(),
                on_complete_commit=commit_hook,
            )
            async for ch in gen:
                if '"citations"' in ch:
                    await gen.aclose()
                    break

        asyncio.run(run())
        self.assertTrue(committed_event.is_set())
        self.assertIsNotNone(get_committed_checkpoint_ref(conv_id))
        self.assertEqual(len(conversation_store.get_messages_for_conversation(conv_id)), 2)

    def test_17_conversation_deletion_and_cleanup(self):
        conv_id = self._new_conv()
        run_agent_rag(
            "Hello",
            conversation_id=conv_id,
            cfg=self.cfg,
            llm=ScriptedModel(invoke_responder=lambda m, s: AIMessage(content="Hi")),
            search_fn=MagicMock(),
        )
        self.assertTrue(conversation_store.delete_conversation(conv_id))
        delete_conversation_checkpoints(conv_id)
        self.assertIsNone(restore_committed_context(conv_id))

    def test_18_existing_conversation_migration_and_compatibility(self):
        # Create a legacy conversations table WITHOUT committed_checkpoint_id
        legacy_db = self.storage_dir / "legacy.db"
        with closing(sqlite3.connect(str(legacy_db))) as conn:
            with conn:
                conn.execute(
                    "CREATE TABLE conversations (id TEXT PRIMARY KEY, title TEXT NOT NULL, created_at TEXT NOT NULL, updated_at TEXT NOT NULL)"
                )
                conn.execute(
                    "INSERT INTO conversations VALUES ('legacy-1', 'Old Chat', '2026-01-01', '2026-01-01')"
                )
        with patch.object(document_registry, "DB_PATH", legacy_db):
            conversation_store.initialize_conversation_tables()
            self.assertIsNone(conversation_store.get_committed_checkpoint_id("legacy-1"))

    def test_19_stateless_execution_compatibility(self):
        res = run_agent_rag(
            "Stateless ping",
            cfg=self.cfg,
            llm=ScriptedModel(invoke_responder=lambda m, s: AIMessage(content="Stateless pong")),
            search_fn=MagicMock(),
        )
        self.assertIsNone(res["conversation_id"])
        self.assertEqual(res["answer"], "Stateless pong")


if __name__ == "__main__":
    unittest.main(verbosity=2)
