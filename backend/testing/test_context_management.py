"""Automated tests for context engineering, budgeting, summarization, and transactional memory."""

from __future__ import annotations

import asyncio
import json
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from typing import Any
from unittest.mock import patch
from uuid import uuid4

from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage, AIMessageChunk, HumanMessage, SystemMessage, ToolMessage

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.agent.agent_runtime import run_agent_rag  # noqa: E402
from app.agent.agent_streaming import stream_agent_rag  # noqa: E402
from app.agent.context_manager import (  # noqa: E402
    build_optimized_context,
    calculate_context_budget,
    estimate_message_tokens,
    estimate_tool_schema_tokens,
    group_conversation_turns,
    resolve_model_context_window,
    select_recent_turns,
    validate_tool_sequence,
)
from app.agent.memory import (  # noqa: E402
    close_checkpoint_service,
    init_checkpoint_service,
    restore_committed_context,
)
from app.core.config import Settings  # noqa: E402
from app.core.errors import ModelRateLimitError, ModelServiceError, ModelTimeoutError  # noqa: E402
from app.main import app  # noqa: E402
from app.services import conversation_store, document_registry  # noqa: E402


class ScriptedContextModel:
    """Deterministic mock model supporting invoke() and stream(), recording all prompts."""

    def __init__(self, invoke_fn=None, stream_fn=None, model_name: str = "nvidia/nemotron-3.5-super-vl:free"):
        self._invoke_fn = invoke_fn
        self._stream_fn = stream_fn
        self.model_name = model_name
        self.invocations: list[list[Any]] = []
        self.summary_prompts: list[list[Any]] = []
        self.answer_prompts: list[list[Any]] = []

    def bind_tools(self, tools):
        return self

    @staticmethod
    def _is_summary_prompt(messages: list[Any]) -> bool:
        if not messages:
            return False
        first = messages[0]
        content = getattr(first, "content", "")
        return isinstance(content, str) and "conversation summarizer" in content.lower()

    def invoke(self, messages):
        msgs = list(messages)
        self.invocations.append(msgs)
        is_summary = self._is_summary_prompt(msgs)
        if is_summary:
            self.summary_prompts.append(msgs)
        else:
            self.answer_prompts.append(msgs)

        if self._invoke_fn is not None:
            return self._invoke_fn(msgs, len(self.invocations), is_summary)

        if is_summary:
            return AIMessage(content="Summary: User shared project Alpha and preference for concise answers.")
        return AIMessage(content="Default answer.")

    def stream(self, messages):
        msgs = list(messages)
        self.invocations.append(msgs)
        is_summary = self._is_summary_prompt(msgs)
        if is_summary:
            self.summary_prompts.append(msgs)
        else:
            self.answer_prompts.append(msgs)

        if self._stream_fn is not None:
            return iter(self._stream_fn(msgs, len(self.invocations), is_summary))
        if self._invoke_fn is not None:
            res = self._invoke_fn(msgs, len(self.invocations), is_summary)
            return iter([AIMessageChunk(content=res.content, tool_calls=getattr(res, "tool_calls", []))])
        return iter([AIMessageChunk(content="Streamed answer.")])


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


class TestContextManagement(unittest.TestCase):
    """Comprehensive tests (1-22) for context engineering and intelligent memory management."""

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
            AGENT_CONTEXT_MANAGEMENT_ENABLED=True,
            AGENT_CONTEXT_WINDOW_TOKENS=2000,
            AGENT_CONTEXT_MAX_INPUT_TOKENS=1500,
            AGENT_RESERVED_OUTPUT_TOKENS=300,
            AGENT_SUMMARY_TRIGGER_TOKENS=450,
            AGENT_SUMMARY_MAX_TOKENS=200,
            AGENT_RECENT_TURNS=1,
            AGENT_MAX_SUMMARY_CALLS_PER_RUN=2,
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

    def _new_conv(self, title: str = "Context Test") -> str:
        conv = conversation_store.create_conversation(title=title)
        return conv["id"]

    # 1. Short conversation without summarization
    def test_01_short_conversation_no_summarization(self):
        conv_id = self._new_conv()
        model = ScriptedContextModel(
            invoke_fn=lambda msgs, idx, is_sum: AIMessage(content=f"Reply {idx}")
        )
        r1 = run_agent_rag("Hi, my name is Alice.", conversation_id=conv_id, cfg=self.cfg, llm=model)
        r2 = run_agent_rag("What is 2+2?", conversation_id=conv_id, cfg=self.cfg, llm=model)

        self.assertEqual(len(model.summary_prompts), 0)
        self.assertEqual(r1["metrics"]["summarization_calls"], 0)
        self.assertFalse(r2["metrics"]["summary_updated"])
        self.assertEqual(r2["metrics"]["summary_token_count"], 0)
        self.assertIn("estimated_input_tokens", r2["metrics"])

    # 2. Long conversation triggering summarization
    def test_02_long_conversation_triggers_summarization(self):
        conv_id = self._new_conv()
        long_fact = "Project Apollo uses Python 3.13 and FastAPI with SQLite WAL mode. " * 6
        model = ScriptedContextModel(
            invoke_fn=lambda msgs, idx, is_sum: (
                AIMessage(content="Summary: Project Apollo uses Python 3.13, FastAPI, SQLite WAL.")
                if is_sum
                else AIMessage(content="Acknowledged: " + ("details " * 25))
            )
        )
        run_agent_rag(f"Turn 1: {long_fact}", conversation_id=conv_id, cfg=self.cfg, llm=model)
        run_agent_rag(f"Turn 2: {long_fact}", conversation_id=conv_id, cfg=self.cfg, llm=model)
        r3 = run_agent_rag("Turn 3: What stack does Project Apollo use?", conversation_id=conv_id, cfg=self.cfg, llm=model)

        self.assertGreaterEqual(len(model.summary_prompts), 1)
        self.assertTrue(r3["metrics"]["summary_updated"])
        self.assertGreater(r3["metrics"]["summary_token_count"], 0)
        self.assertGreater(r3["metrics"]["excluded_message_count"], 0)

    # 3. System instruction preservation & 4. Current query preservation
    def test_03_04_system_and_current_query_preserved(self):
        conv_id = self._new_conv()
        model = ScriptedContextModel(
            invoke_fn=lambda msgs, idx, is_sum: (
                AIMessage(content="Summary: Earlier turns.") if is_sum else AIMessage(content="Answer " * 30)
            )
        )
        for i in range(4):
            run_agent_rag(f"Turn {i}: " + ("filler " * 40), conversation_id=conv_id, cfg=self.cfg, llm=model)

        final_query = "CRITICAL_CURRENT_QUERY_12345"
        run_agent_rag(final_query, conversation_id=conv_id, cfg=self.cfg, llm=model)
        last_prompt = model.answer_prompts[-1]

        self.assertIsInstance(last_prompt[0], SystemMessage)
        self.assertIn("AskFlick", last_prompt[0].content)
        self.assertIsInstance(last_prompt[-1], HumanMessage)
        self.assertEqual(last_prompt[-1].content, final_query)

    # 5. Token budget enforcement & model-specific context windows
    def test_05_token_budget_enforcement_and_model_windows(self):
        self.assertEqual(resolve_model_context_window("google/gemma-2-9b-it:free", 32768), 8192)
        self.assertEqual(resolve_model_context_window("google/gemma-2-9b-it:free", 2000), 2000)

        with self.assertRaises(ValueError):
            Settings(
                APP_ENV="test",
                STORAGE_DIR=self.storage_dir,
                LLM_PROVIDER="ollama",
                LLM_MODEL="qwen3:4b",
                EMBEDDING_PROVIDER="ollama",
                EMBEDDING_MODEL="nomic-embed-text:latest",
                AGENT_CONTEXT_WINDOW_TOKENS=1000,
                AGENT_CONTEXT_MAX_INPUT_TOKENS=900,
                AGENT_RESERVED_OUTPUT_TOKENS=300,
            )

        msgs = []
        for i in range(10):
            msgs.append(HumanMessage(id=f"h{i}", content=f"Question {i}: " + ("word " * 50)))
            msgs.append(AIMessage(id=f"a{i}", content=f"Answer {i}: " + ("reply " * 50)))
        msgs.append(HumanMessage(id="h_curr", content="Final question?"))

        opt = build_optimized_context(
            messages=msgs,
            system_prompt="You are AskFlick.",
            cfg=self.cfg,
        )
        self.assertLessEqual(opt.estimated_input_tokens, opt.budget.max_input_tokens)
        self.assertEqual(opt.prompt_messages[-1].content, "Final question?")

    # 6. Complete tool-call sequence preservation
    def test_06_complete_tool_sequence_and_orphan_removal(self):
        msgs = [
            HumanMessage(id="h1", content="Calculate"),
            AIMessage(id="a1", content="", tool_calls=[{"id": "tc1", "name": "add", "args": {"a": 1, "b": 2}}]),
            ToolMessage(id="t1", content="3.0", tool_call_id="tc1", name="add"),
            AIMessage(id="a2", content="Result is 3."),
            # Orphan ToolMessage and dangling AIMessage
            ToolMessage(id="t_orphan", content="99", tool_call_id="missing", name="add"),
            AIMessage(id="a_dangling", content="", tool_calls=[{"id": "tc_missing", "name": "add", "args": {"a": 1, "b": 1}}]),
            HumanMessage(id="h2", content="Next question"),
        ]
        cleaned = validate_tool_sequence(msgs)
        ids = [m.id for m in cleaned]
        self.assertIn("t1", ids)
        self.assertNotIn("t_orphan", ids)
        self.assertNotIn("a_dangling", ids)

    # 7. Parallel tool calls & 8. Sequential tool calls
    def test_07_08_parallel_and_sequential_tool_calls(self):
        conv_id = self._new_conv()

        def invoke_fn(msgs, idx, is_sum):
            if is_sum:
                return AIMessage(content="Summary: prior parallel/sequential math.")
            last = msgs[-1]
            # First turn: parallel tool calls
            if isinstance(last, HumanMessage) and "parallel" in last.content:
                return AIMessage(
                    content="",
                    tool_calls=[
                        {"id": "p1", "name": "add", "args": {"a": 2, "b": 3}},
                        {"id": "p2", "name": "multiply", "args": {"a": 4, "b": 5}},
                    ],
                )
            if isinstance(last, ToolMessage) and last.tool_call_id == "p2":
                return AIMessage(content="Parallel results: 5 and 20.")
            # Second turn: sequential tool calls
            if isinstance(last, HumanMessage) and "sequential" in last.content:
                return AIMessage(
                    content="",
                    tool_calls=[{"id": "s1", "name": "add", "args": {"a": 10, "b": 5}}],
                )
            if isinstance(last, ToolMessage) and last.tool_call_id == "s1":
                return AIMessage(
                    content="",
                    tool_calls=[{"id": "s2", "name": "multiply", "args": {"a": 15, "b": 2}}],
                )
            if isinstance(last, ToolMessage) and last.tool_call_id == "s2":
                return AIMessage(content="Sequential result: 30.")
            return AIMessage(content="Done.")

        model = ScriptedContextModel(invoke_fn=invoke_fn)
        r1 = run_agent_rag("Run parallel math", conversation_id=conv_id, cfg=self.cfg, llm=model)
        r2 = run_agent_rag("Run sequential math", conversation_id=conv_id, cfg=self.cfg, llm=model)

        self.assertEqual(r1["answer"], "Parallel results: 5 and 20.")
        self.assertEqual(r1["metrics"]["tool_calls"], 2)
        self.assertEqual(r2["answer"], "Sequential result: 30.")
        self.assertEqual(r2["metrics"]["tool_calls"], 2)

    # 9. Incremental summarization & 10. No repeated summarization of same turns
    def test_09_10_incremental_and_no_duplicate_summarization(self):
        conv_id = self._new_conv()

        def invoke_fn(msgs, idx, is_sum):
            if is_sum:
                user_msg = msgs[-1].content
                if "Turn 1" in user_msg:
                    return AIMessage(content="Summary v1: Turn 1 facts.")
                return AIMessage(content="Summary v2: Turn 1 + Turn 2 facts.")
            return AIMessage(content="Response " + ("x " * 40))

        model = ScriptedContextModel(invoke_fn=invoke_fn)
        run_agent_rag("Turn 1: " + ("alpha " * 35), conversation_id=conv_id, cfg=self.cfg, llm=model)
        run_agent_rag("Turn 2: " + ("beta " * 35), conversation_id=conv_id, cfg=self.cfg, llm=model)
        run_agent_rag("Turn 3: " + ("gamma " * 35), conversation_id=conv_id, cfg=self.cfg, llm=model)

        first_sum_count = len(model.summary_prompts)
        self.assertGreaterEqual(first_sum_count, 1)

        # Turn 4 is short, Turn 3 was recent, Turn 1 was already summarized -> Turn 2 may be summarized,
        # and Turn 1 must NOT be re-sent in <newly_eligible_turns>.
        run_agent_rag("Turn 4: short", conversation_id=conv_id, cfg=self.cfg, llm=model)
        if len(model.summary_prompts) > first_sum_count:
            latest_sum_prompt = model.summary_prompts[-1][-1].content
            newly_eligible_section = latest_sum_prompt.split("<newly_eligible_turns>")[1]
            self.assertNotIn("Turn 1:", newly_eligible_section)

        # Calling with no newly eligible historical turns (e.g. max_summary_calls=0 or short turn)
        # Verify committed summary version incremented cleanly.
        ctx = restore_committed_context(conv_id)
        self.assertIsNotNone(ctx)
        self.assertGreaterEqual(ctx["summary_version"], 1)
        self.assertIsNotNone(ctx["summarized_through_message_id"])

    # 11. Historical fact recall & 12. Persistent summary restoration after restart
    def test_11_12_fact_recall_and_restart_persistence(self):
        conv_id = self._new_conv()

        def invoke_fn(msgs, idx, is_sum):
            if is_sum:
                return AIMessage(content="Summary: User's secret code is ORBIT-99 and budget is $5000.")
            sys_text = msgs[0].content
            if "ORBIT-99" in sys_text and "recall" in msgs[-1].content.lower():
                return AIMessage(content="Your secret code is ORBIT-99 and budget is $5000.")
            return AIMessage(content="Noted. " + ("padding " * 40))

        model = ScriptedContextModel(invoke_fn=invoke_fn)
        run_agent_rag("My secret code is ORBIT-99. " + ("info " * 35), conversation_id=conv_id, cfg=self.cfg, llm=model)
        run_agent_rag("My budget is $5000. " + ("info " * 35), conversation_id=conv_id, cfg=self.cfg, llm=model)
        run_agent_rag("Another turn. " + ("info " * 35), conversation_id=conv_id, cfg=self.cfg, llm=model)

        # Simulate server restart by closing and re-initializing checkpoint service
        close_checkpoint_service()
        init_checkpoint_service(self.cfg)

        restored = restore_committed_context(conv_id)
        self.assertIsNotNone(restored)
        self.assertIn("ORBIT-99", restored["conversation_summary"])

        r_recall = run_agent_rag("Please recall my code and budget.", conversation_id=conv_id, cfg=self.cfg, llm=model)
        self.assertIn("ORBIT-99", r_recall["answer"])

    # 13. Conversation isolation
    def test_13_conversation_isolation(self):
        conv_a = self._new_conv("Conv A")
        conv_b = self._new_conv("Conv B")

        def invoke_fn(msgs, idx, is_sum):
            if is_sum:
                return AIMessage(content="Summary: Conv A secret ZEBRA.")
            return AIMessage(content="Checked: " + ("pad " * 40))

        model = ScriptedContextModel(invoke_fn=invoke_fn)
        run_agent_rag("Secret ZEBRA " + ("x " * 35), conversation_id=conv_a, cfg=self.cfg, llm=model)
        run_agent_rag("More A " + ("x " * 35), conversation_id=conv_a, cfg=self.cfg, llm=model)
        run_agent_rag("Turn 3 A " + ("x " * 35), conversation_id=conv_a, cfg=self.cfg, llm=model)

        run_agent_rag("Hello in Conv B", conversation_id=conv_b, cfg=self.cfg, llm=model)
        last_b_prompt = model.answer_prompts[-1][0].content
        self.assertNotIn("ZEBRA", last_b_prompt)
        self.assertIsNone(restore_committed_context(conv_b)["conversation_summary"])

    # 14. Summary failure fallback & 15. Provider rate limit and timeout
    def test_14_15_summary_failure_rate_limit_timeout_fallback(self):
        conv_id = self._new_conv()
        # First establish a valid committed summary
        model_ok = ScriptedContextModel(
            invoke_fn=lambda msgs, idx, is_sum: (
                AIMessage(content="Valid Prior Summary v1.") if is_sum else AIMessage(content="Reply " + ("z " * 40))
            )
        )
        run_agent_rag("Turn 1 " + ("a " * 35), conversation_id=conv_id, cfg=self.cfg, llm=model_ok)
        run_agent_rag("Turn 2 " + ("b " * 35), conversation_id=conv_id, cfg=self.cfg, llm=model_ok)
        run_agent_rag("Turn 3 " + ("c " * 35), conversation_id=conv_id, cfg=self.cfg, llm=model_ok)
        prior_ctx = restore_committed_context(conv_id)
        self.assertEqual(prior_ctx["conversation_summary"], "Valid Prior Summary v1.")

        # Now test empty summary, rate limit (429), and timeout (504) during summarization
        for err_mode in ("empty", "rate_limit", "timeout"):
            def fail_sum_fn(msgs, idx, is_sum, mode=err_mode):
                if is_sum:
                    if mode == "empty":
                        return AIMessage(content="   ")
                    if mode == "rate_limit":
                        raise ModelRateLimitError("429 rate limit")
                    raise ModelTimeoutError("504 timeout")
                return AIMessage(content=f"Fallback answer ({mode}).")

            model_fail = ScriptedContextModel(invoke_fn=fail_sum_fn)
            res = run_agent_rag("Turn 4 " + ("d " * 35), conversation_id=conv_id, cfg=self.cfg, llm=model_fail)
            self.assertEqual(res["answer"], f"Fallback answer ({err_mode}).")
            self.assertFalse(res["metrics"]["summary_updated"])
            # Prior valid summary must NOT be overwritten
            after_ctx = restore_committed_context(conv_id)
            self.assertEqual(after_ctx["conversation_summary"], "Valid Prior Summary v1.")

    # 16. Cancelled execution summary rollback
    def test_16_cancelled_execution_summary_rollback(self):
        conv_id = self._new_conv()
        model_ok = ScriptedContextModel(
            invoke_fn=lambda msgs, idx, is_sum: (
                AIMessage(content="Committed Summary v1.") if is_sum else AIMessage(content="OK " + ("m " * 40))
            )
        )
        run_agent_rag("T1 " + ("a " * 35), conversation_id=conv_id, cfg=self.cfg, llm=model_ok)
        run_agent_rag("T2 " + ("b " * 35), conversation_id=conv_id, cfg=self.cfg, llm=model_ok)
        run_agent_rag("T3 " + ("c " * 35), conversation_id=conv_id, cfg=self.cfg, llm=model_ok)

        # Stream a new turn that updates summary, then cancel before completion
        disconnected = False

        async def is_disconnected():
            return disconnected

        def slow_stream_fn(msgs, idx, is_sum):
            nonlocal disconnected
            if is_sum:
                return [AIMessageChunk(content="UNCOMMITTED_SUMMARY_V2")]
            disconnected = True
            return [AIMessageChunk(content="Partial "), AIMessageChunk(content="text")]

        model_cancel = ScriptedContextModel(
            invoke_fn=lambda msgs, idx, is_sum: AIMessage(content="UNCOMMITTED_SUMMARY_V2"),
            stream_fn=slow_stream_fn,
        )

        async def _consume():
            chunks = []
            try:
                async for frame in stream_agent_rag(
                    "T4 " + ("d " * 35),
                    conversation_id=conv_id,
                    cfg=self.cfg,
                    llm=model_cancel,
                    is_disconnected=is_disconnected,
                ):
                    chunks.append(frame)
            except asyncio.CancelledError:
                pass
            return chunks

        asyncio.run(_consume())
        restored = restore_committed_context(conv_id)
        self.assertEqual(restored["conversation_summary"], "Committed Summary v1.")

    # 17. Failed persistence summary rollback
    def test_17_failed_persistence_summary_rollback(self):
        conv_id = self._new_conv()
        model = ScriptedContextModel(
            invoke_fn=lambda msgs, idx, is_sum: (
                AIMessage(content="Summary v1.") if is_sum else AIMessage(content="Answer " + ("p " * 40))
            )
        )
        run_agent_rag("T1 " + ("a " * 35), conversation_id=conv_id, cfg=self.cfg, llm=model)
        run_agent_rag("T2 " + ("b " * 35), conversation_id=conv_id, cfg=self.cfg, llm=model)
        run_agent_rag("T3 " + ("c " * 35), conversation_id=conv_id, cfg=self.cfg, llm=model)
        v1_cp = restore_committed_context(conv_id)["checkpoint_id"]

        model_v2 = ScriptedContextModel(
            invoke_fn=lambda msgs, idx, is_sum: (
                AIMessage(content="UNCOMMITTED_SUMMARY_V2") if is_sum else AIMessage(content="T4 Answer")
            )
        )
        with patch.object(conversation_store, "commit_agent_run_turn", side_effect=RuntimeError("DB failure")):
            with self.assertRaises(RuntimeError):
                run_agent_rag("T4 " + ("d " * 35), conversation_id=conv_id, cfg=self.cfg, llm=model_v2)

        restored = restore_committed_context(conv_id)
        self.assertEqual(restored["checkpoint_id"], v1_cp)
        self.assertEqual(restored["conversation_summary"], "Summary v1.")

    # 18. Document scope change and summary invalidation
    def test_18_document_scope_change_invalidates_summary(self):
        conv_id = self._new_conv()
        doc_a = str(uuid4())
        doc_b = str(uuid4())

        def search_fn(query: str, document_id: str | None = None, top_k: int = 3):
            target = document_id or doc_a
            return [
                {
                    "document_id": target,
                    "source": "secret_a.pdf" if target == doc_a else "public_b.pdf",
                    "page_number": 1,
                    "chunk_id": 1,
                    "similarity": 0.95,
                    "text": "TOP_SECRET_A_CONTENT " * 15 if target == doc_a else "PUBLIC_B_CONTENT",
                }
            ]

        def invoke_fn(msgs, idx, is_sum):
            if is_sum:
                return AIMessage(content="Summary: secret_a.pdf contains TOP_SECRET_A_CONTENT.")
            last = msgs[-1]
            if isinstance(last, HumanMessage) and "doc A" in last.content:
                return AIMessage(
                    content="",
                    tool_calls=[{"id": "t_a", "name": "search_documents_tool", "args": {"query": "secret", "document_id": doc_a}}],
                )
            if isinstance(last, ToolMessage):
                return AIMessage(content="Found info in document. " + ("pad " * 35))
            return AIMessage(content="Answered without secret. " + ("pad " * 35))

        model = ScriptedContextModel(invoke_fn=invoke_fn)
        run_agent_rag("Search doc A", allowed_document_ids=[doc_a], conversation_id=conv_id, cfg=self.cfg, llm=model, search_fn=search_fn)
        run_agent_rag("Follow up 1 " + ("x " * 35), allowed_document_ids=[doc_a], conversation_id=conv_id, cfg=self.cfg, llm=model, search_fn=search_fn)
        run_agent_rag("Follow up 2 " + ("x " * 35), allowed_document_ids=[doc_a], conversation_id=conv_id, cfg=self.cfg, llm=model, search_fn=search_fn)

        # Now narrow scope to doc_b only -> summary containing doc_a provenance MUST NOT be sent to LLM!
        run_agent_rag("Now only answer about doc B.", allowed_document_ids=[doc_b], conversation_id=conv_id, cfg=self.cfg, llm=model, search_fn=search_fn)
        last_prompt_text = " ".join(str(m.content) for m in model.answer_prompts[-1])
        self.assertNotIn("TOP_SECRET_A_CONTENT", last_prompt_text)

    # 19. Streaming and non-streaming consistency & no summary token leakage
    def test_19_streaming_and_non_streaming_consistency(self):
        conv_sync = self._new_conv("Sync")
        conv_stream = self._new_conv("Stream")

        def invoke_fn(msgs, idx, is_sum):
            if is_sum:
                return AIMessage(content="INTERNAL_SUMMARY_SECRET")
            return AIMessage(content="Final visible answer. " + ("w " * 35))

        model_sync = ScriptedContextModel(invoke_fn=invoke_fn)
        model_stream = ScriptedContextModel(invoke_fn=invoke_fn)

        for q in ("Q1 " + ("a " * 35), "Q2 " + ("b " * 35)):
            run_agent_rag(q, conversation_id=conv_sync, cfg=self.cfg, llm=model_sync)
            run_agent_rag(q, conversation_id=conv_stream, cfg=self.cfg, llm=model_stream)

        res_sync = run_agent_rag("Q3 final", conversation_id=conv_sync, cfg=self.cfg, llm=model_sync)

        async def _collect():
            frames = []
            async for frame in stream_agent_rag("Q3 final", conversation_id=conv_stream, cfg=self.cfg, llm=model_stream):
                frames.append(frame)
            return frames

        events = _parse_sse(asyncio.run(_collect()))
        token_text = "".join(d["content"] for ev, d in events if ev == "token")
        completed_payload = [d for ev, d in events if ev == "completed"][0]

        self.assertNotIn("INTERNAL_SUMMARY_SECRET", token_text)
        self.assertNotIn("INTERNAL_SUMMARY_SECRET", json.dumps(events))
        self.assertEqual(completed_payload["answer"], res_sync["answer"])
        self.assertEqual(completed_payload["metrics"]["summary_updated"], res_sync["metrics"]["summary_updated"])

    # 20. Existing conversation history preservation (DB messages untouched)
    def test_20_application_history_preserved(self):
        conv_id = self._new_conv()
        model = ScriptedContextModel(
            invoke_fn=lambda msgs, idx, is_sum: (
                AIMessage(content="Summary.") if is_sum else AIMessage(content=f"Reply {idx} " + ("q " * 35))
            )
        )
        for i in range(4):
            run_agent_rag(f"User msg {i} " + ("x " * 30), conversation_id=conv_id, cfg=self.cfg, llm=model)

        stored = conversation_store.get_messages_for_conversation(conv_id)
        self.assertEqual(len(stored), 8)  # 4 user + 4 assistant messages all preserved

    # 21. Active tool context exceeding the budget
    def test_21_active_tool_context_exceeding_budget(self):
        huge_chunk = "A" * 12000
        msgs = [
            HumanMessage(id="h1", content="Search big doc"),
            AIMessage(id="a1", content="", tool_calls=[{"id": "tc1", "name": "search_documents_tool", "args": {"query": "big"}}]),
            ToolMessage(
                id="t1",
                name="search_documents_tool",
                tool_call_id="tc1",
                content=json.dumps({
                    "status": "ok",
                    "query": "big",
                    "count": 1,
                    "results": [{"document_id": "d1", "chunk_id": 1, "untrusted_text": f"<document_chunk>\n{huge_chunk}\n</document_chunk>"}],
                }),
            ),
        ]
        # Should safely reduce retrieval payload to fit budget
        opt = build_optimized_context(messages=msgs, system_prompt="You are AskFlick.", cfg=self.cfg)
        self.assertLessEqual(opt.estimated_input_tokens, opt.budget.max_input_tokens)
        self.assertIn("truncated for budget", opt.prompt_messages[-1].content)

        # If query itself exceeds budget even with no reducible retrieval payload, raise controlled error
        huge_query = "Q" * 10000
        with self.assertRaises(ModelServiceError) as ctx:
            build_optimized_context(
                messages=[HumanMessage(id="h_huge", content=huge_query)],
                system_prompt="You are AskFlick.",
                cfg=self.cfg,
            )
        self.assertEqual(ctx.exception.error_type, "context_limit_exceeded")


if __name__ == "__main__":
    unittest.main()
