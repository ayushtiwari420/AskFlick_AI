import asyncio
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch
from uuid import UUID

BACKEND_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BACKEND_DIR.parent
for path in (str(PROJECT_ROOT), str(BACKEND_DIR)):
    if path not in sys.path:
        sys.path.insert(0, path)

import app.api.chat as chat_mod
import app.services.conversation_store as conv_store
import app.services.document_registry as doc_reg
import app.services.llm_service as llm_service


def _make_chunk(text: str):
    return SimpleNamespace(
        choices=[SimpleNamespace(delta=SimpleNamespace(content=text))]
    )


class FakeAsyncStream:
    def __init__(self, tokens: list[str], wait_event: asyncio.Event | None = None):
        self._tokens = list(tokens)
        self._index = 0
        self._wait_event = wait_event
        self.closed = False

    def __aiter__(self):
        return self

    async def __anext__(self):
        if self._index == 1 and self._wait_event is not None:
            await self._wait_event.wait()
        if self._index >= len(self._tokens):
            raise StopAsyncIteration
        token = self._tokens[self._index]
        self._index += 1
        return _make_chunk(token)

    async def close(self):
        self.closed = True


class FakeRequest:
    def __init__(self, disconnect_after_checks: int | None = None):
        self._checks = 0
        self._disconnect_after = disconnect_after_checks

    async def is_disconnected(self) -> bool:
        self._checks += 1
        if self._disconnect_after is None:
            return False
        return self._checks >= self._disconnect_after


def _parse_sse_events(raw_chunks: list[str | bytes]) -> list[tuple[str, dict]]:
    events = []
    for raw in raw_chunks:
        text = raw.decode("utf-8") if isinstance(raw, bytes) else raw
        event_name = "message"
        data_line = None
        for line in text.strip().splitlines():
            if line.startswith("event:"):
                event_name = line[6:].strip()
            elif line.startswith("data:"):
                data_line = line[5:].strip()
        if data_line is not None:
            events.append((event_name, json.loads(data_line)))
    return events


class StreamCancellationTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.temp_db = Path(self.temp_dir.name) / "test_stream.db"
        self.db_patch = patch.object(doc_reg, "DB_PATH", self.temp_db)
        self.db_patch.start()
        doc_reg.initialize_registry()
        conv_store.initialize_conversation_tables()

    def tearDown(self):
        self.db_patch.stop()
        self.temp_dir.cleanup()

    def test_01_02_async_stream_answer_normal_and_close(self):
        fake_stream = FakeAsyncStream(["Hello ", "world"])
        mock_create = AsyncMock(return_value=fake_stream)

        async def run():
            tokens = []
            with patch.object(
                llm_service.async_client.chat.completions,
                "create",
                mock_create,
            ):
                async for t in llm_service.async_stream_answer("Q?", "Ctx"):
                    tokens.append(t)
            return tokens

        tokens = asyncio.run(run())
        self.assertEqual(tokens, ["Hello ", "world"])
        self.assertTrue(fake_stream.closed)

    def test_03_04_cancellation_while_waiting_closes_upstream_stream(self):
        wait_event = asyncio.Event()
        fake_stream = FakeAsyncStream(["First ", "Second"], wait_event=wait_event)
        mock_create = AsyncMock(return_value=fake_stream)

        async def run():
            received = []
            with patch.object(
                llm_service.async_client.chat.completions,
                "create",
                mock_create,
            ):
                gen = llm_service.async_stream_answer("Q?", "Ctx")

                async def consume():
                    async for tok in gen:
                        received.append(tok)

                task = asyncio.create_task(consume())
                await asyncio.sleep(0.02)
                task.cancel()
                with self.assertRaises(asyncio.CancelledError):
                    await task
            return received

        received = asyncio.run(run())
        self.assertEqual(received, ["First "])
        self.assertTrue(fake_stream.closed)

    def test_05_06_endpoint_disconnect_skips_done_and_persistence(self):
        conv = conv_store.create_conversation("New Chat")
        fake_chunks = [
            {
                "document_id": "d1",
                "source": "guide.pdf",
                "page_number": 1,
                "chunk_id": 0,
                "text": "Context text.",
                "similarity": 0.9,
            }
        ]
        fake_stream = FakeAsyncStream(["Token1 ", "Token2 ", "Token3"])
        mock_create = AsyncMock(return_value=fake_stream)

        # Disconnect on 4th is_disconnected() check (right after first token)
        fake_request = FakeRequest(disconnect_after_checks=5)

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
                    chat_mod.ChatRequest(
                        query="Cancel mid-stream?",
                        conversation_id=UUID(conv["id"]),
                    ),
                    fake_request,
                )
                with self.assertRaises(asyncio.CancelledError):
                    async for chunk in response.body_iterator:
                        collected.append(chunk)
            return collected

        collected = asyncio.run(run())
        events = _parse_sse_events(collected)
        event_names = [e[0] for e in events]

        self.assertTrue(fake_stream.closed)
        self.assertNotIn("done", event_names)
        self.assertEqual(conv_store.get_messages_for_conversation(conv["id"]), [])
        self.assertEqual(
            conv_store.get_conversation_by_id(conv["id"])["title"],
            "New Chat",
        )

    def test_07_09_complete_stream_persists_atomically_and_matches_contract(self):
        conv = conv_store.create_conversation("New Chat")
        fake_chunks = [
            {
                "document_id": "d1",
                "source": "guide.pdf",
                "page_number": 2,
                "chunk_id": 1,
                "text": "Policy details.",
                "similarity": 0.95,
            }
        ]
        fake_stream = FakeAsyncStream(["Policy ", "summary."])
        mock_create = AsyncMock(return_value=fake_stream)
        fake_request = FakeRequest(disconnect_after_checks=None)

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
                    chat_mod.ChatRequest(
                        query="Summarize policy",
                        conversation_id=UUID(conv["id"]),
                    ),
                    fake_request,
                )
                async for chunk in response.body_iterator:
                    collected.append(chunk)
            return collected

        events = _parse_sse_events(asyncio.run(run()))
        stages = [d["stage"] for e, d in events if e == "status"]

        self.assertEqual(stages, ["searching", "preparing", "generating", "saving"])
        self.assertEqual(events[-1][0], "done")
        self.assertEqual(events[-1][1]["answer"], "Policy summary.")
        self.assertTrue(fake_stream.closed)

        msgs = conv_store.get_messages_for_conversation(conv["id"])
        self.assertEqual(len(msgs), 2)
        self.assertEqual(msgs[1]["content"], "Policy summary.")
        self.assertEqual(
            conv_store.get_conversation_by_id(conv["id"])["title"],
            "Summarize policy",
        )

    def test_08_sync_chat_endpoint_remains_compatible(self):
        fake_chunks = [
            {
                "document_id": "d1",
                "source": "guide.pdf",
                "page_number": 1,
                "chunk_id": 0,
                "text": "Sync test.",
                "similarity": 0.85,
            }
        ]
        with (
            patch.object(chat_mod, "search_documents", return_value=fake_chunks),
            patch.object(chat_mod, "generate_answer", return_value="Sync answer."),
        ):
            res = chat_mod.chat_with_documents(chat_mod.ChatRequest(query="Sync?"))

        self.assertEqual(res["answer"], "Sync answer.")
        self.assertEqual(res["total_sources"], 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
