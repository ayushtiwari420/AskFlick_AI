import asyncio
from contextlib import closing
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from uuid import UUID

from fastapi import HTTPException

BACKEND_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BACKEND_DIR.parent
for path in (str(PROJECT_ROOT), str(BACKEND_DIR)):
    if path not in sys.path:
        sys.path.insert(0, path)

import app.api.chat as chat_mod
import app.services.conversation_store as conv_store
import app.services.document_registry as doc_reg


async def _collect_async(async_iter) -> list[str]:
    chunks = []
    async for chunk in async_iter:
        chunks.append(chunk.decode("utf-8") if isinstance(chunk, bytes) else chunk)
    return chunks


def _parse_sse_stream(chunks: list[str]) -> list[tuple[str, dict]]:
    events = []
    for raw in chunks:
        event_name = "message"
        data_line = None
        for line in raw.strip().splitlines():
            if line.startswith("event:"):
                event_name = line[6:].strip()
            elif line.startswith("data:"):
                data_line = line[5:].strip()
        if data_line is not None:
            events.append((event_name, json.loads(data_line)))
    return events


class ConversationAtomicityTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.temp_db = Path(self.temp_dir.name) / "test_documents.db"
        self.db_patch = patch.object(doc_reg, "DB_PATH", self.temp_db)
        self.db_patch.start()
        doc_reg.initialize_registry()
        conv_store.initialize_conversation_tables()

    def tearDown(self):
        self.db_patch.stop()
        self.temp_dir.cleanup()

    def test_01_02_03_06_save_conversation_turn_success(self):
        conv = conv_store.create_conversation("New Chat")
        sources = [
            {
                "source_id": 1,
                "filename": "handbook.pdf",
                "page_number": 4,
                "chunk_id": 2,
                "similarity": 0.92,
            }
        ]

        turn = conv_store.save_conversation_turn(
            conversation_id=conv["id"],
            user_content="What is the leave policy?",
            assistant_content="Employees receive 20 days [Source 1].",
            sources=sources,
            auto_title="What is the leave policy?",
        )

        self.assertEqual(turn["user_message"]["conversation_id"], conv["id"])
        self.assertEqual(turn["assistant_message"]["conversation_id"], conv["id"])
        self.assertEqual(turn["assistant_message"]["sources"], sources)

        msgs = conv_store.get_messages_for_conversation(conv["id"])
        self.assertEqual(len(msgs), 2)
        self.assertEqual(msgs[0]["role"], "user")
        self.assertEqual(msgs[1]["role"], "assistant")
        self.assertEqual(msgs[1]["sources"], sources)

        updated = conv_store.get_conversation_by_id(conv["id"])
        self.assertGreaterEqual(updated["updated_at"], conv["updated_at"])
        self.assertEqual(updated["title"], "What is the leave policy?")

    def test_04_rollback_on_user_message_failure(self):
        conv = conv_store.create_conversation("New Chat")
        with closing(conv_store.get_connection()) as conn:
            with conn:
                conn.execute("""
                    CREATE TRIGGER fail_user_insert
                    BEFORE INSERT ON messages
                    WHEN NEW.role = 'user'
                    BEGIN
                        SELECT RAISE(ABORT, 'Simulated user insert failure');
                    END;
                """)

        with self.assertRaises(Exception):
            conv_store.save_conversation_turn(
                conversation_id=conv["id"],
                user_content="Hello",
                assistant_content="Hi",
                auto_title="Should Rollback",
            )

        self.assertEqual(conv_store.get_messages_for_conversation(conv["id"]), [])
        after = conv_store.get_conversation_by_id(conv["id"])
        self.assertEqual(after["title"], "New Chat")
        self.assertEqual(after["updated_at"], conv["updated_at"])

    def test_05_rollback_on_assistant_message_failure(self):
        conv = conv_store.create_conversation("New Chat")
        with closing(conv_store.get_connection()) as conn:
            with conn:
                conn.execute("""
                    CREATE TRIGGER fail_assistant_insert
                    BEFORE INSERT ON messages
                    WHEN NEW.role = 'assistant'
                    BEGIN
                        SELECT RAISE(ABORT, 'Simulated assistant insert failure');
                    END;
                """)

        with self.assertRaises(Exception):
            conv_store.save_conversation_turn(
                conversation_id=conv["id"],
                user_content="User question must roll back",
                assistant_content="Assistant answer",
                auto_title="Should Rollback",
            )

        # Neither user nor assistant message may exist
        self.assertEqual(conv_store.get_messages_for_conversation(conv["id"]), [])
        after = conv_store.get_conversation_by_id(conv["id"])
        self.assertEqual(after["title"], "New Chat")
        self.assertEqual(after["updated_at"], conv["updated_at"])

    def test_07_08_custom_and_auto_titles(self):
        custom = conv_store.create_conversation("Custom Title")
        auto = conv_store.create_conversation("New Chat")

        with patch.object(chat_mod, "search_documents", return_value=[]):
            chat_mod.chat_with_documents(
                chat_mod.ChatRequest(
                    query="Keep custom title",
                    conversation_id=UUID(custom["id"]),
                )
            )
            chat_mod.chat_with_documents(
                chat_mod.ChatRequest(
                    query="Auto generate this title",
                    conversation_id=UUID(auto["id"]),
                )
            )

        self.assertEqual(
            conv_store.get_conversation_by_id(custom["id"])["title"],
            "Custom Title",
        )
        self.assertEqual(
            conv_store.get_conversation_by_id(auto["id"])["title"],
            "Auto generate this title",
        )

    def test_09_stateless_chat_unchanged(self):
        fake_chunks = [
            {
                "document_id": "d1",
                "source": "doc.pdf",
                "page_number": 1,
                "chunk_id": 0,
                "text": "Sample text.",
                "similarity": 0.88,
            }
        ]
        with (
            patch.object(chat_mod, "search_documents", return_value=fake_chunks),
            patch.object(chat_mod, "generate_answer", return_value="Answer [Source 1]."),
        ):
            res = chat_mod.chat_with_documents(chat_mod.ChatRequest(query="Test?"))

        self.assertEqual(
            set(res.keys()),
            {"query", "answer", "total_sources", "sources"},
        )
        self.assertEqual(res["total_sources"], 1)

    def test_10_streaming_sse_contract_and_persistence_failure(self):
        conv = conv_store.create_conversation("New Chat")
        fake_chunks = [
            {
                "document_id": "d1",
                "source": "doc.pdf",
                "page_number": 1,
                "chunk_id": 0,
                "text": "Sample text.",
                "similarity": 0.88,
            }
        ]

        class _FakeReq:
            async def is_disconnected(self):
                return False

        async def _async_gen(tokens):
            for t in tokens:
                yield t

        # Successful stream
        with (
            patch.object(chat_mod, "search_documents", return_value=fake_chunks),
            patch.object(
                chat_mod,
                "async_stream_answer",
                side_effect=lambda **kwargs: _async_gen(["Hello ", "world"]),
            ),
        ):
            async def _run_ok():
                resp = await chat_mod.chat_with_documents_stream(
                    chat_mod.ChatRequest(
                        query="Stream test?",
                        conversation_id=UUID(conv["id"]),
                    ),
                    _FakeReq(),
                )
                return await _collect_async(resp.body_iterator)

            events = _parse_sse_stream(asyncio.run(_run_ok()))

        event_names = [e[0] for e in events]
        self.assertIn("status", event_names)
        self.assertIn("sources", event_names)
        self.assertIn("token", event_names)
        self.assertEqual(event_names[-1], "done")
        done_payload = events[-1][1]
        self.assertEqual(done_payload["answer"], "Hello world")
        self.assertEqual(len(conv_store.get_messages_for_conversation(conv["id"])), 2)

        # Failed persistence during stream must roll back and emit error, NOT done
        conv2 = conv_store.create_conversation("New Chat")
        with closing(conv_store.get_connection()) as conn:
            with conn:
                conn.execute("""
                    CREATE TRIGGER fail_stream_assistant
                    BEFORE INSERT ON messages
                    WHEN NEW.role = 'assistant'
                    BEGIN
                        SELECT RAISE(ABORT, 'Simulated stream DB error');
                    END;
                """)

        with (
            patch.object(chat_mod, "search_documents", return_value=fake_chunks),
            patch.object(
                chat_mod,
                "async_stream_answer",
                side_effect=lambda **kwargs: _async_gen(["Partial"]),
            ),
        ):
            async def _run_fail():
                resp = await chat_mod.chat_with_documents_stream(
                    chat_mod.ChatRequest(
                        query="Fail persistence",
                        conversation_id=UUID(conv2["id"]),
                    ),
                    _FakeReq(),
                )
                return await _collect_async(resp.body_iterator)

            err_events = _parse_sse_stream(asyncio.run(_run_fail()))

        err_names = [e[0] for e in err_events]
        self.assertNotIn("done", err_names)
        self.assertEqual(err_names[-1], "error")
        self.assertEqual(conv_store.get_messages_for_conversation(conv2["id"]), [])


if __name__ == "__main__":
    unittest.main(verbosity=2)
