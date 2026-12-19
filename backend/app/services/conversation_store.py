import json
from contextlib import closing
from datetime import datetime, timedelta, timezone
from uuid import uuid4

from app.services.document_registry import get_connection as _base_get_connection

VALID_ROLES = {"user", "assistant"}


def _utc_now() -> str:
    """Return the current UTC timestamp in ISO-8601 format."""
    return datetime.now(timezone.utc).isoformat()


def get_connection():
    """Open a SQLite connection to the shared DB with foreign keys enabled."""
    conn = _base_get_connection()
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def initialize_conversation_tables() -> None:
    """Create the conversations and messages tables and indexes if needed."""
    with closing(get_connection()) as conn:
        with conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS conversations (
                    id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
            """)

            conn.execute("""
                CREATE TABLE IF NOT EXISTS messages (
                    id TEXT PRIMARY KEY,
                    conversation_id TEXT NOT NULL,
                    role TEXT NOT NULL CHECK(role IN ('user', 'assistant')),
                    content TEXT NOT NULL,
                    sources TEXT,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (conversation_id)
                        REFERENCES conversations(id)
                        ON DELETE CASCADE
                )
            """)

            conn.execute("""
                CREATE INDEX IF NOT EXISTS idx_messages_conversation_id
                ON messages(conversation_id)
            """)

            conn.execute("""
                CREATE INDEX IF NOT EXISTS idx_conversations_updated_at
                ON conversations(updated_at DESC)
            """)


def create_conversation(
    title: str = "New Chat",
    conversation_id: str | None = None,
) -> dict:
    """Create and return a new conversation record."""
    clean_title = (title or "").strip() or "New Chat"
    conv_id = conversation_id or str(uuid4())
    now = _utc_now()

    with closing(get_connection()) as conn:
        with conn:
            conn.execute(
                """
                INSERT INTO conversations (id, title, created_at, updated_at)
                VALUES (?, ?, ?, ?)
                """,
                (conv_id, clean_title, now, now),
            )

    return {
        "id": conv_id,
        "title": clean_title,
        "created_at": now,
        "updated_at": now,
    }


def get_conversation_by_id(conversation_id: str) -> dict | None:
    """Return a conversation by ID, or None if not found."""
    if not conversation_id:
        return None

    with closing(get_connection()) as conn:
        row = conn.execute(
            """
            SELECT id, title, created_at, updated_at
            FROM conversations
            WHERE id = ?
            LIMIT 1
            """,
            (conversation_id,),
        ).fetchone()

    return dict(row) if row else None


def list_conversations(limit: int = 50, offset: int = 0) -> list[dict]:
    """Return conversations ordered by most recently updated."""
    with closing(get_connection()) as conn:
        rows = conn.execute(
            """
            SELECT id, title, created_at, updated_at
            FROM conversations
            ORDER BY updated_at DESC, rowid DESC
            LIMIT ? OFFSET ?
            """,
            (limit, offset),
        ).fetchall()

    return [dict(row) for row in rows]


def update_conversation_title(conversation_id: str, title: str) -> bool:
    """Update a conversation's title and updated_at timestamp."""
    if not conversation_id:
        return False

    clean_title = (title or "").strip()
    if not clean_title:
        raise ValueError("Conversation title cannot be empty.")

    now = _utc_now()
    with closing(get_connection()) as conn:
        with conn:
            cursor = conn.execute(
                """
                UPDATE conversations
                SET title = ?, updated_at = ?
                WHERE id = ?
                """,
                (clean_title, now, conversation_id),
            )
            return cursor.rowcount == 1


def update_conversation_timestamp(
    conversation_id: str,
    updated_at: str | None = None,
) -> bool:
    """Update a conversation's updated_at timestamp."""
    if not conversation_id:
        return False

    timestamp = updated_at or _utc_now()
    with closing(get_connection()) as conn:
        with conn:
            cursor = conn.execute(
                """
                UPDATE conversations
                SET updated_at = ?
                WHERE id = ?
                """,
                (timestamp, conversation_id),
            )
            return cursor.rowcount == 1


def save_message(
    conversation_id: str,
    role: str,
    content: str,
    sources: list | dict | None = None,
    message_id: str | None = None,
) -> dict:
    """Validate and persist a message, updating its conversation timestamp."""
    if role not in VALID_ROLES:
        raise ValueError(f"Invalid message role: {role!r}. Must be 'user' or 'assistant'.")

    if not isinstance(content, str) or not content.strip():
        raise ValueError("Message content cannot be empty.")

    if not conversation_id:
        raise ValueError("conversation_id is required.")

    msg_id = message_id or str(uuid4())
    now = _utc_now()
    serialized_sources = json.dumps(sources) if sources is not None else None

    with closing(get_connection()) as conn:
        with conn:
            exists = conn.execute(
                "SELECT 1 FROM conversations WHERE id = ? LIMIT 1",
                (conversation_id,),
            ).fetchone()
            if not exists:
                raise LookupError(f"Conversation not found: {conversation_id}")

            conn.execute(
                """
                INSERT INTO messages (
                    id, conversation_id, role, content, sources, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (msg_id, conversation_id, role, content, serialized_sources, now),
            )

            conn.execute(
                """
                UPDATE conversations
                SET updated_at = ?
                WHERE id = ?
                """,
                (now, conversation_id),
            )

    return {
        "id": msg_id,
        "conversation_id": conversation_id,
        "role": role,
        "content": content,
        "sources": sources,
        "created_at": now,
    }


def save_conversation_turn(
    conversation_id: str,
    user_content: str,
    assistant_content: str,
    sources: list | dict | None = None,
    auto_title: str | None = None,
) -> dict:
    """Atomically persist a user message, assistant response, and conversation update."""
    if not conversation_id:
        raise ValueError("conversation_id is required.")

    if not isinstance(user_content, str) or not user_content.strip():
        raise ValueError("User message content cannot be empty.")

    if not isinstance(assistant_content, str) or not assistant_content.strip():
        raise ValueError("Assistant message content cannot be empty.")

    user_msg_id = str(uuid4())
    assistant_msg_id = str(uuid4())

    base_now = datetime.now(timezone.utc)
    user_ts = base_now.isoformat()
    assistant_ts = (base_now + timedelta(microseconds=1)).isoformat()

    serialized_sources = json.dumps(sources) if sources is not None else None

    with closing(get_connection()) as conn:
        with conn:
            row = conn.execute(
                "SELECT title FROM conversations WHERE id = ? LIMIT 1",
                (conversation_id,),
            ).fetchone()
            if not row:
                raise LookupError(f"Conversation not found: {conversation_id}")

            conn.execute(
                """
                INSERT INTO messages (
                    id, conversation_id, role, content, sources, created_at
                )
                VALUES (?, ?, 'user', ?, NULL, ?)
                """,
                (user_msg_id, conversation_id, user_content, user_ts),
            )

            conn.execute(
                """
                INSERT INTO messages (
                    id, conversation_id, role, content, sources, created_at
                )
                VALUES (?, ?, 'assistant', ?, ?, ?)
                """,
                (
                    assistant_msg_id,
                    conversation_id,
                    assistant_content,
                    serialized_sources,
                    assistant_ts,
                ),
            )

            clean_auto_title = (auto_title or "").strip()
            final_title = (
                clean_auto_title
                if clean_auto_title and row["title"] == "New Chat"
                else row["title"]
            )

            conn.execute(
                """
                UPDATE conversations
                SET title = ?, updated_at = ?
                WHERE id = ?
                """,
                (final_title, assistant_ts, conversation_id),
            )

    return {
        "user_message": {
            "id": user_msg_id,
            "conversation_id": conversation_id,
            "role": "user",
            "content": user_content,
            "sources": None,
            "created_at": user_ts,
        },
        "assistant_message": {
            "id": assistant_msg_id,
            "conversation_id": conversation_id,
            "role": "assistant",
            "content": assistant_content,
            "sources": sources,
            "created_at": assistant_ts,
        },
        "title": final_title,
    }


def get_messages_for_conversation(conversation_id: str) -> list[dict]:
    """Return all messages for a conversation ordered by timestamp and ID."""
    if not conversation_id:
        return []

    with closing(get_connection()) as conn:
        rows = conn.execute(
            """
            SELECT id, conversation_id, role, content, sources, created_at
            FROM messages
            WHERE conversation_id = ?
            ORDER BY created_at ASC, id ASC
            """,
            (conversation_id,),
        ).fetchall()

    messages = []
    for row in rows:
        item = dict(row)
        raw_sources = item.get("sources")
        if raw_sources is not None:
            item["sources"] = json.loads(raw_sources)
        messages.append(item)

    return messages


def delete_conversation(conversation_id: str) -> bool:
    """Delete a conversation and cascade-delete its messages."""
    if not conversation_id:
        return False

    with closing(get_connection()) as conn:
        with conn:
            cursor = conn.execute(
                "DELETE FROM conversations WHERE id = ?",
                (conversation_id,),
            )
            return cursor.rowcount == 1
