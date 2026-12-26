import json
from contextlib import closing
from datetime import datetime, timedelta, timezone
from uuid import uuid4

from app.services.document_registry import get_connection as _base_get_connection

VALID_ROLES = {"user", "assistant"}
VALID_RUN_STATUSES = {"running", "committed", "cancelled", "failed"}


def _utc_now() -> str:
    """Return the current UTC timestamp in ISO-8601 format."""
    return datetime.now(timezone.utc).isoformat()


def generate_conversation_title(query: str, max_length: int = 60) -> str:
    """Create a concise deterministic title from the first user query."""
    collapsed = " ".join(query.split())
    if len(collapsed) <= max_length:
        return collapsed
    truncated = collapsed[: max_length - 3].rstrip()
    if " " in truncated:
        truncated = truncated.rsplit(" ", 1)[0]
    return f"{truncated}..."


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
                    updated_at TEXT NOT NULL,
                    committed_checkpoint_id TEXT
                )
            """)

            # Safe schema migration for existing conversation databases.
            cols = {
                row["name"]
                for row in conn.execute("PRAGMA table_info(conversations)").fetchall()
            }
            if "committed_checkpoint_id" not in cols:
                conn.execute(
                    "ALTER TABLE conversations ADD COLUMN committed_checkpoint_id TEXT"
                )
            if "agent_id" not in cols:
                conn.execute(
                    "ALTER TABLE conversations ADD COLUMN agent_id TEXT NOT NULL DEFAULT 'askflick_rag'"
                )
            if "agent_version" not in cols:
                conn.execute(
                    "ALTER TABLE conversations ADD COLUMN agent_version INTEGER NOT NULL DEFAULT 1"
                )
            if "config_hash" not in cols:
                conn.execute(
                    "ALTER TABLE conversations ADD COLUMN config_hash TEXT"
                )

            conn.execute("""
                CREATE TABLE IF NOT EXISTS agent_runs (
                    run_id TEXT PRIMARY KEY,
                    conversation_id TEXT NOT NULL,
                    agent_id TEXT NOT NULL DEFAULT 'askflick_rag',
                    agent_version INTEGER NOT NULL DEFAULT 1,
                    status TEXT NOT NULL
                        CHECK(status IN ('running', 'committed', 'cancelled', 'failed')),
                    base_checkpoint_id TEXT,
                    candidate_checkpoint_id TEXT,
                    error_type TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    committed_at TEXT,
                    FOREIGN KEY (conversation_id)
                        REFERENCES conversations(id)
                        ON DELETE CASCADE
                )
            """)

            run_cols = {
                row["name"]
                for row in conn.execute("PRAGMA table_info(agent_runs)").fetchall()
            }
            if "agent_id" not in run_cols:
                conn.execute(
                    "ALTER TABLE agent_runs ADD COLUMN agent_id TEXT NOT NULL DEFAULT 'askflick_rag'"
                )
            if "agent_version" not in run_cols:
                conn.execute(
                    "ALTER TABLE agent_runs ADD COLUMN agent_version INTEGER NOT NULL DEFAULT 1"
                )

            conn.execute("""
                CREATE INDEX IF NOT EXISTS idx_agent_runs_conversation_id
                ON agent_runs(conversation_id, status)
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
    *,
    agent_id: str = "askflick_rag",
    agent_version: int = 1,
    config_hash: str | None = None,
) -> dict:
    """Create and return a new conversation record."""
    clean_title = (title or "").strip() or "New Chat"
    conv_id = conversation_id or str(uuid4())
    now = _utc_now()

    with closing(get_connection()) as conn:
        with conn:
            conn.execute(
                """
                INSERT INTO conversations (id, title, agent_id, agent_version, config_hash, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (conv_id, clean_title, agent_id, agent_version, config_hash, now, now),
            )

    return {
        "id": conv_id,
        "title": clean_title,
        "agent_id": agent_id,
        "agent_version": agent_version,
        "config_hash": config_hash,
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
            SELECT id, title, agent_id, agent_version, config_hash, created_at, updated_at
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
            SELECT id, title, agent_id, agent_version, config_hash, created_at, updated_at
            FROM conversations
            ORDER BY updated_at DESC, rowid DESC
            LIMIT ? OFFSET ?
            """,
            (limit, offset),
        ).fetchall()

    return [dict(row) for row in rows]


def bind_conversation_agent_version(
    conversation_id: str,
    *,
    agent_id: str,
    agent_version: int,
    config_hash: str | None = None,
) -> bool:
    """Update a conversation's agent_version/config_hash and clear incompatible checkpoint ref."""
    if not conversation_id:
        return False
    now = _utc_now()
    with closing(get_connection()) as conn:
        with conn:
            cur = conn.execute(
                """
                UPDATE conversations
                SET agent_id = ?,
                    agent_version = ?,
                    config_hash = ?,
                    committed_checkpoint_id = NULL,
                    updated_at = ?
                WHERE id = ?
                """,
                (agent_id, agent_version, config_hash, now, conversation_id),
            )
            return cur.rowcount == 1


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


def get_committed_checkpoint_id(conversation_id: str) -> str | None:
    """Return the last durably committed LangGraph checkpoint ID for a conversation."""
    if not conversation_id:
        return None

    with closing(get_connection()) as conn:
        row = conn.execute(
            "SELECT committed_checkpoint_id FROM conversations WHERE id = ? LIMIT 1",
            (conversation_id,),
        ).fetchone()

    if not row:
        return None
    return row["committed_checkpoint_id"]


def create_agent_run(
    run_id: str,
    conversation_id: str,
    base_checkpoint_id: str | None = None,
    *,
    agent_id: str = "askflick_rag",
    agent_version: int = 1,
) -> dict:
    """Record a new running agent execution in the authoritative commit registry."""
    if not run_id or not conversation_id:
        raise ValueError("run_id and conversation_id are required.")

    now = _utc_now()
    with closing(get_connection()) as conn:
        with conn:
            conn.execute(
                """
                INSERT INTO agent_runs (
                    run_id, conversation_id, agent_id, agent_version, status, base_checkpoint_id,
                    candidate_checkpoint_id, error_type, created_at, updated_at, committed_at
                )
                VALUES (?, ?, ?, ?, 'running', ?, NULL, NULL, ?, ?, NULL)
                """,
                (run_id, conversation_id, agent_id, agent_version, base_checkpoint_id, now, now),
            )

    return {
        "run_id": run_id,
        "conversation_id": conversation_id,
        "agent_id": agent_id,
        "agent_version": agent_version,
        "status": "running",
        "base_checkpoint_id": base_checkpoint_id,
        "created_at": now,
    }


def get_agent_run(run_id: str) -> dict | None:
    """Return an agent_runs record by run_id, or None."""
    if not run_id:
        return None
    with closing(get_connection()) as conn:
        row = conn.execute(
            "SELECT * FROM agent_runs WHERE run_id = ? LIMIT 1",
            (run_id,),
        ).fetchone()
    return dict(row) if row else None


def update_agent_run_status(
    run_id: str,
    status: str,
    *,
    candidate_checkpoint_id: str | None = None,
    error_type: str | None = None,
) -> bool:
    """Transition a non-committed agent run to cancelled or failed."""
    if status not in VALID_RUN_STATUSES:
        raise ValueError(f"Invalid run status: {status!r}")
    if not run_id:
        return False

    now = _utc_now()
    with closing(get_connection()) as conn:
        with conn:
            cursor = conn.execute(
                """
                UPDATE agent_runs
                SET status = ?,
                    candidate_checkpoint_id = COALESCE(?, candidate_checkpoint_id),
                    error_type = COALESCE(?, error_type),
                    updated_at = ?
                WHERE run_id = ? AND status != 'committed'
                """,
                (status, candidate_checkpoint_id, error_type, now, run_id),
            )
            return cursor.rowcount == 1


def commit_agent_run_turn(
    *,
    run_id: str,
    conversation_id: str,
    candidate_checkpoint_id: str | None,
    user_content: str,
    assistant_content: str,
    sources: list | dict | None = None,
    auto_title: str | None = None,
) -> dict:
    """Atomically persist messages, update committed_checkpoint_id, and mark run committed.

    Idempotent for an already-committed run_id: repeated calls return without
    inserting duplicate messages.
    """
    if not run_id or not conversation_id:
        raise ValueError("run_id and conversation_id are required.")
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
            conv_row = conn.execute(
                "SELECT title, committed_checkpoint_id FROM conversations WHERE id = ? LIMIT 1",
                (conversation_id,),
            ).fetchone()
            if not conv_row:
                raise LookupError(f"Conversation not found: {conversation_id}")

            run_row = conn.execute(
                "SELECT status, candidate_checkpoint_id FROM agent_runs WHERE run_id = ? LIMIT 1",
                (run_id,),
            ).fetchone()

            if run_row is not None:
                if run_row["status"] == "committed":
                    return {
                        "already_committed": True,
                        "run_id": run_id,
                        "committed_checkpoint_id": conv_row["committed_checkpoint_id"],
                        "title": conv_row["title"],
                    }
                if run_row["status"] in {"cancelled", "failed"}:
                    raise RuntimeError(
                        f"Cannot commit run {run_id} because its status is {run_row['status']}."
                    )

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
                if clean_auto_title and conv_row["title"] == "New Chat"
                else conv_row["title"]
            )

            conn.execute(
                """
                UPDATE conversations
                SET title = ?, updated_at = ?, committed_checkpoint_id = ?
                WHERE id = ?
                """,
                (final_title, assistant_ts, candidate_checkpoint_id, conversation_id),
            )

            if run_row is not None:
                conn.execute(
                    """
                    UPDATE agent_runs
                    SET status = 'committed',
                        candidate_checkpoint_id = ?,
                        updated_at = ?,
                        committed_at = ?
                    WHERE run_id = ?
                    """,
                    (candidate_checkpoint_id, assistant_ts, assistant_ts, run_id),
                )
            else:
                conn.execute(
                    """
                    INSERT INTO agent_runs (
                        run_id, conversation_id, status, base_checkpoint_id,
                        candidate_checkpoint_id, error_type, created_at, updated_at, committed_at
                    )
                    VALUES (?, ?, 'committed', ?, ?, NULL, ?, ?, ?)
                    """,
                    (
                        run_id,
                        conversation_id,
                        conv_row["committed_checkpoint_id"],
                        candidate_checkpoint_id,
                        user_ts,
                        assistant_ts,
                        assistant_ts,
                    ),
                )

    return {
        "already_committed": False,
        "run_id": run_id,
        "committed_checkpoint_id": candidate_checkpoint_id,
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


def reconcile_interrupted_runs(conversation_id: str | None = None) -> int:
    """Mark any stale 'running' agent_runs as 'failed' (interrupted) after crash/restart."""
    now = _utc_now()
    with closing(get_connection()) as conn:
        with conn:
            if conversation_id:
                cursor = conn.execute(
                    """
                    UPDATE agent_runs
                    SET status = 'failed',
                        error_type = COALESCE(error_type, 'interrupted'),
                        updated_at = ?
                    WHERE conversation_id = ? AND status = 'running'
                    """,
                    (now, conversation_id),
                )
            else:
                cursor = conn.execute(
                    """
                    UPDATE agent_runs
                    SET status = 'failed',
                        error_type = COALESCE(error_type, 'interrupted'),
                        updated_at = ?
                    WHERE status = 'running'
                    """,
                    (now,),
                )
            return cursor.rowcount
