"""Persistent SQLite checkpointing and transactional memory lifecycle for AskFlick.

Note: In the current local-development architecture (no user authentication),
conversation IDs and LangGraph thread IDs are NOT authorization credentials.
This feature is intended for trusted local development until authentication
and per-user authorization are introduced.
"""

from __future__ import annotations

import logging
import sqlite3
import threading
from pathlib import Path
from typing import Any

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.sqlite import SqliteSaver

from app.core.config import Settings, get_settings
from app.services import conversation_store

logger = logging.getLogger(__name__)

_SERVICE_LOCK = threading.Lock()
_CHECKPOINTER: SqliteSaver | None = None
_CONN: sqlite3.Connection | None = None
_DB_PATH: Path | None = None

_THREAD_LOCKS_GUARD = threading.Lock()
_THREAD_LOCKS: dict[str, threading.Lock] = {}

# Fallback registry used only when run_agent_rag / stream_agent_rag is invoked
# directly without a conversation row in documents.db (e.g., standalone unit tests).
_STANDALONE_REFS_LOCK = threading.Lock()
_STANDALONE_COMMITTED_REFS: dict[str, str | None] = {}


def build_thread_id(
    conversation_id: str,
    *,
    agent_id: str | None = None,
    agent_version: int | None = None,
) -> str:
    """Map an external conversation identifier to a stable internal LangGraph thread ID.

    Default askflick_rag v1 uses `agent:conv:<id>` for backward compatibility;
    custom agents and updated versions receive isolated thread namespaces.
    """
    if not isinstance(conversation_id, str) or not conversation_id.strip():
        raise ValueError("conversation_id must be a non-empty string.")
    clean_conv = conversation_id.strip()
    if agent_id is None or (agent_id == "askflick_rag" and (agent_version is None or agent_version == 1)):
        return f"agent:conv:{clean_conv}"
    ver = agent_version if agent_version is not None else 1
    return f"agent:{agent_id}:v{ver}:conv:{clean_conv}"


def resolve_checkpoint_db_path(cfg: Settings | None = None) -> Path:
    """Return the configured SQLite checkpoint database path."""
    active_cfg = cfg or get_settings()
    if active_cfg.AGENT_CHECKPOINT_DB_PATH is not None:
        return active_cfg.AGENT_CHECKPOINT_DB_PATH
    return active_cfg.STORAGE_DIR / "agent_checkpoints.db"


def get_thread_lock(thread_id: str) -> threading.Lock:
    """Return a per-thread lock to serialize concurrent runs on the same conversation thread."""
    with _THREAD_LOCKS_GUARD:
        lock = _THREAD_LOCKS.get(thread_id)
        if lock is None:
            lock = threading.Lock()
            _THREAD_LOCKS[thread_id] = lock
        return lock


def _close_locked() -> None:
    """Close the active SQLite connection while holding _SERVICE_LOCK."""
    global _CHECKPOINTER, _CONN, _DB_PATH
    conn = _CONN
    _CHECKPOINTER = None
    _CONN = None
    _DB_PATH = None
    if conn is not None:
        try:
            conn.close()
        except Exception:
            logger.exception("AGENT_MEMORY: Error closing SQLite checkpoint connection")


def init_checkpoint_service(cfg: Settings | None = None) -> SqliteSaver | None:
    """Initialize the managed SqliteSaver checkpointer for the application lifespan."""
    global _CHECKPOINTER, _CONN, _DB_PATH
    active_cfg = cfg or get_settings()

    with _SERVICE_LOCK:
        if not active_cfg.AGENT_MEMORY_ENABLED:
            _close_locked()
            logger.info("AGENT_MEMORY: Persistent memory is disabled via configuration.")
            return None

        target_path = resolve_checkpoint_db_path(active_cfg)
        if _CHECKPOINTER is not None and _DB_PATH == target_path:
            return _CHECKPOINTER

        if _CONN is not None:
            _close_locked()

        target_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(
            str(target_path),
            check_same_thread=False,
            timeout=10.0,
        )
        conn.execute("PRAGMA journal_mode = WAL")
        conn.execute("PRAGMA synchronous = NORMAL")
        conn.execute("PRAGMA foreign_keys = ON")

        saver = SqliteSaver(conn)
        saver.setup()

        _CONN = conn
        _CHECKPOINTER = saver
        _DB_PATH = target_path
        logger.info("AGENT_MEMORY: Initialized SQLite checkpointer at %s", target_path)
        return saver


def get_checkpointer() -> SqliteSaver | None:
    """Return the currently initialized SqliteSaver checkpointer, or None."""
    with _SERVICE_LOCK:
        return _CHECKPOINTER


def ensure_checkpoint_service(cfg: Settings | None = None) -> SqliteSaver | None:
    """Return the initialized checkpointer, initializing it once if enabled."""
    active_cfg = cfg or get_settings()
    if not active_cfg.AGENT_MEMORY_ENABLED:
        return None
    target_path = resolve_checkpoint_db_path(active_cfg)
    with _SERVICE_LOCK:
        if _CHECKPOINTER is not None and _DB_PATH == target_path:
            return _CHECKPOINTER
    return init_checkpoint_service(active_cfg)


def close_checkpoint_service() -> None:
    """Safely close the managed SQLite checkpoint connection."""
    with _SERVICE_LOCK:
        had_conn = _CONN is not None
        _close_locked()
    if had_conn:
        logger.info("AGENT_MEMORY: Closed SQLite checkpoint service.")


def _has_registered_conversation(conversation_id: str) -> bool:
    """Return True when conversation_id exists in the application conversation registry."""
    try:
        return conversation_store.get_conversation_by_id(conversation_id) is not None
    except Exception:
        return False


def get_committed_checkpoint_ref(conversation_id: str) -> str | None:
    """Retrieve the last durably committed checkpoint ID for a conversation."""
    clean_id = conversation_id.strip()
    if _has_registered_conversation(clean_id):
        return conversation_store.get_committed_checkpoint_id(clean_id)

    thread_id = build_thread_id(clean_id)
    with _STANDALONE_REFS_LOCK:
        return _STANDALONE_COMMITTED_REFS.get(thread_id)


def recover_interrupted_executions(conversation_id: str | None = None) -> int:
    """Mark any stale 'running' runs as 'failed' (interrupted) after crash or restart."""
    try:
        reconciled = conversation_store.reconcile_interrupted_runs(conversation_id)
        if reconciled:
            logger.warning(
                "AGENT_MEMORY: Reconciled %d interrupted agent run(s)%s",
                reconciled,
                f" for conversation {conversation_id}" if conversation_id else "",
            )
        return reconciled
    except Exception:
        return 0


def begin_transactional_turn(
    conversation_id: str,
    run_id: str,
    checkpointer: BaseCheckpointSaver | None = None,
    *,
    agent_id: str | None = None,
    agent_version: int | None = None,
    config_hash: str | None = None,
) -> tuple[str, str | None]:
    """Start a transactional turn by reconciling stale runs and resolving the committed base checkpoint.

    Returns ``(thread_id, base_checkpoint_id)``. When ``base_checkpoint_id`` is None
    (no prior committed turn), any uncommitted orphan checkpoints on ``thread_id`` are
    cleared so aborted Turn-1 executions cannot leak into the new turn.
    """
    clean_id = conversation_id.strip()
    active_agent_id = agent_id or "askflick_rag"
    active_version = agent_version or 1
    thread_id = build_thread_id(clean_id, agent_id=agent_id, agent_version=agent_version)
    saver = checkpointer or get_checkpointer()

    is_registered = _has_registered_conversation(clean_id)
    if is_registered:
        conv = conversation_store.get_conversation_by_id(clean_id)
        if conv is not None and agent_id is not None:
            bound_agent = conv.get("agent_id") or "askflick_rag"
            if bound_agent != agent_id:
                raise ValueError(
                    f"Conversation '{clean_id}' is bound to agent '{bound_agent}' and cannot be used with '{agent_id}'."
                )
            bound_version = int(conv.get("agent_version") or 1)
            bound_hash = conv.get("config_hash")
            if bound_version != active_version or (config_hash is not None and bound_hash is not None and bound_hash != config_hash):
                conversation_store.bind_conversation_agent_version(
                    clean_id,
                    agent_id=active_agent_id,
                    agent_version=active_version,
                    config_hash=config_hash,
                )

        recover_interrupted_executions(clean_id)
        base_checkpoint_id = conversation_store.get_committed_checkpoint_id(clean_id)
        conversation_store.create_agent_run(
            run_id=run_id,
            conversation_id=clean_id,
            base_checkpoint_id=base_checkpoint_id,
            agent_id=active_agent_id,
            agent_version=active_version,
        )
    else:
        with _STANDALONE_REFS_LOCK:
            base_checkpoint_id = _STANDALONE_COMMITTED_REFS.get(thread_id)

    if base_checkpoint_id is None and saver is not None:
        existing = saver.get_tuple({"configurable": {"thread_id": thread_id}})
        if existing is not None:
            saver.delete_thread(thread_id)

    return thread_id, base_checkpoint_id


def commit_transactional_turn(
    *,
    run_id: str,
    conversation_id: str,
    candidate_checkpoint_id: str | None,
    user_content: str | None = None,
    assistant_content: str | None = None,
    sources: list | dict | None = None,
    auto_title: str | None = None,
    agent_id: str | None = None,
    agent_version: int | None = None,
) -> dict[str, Any]:
    """Durably promote a successful run's checkpoint and persist conversation messages."""
    clean_id = conversation_id.strip()
    thread_id = build_thread_id(clean_id, agent_id=agent_id, agent_version=agent_version)

    if _has_registered_conversation(clean_id):
        if user_content is None or assistant_content is None:
            raise ValueError(
                "user_content and assistant_content are required to commit a registered conversation."
            )
        return conversation_store.commit_agent_run_turn(
            run_id=run_id,
            conversation_id=clean_id,
            candidate_checkpoint_id=candidate_checkpoint_id,
            user_content=user_content,
            assistant_content=assistant_content,
            sources=sources,
            auto_title=auto_title,
        )

    with _STANDALONE_REFS_LOCK:
        _STANDALONE_COMMITTED_REFS[thread_id] = candidate_checkpoint_id
    return {
        "already_committed": False,
        "run_id": run_id,
        "committed_checkpoint_id": candidate_checkpoint_id,
    }


def abort_transactional_turn(
    run_id: str,
    conversation_id: str | None = None,
    *,
    status: str = "cancelled",
    error_type: str | None = None,
) -> bool:
    """Mark an uncommitted run as cancelled or failed without promoting its checkpoint."""
    if not run_id:
        return False
    if conversation_id and not _has_registered_conversation(conversation_id.strip()):
        return False
    try:
        return conversation_store.update_agent_run_status(
            run_id,
            status,
            error_type=error_type,
        )
    except Exception:
        logger.warning(
            "AGENT_MEMORY: Failed to mark run %s as %s",
            run_id,
            status,
            exc_info=True,
        )
        return False


def restore_committed_context(
    conversation_id: str,
    checkpointer: BaseCheckpointSaver | None = None,
) -> dict[str, Any] | None:
    """Restore only the last durably committed checkpoint state for a conversation."""
    saver = checkpointer or get_checkpointer()
    if saver is None:
        return None

    clean_id = conversation_id.strip()
    committed_cp_id = get_committed_checkpoint_ref(clean_id)
    if committed_cp_id is None:
        return None

    thread_id = build_thread_id(clean_id)
    config: dict[str, Any] = {
        "configurable": {
            "thread_id": thread_id,
            "checkpoint_id": committed_cp_id,
        }
    }
    tup = saver.get_tuple(config)
    if tup is None:
        return None

    channel_values = dict(tup.checkpoint.get("channel_values") or {})
    messages = list(channel_values.get("messages") or [])
    return {
        "conversation_id": clean_id,
        "thread_id": thread_id,
        "checkpoint_id": tup.checkpoint.get("id"),
        "status": channel_values.get("status"),
        "llm_calls": channel_values.get("llm_calls", 0),
        "tool_calls": channel_values.get("tool_calls", 0),
        "message_count": len(messages),
        "messages": messages,
        "retrieved_sources": list(channel_values.get("retrieved_sources") or []),
        "error": channel_values.get("error"),
        "conversation_summary": channel_values.get("conversation_summary"),
        "summarized_through_message_id": channel_values.get("summarized_through_message_id"),
        "summary_version": channel_values.get("summary_version", 0),
        "summary_document_ids": list(channel_values.get("summary_document_ids") or []),
        "context_metrics": channel_values.get("context_metrics"),
    }


def get_conversation_checkpoint_state(
    conversation_id: str,
    checkpointer: BaseCheckpointSaver | None = None,
) -> dict[str, Any] | None:
    """Inspect the committed checkpoint state for a conversation, never uncommitted turns."""
    return restore_committed_context(conversation_id, checkpointer=checkpointer)


def delete_conversation_checkpoints(
    conversation_id: str,
    checkpointer: BaseCheckpointSaver | None = None,
) -> bool:
    """Delete all persisted checkpoints and writes (committed and uncommitted) for a conversation."""
    saver = checkpointer or get_checkpointer()
    thread_id = build_thread_id(conversation_id)
    with _STANDALONE_REFS_LOCK:
        _STANDALONE_COMMITTED_REFS.pop(thread_id, None)

    if saver is None:
        return False

    lock = get_thread_lock(thread_id)
    with lock:
        saver.delete_thread(thread_id)
    logger.info("AGENT_MEMORY: Deleted checkpoints for thread %s", thread_id)
    return True
