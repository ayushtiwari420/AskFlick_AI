"""Persistent SQLite registry and immutable configuration versioning for AskFlick Custom Agents.

Note: In the current local-development architecture (no user authentication),
agent boundaries, document scopes, and conversation bindings are local
application-level boundaries rather than multi-tenant security isolation.
"""

from __future__ import annotations

import hashlib
import json
import logging
from contextlib import closing
from datetime import datetime, timezone
from typing import Any, Literal
from uuid import uuid4

from pydantic import BaseModel, Field, field_validator

from app.agent.agent_config import ASKFLICK_RAG_AGENT
from app.core.config import Settings, get_settings
from app.core.model_clients import DEFAULT_AGENT_FREE_MODEL, resolve_agent_model_name
from app.services.document_registry import get_connection, initialize_registry

logger = logging.getLogger(__name__)

DEFAULT_AGENT_ID = ASKFLICK_RAG_AGENT.agent_id
VALID_RETRIEVAL_STRATEGIES = ("auto", "dense", "lexical", "hybrid")
VALID_DOCUMENT_SCOPE_MODES = ("all", "selected", "none")
VALID_AGENT_STATUSES = ("active", "archived")

# Registered tool names (kept in sync with app.agent.tool_registry)
REGISTERED_TOOL_NAMES = (
    "search_documents_tool",
    "add",
    "subtract",
    "multiply",
    "divide",
)

# Server-controlled allowlist of approved free/local models
APPROVED_AGENT_MODELS: list[dict[str, str]] = [
    {
        "id": "nvidia/nemotron-3.5-super-vl:free",
        "label": "NVIDIA Nemotron 3.5 Super VL (Free)",
        "provider": "openrouter",
    },
    {
        "id": "openrouter/free",
        "label": "OpenRouter Free Auto-Router",
        "provider": "openrouter",
    },
    {
        "id": "meta-llama/llama-3.3-70b-instruct:free",
        "label": "Meta Llama 3.3 70B Instruct (Free)",
        "provider": "openrouter",
    },
    {
        "id": "qwen/qwen-2.5-7b-instruct:free",
        "label": "Qwen 2.5 7B Instruct (Free)",
        "provider": "openrouter",
    },
    {
        "id": "google/gemma-3-12b-it:free",
        "label": "Google Gemma 3 12B IT (Free)",
        "provider": "openrouter",
    },
]


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def get_approved_models(cfg: Settings | None = None) -> list[dict[str, str]]:
    """Return the server-controlled allowlist of approved models for custom agents."""
    active_cfg = cfg or get_settings()
    models = [dict(m) for m in APPROVED_AGENT_MODELS]
    known_ids = {m["id"] for m in models}
    configured = resolve_agent_model_name(active_cfg)
    if configured and configured not in known_ids:
        models.insert(
            0,
            {
                "id": configured,
                "label": f"{configured} (Configured)",
                "provider": active_cfg.LLM_PROVIDER,
            },
        )
    return models


def is_approved_model(model_name: str, cfg: Settings | None = None) -> bool:
    """Return True if model_name is in the server-controlled allowlist."""
    allowed_ids = {m["id"] for m in get_approved_models(cfg)}
    return model_name in allowed_ids


def validate_tool_list(tools: list[str]) -> list[str]:
    """Validate and deduplicate a list of tool names against registered tools."""
    if not isinstance(tools, list):
        raise ValueError("allowed_tools must be a list of tool names.")
    allowed_set = set(REGISTERED_TOOL_NAMES)
    cleaned: list[str] = []
    seen: set[str] = set()
    for item in tools:
        if not isinstance(item, str) or not item.strip():
            raise ValueError("Tool names must be non-empty strings.")
        name = item.strip()
        if name not in allowed_set:
            raise ValueError(f"Unknown or unauthorized tool: '{name}'.")
        if name not in seen:
            seen.add(name)
            cleaned.append(name)
    return cleaned


def compute_agent_config_hash(record: dict[str, Any]) -> str:
    """Compute a deterministic hash of behavior-affecting agent settings for checkpoint safety."""
    payload = {
        "model_name": record.get("model_name"),
        "temperature": round(float(record.get("temperature", 0.0)), 3),
        "allowed_tools": sorted(record.get("allowed_tools") or []),
        "document_scope_mode": record.get("document_scope_mode"),
        "allowed_document_ids": sorted(record.get("allowed_document_ids") or []),
        "retrieval_strategy": record.get("retrieval_strategy"),
        "retrieval_top_k": int(record.get("retrieval_top_k", 3)),
        "system_instructions": record.get("system_instructions"),
    }
    encoded = json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()[:16]


class AgentConfigPayload(BaseModel):
    """Validated input schema for creating or updating a custom agent."""

    name: str = Field(min_length=1, max_length=120)
    description: str = Field(default="", max_length=500)
    system_instructions: str = Field(min_length=1, max_length=8000)
    model_name: str = Field(default=DEFAULT_AGENT_FREE_MODEL, min_length=1, max_length=200)
    temperature: float = Field(default=0.0, ge=0.0, le=1.5)
    allowed_tools: list[str] = Field(default_factory=lambda: list(REGISTERED_TOOL_NAMES))
    document_scope_mode: Literal["all", "selected", "none"] = Field(default="all")
    allowed_document_ids: list[str] = Field(default_factory=list, max_length=100)
    memory_enabled: bool = Field(default=True)
    max_iterations: int = Field(default=6, ge=1, le=20)
    max_tool_calls: int = Field(default=8, ge=1, le=30)
    retrieval_strategy: Literal["auto", "dense", "lexical", "hybrid"] = Field(default="auto")
    retrieval_top_k: int = Field(default=3, ge=1, le=10)

    @field_validator("name", "system_instructions")
    @classmethod
    def _strip_required(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Field cannot be blank.")
        return cleaned

    @field_validator("description")
    @classmethod
    def _strip_description(cls, value: str) -> str:
        return value.strip()

    @field_validator("allowed_tools")
    @classmethod
    def _validate_tools(cls, value: list[str]) -> list[str]:
        return validate_tool_list(value)

    @field_validator("allowed_document_ids")
    @classmethod
    def _validate_doc_ids(cls, value: list[str]) -> list[str]:
        cleaned: list[str] = []
        seen: set[str] = set()
        for item in value:
            doc_id = str(item).strip()
            if doc_id and doc_id not in seen:
                seen.add(doc_id)
                cleaned.append(doc_id)
        return cleaned


class AgentUpdatePayload(BaseModel):
    """Validated partial update schema for an existing agent."""

    name: str | None = Field(default=None, min_length=1, max_length=120)
    description: str | None = Field(default=None, max_length=500)
    system_instructions: str | None = Field(default=None, min_length=1, max_length=8000)
    model_name: str | None = Field(default=None, min_length=1, max_length=200)
    temperature: float | None = Field(default=None, ge=0.0, le=1.5)
    allowed_tools: list[str] | None = Field(default=None)
    document_scope_mode: Literal["all", "selected", "none"] | None = Field(default=None)
    allowed_document_ids: list[str] | None = Field(default=None, max_length=100)
    memory_enabled: bool | None = Field(default=None)
    max_iterations: int | None = Field(default=None, ge=1, le=20)
    max_tool_calls: int | None = Field(default=None, ge=1, le=30)
    retrieval_strategy: Literal["auto", "dense", "lexical", "hybrid"] | None = Field(default=None)
    retrieval_top_k: int | None = Field(default=None, ge=1, le=10)
    change_note: str | None = Field(default=None, max_length=300)

    @field_validator("allowed_tools")
    @classmethod
    def _validate_tools(cls, value: list[str] | None) -> list[str] | None:
        if value is None:
            return None
        return validate_tool_list(value)


def _row_to_agent_dict(row: Any) -> dict[str, Any]:
    data = dict(row)
    data["allowed_tools"] = json.loads(data["allowed_tools"])
    data["allowed_document_ids"] = json.loads(data["allowed_document_ids"])
    data["memory_enabled"] = bool(data["memory_enabled"])
    data["is_default"] = bool(data["is_default"])
    data["config_hash"] = compute_agent_config_hash(data)
    return data


def _enforce_server_bounds(
    *,
    model_name: str,
    max_iterations: int,
    max_tool_calls: int,
    cfg: Settings | None = None,
) -> tuple[int, int]:
    active_cfg = cfg or get_settings()
    if not is_approved_model(model_name, active_cfg):
        raise ValueError(f"Model '{model_name}' is not in the server-approved model allowlist.")
    bounded_iter = min(max_iterations, active_cfg.AGENT_MAX_ITERATIONS)
    bounded_tools = min(max_tool_calls, active_cfg.AGENT_MAX_TOOL_CALLS)
    return bounded_iter, bounded_tools


def initialize_agent_registry(cfg: Settings | None = None) -> None:
    """Create the agents and agent_versions tables and idempotently seed the default agent."""
    initialize_registry()
    active_cfg = cfg or get_settings()
    default_model = resolve_agent_model_name(active_cfg)
    now = _utc_now()

    with closing(get_connection()) as conn:
        conn.execute("PRAGMA foreign_keys = ON")
        with conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS agents (
                    agent_id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    description TEXT NOT NULL DEFAULT '',
                    system_instructions TEXT NOT NULL,
                    model_name TEXT NOT NULL,
                    temperature REAL NOT NULL DEFAULT 0.0,
                    allowed_tools TEXT NOT NULL,
                    document_scope_mode TEXT NOT NULL DEFAULT 'all'
                        CHECK(document_scope_mode IN ('all', 'selected', 'none')),
                    allowed_document_ids TEXT NOT NULL DEFAULT '[]',
                    memory_enabled INTEGER NOT NULL DEFAULT 1,
                    max_iterations INTEGER NOT NULL DEFAULT 6,
                    max_tool_calls INTEGER NOT NULL DEFAULT 8,
                    retrieval_strategy TEXT NOT NULL DEFAULT 'auto'
                        CHECK(retrieval_strategy IN ('auto', 'dense', 'lexical', 'hybrid')),
                    retrieval_top_k INTEGER NOT NULL DEFAULT 3,
                    current_version INTEGER NOT NULL DEFAULT 1,
                    status TEXT NOT NULL DEFAULT 'active'
                        CHECK(status IN ('active', 'archived')),
                    is_default INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS agent_versions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    agent_id TEXT NOT NULL,
                    version INTEGER NOT NULL,
                    config_snapshot TEXT NOT NULL,
                    change_note TEXT,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (agent_id) REFERENCES agents(agent_id) ON DELETE CASCADE,
                    UNIQUE(agent_id, version)
                )
                """
            )
            conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_agents_status
                ON agents(status, is_default DESC, updated_at DESC)
                """
            )

            existing = conn.execute(
                "SELECT agent_id FROM agents WHERE agent_id = ?",
                (DEFAULT_AGENT_ID,),
            ).fetchone()
            if not existing:
                tools_json = json.dumps(list(REGISTERED_TOOL_NAMES))
                conn.execute(
                    """
                    INSERT INTO agents (
                        agent_id, name, description, system_instructions,
                        model_name, temperature, allowed_tools,
                        document_scope_mode, allowed_document_ids,
                        memory_enabled, max_iterations, max_tool_calls,
                        retrieval_strategy, retrieval_top_k,
                        current_version, status, is_default,
                        created_at, updated_at
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, 'all', '[]', 1, ?, ?, 'auto', 3, 1, 'active', 1, ?, ?)
                    """,
                    (
                        DEFAULT_AGENT_ID,
                        ASKFLICK_RAG_AGENT.name,
                        ASKFLICK_RAG_AGENT.description,
                        ASKFLICK_RAG_AGENT.instructions,
                        default_model,
                        0.0,
                        tools_json,
                        min(ASKFLICK_RAG_AGENT.max_iterations, active_cfg.AGENT_MAX_ITERATIONS),
                        active_cfg.AGENT_MAX_TOOL_CALLS,
                        now,
                        now,
                    ),
                )
                snapshot = {
                    "agent_id": DEFAULT_AGENT_ID,
                    "name": ASKFLICK_RAG_AGENT.name,
                    "description": ASKFLICK_RAG_AGENT.description,
                    "system_instructions": ASKFLICK_RAG_AGENT.instructions,
                    "model_name": default_model,
                    "temperature": 0.0,
                    "allowed_tools": list(REGISTERED_TOOL_NAMES),
                    "document_scope_mode": "all",
                    "allowed_document_ids": [],
                    "memory_enabled": True,
                    "max_iterations": min(ASKFLICK_RAG_AGENT.max_iterations, active_cfg.AGENT_MAX_ITERATIONS),
                    "max_tool_calls": active_cfg.AGENT_MAX_TOOL_CALLS,
                    "retrieval_strategy": "auto",
                    "retrieval_top_k": 3,
                    "version": 1,
                }
                conn.execute(
                    """
                    INSERT OR IGNORE INTO agent_versions (
                        agent_id, version, config_snapshot, change_note, created_at
                    )
                    VALUES (?, 1, ?, 'Initial default agent seed', ?)
                    """,
                    (DEFAULT_AGENT_ID, json.dumps(snapshot, ensure_ascii=False), now),
                )


def create_agent(
    payload: AgentConfigPayload,
    *,
    cfg: Settings | None = None,
) -> dict[str, Any]:
    """Create and persist a new custom agent with initial version 1."""
    initialize_agent_registry(cfg)
    bounded_iter, bounded_tools = _enforce_server_bounds(
        model_name=payload.model_name,
        max_iterations=payload.max_iterations,
        max_tool_calls=payload.max_tool_calls,
        cfg=cfg,
    )

    agent_id = str(uuid4())
    now = _utc_now()
    tools_json = json.dumps(payload.allowed_tools, ensure_ascii=False)
    doc_ids_json = json.dumps(payload.allowed_document_ids, ensure_ascii=False)

    snapshot = {
        "agent_id": agent_id,
        "name": payload.name,
        "description": payload.description,
        "system_instructions": payload.system_instructions,
        "model_name": payload.model_name,
        "temperature": float(payload.temperature),
        "allowed_tools": list(payload.allowed_tools),
        "document_scope_mode": payload.document_scope_mode,
        "allowed_document_ids": list(payload.allowed_document_ids),
        "memory_enabled": payload.memory_enabled,
        "max_iterations": bounded_iter,
        "max_tool_calls": bounded_tools,
        "retrieval_strategy": payload.retrieval_strategy,
        "retrieval_top_k": payload.retrieval_top_k,
        "version": 1,
    }

    with closing(get_connection()) as conn:
        conn.execute("PRAGMA foreign_keys = ON")
        with conn:
            conn.execute(
                """
                INSERT INTO agents (
                    agent_id, name, description, system_instructions,
                    model_name, temperature, allowed_tools,
                    document_scope_mode, allowed_document_ids,
                    memory_enabled, max_iterations, max_tool_calls,
                    retrieval_strategy, retrieval_top_k,
                    current_version, status, is_default,
                    created_at, updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1, 'active', 0, ?, ?)
                """,
                (
                    agent_id,
                    payload.name,
                    payload.description,
                    payload.system_instructions,
                    payload.model_name,
                    float(payload.temperature),
                    tools_json,
                    payload.document_scope_mode,
                    doc_ids_json,
                    1 if payload.memory_enabled else 0,
                    bounded_iter,
                    bounded_tools,
                    payload.retrieval_strategy,
                    payload.retrieval_top_k,
                    now,
                    now,
                ),
            )
            conn.execute(
                """
                INSERT INTO agent_versions (
                    agent_id, version, config_snapshot, change_note, created_at
                )
                VALUES (?, 1, ?, 'Initial creation', ?)
                """,
                (agent_id, json.dumps(snapshot, ensure_ascii=False), now),
            )

    return get_agent_by_id(agent_id)  # type: ignore[return-value]


def get_agent_by_id(agent_id: str) -> dict[str, Any] | None:
    """Retrieve a single agent record by ID, or None if not found."""
    if not isinstance(agent_id, str) or not agent_id.strip():
        return None
    initialize_agent_registry()
    with closing(get_connection()) as conn:
        row = conn.execute(
            "SELECT * FROM agents WHERE agent_id = ? LIMIT 1",
            (agent_id.strip(),),
        ).fetchone()
    return _row_to_agent_dict(row) if row else None


def list_agents(*, include_archived: bool = False) -> list[dict[str, Any]]:
    """List persisted agents ordered by default first, then most recently updated."""
    initialize_agent_registry()
    sql = "SELECT * FROM agents"
    if not include_archived:
        sql += " WHERE status = 'active'"
    sql += " ORDER BY is_default DESC, updated_at DESC, rowid DESC"

    with closing(get_connection()) as conn:
        rows = conn.execute(sql).fetchall()
    return [_row_to_agent_dict(r) for r in rows]


def update_agent(
    agent_id: str,
    payload: AgentUpdatePayload,
    *,
    cfg: Settings | None = None,
) -> dict[str, Any]:
    """Update an agent and record a new immutable configuration version."""
    existing = get_agent_by_id(agent_id)
    if not existing:
        raise KeyError(f"Agent '{agent_id}' not found.")
    if existing["status"] == "archived":
        raise ValueError("Archived agents cannot be modified.")

    merged = {
        "name": payload.name.strip() if payload.name is not None else existing["name"],
        "description": payload.description.strip() if payload.description is not None else existing["description"],
        "system_instructions": (
            payload.system_instructions.strip()
            if payload.system_instructions is not None
            else existing["system_instructions"]
        ),
        "model_name": payload.model_name if payload.model_name is not None else existing["model_name"],
        "temperature": payload.temperature if payload.temperature is not None else existing["temperature"],
        "allowed_tools": payload.allowed_tools if payload.allowed_tools is not None else existing["allowed_tools"],
        "document_scope_mode": (
            payload.document_scope_mode
            if payload.document_scope_mode is not None
            else existing["document_scope_mode"]
        ),
        "allowed_document_ids": (
            [str(d).strip() for d in payload.allowed_document_ids if str(d).strip()]
            if payload.allowed_document_ids is not None
            else existing["allowed_document_ids"]
        ),
        "memory_enabled": payload.memory_enabled if payload.memory_enabled is not None else existing["memory_enabled"],
        "max_iterations": payload.max_iterations if payload.max_iterations is not None else existing["max_iterations"],
        "max_tool_calls": payload.max_tool_calls if payload.max_tool_calls is not None else existing["max_tool_calls"],
        "retrieval_strategy": (
            payload.retrieval_strategy
            if payload.retrieval_strategy is not None
            else existing["retrieval_strategy"]
        ),
        "retrieval_top_k": payload.retrieval_top_k if payload.retrieval_top_k is not None else existing["retrieval_top_k"],
    }

    validated = AgentConfigPayload(**merged)
    bounded_iter, bounded_tools = _enforce_server_bounds(
        model_name=validated.model_name,
        max_iterations=validated.max_iterations,
        max_tool_calls=validated.max_tool_calls,
        cfg=cfg,
    )

    new_version = int(existing["current_version"]) + 1
    now = _utc_now()
    snapshot = {
        "agent_id": existing["agent_id"],
        "name": validated.name,
        "description": validated.description,
        "system_instructions": validated.system_instructions,
        "model_name": validated.model_name,
        "temperature": float(validated.temperature),
        "allowed_tools": list(validated.allowed_tools),
        "document_scope_mode": validated.document_scope_mode,
        "allowed_document_ids": list(validated.allowed_document_ids),
        "memory_enabled": validated.memory_enabled,
        "max_iterations": bounded_iter,
        "max_tool_calls": bounded_tools,
        "retrieval_strategy": validated.retrieval_strategy,
        "retrieval_top_k": validated.retrieval_top_k,
        "version": new_version,
    }

    with closing(get_connection()) as conn:
        conn.execute("PRAGMA foreign_keys = ON")
        with conn:
            conn.execute(
                """
                UPDATE agents
                SET name = ?,
                    description = ?,
                    system_instructions = ?,
                    model_name = ?,
                    temperature = ?,
                    allowed_tools = ?,
                    document_scope_mode = ?,
                    allowed_document_ids = ?,
                    memory_enabled = ?,
                    max_iterations = ?,
                    max_tool_calls = ?,
                    retrieval_strategy = ?,
                    retrieval_top_k = ?,
                    current_version = ?,
                    updated_at = ?
                WHERE agent_id = ?
                """,
                (
                    validated.name,
                    validated.description,
                    validated.system_instructions,
                    validated.model_name,
                    float(validated.temperature),
                    json.dumps(validated.allowed_tools, ensure_ascii=False),
                    validated.document_scope_mode,
                    json.dumps(validated.allowed_document_ids, ensure_ascii=False),
                    1 if validated.memory_enabled else 0,
                    bounded_iter,
                    bounded_tools,
                    validated.retrieval_strategy,
                    validated.retrieval_top_k,
                    new_version,
                    now,
                    existing["agent_id"],
                ),
            )
            conn.execute(
                """
                INSERT INTO agent_versions (
                    agent_id, version, config_snapshot, change_note, created_at
                )
                VALUES (?, ?, ?, ?, ?)
                """,
                (
                    existing["agent_id"],
                    new_version,
                    json.dumps(snapshot, ensure_ascii=False),
                    (payload.change_note or f"Updated to version {new_version}").strip(),
                    now,
                ),
            )

    return get_agent_by_id(existing["agent_id"])  # type: ignore[return-value]


def archive_agent(agent_id: str) -> dict[str, Any]:
    """Soft-archive a custom agent without destroying conversation history."""
    existing = get_agent_by_id(agent_id)
    if not existing:
        raise KeyError(f"Agent '{agent_id}' not found.")
    if existing["is_default"]:
        raise ValueError("The default AskFlick agent cannot be archived.")
    if existing["status"] == "archived":
        return existing

    now = _utc_now()
    with closing(get_connection()) as conn:
        with conn:
            conn.execute(
                "UPDATE agents SET status = 'archived', updated_at = ? WHERE agent_id = ?",
                (now, existing["agent_id"]),
            )
    return get_agent_by_id(existing["agent_id"])  # type: ignore[return-value]


def list_agent_versions(agent_id: str) -> list[dict[str, Any]]:
    """Return immutable configuration revisions for an agent, newest first."""
    existing = get_agent_by_id(agent_id)
    if not existing:
        raise KeyError(f"Agent '{agent_id}' not found.")
    with closing(get_connection()) as conn:
        rows = conn.execute(
            """
            SELECT agent_id, version, config_snapshot, change_note, created_at
            FROM agent_versions
            WHERE agent_id = ?
            ORDER BY version DESC
            """,
            (existing["agent_id"],),
        ).fetchall()

    versions: list[dict[str, Any]] = []
    for row in rows:
        item = dict(row)
        item["config_snapshot"] = json.loads(item["config_snapshot"])
        versions.append(item)
    return versions
