"""Minimal LangGraph state definition for AskFlick Agentic RAG."""

from __future__ import annotations

from typing import Annotated, Literal

from langgraph.graph import MessagesState

AgentStatus = Literal["running", "completed", "failed", "truncated", "limit_reached"]


def _merge_sources(
    existing: list[dict] | None,
    incoming: list[dict] | None,
) -> list[dict]:
    """Deduplicating reducer for retrieved source metadata across concurrent tool calls."""
    merged: list[dict] = []
    seen: set[tuple[str | None, int | str | None]] = set()

    for source_list in (existing or [], incoming or []):
        for item in source_list:
            if not isinstance(item, dict):
                continue
            key = (item.get("document_id"), item.get("chunk_id"))
            if key in seen:
                continue
            seen.add(key)
            merged.append(item)

    return merged


class AgentState(MessagesState):
    """Minimal LangGraph state for bounded Agentic RAG execution."""

    retrieved_sources: Annotated[list[dict], _merge_sources]
    llm_calls: int
    tool_calls: int
    status: AgentStatus
    error: dict | None
