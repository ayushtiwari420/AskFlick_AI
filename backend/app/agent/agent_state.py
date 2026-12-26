"""Minimal LangGraph state definition for AskFlick Agentic RAG."""

from __future__ import annotations
# annotations->Postpones evaluation of type annotations
from typing import Annotated, Any, Literal
# Annotated->Associates metadata, such as reducer functions, with a field
# Literal->Defines a fixed set of allowed values for type checking
from langgraph.graph import MessagesState
# MessagesState->Built-in LangGraph state schema for managing messages
AgentStatus = Literal["running", "completed", "failed", "truncated", "limit_reached"]

RESET_SOURCES: list[dict] = [{"__reset__": True}]


def _merge_sources(
    existing: list[dict] | None,
    incoming: list[dict] | None,
) -> list[dict]:
    """Deduplicating reducer for retrieved source metadata across concurrent tool calls.

    Passing an empty list preserves ``existing`` sources. To clear previously
    checkpointed sources at the start of a new request turn, pass ``RESET_SOURCES``.
    """
    incoming_list = incoming or []
    reset_index = -1
    for idx, item in enumerate(incoming_list):
        if isinstance(item, dict) and item.get("__reset__") is True:
            reset_index = idx

    if reset_index >= 0:
        base_existing: list[dict] = []
        effective_incoming = incoming_list[reset_index + 1 :]
    else:
        base_existing = existing or []
        effective_incoming = incoming_list

    merged: list[dict] = []
    seen: set[tuple[str | None, int | str | None]] = set()

    for source_list in (base_existing, effective_incoming):
        for item in source_list:
            if not isinstance(item, dict) or item.get("__reset__") is True:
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
    execution_deadline: float | None
    conversation_summary: str | None
    summarized_through_message_id: str | None
    summary_version: int
    summary_document_ids: list[str]
    summarization_calls: int
    context_metrics: dict[str, Any] | None
    retrieval_metrics: dict[str, Any] | None
