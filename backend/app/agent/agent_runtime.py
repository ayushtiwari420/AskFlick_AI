"""Reusable Agentic RAG runtime service for AskFlick."""

from __future__ import annotations

import logging
import time
from typing import Any, Callable

from langchain_core.messages import HumanMessage

from app.agent.agent_config import ASKFLICK_RAG_AGENT, NEXUS_GENERAL_AGENT
from app.agent.agent_context import build_agent_messages
from app.agent.agent_graph import build_agent_graph, collect_validated_citations
from app.agent.model_adapter import ModelAdapter
from app.agent.tool_registry import ToolRegistry
from app.core.config import Settings, get_settings
from app.core.errors import ModelServiceError, translate_provider_error
from app.core.model_clients import get_agent_chat_model, resolve_agent_model_name

logger = logging.getLogger(__name__)

model_adapter = ModelAdapter()

MAX_AGENT_QUERY_LENGTH = 2000


def run_agent(
    query: str,
    history: list[dict] | None = None,
) -> dict:
    """Legacy general-chat agent entrypoint preserved for backward compatibility."""
    if not isinstance(query, str) or not query.strip():
        raise ValueError("Query cannot be empty.")

    config = NEXUS_GENERAL_AGENT

    messages = build_agent_messages(
        config=config,
        query=query.strip(),
        history=history,
    )

    logger.info("AGENT: Execution started | Agent: %s", config.agent_id)
    answer = model_adapter.generate(messages)
    logger.info("AGENT: Execution completed | Agent: %s", config.agent_id)

    return {
        "agent_id": config.agent_id,
        "agent_name": config.name,
        "query": query,
        "answer": answer,
    }


def run_agent_rag(
    query: str,
    *,
    document_id: str | None = None,
    allowed_document_ids: set[str] | list[str] | None = None,
    max_iterations: int | None = None,
    max_tool_calls: int | None = None,
    cfg: Settings | None = None,
    llm: Any | None = None,
    search_fn: Callable[..., list[dict]] | None = None,
) -> dict[str, Any]:
    """
    Execute the bounded Agentic RAG graph synchronously.
    Returns sanitized answer, validated source metadata, status, and execution metrics.
    """
    if not isinstance(query, str) or not query.strip():
        raise ValueError("Query cannot be empty.")

    clean_query = query.strip()
    if len(clean_query) > MAX_AGENT_QUERY_LENGTH:
        raise ValueError(
            f"Query exceeds maximum length of {MAX_AGENT_QUERY_LENGTH} characters."
        )

    active_cfg = cfg or get_settings()

    # Enforce server-controlled execution budgets (callers can only tighten, never exceed).
    server_max_iter = active_cfg.AGENT_MAX_ITERATIONS
    effective_max_iter = (
        min(max_iterations, server_max_iter)
        if max_iterations is not None
        else server_max_iter
    )
    if effective_max_iter <= 0:
        raise ValueError("max_iterations must be a positive integer.")

    server_max_tools = active_cfg.AGENT_MAX_TOOL_CALLS
    effective_max_tools = (
        min(max_tool_calls, server_max_tools)
        if max_tool_calls is not None
        else server_max_tools
    )
    if effective_max_tools <= 0:
        raise ValueError("max_tool_calls must be a positive integer.")

    effective_scope = allowed_document_ids
    if document_id is not None:
        if not isinstance(document_id, str) or not document_id.strip():
            raise ValueError("document_id must be a non-empty string.")
        clean_doc_id = document_id.strip()
        if effective_scope is not None:
            allowed_set = {str(d).strip() for d in effective_scope if str(d).strip()}
            if clean_doc_id not in allowed_set:
                raise ValueError("Requested document_id is outside the allowed scope.")
        effective_scope = [clean_doc_id]

    registry_kwargs: dict[str, Any] = {"allowed_document_ids": effective_scope}
    if search_fn is not None:
        registry_kwargs["search_fn"] = search_fn
    registry = ToolRegistry(**registry_kwargs)

    active_llm = llm or get_agent_chat_model(active_cfg)
    selected_model = (
        getattr(active_llm, "model_name", None)
        or getattr(active_llm, "model", None)
        or resolve_agent_model_name(active_cfg)
    )
    deadline_seconds = active_cfg.AGENT_EXECUTION_DEADLINE_SECONDS

    graph = build_agent_graph(
        llm=active_llm,
        registry=registry,
        max_iterations=effective_max_iter,
        max_tool_calls=effective_max_tools,
        execution_deadline_seconds=deadline_seconds,
        system_prompt=ASKFLICK_RAG_AGENT.instructions,
    )

    initial_state = {
        "messages": [HumanMessage(content=clean_query)],
        "retrieved_sources": [],
        "llm_calls": 0,
        "tool_calls": 0,
        "status": "running",
        "error": None,
    }

    start_time = time.perf_counter()
    logger.info(
        "AGENT_RAG: Execution started | agent=%s | model=%s | doc_scope=%s | max_iter=%d | max_tools=%d | deadline_s=%.1f",
        ASKFLICK_RAG_AGENT.agent_id,
        selected_model,
        document_id or ("scoped" if effective_scope is not None else "all"),
        effective_max_iter,
        effective_max_tools,
        deadline_seconds,
    )

    try:
        final_state = graph.invoke(
            initial_state,
            config={"recursion_limit": effective_max_iter * 2 + 4},
        )
    except ModelServiceError:
        raise
    except Exception as exc:
        translated = translate_provider_error(exc, operation="agent execution")
        logger.error(
            "AGENT_RAG: Graph invocation failed | exception_type=%s | mapped_error=%s",
            type(exc).__name__,
            translated.error_type,
        )
        raise translated from exc

    latency_ms = round((time.perf_counter() - start_time) * 1000, 2)
    status = final_state.get("status", "completed")
    error_info = final_state.get("error")

    if status == "failed":
        err = error_info or {}
        raise ModelServiceError(
            err.get("message", "Agent execution failed."),
            error_type=err.get("error_type", "model_error"),
            status_code=int(err.get("status_code", 502)),
        )

    messages = final_state.get("messages", [])
    final_message = messages[-1] if messages else None
    raw_content = getattr(final_message, "content", "") if final_message else ""
    answer = raw_content.strip() if isinstance(raw_content, str) else str(raw_content).strip()

    if not answer:
        raise ModelServiceError(
            "Agent returned an empty response.",
            error_type="invalid_response",
            status_code=502,
        )

    sources = collect_validated_citations(
        answer,
        final_state.get("retrieved_sources", []),
    )

    llm_calls = int(final_state.get("llm_calls", 0))
    tool_calls = int(final_state.get("tool_calls", 0))

    logger.info(
        "AGENT_RAG: Execution finished | status=%s | llm_calls=%d | tool_calls=%d | sources=%d | latency_ms=%.2f",
        status,
        llm_calls,
        tool_calls,
        len(sources),
        latency_ms,
    )

    return {
        "agent_id": ASKFLICK_RAG_AGENT.agent_id,
        "agent_name": ASKFLICK_RAG_AGENT.name,
        "query": clean_query,
        "answer": answer,
        "status": status,
        "sources": sources,
        "total_sources": len(sources),
        "metrics": {
            "llm_calls": llm_calls,
            "tool_calls": tool_calls,
            "latency_ms": latency_ms,
        },
    }
