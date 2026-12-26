"""Reusable Agentic RAG runtime service for AskFlick."""

from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass
from typing import Any, Callable
from uuid import uuid4

from langchain_core.messages import HumanMessage
from langgraph.checkpoint.base import BaseCheckpointSaver

from app.agent.agent_config import ASKFLICK_RAG_AGENT, NEXUS_GENERAL_AGENT
from app.agent.agent_context import build_agent_messages
from app.agent.agent_factory import AgentFactory
from app.agent.agent_graph import (
    build_agent_graph,
    collect_validated_citations,
    repair_checkpoint_state,
)
from app.agent.agent_state import RESET_SOURCES
from app.agent.context_manager import extract_provider_token_usage
from app.agent.memory import (
    abort_transactional_turn,
    begin_transactional_turn,
    build_thread_id,
    commit_transactional_turn,
    ensure_checkpoint_service,
    get_thread_lock,
)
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


@dataclass
class AgentExecutionContext:
    """Prepared graph, state, and metadata shared by sync and streaming Agentic RAG."""

    run_id: str
    agent_id: str
    agent_name: str
    agent_version: int
    config_hash: str
    clean_query: str
    clean_conv_id: str | None
    thread_id: str | None
    active_checkpointer: BaseCheckpointSaver | None
    graph: Any
    initial_state: dict[str, Any]
    invoke_config: dict[str, Any]
    selected_model: str
    effective_scope: Any
    effective_max_iter: int
    effective_max_tools: int
    deadline_seconds: float | None


def prepare_agent_execution(
    query: str,
    *,
    agent_id: str | None = None,
    document_id: str | None = None,
    allowed_document_ids: set[str] | list[str] | None = None,
    conversation_id: str | None = None,
    top_k: int | None = None,
    max_iterations: int | None = None,
    max_tool_calls: int | None = None,
    cfg: Settings | None = None,
    llm: Any | None = None,
    search_fn: Callable[..., list[dict]] | None = None,
    checkpointer: BaseCheckpointSaver | None = None,
    cancel_event: threading.Event | None = None,
    stream_tokens: bool = False,
) -> AgentExecutionContext:
    """Validate inputs, enforce budgets/scope, and compile the bounded Agentic RAG graph."""
    if not isinstance(query, str) or not query.strip():
        raise ValueError("Query cannot be empty.")

    clean_query = query.strip()
    if len(clean_query) > MAX_AGENT_QUERY_LENGTH:
        raise ValueError(
            f"Query exceeds maximum length of {MAX_AGENT_QUERY_LENGTH} characters."
        )

    active_cfg = cfg or get_settings()
    deadline_seconds = active_cfg.AGENT_EXECUTION_DEADLINE_SECONDS
    deadline_monotonic = (
        time.monotonic() + deadline_seconds
        if deadline_seconds is not None
        else None
    )

    # Preserve test monkeypatching of app.agent.agent_runtime.get_agent_chat_model for default agent
    resolved_llm = llm
    if resolved_llm is None and (agent_id is None or agent_id == ASKFLICK_RAG_AGENT.agent_id):
        resolved_llm = get_agent_chat_model(active_cfg)

    spec = AgentFactory.build_runtime_spec(
        agent_id=agent_id,
        document_id=document_id,
        allowed_document_ids=allowed_document_ids,
        top_k=top_k,
        max_iterations=max_iterations,
        max_tool_calls=max_tool_calls,
        cfg=active_cfg,
        llm=resolved_llm,
        search_fn=search_fn,
        cancel_event=cancel_event,
        execution_deadline=deadline_monotonic,
    )

    clean_conv_id: str | None = None
    thread_id: str | None = None
    active_checkpointer: BaseCheckpointSaver | None = None
    if conversation_id is not None:
        if not isinstance(conversation_id, str) or not conversation_id.strip():
            raise ValueError("conversation_id must be a non-empty string.")
        clean_conv_id = conversation_id.strip()
        thread_id = build_thread_id(
            clean_conv_id,
            agent_id=spec.agent_id,
            agent_version=spec.agent_version,
        )
        if checkpointer is not None:
            active_checkpointer = checkpointer
        elif active_cfg.AGENT_MEMORY_ENABLED and spec.memory_enabled:
            active_checkpointer = ensure_checkpoint_service(active_cfg)

    graph = build_agent_graph(
        llm=spec.llm,
        registry=spec.registry,
        max_iterations=spec.max_iterations,
        max_tool_calls=spec.max_tool_calls,
        execution_deadline_seconds=deadline_seconds,
        system_prompt=spec.system_prompt,
        checkpointer=active_checkpointer,
        cancel_event=cancel_event,
        stream_tokens=stream_tokens,
        cfg=active_cfg,
    )

    initial_state = {
        "messages": [HumanMessage(content=clean_query)],
        "retrieved_sources": list(RESET_SOURCES),
        "llm_calls": 0,
        "tool_calls": 0,
        "summarization_calls": 0,
        "context_metrics": None,
        "retrieval_metrics": None,
        "status": "running",
        "error": None,
        "execution_deadline": deadline_monotonic,
    }

    invoke_config: dict[str, Any] = {
        "recursion_limit": spec.max_iterations * 2 + 4,
    }
    if thread_id is not None and active_checkpointer is not None:
        invoke_config["configurable"] = {"thread_id": thread_id}

    return AgentExecutionContext(
        run_id=str(uuid4()),
        agent_id=spec.agent_id,
        agent_name=spec.agent_name,
        agent_version=spec.agent_version,
        config_hash=spec.config_hash,
        clean_query=clean_query,
        clean_conv_id=clean_conv_id,
        thread_id=thread_id,
        active_checkpointer=active_checkpointer,
        graph=graph,
        initial_state=initial_state,
        invoke_config=invoke_config,
        selected_model=spec.selected_model,
        effective_scope=spec.effective_scope,
        effective_max_iter=spec.max_iterations,
        effective_max_tools=spec.max_tool_calls,
        deadline_seconds=deadline_seconds,
    )


def finalize_agent_result(
    final_state: dict[str, Any],
    *,
    clean_query: str,
    clean_conv_id: str | None,
    start_time: float,
    agent_id: str = ASKFLICK_RAG_AGENT.agent_id,
    agent_name: str = ASKFLICK_RAG_AGENT.name,
    agent_version: int = 1,
) -> dict[str, Any]:
    """Validate final graph state, collect citations, and build the sanitized response dict."""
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
    ctx_metrics = final_state.get("context_metrics") or {}
    provider_usage = extract_provider_token_usage(messages)

    metrics_payload: dict[str, Any] = {
        "llm_calls": llm_calls,
        "tool_calls": tool_calls,
        "latency_ms": latency_ms,
    }
    if isinstance(ctx_metrics, dict):
        for key in (
            "estimated_input_tokens",
            "estimated_original_context_tokens",
            "retained_message_count",
            "excluded_message_count",
            "summary_updated",
            "summary_token_count",
            "summarization_calls",
            "context_compression_ratio",
            "token_counting_method",
        ):
            if key in ctx_metrics:
                metrics_payload[key] = ctx_metrics[key]
    if provider_usage is not None:
        metrics_payload["provider_token_usage"] = provider_usage
    retrieval_metrics = final_state.get("retrieval_metrics")
    if isinstance(retrieval_metrics, dict):
        metrics_payload["retrieval_metrics"] = retrieval_metrics

    logger.info(
        "AGENT_RAG: Execution finished | status=%s | llm_calls=%d | tool_calls=%d | sources=%d | latency_ms=%.2f",
        status,
        llm_calls,
        tool_calls,
        len(sources),
        latency_ms,
    )

    return {
        "agent_id": agent_id,
        "agent_name": agent_name,
        "agent_version": agent_version,
        "conversation_id": clean_conv_id,
        "query": clean_query,
        "answer": answer,
        "status": status,
        "sources": sources,
        "total_sources": len(sources),
        "metrics": metrics_payload,
    }


def run_agent_rag(
    query: str,
    *,
    agent_id: str | None = None,
    document_id: str | None = None,
    allowed_document_ids: set[str] | list[str] | None = None,
    conversation_id: str | None = None,
    top_k: int | None = None,
    max_iterations: int | None = None,
    max_tool_calls: int | None = None,
    cfg: Settings | None = None,
    llm: Any | None = None,
    search_fn: Callable[..., list[dict]] | None = None,
    checkpointer: BaseCheckpointSaver | None = None,
    auto_commit: bool = True,
) -> dict[str, Any]:
    """
    Execute the bounded Agentic RAG graph synchronously.
    Returns sanitized answer, validated source metadata, status, and execution metrics.
    """
    ctx = prepare_agent_execution(
        query,
        agent_id=agent_id,
        document_id=document_id,
        allowed_document_ids=allowed_document_ids,
        conversation_id=conversation_id,
        top_k=top_k,
        max_iterations=max_iterations,
        max_tool_calls=max_tool_calls,
        cfg=cfg,
        llm=llm,
        search_fn=search_fn,
        checkpointer=checkpointer,
    )

    start_time = time.perf_counter()
    logger.info(
        "AGENT_RAG: Execution started | run_id=%s | agent=%s | model=%s | doc_scope=%s | memory=%s | max_iter=%d | max_tools=%d | deadline_s=%.1f",
        ctx.run_id,
        ctx.agent_id,
        ctx.selected_model,
        document_id or ("scoped" if ctx.effective_scope is not None else "all"),
        "persistent" if (ctx.thread_id is not None and ctx.active_checkpointer is not None) else "stateless",
        ctx.effective_max_iter,
        ctx.effective_max_tools,
        ctx.deadline_seconds,
    )

    def _invoke_and_finalize() -> dict[str, Any]:
        is_persistent = ctx.thread_id is not None and ctx.active_checkpointer is not None
        if is_persistent and ctx.clean_conv_id is not None:
            _, base_cp_id = begin_transactional_turn(
                ctx.clean_conv_id,
                ctx.run_id,
                ctx.active_checkpointer,
                agent_id=ctx.agent_id,
                agent_version=ctx.agent_version,
                config_hash=ctx.config_hash,
            )
            if base_cp_id is not None:
                ctx.invoke_config["configurable"]["checkpoint_ns"] = ""
                ctx.invoke_config["configurable"]["checkpoint_id"] = base_cp_id
                repaired_cp_id = repair_checkpoint_state(ctx.graph, ctx.invoke_config)
                if repaired_cp_id is not None:
                    ctx.invoke_config["configurable"]["checkpoint_id"] = repaired_cp_id

        try:
            final_state = ctx.graph.invoke(ctx.initial_state, config=ctx.invoke_config)
            result = finalize_agent_result(
                final_state,
                clean_query=ctx.clean_query,
                clean_conv_id=ctx.clean_conv_id,
                start_time=start_time,
                agent_id=ctx.agent_id,
                agent_name=ctx.agent_name,
                agent_version=ctx.agent_version,
            )
        except ModelServiceError as exc:
            if is_persistent:
                abort_transactional_turn(
                    ctx.run_id,
                    ctx.clean_conv_id,
                    status="failed",
                    error_type=exc.error_type,
                )
            raise
        except Exception as exc:
            translated = translate_provider_error(exc, operation="agent execution")
            logger.error(
                "AGENT_RAG: Graph invocation failed | exception_type=%s | mapped_error=%s",
                type(exc).__name__,
                translated.error_type,
            )
            if is_persistent:
                abort_transactional_turn(
                    ctx.run_id,
                    ctx.clean_conv_id,
                    status="failed",
                    error_type=translated.error_type,
                )
            raise translated from exc

        candidate_cp_id: str | None = None
        if is_persistent and ctx.clean_conv_id is not None:
            snap = ctx.graph.get_state({"configurable": {"thread_id": ctx.thread_id}})
            if snap is not None:
                candidate_cp_id = snap.config.get("configurable", {}).get("checkpoint_id")
            if auto_commit:
                commit_transactional_turn(
                    run_id=ctx.run_id,
                    conversation_id=ctx.clean_conv_id,
                    candidate_checkpoint_id=candidate_cp_id,
                    user_content=ctx.clean_query,
                    assistant_content=result["answer"],
                    sources=result["sources"],
                    agent_id=ctx.agent_id,
                    agent_version=ctx.agent_version,
                )

        result["run_id"] = ctx.run_id
        result["candidate_checkpoint_id"] = candidate_cp_id
        return result

    if ctx.thread_id is not None:
        with get_thread_lock(ctx.thread_id):
            return _invoke_and_finalize()
    return _invoke_and_finalize()
