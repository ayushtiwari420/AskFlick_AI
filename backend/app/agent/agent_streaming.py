"""Streaming Agentic RAG service bridging synchronous LangGraph execution to FastAPI SSE."""

from __future__ import annotations

import asyncio
import json
import logging
import queue
import threading
import time
from typing import Any, AsyncIterator, Awaitable, Callable
from uuid import uuid4

from langgraph.checkpoint.base import BaseCheckpointSaver

from app.agent.agent_config import ASKFLICK_RAG_AGENT
from app.agent.agent_graph import _extract_visible_text, repair_checkpoint_state
from app.agent.agent_state import _merge_sources
from app.agent.agent_runtime import (
    AgentExecutionContext,
    finalize_agent_result,
    prepare_agent_execution,
)
from app.agent.memory import (
    abort_transactional_turn,
    begin_transactional_turn,
    commit_transactional_turn,
    get_thread_lock,
)
from app.core.config import Settings
from app.core.errors import ModelServiceError, translate_provider_error

logger = logging.getLogger(__name__)

DEFAULT_HEARTBEAT_INTERVAL_SECONDS = 15.0
DEFAULT_QUEUE_MAXSIZE = 256
_QUEUE_POLL_SECONDS = 0.25


def format_sse_event(event: str, data: dict[str, Any]) -> str:
    """Format a named Server-Sent Event frame with JSON payload."""
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


def format_sse_heartbeat() -> str:
    """Format an SSE comment heartbeat to keep long-lived connections alive."""
    return ": keep-alive\n\n"


def extract_visible_text(message_or_chunk: Any) -> str:
    """Extract only permitted visible assistant text from a model message or chunk."""
    return _extract_visible_text(message_or_chunk)


def transform_graph_event(
    mode: str,
    payload: Any,
) -> tuple[str, dict[str, Any]] | None:
    """Transform an internal LangGraph stream chunk into a public SSE event tuple."""
    if mode != "custom" or not isinstance(payload, dict):
        return None

    event_type = payload.get("type")
    if event_type == "token":
        content = payload.get("content")
        if not isinstance(content, str) or not content:
            return None
        return (
            "token",
            {
                "content": content,
                "llm_call": payload.get("llm_call", 1),
            },
        )

    if event_type == "retrieval_started":
        return (
            "retrieval_started",
            {
                "tool": str(payload.get("tool") or "search_documents_tool"),
                "top_k": payload.get("top_k"),
            },
        )

    if event_type == "retrieval_completed":
        data_payload: dict[str, Any] = {
            "tool": str(payload.get("tool") or "search_documents_tool"),
            "status": str(payload.get("status") or "ok"),
            "source_count": int(payload.get("source_count", 0)),
            "duration_ms": float(payload.get("duration_ms", 0.0)),
        }
        if isinstance(payload.get("retrieval_metrics"), dict):
            data_payload["retrieval_metrics"] = payload["retrieval_metrics"]
        return ("retrieval_completed", data_payload)

    if event_type == "tool_started":
        return (
            "tool_started",
            {
                "tool": str(payload.get("tool") or "unknown"),
                "call_index": int(payload.get("call_index", 1)),
            },
        )

    if event_type == "tool_completed":
        return (
            "tool_completed",
            {
                "tool": str(payload.get("tool") or "unknown"),
                "status": str(payload.get("status") or "ok"),
                "duration_ms": float(payload.get("duration_ms", 0.0)),
            },
        )

    return None


def collect_final_streaming_result(
    final_state: dict[str, Any],
    *,
    clean_query: str,
    clean_conv_id: str | None,
    start_time: float,
    agent_id: str = ASKFLICK_RAG_AGENT.agent_id,
    agent_name: str = ASKFLICK_RAG_AGENT.name,
    agent_version: int = 1,
) -> dict[str, Any]:
    """Collect authoritative answer, validated citations, status, and metrics."""
    return finalize_agent_result(
        final_state,
        clean_query=clean_query,
        clean_conv_id=clean_conv_id,
        start_time=start_time,
        agent_id=agent_id,
        agent_name=agent_name,
        agent_version=agent_version,
    )


def _put_with_cancel(
    out_queue: queue.Queue[tuple[str, Any]],
    item: tuple[str, Any],
    cancel_event: threading.Event,
) -> bool:
    """Put an item into a bounded queue without deadlocking on cancellation."""
    while not cancel_event.is_set():
        try:
            out_queue.put(item, timeout=0.1)
            return True
        except queue.Full:
            continue
    return False


def _get_with_timeout(
    out_queue: queue.Queue[tuple[str, Any]],
    timeout: float,
) -> tuple[str, Any] | None:
    """Poll the bounded queue from a worker threadpool without blocking the event loop."""
    try:
        return out_queue.get(timeout=timeout)
    except queue.Empty:
        return None


def _run_graph_stream_worker(
    ctx: AgentExecutionContext,
    out_queue: queue.Queue[tuple[str, Any]],
    cancel_event: threading.Event,
    worker_done: threading.Event,
    start_time: float,
    auto_title: str | None = None,
    on_complete_commit: Callable[[dict[str, Any], str | None], None] | None = None,
) -> None:
    """Execute synchronous graph.stream() and transactional commit inside a tracked worker thread."""
    merged_state: dict[str, Any] = dict(ctx.initial_state)
    merged_state["retrieved_sources"] = []
    is_persistent = ctx.thread_id is not None and ctx.active_checkpointer is not None

    def _stream_and_commit() -> None:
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

        stream_iter = ctx.graph.stream(
            ctx.initial_state,
            config=ctx.invoke_config,
            stream_mode=["updates", "custom"],
        )
        try:
            for item in stream_iter:
                if cancel_event.is_set():
                    break

                if not isinstance(item, tuple) or len(item) != 2:
                    continue
                mode, payload = item

                if mode == "custom":
                    transformed = transform_graph_event(mode, payload)
                    if transformed is not None:
                        _put_with_cancel(out_queue, ("event", transformed), cancel_event)
                elif mode == "updates" and isinstance(payload, dict):
                    for node_update in payload.values():
                        if isinstance(node_update, dict):
                            for key, value in node_update.items():
                                if key == "messages" and isinstance(value, list):
                                    existing_msgs = list(merged_state.get("messages") or [])
                                    merged_state["messages"] = existing_msgs + value
                                elif key == "retrieved_sources" and isinstance(value, list):
                                    merged_state["retrieved_sources"] = _merge_sources(
                                        merged_state.get("retrieved_sources"),
                                        value,
                                    )
                                else:
                                    merged_state[key] = value
        finally:
            if hasattr(stream_iter, "close"):
                try:
                    stream_iter.close()
                except Exception:
                    pass

        if cancel_event.is_set():
            if is_persistent:
                abort_transactional_turn(
                    ctx.run_id,
                    ctx.clean_conv_id,
                    status="cancelled",
                    error_type="cancelled",
                )
            return

        final_state = merged_state
        candidate_cp_id: str | None = None
        if is_persistent:
            snap = ctx.graph.get_state({"configurable": {"thread_id": ctx.thread_id}})
            if snap is not None and snap.values:
                final_state = dict(snap.values)
                candidate_cp_id = snap.config.get("configurable", {}).get("checkpoint_id")

        try:
            result = collect_final_streaming_result(
                final_state,
                clean_query=ctx.clean_query,
                clean_conv_id=ctx.clean_conv_id,
                start_time=start_time,
                agent_id=ctx.agent_id,
                agent_name=ctx.agent_name,
                agent_version=ctx.agent_version,
            )
            result["run_id"] = ctx.run_id
        except ModelServiceError as exc:
            if is_persistent:
                abort_transactional_turn(
                    ctx.run_id,
                    ctx.clean_conv_id,
                    status="failed",
                    error_type=exc.error_type,
                )
            _put_with_cancel(out_queue, ("error", exc), cancel_event)
            return

        if cancel_event.is_set():
            if is_persistent:
                abort_transactional_turn(
                    ctx.run_id,
                    ctx.clean_conv_id,
                    status="cancelled",
                    error_type="cancelled",
                )
            return

        if on_complete_commit is not None:
            try:
                on_complete_commit(result, candidate_cp_id)
            except Exception:
                logger.exception(
                    "AGENT_STREAM: Application history commit failed | run_id=%s",
                    ctx.run_id,
                )
                if is_persistent:
                    abort_transactional_turn(
                        ctx.run_id,
                        ctx.clean_conv_id,
                        status="failed",
                        error_type="persistence_error",
                    )
                _put_with_cancel(
                    out_queue,
                    (
                        "error",
                        ModelServiceError(
                            "Failed to persist conversation history.",
                            error_type="persistence_error",
                            status_code=500,
                        ),
                    ),
                    cancel_event,
                )
                return
        elif is_persistent and ctx.clean_conv_id is not None:
            try:
                commit_transactional_turn(
                    run_id=ctx.run_id,
                    conversation_id=ctx.clean_conv_id,
                    candidate_checkpoint_id=candidate_cp_id,
                    user_content=ctx.clean_query,
                    assistant_content=result["answer"],
                    sources=result["sources"],
                    auto_title=auto_title,
                    agent_id=ctx.agent_id,
                    agent_version=ctx.agent_version,
                )
            except Exception:
                logger.exception(
                    "AGENT_STREAM: Transactional commit failed | run_id=%s",
                    ctx.run_id,
                )
                abort_transactional_turn(
                    ctx.run_id,
                    ctx.clean_conv_id,
                    status="failed",
                    error_type="persistence_error",
                )
                _put_with_cancel(
                    out_queue,
                    (
                        "error",
                        ModelServiceError(
                            "Failed to persist conversation history.",
                            error_type="persistence_error",
                            status_code=500,
                        ),
                    ),
                    cancel_event,
                )
                return

        _put_with_cancel(out_queue, ("done", result), cancel_event)

    try:
        if ctx.thread_id is not None:
            with get_thread_lock(ctx.thread_id):
                _stream_and_commit()
        else:
            _stream_and_commit()
    except ModelServiceError as exc:
        if is_persistent:
            abort_transactional_turn(
                ctx.run_id,
                ctx.clean_conv_id,
                status="failed",
                error_type=exc.error_type,
            )
        _put_with_cancel(out_queue, ("error", exc), cancel_event)
    except Exception as exc:
        translated = translate_provider_error(exc, operation="agent streaming")
        logger.error(
            "AGENT_STREAM: Graph stream failed | exception_type=%s | mapped_error=%s",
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
        _put_with_cancel(out_queue, ("error", translated), cancel_event)
    finally:
        worker_done.set()
        try:
            out_queue.put_nowait(("worker_exit", None))
        except queue.Full:
            pass


async def stream_agent_rag(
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
    is_disconnected: Callable[[], Awaitable[bool]] | None = None,
    auto_title: str | None = None,
    on_complete_commit: Callable[[dict[str, Any], str | None], None] | None = None,
    heartbeat_interval_seconds: float = DEFAULT_HEARTBEAT_INTERVAL_SECONDS,
    queue_maxsize: int = DEFAULT_QUEUE_MAXSIZE,
    worker_join_timeout: float = 5.0,
) -> AsyncIterator[str]:
    """Stream Agentic RAG execution as Server-Sent Events without blocking the event loop."""
    cancel_event = threading.Event()
    worker_done = threading.Event()
    out_queue: queue.Queue[tuple[str, Any]] = queue.Queue(maxsize=queue_maxsize)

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
        cancel_event=cancel_event,
        stream_tokens=True,
    )

    run_id = ctx.run_id
    seq = 0
    start_time = time.perf_counter()

    def _next_event(event_name: str, payload: dict[str, Any]) -> str:
        nonlocal seq
        seq += 1
        enriched = {
            "run_id": run_id,
            "seq": seq,
            "conversation_id": ctx.clean_conv_id,
            **payload,
        }
        return format_sse_event(event_name, enriched)

    logger.info(
        "AGENT_STREAM: Execution started | run_id=%s | agent=%s | model=%s | doc_scope=%s | memory=%s",
        run_id,
        ASKFLICK_RAG_AGENT.agent_id,
        ctx.selected_model,
        document_id or ("scoped" if ctx.effective_scope is not None else "all"),
        "persistent" if (ctx.thread_id is not None and ctx.active_checkpointer is not None) else "stateless",
    )

    worker = threading.Thread(
        target=_run_graph_stream_worker,
        args=(
            ctx,
            out_queue,
            cancel_event,
            worker_done,
            start_time,
            auto_title,
            on_complete_commit,
        ),
        name=f"agent-stream-{run_id[:8]}",
        daemon=True,
    )
    worker.start()

    last_emit = time.monotonic()
    poll_timeout = min(_QUEUE_POLL_SECONDS, max(0.05, heartbeat_interval_seconds))
    terminal_sent = False

    try:
        yield _next_event(
            "agent_started",
            {
                "agent_id": ctx.agent_id,
                "agent_name": ctx.agent_name,
                "agent_version": ctx.agent_version,
            },
        )
        last_emit = time.monotonic()

        while True:
            if is_disconnected is not None and await is_disconnected():
                logger.info("AGENT_STREAM: Client disconnected | run_id=%s", run_id)
                cancel_event.set()
                raise asyncio.CancelledError()

            item = await asyncio.to_thread(_get_with_timeout, out_queue, poll_timeout)
            if item is None:
                now = time.monotonic()
                if now - last_emit >= heartbeat_interval_seconds:
                    yield format_sse_heartbeat()
                    last_emit = now
                continue

            kind, payload = item
            if kind == "event":
                event_name, event_data = payload
                yield _next_event(event_name, event_data)
                last_emit = time.monotonic()
                continue

            if kind == "error":
                err: ModelServiceError = payload
                terminal_sent = True
                yield _next_event(
                    "error",
                    {
                        "error_type": err.error_type,
                        "message": err.message,
                        "status_code": err.status_code,
                    },
                )
                break

            if kind == "done":
                result = payload
                yield _next_event(
                    "citations",
                    {
                        "total_sources": result["total_sources"],
                        "sources": result["sources"],
                    },
                )
                terminal_sent = True
                yield _next_event("completed", result)
                break

            if kind == "worker_exit":
                if not terminal_sent and not cancel_event.is_set():
                    terminal_sent = True
                    yield _next_event(
                        "error",
                        {
                            "error_type": "stream_interrupted",
                            "message": "Agent stream terminated unexpectedly.",
                            "status_code": 500,
                        },
                    )
                break

    except asyncio.CancelledError:
        cancel_event.set()
        raise
    finally:
        cancel_event.set()
        while not out_queue.empty():
            try:
                out_queue.get_nowait()
            except queue.Empty:
                break
        finished = await asyncio.to_thread(worker_done.wait, worker_join_timeout)
        if not finished:
            logger.warning(
                "AGENT_STREAM: Worker %s still finalizing after %.1fs; conversation lock remains held until worker exits",
                run_id,
                worker_join_timeout,
            )
