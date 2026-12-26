"""LangGraph StateGraph orchestration for AskFlick Agentic RAG."""

from __future__ import annotations

import json
import logging
import threading
import time
from typing import Any

from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    RemoveMessage,
    SystemMessage,
    ToolMessage,
)
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.config import get_stream_writer
from langgraph.graph import END, START, StateGraph
from langgraph.prebuilt import ToolNode

from app.agent.agent_config import ASKFLICK_RAG_AGENT
from app.agent.agent_state import AgentState
from app.agent.context_manager import (
    build_optimized_context,
    collect_context_metrics,
    filter_tool_message_for_scope,
    validate_tool_sequence,
)
from app.agent.summarization import generate_incremental_summary, should_summarize
from app.agent.tool_registry import ToolRegistry
from app.core.config import Settings, get_settings
from app.core.errors import ModelServiceError, extract_http_status, translate_provider_error

logger = logging.getLogger(__name__)


def _extract_trusted_sources(tool_messages: list[BaseMessage]) -> list[dict]:
    """Extract only trusted source metadata (never raw document text) from retrieval ToolMessages."""
    sources: list[dict] = []
    for msg in tool_messages:
        if not isinstance(msg, ToolMessage):
            continue
        if getattr(msg, "name", None) != "search_documents_tool":
            continue
        if not isinstance(msg.content, str):
            continue

        try:
            payload = json.loads(msg.content)
        except json.JSONDecodeError:
            continue

        if payload.get("status") != "ok":
            continue

        for item in payload.get("results", []):
            if not isinstance(item, dict):
                continue
            doc_id = item.get("document_id")
            chunk_id = item.get("chunk_id")
            if doc_id is None or chunk_id is None:
                continue
            sources.append(
                {
                    "document_id": str(doc_id),
                    "filename": item.get("filename"),
                    "page_number": item.get("page_number"),
                    "chunk_id": chunk_id,
                    "similarity": item.get("similarity"),
                }
            )
    return sources


def _extract_retrieval_metrics(tool_messages: list[BaseMessage]) -> dict[str, Any] | None:
    """Extract safe retrieval telemetry (never raw document text) from retrieval ToolMessages."""
    latest: dict[str, Any] | None = None
    for msg in tool_messages:
        if not isinstance(msg, ToolMessage):
            continue
        if getattr(msg, "name", None) != "search_documents_tool":
            continue
        if not isinstance(msg.content, str):
            continue
        try:
            payload = json.loads(msg.content)
        except json.JSONDecodeError:
            continue
        metrics = payload.get("retrieval_metrics")
        if isinstance(metrics, dict):
            latest = metrics
    return latest


def collect_validated_citations(
    answer: str,
    retrieved_sources: list[dict],
) -> list[dict]:
    """
    Build validated, deduplicated source metadata from state.retrieved_sources.
    Marks whether each verified source was explicitly referenced in the final answer.
    """
    answer_lower = (answer or "").lower()
    validated: list[dict] = []

    for index, src in enumerate(retrieved_sources, start=1):
        filename = str(src.get("filename") or "")
        doc_id = str(src.get("document_id") or "")
        is_cited = bool(
            (filename and filename.lower() in answer_lower)
            or (doc_id and doc_id.lower() in answer_lower)
        )
        validated.append(
            {
                "source_id": index,
                "document_id": doc_id,
                "filename": src.get("filename"),
                "page_number": src.get("page_number"),
                "chunk_id": src.get("chunk_id"),
                "similarity": src.get("similarity"),
                "cited": is_cited,
            }
        )

    return validated


def _filter_tool_message_for_scope(
    msg: ToolMessage,
    allowed_document_ids: frozenset[str] | None,
) -> ToolMessage:
    """Redact or filter cached search_documents_tool outputs if document scope narrowed."""
    return filter_tool_message_for_scope(msg, allowed_document_ids)


def sanitize_messages_for_llm(
    messages: list[BaseMessage],
    allowed_document_ids: frozenset[str] | None = None,
) -> list[BaseMessage]:
    """Ensure prompt history has no duplicate SystemMessages, no dangling tool calls,
    and no cached retrieval chunks outside the current document scope.
    """
    return validate_tool_sequence(messages, allowed_document_ids=allowed_document_ids)


def repair_checkpoint_state(graph: Any, config: dict[str, Any]) -> str | None:
    """Remove incomplete or dangling tool-call messages from a checkpointed thread
    so a failed, interrupted, or limit-reached turn never breaks subsequent turns.
    Returns the resulting checkpoint_id if updated, else None.
    """
    snapshot = graph.get_state(config)
    if snapshot is None or not snapshot.values:
        return None

    values = snapshot.values
    messages: list[BaseMessage] = list(values.get("messages") or [])
    if not messages:
        return None

    to_remove_ids: list[str] = []
    seen_remove: set[str] = set()

    def _mark_remove(msg: BaseMessage) -> None:
        msg_id = getattr(msg, "id", None)
        if msg_id and msg_id not in seen_remove:
            seen_remove.add(msg_id)
            to_remove_ids.append(msg_id)

    # 1. If the previous turn failed or was left running, drop the trailing incomplete turn
    #    from the last HumanMessage onwards so failed turns do not pollute future context.
    last_status = values.get("status")
    if last_status in {"failed", "running"}:
        last_human_idx = None
        for idx in range(len(messages) - 1, -1, -1):
            if isinstance(messages[idx], HumanMessage):
                last_human_idx = idx
                break
        if last_human_idx is not None:
            trailing = messages[last_human_idx:]
            has_final_ai = any(
                isinstance(m, AIMessage) and not (getattr(m, "tool_calls", None) or [])
                for m in trailing
            )
            if not has_final_ai:
                for m in trailing:
                    _mark_remove(m)

    # 2. Scan remaining messages for any dangling AIMessage(tool_calls=...) or orphan ToolMessages.
    idx = 0
    total = len(messages)
    while idx < total:
        msg = messages[idx]
        msg_id = getattr(msg, "id", None)
        if msg_id in seen_remove:
            idx += 1
            continue

        if isinstance(msg, ToolMessage):
            _mark_remove(msg)
            idx += 1
            continue

        if isinstance(msg, AIMessage):
            pending_calls = getattr(msg, "tool_calls", None) or []
            if pending_calls:
                expected_ids = {
                    tc.get("id")
                    for tc in pending_calls
                    if isinstance(tc, dict) and tc.get("id") is not None
                }
                matched_ids: set[Any] = set()
                lookahead_msgs: list[ToolMessage] = []
                lookahead = idx + 1
                while lookahead < total and isinstance(messages[lookahead], ToolMessage):
                    t_msg = messages[lookahead]
                    if getattr(t_msg, "id", None) not in seen_remove:
                        lookahead_msgs.append(t_msg)
                        if t_msg.tool_call_id in expected_ids:
                            matched_ids.add(t_msg.tool_call_id)
                    lookahead += 1

                if not (expected_ids and expected_ids.issubset(matched_ids)):
                    _mark_remove(msg)
                    for t_msg in lookahead_msgs:
                        _mark_remove(t_msg)

                idx = lookahead
                continue

        idx += 1

    if to_remove_ids:
        logger.warning(
            "AGENT_GRAPH: Removing %d invalid/incomplete checkpoint message(s) before new turn",
            len(to_remove_ids),
        )
        updated_cfg = graph.update_state(
            snapshot.config,
            {"messages": [RemoveMessage(id=mid) for mid in to_remove_ids]},
        )
        if isinstance(updated_cfg, dict):
            return updated_cfg.get("configurable", {}).get("checkpoint_id")
    return None


def _extract_visible_text(message_or_chunk: Any) -> str:
    """Extract only permitted visible assistant text, excluding reasoning/thinking blocks."""
    content = getattr(message_or_chunk, "content", "")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict) and block.get("type") == "text":
                text_val = block.get("text")
                if isinstance(text_val, str):
                    parts.append(text_val)
        return "".join(parts)
    return ""


def _emit_custom_event(payload: dict[str, Any]) -> None:
    """Emit a custom LangGraph stream event when streaming is active (no-op otherwise)."""
    try:
        writer = get_stream_writer()
        writer(payload)
    except Exception:
        pass


def build_agent_graph(
    *,
    llm: Any,
    registry: ToolRegistry,
    max_iterations: int = 6,
    max_tool_calls: int = 8,
    execution_deadline_seconds: float | None = 90.0,
    system_prompt: str = ASKFLICK_RAG_AGENT.instructions,
    checkpointer: BaseCheckpointSaver | None = None,
    cancel_event: threading.Event | None = None,
    stream_tokens: bool = False,
    cfg: Settings | None = None,
):
    """Build and compile the bounded AskFlick Agentic RAG StateGraph."""
    active_cfg = cfg or get_settings()
    if max_iterations <= 0:
        raise ValueError("max_iterations must be a positive integer.")
    if max_tool_calls <= 0:
        raise ValueError("max_tool_calls must be a positive integer.")
    if execution_deadline_seconds is not None and execution_deadline_seconds <= 0:
        raise ValueError("execution_deadline_seconds must be positive when provided.")

    deadline_monotonic = (
        time.monotonic() + execution_deadline_seconds
        if execution_deadline_seconds is not None
        else None
    )
    selected_model = getattr(llm, "model_name", None) or getattr(llm, "model", "unknown")

    llm_with_tools = llm.bind_tools(registry.tools) if registry.tools else llm
    tool_node = ToolNode(registry.tools, handle_tool_errors=True)

    def _deadline_exceeded(state: AgentState) -> bool:
        deadline = (
            state["execution_deadline"]
            if "execution_deadline" in state
            else deadline_monotonic
        )
        return deadline is not None and time.monotonic() >= deadline

    def _is_cancelled() -> bool:
        return cancel_event is not None and cancel_event.is_set()

    def _cancelled_state() -> dict[str, Any]:
        return {
            "status": "failed",
            "error": {
                "error_type": "cancelled",
                "message": "Execution was cancelled by the client.",
                "status_code": 499,
            },
        }

    def call_model(state: AgentState) -> dict[str, Any]:
        if _is_cancelled():
            return _cancelled_state()

        current_llm_calls = state.get("llm_calls", 0)
        if _deadline_exceeded(state):
            logger.warning(
                "AGENT_GRAPH: Execution deadline exceeded before LLM call %d",
                current_llm_calls + 1,
            )
            return {
                "status": "limit_reached",
                "messages": [
                    AIMessage(
                        content=(
                            "I reached the overall execution time limit before completing the response. "
                            "Please try again or narrow your question."
                        )
                    )
                ],
            }

        existing_summary = state.get("conversation_summary")
        through_id = state.get("summarized_through_message_id")
        summary_version = int(state.get("summary_version") or 0)
        summary_doc_ids = state.get("summary_document_ids")
        summarization_calls = int(state.get("summarization_calls") or 0)
        summary_updated = False

        try:
            opt_ctx = build_optimized_context(
                messages=state["messages"],
                system_prompt=system_prompt,
                tools=registry.tools,
                conversation_summary=existing_summary,
                summarized_through_message_id=through_id,
                summary_document_ids=summary_doc_ids,
                allowed_document_ids=registry.allowed_document_ids,
                model_name=str(selected_model),
                cfg=active_cfg,
                llm=llm,
            )
        except ModelServiceError as exc:
            return {
                "llm_calls": current_llm_calls,
                "summarization_calls": summarization_calls,
                "status": "failed",
                "error": {
                    "error_type": exc.error_type,
                    "message": exc.message,
                    "status_code": exc.status_code,
                },
            }

        do_summarize, eligible_turns = should_summarize(
            estimated_original_context_tokens=opt_ctx.estimated_original_context_tokens,
            excluded_turns=opt_ctx.excluded_turns,
            turns=opt_ctx.turns,
            retained_turns=opt_ctx.retained_turns,
            summarized_through_message_id=None if opt_ctx.summary_invalidated_for_scope else through_id,
            summarization_calls=summarization_calls,
            cfg=active_cfg,
        )

        if do_summarize and (current_llm_calls + 1 < max_iterations):
            deadline_val = (
                state["execution_deadline"]
                if "execution_deadline" in state
                else deadline_monotonic
            )
            outcome = generate_incremental_summary(
                llm=llm,
                existing_summary=opt_ctx.active_summary,
                existing_through_message_id=None if opt_ctx.summary_invalidated_for_scope else through_id,
                existing_version=summary_version,
                existing_document_ids=[] if opt_ctx.summary_invalidated_for_scope else summary_doc_ids,
                newly_eligible_turns=eligible_turns,
                allowed_document_ids=registry.allowed_document_ids,
                cfg=active_cfg,
                cancel_event=cancel_event,
                execution_deadline=deadline_val,
            )
            current_llm_calls += outcome.calls_made
            summarization_calls += outcome.calls_made

            if outcome.cancelled or _is_cancelled():
                return _cancelled_state()

            if outcome.succeeded:
                existing_summary = outcome.conversation_summary
                through_id = outcome.summarized_through_message_id
                summary_version = outcome.summary_version
                summary_doc_ids = outcome.summary_document_ids
                summary_updated = True
                try:
                    opt_ctx = build_optimized_context(
                        messages=state["messages"],
                        system_prompt=system_prompt,
                        tools=registry.tools,
                        conversation_summary=existing_summary,
                        summarized_through_message_id=through_id,
                        summary_document_ids=summary_doc_ids,
                        allowed_document_ids=registry.allowed_document_ids,
                        model_name=str(selected_model),
                        cfg=active_cfg,
                        llm=llm,
                    )
                except ModelServiceError as exc:
                    return {
                        "llm_calls": current_llm_calls,
                        "summarization_calls": summarization_calls,
                        "status": "failed",
                        "error": {
                            "error_type": exc.error_type,
                            "message": exc.message,
                            "status_code": exc.status_code,
                        },
                    }

        ctx_metrics = collect_context_metrics(
            opt_ctx,
            summary_updated=summary_updated,
            summarization_calls=summarization_calls,
        )
        prompt_messages = opt_ctx.prompt_messages

        llm_start = time.perf_counter()
        logger.info(
            "AGENT_GRAPH: LLM invocation started | llm_call=%d | model=%s",
            current_llm_calls + 1,
            selected_model,
        )

        try:
            if stream_tokens and hasattr(llm_with_tools, "stream"):
                accumulated = None
                saw_tool_calls = False
                stream_iter = llm_with_tools.stream(prompt_messages)
                try:
                    for chunk in stream_iter:
                        if _is_cancelled():
                            if hasattr(stream_iter, "close"):
                                try:
                                    stream_iter.close()
                                except Exception:
                                    pass
                            return _cancelled_state()

                        accumulated = chunk if accumulated is None else accumulated + chunk
                        if getattr(chunk, "tool_call_chunks", None) or getattr(
                            chunk, "tool_calls", None
                        ):
                            saw_tool_calls = True

                        if not saw_tool_calls:
                            visible_piece = _extract_visible_text(chunk)
                            if visible_piece:
                                _emit_custom_event(
                                    {
                                        "type": "token",
                                        "content": visible_piece,
                                        "llm_call": current_llm_calls + 1,
                                    }
                                )
                finally:
                    if hasattr(stream_iter, "close"):
                        try:
                            stream_iter.close()
                        except Exception:
                            pass

                if accumulated is None:
                    response = AIMessage(content="")
                else:
                    response = AIMessage(
                        content=_extract_visible_text(accumulated),
                        tool_calls=list(getattr(accumulated, "tool_calls", None) or []),
                        response_metadata=dict(
                            getattr(accumulated, "response_metadata", None) or {}
                        ),
                        usage_metadata=getattr(accumulated, "usage_metadata", None),
                    )
            else:
                response = llm_with_tools.invoke(prompt_messages)
                if _is_cancelled():
                    return _cancelled_state()
                if stream_tokens and not (getattr(response, "tool_calls", None) or []):
                    visible_text = _extract_visible_text(response)
                    if visible_text:
                        _emit_custom_event(
                            {
                                "type": "token",
                                "content": visible_text,
                                "llm_call": current_llm_calls + 1,
                            }
                        )
        except ModelServiceError as exc:
            duration_ms = round((time.perf_counter() - llm_start) * 1000, 2)
            logger.warning(
                "AGENT_GRAPH: LLM invocation failed | exception_type=%s | error_type=%s | http_status=%s | duration_ms=%.2f",
                type(exc).__name__,
                exc.error_type,
                exc.status_code,
                duration_ms,
            )
            return {
                "llm_calls": current_llm_calls + 1,
                "status": "failed",
                "error": {
                    "error_type": exc.error_type,
                    "message": exc.message,
                    "status_code": exc.status_code,
                },
            }
        except Exception as exc:
            duration_ms = round((time.perf_counter() - llm_start) * 1000, 2)
            http_status = extract_http_status(exc)
            translated = translate_provider_error(exc, operation="agent completion")
            logger.error(
                "AGENT_GRAPH: LLM invocation failed | exception_type=%s | provider_http_status=%s | mapped_error=%s | mapped_status=%d | duration_ms=%.2f",
                type(exc).__name__,
                http_status,
                translated.error_type,
                translated.status_code,
                duration_ms,
            )
            return {
                "llm_calls": current_llm_calls + 1,
                "status": "failed",
                "error": {
                    "error_type": translated.error_type,
                    "message": translated.message,
                    "status_code": translated.status_code,
                },
            }

        duration_ms = round((time.perf_counter() - llm_start) * 1000, 2)
        pending_tools = getattr(response, "tool_calls", None) or []
        metadata = getattr(response, "response_metadata", None) or {}
        finish_reason = metadata.get("finish_reason") or metadata.get("stop_reason")

        logger.info(
            "AGENT_GRAPH: LLM invocation completed | llm_call=%d | model=%s | finish_reason=%s | tool_calls=%d | duration_ms=%.2f",
            current_llm_calls + 1,
            selected_model,
            finish_reason,
            len(pending_tools),
            duration_ms,
        )

        if finish_reason == "length":
            out: dict[str, Any] = {
                "messages": [response],
                "llm_calls": current_llm_calls + 1,
                "summarization_calls": summarization_calls,
                "context_metrics": ctx_metrics,
                "status": "truncated",
                "error": {
                    "error_type": "invalid_response",
                    "message": "Model response was truncated before completion.",
                    "status_code": 502,
                },
            }
            if summary_updated:
                out["conversation_summary"] = existing_summary
                out["summarized_through_message_id"] = through_id
                out["summary_version"] = summary_version
                out["summary_document_ids"] = summary_doc_ids
            return out

        content = getattr(response, "content", "")
        if not pending_tools and (not isinstance(content, str) or not content.strip()):
            out = {
                "messages": [response],
                "llm_calls": current_llm_calls + 1,
                "summarization_calls": summarization_calls,
                "context_metrics": ctx_metrics,
                "status": "failed",
                "error": {
                    "error_type": "invalid_response",
                    "message": "Model returned an empty response.",
                    "status_code": 502,
                },
            }
            if summary_updated:
                out["conversation_summary"] = existing_summary
                out["summarized_through_message_id"] = through_id
                out["summary_version"] = summary_version
                out["summary_document_ids"] = summary_doc_ids
            return out

        next_status = "running" if pending_tools else "completed"
        out = {
            "messages": [response],
            "llm_calls": current_llm_calls + 1,
            "summarization_calls": summarization_calls,
            "context_metrics": ctx_metrics,
            "status": next_status,
            "error": None,
        }
        if summary_updated:
            out["conversation_summary"] = existing_summary
            out["summarized_through_message_id"] = through_id
            out["summary_version"] = summary_version
            out["summary_document_ids"] = summary_doc_ids
        return out

    def run_tools(state: AgentState) -> dict[str, Any]:
        if _is_cancelled():
            return _cancelled_state()

        last_message = state["messages"][-1]
        pending_calls = getattr(last_message, "tool_calls", None) or []
        unauthorized = registry.find_unauthorized_calls(pending_calls)

        if unauthorized:
            logger.warning(
                "AGENT_GRAPH: Blocked unauthorized tool call(s): %s",
                [tc.get("name") for tc in unauthorized],
            )
            blocked_messages = [
                ToolMessage(
                    content=json.dumps(
                        {
                            "status": "error",
                            "error_type": "unauthorized_tool",
                            "message": f"Tool '{tc.get('name')}' is not in the authorized registry.",
                        }
                    ),
                    tool_call_id=tc.get("id", "unauthorized"),
                    name=str(tc.get("name") or "unauthorized"),
                )
                for tc in pending_calls
            ]
            return {
                "messages": blocked_messages,
                "tool_calls": state.get("tool_calls", 0) + len(pending_calls),
            }

        tool_names = [str(tc.get("name") or "unknown") for tc in pending_calls]
        tool_start = time.perf_counter()
        logger.info(
            "AGENT_GRAPH: Tool invocation started | tools=%s | count=%d",
            tool_names,
            len(pending_calls),
        )

        if stream_tokens:
            for idx, tc in enumerate(pending_calls, start=1):
                t_name = str(tc.get("name") or "unknown")
                if t_name == "search_documents_tool":
                    args = tc.get("args") or {}
                    top_k_val = args.get("top_k", 3) if isinstance(args, dict) else 3
                    _emit_custom_event(
                        {
                            "type": "retrieval_started",
                            "tool": t_name,
                            "top_k": top_k_val if isinstance(top_k_val, int) else 3,
                        }
                    )
                else:
                    _emit_custom_event(
                        {
                            "type": "tool_started",
                            "tool": t_name,
                            "call_index": idx,
                        }
                    )

        result = tool_node.invoke(state)
        tool_messages = result.get("messages", [])
        extracted_sources = _extract_trusted_sources(tool_messages)
        extracted_retrieval_metrics = _extract_retrieval_metrics(tool_messages)
        tool_duration_ms = round((time.perf_counter() - tool_start) * 1000, 2)

        if stream_tokens:
            for idx, tc in enumerate(pending_calls, start=1):
                t_name = str(tc.get("name") or "unknown")
                tc_id = tc.get("id")
                matching_msg = next(
                    (
                        m
                        for m in tool_messages
                        if isinstance(m, ToolMessage) and m.tool_call_id == tc_id
                    ),
                    None,
                )
                t_status = "ok"
                if matching_msg is not None and isinstance(matching_msg.content, str):
                    try:
                        parsed = json.loads(matching_msg.content)
                        if isinstance(parsed, dict) and parsed.get("status"):
                            t_status = str(parsed["status"])
                    except json.JSONDecodeError:
                        pass

                if t_name == "search_documents_tool":
                    event_payload: dict[str, Any] = {
                        "type": "retrieval_completed",
                        "tool": t_name,
                        "status": t_status,
                        "source_count": len(extracted_sources),
                        "duration_ms": tool_duration_ms,
                    }
                    if extracted_retrieval_metrics is not None:
                        event_payload["retrieval_metrics"] = extracted_retrieval_metrics
                    _emit_custom_event(event_payload)
                else:
                    _emit_custom_event(
                        {
                            "type": "tool_completed",
                            "tool": t_name,
                            "status": t_status,
                            "duration_ms": tool_duration_ms,
                        }
                    )

        logger.info(
            "AGENT_GRAPH: Tool invocation completed | tools=%s | count=%d | sources_extracted=%d | duration_ms=%.2f",
            tool_names,
            len(pending_calls),
            len(extracted_sources),
            tool_duration_ms,
        )

        out_tools: dict[str, Any] = {
            "messages": tool_messages,
            "retrieved_sources": extracted_sources,
            "tool_calls": state.get("tool_calls", 0) + len(pending_calls),
        }
        if extracted_retrieval_metrics is not None:
            out_tools["retrieval_metrics"] = extracted_retrieval_metrics
        return out_tools

    def limit_reached(state: AgentState) -> dict[str, Any]:
        llm_calls = state.get("llm_calls", 0)
        tool_calls = state.get("tool_calls", 0)
        logger.warning(
            "AGENT_GRAPH: Execution limit reached | llm_calls=%d/%d | tool_calls=%d/%d",
            llm_calls,
            max_iterations,
            tool_calls,
            max_tool_calls,
        )
        return {
            "status": "limit_reached",
            "messages": [
                AIMessage(
                    content=(
                        "I reached the maximum execution limit before completing all tool steps. "
                        "Please narrow your question or ask a more specific follow-up."
                    )
                )
            ],
        }

    def should_continue(state: AgentState) -> str:
        if _is_cancelled():
            return END

        if state.get("status") in {"failed", "truncated", "limit_reached"}:
            return END

        last_message = state["messages"][-1]
        pending_calls = getattr(last_message, "tool_calls", None) or []

        if not pending_calls:
            return END

        if _deadline_exceeded(state):
            return "limit_reached"

        if state.get("llm_calls", 0) >= max_iterations:
            return "limit_reached"

        # Enforce tool-call budget BEFORE executing pending tool calls.
        if state.get("tool_calls", 0) + len(pending_calls) > max_tool_calls:
            return "limit_reached"

        return "tools"

    builder = StateGraph(AgentState)
    builder.add_node("agent", call_model)
    builder.add_node("tools", run_tools)
    builder.add_node("limit_reached", limit_reached)

    builder.add_edge(START, "agent")
    builder.add_conditional_edges(
        "agent",
        should_continue,
        {
            "tools": "tools",
            "limit_reached": "limit_reached",
            END: END,
        },
    )
    builder.add_edge("tools", "agent")
    builder.add_edge("limit_reached", END)

    return builder.compile(checkpointer=checkpointer)
