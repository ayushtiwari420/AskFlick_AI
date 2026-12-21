"""LangGraph StateGraph orchestration for AskFlick Agentic RAG."""

from __future__ import annotations

import json
import logging
import time
from typing import Any

from langchain_core.messages import AIMessage, BaseMessage, SystemMessage, ToolMessage
from langgraph.graph import END, START, StateGraph
from langgraph.prebuilt import ToolNode

from app.agent.agent_config import ASKFLICK_RAG_AGENT
from app.agent.agent_state import AgentState
from app.agent.tool_registry import ToolRegistry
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


def build_agent_graph(
    *,
    llm: Any,
    registry: ToolRegistry,
    max_iterations: int = 6,
    max_tool_calls: int = 8,
    execution_deadline_seconds: float | None = 90.0,
    system_prompt: str = ASKFLICK_RAG_AGENT.instructions,
):
    """Build and compile the bounded AskFlick Agentic RAG StateGraph."""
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

    llm_with_tools = llm.bind_tools(registry.tools)
    tool_node = ToolNode(registry.tools, handle_tool_errors=True)

    def _deadline_exceeded() -> bool:
        return deadline_monotonic is not None and time.monotonic() >= deadline_monotonic

    def call_model(state: AgentState) -> dict[str, Any]:
        current_llm_calls = state.get("llm_calls", 0)
        if _deadline_exceeded():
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

        prompt_messages: list[BaseMessage] = [
            SystemMessage(content=system_prompt),
            *state["messages"],
        ]

        llm_start = time.perf_counter()
        logger.info(
            "AGENT_GRAPH: LLM invocation started | llm_call=%d | model=%s",
            current_llm_calls + 1,
            selected_model,
        )

        try:
            response = llm_with_tools.invoke(prompt_messages)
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
            return {
                "messages": [response],
                "llm_calls": current_llm_calls + 1,
                "status": "truncated",
                "error": {
                    "error_type": "invalid_response",
                    "message": "Model response was truncated before completion.",
                    "status_code": 502,
                },
            }

        content = getattr(response, "content", "")
        if not pending_tools and (not isinstance(content, str) or not content.strip()):
            return {
                "messages": [response],
                "llm_calls": current_llm_calls + 1,
                "status": "failed",
                "error": {
                    "error_type": "invalid_response",
                    "message": "Model returned an empty response.",
                    "status_code": 502,
                },
            }

        next_status = "running" if pending_tools else "completed"
        return {
            "messages": [response],
            "llm_calls": current_llm_calls + 1,
            "status": next_status,
            "error": None,
        }

    def run_tools(state: AgentState) -> dict[str, Any]:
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

        result = tool_node.invoke(state)
        tool_messages = result.get("messages", [])
        extracted_sources = _extract_trusted_sources(tool_messages)
        tool_duration_ms = round((time.perf_counter() - tool_start) * 1000, 2)

        logger.info(
            "AGENT_GRAPH: Tool invocation completed | tools=%s | count=%d | sources_extracted=%d | duration_ms=%.2f",
            tool_names,
            len(pending_calls),
            len(extracted_sources),
            tool_duration_ms,
        )

        return {
            "messages": tool_messages,
            "retrieved_sources": extracted_sources,
            "tool_calls": state.get("tool_calls", 0) + len(pending_calls),
        }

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
        if state.get("status") in {"failed", "truncated", "limit_reached"}:
            return END

        last_message = state["messages"][-1]
        pending_calls = getattr(last_message, "tool_calls", None) or []

        if not pending_calls:
            return END

        if _deadline_exceeded():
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

    return builder.compile()
