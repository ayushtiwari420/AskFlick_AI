"""FastAPI router for AskFlick Custom Agent Builder and Agentic RAG execution."""

from __future__ import annotations

import logging
from typing import Any, Literal
from uuid import UUID

from fastapi import APIRouter, HTTPException, Query, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field, field_validator
from starlette.concurrency import run_in_threadpool

from app.agent.agent_runtime import run_agent_rag
from app.agent.agent_streaming import stream_agent_rag
from app.agent.memory import commit_transactional_turn
from app.agent.tool_registry import list_available_tools
from app.core.errors import ModelServiceError
from app.services.agent_registry import (
    AgentConfigPayload,
    AgentUpdatePayload,
    archive_agent,
    create_agent,
    get_agent_by_id,
    get_approved_models,
    list_agent_versions,
    list_agents,
    update_agent,
)
from app.services.conversation_store import (
    generate_conversation_title,
    get_conversation_by_id,
)

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/agents", tags=["Agents"])


class AgentRunRequest(BaseModel):
    """Validated request body for non-streaming/streaming Agentic RAG execution."""

    query: str = Field(min_length=1, max_length=2000)
    agent_id: str | None = Field(default=None, max_length=100)
    document_id: UUID | None = None
    allowed_document_ids: list[UUID] | None = Field(default=None, max_length=50)
    conversation_id: UUID | None = None
    top_k: int | None = Field(default=None, ge=1, le=10)

    @field_validator("query")
    @classmethod
    def _validate_non_blank_query(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Query cannot be empty.")
        return cleaned


class AgentSourceMetadata(BaseModel):
    """Trusted source metadata returned from validated retrieval tool calls."""

    source_id: int
    document_id: str
    filename: str | None = None
    page_number: int | None = None
    chunk_id: int | str
    similarity: float | None = None
    cited: bool


class AgentExecutionMetrics(BaseModel):
    """Execution telemetry for a single agent run."""

    llm_calls: int
    tool_calls: int
    latency_ms: float
    estimated_input_tokens: int | None = None
    estimated_original_context_tokens: int | None = None
    retained_message_count: int | None = None
    excluded_message_count: int | None = None
    summary_updated: bool | None = None
    summary_token_count: int | None = None
    summarization_calls: int | None = None
    context_compression_ratio: float | None = None
    token_counting_method: str | None = None
    provider_token_usage: dict[str, int] | None = None
    retrieval_metrics: dict[str, Any] | None = None


class AgentRunResponse(BaseModel):
    """Sanitized response payload for Agentic RAG execution."""

    agent_id: str
    agent_name: str
    agent_version: int = 1
    conversation_id: str | None = None
    query: str
    answer: str
    status: Literal["completed", "truncated", "limit_reached"]
    total_sources: int
    sources: list[AgentSourceMetadata]
    metrics: AgentExecutionMetrics


class AgentResponse(BaseModel):
    """Public representation of a persisted agent configuration (never contains API keys)."""

    agent_id: str
    name: str
    description: str
    system_instructions: str
    model_name: str
    temperature: float
    allowed_tools: list[str]
    document_scope_mode: Literal["all", "selected", "none"]
    allowed_document_ids: list[str]
    memory_enabled: bool
    max_iterations: int
    max_tool_calls: int
    retrieval_strategy: Literal["auto", "dense", "lexical", "hybrid"]
    retrieval_top_k: int
    current_version: int
    status: Literal["active", "archived"]
    is_default: bool
    config_hash: str
    created_at: str
    updated_at: str


class AgentListResponse(BaseModel):
    total_agents: int
    agents: list[AgentResponse]


class AgentVersionResponse(BaseModel):
    agent_id: str
    version: int
    config_snapshot: dict[str, Any]
    change_note: str | None = None
    created_at: str


class AgentVersionsListResponse(BaseModel):
    agent_id: str
    total_versions: int
    versions: list[AgentVersionResponse]


# ---------------------------------------------------------------------------
# Discovery & CRUD endpoints (static paths registered before /{agent_id})
# ---------------------------------------------------------------------------


@router.get("/models")
async def list_approved_models_endpoint() -> dict[str, Any]:
    """List server-approved models available for custom agents."""
    models = get_approved_models()
    return {"total_models": len(models), "models": models}


@router.get("/tools")
async def list_available_tools_endpoint() -> dict[str, Any]:
    """List safe metadata for all server-registered tools."""
    tools = list_available_tools()
    return {"total_tools": len(tools), "tools": tools}


@router.post("", status_code=201, response_model=AgentResponse)
@router.post("/", status_code=201, response_model=AgentResponse, include_in_schema=False)
async def create_agent_endpoint(payload: AgentConfigPayload) -> AgentResponse:
    """Create and persist a new custom agent."""
    try:
        record = await run_in_threadpool(create_agent, payload)
        return AgentResponse(**record)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))
    except Exception:
        logger.exception("AGENT_API: Failed to create custom agent")
        raise HTTPException(status_code=500, detail="Failed to create agent.")


@router.get("", response_model=AgentListResponse)
@router.get("/", response_model=AgentListResponse, include_in_schema=False)
async def list_agents_endpoint(
    include_archived: bool = Query(default=False),
) -> AgentListResponse:
    """List persisted agents (default AskFlick agent plus custom agents)."""
    try:
        records = await run_in_threadpool(list_agents, include_archived=include_archived)
        return AgentListResponse(
            total_agents=len(records),
            agents=[AgentResponse(**r) for r in records],
        )
    except Exception:
        logger.exception("AGENT_API: Failed to list agents")
        raise HTTPException(status_code=500, detail="Failed to list agents.")


# ---------------------------------------------------------------------------
# Shared run / stream execution helpers
# ---------------------------------------------------------------------------


async def _execute_agent_run(
    request: AgentRunRequest,
    *,
    path_agent_id: str | None = None,
) -> AgentRunResponse:
    target_agent_id = path_agent_id or request.agent_id
    doc_id = str(request.document_id) if request.document_id else None
    allowed_ids = (
        [str(item) for item in request.allowed_document_ids]
        if request.allowed_document_ids is not None
        else None
    )
    conv_id = str(request.conversation_id) if request.conversation_id else None

    conversation = None
    if conv_id is not None:
        try:
            conversation = await run_in_threadpool(get_conversation_by_id, conv_id)
        except Exception:
            logger.exception("AGENT_API: Conversation lookup failed: %s", conv_id)
            raise HTTPException(status_code=500, detail="Failed to verify conversation.")
        if not conversation:
            raise HTTPException(status_code=404, detail="Conversation not found.")

    try:
        result = await run_in_threadpool(
            run_agent_rag,
            request.query,
            agent_id=target_agent_id,
            document_id=doc_id,
            allowed_document_ids=allowed_ids,
            conversation_id=conv_id,
            top_k=request.top_k,
            auto_commit=False,
        )

        if conv_id is not None:
            auto_title = (
                generate_conversation_title(request.query)
                if conversation and conversation.get("title") == "New Chat"
                else None
            )
            await run_in_threadpool(
                lambda: commit_transactional_turn(
                    run_id=result["run_id"],
                    conversation_id=conv_id,
                    candidate_checkpoint_id=result.get("candidate_checkpoint_id"),
                    user_content=request.query,
                    assistant_content=result["answer"],
                    sources=result["sources"],
                    auto_title=auto_title,
                    agent_id=result.get("agent_id"),
                    agent_version=result.get("agent_version"),
                )
            )

        return AgentRunResponse(**result)

    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc))

    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))

    except ModelServiceError as exc:
        logger.warning("AGENT_API: Provider failure (%s)", exc.error_type)
        raise HTTPException(status_code=exc.status_code, detail=exc.message)

    except Exception:
        logger.exception("AGENT_API: Unexpected agent execution failure")
        raise HTTPException(status_code=500, detail="Failed to execute agent request.")


async def _execute_agent_stream(
    request: AgentRunRequest,
    raw_request: Request,
    *,
    path_agent_id: str | None = None,
) -> StreamingResponse:
    target_agent_id = path_agent_id or request.agent_id
    doc_id = str(request.document_id) if request.document_id else None
    allowed_ids = (
        [str(item) for item in request.allowed_document_ids]
        if request.allowed_document_ids is not None
        else None
    )
    if doc_id is not None and allowed_ids is not None and doc_id not in set(allowed_ids):
        raise HTTPException(
            status_code=422,
            detail="Requested document_id is outside the allowed scope.",
        )

    conv_id = str(request.conversation_id) if request.conversation_id else None
    conversation = None
    if conv_id is not None:
        try:
            conversation = await run_in_threadpool(get_conversation_by_id, conv_id)
        except Exception:
            logger.exception("AGENT_STREAM_API: Conversation lookup failed: %s", conv_id)
            raise HTTPException(status_code=500, detail="Failed to verify conversation.")
        if not conversation:
            raise HTTPException(status_code=404, detail="Conversation not found.")

    auto_title = (
        generate_conversation_title(request.query)
        if conversation and conversation.get("title") == "New Chat"
        else None
    )

    try:
        event_stream = stream_agent_rag(
            request.query,
            agent_id=target_agent_id,
            document_id=doc_id,
            allowed_document_ids=allowed_ids,
            conversation_id=conv_id,
            top_k=request.top_k,
            is_disconnected=raw_request.is_disconnected,
            auto_title=auto_title,
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))

    return StreamingResponse(
        event_stream,
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
            "Connection": "keep-alive",
        },
    )


@router.post("/run", response_model=AgentRunResponse)
async def execute_agent(request: AgentRunRequest) -> AgentRunResponse:
    """Execute the default or selected AskFlick Agentic RAG workflow."""
    return await _execute_agent_run(request)


@router.post("/stream")
async def execute_agent_stream(
    request: AgentRunRequest,
    raw_request: Request,
) -> StreamingResponse:
    """Execute the default or selected AskFlick Agentic RAG workflow with SSE streaming."""
    return await _execute_agent_stream(request, raw_request)


# ---------------------------------------------------------------------------
# Per-agent endpoints
# ---------------------------------------------------------------------------


@router.get("/{agent_id}", response_model=AgentResponse)
async def get_agent_endpoint(agent_id: str) -> AgentResponse:
    """Retrieve a single agent configuration."""
    record = await run_in_threadpool(get_agent_by_id, agent_id)
    if not record:
        raise HTTPException(status_code=404, detail="Agent not found.")
    return AgentResponse(**record)


@router.patch("/{agent_id}", response_model=AgentResponse)
async def update_agent_endpoint(
    agent_id: str,
    payload: AgentUpdatePayload,
) -> AgentResponse:
    """Update an agent configuration and create a new immutable version."""
    try:
        record = await run_in_threadpool(update_agent, agent_id, payload)
        return AgentResponse(**record)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))
    except Exception:
        logger.exception("AGENT_API: Failed to update agent %s", agent_id)
        raise HTTPException(status_code=500, detail="Failed to update agent.")


@router.post("/{agent_id}/archive", response_model=AgentResponse)
@router.delete("/{agent_id}", response_model=AgentResponse)
async def archive_agent_endpoint(agent_id: str) -> AgentResponse:
    """Archive a custom agent without deleting its conversation history."""
    try:
        record = await run_in_threadpool(archive_agent, agent_id)
        return AgentResponse(**record)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))
    except Exception:
        logger.exception("AGENT_API: Failed to archive agent %s", agent_id)
        raise HTTPException(status_code=500, detail="Failed to archive agent.")


@router.get("/{agent_id}/versions", response_model=AgentVersionsListResponse)
async def list_agent_versions_endpoint(agent_id: str) -> AgentVersionsListResponse:
    """List immutable configuration revisions for an agent."""
    try:
        versions = await run_in_threadpool(list_agent_versions, agent_id)
        return AgentVersionsListResponse(
            agent_id=agent_id,
            total_versions=len(versions),
            versions=[AgentVersionResponse(**v) for v in versions],
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except Exception:
        logger.exception("AGENT_API: Failed to list versions for %s", agent_id)
        raise HTTPException(status_code=500, detail="Failed to list agent versions.")


@router.post("/{agent_id}/run", response_model=AgentRunResponse)
async def run_selected_agent_endpoint(
    agent_id: str,
    request: AgentRunRequest,
) -> AgentRunResponse:
    """Run a specific agent by ID."""
    return await _execute_agent_run(request, path_agent_id=agent_id)


@router.post("/{agent_id}/stream")
async def stream_selected_agent_endpoint(
    agent_id: str,
    request: AgentRunRequest,
    raw_request: Request,
) -> StreamingResponse:
    """Stream a specific agent by ID via Server-Sent Events."""
    return await _execute_agent_stream(request, raw_request, path_agent_id=agent_id)
