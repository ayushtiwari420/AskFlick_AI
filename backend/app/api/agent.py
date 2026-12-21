"""FastAPI router for AskFlick Agentic RAG execution."""

from __future__ import annotations

import logging
from typing import Literal
from uuid import UUID

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field, field_validator
from starlette.concurrency import run_in_threadpool

from app.agent.agent_runtime import run_agent_rag
from app.core.errors import ModelServiceError

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/agents", tags=["Agents"])


class AgentRunRequest(BaseModel):
    """Validated request body for non-streaming Agentic RAG execution."""

    query: str = Field(min_length=1, max_length=2000)
    document_id: UUID | None = None
    allowed_document_ids: list[UUID] | None = Field(default=None, max_length=50)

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


class AgentRunResponse(BaseModel):
    """Sanitized response payload for Agentic RAG execution."""

    agent_id: str
    agent_name: str
    query: str
    answer: str
    status: Literal["completed", "truncated", "limit_reached"]
    total_sources: int
    sources: list[AgentSourceMetadata]
    metrics: AgentExecutionMetrics


@router.post("/run", response_model=AgentRunResponse)
async def execute_agent(request: AgentRunRequest) -> AgentRunResponse:
    """Execute the AskFlick Agentic RAG workflow without blocking the event loop."""
    doc_id = str(request.document_id) if request.document_id else None
    allowed_ids = (
        [str(item) for item in request.allowed_document_ids]
        if request.allowed_document_ids is not None
        else None
    )

    try:
        result = await run_in_threadpool(
            run_agent_rag,
            request.query,
            document_id=doc_id,
            allowed_document_ids=allowed_ids,
        )
        return AgentRunResponse(**result)

    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))

    except ModelServiceError as exc:
        logger.warning("AGENT_API: Provider failure (%s)", exc.error_type)
        raise HTTPException(status_code=exc.status_code, detail=exc.message)

    except Exception:
        logger.exception("AGENT_API: Unexpected agent execution failure")
        raise HTTPException(
            status_code=500,
            detail="Failed to execute agent request.",
        )
