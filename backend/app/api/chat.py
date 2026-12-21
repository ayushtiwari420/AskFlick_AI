
import asyncio
import json
import logging
import time
from uuid import UUID

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool

from app.core.errors import ModelServiceError
from app.services.conversation_store import (
    get_conversation_by_id,
    save_conversation_turn,
)
from app.services.llm_service import async_stream_answer, generate_answer
from app.services.vector_store import search_documents

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/chat", tags=["Chat"])

EMPTY_RETRIEVAL_ANSWER = (
    "I couldn't find relevant information in the uploaded documents."
)

class ChatRequest(BaseModel):
    query: str = Field(min_length=1, max_length=2000)
    top_k: int = Field(default=3, ge=1, le=10)
    document_id: UUID | None = None
    conversation_id: UUID | None = None


def _sse_event(event: str, data: dict) -> str:
    """Format a Server-Sent Event."""
    return (
        f"event: {event}\n"
        f"data: {json.dumps(data, ensure_ascii=False)}\n\n"
    )
    
    

def _generate_conversation_title(
    query: str,
    max_length: int = 60,
) -> str:
    """Create a concise deterministic title from the first user query."""
    collapsed = " ".join(query.split())

    if len(collapsed) <= max_length:
        return collapsed

    truncated = collapsed[: max_length - 3].rstrip()

    if " " in truncated:
        truncated = truncated.rsplit(" ", 1)[0]

    return f"{truncated}..."

@router.post("/")
def chat_with_documents(request: ChatRequest):

    request_start = time.perf_counter()

    def log_elapsed(stage: str, start: float):
        elapsed = time.perf_counter() - start
        logger.info("CHAT: %s completed in %.2f seconds", stage, elapsed)

    logger.info("CHAT: Request started")

    clean_query = request.query.strip()

    if not clean_query:
        raise HTTPException(
            status_code=422,
            detail="Query cannot be empty.",
        )

    conv_id = (
        str(request.conversation_id)
        if request.conversation_id
        else None
    )

    conversation = None

    # 1. Validate conversation
    if conv_id is not None:
        stage_start = time.perf_counter()

        try:
            conversation = get_conversation_by_id(conv_id)

        except Exception:
            logger.exception(
                "CHAT: Conversation lookup failed: %s",
                conv_id,
            )
            raise HTTPException(
                status_code=500,
                detail="Failed to verify conversation.",
            )

        log_elapsed("Conversation validation", stage_start)

        if not conversation:
            raise HTTPException(
                status_code=404,
                detail="Conversation not found.",
            )

    # 2. Retrieve document chunks
    retrieval_start = time.perf_counter()

    try:
        retrieved_chunks = search_documents(
            query=clean_query,
            document_id=(
                str(request.document_id)
                if request.document_id
                else None
            ),
            top_k=request.top_k,
        )

    except ValueError as e:
        raise HTTPException(
            status_code=400,
            detail=str(e),
        )

    except Exception:
        logger.exception("CHAT: Document retrieval failed")
        raise HTTPException(
            status_code=500,
            detail="Document retrieval failed.",
        )

    log_elapsed("Document retrieval", retrieval_start)

    logger.info(
        "CHAT: Retrieved %d chunks",
        len(retrieved_chunks),
    )

    # 3. Generate grounded answer
    if not retrieved_chunks:

        logger.info("CHAT: No relevant document chunks found")

        answer = EMPTY_RETRIEVAL_ANSWER
        sources = []

    else:

        context_start = time.perf_counter()

        context_parts = []
        sources = []

        for index, chunk in enumerate(
            retrieved_chunks,
            start=1,
        ):

            context_parts.append(
                f"""
                [Source {index}]
                Filename: {chunk['source']}
                Page: {chunk['page_number']}
                Content:
                {chunk['text']}
                """
            )

            sources.append({
                "source_id": index,
                "filename": chunk["source"],
                "page_number": chunk["page_number"],
                "chunk_id": chunk["chunk_id"],
                "similarity": chunk["similarity"],
            })

        context = "\n\n".join(context_parts)

        log_elapsed("Context preparation", context_start)

        # 4. Call Ollama through the LLM service
        llm_start = time.perf_counter()

        logger.info("CHAT: Sending request to LLM")

        try:
            answer = generate_answer(
                question=clean_query,
                context=context,
            )

            if not answer or not answer.strip():
                raise RuntimeError("LLM returned an empty answer.")

        except ModelServiceError as exc:
            logger.warning("CHAT: LLM answer generation failed (%s)", exc.error_type)
            log_elapsed("LLM generation (failed)", llm_start)
            raise HTTPException(
                status_code=exc.status_code,
                detail=exc.message,
            )

        except Exception:
            logger.exception("CHAT: LLM answer generation failed")

            log_elapsed("LLM generation (failed)", llm_start)

            raise HTTPException(
                status_code=502,
                detail="Failed to generate an answer using the LLM.",
            )

        log_elapsed("LLM generation", llm_start)

    # 5. Preserve original stateless behavior
    if conv_id is None:

        logger.info(
            "CHAT: Total request time %.2f seconds",
            time.perf_counter() - request_start,
        )

        return {
            "query": request.query,
            "answer": answer,
            "total_sources": len(sources),
            "sources": sources,
        }

    # 6. Persist conversation turn atomically
    persistence_start = time.perf_counter()

    try:
        auto_title = (
            _generate_conversation_title(clean_query)
            if conversation["title"] == "New Chat"
            else None
        )
        turn = save_conversation_turn(
            conversation_id=conv_id,
            user_content=clean_query,
            assistant_content=answer,
            sources=sources,
            auto_title=auto_title,
        )
        user_message = turn["user_message"]
        assistant_message = turn["assistant_message"]

    except Exception:
        logger.exception(
            "CHAT: Failed to persist conversation messages: %s",
            conv_id,
        )

        raise HTTPException(
            status_code=500,
            detail="Failed to persist conversation messages.",
        )

    log_elapsed("Conversation persistence", persistence_start)

    logger.info(
        "CHAT: Total request time %.2f seconds",
        time.perf_counter() - request_start,
    )

    return {
        "conversation_id": conv_id,
        "query": request.query,
        "answer": answer,
        "total_sources": len(sources),
        "sources": sources,
        "user_message": user_message,
        "assistant_message": assistant_message,
    }
    
    

@router.post("/stream")
async def chat_with_documents_stream(
    request: ChatRequest,
    raw_request: Request,
):
    clean_query = request.query.strip()

    if not clean_query:
        raise HTTPException(
            status_code=422,
            detail="Query cannot be empty.",
        )

    conv_id = (
        str(request.conversation_id)
        if request.conversation_id
        else None
    )

    conversation = None

    # Validate conversation before starting the stream.
    if conv_id is not None:
        try:
            conversation = await run_in_threadpool(
                get_conversation_by_id,
                conv_id,
            )
        except Exception:
            logger.exception("Streaming conversation lookup failed")
            raise HTTPException(
                status_code=500,
                detail="Failed to verify conversation.",
            )

        if not conversation:
            raise HTTPException(
                status_code=404,
                detail="Conversation not found.",
            )

    async def event_stream():
        llm_stream = None

        try:
            if await raw_request.is_disconnected():
                raise asyncio.CancelledError()

            # 1. Searching
            yield _sse_event(
                "status",
                {
                    "stage": "searching",
                    "message": "Searching your knowledge base...",
                },
            )

            retrieved_chunks = await run_in_threadpool(
                search_documents,
                clean_query,
                str(request.document_id) if request.document_id else None,
                request.top_k,
            )

            if await raw_request.is_disconnected():
                raise asyncio.CancelledError()

            logger.info(
                "STREAM CHAT: Retrieved %d chunks",
                len(retrieved_chunks),
            )

            # 2. Prepare context and sources
            yield _sse_event(
                "status",
                {
                    "stage": "preparing",
                    "message": "Preparing your answer...",
                },
            )

            sources = []
            context_parts = []

            for index, chunk in enumerate(
                retrieved_chunks,
                start=1,
            ):
                context_parts.append(
                    f"""
[Source {index}]
Filename: {chunk['source']}
Page: {chunk['page_number']}
Content:
{chunk['text']}
"""
                )

                sources.append({
                    "source_id": index,
                    "filename": chunk["source"],
                    "page_number": chunk["page_number"],
                    "chunk_id": chunk["chunk_id"],
                    "similarity": chunk["similarity"],
                })

            context = "\n\n".join(context_parts)

            # Send source metadata before generating the answer.
            yield _sse_event(
                "sources",
                {
                    "total_sources": len(sources),
                    "sources": sources,
                },
            )

            if await raw_request.is_disconnected():
                raise asyncio.CancelledError()

            # 3. Generate answer
            if not retrieved_chunks:
                answer = EMPTY_RETRIEVAL_ANSWER

                yield _sse_event(
                    "status",
                    {
                        "stage": "generating",
                        "message": "Preparing a response...",
                    },
                )

                yield _sse_event(
                    "token",
                    {"content": answer},
                )

            else:
                yield _sse_event(
                    "status",
                    {
                        "stage": "generating",
                        "message": "Generating your answer...",
                    },
                )

                answer_parts = []
                llm_stream = async_stream_answer(
                    question=clean_query,
                    context=context,
                )

                try:
                    async for token in llm_stream:
                        if await raw_request.is_disconnected():
                            raise asyncio.CancelledError()

                        answer_parts.append(token)
                        yield _sse_event(
                            "token",
                            {"content": token},
                        )
                finally:
                    if llm_stream is not None:
                        await llm_stream.aclose()
                        llm_stream = None

                answer = "".join(answer_parts).strip()

                if not answer:
                    raise RuntimeError(
                        "LLM returned an empty response."
                    )

            if await raw_request.is_disconnected():
                raise asyncio.CancelledError()

            # 4. Persist only after successful generation.
            user_message = None
            assistant_message = None

            if conv_id is not None:
                yield _sse_event(
                    "status",
                    {
                        "stage": "saving",
                        "message": "Saving your conversation...",
                    },
                )

                auto_title = (
                    _generate_conversation_title(clean_query)
                    if conversation["title"] == "New Chat"
                    else None
                )
                turn = await run_in_threadpool(
                    save_conversation_turn,
                    conv_id,
                    clean_query,
                    answer,
                    sources,
                    auto_title,
                )
                user_message = turn["user_message"]
                assistant_message = turn["assistant_message"]

            # 5. Completed
            yield _sse_event(
                "done",
                {
                    "conversation_id": conv_id,
                    "query": clean_query,
                    "answer": answer,
                    "total_sources": len(sources),
                    "sources": sources,
                    "user_message": user_message,
                    "assistant_message": assistant_message,
                },
            )

        except asyncio.CancelledError:
            logger.info("STREAM CHAT: Stream cancelled or client disconnected")
            raise

        except ModelServiceError as exc:
            logger.warning("STREAM CHAT: Model error (%s)", exc.error_type)
            yield _sse_event(
                "error",
                {"message": exc.message},
            )

        except Exception:
            logger.exception("STREAM CHAT: Request failed")

            yield _sse_event(
                "error",
                {
                    "message": (
                        "Unable to complete your request. "
                        "Please try again."
                    )
                },
            )

        finally:
            if llm_stream is not None:
                await llm_stream.aclose()

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
            "Connection": "keep-alive",
        },
    )
