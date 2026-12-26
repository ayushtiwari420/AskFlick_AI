from uuid import UUID
import logging

from fastapi import APIRouter, Body, HTTPException, Query
from pydantic import BaseModel, Field

from app.agent.memory import delete_conversation_checkpoints
from app.services.conversation_store import (
    create_conversation,
    delete_conversation,
    get_conversation_by_id,
    get_messages_for_conversation,
    list_conversations,
    update_conversation_title,
)

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/conversations", tags=["Conversations"])


class CreateConversationRequest(BaseModel):
    title: str = Field(default="New Chat", max_length=200)
    agent_id: str | None = Field(default=None, max_length=100)


class UpdateConversationRequest(BaseModel):
    title: str = Field(min_length=1, max_length=200)


class ConversationResponse(BaseModel):
    id: str
    title: str
    agent_id: str = "askflick_rag"
    agent_version: int = 1
    created_at: str
    updated_at: str


class ConversationListResponse(BaseModel):
    total_conversations: int
    conversations: list[ConversationResponse]


class MessageResponse(BaseModel):
    id: str
    conversation_id: str
    role: str
    content: str
    sources: list[dict] | dict | None = None
    created_at: str


class ConversationMessagesResponse(BaseModel):
    conversation_id: str
    total_messages: int
    messages: list[MessageResponse]


class DeleteConversationResponse(BaseModel):
    message: str
    conversation_id: str
    status: str


@router.post("/", status_code=201, response_model=ConversationResponse)
def create_conversation_endpoint(
    request: CreateConversationRequest | None = Body(default=None),
):
    title = request.title if request else "New Chat"
    agent_id = (request.agent_id or "askflick_rag").strip() if request else "askflick_rag"
    agent_version = 1
    config_hash = None
    try:
        from app.services.agent_registry import get_agent_by_id

        agent = get_agent_by_id(agent_id)
        if request and request.agent_id and not agent:
            raise HTTPException(status_code=404, detail="Agent not found.")
        if agent:
            agent_version = int(agent["current_version"])
            config_hash = agent.get("config_hash")
        return create_conversation(
            title=title,
            agent_id=agent_id,
            agent_version=agent_version,
            config_hash=config_hash,
        )
    except HTTPException:
        raise
    except Exception:
        logger.exception("Failed to create conversation")
        raise HTTPException(
            status_code=500,
            detail="Failed to create conversation.",
        )


@router.get("/", response_model=ConversationListResponse)
def list_conversations_endpoint(
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
):
    try:
        conversations = list_conversations(limit=limit, offset=offset)
        return {
            "total_conversations": len(conversations),
            "conversations": conversations,
        }
    except Exception:
        logger.exception("Failed to list conversations")
        raise HTTPException(
            status_code=500,
            detail="Failed to list conversations.",
        )


@router.get("/{conversation_id}", response_model=ConversationResponse)
def get_conversation_endpoint(conversation_id: UUID):
    try:
        conversation = get_conversation_by_id(str(conversation_id))
    except Exception:
        logger.exception("Failed to retrieve conversation %s", conversation_id)
        raise HTTPException(
            status_code=500,
            detail="Failed to retrieve conversation.",
        )

    if not conversation:
        raise HTTPException(
            status_code=404,
            detail="Conversation not found.",
        )

    return conversation


@router.get(
    "/{conversation_id}/messages",
    response_model=ConversationMessagesResponse,
)
def get_conversation_messages_endpoint(conversation_id: UUID):
    conv_id = str(conversation_id)

    try:
        conversation = get_conversation_by_id(conv_id)
    except Exception:
        logger.exception("Failed to look up conversation %s", conv_id)
        raise HTTPException(
            status_code=500,
            detail="Failed to retrieve conversation messages.",
        )

    if not conversation:
        raise HTTPException(
            status_code=404,
            detail="Conversation not found.",
        )

    try:
        messages = get_messages_for_conversation(conv_id)
        return {
            "conversation_id": conv_id,
            "total_messages": len(messages),
            "messages": messages,
        }
    except Exception:
        logger.exception("Failed to retrieve messages for %s", conv_id)
        raise HTTPException(
            status_code=500,
            detail="Failed to retrieve conversation messages.",
        )


@router.patch("/{conversation_id}", response_model=ConversationResponse)
def update_conversation_endpoint(
    conversation_id: UUID,
    request: UpdateConversationRequest,
):
    clean_title = request.title.strip()
    if not clean_title:
        raise HTTPException(
            status_code=422,
            detail="Conversation title cannot be empty.",
        )

    conv_id = str(conversation_id)
    try:
        updated = update_conversation_title(conv_id, clean_title)
    except ValueError as err:
        raise HTTPException(status_code=422, detail=str(err))
    except Exception:
        logger.exception("Failed to update conversation %s", conv_id)
        raise HTTPException(
            status_code=500,
            detail="Failed to update conversation.",
        )

    if not updated:
        raise HTTPException(
            status_code=404,
            detail="Conversation not found.",
        )

    conversation = get_conversation_by_id(conv_id)
    if not conversation:
        raise HTTPException(
            status_code=404,
            detail="Conversation not found.",
        )

    return conversation


@router.delete("/{conversation_id}", response_model=DeleteConversationResponse)
def delete_conversation_endpoint(conversation_id: UUID):
    conv_id = str(conversation_id)
    try:
        deleted = delete_conversation(conv_id)
    except Exception:
        logger.exception("Failed to delete conversation %s", conv_id)
        raise HTTPException(
            status_code=500,
            detail="Failed to delete conversation.",
        )

    if not deleted:
        raise HTTPException(
            status_code=404,
            detail="Conversation not found.",
        )

    try:
        delete_conversation_checkpoints(conv_id)
    except Exception:
        logger.warning(
            "Failed to delete LangGraph checkpoints for conversation %s",
            conv_id,
            exc_info=True,
        )

    return {
        "message": "Conversation deleted successfully.",
        "conversation_id": conv_id,
        "status": "deleted",
    }
