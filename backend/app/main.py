from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.agent.memory import (
    close_checkpoint_service,
    init_checkpoint_service,
    recover_interrupted_executions,
)
from app.api.agent import router as agent_router
from app.api.chat import router as chat_router
from app.api.conversations import router as conversations_router
from app.api.documents import router as documents_router
from app.api.search import router as search_router
from app.api.system import router as system_router
from app.core.config import settings
from app.core.model_clients import close_model_clients, init_model_clients
from app.services.agent_registry import initialize_agent_registry
from app.services.conversation_store import initialize_conversation_tables
from app.services.document_registry import initialize_registry
from app.services.lexical_store import initialize_lexical_index


@asynccontextmanager
async def lifespan(_app: FastAPI):
    initialize_registry()
    initialize_lexical_index()
    initialize_agent_registry(settings)
    initialize_conversation_tables()
    init_checkpoint_service(settings)
    recover_interrupted_executions()
    init_model_clients(settings)
    try:
        yield
    finally:
        await close_model_clients()
        close_checkpoint_service()


app = FastAPI(
    title="RAG Agent Builder",
    description="Build organization-specific RAG agents",
    version="0.1.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.CORS_ORIGINS,
    allow_credentials=False,
    allow_methods=["GET", "POST", "PATCH", "DELETE", "OPTIONS"],
    allow_headers=["*"],
)

app.include_router(documents_router)
app.include_router(search_router)
app.include_router(chat_router)
app.include_router(conversations_router)
app.include_router(system_router)
app.include_router(agent_router)


@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "application": "RAG Agent Builder",
        "environment": settings.APP_ENV,
    }


@app.get("/")
def open():
    return {
        "status": "open",
        "application": "RAG Agent Builder",
    }
