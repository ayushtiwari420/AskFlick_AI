from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from app.api.documents import router as documents_router
from app.api.search import router as search_router
from app.api.chat import router as chat_router
from app.api.conversations import router as conversations_router
from app.services.document_registry import initialize_registry
from app.services.conversation_store import initialize_conversation_tables
from app.api.system import router as system_router

initialize_registry()
initialize_conversation_tables()

app = FastAPI(
    title="RAG Agent Builder",
    description="Build organization-specific RAG agents",
    version="0.1.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
    ],
    allow_credentials=False,
    allow_methods=["GET", "POST", "PATCH", "DELETE", "OPTIONS"],
    allow_headers=["*"],
)

app.include_router(documents_router)
app.include_router(search_router)
app.include_router(chat_router)
app.include_router(conversations_router)



@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "application": "RAG Agent Builder"
    }
    
@app.get("/")
def open():
    return {
        "status": "open",
        "application": "RAG Agent Builder"
    }