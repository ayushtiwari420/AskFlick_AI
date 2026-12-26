# AskFlick Developer Learning Guide

This guide provides a structured reading order to understand the codebase, Python/FastAPI patterns, SQLite/ChromaDB persistence, LangGraph orchestration, Advanced RAG, and SSE streaming.

## Recommended Reading Order

1. **Configuration & Errors (`backend/app/core/config.py`, `errors.py`, `model_clients.py`)**
   - Learn how `pydantic_settings.BaseSettings` validates environment variables and invariants.
   - See how `errors.py` translates upstream HTTP/network errors into sanitized `ModelServiceError` types.
2. **Storage & SQLite (`backend/app/services/document_registry.py`, `conversation_store.py`, `agent_registry.py`)**
   - Study SQLite WAL mode, `PRAGMA foreign_keys = ON`, non-destructive `ALTER TABLE` migrations, and atomic transactions.
3. **Ingestion & Advanced RAG (`ingestion.py`, `text_splitter.py`, `vector_store.py`, `lexical_store.py`, `retrieval_service.py`)**
   - Understand recursive vs. parent-child vs. semantic chunking, ChromaDB cosine similarity, SQLite FTS5 BM25 search, and Reciprocal Rank Fusion (RRF).
4. **LangGraph Agentic Orchestration (`agent_state.py`, `tool_registry.py`, `agent_factory.py`, `agent_graph.py`)**
   - Learn how `StateGraph` loops between `call_model` and `ToolNode`, how `ToolRegistry` enforces document scope and tool allowlists, and how `context_manager.py` + `summarization.py` keep prompts within token budgets.
5. **Concurrency, Streaming & Transactional Memory (`memory.py`, `agent_runtime.py`, `agent_streaming.py`)**
   - Study per-thread locks (`get_thread_lock`), bounded `queue.Queue` bridging sync LangGraph execution to async FastAPI `StreamingResponse`, and transactional rollback (`begin_transactional_turn` / `commit_transactional_turn` / `abort_transactional_turn`).
6. **Frontend Architecture (`frontend/src/context/ChatContext.jsx`, `utils/streamState.js`, `pages/*.jsx`)**
   - See how `AbortController` + `consumeSseStream` handle SSE frames safely across conversation switches and user cancellation.
