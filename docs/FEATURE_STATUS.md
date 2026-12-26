# AskFlick Feature Status (Phases 1–9)

Classifications:
- **Verified**: Implemented, integrated, and exercised via automated tests and/or live runtime checks.
- **Integrated**: Implemented and wired end-to-end across backend and frontend.
- **Implemented (Optional)**: Implemented in backend and configurable via `.env`, disabled by default to preserve safe baselines.
- **Compatibility**: Preserved legacy code paths kept for backward compatibility.
- **Planned**: Intentionally deferred to Phase 10+.

| Capability | Status | Notes / Entry Points |
|---|---|---|
| PDF ingestion & PyMuPDF extraction | Verified | `POST /documents/upload` -> `ingestion.py` |
| Recursive chunking | Verified | Default `CHUNKING_STRATEGY=recursive` (`text_splitter.py`) |
| Parent-child & semantic chunking | Verified (Optional) | Configurable via `CHUNKING_STRATEGY` (`text_splitter.py`, `test_advanced_rag.py`) |
| Embedding generation (Ollama / OpenAI-compatible) | Verified | `embedding_service.py`, `model_clients.py` |
| ChromaDB vector storage & scope filtering | Verified | `vector_store.py` |
| SQLite FTS5 lexical indexing & BM25 | Verified | `lexical_store.py`, `test_advanced_rag.py` |
| Index synchronization & idempotent backfill | Verified | `index_sync.py`, `test_advanced_rag.py` |
| Hybrid retrieval (RRF) | Verified | `retrieval_service.py` (`fuse_rankings`), selectable per-agent |
| Cross-encoder reranking | Verified (Optional) | `reranker.py`, enabled via `RERANKING_ENABLED=true` |
| Adaptive retrieval routing | Verified | `retrieval_router.py` (`auto` strategy) |
| Query rewriting / Multi-query / Decomposition / HyDE | Verified (Optional) | `query_transformer.py`, enabled via `.env` flags |
| Traditional RAG (`/chat/`, `/chat/stream`) | Compatibility | Preserved in `api/chat.py`, `llm_service.py` |
| LangGraph Agentic RAG execution | Verified | `agent_graph.py`, `agent_runtime.py` |
| Dynamic Tool Registry (`search_documents_tool`, math tools) | Verified | `tool_registry.py` |
| Custom Agent Factory & Persistent Registry | Verified | `agent_factory.py`, `agent_registry.py` |
| Agent Configuration Versioning | Verified | `agent_versions` table, `GET /agents/{id}/versions` |
| Agent Document & Tool Restrictions | Verified | Enforced server-side in `agent_factory.py` & `tool_registry.py` |
| Persistent Conversation Memory (SQLite Checkpoints) | Verified | `memory.py`, `conversation_store.py` |
| Transactional Cancellation & Rollback | Verified | `abort_transactional_turn`, `repair_checkpoint_state` |
| Context Engineering & Incremental Summarization | Verified | `context_manager.py`, `summarization.py` |
| SSE Streaming & Tool/Retrieval Events | Verified | `agent_streaming.py`, `streamState.js` |
| Citation Validation | Verified | `collect_validated_citations` (`agent_graph.py`) |
| Provider Health Checks & System Health Dashboard | Verified | `system_health.py`, `SystemHealth.jsx`, `Models.jsx` |
| Document Deletion (Frontend + Backend) | Integrated | `Documents.jsx` -> `DELETE /documents/{id}` |
| Top-K Propagation (ChatComposer -> Agent Tool) | Verified | `ChatComposer.jsx` -> `ChatContext.jsx` -> `AgentRunRequest.top_k` |
| Knowledge Base Multi-Collection Management | Planned | Marked Planned in `Sidebar.jsx` & `KnowledgeBases.jsx` |
| Multi-tenant Auth & MCP / Multi-Agent Orchestration | Planned | Deferred beyond Phase 9 |
