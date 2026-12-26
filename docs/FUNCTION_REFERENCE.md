# AskFlick Function & Class Reference

This reference documents the key production functions and classes across the backend.

## Core & Configuration

### `Settings` (`backend/app/core/config.py`)
- **Purpose**: Centralized Pydantic `BaseSettings` configuration for storage paths, CORS, LLM/embedding providers, agent budgets, context engineering, and retrieval strategies.
- **Validation**: Validates HTTP URLs, provider keys (requiring keys for non-Ollama providers), token budget invariants (`AGENT_RESERVED_OUTPUT_TOKENS < AGENT_CONTEXT_WINDOW_TOKENS`), and chunking invariants (`CHILD_CHUNK_SIZE < PARENT_CHUNK_SIZE`).
- **Tests**: `test_provider_architecture.py`, `test_advanced_rag.py`, `test_context_management.py`.

### `translate_provider_error(exc, operation)` (`backend/app/core/errors.py`)
- **Signature**: `(exc: Exception, operation: str = "inference") -> ModelServiceError`
- **Purpose**: Maps OpenRouter SDK, `httpx`, and OpenAI SDK exceptions into sanitized `ModelServiceError` subclasses (`ModelTimeoutError` 504, `ModelRateLimitError` 429, `ModelConnectionError` 503, `ModelAuthenticationError` 502, `ModelNotFoundError` 502, `ModelResponseError` 502) without leaking API keys or payloads.
- **Callers**: `agent_graph.py`, `agent_runtime.py`, `agent_streaming.py`.
- **Tests**: `test_provider_architecture.py`, `test_agent_rag_integration.py`.

### `create_agent_chat_model(cfg, *, model_name_override, temperature)` (`backend/app/core/model_clients.py`)
- **Purpose**: Instantiates `ChatOpenRouter` with `request_timeout` converted from seconds to milliseconds and SDK-level `RetryConfig(strategy="none")` to prevent multi-minute backoff hangs.
- **Callers**: `get_agent_chat_model()`, `AgentFactory.build_runtime_spec()`.
- **Tests**: `test_agent_rag_integration.py`.

## Agent Orchestration

### `AgentFactory.build_runtime_spec(...)` (`backend/app/agent/agent_factory.py`)
- **Signature**: `(*, agent_id, document_id, allowed_document_ids, top_k, max_iterations, max_tool_calls, cfg, llm, search_fn, cancel_event, execution_deadline) -> AgentRuntimeSpec`
- **Purpose**: Loads a persisted agent from `agent_registry`, rejects archived agents or unapproved models, computes narrowed document scope (`resolve_effective_document_scope`), clamps budgets to server limits, builds `ToolRegistry`, and appends `IMMUTABLE_SECURITY_DIRECTIVE` to the system prompt.
- **Callers**: `prepare_agent_execution()`.
- **Tests**: `test_custom_agents.py`, `test_integration_audit.py`.

### `prepare_agent_execution(...)` & `run_agent_rag(...)` (`backend/app/agent/agent_runtime.py`)
- **Purpose**: Validates query length (≤ 2000 chars), resolves thread IDs and `SqliteSaver`, compiles the LangGraph `StateGraph`, acquires per-thread locks, repairs interrupted checkpoints (`repair_checkpoint_state`), executes the graph, validates citations, and commits transactional turns.
- **Callers**: `api/agent.py` (`/agents/run`, `/agents/{id}/run`), `agent_streaming.py`.
- **Tests**: `test_agent_rag_integration.py`, `test_agent_memory.py`, `test_custom_agents.py`.

### `stream_agent_rag(...)` (`backend/app/agent/agent_streaming.py`)
- **Purpose**: Runs `graph.stream(stream_mode=["updates", "custom"])` in a tracked worker thread, bridges events over a bounded `queue.Queue` to an async SSE generator with heartbeats, detects client disconnects, sets `cancel_event`, and rolls back uncommitted turns on cancellation or persistence failure.
- **Callers**: `api/agent.py` (`/agents/stream`, `/agents/{id}/stream`).
- **Tests**: `test_agent_streaming.py`, `test_transactional_memory.py`.

### `build_agent_graph(...)` (`backend/app/agent/agent_graph.py`)
- **Purpose**: Compiles the LangGraph `StateGraph` (`call_model` -> conditional `tools` -> `record_tools` -> `call_model` or `END`), enforcing `max_iterations`, `max_tool_calls`, `execution_deadline`, `cancel_event`, context optimization, and incremental summarization.
- **Tests**: `test_agent_rag_integration.py`, `test_context_management.py`.

### `ToolRegistry` & `execute_document_search(...)` (`backend/app/agent/tool_registry.py`)
- **Purpose**: Server-controlled tool allowlist (`search_documents_tool`, `add`, `subtract`, `multiply`, `divide`). Enforces document scope (`allowed_document_ids`, blocking empty `[]` scope), bounds `top_k` and chunk character budgets, and wraps chunk text in `<document_chunk>` untrusted-data tags.
- **Tests**: `test_agent_rag_integration.py`, `test_custom_agents.py`, `test_integration_audit.py`.

### `begin_transactional_turn`, `commit_transactional_turn`, `abort_transactional_turn` (`backend/app/agent/memory.py`)
- **Purpose**: Coordinates LangGraph `SqliteSaver` checkpoints with `documents.db` (`agent_runs`, `conversations`, `messages`) so cancelled or failed runs never leave orphaned turns or pollute future conversation context.
- **Tests**: `test_transactional_memory.py`, `test_agent_memory.py`.

## Ingestion, Retrieval & Persistence

### `ingest_document(file_path, document_id, ...)` (`backend/app/services/ingestion.py`)
- **Purpose**: Runs PDF extraction (`extract_pdf_text`), chunking (`recursive`, `parent_child`, or `semantic`), embedding (`generate_chunks_embeddings`), ChromaDB upsert (`add_documents`), and lexical FTS5 sync (`sync_lexical_index_for_document`) with vector cleanup if lexical sync fails.
- **Callers**: `api/documents.py` (`POST /documents/upload`).

### `retrieve_documents(...)` (`backend/app/services/retrieval_service.py`)
- **Purpose**: Central retrieval entry point supporting adaptive routing (`resolve_retrieval_strategy`), bounded query transformations (`query_transformer.py`), dense + BM25 lexical search, Reciprocal Rank Fusion (`fuse_rankings`), cross-encoder reranking (`rerank_candidates`), and `expand_parent_context`.
- **Callers**: `api/search.py`, `tool_registry.py`.
- **Tests**: `test_advanced_rag.py`.
