# AskFlick System Architecture

AskFlick is a local-first Agentic RAG platform built with **FastAPI**, **LangGraph**, **ChromaDB**, **SQLite (FTS5 + Checkpointing)**, and **React 19 + Vite**.

## Layered Architecture

1. **Presentation Layer (`frontend/src/`)**: React Router SPA with dark-navy enclosed workspace shell, `ChatContext` managing SSE streams (`AbortController`), agent selection, persistent conversations, and `localStorage` preferences.
2. **API Layer (`backend/app/api/`)**: FastAPI routers (`/documents`, `/search`, `/conversations`, `/agents`, `/system`, and compatibility `/chat`) handling Pydantic validation, HTTP status mapping, and SSE `StreamingResponse`.
3. **Agent Orchestration Layer (`backend/app/agent/`)**: `AgentFactory` resolves persisted agent configs and server-enforced bounds; `agent_graph` compiles a bounded LangGraph `StateGraph`; `context_manager` and `summarization` manage token budgets; `memory` coordinates LangGraph `SqliteSaver` checkpoints and transactional turns; `agent_streaming` bridges synchronous graph execution to async SSE frames.
4. **Retrieval & Ingestion Layer (`backend/app/services/`)**: `ingestion` extracts PDF text (PyMuPDF), splits chunks (`recursive`, `parent_child`, or `semantic`), generates embeddings (`embedding_service`), stores vectors in ChromaDB (`vector_store`), and synchronizes SQLite FTS5 (`lexical_store`, `index_sync`). `retrieval_service` orchestrates adaptive routing, query transformations, hybrid RRF fusion, cross-encoder reranking, and parent context expansion.
5. **Core Infrastructure (`backend/app/core/`)**: Centralized `Settings` (`config.py`), sanitized `ModelServiceError` translation (`errors.py`), and managed `OpenAI`/`AsyncOpenAI`/`ChatOpenRouter` clients (`model_clients.py`).

## Document Ingestion Flow

```mermaid
flowchart LR
    A[POST /documents/upload] --> B[Validate PDF & SHA-256]
    B --> C[Save PDF to STORAGE_DIR]
    C --> D[Create SQLite documents row: processing]
    D --> E[PyMuPDF extract_pdf_text]
    E --> F[Split: recursive / parent_child / semantic]
    F --> G[Generate Embeddings]
    G --> H[Upsert ChromaDB knowledge_base]
    H --> I[Sync SQLite FTS5 & parent_chunks]
    I --> J[Update documents row: indexed]
```

## Agent Creation & Versioning Flow

```mermaid
flowchart LR
    A[CreateAgent.jsx] -->|POST /agents| B[AgentConfigPayload validation]
    B --> C[Verify approved model & registered tools]
    C --> D[Enforce server max_iterations / max_tool_calls]
    D --> E[Insert agents + agent_versions v1]
    A -->|PATCH /agents/id| F[AgentUpdatePayload]
    F --> G[Increment current_version & insert agent_versions vN]
```

## Agent Execution, Streaming & Cancellation Flow

```mermaid
sequenceDiagram
    participant UI as ChatContext (Frontend)
    participant API as POST /agents/{id}/stream
    participant Mem as memory.py & conversation_store
    participant Graph as LangGraph StateGraph
    participant Tools as ToolRegistry / Retrieval

    UI->>API: POST {query, conversation_id, document_id, top_k}
    API->>Mem: begin_transactional_turn (acquire thread lock, repair_checkpoint_state)
    API->>Graph: graph.stream(stream_mode=["updates", "custom"])
    Graph->>UI: SSE agent_started
    Graph->>Tools: search_documents_tool(query, top_k)
    Tools->>UI: SSE retrieval_started / retrieval_completed
    Graph->>UI: SSE token (streamed chunks)
    alt Client cancels / clicks Stop
        UI->>API: AbortController.abort()
        API->>Graph: cancel_event.set()
        API->>Mem: abort_transactional_turn (rollback uncommitted checkpoint)
    else Run completes
        API->>Mem: commit_transactional_turn (atomic messages + checkpoint ref)
        API->>UI: SSE sources + done
    end
```

## Advanced Retrieval Pipeline

```mermaid
flowchart TD
    Q[User Query] --> R[retrieval_router: auto / dense / lexical / hybrid]
    R --> T[Optional query_transformer: rewrite / multi-query / decompose / HyDE]
    T --> D[Dense Search: ChromaDB]
    T --> L[Lexical Search: SQLite FTS5 BM25]
    D --> F[RRF Fusion: fuse_rankings]
    L --> F
    F --> RR[Optional Cross-Encoder Reranker]
    RR --> P[Parent Context Expansion]
    P --> Out[Bounded & Scope-Filtered Results]
```
