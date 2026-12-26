# AskFlick Project Structure

This document describes the current local repository tree and the classification/responsibility of every meaningful source file across Phases 1–9.

## File Classifications

- **Production**: Core FastAPI backend (`backend/app/`) and React/Vite frontend (`frontend/src/`) executed in the running application.
- **Compatibility**: Preserved legacy functions/endpoints (`run_agent`, `ModelAdapter`, `build_agent_messages`, `NEXUS_GENERAL_AGENT`, `POST /chat/`, `POST /chat/stream`, `llm_service.generate_answer`/`stream_answer`) kept intact for backward compatibility.
- **Tests**: Automated `unittest` suites (`backend/testing/test_*.py`), frontend unit tests (`frontend/src/utils/streamState.test.js`), and manual diagnostic scripts (`backend/testing/*.py`).
- **Learning Experiments**: Educational scripts in `code_snippets/` and root-level prototype scripts (`rag.py`, `doc_search.py`, `chunk_search.py`, `comparing_chunking.py`, `ai_assistent.py`, `tools.py`). Preserved for learning; never imported by production.

## Directory Tree

```text
Agentic_ai_project/
├── .env                          # Local environment secrets (gitignored)
├── .env.example                  # Documented environment configuration template
├── .gitignore                    # Excludes .env, .venv, storage/, *.db, caches
├── requirements.txt              # Backend Python dependencies
├── README.md                     # Project overview
├── docs/                         # Developer documentation (Phase 1-9 audit)
├── backend/
│   ├── app/
│   │   ├── main.py               # FastAPI app, CORS, lifespan startup/shutdown
│   │   ├── api/
│   │   │   ├── agent.py          # /agents/* CRUD, versioning, run & SSE stream
│   │   │   ├── chat.py           # /chat/ & /chat/stream (compatibility RAG)
│   │   │   ├── conversations.py  # /conversations/* CRUD & message history
│   │   │   ├── documents.py      # /documents/* upload, list, delete, restore, health
│   │   │   ├── search.py         # /search/ retrieval endpoint
│   │   │   └── system.py         # /system/health endpoint
│   │   ├── core/
│   │   │   ├── config.py         # Pydantic BaseSettings & validation
│   │   │   ├── errors.py         # ModelServiceError hierarchy & provider error mapping
│   │   │   └── model_clients.py  # OpenAI/AsyncOpenAI/ChatOpenRouter client pool
│   │   ├── agent/
│   │   │   ├── agent_config.py   # ASKFLICK_RAG_AGENT & compatibility NEXUS_GENERAL_AGENT
│   │   │   ├── agent_context.py  # Compatibility message builder (build_agent_messages)
│   │   │   ├── agent_factory.py  # AgentFactory, prompt policy, scope resolution
│   │   │   ├── agent_graph.py    # LangGraph StateGraph, call_model, tools, citation validation
│   │   │   ├── agent_runtime.py  # prepare_agent_execution, run_agent_rag, legacy run_agent
│   │   │   ├── agent_state.py    # AgentState TypedDict & custom reducers
│   │   │   ├── agent_streaming.py# SSE bridge, bounded queue, worker thread, disconnect handling
│   │   │   ├── context_manager.py# Token budgeting, turn grouping, tool-sequence validation
│   │   │   ├── memory.py         # SqliteSaver lifecycle, thread IDs, transactional turns
│   │   │   ├── model_adapter.py  # Compatibility sync ModelAdapter
│   │   │   ├── summarization.py  # Incremental summary generation & scope invalidation
│   │   │   └── tool_registry.py  # Server-enforced tool allowlist & search_documents_tool
│   │   └── services/
│   │       ├── agent_registry.py     # SQLite agents & agent_versions CRUD + allowlists
│   │       ├── conversation_store.py # SQLite conversations, messages, agent_runs, titles
│   │       ├── document_health.py    # Read-only SQLite/ChromaDB/PDF consistency inspector
│   │       ├── document_registry.py  # SQLite connection & documents table CRUD
│   │       ├── embedding_service.py  # Batch chunk & query embedding client calls
│   │       ├── index_sync.py         # Lexical/vector sync state & idempotent backfill
│   │       ├── ingestion.py          # PDF -> chunking -> embeddings -> ChromaDB + FTS5
│   │       ├── lexical_store.py      # SQLite FTS5 BM25 search & parent chunk storage
│   │       ├── llm_service.py        # Compatibility RAG LLM generation & streaming
│   │       ├── pdf_info_extracter.py # PyMuPDF page-by-page text extraction
│   │       ├── query_transformer.py  # Query rewriting, multi-query, decomposition, HyDE
│   │       ├── reranker.py           # Cross-encoder reranker with safe fallback
│   │       ├── retrieval_router.py   # Adaptive strategy router (dense/lexical/hybrid)
│   │       ├── retrieval_schemas.py  # RetrievalCandidate, RetrievalMetrics, RetrievalResponse
│   │       ├── retrieval_service.py  # Unified retrieval pipeline, RRF, parent expansion
│   │       ├── system_health.py      # Provider, SQLite, ChromaDB, storage & integrity checks
│   │       ├── text_splitter.py      # Recursive, parent-child, and semantic splitters
│   │       └── vector_store.py       # ChromaDB PersistentClient CRUD & scope filtering
│   ├── storage/                  # Runtime PDFs, documents.db, agent_checkpoints.db, chroma_db/
│   └── testing/                  # Automated unittest suites & manual verification scripts
├── frontend/
│   ├── package.json              # Vite + React 19 + Tailwind v4 + Lucide + Axios
│   ├── vite.config.js
│   └── src/
│       ├── App.jsx               # React Router routes wrapped in ChatProvider
│       ├── index.css             # Dark navy + purple accent theme tokens
│       ├── context/
│       │   └── ChatContext.jsx   # Global chat, agent, conversation, stream & prefs state
│       ├── hooks/
│       │   └── useChatSession.js # Context consumer hook
│       ├── layouts/
│       │   └── MainLayout.jsx    # Enclosed workspace shell + Sidebar
│       ├── pages/
│       │   ├── Chat.jsx          # Main streaming chat & agent workspace
│       │   ├── Agents.jsx        # Agent listing, filtering, archiving
│       │   ├── CreateAgent.jsx   # Agent builder, editor, scope/tools & version history
│       │   ├── Documents.jsx     # PDF upload, search, filter, delete
│       │   ├── KnowledgeBases.jsx# Planned multi-collection placeholder
│       │   ├── Models.jsx        # Active LLM/embedding providers & approved agent models
│       │   ├── Settings.jsx      # Workspace, chat preferences (persisted), model/storage info
│       │   └── SystemHealth.jsx  # Live service, integrity, storage & diagnostics dashboard
│       ├── components/
│       │   ├── agents/AgentCard.jsx
│       │   ├── chat/{ChatComposer,ChatLayout,ConversationList,MessageBubble}.jsx
│       │   ├── common/{Button,Card,ConfigurationPanel,ConfirmationDialog,EmptyState,ErrorBanner,FormInput,KnovyraLogo,LoadingState,PageHeader,StatusBadge,WorkspacePlaceholder}.jsx
│       │   ├── documents/{DocumentTable,FileUploader}.jsx
│       │   └── layout/{AppShell,Header,Sidebar}.jsx
│       ├── services/
│       │   ├── api.js            # Axios instance & error normalization
│       │   ├── agentService.js   # /agents/* REST & SSE client
│       │   ├── chatService.js    # Compatibility /chat/* client
│       │   ├── conversationService.js # /conversations/* REST client
│       │   ├── documentService.js     # /documents/* REST client
│       │   └── systemHealthService.js # /system/health REST client
│       └── utils/
│           ├── markdown.jsx      # Safe markdown renderer
│           ├── streamState.js    # Authoritative SSE parser & stream state reducer
│           └── streamState.test.js # Node.js unit tests for SSE & cancellation
├── code_snippets/                # Educational LangGraph, ChromaDB & Advanced RAG snippets
├── knowledge_base/               # Sample text files for standalone learning scripts
└── rag_agent/, utilities/        # Legacy learning helpers
```
