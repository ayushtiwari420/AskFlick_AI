# AskFlick

**Less searching. More knowing.**

![Python](https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-0.165-009688?logo=fastapi&logoColor=white)
![React](https://img.shields.io/badge/React-19-61DAFB?logo=react&logoColor=black)
![ChromaDB](https://img.shields.io/badge/ChromaDB-1.5-FF6F00)
![SQLite](https://img.shields.io/badge/SQLite-Local-003B57?logo=sqlite&logoColor=white)

AskFlick is an AI-powered contextual knowledge retrieval platform evolving into a configurable Agentic RAG system. Its objective is to help users find, understand, and connect information across documents while reducing manual search time.

---

## Table of Contents

- [1. Project Overview](#1-project-overview)
- [2. Features and Development Status](#2-features-and-development-status)
- [3. Architecture](#3-architecture)
- [4. Technology Stack](#4-technology-stack)
- [5. Project Structure](#5-project-structure)
- [6. Getting Started](#6-getting-started)
- [7. Environment Configuration](#7-environment-configuration)
- [8. API Documentation](#8-api-documentation)
- [9. Testing](#9-testing)
- [10. Development Roadmap](#10-development-roadmap)
- [11. Known Limitations](#11-known-limitations)
- [12. Security, Contribution, and Licensing](#12-security-contribution-and-licensing)

---

## 1. Project Overview

Teams and individuals accumulate critical knowledge across PDFs, internal guides, and technical documentation, making manual search slow and error-prone. AskFlick solves this by indexing PDF documents into a local vector store and generating grounded, citation-backed answers through an interactive web interface.

**Current capabilities:**
- End-to-end PDF upload, validation, text extraction, chunking, and vector indexing.
- Grounded Retrieval-Augmented Generation (RAG) with source and page-level citations (`[Source N]`).
- Real-time Server-Sent Events (SSE) token streaming with client-side and server-side cancellation.
- Persistent multi-turn conversation storage with atomic turn saving.
- Provider-independent inference: cloud LLM routing via OpenRouter (`openrouter/free`) or vLLM alongside local Ollama embeddings (`nomic-embed-text:latest`).

**Long-term vision:**
AskFlick is being built toward a configurable Agentic RAG platform with multi-step tool execution, stateful agent orchestration, custom agent creation, MCP tool integration, and cloud-hosted multi-tenant persistence.

---

## 2. Features and Development Status

### Implemented

- **Modern React Frontend**: Multi-view workspace (`Chat`, `Documents`, `KnowledgeBases`, `Models`, `Agents`, `SystemHealth`, `Settings`) built with React 19, Vite, and Tailwind CSS.
- **FastAPI REST Backend**: Modular API routers for chat, conversations, documents, semantic search, and system health.
- **PDF Ingestion & Processing**: PDF validation, SHA-256 deduplication, page-level text extraction via PyMuPDF (`pymupdf` / `pymupdf4llm`), and recovery/restore endpoints for missing PDFs.
- **Text Chunking & Semantic Retrieval**: Recursive character chunking (`backend/app/services/text_splitter.py`) and cosine-similarity search across all or single documents.
- **ChromaDB Vector Storage**: Persistent local vector index (`knowledge_base` collection) with idempotent chunk upserts and document-level deletion.
- **Document-Grounded Responses & Citations**: Context-bounded prompts returning structured `[Source N]` citations with filename, page number, chunk ID, and similarity score.
- **Real-Time SSE Streaming & Cancellation**: `POST /chat/stream` streams `status`, `sources`, `token`, `done`, and `error` events, closing upstream LLM streams on client disconnect or `AbortController` cancellation.
- **Persistent Conversation History**: SQLite-backed `conversations` and `messages` tables with atomic turn persistence and automatic title generation.
- **Provider-Independent LLM & Embedding Architecture**: Separate Pydantic `Settings` configuration and `OpenAI` SDK clients for LLM chat (`LLM_*`) and embeddings (`EMBEDDING_*`).
- **OpenRouter Cloud Inference**: Tested with `LLM_PROVIDER=openai_compatible`, `https://openrouter.ai/api/v1`, and `openrouter/free`, including OpenRouter key/router readiness checks.
- **Local Ollama Embeddings**: Dedicated embedding client (`nomic-embed-text:latest`) with batch processing and vector validation.
- **Configurable Storage & CORS**: `STORAGE_DIR` controls PDF, SQLite, and ChromaDB locations; `CORS_ORIGINS` controls allowed frontend origins.
- **System Health Monitoring**: `GET /system/health` checks SQLite, ChromaDB, document integrity, storage usage, LLM readiness, and embedding readiness.
- **Automated Backend & Frontend Testing**: Mocked `unittest` suite for provider config, streaming cancellation, conversation atomicity, and health checks, plus Node.js tests for frontend stream state.

### Experimental

- **Legacy CLI & Prototype Scripts**: Root-level terminal assistant (`ai_assistent.py`, `rag.py`, `tools.py`, `comparing_chunking.py`) and `code_snippets/` experiments.
- **Minimal Agent Adapter**: `backend/app/agent/` (`ModelAdapter`, `agent_runtime.py`, `agent_config.py`) exists as a foundational synchronous adapter; `backend/app/api/agent.py` is currently empty.
- **UI Preview Pages**: `Agents`, `CreateAgent`, `KnowledgeBases`, `Models`, and `Settings` pages in `frontend/src/pages/` currently render UI structure/placeholders ahead of backend orchestration endpoints.

### Planned

- LangGraph agent orchestration and multi-tool execution.
- Native function calling and agentic document retrieval.
- Custom agent builder APIs and MCP integration.
- Hybrid retrieval / reranking, authentication, cloud databases, and production deployment.

---

## 3. Architecture

### Overall Frontend and Backend Architecture

```mermaid
flowchart LR
    UI["React Frontend (Vite + Tailwind)"] -->|REST / SSE| API["FastAPI Backend (app/main.py)"]
    API --> Chat["Chat & Search Routers"]
    API --> Docs["Documents & Conversations Routers"]
    API --> Health["System Health Router (/system/health)"]

    Chat --> VectorStore["ChromaDB (knowledge_base)"]
    Chat --> LLMClients["Model Clients (LLM)"]
    Docs --> SQLite["SQLite (documents.db)"]
    Docs --> PDFDisk["PDF Storage (STORAGE_DIR)"]
    Docs --> EmbClient["Model Client (Embeddings)"]
```

### Document Ingestion and Embedding Workflow

```mermaid
flowchart TD
    Upload["POST /documents/upload"] --> Validate["Validate PDF, Size & SHA-256 Hash"]
    Validate --> SavePDF["Write PDF to STORAGE_DIR"]
    SavePDF --> Reg["Register 'processing' in SQLite"]
    Reg --> Extract["Extract Page Text (PyMuPDF)"]
    Extract --> Split["Split into Chunks (text_splitter.py)"]
    Split --> Embed["Batch Embeddings (Ollama nomic-embed-text)"]
    Embed --> Upsert["Upsert Vectors & Metadata into ChromaDB"]
    Upsert --> Indexed["Mark 'indexed' in SQLite"]
```

### Retrieval-Augmented Generation Workflow

```mermaid
sequenceDiagram
    participant User as React UI
    participant API as FastAPI (/chat/stream)
    participant Emb as Embedding Client (Ollama)
    participant VDB as ChromaDB
    participant LLM as LLM Client (OpenRouter / vLLM / Ollama)
    participant DB as SQLite

    User->>API: POST /chat/stream (query, conversation_id)
    API-->>User: event: status (searching)
    API->>Emb: Generate query embedding
    Emb-->>API: Query vector
    API->>VDB: Cosine similarity search (top_k)
    VDB-->>API: Ranked chunks + page metadata
    API-->>User: event: sources ([Source 1..N])
    API-->>User: event: status (generating)
    API->>LLM: async chat.completions.create(stream=True)
    loop Token stream
        LLM-->>API: delta.content
        API-->>User: event: token
    end
    API->>DB: Save user + assistant turn atomically
    API-->>User: event: done
```

### Independent LLM and Embedding Providers

```mermaid
flowchart TB
    Config["Pydantic Settings (app/core/config.py)"]
    Config -->|"LLM_PROVIDER, LLM_BASE_URL, LLM_API_KEY, LLM_MODEL"| LLM["Sync & Async OpenAI Clients"]
    Config -->|"EMBEDDING_PROVIDER, EMBEDDING_BASE_URL, EMBEDDING_MODEL"| Emb["Sync OpenAI Embedding Client"]

    LLM -->|"openai_compatible"| OpenRouter["OpenRouter (openrouter/free)"]
    LLM -->|"vllm"| vLLM["vLLM (RunPod / Cloud)"]
    LLM -->|"ollama"| OllamaLLM["Local Ollama Chat"]
    Emb -->|"ollama"| OllamaEmb["Local Ollama Embeddings"]
```

---

## 4. Technology Stack

| Layer | Technologies Used |
| --- | --- |
| **Frontend** | React 19, Vite 8, Tailwind CSS 4, React Router 7, Axios, Lucide React |
| **Backend** | Python 3.13, FastAPI 0.165, Uvicorn, Starlette, Pydantic 2, Pydantic Settings |
| **AI Inference** | OpenAI Python SDK (`openai` 3.33), OpenRouter (`openrouter/free`), Ollama (`nomic-embed-text:latest`), vLLM-compatible endpoints |
| **Document Processing** | PyMuPDF (`pymupdf`, `pymupdf4llm`), `langchain-text-splitters` |
| **Vector Storage** | ChromaDB 1.5 (`PersistentClient`, cosine similarity) |
| **Application Storage** | SQLite 3 (`documents`, `conversations`, `messages` tables) + local filesystem PDF storage |
| **Configuration** | `pydantic-settings`, `python-dotenv`, `.env` / `.env.example` |
| **Testing** | Python `unittest` + `unittest.mock`, FastAPI `TestClient`, Node.js built-in test runner (`node --test`) |

---

## 5. Project Structure

```text
Agentic_ai_project/
├── .env.example                 # Documented environment variable template
├── README.md                    # Project documentation
├── requirements.txt             # Legacy root dependency list (partial; see Getting Started)
├── rag_agent/                   # Root re-export package for legacy root scripts
│   ├── __init__.py
│   └── text_splitter.py         # Re-exports split_document from backend
├── backend/
│   ├── app/
│   │   ├── main.py              # FastAPI app, lifespan client management, CORS, routers
│   │   ├── core/                # Config (Settings), sanitized errors, OpenAI client pool
│   │   ├── api/                 # Route handlers: chat, conversations, documents, search, system
│   │   ├── services/            # Ingestion, text_splitter, embeddings, LLM, vector store, SQLite, health
│   │   └── agent/               # Foundational ModelAdapter, agent config, context, and runtime
│   └── testing/                 # Unit tests (unittest) and standalone integration scripts
├── frontend/
│   ├── package.json             # Frontend dependencies and Vite scripts
│   └── src/
│       ├── components/          # Reusable chat, document, layout, and common UI components
│       ├── context/             # ChatContext state provider
│       ├── hooks/               # useChatSession hook
│       ├── layouts/             # MainLayout wrapper
│       ├── pages/               # Chat, Documents, SystemHealth, and workspace pages
│       ├── services/            # Axios API clients and SSE stream consumer
│       └── utils/               # Markdown renderer, SSE stream state manager + tests
├── knowledge_base/              # Sample .txt files for legacy CLI scripts
├── utilities/                   # Debug logging helper for legacy CLI scripts
└── code_snippets/               # Standalone API and ChromaDB experiments
```

**Backend & Frontend Module Responsibilities:**
- `backend/app/core`: Centralized Pydantic `Settings` (`config.py`), sanitized `ModelServiceError` translation (`errors.py`), and shared sync/async `OpenAI` client lifecycle (`model_clients.py`).
- `backend/app/api`: FastAPI routers exposing `/chat`, `/conversations`, `/documents`, `/search`, and `/system`.
- `backend/app/services`: Core business logic for PDF extraction, chunking, batch embeddings, ChromaDB retrieval, LLM generation/streaming, SQLite persistence, and multi-provider health inspection.
- `backend/app/agent`: Synchronous `ModelAdapter` and basic `run_agent` scaffolding for future agent orchestration.
- `backend/testing`: Automated `unittest` suites (`test_provider_architecture.py`, `test_stream_cancellation.py`, `test_conversation_atomicity.py`) and standalone diagnostic scripts.
- `frontend/src`: React 19 SPA with SSE streaming, cancellation, conversation management, document upload/recovery, and system health dashboard.

---

## 6. Getting Started

### Prerequisites

- Python 3.10+ (tested with Python 3.13)
- Node.js 20+ and npm
- [Ollama](https://ollama.com/) installed locally for embeddings:
  ```powershell
  ollama pull nomic-embed-text:latest
  ```
- An OpenRouter API key (for cloud LLM inference) or local Ollama chat model (e.g., `qwen3:4b`).

### 1. Clone the Repository

```powershell
git clone https://github.com/ayushtiwari420/Agentic_RAG.git
cd Agentic_RAG
```

### 2. Create a Python Virtual Environment

```powershell
py -m venv .venv
.venv\Scripts\activate
```

### 3. Install Backend Dependencies

> **Dependency Manifest Note:** The root `requirements.txt` currently lists only 18 packages from the earlier CLI prototype (`openai`, `pydantic`, `chromadb`, `numpy`, `python-dotenv`, `requests`, etc.) and does **not** include the FastAPI backend dependencies (`fastapi`, `uvicorn`, `pydantic-settings`, `pymupdf`, `pymupdf4llm`, `langchain-text-splitters`, `python-multipart`, `httpx`). No `backend/requirements.txt` exists yet. Until the manifest is consolidated, install `requirements.txt` plus the FastAPI backend packages in your virtual environment:

```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
pip install fastapi uvicorn pydantic-settings pymupdf pymupdf4llm langchain-text-splitters python-multipart httpx
```

### 4. Install Frontend Dependencies

```powershell
cd frontend
npm install
cd ..
```

### 5. Configure Environment

Copy `.env.example` to `.env` in the repository root and configure your LLM and embedding providers (see [Environment Configuration](#7-environment-configuration)).

### 6. Start Ollama (Embeddings)

```powershell
ollama serve
```

### 7. Start the Backend

From the `backend` directory (verified to resolve all `app.*` and `text_splitter` imports):

```powershell
cd backend
..\.venv\Scripts\python.exe -m uvicorn app.main:app --reload
```

Or from the repository root:

```powershell
.\.venv\Scripts\python.exe -m uvicorn --app-dir backend app.main:app --host 0.0.0.0 --port 8000
```

### 8. Start the Frontend

```powershell
cd frontend
npm run dev
```

The React UI runs at `http://localhost:5173` and connects to the FastAPI backend at `http://127.0.0.1:8000`.

---

## 7. Environment Configuration

All settings are loaded from `.env` via `backend/app/core/config.py` (see [.env.example](.env.example)). Legacy variables (`base_url`, `API_KEY`, `model_name`, `EMBED_MODEL`) are also supported as fallbacks.

### Key Variables

| Variable | Description | Default |
| --- | --- | --- |
| `APP_ENV` | Environment name (`development`, `staging`, `production`, `test`) | `development` |
| `STORAGE_DIR` | Directory for PDFs, `documents.db`, and `chroma_db/` | `backend/storage` |
| `CORS_ORIGINS` | Comma-separated allowed frontend origins | `http://localhost:5173,http://127.0.0.1:5173` |
| `LLM_PROVIDER` | `ollama`, `vllm`, `openai`, or `openai_compatible` | `ollama` |
| `LLM_BASE_URL` | OpenAI-compatible chat base URL | `http://localhost:11434/v1` |
| `LLM_API_KEY` | Provider API key (`ollama` placeholder for local Ollama) | `ollama` (for Ollama) |
| `LLM_MODEL` | Chat model identifier | *(required)* |
| `LLM_TIMEOUT` | LLM request timeout in seconds | `300.0` |
| `EMBEDDING_PROVIDER` | Embedding provider (`ollama`, `vllm`, `openai`, `openai_compatible`) | `ollama` |
| `EMBEDDING_BASE_URL` | Embedding endpoint base URL | `http://localhost:11434/v1` |
| `EMBEDDING_API_KEY` | Embedding API key | `ollama` (for Ollama) |
| `EMBEDDING_MODEL` | Embedding model identifier | *(required)* |
| `EMBEDDING_TIMEOUT` | Embedding request timeout in seconds | `120.0` |

### Example A: OpenRouter Cloud LLM + Local Ollama Embeddings

```env
APP_ENV=development
STORAGE_DIR=storage
CORS_ORIGINS=http://localhost:5173,http://127.0.0.1:5173

LLM_PROVIDER=openai_compatible
LLM_BASE_URL=https://openrouter.ai/api/v1
LLM_API_KEY=your-openrouter-api-key
LLM_MODEL=openrouter/free
LLM_TIMEOUT=120

EMBEDDING_PROVIDER=ollama
EMBEDDING_BASE_URL=http://localhost:11434/v1
EMBEDDING_API_KEY=ollama
EMBEDDING_MODEL=nomic-embed-text:latest
EMBEDDING_TIMEOUT=120
```

### Example B: Fully Local Ollama Development

```env
APP_ENV=development
STORAGE_DIR=storage
CORS_ORIGINS=http://localhost:5173,http://127.0.0.1:5173

LLM_PROVIDER=ollama
LLM_BASE_URL=http://localhost:11434/v1
LLM_API_KEY=ollama
LLM_MODEL=qwen3:4b
LLM_TIMEOUT=300

EMBEDDING_PROVIDER=ollama
EMBEDDING_BASE_URL=http://localhost:11434/v1
EMBEDDING_API_KEY=ollama
EMBEDDING_MODEL=nomic-embed-text:latest
EMBEDDING_TIMEOUT=120
```

---

## 8. API Documentation

Interactive Swagger UI is available at `http://127.0.0.1:8000/docs` when the backend is running.

| HTTP Method | Endpoint | Purpose |
| --- | --- | --- |
| `GET` | `/` | Root service status |
| `GET` | `/health` | Lightweight application liveness check |
| `GET` | `/system/health` | Full health report (SQLite, ChromaDB, LLM, embeddings, document integrity, storage) |
| `POST` | `/chat/` | Synchronous RAG query with optional conversation persistence |
| `POST` | `/chat/stream` | SSE streaming RAG response (`status`, `sources`, `token`, `done`, `error`) |
| `POST` | `/conversations/` | Create a new conversation |
| `GET` | `/conversations/` | List conversations ordered by `updated_at` |
| `GET` | `/conversations/{conversation_id}` | Retrieve conversation metadata |
| `GET` | `/conversations/{conversation_id}/messages` | Retrieve ordered messages for a conversation |
| `PATCH` | `/conversations/{conversation_id}` | Rename a conversation |
| `DELETE` | `/conversations/{conversation_id}` | Delete a conversation and cascade-delete its messages |
| `GET` | `/documents/health` | Inspect consistency between SQLite, ChromaDB, and PDF files |
| `POST` | `/documents/upload` | Upload, validate, deduplicate, and ingest a PDF document |
| `GET` | `/documents/` | List registered documents |
| `DELETE` | `/documents/{document_id}` | Delete a document from SQLite, ChromaDB, and disk |
| `POST` | `/documents/{document_id}/restore` | Restore a missing PDF file for an existing document record |
| `POST` | `/search/` | Semantic vector search across indexed chunks |

---

## 9. Testing

### Automated Regression Tests

**Backend mocked unit & integration suite:**
```powershell
.\.venv\Scripts\python.exe -m unittest backend/testing/test_provider_architecture.py backend/testing/test_stream_cancellation.py backend/testing/test_conversation_atomicity.py -v
```
- **Verified Result:** `Ran 27 tests in 3.032s — OK` (covers provider config, OpenRouter dynamic router health, truncated/empty/error responses, SSE streaming, cancellation, and SQLite conversation atomicity).

**Frontend stream state tests:**
```powershell
node --test frontend/src/utils/streamState.test.js
```
- **Verified Result:** `5/5 passed` in `153.3ms` (covers stale request blocking, `AbortController` cancellation, and SSE state transitions).

### Unexecuted Scripts & Known Test Failure

- **Live integration scripts** in `backend/testing/` (`test_agent_runtime.py`, `test_chromadb_health.py`, `test_document_health.py`, `test_ingestion.py`, `test_ollama_health.py`, `test_pdf_processor.py`, `test_splitter.py`, `test_system_health.py`, `test_vector.py`, `system_health_test.py`) require live local services or specific fixtures and were not executed as part of the mocked regression run.
- **Known failure in `backend/testing/test_ollama_failures.py`**: Currently fails at `assert result["model"] == "qwen3:4b"` when `.env` sets `LLM_MODEL=openrouter/free`.

### Live Verification Checklist

1. **OpenRouter & Ollama Health**: Start Ollama (`ollama serve`), start the backend, and inspect `GET http://127.0.0.1:8000/system/health`.
2. **PDF Ingestion**: Upload a PDF via `POST /documents/upload` or the `Documents` UI page and confirm `status: "indexed"`.
3. **Semantic Search**: Query `POST /search/` with a phrase from the uploaded PDF and verify ranked chunks and page numbers.
4. **Citations, Streaming & Persistence**: Ask a question in the `Chat` UI (or `POST /chat/stream`), verify `[Source N]` citations, test stopping generation mid-stream, and reload the conversation to confirm atomic persistence.

---

## 10. Development Roadmap

| Milestone | Status | Notes |
| --- | --- | --- |
| Traditional RAG foundation | Implemented | Text extraction, chunking, embeddings, and cosine similarity |
| Full-stack application | Implemented | FastAPI REST/SSE backend + React 19 frontend |
| Provider-independent architecture | Implemented | Separate `LLM_*` and `EMBEDDING_*` settings and clients |
| Cloud LLM integration | Implemented | OpenRouter (`openrouter/free`) verified; vLLM-ready |
| Native function calling | Experimental | Prototype tool calling exists in root CLI (`tools.py`), not yet in FastAPI backend |
| LangGraph agent orchestration | Planned | Not yet implemented |
| Agentic document retrieval | Planned | Planned on top of LangGraph |
| Multi-tool execution | Planned | Planned |
| Conversation memory & checkpointing | In Progress | SQLite conversation persistence implemented; LangGraph checkpointing planned |
| Custom agent builder | Planned | Frontend UI scaffolding exists; backend API pending |
| MCP integration | Planned | Not yet implemented |
| Advanced retrieval and reranking | Planned | Not yet implemented |
| Authentication and cloud databases | Planned | Currently single-user local SQLite + ChromaDB |
| Final website deployment | Planned | Pending cloud infra, auth, and production build |

---

## 11. Known Limitations

- **Free-Tier Rate Limits & Dynamic Routing**: `openrouter/free` routes dynamically across free upstream models and is subject to provider rate limits (HTTP 429) and upstream model availability.
- **Local Embedding Dependency**: Embeddings use local Ollama (`nomic-embed-text:latest`), requiring a running Ollama instance during ingestion and search.
- **Local Storage Only**: SQLite (`documents.db`), ChromaDB (`chroma_db/`), and uploaded PDFs reside on local disk (`STORAGE_DIR`); multi-instance horizontal scaling is not supported without shared storage or external databases.
- **No Authentication**: Endpoints do not enforce user authentication or multi-tenant isolation (`tenant_id` defaults to `'local'`).
- **Incomplete Dependency Manifest**: Root `requirements.txt` does not list all FastAPI backend packages.
- **Unfinished Cloud Deployment**: No `Dockerfile` or cloud deployment manifests are included yet.

---

## 12. Security, Contribution, and Licensing

### Secret Management

- Store API keys exclusively in `.env` (git-ignored) or deployment environment secrets.
- Never commit `.env` or real API keys to version control.
- Backend error handlers sanitize provider exceptions and health responses so API keys and document contents are never returned to the client or logged.

### Contributing

1. Fork the repository and create a feature branch.
2. Keep changes scoped and preserve existing API contracts and tests.
3. Run both the backend `unittest` suite and frontend `node --test` suite before opening a pull request.
4. Do not commit `.env`, `backend/storage/`, or `node_modules/`.

### Licensing

No `LICENSE` file is currently present in this repository. All rights remain with the repository owner until an explicit open-source license is added.
