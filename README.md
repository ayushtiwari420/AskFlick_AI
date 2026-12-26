# AskFlick

**Less searching. More knowing.**

![Python](https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-0.165-009688?logo=fastapi&logoColor=white)
![LangGraph](https://img.shields.io/badge/LangGraph-1.3-1C3C3C)
![React](https://img.shields.io/badge/React-19-61DAFB?logo=react&logoColor=black)
![ChromaDB](https://img.shields.io/badge/ChromaDB-1.5-FF6F00)
![SQLite](https://img.shields.io/badge/SQLite-FTS5%20%2B%20WAL-003B57?logo=sqlite&logoColor=white)

AskFlick is a local-first **Agentic RAG** platform built with FastAPI, LangGraph, ChromaDB, SQLite (FTS5 + Checkpointing), and React 19. It enables organizations and developers to upload PDFs, configure custom AI agents with server-enforced tool and document restrictions, and stream grounded, citation-backed answers in real time.

---

## Key Capabilities (Phases 1–9)

- **PDF Ingestion & Multi-Strategy Chunking**: PyMuPDF page-level extraction, SHA-256 deduplication, and `recursive`, `parent_child`, or `semantic` chunking (`backend/app/services/ingestion.py`).
- **Advanced Hybrid Retrieval**: Dense vector search (ChromaDB) + SQLite FTS5 BM25 lexical search fused via Reciprocal Rank Fusion (RRF), adaptive routing (`auto`/`dense`/`lexical`/`hybrid`), optional cross-encoder reranking, parent context expansion, and optional query transformations (rewriting, multi-query, decomposition, HyDE).
- **LangGraph Agentic RAG & Custom Agent Builder**: Persistent custom agents (`agents` & `agent_versions` tables), immutable configuration versioning, server-enforced tool allowlists (`search_documents_tool`, `add`, `subtract`, `multiply`, `divide`), and strict document scope enforcement (`all`, `selected`, `none`).
- **Transactional Conversation Memory**: LangGraph `SqliteSaver` checkpoints coordinated with `documents.db` (`conversations`, `messages`, `agent_runs`) for atomic commits, crash recovery, and clean rollback on cancellation or failure.
- **Context Engineering & Incremental Summarization**: Token-budgeted prompt construction with automatic incremental summarization and scope-change invalidation.
- **Real-Time SSE Streaming**: Streams `agent_started`, `retrieval_started`, `retrieval_completed`, `tool_started`, `tool_completed`, `token`, `sources`, `done`, and `error` events with `AbortController` cancellation.
- **Modern React Workspace**: Dark-navy + purple accent UI with Chat, Agents, Agent Builder/Editor, Documents (upload & delete), Models, System Health, and Settings.

---

## Developer Documentation

Detailed technical documentation is available in [`docs/`](docs/):

- [Project Structure](docs/PROJECT_STRUCTURE.md)
- [System Architecture & Mermaid Diagrams](docs/ARCHITECTURE.md)
- [API Reference & Integration Matrix](docs/API_REFERENCE.md)
- [Function & Class Reference](docs/FUNCTION_REFERENCE.md)
- [Database & Storage Schema](docs/DATABASE_SCHEMA.md)
- [Testing Guide (Windows)](docs/TESTING_GUIDE.md)
- [Developer Learning Guide](docs/LEARNING_GUIDE.md)
- [Feature Status](docs/FEATURE_STATUS.md)

---

## Quick Start (Windows)

### 1. Prerequisites
- Python 3.10+ (tested on Python 3.13)
- Node.js 20+ and npm
- [Ollama](https://ollama.com/) with `nomic-embed-text:latest` pulled:
  ```powershell
  ollama pull nomic-embed-text
  ollama serve
  ```

### 2. Backend Setup
```powershell
py -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env
# Edit .env with your LLM_API_KEY (e.g., OpenRouter) or local Ollama settings
cd backend
..\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

### 3. Frontend Setup
```powershell
cd frontend
npm install
npm run dev
```

Open `http://localhost:5173` in your browser. Interactive API docs are available at `http://127.0.0.1:8000/docs`.

---

## Automated Verification

- **Backend (`unittest`)**: **129 / 129 passing** across 11 suites (see [docs/TESTING_GUIDE.md](docs/TESTING_GUIDE.md) for the exact command).
- **Frontend**: `npm run lint` (0 errors), `npm run build` (succeeded), and `node --test src/utils/streamState.test.js` (5/5 passing).

---

## Known Limitations

- **Local Development Only**: Authentication and multi-tenant ownership are not yet implemented; do not expose this version publicly as a multi-tenant service.
- **Deferred (Phase 10+)**: Multi-collection Knowledge Base management, MCP integration, and multi-agent orchestration.
