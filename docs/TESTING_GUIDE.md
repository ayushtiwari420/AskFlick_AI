# AskFlick Testing Guide (Windows)

## 1. Automated Backend Test Suite (129 Tests)

Run all 11 deterministic `unittest` suites from the repository root (`c:\DropBox\Agentic_ai_project`):

```powershell
.\.venv\Scripts\python.exe -m unittest `
  backend/testing/test_advanced_rag.py `
  backend/testing/test_agent_memory.py `
  backend/testing/test_agent_rag_integration.py `
  backend/testing/test_agent_streaming.py `
  backend/testing/test_context_management.py `
  backend/testing/test_conversation_atomicity.py `
  backend/testing/test_custom_agents.py `
  backend/testing/test_integration_audit.py `
  backend/testing/test_provider_architecture.py `
  backend/testing/test_stream_cancellation.py `
  backend/testing/test_transactional_memory.py -v
```

> **Note**: Do not run `unittest discover` across `backend/testing/` because several files in `backend/testing/` (e.g., `test_ingestion.py`, `test_splitter.py`, `test_vector.py`, `test_ollama_failures.py`) are standalone interactive/manual scripts that prompt for `input()` or assert against live local Ollama models.

## 2. Automated Frontend Checks

```powershell
cd frontend
npm run lint
npm run build
node --test src/utils/streamState.test.js
```

## 3. Running the Full Stack Locally

1. **Ensure Ollama is running** (for local embeddings via `nomic-embed-text:latest`):
   ```powershell
   ollama serve
   ollama pull nomic-embed-text
   ```
2. **Start the FastAPI backend** (from `backend/`):
   ```powershell
   cd backend
   ..\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000
   ```
3. **Start the Vite frontend** (from `frontend/`):
   ```powershell
   cd frontend
   npm run dev
   ```
4. Open `http://localhost:5173` in your browser.
