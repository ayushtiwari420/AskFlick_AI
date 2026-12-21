# Knovyra Frontend

**Intelligence grounded in knowledge**

This is the React + Vite + Tailwind CSS frontend for **Knovyra**, an Agentic RAG workspace for document-based conversations, knowledge management, and agent configuration.

## Running Locally

```bash
cd frontend
npm install
npm run dev
```

Ensure the FastAPI backend (default `http://127.0.0.1:8000`) and Ollama runtime are running for full chat, document ingestion, and system health functionality.

## Verification

```bash
npm run build
npm run lint
node --test src/utils/streamState.test.js
```
