# AskFlick Database & Storage Schema

AskFlick persists data in `backend/storage/` (configurable via `STORAGE_DIR`).

## Storage Layout

- `backend/storage/<document_id>.pdf` — Uploaded source PDFs.
- `backend/storage/documents.db` — Primary SQLite database (WAL mode, `foreign_keys = ON`).
- `backend/storage/agent_checkpoints.db` — LangGraph `SqliteSaver` checkpoint database.
- `backend/storage/chroma_db/` — ChromaDB `PersistentClient` directory (`knowledge_base` collection, cosine similarity).

## `documents.db` Tables

### 1. `documents`
Tracks uploaded PDF metadata and ingestion status (`processing`, `indexed`, `failed`, `deleting`).
- `document_id TEXT PRIMARY KEY`
- `filename TEXT NOT NULL`
- `file_hash TEXT UNIQUE NOT NULL` (SHA-256 deduplication)
- `file_path TEXT NOT NULL`
- `total_pages INTEGER DEFAULT 0`
- `total_chunks INTEGER DEFAULT 0`
- `status TEXT NOT NULL`
- `error_message TEXT`
- `uploaded_at TEXT NOT NULL`
- `updated_at TEXT NOT NULL`

### 2. `chunks_metadata`, `parent_chunks`, `lexical_chunks_fts`, `index_sync_state`
Managed by `lexical_store.py` and `index_sync.py`:
- `chunks_metadata`: Stores chunk text, `document_id`, `chunk_id`, `parent_chunk_id`, `page_number`, `chunking_strategy`, `chunking_version`.
- `lexical_chunks_fts`: SQLite FTS5 virtual table (`porter unicode61`) synchronized via triggers/upserts for BM25 lexical search.
- `parent_chunks`: Stores parent chunk text for `parent_child` chunking expansion.
- `index_sync_state`: Tracks `lexical_status`, `vector_status`, `chunk_count`, `chunking_strategy`, `chunking_version` per `document_id`.

### 3. `conversations`, `messages`, `agent_runs`
Managed by `conversation_store.py`:
- `conversations`: `id TEXT PRIMARY KEY`, `title TEXT NOT NULL`, `agent_id TEXT NOT NULL DEFAULT 'askflick_rag'`, `agent_version INTEGER NOT NULL DEFAULT 1`, `config_hash TEXT`, `committed_checkpoint_id TEXT`, `created_at TEXT NOT NULL`, `updated_at TEXT NOT NULL`.
- `messages`: `id TEXT PRIMARY KEY`, `conversation_id TEXT NOT NULL REFERENCES conversations(id) ON DELETE CASCADE`, `role TEXT CHECK(role IN ('user', 'assistant'))`, `content TEXT NOT NULL`, `sources TEXT` (JSON), `created_at TEXT NOT NULL`.
- `agent_runs`: `run_id TEXT PRIMARY KEY`, `conversation_id TEXT NOT NULL REFERENCES conversations(id) ON DELETE CASCADE`, `agent_id TEXT`, `agent_version INTEGER`, `status TEXT CHECK(status IN ('running', 'committed', 'cancelled', 'failed'))`, `base_checkpoint_id TEXT`, `candidate_checkpoint_id TEXT`, `error_type TEXT`, `created_at`, `updated_at`, `committed_at`.

### 4. `agents`, `agent_versions`
Managed by `agent_registry.py`:
- `agents`: `agent_id TEXT PRIMARY KEY`, `name TEXT NOT NULL`, `description TEXT`, `system_instructions TEXT NOT NULL`, `model_name TEXT NOT NULL`, `temperature REAL`, `allowed_tools TEXT` (JSON), `document_scope_mode TEXT CHECK(IN ('all', 'selected', 'none'))`, `allowed_document_ids TEXT` (JSON), `memory_enabled INTEGER`, `max_iterations INTEGER`, `max_tool_calls INTEGER`, `retrieval_strategy TEXT`, `retrieval_top_k INTEGER`, `current_version INTEGER`, `status TEXT CHECK(IN ('active', 'archived'))`, `is_default INTEGER`, `created_at`, `updated_at`.
- `agent_versions`: Immutable configuration snapshots `(agent_id, version)` with `config_snapshot TEXT` (JSON), `change_note TEXT`, `created_at TEXT`.

## Non-Destructive Migration Strategy

All schema initializers (`initialize_registry`, `initialize_lexical_index`, `initialize_conversation_tables`, `initialize_agent_registry`) use `CREATE TABLE IF NOT EXISTS` and inspect `PRAGMA table_info(...)` before issuing `ALTER TABLE ... ADD COLUMN` statements, ensuring existing databases upgrade safely without data loss.
