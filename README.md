
# Agentic RAG

Agentic RAG is a Python-based retrieval-augmented generation (RAG) assistant for
TechNova Solutions. It runs a conversational OpenAI-compatible chat client against
a local Ollama model, exposes tools for time, weather, and company knowledge lookup,
and retrieves relevant passages from a local text knowledge base using embeddings
and cosine similarity.

The main assistant maintains a chat history, streams model responses, detects
function/tool calls, executes them, and sends the results back to the model for up
to five tool-use steps per user prompt.

## Features

- Streaming terminal chat with `qwen3:4b`
- Ollama-compatible OpenAI API integration
- Knowledge-base search through local `.txt` documents
- Paragraph-level document chunking
- OpenAI-compatible embeddings with `nomic-embed-text`
- Cosine-similarity retrieval
- Cached JSON vector store
- Function calling for:
  - current date and time
  - live weather via wttr.in
  - a caller-provided city value
  - TechNova Solutions knowledge-base queries
- Optional debug logging
- Standalone experiments for streaming, embeddings, tool calls, document search,
  chunk search, and ChromaDB

## Architecture

```text
Terminal user
      |
      v
ai_assistent.py
      |
      +--> OpenAI SDK client --> Ollama chat endpoint
      |                              |
      |                              v
      +--> tools.py <---------- model tool call
             |
             +--> gettime / get_weather / get_user_city
             |
             +--> rag.py
                    |
                    +--> knowledge_base/*.txt
                    +--> Ollama embedding endpoint
                    +--> cosine similarity
                    +--> knowledge_base/vector_store.json
```

The runtime flow is:

1. `ai_assistent.py` loads environment variables and starts a terminal chat loop.
2. It sends conversation history and tool definitions to the configured model.
3. If the model returns text, the text is printed as a streaming response.
4. If the model returns tool calls, `tools.py` validates JSON arguments and executes
   the matching Python function.
5. Tool results are appended to the conversation and sent back to the model.
6. Knowledge-base queries are answered by embedding the query, comparing it with
   cached chunk embeddings, and selecting the highest-cosine-similarity passages.

## Tech Stack

- Python 3
- Ollama
- OpenAI Python SDK
- OpenAI-compatible chat and embedding APIs
- NumPy
- python-dotenv
- Requests
- ChromaDB (experimental scripts)

The default models are configurable through environment variables:

- Chat model: `qwen3:4b`
- Embedding model: `nomic-embed-text`

## Prerequisites

- Windows PowerShell or another terminal
- Python 3.10 or newer
- Ollama installed and running
- The Ollama chat model:

  ```powershell
  ollama pull qwen3:4b
  ```

- The Ollama embedding model:

  ```powershell
  ollama pull nomic-embed-text
  ```

For weather queries, the application also needs outbound HTTPS access to
`https://wttr.in`.

## Installation

Clone the repository and enter the project directory:

```powershell
git clone https://github.com/ayushtiwari420/Agentic_RAG.git
cd Agentic_RAG
```

Create and activate a virtual environment:

```powershell
py -m venv .venv
.venv\Scripts\activate
```

Install the declared dependencies:

```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
pip install numpy requests python-dotenv chromadb
```

The extra install command covers packages used by the source but not all of them
are listed in the supplied `requirements.txt`.

## Configuration

Create a local `.env` file or copy and edit the existing example values. The file
is ignored by Git and should not contain real secrets.

```dotenv
base_url=http://127.0.0.1:11434/v1
API_KEY=dummy_api_key
model_name=qwen3:4b
EMBED_MODEL=nomic-embed-text
KB_FOLDER=knowledge_base
VECTOR_STORE_FILE=knowledge_base/vector_store.json
DEBUG=True
```

| Variable | Purpose | Default in this project |
| --- | --- | --- |
| `base_url` | OpenAI-compatible API base URL | `http://127.0.0.1:11434/v1` |
| `API_KEY` | API key passed to the SDK; Ollama accepts a placeholder | `dummy_api_key` |
| `model_name` | Ollama chat model | `qwen3:4b` |
| `EMBED_MODEL` | Ollama embedding model | `nomic-embed-text` |
| `KB_FOLDER` | Folder containing knowledge-base `.txt` files | `knowledge_base` |
| `VECTOR_STORE_FILE` | JSON cache for document chunks and embeddings | `knowledge_base/vector_store.json` |
| `DEBUG` | Enables colored debug logging when set to `True` | `True` |

Variable names are case-sensitive on Unix-like systems.

## Running the Assistant

Start Ollama:

```powershell
ollama serve
```

In a second terminal, activate the virtual environment and run:

```powershell
python ai_assistent.py
```

Example prompts:

```text
What is the TechNova leave policy?
When should an RCA report be submitted?
How much sick leave is available?
What time is it?
What is the weather in Mumbai?
```

Type `exit` or `quit` to stop the assistant.

## Knowledge-Base Workflow

`rag.py` is the reusable retrieval module:

- Loads only `.txt` files from `KB_FOLDER`
- Splits documents on blank lines
- Embeds each chunk with `EMBED_MODEL`
- Saves chunk text, source, chunk ID, and vectors to `VECTOR_STORE_FILE`
- Reuses the JSON cache on later runs
- Retrieves the top-k passages by cosine similarity

To rebuild the vector cache after changing knowledge-base files, delete
`knowledge_base/vector_store.json` and start the assistant again. The cache is
generated automatically when it is missing or empty.

To test retrieval directly:

```powershell
python chunk_search.py
python doc_search.py
```

## Utility and Example Scripts

| Path | Purpose |
| --- | --- |
| `ai_assistent.py` | Main interactive RAG assistant |
| `rag.py` | Chunk loading, embedding, caching, and similarity search |
| `tools.py` | Tool schemas, function mapping, and tool execution |
| `utilities/utils.py` | Debug logging helper |
| `chunk_search.py` | Chunk-level retrieval demonstration |
| `doc_search.py` | Whole-document retrieval demonstration |
| `code_snippets/stream_test.py` | Basic streaming chat example |
| `code_snippets/stream_test_tools.py` | Streaming tool-call example |
| `code_snippets/test_embedding.py` | Embedding API example |
| `code_snippets/semantic_search.py` | Cosine-similarity example |
| `code_snippets/chroma_simple.py` | ChromaDB persistent vector-store example |

Run examples from the repository root. Most example scripts import `.env` through
`python-dotenv`.

## Project Structure

```text
Agentic_ai_project/
├── ai_assistent.py          # Interactive assistant entry point
├── rag.py                   # RAG retrieval and vector-cache implementation
├── tools.py                 # Tool definitions and dispatch
├── chunk_search.py          # Chunk-search demonstration
├── doc_search.py            # Document-search demonstration
├── requirements.txt         # Declared Python dependencies
├── .env                     # Local runtime configuration (not committed)
├── .gitignore
├── knowledge_base/
│   ├── *.txt                # TechNova policy and documentation
│   └── vector_store.json    # Generated embedding cache
├── utilities/
│   └── utils.py             # Debug logging
└── code_snippets/
    └── *.py                 # API, retrieval, and framework experiments
```

## Knowledge Base Content

The repository currently includes sample TechNova documentation for:

- leave policy
- hiring process
- HR policies
- medical insurance
- travel expenses
- RCA submissions
- technical documentation

These are sample/domain-specific documents and do not represent real legal,
employment, or medical advice.

## Testing

This project does not currently include an automated test suite or test runner
configuration. Validation is primarily manual:

```powershell
python code_snippets/test_embedding.py
python chunk_search.py
python ai_assistent.py
```

For example retrieval, confirm that:

- Ollama embeddings are reachable
- the vector store is created or loaded
- expected source files appear in top results
- weather and time tools execute successfully

## Known Limitations

- The terminal chat loop is stateful only within the current process.
- The vector store is a local JSON file; there is no metadata database or versioning.
- Retrieval uses simple blank-line chunking and brute-force cosine similarity.
- Cached embeddings are not automatically invalidated when knowledge-base files
  change.
- The implementation reads only `.txt` knowledge-base files.
- Knowledge-base answers depend on retrieval quality and local model behavior.
- Weather data comes from the external wttr.in service.
- Ollama must run at the configured `base_url`.
- No authentication or authorization is implemented for the terminal interface.
- `tools.py` contains an import/name mismatch (`search_documentscm`) that prevents
  it from loading until corrected to import `search_documents` from `rag`.
- `requirements.txt` omits several imports used by the application, including NumPy,
  Requests, python-dotenv, and ChromaDB.
- The project is primarily experimental and has no automated CI, test suite, or
  production server.
