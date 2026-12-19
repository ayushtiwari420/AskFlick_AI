import json
import sqlite3
import time

from contextlib import closing
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from app.services.document_registry import DB_PATH, STORAGE_DIR
from app.services.vector_store import (
    client as chroma_client,
    STORAGE_PATH
)
from app.services.llm_service import BASE_URL, MODEL_NAME
from app.services.document_health import inspect_document_health
from datetime import datetime, timezone


def check_sqlite_health():
    start_time = time.perf_counter()

    required_tables = {
        "documents",
        "conversations",
        "messages"
    }

    try:
        if not DB_PATH.is_file():
            return {
                "status": "unhealthy",
                "message": "SQLite database file not found"
            }

        database_uri = f"file:{DB_PATH.as_posix()}?mode=ro"

        with closing(sqlite3.connect(
            database_uri,
            uri=True,
            timeout=2
        )) as conn:

            conn.execute("SELECT 1").fetchone()

            rows = conn.execute("""
                SELECT name
                FROM sqlite_master
                WHERE type = 'table'
            """).fetchall()

            existing_tables = {
                row[0] for row in rows
            }
            
        missing_tables = required_tables - existing_tables

        latency_ms = round(
            (time.perf_counter() - start_time) * 1000,
            2
        )

        if missing_tables:
            return {
                "status": "unhealthy",
                "message": "Required database tables are missing",
                "missing_tables": sorted(missing_tables),
                "latency_ms": latency_ms
            }

        return {
            "status": "healthy",
            "message": "SQLite registry accessible",
            "latency_ms": latency_ms
        }

    except sqlite3.Error:
        return {
            "status": "unhealthy",
            "message": "SQLite database connection failed"
        }


def check_chromadb_health():
    import time

    start_time = time.perf_counter()

    try:
        # Verify persistent storage exists.
        if not STORAGE_PATH.is_dir():
            return {
                "status": "unhealthy",
                "message": "ChromaDB storage directory not found"
            }

        # Retrieve the existing collection.
        # Do not create a new collection during health checks.
        chroma_collection = chroma_client.get_collection(
            name="knowledge_base"
        )

        # Read-only operation to verify collection access.
        total_chunks = chroma_collection.count()

        latency_ms = round(
            (time.perf_counter() - start_time) * 1000,
            2
        )

        return {
            "status": "healthy",
            "message": "ChromaDB collection accessible",
            "collection": "knowledge_base",
            "total_chunks": total_chunks,
            "latency_ms": latency_ms
        }

    except Exception:
        return {
            "status": "unhealthy",
            "message": "ChromaDB connection or collection check failed"
        }



def check_ollama_health():
    start_time = time.perf_counter()

    # Convert OpenAI-compatible URL into Ollama native API URL.
    base_url = BASE_URL.rstrip("/")

    if base_url.endswith("/v1"):
        base_url = base_url[:-3]

    tags_url = f"{base_url}/api/tags"

    request = Request(
        tags_url,
        headers={"Accept": "application/json"},
        method="GET"
    )

    try:
        with urlopen(request, timeout=3) as response:
            if response.status != 200:
                return {
                    "status": "unhealthy",
                    "message": "Ollama server returned an unexpected status"
                }

            payload = json.loads(response.read())

        models = payload.get("models", [])

        available_models = {
            model.get("name") or model.get("model")
            for model in models
        }

        latency_ms = round(
            (time.perf_counter() - start_time) * 1000,
            2
        )

        if MODEL_NAME not in available_models:
            return {
                "status": "unhealthy",
                "message": "Configured model is unavailable",
                "model": MODEL_NAME,
                "available_models": sorted(
                    model for model in available_models if model
                ),
                "latency_ms": latency_ms
            }

        return {
            "status": "healthy",
            "message": "Ollama service available",
            "provider": "ollama",
            "model": MODEL_NAME,
            "latency_ms": latency_ms
        }

    except HTTPError:
        return {
            "status": "unhealthy",
            "message": "Ollama returned an HTTP error"
        }

    except (URLError, TimeoutError, OSError):
        return {
            "status": "unhealthy",
            "message": "Ollama server is unavailable or timed out"
        }

    except (json.JSONDecodeError, ValueError):
        return {
            "status": "unhealthy",
            "message": "Ollama returned an invalid response"
        }



def check_document_integrity():
    try:
        report = inspect_document_health()

        summary = report["summary"]

        return {
            "status": report["status"],
            "message": (
                "Document storage is consistent"
                if report["status"] == "healthy"
                else "Document integrity issues detected"
            ),
            "total_documents": summary["total_registered_documents"],
            "indexed_documents": summary["total_indexed_documents"],
            "failed_documents": summary["total_failed_documents"],
            "integrity_issues": summary["total_issues"],
            "issues": report["issues"]
        }

    except Exception:
        return {
            "status": "unhealthy",
            "message": "Document integrity inspection failed"
        }



def check_storage_health():
    try:
        database_path = STORAGE_DIR / "documents.db"
        chroma_path = STORAGE_DIR / "chroma_db"

        if not STORAGE_DIR.is_dir():
            return {
                "status": "unhealthy",
                "message": "Storage directory not found"
            }

        if not database_path.is_file():
            return {
                "status": "unhealthy",
                "message": "SQLite database file not found"
            }

        if not chroma_path.is_dir():
            return {
                "status": "unhealthy",
                "message": "ChromaDB storage directory not found"
            }

        sqlite_size = database_path.stat().st_size

        chroma_size = sum(
            file.stat().st_size
            for file in chroma_path.rglob("*")
            if file.is_file()
        )

        pdf_size = sum(
            file.stat().st_size
            for file in STORAGE_DIR.glob("*.pdf")
            if file.is_file()
        )

        total_size = sqlite_size + chroma_size + pdf_size

        return {
            "status": "healthy",
            "sqlite_size_bytes": sqlite_size,
            "chromadb_size_bytes": chroma_size,
            "pdf_storage_size_bytes": pdf_size,
            "total_storage_size_bytes": total_size
        }

    except OSError:
        return {
            "status": "unhealthy",
            "message": "Unable to inspect storage usage"
        }
        


def get_system_health():
    services = {
        "sqlite": check_sqlite_health(),
        "chromadb": check_chromadb_health(),
        "ollama": check_ollama_health()
    }

    document_integrity = check_document_integrity()
    storage = check_storage_health()

    components = [
        *services.values(),
        document_integrity,
        storage
    ]

    statuses = {
        component.get("status")
        for component in components
    }

    if "unhealthy" in statuses:
        overall_status = "unhealthy"
    elif "degraded" in statuses:
        overall_status = "degraded"
    else:
        overall_status = "healthy"

    return {
        "status": overall_status,
        "last_checked": datetime.now(
            timezone.utc
        ).isoformat(),
        "services": services,
        "document_integrity": document_integrity,
        "storage": storage
    }