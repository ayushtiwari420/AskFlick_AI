from contextlib import closing
from datetime import datetime, timezone
import json
import sqlite3
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from app.core.config import settings
from app.services.document_health import inspect_document_health
from app.services.document_registry import DB_PATH, STORAGE_DIR
from app.services.vector_store import STORAGE_PATH, client as chroma_client


def check_sqlite_health() -> dict:
    start_time = time.perf_counter()

    required_tables = {
        "documents",
        "conversations",
        "messages",
    }

    try:
        if not DB_PATH.is_file():
            return {
                "status": "unhealthy",
                "message": "SQLite database file not found",
            }

        database_uri = f"file:{DB_PATH.as_posix()}?mode=ro"

        with closing(
            sqlite3.connect(
                database_uri,
                uri=True,
                timeout=2,
            )
        ) as conn:
            conn.execute("SELECT 1").fetchone()

            rows = conn.execute(
                """
                SELECT name
                FROM sqlite_master
                WHERE type = 'table'
                """
            ).fetchall()

            existing_tables = {row[0] for row in rows}

        missing_tables = required_tables - existing_tables
        latency_ms = round((time.perf_counter() - start_time) * 1000, 2)

        if missing_tables:
            return {
                "status": "unhealthy",
                "message": "Required database tables are missing",
                "missing_tables": sorted(missing_tables),
                "latency_ms": latency_ms,
            }

        return {
            "status": "healthy",
            "message": "SQLite registry accessible",
            "latency_ms": latency_ms,
        }

    except sqlite3.Error:
        return {
            "status": "unhealthy",
            "message": "SQLite database connection failed",
        }


def check_chromadb_health() -> dict:
    start_time = time.perf_counter()

    try:
        if not STORAGE_PATH.is_dir():
            return {
                "status": "unhealthy",
                "message": "ChromaDB storage directory not found",
            }

        chroma_collection = chroma_client.get_collection(name="knowledge_base")
        total_chunks = chroma_collection.count()
        latency_ms = round((time.perf_counter() - start_time) * 1000, 2)

        return {
            "status": "healthy",
            "message": "ChromaDB collection accessible",
            "collection": "knowledge_base",
            "total_chunks": total_chunks,
            "latency_ms": latency_ms,
        }

    except Exception:
        return {
            "status": "unhealthy",
            "message": "ChromaDB connection or collection check failed",
        }


def _check_ollama_provider(
    *,
    base_url: str,
    model_name: str,
    timeout: float = 3.0,
) -> dict:
    start_time = time.perf_counter()

    root_url = base_url.rstrip("/")
    if root_url.endswith("/v1"):
        root_url = root_url[:-3]

    tags_url = f"{root_url}/api/tags"
    request = Request(
        tags_url,
        headers={"Accept": "application/json"},
        method="GET",
    )

    try:
        with urlopen(request, timeout=timeout) as response:
            if response.status != 200:
                return {
                    "status": "unhealthy",
                    "available": False,
                    "ready": False,
                    "provider": "ollama",
                    "model": model_name,
                    "message": "Ollama server returned an unexpected status",
                }

            payload = json.loads(response.read())

        models = payload.get("models", [])
        available_models = {
            model.get("name") or model.get("model")
            for model in models
            if isinstance(model, dict)
        }
        latency_ms = round((time.perf_counter() - start_time) * 1000, 2)

        if model_name not in available_models:
            return {
                "status": "unhealthy",
                "available": True,
                "model_discovered": False,
                "ready": False,
                "inference_readiness": "unavailable",
                "provider": "ollama",
                "model": model_name,
                "available_models": sorted(m for m in available_models if m),
                "latency_ms": latency_ms,
                "message": "Configured model is unavailable",
            }

        return {
            "status": "healthy",
            "available": True,
            "model_discovered": True,
            "ready": True,
            "inference_readiness": "ready",
            "provider": "ollama",
            "model": model_name,
            "latency_ms": latency_ms,
            "message": "Ollama service available",
        }

    except HTTPError:
        return {
            "status": "unhealthy",
            "available": False,
            "ready": False,
            "provider": "ollama",
            "model": model_name,
            "message": "Ollama returned an HTTP error",
        }

    except (URLError, TimeoutError, OSError):
        return {
            "status": "unhealthy",
            "available": False,
            "ready": False,
            "provider": "ollama",
            "model": model_name,
            "message": "Ollama server is unavailable or timed out",
        }

    except (json.JSONDecodeError, ValueError):
        return {
            "status": "unhealthy",
            "available": False,
            "ready": False,
            "provider": "ollama",
            "model": model_name,
            "message": "Ollama returned an invalid response",
        }


def _is_openrouter(base_url: str) -> bool:
    return "openrouter.ai" in base_url.lower()


def _is_openrouter_dynamic_router(base_url: str, model_name: str) -> bool:
    return _is_openrouter(base_url) and model_name in {
        "openrouter/free",
        "openrouter/auto",
    }


def _verify_openrouter_key(
    *,
    base_url: str,
    api_key: str | None,
    timeout: float,
) -> tuple[bool, str | None]:
    """
    Verify OpenRouter API key via GET /auth/key without consuming inference quota.
    Returns (is_valid, error_kind) where error_kind is None | 'auth' | 'unreachable'.
    """
    if not api_key:
        return False, "auth"

    auth_url = f"{base_url.rstrip('/')}/auth/key"
    request = Request(
        auth_url,
        headers={
            "Accept": "application/json",
            "Authorization": f"Bearer {api_key}",
        },
        method="GET",
    )

    try:
        with urlopen(request, timeout=timeout) as response:
            if response.status != 200:
                return False, "unreachable"
            payload = json.loads(response.read())
            if not isinstance(payload, dict) or "data" not in payload:
                return False, "unreachable"
            return True, None
    except HTTPError as exc:
        if exc.code in (401, 403):
            return False, "auth"
        return False, "unreachable"
    except (URLError, TimeoutError, OSError, json.JSONDecodeError, ValueError):
        return False, "unreachable"


def _check_openai_compatible_provider(
    *,
    provider: str,
    base_url: str,
    model_name: str,
    api_key: str | None = None,
    timeout: float = 5.0,
) -> dict:
    start_time = time.perf_counter()
    models_url = f"{base_url.rstrip('/')}/models"
    is_openrouter = _is_openrouter(base_url)
    dynamic_router = _is_openrouter_dynamic_router(base_url, model_name)

    headers = {"Accept": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    request = Request(models_url, headers=headers, method="GET")

    try:
        with urlopen(request, timeout=timeout) as response:
            if response.status != 200:
                return {
                    "status": "unhealthy",
                    "available": False,
                    "model_discovered": False,
                    "ready": False,
                    "inference_readiness": "unavailable",
                    "provider": provider,
                    "model": model_name,
                    "message": f"{provider} returned an unexpected status",
                }
            payload = json.loads(response.read())

        raw_models = payload.get("data", [])
        available_models = {
            item.get("id")
            for item in raw_models
            if isinstance(item, dict) and item.get("id")
        }
        model_discovered = model_name in available_models

        if is_openrouter:
            key_valid, key_err = _verify_openrouter_key(
                base_url=base_url,
                api_key=api_key,
                timeout=timeout,
            )
            latency_ms = round((time.perf_counter() - start_time) * 1000, 2)

            if key_err == "auth":
                return {
                    "status": "unhealthy",
                    "available": True,
                    "model_discovered": model_discovered,
                    "ready": False,
                    "dynamic_router": dynamic_router,
                    "inference_readiness": "unavailable",
                    "provider": provider,
                    "model": model_name,
                    "latency_ms": latency_ms,
                    "message": f"{provider} authentication failed",
                }

            if not model_discovered and not dynamic_router:
                return {
                    "status": "unhealthy",
                    "available": True,
                    "model_discovered": False,
                    "ready": False,
                    "dynamic_router": False,
                    "inference_readiness": "unavailable",
                    "provider": provider,
                    "model": model_name,
                    "latency_ms": latency_ms,
                    "message": "Configured model is unavailable",
                }

            if not key_valid:
                return {
                    "status": "degraded",
                    "available": True,
                    "model_discovered": model_discovered,
                    "ready": False,
                    "dynamic_router": dynamic_router,
                    "inference_readiness": "unverified",
                    "provider": provider,
                    "model": model_name,
                    "latency_ms": latency_ms,
                    "message": (
                        "OpenRouter endpoint available, but key readiness could not be verified"
                    ),
                }

            return {
                "status": "healthy",
                "available": True,
                "model_discovered": model_discovered,
                "ready": True,
                "dynamic_router": dynamic_router,
                "inference_readiness": (
                    "ready_via_router" if dynamic_router else "ready"
                ),
                "provider": provider,
                "model": model_name,
                "latency_ms": latency_ms,
                "message": (
                    "OpenRouter dynamic router authenticated and ready"
                    if dynamic_router
                    else f"{provider} service ready"
                ),
            }

        latency_ms = round((time.perf_counter() - start_time) * 1000, 2)

        if not model_discovered:
            return {
                "status": "unhealthy",
                "available": True,
                "model_discovered": False,
                "ready": False,
                "inference_readiness": "unavailable",
                "provider": provider,
                "model": model_name,
                "available_models": sorted(available_models),
                "latency_ms": latency_ms,
                "message": "Configured model is unavailable",
            }

        return {
            "status": "healthy",
            "available": True,
            "model_discovered": True,
            "ready": True,
            "inference_readiness": "ready",
            "provider": provider,
            "model": model_name,
            "latency_ms": latency_ms,
            "message": f"{provider} service ready",
        }

    except HTTPError as exc:
        if exc.code in (401, 403):
            return {
                "status": "unhealthy",
                "available": True,
                "model_discovered": False,
                "ready": False,
                "inference_readiness": "unavailable",
                "provider": provider,
                "model": model_name,
                "message": f"{provider} authentication failed",
            }
        return {
            "status": "unhealthy",
            "available": False,
            "model_discovered": False,
            "ready": False,
            "inference_readiness": "unavailable",
            "provider": provider,
            "model": model_name,
            "message": f"{provider} returned an HTTP error",
        }

    except (URLError, TimeoutError, OSError):
        return {
            "status": "unhealthy",
            "available": False,
            "model_discovered": False,
            "ready": False,
            "inference_readiness": "unavailable",
            "provider": provider,
            "model": model_name,
            "message": f"{provider} server is unavailable or timed out",
        }

    except (json.JSONDecodeError, ValueError):
        return {
            "status": "unhealthy",
            "available": False,
            "model_discovered": False,
            "ready": False,
            "inference_readiness": "unavailable",
            "provider": provider,
            "model": model_name,
            "message": f"{provider} returned an invalid response",
        }


def check_provider_health(
    *,
    provider: str,
    base_url: str,
    model_name: str,
    api_key: str | None = None,
    timeout: float = 5.0,
) -> dict:
    """Check availability and model readiness for a configured inference provider."""
    if provider == "ollama":
        return _check_ollama_provider(
            base_url=base_url,
            model_name=model_name,
            timeout=min(timeout, 3.0),
        )
    return _check_openai_compatible_provider(
        provider=provider,
        base_url=base_url,
        model_name=model_name,
        api_key=api_key,
        timeout=timeout,
    )


def check_llm_health() -> dict:
    """Check configured LLM inference provider availability and model readiness."""
    return check_provider_health(
        provider=settings.LLM_PROVIDER,
        base_url=settings.LLM_BASE_URL,
        model_name=settings.LLM_MODEL,
        api_key=settings.LLM_API_KEY,
    )


def check_embedding_health() -> dict:
    """Check configured embedding provider availability and model readiness."""
    return check_provider_health(
        provider=settings.EMBEDDING_PROVIDER,
        base_url=settings.EMBEDDING_BASE_URL,
        model_name=settings.EMBEDDING_MODEL,
        api_key=settings.EMBEDDING_API_KEY,
    )


def check_ollama_health() -> dict:
    """Backward-compatible wrapper for legacy callers and Ollama health tests."""
    return _check_ollama_provider(
        base_url=settings.LLM_BASE_URL,
        model_name=settings.LLM_MODEL,
    )


def check_document_integrity() -> dict:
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
            "issues": report["issues"],
        }

    except Exception:
        return {
            "status": "unhealthy",
            "message": "Document integrity inspection failed",
        }


def check_storage_health() -> dict:
    try:
        database_path = STORAGE_DIR / "documents.db"
        chroma_path = STORAGE_DIR / "chroma_db"

        if not STORAGE_DIR.is_dir():
            return {
                "status": "unhealthy",
                "message": "Storage directory not found",
            }

        if not database_path.is_file():
            return {
                "status": "unhealthy",
                "message": "SQLite database file not found",
            }

        if not chroma_path.is_dir():
            return {
                "status": "unhealthy",
                "message": "ChromaDB storage directory not found",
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
            "total_storage_size_bytes": total_size,
        }

    except OSError:
        return {
            "status": "unhealthy",
            "message": "Unable to inspect storage usage",
        }


def get_system_health() -> dict:
    llm_health = check_llm_health()
    embedding_health = check_embedding_health()

    services = {
        "sqlite": check_sqlite_health(),
        "chromadb": check_chromadb_health(),
        "llm": llm_health,
        "embedding": embedding_health,
        # Preserved for existing frontend SystemHealth dashboard & legacy tests
        "ollama": llm_health,
    }

    document_integrity = check_document_integrity()
    storage = check_storage_health()

    components = [
        services["sqlite"],
        services["chromadb"],
        llm_health,
        embedding_health,
        document_integrity,
        storage,
    ]

    statuses = {component.get("status") for component in components}

    if "unhealthy" in statuses:
        overall_status = "unhealthy"
    elif "degraded" in statuses:
        overall_status = "degraded"
    else:
        overall_status = "healthy"

    return {
        "status": overall_status,
        "environment": settings.APP_ENV,
        "last_checked": datetime.now(timezone.utc).isoformat(),
        "services": services,
        "document_integrity": document_integrity,
        "storage": storage,
    }
