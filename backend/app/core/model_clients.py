"""Reusable OpenAI-compatible client management for LLM and embedding providers."""

import logging
from typing import TYPE_CHECKING

from openai import AsyncOpenAI, OpenAI

from app.core.config import Settings, get_settings

if TYPE_CHECKING:
    from langchain_openrouter import ChatOpenRouter

logger = logging.getLogger(__name__)

DEFAULT_AGENT_FREE_MODEL = "nvidia/nemotron-3.5-super-vl:free"

_llm_client: OpenAI | None = None
_async_llm_client: AsyncOpenAI | None = None
_embedding_client: OpenAI | None = None
_agent_chat_model: "ChatOpenRouter | None" = None


def create_llm_client(cfg: Settings | None = None) -> OpenAI:
    active = cfg or get_settings()
    extra_headers = (
        {"X-Title": "AskFlick"}
        if "openrouter.ai" in (active.LLM_BASE_URL or "")
        else None
    )
    return OpenAI(
        base_url=active.LLM_BASE_URL,
        api_key=active.LLM_API_KEY,
        timeout=active.LLM_TIMEOUT,
        max_retries=0,
        default_headers=extra_headers,
    )


def create_async_llm_client(cfg: Settings | None = None) -> AsyncOpenAI:
    active = cfg or get_settings()
    extra_headers = (
        {"X-Title": "AskFlick"}
        if "openrouter.ai" in (active.LLM_BASE_URL or "")
        else None
    )
    return AsyncOpenAI(
        base_url=active.LLM_BASE_URL,
        api_key=active.LLM_API_KEY,
        timeout=active.LLM_TIMEOUT,
        max_retries=0,
        default_headers=extra_headers,
    )


def create_embedding_client(cfg: Settings | None = None) -> OpenAI:
    active = cfg or get_settings()
    return OpenAI(
        base_url=active.EMBEDDING_BASE_URL,
        api_key=active.EMBEDDING_API_KEY,
        timeout=active.EMBEDDING_TIMEOUT,
        max_retries=0,
    )


def resolve_agent_model_name(cfg: Settings | None = None) -> str:
    """Resolve a server-controlled free OpenRouter model for Agentic RAG."""
    active = cfg or get_settings()
    for candidate in (active.AGENT_LLM_MODEL, active.LLM_MODEL):
        if not candidate:
            continue
        cleaned = candidate.strip()
        if cleaned == "openrouter/free" or cleaned.endswith(":free"):
            return cleaned
    return DEFAULT_AGENT_FREE_MODEL


def create_agent_chat_model(
    cfg: Settings | None = None,
    *,
    model_name_override: str | None = None,
    temperature: float = 0.0,
) -> "ChatOpenRouter":
    """
    Create a ChatOpenRouter instance from centralized settings.
    Converts seconds to milliseconds (ChatOpenRouter.request_timeout expects ms)
    and explicitly disables SDK-level retries to prevent multi-minute backoff hangs.
    """
    from langchain_openrouter import ChatOpenRouter
    from openrouter.utils.retries import BackoffStrategy, RetryConfig

    active = cfg or get_settings()
    model_name = model_name_override or resolve_agent_model_name(active)
    timeout_seconds = active.AGENT_LLM_TIMEOUT
    timeout_ms = max(1, int(round(timeout_seconds * 1000)))

    chat_model = ChatOpenRouter(
        model=model_name,
        api_key=active.LLM_API_KEY,
        request_timeout=timeout_ms,
        temperature=float(temperature),
        max_tokens=2048,
        max_retries=0,
    )

    # langchain-openrouter omits retry_config when max_retries == 0, which causes
    # the underlying openrouter SDK to fall back to a 3600s backoff loop.
    # Explicitly force strategy="none" so timeouts and 429/5xx fail fast.
    sdk_config = getattr(getattr(chat_model, "client", None), "sdk_configuration", None)
    if sdk_config is not None:
        sdk_config.retry_config = RetryConfig(
            strategy="none",
            backoff=BackoffStrategy(
                initial_interval=0,
                max_interval=0,
                exponent=1.0,
                max_elapsed_time=0,
            ),
            retry_connection_errors=False,
        )

    logger.info(
        "Agent ChatOpenRouter created | model=%s | timeout_ms=%d | retry_strategy=none",
        model_name,
        timeout_ms,
    )
    return chat_model


def get_agent_chat_model(cfg: Settings | None = None) -> "ChatOpenRouter":
    """Return the shared ChatOpenRouter instance for Agentic RAG."""
    global _agent_chat_model
    if _agent_chat_model is None or cfg is not None:
        model = create_agent_chat_model(cfg)
        if cfg is None:
            _agent_chat_model = model
        return model
    return _agent_chat_model


def init_model_clients(cfg: Settings | None = None) -> None:
    """Initialize or refresh shared synchronous and asynchronous model clients."""
    global _llm_client, _async_llm_client, _embedding_client, _agent_chat_model
    active = cfg or get_settings()

    _llm_client = create_llm_client(active)
    _async_llm_client = create_async_llm_client(active)
    _embedding_client = create_embedding_client(active)
    _agent_chat_model = create_agent_chat_model(active)

    logger.info(
        "Model clients initialized | llm_provider=%s llm_model=%s | agent_model=%s | embedding_provider=%s embedding_model=%s",
        active.LLM_PROVIDER,
        active.LLM_MODEL,
        resolve_agent_model_name(active),
        active.EMBEDDING_PROVIDER,
        active.EMBEDDING_MODEL,
    )


def get_llm_client() -> OpenAI:
    global _llm_client
    if _llm_client is None:
        _llm_client = create_llm_client()
    return _llm_client


def get_async_llm_client() -> AsyncOpenAI:
    global _async_llm_client
    if _async_llm_client is None:
        _async_llm_client = create_async_llm_client()
    return _async_llm_client


def get_embedding_client() -> OpenAI:
    global _embedding_client
    if _embedding_client is None:
        _embedding_client = create_embedding_client()
    return _embedding_client


async def close_model_clients() -> None:
    """Close shared model clients cleanly during application shutdown."""
    global _llm_client, _async_llm_client, _embedding_client, _agent_chat_model

    if _async_llm_client is not None:
        try:
            await _async_llm_client.close()
        except Exception:
            logger.warning("Failed to close async LLM client cleanly", exc_info=True)
        finally:
            _async_llm_client = None

    for name, client_obj in (
        ("sync LLM", _llm_client),
        ("embedding", _embedding_client),
    ):
        if client_obj is not None:
            try:
                client_obj.close()
            except Exception:
                logger.warning("Failed to close %s client cleanly", name, exc_info=True)

    if _agent_chat_model is not None:
        sdk_cfg = getattr(getattr(_agent_chat_model, "client", None), "sdk_configuration", None)
        if sdk_cfg is not None:
            sync_http = getattr(sdk_cfg, "client", None)
            if sync_http is not None and hasattr(sync_http, "close"):
                try:
                    sync_http.close()
                except Exception:
                    logger.warning("Failed to close agent sync HTTP client cleanly", exc_info=True)
            async_http = getattr(sdk_cfg, "async_client", None)
            if async_http is not None and hasattr(async_http, "aclose"):
                try:
                    await async_http.aclose()
                except Exception:
                    logger.warning("Failed to close agent async HTTP client cleanly", exc_info=True)

    _llm_client = None
    _embedding_client = None
    _agent_chat_model = None
