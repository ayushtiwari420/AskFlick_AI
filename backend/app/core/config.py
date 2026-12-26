from functools import lru_cache
from pathlib import Path
from typing import Annotated, Literal

from pydantic import Field, field_validator, model_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict

BACKEND_DIR = Path(__file__).resolve().parents[2]
PROJECT_ROOT = BACKEND_DIR.parent
DEFAULT_STORAGE_DIR = BACKEND_DIR / "storage"
DEFAULT_OLLAMA_BASE_URL = "http://localhost:11434/v1"
DEFAULT_CORS_ORIGINS = [
    "http://localhost:5173",
    "http://127.0.0.1:5173",
]

ProviderType = Literal["ollama", "vllm", "openai", "openai_compatible"]
RetrievalModeType = Literal["auto", "dense", "lexical", "hybrid"]
ChunkingStrategyType = Literal["recursive", "parent_child", "semantic"]


def _clean_optional_str(value: object) -> str | None:
    if value is None:
        return None
    if isinstance(value, str):
        stripped = value.strip()
        return stripped if stripped else None
    return str(value).strip() or None


class Settings(BaseSettings):
    """Centralized, provider-independent backend configuration."""

    model_config = SettingsConfigDict(
        env_file=str(PROJECT_ROOT / ".env"),
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # Application & cloud readiness
    APP_ENV: str = Field(default="development")
    STORAGE_DIR: Path = Field(default=DEFAULT_STORAGE_DIR)
    CORS_ORIGINS: Annotated[list[str], NoDecode] = Field(
        default_factory=lambda: list(DEFAULT_CORS_ORIGINS)
    )

    # LLM inference configuration
    LLM_PROVIDER: ProviderType = Field(default="ollama")
    LLM_BASE_URL: str | None = Field(default=None)
    LLM_API_KEY: str | None = Field(default=None)
    LLM_MODEL: str | None = Field(default=None)
    LLM_TIMEOUT: float = Field(default=300.0, gt=0)

    # Agentic RAG inference configuration (preserves traditional LLM_MODEL)
    AGENT_LLM_MODEL: str = Field(default="nvidia/nemotron-3.5-super-vl:free")
    AGENT_LLM_TIMEOUT: float = Field(default=30.0, gt=0)
    AGENT_EXECUTION_DEADLINE_SECONDS: float = Field(default=90.0, gt=0)
    AGENT_MAX_ITERATIONS: int = Field(default=6, ge=1, le=20)
    AGENT_MAX_TOOL_CALLS: int = Field(default=8, ge=1, le=30)

    # Agentic RAG persistent memory (LangGraph SQLite checkpointing)
    AGENT_MEMORY_ENABLED: bool = Field(default=True)
    AGENT_CHECKPOINT_DB_PATH: Path | None = Field(default=None)

    # Agentic RAG context engineering & incremental summarization
    AGENT_CONTEXT_MANAGEMENT_ENABLED: bool = Field(default=True)
    AGENT_CONTEXT_WINDOW_TOKENS: int = Field(default=32768, ge=512)
    AGENT_CONTEXT_MAX_INPUT_TOKENS: int = Field(default=24576, ge=256)
    AGENT_RESERVED_OUTPUT_TOKENS: int = Field(default=2048, ge=128)
    AGENT_SUMMARY_TRIGGER_TOKENS: int = Field(default=12000, ge=128)
    AGENT_SUMMARY_MAX_TOKENS: int = Field(default=800, ge=64)
    AGENT_RECENT_TURNS: int = Field(default=4, ge=1)
    AGENT_MAX_SUMMARY_CALLS_PER_RUN: int = Field(default=2, ge=0)
    AGENT_TOKEN_SAFETY_MARGIN_RATIO: float = Field(default=0.10, ge=0.0, le=0.5)

    # Embedding inference configuration (independent from LLM)
    EMBEDDING_PROVIDER: ProviderType = Field(default="ollama")
    EMBEDDING_BASE_URL: str | None = Field(default=None)
    EMBEDDING_API_KEY: str | None = Field(default=None)
    EMBEDDING_MODEL: str | None = Field(default=None)
    EMBEDDING_TIMEOUT: float = Field(default=120.0, gt=0)

    # Advanced RAG retrieval configuration (preserves dense retrieval by default)
    RETRIEVAL_MODE: RetrievalModeType = Field(default="dense")
    HYBRID_SEARCH_ENABLED: bool = Field(default=False)
    LEXICAL_SEARCH_ENABLED: bool = Field(default=False)
    RERANKING_ENABLED: bool = Field(default=False)
    RERANKER_MODEL: str = Field(default="cross-encoder/ms-marco-MiniLM-L6-v2")
    RERANKER_DEVICE: str = Field(default="cpu")
    RERANKER_MAX_LENGTH: int = Field(default=512, ge=64, le=2048)
    RERANKER_BATCH_SIZE: int = Field(default=16, ge=1, le=128)
    RETRIEVAL_CANDIDATE_K: int = Field(default=20, ge=1, le=200)
    RETRIEVAL_FINAL_TOP_K: int = Field(default=5, ge=1, le=50)
    RRF_RANK_CONSTANT: int = Field(default=60, ge=1, le=1000)
    RRF_LEXICAL_WEIGHT: float = Field(default=1.0, ge=0.0, le=10.0)
    RRF_DENSE_WEIGHT: float = Field(default=1.0, ge=0.0, le=10.0)

    # Query transformation configuration
    QUERY_REWRITING_ENABLED: bool = Field(default=False)
    MULTI_QUERY_ENABLED: bool = Field(default=False)
    QUERY_DECOMPOSITION_ENABLED: bool = Field(default=False)
    HYDE_ENABLED: bool = Field(default=False)
    MAX_QUERY_VARIATIONS: int = Field(default=3, ge=1, le=6)

    # Advanced chunking configuration
    CHUNKING_STRATEGY: ChunkingStrategyType = Field(default="recursive")
    PARENT_CHUNK_SIZE: int = Field(default=1200, ge=200, le=8000)
    PARENT_CHUNK_OVERLAP: int = Field(default=150, ge=0, le=2000)
    CHILD_CHUNK_SIZE: int = Field(default=300, ge=50, le=2000)
    CHILD_CHUNK_OVERLAP: int = Field(default=50, ge=0, le=500)
    SEMANTIC_CHUNKING_THRESHOLD: float = Field(default=0.75, ge=0.0, le=1.0)

    # Legacy environment variable aliases for backward compatibility
    base_url: str | None = Field(default=None)
    API_KEY: str | None = Field(default=None)
    model_name: str | None = Field(default=None)
    EMBED_MODEL: str | None = Field(default=None)

    @field_validator("APP_ENV", mode="before")
    @classmethod
    def _normalize_app_env(cls, value: object) -> str:
        cleaned = _clean_optional_str(value)
        return cleaned.lower() if cleaned else "development"

    @field_validator("LLM_PROVIDER", "EMBEDDING_PROVIDER", mode="before")
    @classmethod
    def _normalize_provider(cls, value: object) -> str:
        cleaned = _clean_optional_str(value)
        return cleaned.lower() if cleaned else "ollama"

    @field_validator("CORS_ORIGINS", mode="before")
    @classmethod
    def _parse_cors_origins(cls, value: object) -> list[str]:
        if value is None or value == "":
            return list(DEFAULT_CORS_ORIGINS)
        if isinstance(value, str):
            origins = [item.strip() for item in value.split(",") if item.strip()]
            return origins or list(DEFAULT_CORS_ORIGINS)
        if isinstance(value, (list, tuple, set)):
            origins = [str(item).strip() for item in value if str(item).strip()]
            return origins or list(DEFAULT_CORS_ORIGINS)
        raise ValueError("CORS_ORIGINS must be a comma-separated string or list of origins.")

    @field_validator("STORAGE_DIR", mode="before")
    @classmethod
    def _resolve_storage_dir(cls, value: object) -> Path:
        if value is None or (isinstance(value, str) and not value.strip()):
            return DEFAULT_STORAGE_DIR
        path = Path(str(value).strip()).expanduser()
        if not path.is_absolute():
            path = (BACKEND_DIR / path).resolve()
        return path

    @field_validator("AGENT_CHECKPOINT_DB_PATH", mode="before")
    @classmethod
    def _resolve_checkpoint_db_path(cls, value: object) -> Path | None:
        if value is None or (isinstance(value, str) and not value.strip()):
            return None
        path = Path(str(value).strip()).expanduser()
        if not path.is_absolute():
            path = (BACKEND_DIR / path).resolve()
        return path

    @field_validator("RETRIEVAL_MODE", mode="before")
    @classmethod
    def _normalize_retrieval_mode(cls, value: object) -> str:
        cleaned = _clean_optional_str(value)
        return cleaned.lower() if cleaned else "dense"

    @field_validator("CHUNKING_STRATEGY", mode="before")
    @classmethod
    def _normalize_chunking_strategy(cls, value: object) -> str:
        cleaned = _clean_optional_str(value)
        return cleaned.lower() if cleaned else "recursive"

    @field_validator(
        "LLM_BASE_URL",
        "LLM_API_KEY",
        "LLM_MODEL",
        "AGENT_LLM_MODEL",
        "EMBEDDING_BASE_URL",
        "EMBEDDING_API_KEY",
        "EMBEDDING_MODEL",
        "RERANKER_MODEL",
        "RERANKER_DEVICE",
        "base_url",
        "API_KEY",
        "model_name",
        "EMBED_MODEL",
        mode="before",
    )
    @classmethod
    def _strip_optional_strings(cls, value: object) -> str | None:
        return _clean_optional_str(value)

    @staticmethod
    def _validate_http_url(url: str, field_name: str) -> str:
        normalized = url.rstrip("/")
        if not (normalized.startswith("http://") or normalized.startswith("https://")):
            raise ValueError(f"{field_name} must start with 'http://' or 'https://'.")
        return normalized

    @model_validator(mode="after")
    def _apply_fallbacks_and_validate(self) -> "Settings":
        # Resolve LLM settings with backward-compatible fallbacks
        llm_base_url = self.LLM_BASE_URL or self.base_url
        if not llm_base_url and self.LLM_PROVIDER == "ollama":
            llm_base_url = DEFAULT_OLLAMA_BASE_URL
        if not llm_base_url:
            raise ValueError(
                "LLM_BASE_URL (or legacy base_url) is required for the configured LLM_PROVIDER."
            )
        self.LLM_BASE_URL = self._validate_http_url(llm_base_url, "LLM_BASE_URL")

        llm_api_key = self.LLM_API_KEY or self.API_KEY
        if not llm_api_key:
            if self.LLM_PROVIDER == "ollama":
                llm_api_key = "ollama"
            else:
                raise ValueError(
                    "LLM_API_KEY (or legacy API_KEY) is required for non-local LLM providers."
                )
        self.LLM_API_KEY = llm_api_key

        llm_model = self.LLM_MODEL or self.model_name
        if not llm_model:
            raise ValueError("LLM_MODEL (or legacy model_name) is required.")
        self.LLM_MODEL = llm_model

        # Resolve Embedding settings independently, with safe fallbacks for local setups
        emb_base_url = self.EMBEDDING_BASE_URL or self.base_url
        if not emb_base_url:
            if self.EMBEDDING_PROVIDER == "ollama":
                emb_base_url = DEFAULT_OLLAMA_BASE_URL
            elif self.EMBEDDING_PROVIDER == self.LLM_PROVIDER:
                emb_base_url = self.LLM_BASE_URL
        if not emb_base_url:
            raise ValueError(
                "EMBEDDING_BASE_URL is required when EMBEDDING_PROVIDER is not 'ollama'."
            )
        self.EMBEDDING_BASE_URL = self._validate_http_url(
            emb_base_url, "EMBEDDING_BASE_URL"
        )

        emb_api_key = self.EMBEDDING_API_KEY or self.API_KEY
        if not emb_api_key:
            if self.EMBEDDING_PROVIDER == "ollama":
                emb_api_key = "ollama"
            elif self.EMBEDDING_PROVIDER == self.LLM_PROVIDER:
                emb_api_key = self.LLM_API_KEY
        if not emb_api_key:
            raise ValueError(
                "EMBEDDING_API_KEY is required for non-local embedding providers."
            )
        self.EMBEDDING_API_KEY = emb_api_key

        emb_model = self.EMBEDDING_MODEL or self.EMBED_MODEL
        if not emb_model:
            raise ValueError("EMBEDDING_MODEL (or legacy EMBED_MODEL) is required.")
        self.EMBEDDING_MODEL = emb_model

        if self.AGENT_CHECKPOINT_DB_PATH is None:
            self.AGENT_CHECKPOINT_DB_PATH = self.STORAGE_DIR / "agent_checkpoints.db"

        if self.AGENT_RESERVED_OUTPUT_TOKENS >= self.AGENT_CONTEXT_WINDOW_TOKENS:
            raise ValueError(
                "AGENT_RESERVED_OUTPUT_TOKENS must be smaller than AGENT_CONTEXT_WINDOW_TOKENS."
            )
        max_allowed_input = self.AGENT_CONTEXT_WINDOW_TOKENS - self.AGENT_RESERVED_OUTPUT_TOKENS
        if self.AGENT_CONTEXT_MAX_INPUT_TOKENS > max_allowed_input:
            raise ValueError(
                "AGENT_CONTEXT_MAX_INPUT_TOKENS must not exceed "
                "AGENT_CONTEXT_WINDOW_TOKENS - AGENT_RESERVED_OUTPUT_TOKENS."
            )
        if self.AGENT_SUMMARY_MAX_TOKENS >= self.AGENT_CONTEXT_MAX_INPUT_TOKENS:
            raise ValueError(
                "AGENT_SUMMARY_MAX_TOKENS must be smaller than AGENT_CONTEXT_MAX_INPUT_TOKENS."
            )
        if self.AGENT_SUMMARY_TRIGGER_TOKENS > self.AGENT_CONTEXT_MAX_INPUT_TOKENS:
            raise ValueError(
                "AGENT_SUMMARY_TRIGGER_TOKENS must not exceed AGENT_CONTEXT_MAX_INPUT_TOKENS."
            )

        if self.RETRIEVAL_CANDIDATE_K < self.RETRIEVAL_FINAL_TOP_K:
            raise ValueError(
                "RETRIEVAL_CANDIDATE_K must be greater than or equal to RETRIEVAL_FINAL_TOP_K."
            )
        if self.CHILD_CHUNK_SIZE >= self.PARENT_CHUNK_SIZE:
            raise ValueError(
                "CHILD_CHUNK_SIZE must be smaller than PARENT_CHUNK_SIZE."
            )
        if self.CHILD_CHUNK_OVERLAP >= self.CHILD_CHUNK_SIZE:
            raise ValueError(
                "CHILD_CHUNK_OVERLAP must be smaller than CHILD_CHUNK_SIZE."
            )
        if self.PARENT_CHUNK_OVERLAP >= self.PARENT_CHUNK_SIZE:
            raise ValueError(
                "PARENT_CHUNK_OVERLAP must be smaller than PARENT_CHUNK_SIZE."
            )

        return self


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached application settings instance."""
    return Settings()


def clear_settings_cache() -> None:
    """Clear cached settings (intended for tests)."""
    get_settings.cache_clear()


settings = get_settings()
