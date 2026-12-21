"""Standalone diagnostic script: single OpenRouter inference request with retries disabled."""

from __future__ import annotations

import logging
import sys
import time
from pathlib import Path

from langchain_core.messages import HumanMessage

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.core.config import get_settings  # noqa: E402
from app.core.errors import extract_http_status, translate_provider_error  # noqa: E402
from app.core.model_clients import create_agent_chat_model  # noqa: E402

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("diag_openrouter_once")


def main() -> int:
    cfg = get_settings()
    chat_model = create_agent_chat_model(cfg)
    sdk_cfg = chat_model.client.sdk_configuration

    logger.info(
        "DIAG: Starting single request | model=%s | timeout_ms=%s | retry_strategy=%s",
        chat_model.model_name,
        sdk_cfg.timeout_ms,
        getattr(sdk_cfg.retry_config, "strategy", None),
    )

    start = time.perf_counter()
    try:
        response = chat_model.invoke([HumanMessage(content="Reply with: OK")])
        elapsed_ms = round((time.perf_counter() - start) * 1000, 2)
        logger.info(
            "DIAG: Request succeeded | duration_ms=%.2f | reply=%r",
            elapsed_ms,
            (response.content or "").strip()[:120],
        )
        return 0
    except Exception as exc:
        elapsed_ms = round((time.perf_counter() - start) * 1000, 2)
        translated = translate_provider_error(exc, operation="diagnostic inference")
        logger.error(
            "DIAG: Request failed | exception_type=%s | http_status=%s | mapped_status=%d | duration_ms=%.2f | message=%s",
            type(exc).__name__,
            extract_http_status(exc),
            translated.status_code,
            elapsed_ms,
            translated.message,
        )
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
