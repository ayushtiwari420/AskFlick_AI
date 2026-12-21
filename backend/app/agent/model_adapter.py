import logging

from openai import OpenAI

from app.core.config import settings
from app.core.errors import ModelResponseError, ModelServiceError, translate_openai_error
from app.core.model_clients import get_llm_client

logger = logging.getLogger(__name__)


class ModelAdapter:
    """Provider-independent synchronous model adapter for agent orchestration."""

    def __init__(
        self,
        client: OpenAI | None = None,
        model_name: str | None = None,
    ) -> None:
        self._client = client
        self._model_name = model_name

    @property
    def client(self) -> OpenAI:
        return self._client or get_llm_client()

    @property
    def model_name(self) -> str:
        return self._model_name or settings.LLM_MODEL

    def generate(
        self,
        messages: list[dict],
        temperature: float = 0.2,
    ) -> str:
        if not messages:
            raise ValueError("Messages cannot be empty.")

        model = self.model_name

        try:
            response = self.client.chat.completions.create(
                model=model,
                messages=messages,
                temperature=temperature,
            )
            choices = getattr(response, "choices", None)
            if not choices:
                raise ModelResponseError("Model returned no completion choices.")
            choice = choices[0]
            if getattr(choice, "finish_reason", None) == "length":
                raise ModelResponseError("Model response was truncated before completion.")
            message = getattr(choice, "message", None)
            answer = getattr(message, "content", None) if message is not None else None
            if not isinstance(answer, str) or not answer.strip():
                raise ModelResponseError("Model returned an empty response.")

            logger.info("AGENT MODEL: Response generated using %s", model)
            return answer.strip()

        except ModelServiceError:
            raise
        except Exception as exc:
            translated = translate_openai_error(exc, operation="agent completion")
            logger.error("AGENT MODEL: Request failed (%s)", translated.error_type)
            raise translated from exc
