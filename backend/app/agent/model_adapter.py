import logging

from app.services.llm_service import (
    client,
    MODEL_NAME
)

logger = logging.getLogger(__name__)


class ModelAdapter:

    def generate(
        self,
        messages: list[dict],
        temperature: float = 0.2
    ) -> str:

        if not messages:
            raise ValueError("Messages cannot be empty.")

        response = client.chat.completions.create(
            model=MODEL_NAME,
            messages=messages,
            temperature=temperature
        )

        answer = response.choices[0].message.content

        if not answer or not answer.strip():
            raise RuntimeError("Model returned an empty response.")

        logger.info(
            "AGENT MODEL: Response generated using %s",
            MODEL_NAME
        )

        return answer.strip()