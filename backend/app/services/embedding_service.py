import logging
import math

from app.core.config import settings
from app.core.errors import ModelResponseError, ModelServiceError, translate_openai_error
from app.core.model_clients import get_embedding_client

logger = logging.getLogger(__name__)

# Backward-compatible module attributes
client = get_embedding_client()
EMBEDDING_MODEL = settings.EMBEDDING_MODEL


def _validate_embedding_vector(vector: object) -> list[float]:
    if not isinstance(vector, list) or not vector:
        raise ModelResponseError("Embedding provider returned an empty embedding vector.")

    validated: list[float] = []
    for value in vector:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ModelResponseError("Embedding provider returned non-numeric vector values.")
        numeric = float(value)
        if not math.isfinite(numeric):
            raise ModelResponseError("Embedding provider returned non-finite vector values.")
        validated.append(numeric)
    return validated


def _extract_batch_embeddings(response: object, expected_count: int) -> dict[int, list[float]]:
    data = getattr(response, "data", None)
    if not isinstance(data, list) or not data:
        raise ModelResponseError("Embedding provider returned an empty response.")

    if len(data) != expected_count:
        raise ModelResponseError(
            f"Embedding provider returned {len(data)} vectors for {expected_count} inputs."
        )

    vectors_by_index: dict[int, list[float]] = {}
    for item in data:
        index = getattr(item, "index", None)
        if isinstance(index, bool) or not isinstance(index, int) or not (0 <= index < expected_count):
            raise ModelResponseError("Embedding provider returned an invalid item index.")
        if index in vectors_by_index:
            raise ModelResponseError("Embedding provider returned duplicate item indices.")
        vectors_by_index[index] = _validate_embedding_vector(getattr(item, "embedding", None))

    if len(vectors_by_index) != expected_count:
        raise ModelResponseError("Embedding provider omitted one or more batch items.")

    return vectors_by_index


def generate_chunks_embeddings(chunks: list[dict], batch_size: int = 16) -> list[dict]:
    """Generate embeddings for document chunks in batches."""
    if not isinstance(chunks, list):
        raise TypeError("chunks must be a list.")

    if not chunks:
        raise ValueError("chunks cannot be empty.")

    if not isinstance(batch_size, int) or isinstance(batch_size, bool) or batch_size <= 0:
        raise ValueError("batch_size must be a positive integer.")

    for chunk in chunks:
        if not isinstance(chunk, dict):
            raise TypeError("Each chunk must be a dictionary.")

        if not isinstance(chunk.get("text"), str) or not chunk["text"].strip():
            raise ValueError("Every chunk must contain non-empty text.")

    model_name = settings.EMBEDDING_MODEL or EMBEDDING_MODEL

    for start in range(0, len(chunks), batch_size):
        batch = chunks[start : start + batch_size]
        texts = [chunk["text"] for chunk in batch]

        try:
            response = client.embeddings.create(
                model=model_name,
                input=texts,
            )
            vectors_by_index = _extract_batch_embeddings(response, len(batch))
        except ModelServiceError:
            raise
        except Exception as exc:
            translated = translate_openai_error(exc, operation="embedding")
            logger.error("EMBEDDING: Batch request failed (%s)", translated.error_type)
            raise translated from exc

        for idx, vector in vectors_by_index.items():
            batch[idx]["embedding"] = vector

    return chunks


def generate_query_embedding(query: str) -> list[float]:
    """Generate an embedding for a user search query."""
    if not isinstance(query, str) or not query.strip():
        raise ValueError("Query must be a non-empty string.")

    model_name = settings.EMBEDDING_MODEL or EMBEDDING_MODEL

    try:
        response = client.embeddings.create(
            model=model_name,
            input=[query],
        )
        vectors_by_index = _extract_batch_embeddings(response, 1)
        return vectors_by_index[0]
    except ModelServiceError:
        raise
    except Exception as exc:
        translated = translate_openai_error(exc, operation="embedding")
        logger.error("EMBEDDING: Query request failed (%s)", translated.error_type)
        raise translated from exc
