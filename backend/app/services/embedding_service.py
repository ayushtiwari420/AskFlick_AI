
import os
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

client = OpenAI(
    base_url=os.getenv("base_url"),
    api_key=os.getenv("API_KEY")
)

EMBEDDING_MODEL = os.getenv("EMBED_MODEL")


def generate_chunks_embeddings(chunks: list[dict], batch_size: int = 16) -> list[dict]:
    """
    Generate embeddings for document chunks in batches.
    """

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

    for start in range(0, len(chunks), batch_size):

        batch = chunks[start:start + batch_size]

        texts = [chunk["text"] for chunk in batch]

        response = client.embeddings.create(
            model=EMBEDDING_MODEL,
            input=texts
        )

        # Match embeddings with their original chunks
        for item in response.data:
            original_chunk = batch[item.index]
            original_chunk["embedding"] = item.embedding

    return chunks

def generate_query_embedding(query: str) -> list[float]:
    """
    Generate an embedding for a user search query.
    """

    if not isinstance(query, str) or not query.strip():
        raise ValueError("Query must be a non-empty string.")

    response = client.embeddings.create(
        model=EMBEDDING_MODEL,
        input=[query]
    )

    return response.data[0].embedding