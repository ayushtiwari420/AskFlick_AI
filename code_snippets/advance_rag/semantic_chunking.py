
import re
import numpy as np

from openai import OpenAI


client = OpenAI(
    base_url="http://localhost:11434/v1",
    api_key="ollama",
    timeout=60,
    max_retries=0
)


document = """
LangGraph is a framework for building stateful AI agents.
It supports graph-based execution and conditional routing.
LangGraph agents can execute tools and maintain memory.

FastAPI is a modern Python web framework.
It supports asynchronous endpoints and request validation.
FastAPI can stream HTTP responses using Server-Sent Events.

SQLite is a lightweight relational database.
It provides persistent local data storage.
SQLite can store conversation histories and agent checkpoints.
"""


def get_embedding(text):

    response = client.embeddings.create(
        model="nomic-embed-text",
        input=text
    )

    return np.array(
        response.data[0].embedding
    )


def cosine_similarity(a, b):

    denominator = (
        np.linalg.norm(a)
        * np.linalg.norm(b)
    )

    if denominator == 0:
        return 0.0

    return float(
        np.dot(a, b) / denominator
    )


def split_sentences(text):

    return [
        sentence.strip()
        for sentence in re.split(
            r"(?<=[.!?])\s+",
            text.strip()
        )
        if sentence.strip()
    ]


def semantic_chunking(
    text,
    threshold=0.5,
    max_chunk_size=500
):

    sentences = split_sentences(text)

    if not sentences:
        return []

    print("Generating sentence embeddings...")

    embeddings = [
        get_embedding(sentence)
        for sentence in sentences
    ]

    chunks = []

    current_chunk = sentences[0]

    for i in range(1, len(sentences)):

        similarity = cosine_similarity(
            embeddings[i - 1],
            embeddings[i]
        )

        print(f"\nSentence {i} -> {i + 1}")
        print("Similarity:", round(similarity, 4))

        candidate = (
            current_chunk + " " + sentences[i]
        )

        if (
            similarity < threshold
            or len(candidate) > max_chunk_size
        ):

            print("Action: Create a new chunk")

            chunks.append(current_chunk)

            current_chunk = sentences[i]

        else:

            print("Action: Keep sentences together")

            current_chunk = candidate

    if current_chunk:
        chunks.append(current_chunk)

    return chunks


try:

    chunks = semantic_chunking(
        document,
        threshold=0.6,
        max_chunk_size=500
    )

    print("\n--- Semantic Chunks ---")

    for index, chunk in enumerate(chunks, start=1):

        print(f"\nChunk {index}")
        print("Characters:", len(chunk))
        print(chunk)

    print("\nTotal chunks:", len(chunks))

finally:

    client.close()
