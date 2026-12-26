import re
import numpy as np

from collections import defaultdict
from rank_bm25 import BM25Okapi
from openai import OpenAI


# Local embedding provider
client = OpenAI(
    base_url="http://localhost:11434/v1",
    api_key="ollama",
    timeout=60,
    max_retries=0
)

MODEL = "nomic-embed-text"


documents = [
    "AskFlick uses LangGraph for agent orchestration.",

    "FastAPI provides REST APIs and streaming responses.",

    "SQLite stores persistent conversation checkpoints.",

    "ChromaDB stores document embeddings for semantic search.",

    "Error AF-401 indicates an invalid authentication token.",

    "Caching and connection pooling reduce response latency.",

    "Authentication protects user accounts from unauthorized access.",

    "BM25 retrieves documents using lexical relevance."
]


def tokenize(text):
    return re.findall(
        r"[a-z0-9]+(?:[-_][a-z0-9]+)*",
        text.lower()
    )


# -------------------------
# 1. BM25 index
# -------------------------

bm25 = BM25Okapi([
    tokenize(doc)
    for doc in documents
])


def bm25_search(query, top_k=3):

    scores = bm25.get_scores(tokenize(query))

    ranked = sorted(
        range(len(documents)),
        key=lambda i: scores[i],
        reverse=True
    )

    return [
        i for i in ranked
        if scores[i] > 0
    ][:top_k]


# -------------------------
# 2. Embedding generation
# -------------------------

def get_embedding(text):

    response = client.embeddings.create(
        model=MODEL,
        input=text
    )

    return np.array(
        response.data[0].embedding
    )


print("Generating document embeddings...")

document_embeddings = [
    get_embedding(doc)
    for doc in documents
]


# -------------------------
# 3. Cosine similarity
# -------------------------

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


def vector_search(query, top_k=3):

    query_embedding = get_embedding(query)

    scores = [
        cosine_similarity(query_embedding, embedding)
        for embedding in document_embeddings
    ]

    ranked = sorted(
        range(len(documents)),
        key=lambda i: scores[i],
        reverse=True
    )

    return ranked[:top_k]


# -------------------------
# 4. Reciprocal Rank Fusion
# -------------------------

def reciprocal_rank_fusion(rankings, k=60):

    fused_scores = defaultdict(float)

    for ranking in rankings:

        for rank, document_id in enumerate(
            ranking,
            start=1
        ):

            fused_scores[document_id] += (
                1 / (k + rank)
            )

    return sorted(
        fused_scores.items(),
        key=lambda item: (-item[1], item[0])
    )


# -------------------------
# 5. Hybrid search
# -------------------------

def hybrid_search(query, top_k=3):

    bm25_ranked = bm25_search(query, top_k=5)

    vector_ranked = vector_search(query, top_k=5)

    fused_ranked = reciprocal_rank_fusion([
        bm25_ranked,
        vector_ranked
    ])

    return fused_ranked[:top_k]


def print_results(title, ranking):

    print(f"\n--- {title} ---")

    for rank, document_id in enumerate(
        ranking,
        start=1
    ):

        print(f"{rank}. {documents[document_id]}")


# -------------------------
# 6. Interactive testing
# -------------------------

if __name__ == "__main__":

    try:
        while True:

            query = input("\nEnter query: ").strip()

            if query.lower() == "exit":
                break

            if not query:
                continue

            bm25_results = bm25_search(query)
            vector_results = vector_search(query)
            hybrid_results = hybrid_search(query)

            print_results("BM25", bm25_results)
            print_results("Vector Search", vector_results)

            print("\n--- Hybrid Search ---")

            for rank, (doc_id, score) in enumerate(
                hybrid_results,
                start=1
            ):
                print(f"{rank}. {documents[doc_id]}")
                print(f"RRF score: {score:.6f}")
                
    finally:

        client.close()
