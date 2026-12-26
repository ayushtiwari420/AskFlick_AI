import re

from rank_bm25 import BM25Okapi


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


tokenized_documents = [
    tokenize(document)
    for document in documents
]


# Build BM25 search index
bm25 = BM25Okapi(tokenized_documents)


def search(query, top_k=3):

    query_tokens = tokenize(query)

    scores = bm25.get_scores(query_tokens)

    ranked_indices = sorted(
        range(len(documents)),
        key=lambda i: scores[i],
        reverse=True
    )

    results = []

    for index in ranked_indices:

        if scores[index] <= 0:
            continue

        results.append({
            "document": documents[index],
            "score": float(scores[index])
        })

        if len(results) == top_k:
            break

    return results


while True:

    query = input("\nEnter query: ").strip()

    if query.lower() == "exit":
        break

    results = search(query)

    if not results:
        print("No matching documents found.")
        continue

    for rank, result in enumerate(results, start=1):

        print(f"\nRank {rank}")
        print("Document:", result["document"])
        print("BM25 Score:", round(result["score"], 4))
