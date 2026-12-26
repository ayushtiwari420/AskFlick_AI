from sentence_transformers import CrossEncoder


print("Loading reranking model...")

reranker = CrossEncoder(
    "cross-encoder/ms-marco-MiniLM-L6-v2",
    device="cpu"
)


documents = [
    "FastAPI is a modern Python web framework.",

    "An API gateway manages incoming HTTP requests.",

    "Caching reduces API response latency by avoiding repeated calculations.",

    "SQLite stores persistent conversation history.",

    "Connection pooling helps reduce database connection overhead.",

    "LangGraph is used to create stateful AI agents.",

    "Asynchronous I/O improves concurrency during network operations."
]


def rerank(query, candidates, top_k=3):

    if not candidates:
        return []

    # Create query-document pairs
    pairs = [
        (query, document)
        for document in candidates
    ]

    # Predict relevance scores
    scores = reranker.predict(pairs)

    results = []

    for document, score in zip(candidates, scores):

        results.append({
            "document": document,
            "score": float(score)
        })

    # Sort by relevance
    results.sort(
        key=lambda item: item["score"],
        reverse=True
    )

    return results[:top_k]


while True:

    query = input("\nEnter query: ").strip()

    if query.lower() == "exit":
        break

    if not query:
        continue

    results = rerank(query, documents)

    for rank, result in enumerate(
        results,
        start=1
    ):

        print(f"\nRank {rank}")
        print("Document:", result["document"])
        print("Score:", round(result["score"], 4))
