
import math
import time

from hybrid_search import (
    documents,
    bm25_search,
    vector_search,
    hybrid_search
)


# Evaluation dataset
# Document IDs use zero-based indexes from hybrid_search.py.

dataset = [
    {
        "query": "What causes AF-401?",
        "relevant": {4}
    },
    {
        "query": "How can I reduce API response latency?",
        "relevant": {5}
    },
    {
        "query": "Which database stores conversation checkpoints?",
        "relevant": {2}
    },
    {
        "query": "Which database stores document embeddings?",
        "relevant": {3}
    },
    {
        "query": "Which framework performs agent orchestration?",
        "relevant": {0}
    },
    {
        "query": "Which framework provides REST APIs?",
        "relevant": {1}
    },
    {
        "query": "Which algorithm performs lexical retrieval?",
        "relevant": {7}
    },
    {
        "query": "Explain agent orchestration, REST APIs "
                 "and persistent conversation checkpoints.",
        "relevant": {0, 1, 2}
    }
]


def precision_at_k(retrieved, relevant, k):

    selected = retrieved[:k]

    return len(set(selected) & relevant) / k


def recall_at_k(retrieved, relevant, k):

    if not relevant:
        return 0.0

    selected = retrieved[:k]

    return len(set(selected) & relevant) / len(relevant)


def hit_rate_at_k(retrieved, relevant, k):

    return float(
        bool(set(retrieved[:k]) & relevant)
    )


def reciprocal_rank_at_k(retrieved, relevant, k):

    for rank, doc_id in enumerate(
        retrieved[:k],
        start=1
    ):

        if doc_id in relevant:
            return 1 / rank

    return 0.0


def ndcg_at_k(retrieved, relevant, k):

    dcg = 0.0

    for rank, doc_id in enumerate(
        retrieved[:k],
        start=1
    ):

        if doc_id in relevant:

            dcg += 1 / math.log2(rank + 1)

    ideal_count = min(k, len(relevant))

    idcg = sum(
        1 / math.log2(rank + 1)
        for rank in range(1, ideal_count + 1)
    )

    return dcg / idcg if idcg else 0.0


def hybrid_retriever(query, top_k):

    return [
        doc_id
        for doc_id, score in hybrid_search(
            query,
            top_k=top_k
        )
    ]


def evaluate_retriever(retriever, dataset, k=3):

    metrics = {
        "precision": 0.0,
        "recall": 0.0,
        "hit_rate": 0.0,
        "mrr": 0.0,
        "ndcg": 0.0,
        "latency_ms": 0.0
    }

    for example in dataset:

        query = example["query"]
        relevant = example["relevant"]

        start = time.perf_counter()

        retrieved = retriever(query, k)

        latency = (
            time.perf_counter() - start
        ) * 1000

        retrieved = list(dict.fromkeys(retrieved))

        metrics["precision"] += precision_at_k(
            retrieved, relevant, k
        )

        metrics["recall"] += recall_at_k(
            retrieved, relevant, k
        )

        metrics["hit_rate"] += hit_rate_at_k(
            retrieved, relevant, k
        )

        metrics["mrr"] += reciprocal_rank_at_k(
            retrieved, relevant, k
        )

        metrics["ndcg"] += ndcg_at_k(
            retrieved, relevant, k
        )

        metrics["latency_ms"] += latency

    return {
        name: round(value / len(dataset), 4)
        for name, value in metrics.items()
    }


retrievers = {
    "BM25": bm25_search,
    "Vector Search": vector_search,
    "Hybrid Search": hybrid_retriever
}


for name, retriever in retrievers.items():

    print(f"\n--- {name} ---")

    results = evaluate_retriever(
        retriever,
        dataset,
        k=3
    )

    for metric, value in results.items():

        print(f"{metric}: {value}")
