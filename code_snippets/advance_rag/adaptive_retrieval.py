import re

from enum import Enum


class RetrievalStrategy(str, Enum):

    BM25 = "bm25"
    HYBRID = "hybrid"
    REWRITE = "query_rewriting"
    MULTI_QUERY = "multi_query"
    DECOMPOSITION = "decomposition"
    HYDE = "hyde"


def select_strategy(query, has_history=False):

    normalized = query.lower().strip()

    # Exact technical identifiers
    if re.search(
        r"\b[A-Z]+[-_]\d+\b",
        query
    ):
        return RetrievalStrategy.BM25

    # Complex comparison questions
    comparison_patterns = [
        "compare",
        "difference between",
        "advantages and disadvantages",
        "versus"
    ]

    if any(
        pattern in normalized
        for pattern in comparison_patterns
    ):
        return RetrievalStrategy.DECOMPOSITION

    # Context-dependent follow-up questions
    if has_history and re.search(
        r"\b(it|its|that|these|those|previous)\b",
        normalized
    ):
        return RetrievalStrategy.REWRITE

    # Broad exploratory questions
    broad_patterns = [
        "different ways",
        "all possible",
        "various methods",
        "different approaches"
    ]

    if any(
        pattern in normalized
        for pattern in broad_patterns
    ):
        return RetrievalStrategy.MULTI_QUERY

    # Default strategy
    return RetrievalStrategy.HYBRID


test_queries = [
    ("What causes AF-401?", False),

    ("What is LangGraph?", False),

    ("What are its advantages?", True),

    ("Compare LangGraph and FastAPI.", False),

    ("Explain different ways to improve backend performance.", False),

    ("What is persistent memory?", False)
]


for query, has_history in test_queries:

    strategy = select_strategy(
        query,
        has_history
    )

    print("\nQuery:", query)

    print("Strategy:", strategy.value)
