
import json

from langchain_core.messages import (
    SystemMessage,
    HumanMessage
)

from hybrid_search import (
    hybrid_search,
    reciprocal_rank_fusion,
    documents
)
import os
from pathlib import Path
from dotenv import load_dotenv
from langchain_openrouter import ChatOpenRouter
from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parents[2] / ".env")

llm = ChatOpenRouter(
    model="nvidia/nemotron-3.5-super-vl:free",
    api_key=os.getenv("LLM_API_KEY"),
    temperature=0.2,
    max_tokens=2048,
    timeout=30000,
    max_retries=0
)

def generate_multiple_queries(query, num_queries=3):

    prompt = [
        SystemMessage(
            content=(
                "You are a retrieval query generation assistant. "
                f"Generate {num_queries} alternative search queries "
                "for the user's original question.\n"

                "Rules:\n"
                "1. Preserve the original intent.\n"
                "2. Use different relevant terminology.\n"
                "3. Explore useful aspects of the same question.\n"
                "4. Do not introduce unsupported facts.\n"
                "5. Do not answer the question.\n"
                "6. Return only a JSON array of strings."
            )
        ),

        HumanMessage(content=query)
    ]

    try:

        response = llm.invoke(prompt)

        if not isinstance(response.content, str):
            return [query]

        generated_queries = json.loads(
            response.content.strip()
        )

        if not isinstance(generated_queries, list):
            return [query]

        # Always preserve the original query
        queries = [query]

        for generated_query in generated_queries:

            if not isinstance(generated_query, str):
                continue

            generated_query = generated_query.strip()

            if (
                generated_query
                and generated_query.lower()
                not in [q.lower() for q in queries]
            ):
                queries.append(generated_query)

            if len(queries) >= num_queries + 1:
                break

        return queries

    except Exception:

        return [query]


def multi_query_search(query, top_k=5):

    queries = generate_multiple_queries(query)

    rankings = []

    print("\nGenerated search queries:")

    for i, search_query in enumerate(
        queries,
        start=1
    ):

        print(f"{i}. {search_query}")

        # Each query uses hybrid retrieval
        results = hybrid_search(
            search_query,
            top_k=5
        )

        # Extract unique document IDs from the results
        document_ids = list(dict.fromkeys(
            doc_id
            for doc_id, score in results
        ))

        rankings.append(document_ids)

    # Combine all query-specific rankings
    fused_results = reciprocal_rank_fusion(rankings)

    return fused_results[:top_k]


while True:

    query = input("\nEnter your query: ").strip()

    if query.lower() == "exit":
        break

    if not query:
        continue

    results = multi_query_search(query)

    print("\nFinal retrieval results:")

    for rank, (doc_id, score) in enumerate(
        results,
        start=1
    ):

        print(f"\nRank {rank}")
        print("Document:", documents[doc_id])
        print("Fusion score:", round(score, 6))
