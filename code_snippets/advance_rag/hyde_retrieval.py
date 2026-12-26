
from langchain_core.messages import (
    SystemMessage,
    HumanMessage
)

from hybrid_search import (
    vector_search,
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


def generate_hypothetical_document(query):

    messages = [
        SystemMessage(
            content=(
                "You are a hypothetical document generator "
                "for a semantic retrieval system. "

                "Generate a concise technical passage that "
                "would be relevant to the user's question. "

                "Use relevant terminology and concepts. "

                "Do not invent specific statistics, names, "
                "identifiers or measurements. "

                "Return only the hypothetical passage "
                "in approximately 80 to 120 words."
            )
        ),

        HumanMessage(content=query)
    ]

    try:

        response = llm.invoke(messages)

        if not isinstance(response.content, str):
            return None

        document = response.content.strip()

        return document if document else None

    except Exception:

        return None


def hyde_search(query, top_k=3):

    # Traditional vector retrieval
    original_results = vector_search(
        query,
        top_k=5
    )

    # Generate hypothetical document
    hypothetical_document = (
        generate_hypothetical_document(query)
    )

    # Fallback to traditional retrieval
    if not hypothetical_document:

        return {
            "hypothetical_document": None,
            "original_results": original_results,
            "hyde_results": [],
            "combined_results": reciprocal_rank_fusion(
                [original_results]
            )[:top_k]
        }

    # Search using hypothetical document embedding
    hyde_results = vector_search(
        hypothetical_document,
        top_k=5
    )

    # Combine original and hypothetical rankings
    combined_results = reciprocal_rank_fusion([
        original_results,
        hyde_results
    ])

    return {
        "hypothetical_document": hypothetical_document,
        "original_results": original_results,
        "hyde_results": hyde_results,
        "combined_results": combined_results[:top_k]
    }


while True:

    query = input("\nEnter query: ").strip()

    if query.lower() == "exit":
        break

    if not query:
        continue

    result = hyde_search(query)

    print("\n--- Hypothetical Document ---")
    print(result["hypothetical_document"])

    print("\n--- Traditional Vector Search ---")

    for rank, doc_id in enumerate(
        result["original_results"],
        start=1
    ):
        print(f"{rank}. {documents[doc_id]}")

    print("\n--- HyDE Vector Search ---")

    for rank, doc_id in enumerate(
        result["hyde_results"],
        start=1
    ):
        print(f"{rank}. {documents[doc_id]}")

    print("\n--- Combined Retrieval ---")

    for rank, (doc_id, score) in enumerate(
        result["combined_results"],
        start=1
    ):
        print(f"{rank}. {documents[doc_id]}")
        print(f"RRF Score: {score:.6f}")
