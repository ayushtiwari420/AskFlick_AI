"""Controlled live end-to-end verification for AskFlick Advanced RAG."""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.agent.agent_runtime import run_agent_rag  # noqa: E402
from app.core.config import get_settings  # noqa: E402
from app.services.retrieval_service import retrieve_documents  # noqa: E402


def main() -> None:
    base_cfg = get_settings()

    print("=== 1. Exact Technical Keyword Retrieval (BM25 Lexical) ===")
    lex_cfg = base_cfg.model_copy(update={"RETRIEVAL_MODE": "lexical", "LEXICAL_SEARCH_ENABLED": True})
    lex_resp = retrieve_documents("DistroOS Raft consensus", top_k=3, cfg=lex_cfg)
    print("metrics:", lex_resp.metrics.to_dict())
    print("top_hit:", [(r.filename, r.page_number, r.lexical_score) for r in lex_resp.results[:2]])

    print("\n=== 2. Semantic Paraphrase Retrieval (Dense Baseline vs Hybrid + Rerank) ===")
    dense_resp = retrieve_documents("How does least recently used caching evict old entries?", top_k=3, cfg=base_cfg)
    print("dense_metrics:", dense_resp.metrics.to_dict())
    print("dense_hits:", [(r.filename, r.page_number, r.vector_score) for r in dense_resp.results[:2]])

    hybrid_rerank_cfg = base_cfg.model_copy(
        update={
            "RETRIEVAL_MODE": "hybrid",
            "HYBRID_SEARCH_ENABLED": True,
            "LEXICAL_SEARCH_ENABLED": True,
            "RERANKING_ENABLED": True,
        }
    )
    hr_resp = retrieve_documents("How does least recently used caching evict old entries?", top_k=3, cfg=hybrid_rerank_cfg)
    print("hybrid_rerank_metrics:", hr_resp.metrics.to_dict())
    print("hybrid_rerank_hits:", [(r.filename, r.page_number, r.fusion_score, r.rerank_score) for r in hr_resp.results[:2]])

    print("\n=== 3. Live Agentic RAG End-to-End (OpenRouter + Hybrid + Rerank) ===")
    auto_cfg = base_cfg.model_copy(
        update={
            "RETRIEVAL_MODE": "auto",
            "HYBRID_SEARCH_ENABLED": True,
            "LEXICAL_SEARCH_ENABLED": True,
            "RERANKING_ENABLED": True,
            "QUERY_DECOMPOSITION_ENABLED": True,
            "QUERY_REWRITING_ENABLED": True,
            "MULTI_QUERY_ENABLED": True,
        }
    )
    agent_res = run_agent_rag(
        "Compare LRU cache eviction and DistroOS architecture from the uploaded documents.",
        cfg=auto_cfg,
    )
    print("agent_status:", agent_res["status"])
    print("agent_total_sources:", agent_res["total_sources"])
    print("agent_metrics:", agent_res["metrics"])
    print("answer_preview:", agent_res["answer"][:250])


if __name__ == "__main__":
    main()
