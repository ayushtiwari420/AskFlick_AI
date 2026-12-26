"""Central Advanced RAG retrieval service for AskFlick."""

from __future__ import annotations

import logging
import threading
import time
from typing import Any, Callable, Sequence

from app.core.config import Settings, get_settings
from app.services.embedding_service import generate_query_embedding
from app.services.lexical_store import get_parent_chunks_by_ids, search_lexical
from app.services.query_transformer import (
    decompose_query,
    generate_hyde_document,
    generate_multi_queries,
    rewrite_query,
)
from app.services.reranker import rerank_candidates
from app.services.retrieval_router import RoutingDecision, resolve_retrieval_strategy
from app.services.retrieval_schemas import (
    RetrievalCandidate,
    RetrievalMetrics,
    RetrievalResponse,
)
from app.services.vector_store import search_documents as vector_search_documents

logger = logging.getLogger(__name__)


def _normalize_scope(
    document_id: str | None = None,
    allowed_document_ids: Sequence[str] | set[str] | frozenset[str] | None = None,
) -> tuple[str | None, list[str] | None]:
    normalized_allowed: list[str] | None = None
    if allowed_document_ids is not None:
        normalized_allowed = sorted(
            {str(d).strip() for d in allowed_document_ids if str(d).strip()}
        )

    clean_doc_id: str | None = None
    if document_id is not None:
        if not isinstance(document_id, str) or not document_id.strip():
            raise ValueError("document_id must be a non-empty string.")
        clean_doc_id = document_id.strip()
        if normalized_allowed is not None and clean_doc_id not in normalized_allowed:
            raise ValueError("Requested document_id is outside the allowed document scope.")

    return clean_doc_id, normalized_allowed


def execute_lexical_search(
    query: str,
    *,
    document_id: str | None = None,
    allowed_document_ids: Sequence[str] | set[str] | frozenset[str] | None = None,
    top_k: int = 20,
) -> list[RetrievalCandidate]:
    """Execute BM25 lexical search with strict document scope enforcement."""
    return search_lexical(
        query,
        document_id=document_id,
        allowed_document_ids=allowed_document_ids,
        top_k=top_k,
    )


def execute_dense_search(
    query: str,
    *,
    document_id: str | None = None,
    allowed_document_ids: Sequence[str] | set[str] | frozenset[str] | None = None,
    top_k: int = 20,
    query_embedding: list[float] | None = None,
    embedding_cache: dict[str, list[float]] | None = None,
    dense_fn: Callable[..., list[dict[str, Any]]] | None = None,
) -> list[RetrievalCandidate]:
    """Execute dense vector search via ChromaDB, avoiding redundant query embeddings."""
    clean_doc_id, normalized_allowed = _normalize_scope(document_id, allowed_document_ids)
    if normalized_allowed is not None and len(normalized_allowed) == 0:
        return []

    if dense_fn is not None:
        raw_results = dense_fn(
            query=query,
            document_id=clean_doc_id,
            top_k=top_k,
        )
    else:
        active_embedding = query_embedding
        if active_embedding is None and embedding_cache is not None and query in embedding_cache:
            active_embedding = embedding_cache[query]
        if active_embedding is None:
            active_embedding = generate_query_embedding(query)
            if embedding_cache is not None:
                embedding_cache[query] = active_embedding

        raw_results = vector_search_documents(
            query=query,
            document_id=clean_doc_id,
            top_k=top_k,
            allowed_document_ids=normalized_allowed,
            query_embedding=active_embedding,
        )

    candidates: list[RetrievalCandidate] = []
    for rank_idx, item in enumerate(raw_results, start=1):
        doc_id = str(item.get("document_id") or "")
        if normalized_allowed is not None and doc_id not in normalized_allowed:
            continue
        if clean_doc_id is not None and doc_id != clean_doc_id:
            continue

        sim = item.get("similarity")
        vec_score = float(sim) if isinstance(sim, (int, float)) else None
        candidates.append(
            RetrievalCandidate(
                document_id=doc_id,
                chunk_id=item.get("chunk_id", rank_idx - 1),
                parent_chunk_id=item.get("parent_chunk_id"),
                filename=item.get("source") or item.get("filename"),
                page_number=item.get("page_number"),
                text=str(item.get("text") or ""),
                retrieval_strategy="dense",
                vector_score=round(vec_score, 6) if vec_score is not None else None,
                rank=rank_idx,
            )
        )
    return candidates


def fuse_rankings(
    lexical_results: Sequence[RetrievalCandidate],
    dense_results: Sequence[RetrievalCandidate],
    *,
    rrf_k: int = 60,
    lexical_weight: float = 1.0,
    dense_weight: float = 1.0,
    top_k: int | None = None,
    strategy_label: str = "hybrid",
) -> list[RetrievalCandidate]:
    """Combine lexical and dense rankings using Reciprocal Rank Fusion (RRF)."""
    if rrf_k <= 0:
        raise ValueError("rrf_k must be a positive integer.")

    merged: dict[tuple[str, str], RetrievalCandidate] = {}
    scores: dict[tuple[str, str], float] = {}

    for rank_idx, cand in enumerate(lexical_results, start=1):
        key = cand.stable_key()
        rrf_contrib = lexical_weight / (rrf_k + rank_idx)
        scores[key] = scores.get(key, 0.0) + rrf_contrib
        if key not in merged:
            merged[key] = RetrievalCandidate(
                document_id=cand.document_id,
                chunk_id=cand.chunk_id,
                parent_chunk_id=cand.parent_chunk_id,
                filename=cand.filename,
                page_number=cand.page_number,
                text=cand.text,
                retrieval_strategy=strategy_label,
                vector_score=cand.vector_score,
                lexical_score=cand.lexical_score,
                subquery=cand.subquery,
            )
        else:
            if merged[key].lexical_score is None:
                merged[key].lexical_score = cand.lexical_score

    for rank_idx, cand in enumerate(dense_results, start=1):
        key = cand.stable_key()
        rrf_contrib = dense_weight / (rrf_k + rank_idx)
        scores[key] = scores.get(key, 0.0) + rrf_contrib
        if key not in merged:
            merged[key] = RetrievalCandidate(
                document_id=cand.document_id,
                chunk_id=cand.chunk_id,
                parent_chunk_id=cand.parent_chunk_id,
                filename=cand.filename,
                page_number=cand.page_number,
                text=cand.text,
                retrieval_strategy=strategy_label,
                vector_score=cand.vector_score,
                lexical_score=cand.lexical_score,
                subquery=cand.subquery,
            )
        else:
            if merged[key].vector_score is None:
                merged[key].vector_score = cand.vector_score
            if merged[key].parent_chunk_id is None and cand.parent_chunk_id is not None:
                merged[key].parent_chunk_id = cand.parent_chunk_id
            if not merged[key].filename and cand.filename:
                merged[key].filename = cand.filename

    ranked_items: list[tuple[float, float, float, str, str, RetrievalCandidate]] = []
    for key, cand in merged.items():
        f_score = round(scores[key], 8)
        cand.fusion_score = f_score
        ranked_items.append(
            (
                -f_score,
                -(cand.vector_score if cand.vector_score is not None else -1e9),
                -(cand.lexical_score if cand.lexical_score is not None else -1e9),
                str(cand.document_id),
                str(cand.chunk_id),
                cand,
            )
        )

    ranked_items.sort(key=lambda item: (item[0], item[1], item[2], item[3], item[4]))
    limit = top_k if top_k is not None else len(ranked_items)
    output = [item[5] for item in ranked_items[:limit]]
    for rank_idx, cand in enumerate(output, start=1):
        cand.rank = rank_idx
    return output


def expand_parent_context(
    candidates: Sequence[RetrievalCandidate],
    *,
    allowed_document_ids: Sequence[str] | set[str] | frozenset[str] | None = None,
    parent_lookup_fn: Callable[..., dict[tuple[str, str], dict[str, Any]]] | None = None,
) -> list[RetrievalCandidate]:
    """Resolve parent chunk context for child hits while deduplicating repeated parents
    and strictly preserving child citations and document scope permissions.
    """
    cand_list = list(candidates)
    if not cand_list:
        return []

    allowed_set = (
        {str(d).strip() for d in allowed_document_ids if str(d).strip()}
        if allowed_document_ids is not None
        else None
    )
    if allowed_set is not None and len(allowed_set) == 0:
        return []

    if allowed_set is not None:
        cand_list = [c for c in cand_list if str(c.document_id) in allowed_set]
        if not cand_list:
            return []

    parent_keys = [
        (str(c.document_id), str(c.parent_chunk_id))
        for c in cand_list
        if c.parent_chunk_id is not None
    ]
    if not parent_keys:
        return cand_list

    lookup = parent_lookup_fn or get_parent_chunks_by_ids
    parent_map = lookup(parent_keys, allowed_document_ids=allowed_set)

    expanded: list[RetrievalCandidate] = []
    seen_parents: set[tuple[str, str]] = set()

    for cand in cand_list:
        if allowed_set is not None and str(cand.document_id) not in allowed_set:
            continue

        if cand.parent_chunk_id is None:
            expanded.append(cand)
            continue

        p_key = (str(cand.document_id), str(cand.parent_chunk_id))
        if p_key in seen_parents:
            # Deduplicate repeated parent chunks while keeping the highest-ranked child citation
            continue

        parent_row = parent_map.get(p_key)
        if parent_row is None:
            expanded.append(cand)
            continue

        seen_parents.add(p_key)
        expanded.append(
            RetrievalCandidate(
                document_id=cand.document_id,
                chunk_id=cand.chunk_id,
                parent_chunk_id=cand.parent_chunk_id,
                filename=cand.filename or parent_row.get("filename"),
                page_number=cand.page_number if cand.page_number is not None else parent_row.get("page_number"),
                text=str(parent_row["text"]),
                retrieval_strategy=cand.retrieval_strategy,
                vector_score=cand.vector_score,
                lexical_score=cand.lexical_score,
                fusion_score=cand.fusion_score,
                rerank_score=cand.rerank_score,
                rank=len(expanded) + 1,
                subquery=cand.subquery,
                child_chunk_id=cand.chunk_id,
                child_text=cand.text,
            )
        )

    return expanded


def collect_retrieval_metrics(
    *,
    chosen_strategy: str,
    actual_strategy: str,
    lexical_candidate_count: int = 0,
    dense_candidate_count: int = 0,
    fused_candidate_count: int = 0,
    reranked_candidate_count: int = 0,
    final_context_size: int = 0,
    retrieval_latency_ms: float = 0.0,
    reranking_latency_ms: float = 0.0,
    transformation_calls: int = 0,
    fallback_status: bool = False,
    fallback_reason: str | None = None,
) -> RetrievalMetrics:
    """Build sanitized retrieval telemetry without exposing raw document content."""
    return RetrievalMetrics(
        chosen_strategy=chosen_strategy,
        actual_strategy=actual_strategy,
        lexical_candidate_count=lexical_candidate_count,
        dense_candidate_count=dense_candidate_count,
        fused_candidate_count=fused_candidate_count,
        reranked_candidate_count=reranked_candidate_count,
        final_context_size=final_context_size,
        retrieval_latency_ms=round(retrieval_latency_ms, 2),
        reranking_latency_ms=round(reranking_latency_ms, 2),
        transformation_calls=transformation_calls,
        fallback_status=fallback_status,
        fallback_reason=fallback_reason,
    )


def _run_single_query_retrieval(
    query: str,
    *,
    retriever_mode: str,
    clean_doc_id: str | None,
    normalized_allowed: list[str] | None,
    candidate_k: int,
    cfg: Settings,
    embedding_cache: dict[str, list[float]],
    dense_fn: Callable[..., list[dict[str, Any]]] | None,
    lexical_fn: Callable[..., list[RetrievalCandidate]] | None,
    query_embedding_override: list[float] | None = None,
) -> dict[str, Any]:
    """Execute lexical, dense, or hybrid retrieval for a single query with branch fallback."""
    lex_results: list[RetrievalCandidate] = []
    dense_results: list[RetrievalCandidate] = []
    actual_mode = retriever_mode
    fallback_status = False
    fallback_reason: str | None = None

    active_lexical_fn = lexical_fn or execute_lexical_search

    if retriever_mode == "lexical":
        try:
            lex_results = active_lexical_fn(
                query,
                document_id=clean_doc_id,
                allowed_document_ids=normalized_allowed,
                top_k=candidate_k,
            )
        except Exception as exc:
            logger.warning("RETRIEVAL: Lexical branch failed, falling back to dense (%s)", type(exc).__name__)
            fallback_status = True
            fallback_reason = f"lexical_failed:{type(exc).__name__}"
            actual_mode = "dense"
            dense_results = execute_dense_search(
                query,
                document_id=clean_doc_id,
                allowed_document_ids=normalized_allowed,
                top_k=candidate_k,
                embedding_cache=embedding_cache,
                dense_fn=dense_fn,
            )
            return {
                "candidates": dense_results,
                "lexical_count": 0,
                "dense_count": len(dense_results),
                "fused_count": 0,
                "actual_mode": actual_mode,
                "fallback_status": fallback_status,
                "fallback_reason": fallback_reason,
            }

        if not lex_results:
            # Exact-identifier lexical search returned 0 hits; safely fall back to dense
            try:
                dense_results = execute_dense_search(
                    query,
                    document_id=clean_doc_id,
                    allowed_document_ids=normalized_allowed,
                    top_k=candidate_k,
                    embedding_cache=embedding_cache,
                    dense_fn=dense_fn,
                )
                if dense_results:
                    actual_mode = "dense"
                    fallback_status = True
                    fallback_reason = "lexical_empty_fallback"
            except Exception as exc:
                logger.warning("RETRIEVAL: Dense fallback after empty lexical failed (%s)", type(exc).__name__)
            return {
                "candidates": dense_results or lex_results,
                "lexical_count": len(lex_results),
                "dense_count": len(dense_results),
                "fused_count": 0,
                "actual_mode": actual_mode,
                "fallback_status": fallback_status,
                "fallback_reason": fallback_reason,
            }

        return {
            "candidates": lex_results,
            "lexical_count": len(lex_results),
            "dense_count": 0,
            "fused_count": 0,
            "actual_mode": "lexical",
            "fallback_status": False,
            "fallback_reason": None,
        }

    if retriever_mode == "dense":
        dense_results = execute_dense_search(
            query,
            document_id=clean_doc_id,
            allowed_document_ids=normalized_allowed,
            top_k=candidate_k,
            query_embedding=query_embedding_override,
            embedding_cache=embedding_cache,
            dense_fn=dense_fn,
        )
        return {
            "candidates": dense_results,
            "lexical_count": 0,
            "dense_count": len(dense_results),
            "fused_count": 0,
            "actual_mode": "dense",
            "fallback_status": False,
            "fallback_reason": None,
        }

    # Hybrid mode: execute both branches and handle single-branch failures gracefully
    lex_error: Exception | None = None
    dense_error: Exception | None = None

    try:
        lex_results = active_lexical_fn(
            query,
            document_id=clean_doc_id,
            allowed_document_ids=normalized_allowed,
            top_k=candidate_k,
        )
    except Exception as exc:
        lex_error = exc
        logger.warning("RETRIEVAL: Lexical branch failed in hybrid (%s)", type(exc).__name__)

    try:
        dense_results = execute_dense_search(
            query,
            document_id=clean_doc_id,
            allowed_document_ids=normalized_allowed,
            top_k=candidate_k,
            query_embedding=query_embedding_override,
            embedding_cache=embedding_cache,
            dense_fn=dense_fn,
        )
    except Exception as exc:
        dense_error = exc
        logger.warning("RETRIEVAL: Dense branch failed in hybrid (%s)", type(exc).__name__)

    if lex_error is not None and dense_error is not None:
        raise dense_error

    if lex_error is not None:
        return {
            "candidates": dense_results,
            "lexical_count": 0,
            "dense_count": len(dense_results),
            "fused_count": 0,
            "actual_mode": "dense",
            "fallback_status": True,
            "fallback_reason": f"lexical_branch_failed:{type(lex_error).__name__}",
        }

    if dense_error is not None:
        return {
            "candidates": lex_results,
            "lexical_count": len(lex_results),
            "dense_count": 0,
            "fused_count": 0,
            "actual_mode": "lexical",
            "fallback_status": True,
            "fallback_reason": f"dense_branch_failed:{type(dense_error).__name__}",
        }

    fused = fuse_rankings(
        lex_results,
        dense_results,
        rrf_k=cfg.RRF_RANK_CONSTANT,
        lexical_weight=cfg.RRF_LEXICAL_WEIGHT,
        dense_weight=cfg.RRF_DENSE_WEIGHT,
        top_k=candidate_k,
        strategy_label="hybrid",
    )
    return {
        "candidates": fused,
        "lexical_count": len(lex_results),
        "dense_count": len(dense_results),
        "fused_count": len(fused),
        "actual_mode": "hybrid",
        "fallback_status": False,
        "fallback_reason": None,
    }


def retrieve_documents(
    query: str,
    *,
    document_id: str | None = None,
    allowed_document_ids: Sequence[str] | set[str] | frozenset[str] | None = None,
    top_k: int | None = None,
    history_context: str | None = None,
    strategy_override: str | None = None,
    cfg: Settings | None = None,
    llm: Any | None = None,
    dense_fn: Callable[..., list[dict[str, Any]]] | None = None,
    lexical_fn: Callable[..., list[RetrievalCandidate]] | None = None,
    rerank_score_fn: Callable[[list[tuple[str, str]]], Sequence[float]] | None = None,
    parent_lookup_fn: Callable[..., dict[tuple[str, str], dict[str, Any]]] | None = None,
    cancel_event: threading.Event | None = None,
    execution_deadline: float | None = None,
    expand_parents: bool = True,
) -> RetrievalResponse:
    """Unified central retrieval entry point supporting dense, lexical, hybrid RRF,
    cross-encoder reranking, bounded query transformations, and parent context expansion.
    """
    if not isinstance(query, str) or not query.strip():
        raise ValueError("Query must be a non-empty string.")

    active_cfg = cfg or get_settings()
    clean_query = " ".join(query.split())
    clean_doc_id, normalized_allowed = _normalize_scope(document_id, allowed_document_ids)
    final_top_k = top_k if top_k is not None else active_cfg.RETRIEVAL_FINAL_TOP_K
    if isinstance(final_top_k, bool) or not isinstance(final_top_k, int) or final_top_k <= 0:
        raise ValueError("top_k must be a positive integer.")

    candidate_k = max(active_cfg.RETRIEVAL_CANDIDATE_K, final_top_k)

    if normalized_allowed is not None and len(normalized_allowed) == 0:
        return RetrievalResponse(
            results=[],
            metrics=collect_retrieval_metrics(
                chosen_strategy="none",
                actual_strategy="none",
                fallback_status=True,
                fallback_reason="empty_document_scope",
            ),
        )

    total_start = time.perf_counter()
    decision: RoutingDecision = resolve_retrieval_strategy(
        clean_query,
        has_history=bool(history_context and history_context.strip()),
        strategy_override=strategy_override,
        cfg=active_cfg,
    )

    if decision.retriever_mode == "none":
        return RetrievalResponse(
            results=[],
            metrics=collect_retrieval_metrics(
                chosen_strategy=decision.chosen_strategy,
                actual_strategy="none",
                retrieval_latency_ms=(time.perf_counter() - total_start) * 1000,
            ),
        )

    transformation_calls = 0
    queries_to_run = [clean_query]
    hyde_text: str | None = None
    fallback_status = False
    fallback_reason: str | None = None

    if decision.transformation == "query_rewriting":
        tr = rewrite_query(
            clean_query,
            history_context=history_context,
            llm=llm,
            cancel_event=cancel_event,
            execution_deadline=execution_deadline,
        )
        transformation_calls += tr.calls_made
        queries_to_run = tr.queries
        if tr.fallback_used:
            fallback_status = True
            fallback_reason = tr.fallback_reason
    elif decision.transformation == "multi_query":
        tr = generate_multi_queries(
            clean_query,
            max_variations=active_cfg.MAX_QUERY_VARIATIONS,
            llm=llm,
            cfg=active_cfg,
            cancel_event=cancel_event,
            execution_deadline=execution_deadline,
        )
        transformation_calls += tr.calls_made
        queries_to_run = tr.queries
        if tr.fallback_used:
            fallback_status = True
            fallback_reason = tr.fallback_reason
    elif decision.transformation == "query_decomposition":
        tr = decompose_query(
            clean_query,
            max_subqueries=active_cfg.MAX_QUERY_VARIATIONS,
            llm=llm,
            cfg=active_cfg,
            cancel_event=cancel_event,
            execution_deadline=execution_deadline,
        )
        transformation_calls += tr.calls_made
        queries_to_run = tr.queries
        if tr.fallback_used:
            fallback_status = True
            fallback_reason = tr.fallback_reason
    elif decision.transformation == "hyde":
        tr = generate_hyde_document(
            clean_query,
            llm=llm,
            cancel_event=cancel_event,
            execution_deadline=execution_deadline,
        )
        transformation_calls += tr.calls_made
        hyde_text = tr.hyde_document
        if tr.fallback_used:
            fallback_status = True
            fallback_reason = tr.fallback_reason

    embedding_cache: dict[str, list[float]] = {}
    all_branch_lists: list[list[RetrievalCandidate]] = []
    total_lex_count = 0
    total_dense_count = 0
    total_fused_count = 0
    actual_modes: list[str] = []

    for subq in queries_to_run:
        if cancel_event is not None and cancel_event.is_set():
            break
        if execution_deadline is not None and time.monotonic() >= execution_deadline:
            fallback_status = True
            fallback_reason = fallback_reason or "execution_deadline_exceeded"
            break

        # For HyDE, embed the hypothetical passage for dense search without ever returning it as evidence
        hyde_emb: list[float] | None = None
        if hyde_text and decision.retriever_mode == "dense" and dense_fn is None:
            hyde_emb = generate_query_embedding(hyde_text)

        branch = _run_single_query_retrieval(
            subq,
            retriever_mode=decision.retriever_mode,
            clean_doc_id=clean_doc_id,
            normalized_allowed=normalized_allowed,
            candidate_k=candidate_k,
            cfg=active_cfg,
            embedding_cache=embedding_cache,
            dense_fn=dense_fn,
            lexical_fn=lexical_fn,
            query_embedding_override=hyde_emb,
        )
        total_lex_count += branch["lexical_count"]
        total_dense_count += branch["dense_count"]
        total_fused_count += branch["fused_count"]
        actual_modes.append(branch["actual_mode"])
        if branch["fallback_status"]:
            fallback_status = True
            fallback_reason = fallback_reason or branch["fallback_reason"]

        branch_cands: list[RetrievalCandidate] = branch["candidates"]
        if decision.transformation == "query_decomposition":
            for cand in branch_cands:
                cand.subquery = subq
        all_branch_lists.append(branch_cands)

    if not all_branch_lists:
        merged_candidates: list[RetrievalCandidate] = []
    elif len(all_branch_lists) == 1:
        merged_candidates = all_branch_lists[0]
    else:
        # Fuse results across multi-query / decomposition subqueries via RRF
        accumulated = all_branch_lists[0]
        for next_list in all_branch_lists[1:]:
            accumulated = fuse_rankings(
                accumulated,
                next_list,
                rrf_k=active_cfg.RRF_RANK_CONSTANT,
                top_k=candidate_k,
                strategy_label=decision.chosen_strategy,
            )
        merged_candidates = accumulated
        total_fused_count = len(merged_candidates)

    reranked_candidates, rerank_info = rerank_candidates(
        clean_query,
        merged_candidates,
        top_k=final_top_k,
        max_candidates=candidate_k,
        cfg=active_cfg,
        score_fn=rerank_score_fn,
    )
    if rerank_info.get("fallback"):
        fallback_status = True
        fallback_reason = fallback_reason or rerank_info.get("fallback_reason")

    final_candidates = reranked_candidates
    if expand_parents and final_candidates:
        final_candidates = expand_parent_context(
            final_candidates,
            allowed_document_ids=normalized_allowed,
            parent_lookup_fn=parent_lookup_fn,
        )

    final_context_size = sum(len(c.text) for c in final_candidates)
    total_latency_ms = (time.perf_counter() - total_start) * 1000
    actual_strategy = actual_modes[0] if actual_modes else decision.retriever_mode
    if decision.transformation and not fallback_status:
        actual_strategy = f"{decision.transformation}:{actual_strategy}"

    metrics = collect_retrieval_metrics(
        chosen_strategy=decision.chosen_strategy,
        actual_strategy=actual_strategy,
        lexical_candidate_count=total_lex_count,
        dense_candidate_count=total_dense_count,
        fused_candidate_count=total_fused_count,
        reranked_candidate_count=int(rerank_info.get("rerank_count", 0)),
        final_context_size=final_context_size,
        retrieval_latency_ms=total_latency_ms,
        reranking_latency_ms=float(rerank_info.get("latency_ms", 0.0)),
        transformation_calls=transformation_calls,
        fallback_status=fallback_status,
        fallback_reason=fallback_reason,
    )
    return RetrievalResponse(results=final_candidates, metrics=metrics)
