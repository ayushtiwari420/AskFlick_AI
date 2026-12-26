"""Lazy-initialized local cross-encoder reranker for AskFlick Advanced RAG."""

from __future__ import annotations

import logging
import threading
import time
from typing import Any, Callable, Sequence

from app.core.config import Settings, get_settings
from app.services.retrieval_schemas import RetrievalCandidate

logger = logging.getLogger(__name__)

_model_lock = threading.Lock()
_cached_models: dict[tuple[str, str, int], Any] = {}


def _load_cross_encoder(model_name: str, device: str, max_length: int) -> Any:
    """Lazily instantiate and cache a SentenceTransformers CrossEncoder."""
    key = (model_name, device, max_length)
    with _model_lock:
        if key in _cached_models:
            return _cached_models[key]

        from sentence_transformers import CrossEncoder

        logger.info(
            "RERANKER: Loading CrossEncoder model=%s device=%s max_length=%d",
            model_name,
            device,
            max_length,
        )
        model = CrossEncoder(
            model_name,
            device=device,
            max_length=max_length,
        )
        _cached_models[key] = model
        return model


def clear_reranker_cache() -> None:
    """Clear cached CrossEncoder instances (intended for tests)."""
    with _model_lock:
        _cached_models.clear()


def rerank_candidates(
    query: str,
    candidates: Sequence[RetrievalCandidate],
    *,
    top_k: int | None = None,
    max_candidates: int | None = None,
    cfg: Settings | None = None,
    score_fn: Callable[[list[tuple[str, str]]], Sequence[float]] | None = None,
) -> tuple[list[RetrievalCandidate], dict[str, Any]]:
    """Rerank candidates using a local cross-encoder with deterministic ordering and fallback.

    Returns (reranked_candidates, metadata_dict).
    `rerank_score` is a raw cross-encoder score (not cosine similarity or calibrated probability).
    """
    active_cfg = cfg or get_settings()
    candidate_list = list(candidates)
    if not candidate_list:
        return [], {"reranked": False, "rerank_count": 0, "latency_ms": 0.0, "fallback": False}

    bounded_limit = max_candidates if max_candidates is not None else active_cfg.RETRIEVAL_CANDIDATE_K
    to_rerank = candidate_list[: max(1, bounded_limit)]
    final_k = top_k if top_k is not None else len(to_rerank)

    if not active_cfg.RERANKING_ENABLED and score_fn is None:
        sliced = to_rerank[:final_k]
        for idx, item in enumerate(sliced, start=1):
            item.rank = idx
        return sliced, {"reranked": False, "rerank_count": 0, "latency_ms": 0.0, "fallback": False}

    start = time.perf_counter()
    pairs = [(query, cand.text) for cand in to_rerank]

    try:
        if score_fn is not None:
            scores = list(score_fn(pairs))
        else:
            model = _load_cross_encoder(
                active_cfg.RERANKER_MODEL,
                active_cfg.RERANKER_DEVICE,
                active_cfg.RERANKER_MAX_LENGTH,
            )
            raw_scores = model.predict(
                pairs,
                batch_size=active_cfg.RERANKER_BATCH_SIZE,
                show_progress_bar=False,
            )
            scores = [float(s) for s in raw_scores]

        if len(scores) != len(to_rerank):
            raise ValueError(
                f"Reranker returned {len(scores)} scores for {len(to_rerank)} candidates."
            )
    except Exception as exc:
        latency_ms = round((time.perf_counter() - start) * 1000, 2)
        logger.warning("RERANKER: Falling back to prior ranking (%s)", type(exc).__name__)
        fallback_list = to_rerank[:final_k]
        for idx, item in enumerate(fallback_list, start=1):
            item.rank = idx
        return fallback_list, {
            "reranked": False,
            "rerank_count": 0,
            "latency_ms": latency_ms,
            "fallback": True,
            "fallback_reason": f"reranker_unavailable:{type(exc).__name__}",
        }

    scored_items: list[tuple[float, int, str, str, RetrievalCandidate]] = []
    for orig_idx, (cand, score) in enumerate(zip(to_rerank, scores)):
        numeric_score = float(score)
        cand.rerank_score = round(numeric_score, 6)
        scored_items.append(
            (
                -numeric_score,
                orig_idx,
                str(cand.document_id),
                str(cand.chunk_id),
                cand,
            )
        )

    scored_items.sort(key=lambda item: (item[0], item[1], item[2], item[3]))
    reranked = [item[4] for item in scored_items[:final_k]]
    for rank_idx, cand in enumerate(reranked, start=1):
        cand.rank = rank_idx

    latency_ms = round((time.perf_counter() - start) * 1000, 2)
    return reranked, {
        "reranked": True,
        "rerank_count": len(to_rerank),
        "latency_ms": latency_ms,
        "fallback": False,
    }
