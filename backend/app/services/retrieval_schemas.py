"""Standardized retrieval result and telemetry schemas for AskFlick Advanced RAG."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class RetrievalCandidate:
    """Standardized retrieval candidate shared across lexical, dense, fusion, and reranking stages.

    Note:
        `vector_score` represents cosine similarity (1 - cosine_distance).
        `lexical_score` represents a positive BM25 relevance score (not cosine similarity or probability).
        `fusion_score` represents a Reciprocal Rank Fusion score (not cosine similarity or probability).
        `rerank_score` represents a cross-encoder logit/relevance score (not cosine similarity or probability).
    """

    document_id: str
    chunk_id: int | str
    text: str
    retrieval_strategy: str
    rank: int = 1
    parent_chunk_id: int | str | None = None
    filename: str | None = None
    page_number: int | None = None
    vector_score: float | None = None
    lexical_score: float | None = None
    fusion_score: float | None = None
    rerank_score: float | None = None
    subquery: str | None = None
    child_chunk_id: int | str | None = None
    child_text: str | None = None

    def stable_key(self) -> tuple[str, str]:
        """Return a stable (document_id, chunk_id) deduplication key."""
        return (str(self.document_id), str(self.chunk_id))

    def to_dict(self) -> dict[str, Any]:
        """Serialize candidate to a JSON-safe dictionary."""
        return asdict(self)

    def to_legacy_search_dict(self) -> dict[str, Any]:
        """Convert candidate into the legacy vector_store.search_documents dict contract.

        Only `vector_score` is mapped to `similarity`/`distance`; BM25, RRF, and
        rerank scores are never misrepresented as cosine similarity.
        """
        payload: dict[str, Any] = {
            "document_id": self.document_id,
            "source": self.filename,
            "page_number": self.page_number,
            "chunk_id": self.chunk_id,
            "text": self.text,
            "retrieval_strategy": self.retrieval_strategy,
            "rank": self.rank,
        }
        if self.parent_chunk_id is not None:
            payload["parent_chunk_id"] = self.parent_chunk_id
        if self.child_chunk_id is not None:
            payload["child_chunk_id"] = self.child_chunk_id
        if self.subquery is not None:
            payload["subquery"] = self.subquery
        if self.vector_score is not None:
            payload["similarity"] = float(self.vector_score)
            payload["distance"] = float(1.0 - self.vector_score)
            payload["vector_score"] = float(self.vector_score)
        else:
            payload["similarity"] = None
            payload["vector_score"] = None
        if self.lexical_score is not None:
            payload["lexical_score"] = float(self.lexical_score)
        if self.fusion_score is not None:
            payload["fusion_score"] = float(self.fusion_score)
        if self.rerank_score is not None:
            payload["rerank_score"] = float(self.rerank_score)
        return payload


@dataclass
class RetrievalMetrics:
    """Safe, non-sensitive retrieval observability telemetry."""

    chosen_strategy: str
    actual_strategy: str
    lexical_candidate_count: int = 0
    dense_candidate_count: int = 0
    fused_candidate_count: int = 0
    reranked_candidate_count: int = 0
    final_context_size: int = 0
    retrieval_latency_ms: float = 0.0
    reranking_latency_ms: float = 0.0
    transformation_calls: int = 0
    fallback_status: bool = False
    fallback_reason: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize metrics to a JSON-safe dictionary."""
        return asdict(self)


@dataclass
class RetrievalResponse:
    """Unified output returned by the central retrieval service."""

    results: list[RetrievalCandidate] = field(default_factory=list)
    metrics: RetrievalMetrics = field(
        default_factory=lambda: RetrievalMetrics(
            chosen_strategy="dense",
            actual_strategy="dense",
        )
    )

    def to_legacy_results(self) -> list[dict[str, Any]]:
        """Return results formatted for legacy vector_store.search_documents callers."""
        return [candidate.to_legacy_search_dict() for candidate in self.results]
