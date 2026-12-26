"""Deterministic, configurable adaptive retrieval router for AskFlick."""

from __future__ import annotations

import re
from dataclasses import dataclass

from app.core.config import Settings, get_settings
from app.services.query_transformer import extract_technical_identifiers

_NON_RETRIEVAL_RE = re.compile(
    r"^\s*(?:hi|hello|hey|thanks|thank you|good morning|good evening|bye|ok|okay)\s*[!.]*\s*$",
    re.IGNORECASE,
)
_FOLLOWUP_RE = re.compile(
    r"\b(?:it|its|they|them|their|those|these|that|this|previous|above|earlier|follow[- ]up)\b",
    re.IGNORECASE,
)
_COMPARISON_RE = re.compile(
    r"\b(?:compare|comparison|difference|differences|versus|vs\.?|contrast|pros and cons)\b",
    re.IGNORECASE,
)
_BROAD_EXPLORATORY_RE = re.compile(
    r"\b(?:overview|explain|summarize|summary|architecture|how does|what are all|list all)\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class RoutingDecision:
    """Resolved retrieval routing plan."""

    chosen_strategy: str
    retriever_mode: str  # "none" | "dense" | "lexical" | "hybrid"
    transformation: str | None = None  # None | "query_rewriting" | "multi_query" | "query_decomposition" | "hyde"
    reason: str = "default"


def resolve_retrieval_strategy(
    query: str,
    *,
    has_history: bool = False,
    strategy_override: str | None = None,
    cfg: Settings | None = None,
) -> RoutingDecision:
    """Select a deterministic retrieval strategy without unbounded LLM classification calls."""
    active_cfg = cfg or get_settings()
    clean_query = " ".join((query or "").split())

    if strategy_override is not None:
        override = strategy_override.strip().lower()
        if override == "none":
            return RoutingDecision("none", "none", None, "explicit_override")
        if override in {"dense", "lexical", "hybrid"}:
            return RoutingDecision(override, override, None, "explicit_override")
        if override == "query_rewriting":
            base = "hybrid" if active_cfg.HYBRID_SEARCH_ENABLED else "dense"
            return RoutingDecision("query_rewriting", base, "query_rewriting", "explicit_override")
        if override == "multi_query":
            base = "hybrid" if active_cfg.HYBRID_SEARCH_ENABLED else "dense"
            return RoutingDecision("multi_query", base, "multi_query", "explicit_override")
        if override == "query_decomposition":
            base = "hybrid" if active_cfg.HYBRID_SEARCH_ENABLED else "dense"
            return RoutingDecision("query_decomposition", base, "query_decomposition", "explicit_override")
        if override == "hyde":
            if not active_cfg.HYDE_ENABLED:
                base = "hybrid" if active_cfg.HYBRID_SEARCH_ENABLED else "dense"
                return RoutingDecision(base, base, None, "hyde_disabled_fallback")
            return RoutingDecision("hyde", "dense", "hyde", "explicit_override")
        raise ValueError(f"Unsupported retrieval strategy override: {strategy_override}")

    if _NON_RETRIEVAL_RE.match(clean_query):
        return RoutingDecision("none", "none", None, "non_retrieval_greeting")

    # Respect explicit static mode when auto-routing is not selected
    if active_cfg.RETRIEVAL_MODE != "auto":
        mode = active_cfg.RETRIEVAL_MODE
        if mode == "hybrid" and not active_cfg.HYBRID_SEARCH_ENABLED:
            mode = "dense"
        elif mode == "lexical" and not active_cfg.LEXICAL_SEARCH_ENABLED:
            mode = "dense"
        return RoutingDecision(mode, mode, None, "configured_static_mode")

    # Auto-routing rules (deterministic, ordered by specificity)
    identifiers = extract_technical_identifiers(clean_query)
    if identifiers and active_cfg.LEXICAL_SEARCH_ENABLED:
        return RoutingDecision("lexical", "lexical", None, "exact_identifier_detected")

    base_mode = "hybrid" if active_cfg.HYBRID_SEARCH_ENABLED else "dense"

    if has_history and active_cfg.QUERY_REWRITING_ENABLED and _FOLLOWUP_RE.search(clean_query):
        return RoutingDecision("query_rewriting", base_mode, "query_rewriting", "context_dependent_followup")

    if active_cfg.QUERY_DECOMPOSITION_ENABLED and _COMPARISON_RE.search(clean_query):
        return RoutingDecision("query_decomposition", base_mode, "query_decomposition", "complex_comparison")

    if active_cfg.MULTI_QUERY_ENABLED and _BROAD_EXPLORATORY_RE.search(clean_query):
        return RoutingDecision("multi_query", base_mode, "multi_query", "broad_exploratory")

    if active_cfg.HYDE_ENABLED:
        return RoutingDecision("hyde", "dense", "hyde", "experimental_hyde_enabled")

    return RoutingDecision(base_mode, base_mode, None, "general_retrieval")
