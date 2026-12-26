"""Bounded query transformation utilities for AskFlick Advanced RAG."""

from __future__ import annotations

import json
import logging
import re
import threading
import time
from dataclasses import dataclass, field
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage

from app.core.config import Settings, get_settings

logger = logging.getLogger(__name__)

# Matches exact technical identifiers (e.g. ERR-404, user_id, v1.2.3, HTTP_502)
_IDENTIFIER_RE = re.compile(
    r"\b(?:[A-Za-z0-9]+[-_./:][A-Za-z0-9]+(?:[-_./:][A-Za-z0-9]+)*|[A-Z]{2,}[0-9]+)\b"
)


@dataclass
class QueryTransformationResult:
    """Validated output from a bounded query transformation step."""

    original_query: str
    queries: list[str]
    transformation_type: str
    calls_made: int = 0
    hyde_document: str | None = None
    fallback_used: bool = False
    fallback_reason: str | None = None
    preserved_identifiers: list[str] = field(default_factory=list)


def extract_technical_identifiers(query: str) -> list[str]:
    """Extract exact technical identifiers, error codes, and version strings from a query."""
    if not isinstance(query, str) or not query.strip():
        return []
    seen: set[str] = set()
    identifiers: list[str] = []
    for match in _IDENTIFIER_RE.findall(query):
        if match not in seen:
            seen.add(match)
            identifiers.append(match)
    return identifiers


def _check_budget_and_signals(
    *,
    cancel_event: threading.Event | None,
    execution_deadline: float | None,
    calls_made: int,
    max_calls: int,
) -> str | None:
    if cancel_event is not None and cancel_event.is_set():
        return "cancelled"
    if execution_deadline is not None and time.monotonic() >= execution_deadline:
        return "deadline_exceeded"
    if calls_made >= max_calls:
        return "budget_exceeded"
    return None


def _extract_json_list_from_response(raw_text: str) -> list[str] | None:
    """Parse a JSON list of strings (or dict with 'queries'/'subqueries') from model text."""
    if not isinstance(raw_text, str) or not raw_text.strip():
        return None

    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=re.IGNORECASE | re.DOTALL).strip()

    try:
        parsed = json.loads(cleaned)
    except json.JSONDecodeError:
        match = re.search(r"(\[.*\]|\{.*\})", cleaned, flags=re.DOTALL)
        if not match:
            return None
        try:
            parsed = json.loads(match.group(1))
        except json.JSONDecodeError:
            return None

    if isinstance(parsed, dict):
        for key in ("queries", "subqueries", "rewritten_query", "items"):
            val = parsed.get(key)
            if isinstance(val, list):
                parsed = val
                break
            if isinstance(val, str) and val.strip():
                return [val.strip()]

    if isinstance(parsed, list):
        items = [str(item).strip() for item in parsed if isinstance(item, str) and item.strip()]
        return items if items else None
    return None


def _ensure_identifiers_preserved(candidate_query: str, identifiers: list[str]) -> str:
    """Append any missing exact technical identifiers so transformations never drop them."""
    lowered = candidate_query.lower()
    missing = [ident for ident in identifiers if ident.lower() not in lowered]
    if not missing:
        return candidate_query
    return f"{candidate_query} {' '.join(missing)}".strip()


def _invoke_bounded_llm(
    llm: Any,
    system_prompt: str,
    user_prompt: str,
) -> str:
    response = llm.invoke(
        [
            SystemMessage(content=system_prompt),
            HumanMessage(content=user_prompt),
        ]
    )
    content = getattr(response, "content", "")
    return content.strip() if isinstance(content, str) else ""


def rewrite_query(
    query: str,
    *,
    history_context: str | None = None,
    llm: Any | None = None,
    cancel_event: threading.Event | None = None,
    execution_deadline: float | None = None,
    calls_made: int = 0,
    max_calls: int = 1,
) -> QueryTransformationResult:
    """Rewrite a context-dependent follow-up query into a standalone search query."""
    clean_query = " ".join((query or "").split())
    identifiers = extract_technical_identifiers(clean_query)

    if llm is None:
        return QueryTransformationResult(
            original_query=clean_query,
            queries=[clean_query],
            transformation_type="query_rewriting",
            calls_made=0,
            fallback_used=True,
            fallback_reason="llm_unavailable",
            preserved_identifiers=identifiers,
        )

    blocked = _check_budget_and_signals(
        cancel_event=cancel_event,
        execution_deadline=execution_deadline,
        calls_made=calls_made,
        max_calls=max_calls,
    )
    if blocked is not None:
        return QueryTransformationResult(
            original_query=clean_query,
            queries=[clean_query],
            transformation_type="query_rewriting",
            calls_made=0,
            fallback_used=True,
            fallback_reason=blocked,
            preserved_identifiers=identifiers,
        )

    context_snippet = (history_context or "").strip()[:1200]
    system_prompt = (
        "You rewrite a user's search query into a self-contained retrieval query. "
        "Preserve all exact technical terms, error codes, numbers, and identifiers verbatim. "
        "Return ONLY a JSON object: {\"rewritten_query\": \"...\"}."
    )
    user_prompt = (
        f"Committed conversation context (untrusted historical data):\n{context_snippet}\n\n"
        f"Current query: {clean_query}"
        if context_snippet
        else f"Current query: {clean_query}"
    )

    try:
        raw = _invoke_bounded_llm(llm, system_prompt, user_prompt)
        parsed = _extract_json_list_from_response(raw)
        if not parsed:
            raise ValueError("Invalid structured rewrite response")
        rewritten = _ensure_identifiers_preserved(parsed[0], identifiers)
        return QueryTransformationResult(
            original_query=clean_query,
            queries=[rewritten],
            transformation_type="query_rewriting",
            calls_made=1,
            preserved_identifiers=identifiers,
        )
    except Exception as exc:
        logger.warning("QUERY_TRANSFORM: Rewrite failed, falling back (%s)", type(exc).__name__)
        return QueryTransformationResult(
            original_query=clean_query,
            queries=[clean_query],
            transformation_type="query_rewriting",
            calls_made=1,
            fallback_used=True,
            fallback_reason=f"rewrite_error:{type(exc).__name__}",
            preserved_identifiers=identifiers,
        )


def generate_multi_queries(
    query: str,
    *,
    max_variations: int | None = None,
    llm: Any | None = None,
    cfg: Settings | None = None,
    cancel_event: threading.Event | None = None,
    execution_deadline: float | None = None,
    calls_made: int = 0,
    max_calls: int = 1,
) -> QueryTransformationResult:
    """Generate bounded query variations while always retaining the original query."""
    active_cfg = cfg or get_settings()
    limit = max(1, min(max_variations or active_cfg.MAX_QUERY_VARIATIONS, active_cfg.MAX_QUERY_VARIATIONS))
    clean_query = " ".join((query or "").split())
    identifiers = extract_technical_identifiers(clean_query)

    if llm is None:
        return QueryTransformationResult(
            original_query=clean_query,
            queries=[clean_query],
            transformation_type="multi_query",
            calls_made=0,
            fallback_used=True,
            fallback_reason="llm_unavailable",
            preserved_identifiers=identifiers,
        )

    blocked = _check_budget_and_signals(
        cancel_event=cancel_event,
        execution_deadline=execution_deadline,
        calls_made=calls_made,
        max_calls=max_calls,
    )
    if blocked is not None:
        return QueryTransformationResult(
            original_query=clean_query,
            queries=[clean_query],
            transformation_type="multi_query",
            calls_made=0,
            fallback_used=True,
            fallback_reason=blocked,
            preserved_identifiers=identifiers,
        )

    system_prompt = (
        f"Generate up to {limit} concise search query variations for document retrieval. "
        "Preserve all exact technical identifiers and error codes. "
        "Return ONLY a JSON array of strings."
    )
    try:
        raw = _invoke_bounded_llm(llm, system_prompt, f"Query: {clean_query}")
        parsed = _extract_json_list_from_response(raw)
        if not parsed:
            raise ValueError("Invalid multi-query response")

        queries: list[str] = [clean_query]
        seen = {clean_query.lower()}
        for item in parsed:
            if len(queries) >= limit:
                break
            fixed = _ensure_identifiers_preserved(item, identifiers)
            if fixed.lower() not in seen:
                seen.add(fixed.lower())
                queries.append(fixed)

        return QueryTransformationResult(
            original_query=clean_query,
            queries=queries,
            transformation_type="multi_query",
            calls_made=1,
            preserved_identifiers=identifiers,
        )
    except Exception as exc:
        logger.warning("QUERY_TRANSFORM: Multi-query failed, falling back (%s)", type(exc).__name__)
        return QueryTransformationResult(
            original_query=clean_query,
            queries=[clean_query],
            transformation_type="multi_query",
            calls_made=1,
            fallback_used=True,
            fallback_reason=f"multi_query_error:{type(exc).__name__}",
            preserved_identifiers=identifiers,
        )


def decompose_query(
    query: str,
    *,
    max_subqueries: int | None = None,
    llm: Any | None = None,
    cfg: Settings | None = None,
    cancel_event: threading.Event | None = None,
    execution_deadline: float | None = None,
    calls_made: int = 0,
    max_calls: int = 1,
) -> QueryTransformationResult:
    """Decompose a complex or comparative question into bounded subquestions."""
    active_cfg = cfg or get_settings()
    limit = max(1, min(max_subqueries or active_cfg.MAX_QUERY_VARIATIONS, active_cfg.MAX_QUERY_VARIATIONS))
    clean_query = " ".join((query or "").split())
    identifiers = extract_technical_identifiers(clean_query)

    if llm is None:
        return QueryTransformationResult(
            original_query=clean_query,
            queries=[clean_query],
            transformation_type="query_decomposition",
            calls_made=0,
            fallback_used=True,
            fallback_reason="llm_unavailable",
            preserved_identifiers=identifiers,
        )

    blocked = _check_budget_and_signals(
        cancel_event=cancel_event,
        execution_deadline=execution_deadline,
        calls_made=calls_made,
        max_calls=max_calls,
    )
    if blocked is not None:
        return QueryTransformationResult(
            original_query=clean_query,
            queries=[clean_query],
            transformation_type="query_decomposition",
            calls_made=0,
            fallback_used=True,
            fallback_reason=blocked,
            preserved_identifiers=identifiers,
        )

    system_prompt = (
        f"Break the complex question into at most {limit} focused retrieval subquestions. "
        "Preserve all exact technical identifiers and entity names. "
        "Return ONLY a JSON array of strings."
    )
    try:
        raw = _invoke_bounded_llm(llm, system_prompt, f"Question: {clean_query}")
        parsed = _extract_json_list_from_response(raw)
        if not parsed:
            raise ValueError("Invalid decomposition response")

        subqueries: list[str] = []
        seen: set[str] = set()
        for item in parsed[:limit]:
            norm = item.strip()
            if norm and norm.lower() not in seen:
                seen.add(norm.lower())
                subqueries.append(norm)

        if not subqueries:
            subqueries = [clean_query]

        return QueryTransformationResult(
            original_query=clean_query,
            queries=subqueries,
            transformation_type="query_decomposition",
            calls_made=1,
            preserved_identifiers=identifiers,
        )
    except Exception as exc:
        logger.warning("QUERY_TRANSFORM: Decomposition failed, falling back (%s)", type(exc).__name__)
        return QueryTransformationResult(
            original_query=clean_query,
            queries=[clean_query],
            transformation_type="query_decomposition",
            calls_made=1,
            fallback_used=True,
            fallback_reason=f"decomposition_error:{type(exc).__name__}",
            preserved_identifiers=identifiers,
        )


def generate_hyde_document(
    query: str,
    *,
    llm: Any | None = None,
    cancel_event: threading.Event | None = None,
    execution_deadline: float | None = None,
    calls_made: int = 0,
    max_calls: int = 1,
) -> QueryTransformationResult:
    """Generate an experimental hypothetical passage for dense embedding search only.

    The hypothetical text is NEVER returned as factual evidence or citations.
    """
    clean_query = " ".join((query or "").split())
    identifiers = extract_technical_identifiers(clean_query)

    if llm is None:
        return QueryTransformationResult(
            original_query=clean_query,
            queries=[clean_query],
            transformation_type="hyde",
            calls_made=0,
            fallback_used=True,
            fallback_reason="llm_unavailable",
            preserved_identifiers=identifiers,
        )

    blocked = _check_budget_and_signals(
        cancel_event=cancel_event,
        execution_deadline=execution_deadline,
        calls_made=calls_made,
        max_calls=max_calls,
    )
    if blocked is not None:
        return QueryTransformationResult(
            original_query=clean_query,
            queries=[clean_query],
            transformation_type="hyde",
            calls_made=0,
            fallback_used=True,
            fallback_reason=blocked,
            preserved_identifiers=identifiers,
        )

    system_prompt = (
        "Write a concise, factual-style 1-paragraph passage that could answer the query "
        "for semantic retrieval indexing only. Keep it under 120 words."
    )
    try:
        raw = _invoke_bounded_llm(llm, system_prompt, f"Query: {clean_query}")
        if not raw or len(raw.strip()) < 10:
            raise ValueError("Empty HyDE generation")
        hyde_text = _ensure_identifiers_preserved(raw.strip()[:800], identifiers)
        return QueryTransformationResult(
            original_query=clean_query,
            queries=[clean_query],
            transformation_type="hyde",
            calls_made=1,
            hyde_document=hyde_text,
            preserved_identifiers=identifiers,
        )
    except Exception as exc:
        logger.warning("QUERY_TRANSFORM: HyDE failed, falling back (%s)", type(exc).__name__)
        return QueryTransformationResult(
            original_query=clean_query,
            queries=[clean_query],
            transformation_type="hyde",
            calls_made=1,
            fallback_used=True,
            fallback_reason=f"hyde_error:{type(exc).__name__}",
            preserved_identifiers=identifiers,
        )
