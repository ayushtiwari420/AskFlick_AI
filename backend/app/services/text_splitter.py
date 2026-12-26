import math
import re
from typing import Callable

from langchain_text_splitters import RecursiveCharacterTextSplitter

_ABBREV_RE = re.compile(
    r"\b(?:Dr|Mr|Mrs|Ms|Prof|Sr|Jr|vs|etc|e\.g|i\.e|Fig|No|Eq)\.",
    re.IGNORECASE,
)
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(\[])")


def split_document(document: dict, chunk_size: int = 500, chunk_overlap: int = 100) -> list[dict]:
    """Split a document dictionary into indexed text chunks."""
    # Ensure the top-level input is a dictionary before accessing keys.
    if not isinstance(document, dict):
        raise TypeError("document must be a dictionary.")

    source = document.get("source")
    text = document.get("text")

    # Validate that both required fields exist and are non-empty strings.
    if not isinstance(source, str) or not source.strip():
        raise ValueError("document['source'] must be a non-empty string.")
    if not isinstance(text, str) or not text.strip():
        raise ValueError("document['text'] must be a non-empty string.")

    # Reject booleans (a subclass of int in Python) and non-positive chunk sizes.
    if isinstance(chunk_size, bool) or not isinstance(chunk_size, int) or chunk_size <= 0:
        raise ValueError("chunk_size must be a positive integer.")

    # Ensure overlap is a non-negative integer strictly smaller than chunk_size.
    if (
        isinstance(chunk_overlap, bool)
        or not isinstance(chunk_overlap, int)
        or chunk_overlap < 0
        or chunk_overlap >= chunk_size
    ):
        raise ValueError("chunk_overlap must be a non-negative integer smaller than chunk_size.")

    # Initialize LangChain's recursive splitter with the validated parameters.
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )

    # Split the raw text and attach sequential zero-based chunk IDs and source metadata.
    chunks = splitter.split_text(text)
    return [
        {
            "chunk_id": idx,
            "source": source,
            "text": chunk,
        }
        for idx, chunk in enumerate(chunks)
    ]


def split_document_parent_child(
    document: dict,
    *,
    parent_chunk_size: int = 1200,
    parent_chunk_overlap: int = 150,
    child_chunk_size: int = 300,
    child_chunk_overlap: int = 50,
    parent_id_prefix: str = "p",
) -> tuple[list[dict], list[dict]]:
    """Split a document into parent chunks and linked smaller child chunks."""
    if not isinstance(document, dict):
        raise TypeError("document must be a dictionary.")

    source = document.get("source")
    text = document.get("text")
    if not isinstance(source, str) or not source.strip():
        raise ValueError("document['source'] must be a non-empty string.")
    if not isinstance(text, str) or not text.strip():
        raise ValueError("document['text'] must be a non-empty string.")

    if child_chunk_size >= parent_chunk_size:
        raise ValueError("child_chunk_size must be smaller than parent_chunk_size.")

    parent_splitter = RecursiveCharacterTextSplitter(
        chunk_size=parent_chunk_size,
        chunk_overlap=parent_chunk_overlap,
    )
    child_splitter = RecursiveCharacterTextSplitter(
        chunk_size=child_chunk_size,
        chunk_overlap=child_chunk_overlap,
    )

    parent_texts = parent_splitter.split_text(text)
    parents: list[dict] = []
    children: list[dict] = []
    child_idx = 0

    for p_idx, p_text in enumerate(parent_texts):
        parent_id = f"{parent_id_prefix}{p_idx}"
        parents.append(
            {
                "parent_chunk_id": parent_id,
                "source": source,
                "text": p_text,
            }
        )
        for c_text in child_splitter.split_text(p_text):
            children.append(
                {
                    "chunk_id": child_idx,
                    "parent_chunk_id": parent_id,
                    "source": source,
                    "text": c_text,
                    "parent_text": p_text,
                }
            )
            child_idx += 1

    return children, parents


def segment_sentences(text: str) -> list[str]:
    """Segment text into sentences while preserving abbreviations and decimal numbers."""
    if not isinstance(text, str) or not text.strip():
        return []

    protected = _ABBREV_RE.sub(lambda m: m.group(0).replace(".", "<DOT>"), text.strip())
    protected = re.sub(r"(\d)\.(\d)", r"\1<DOT>\2", protected)
    raw_sentences = _SENTENCE_SPLIT_RE.split(protected)
    sentences = [
        s.replace("<DOT>", ".").strip()
        for s in raw_sentences
        if s and s.strip()
    ]
    return sentences if sentences else [text.strip()]


def _cosine_similarity(vec_a: list[float], vec_b: list[float]) -> float:
    dot = sum(a * b for a, b in zip(vec_a, vec_b))
    norm_a = math.sqrt(sum(a * a for a in vec_a))
    norm_b = math.sqrt(sum(b * b for b in vec_b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


def split_document_semantic(
    document: dict,
    *,
    embed_fn: Callable[[list[str]], list[list[float]]],
    similarity_threshold: float = 0.75,
    max_chunk_size: int = 800,
    min_chunk_size: int = 150,
    batch_size: int = 16,
) -> list[dict]:
    """Split a document at semantic topic boundaries using batched sentence embeddings."""
    if not isinstance(document, dict):
        raise TypeError("document must be a dictionary.")

    source = document.get("source")
    text = document.get("text")
    if not isinstance(source, str) or not source.strip():
        raise ValueError("document['source'] must be a non-empty string.")
    if not isinstance(text, str) or not text.strip():
        raise ValueError("document['text'] must be a non-empty string.")
    if not callable(embed_fn):
        raise TypeError("embed_fn must be callable.")

    sentences = segment_sentences(text)
    if len(sentences) <= 1:
        return split_document(document, chunk_size=max_chunk_size, chunk_overlap=min(100, max_chunk_size // 5))

    all_embeddings: list[list[float]] = []
    for start in range(0, len(sentences), batch_size):
        batch = sentences[start : start + batch_size]
        batch_vectors = embed_fn(batch)
        if len(batch_vectors) != len(batch):
            raise ValueError("embed_fn returned mismatched number of embeddings.")
        all_embeddings.extend(batch_vectors)

    chunks_text: list[str] = []
    current_group: list[str] = [sentences[0]]
    current_len = len(sentences[0])

    for idx in range(1, len(sentences)):
        sent = sentences[idx]
        sim = _cosine_similarity(all_embeddings[idx - 1], all_embeddings[idx])
        projected_len = current_len + 1 + len(sent)

        should_split = (
            projected_len > max_chunk_size
            or (sim < similarity_threshold and current_len >= min_chunk_size)
        )
        if should_split:
            chunks_text.append(" ".join(current_group))
            current_group = [sent]
            current_len = len(sent)
        else:
            current_group.append(sent)
            current_len = projected_len

    if current_group:
        tail = " ".join(current_group)
        if chunks_text and len(tail) < min_chunk_size and len(chunks_text[-1]) + 1 + len(tail) <= max_chunk_size:
            chunks_text[-1] = f"{chunks_text[-1]} {tail}"
        else:
            chunks_text.append(tail)

    # Enforce hard upper bound if a single sentence exceeded max_chunk_size
    final_chunks: list[str] = []
    for chunk_str in chunks_text:
        if len(chunk_str) > max_chunk_size:
            sub_splitter = RecursiveCharacterTextSplitter(
                chunk_size=max_chunk_size,
                chunk_overlap=min(80, max_chunk_size // 5),
            )
            final_chunks.extend(sub_splitter.split_text(chunk_str))
        else:
            final_chunks.append(chunk_str)

    return [
        {
            "chunk_id": idx,
            "source": source,
            "text": chunk,
        }
        for idx, chunk in enumerate(final_chunks)
    ]
