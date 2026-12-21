"""Backward-compatible re-export of split_document for root-level scripts."""

from backend.app.services.text_splitter import split_document

__all__ = ["split_document"]
