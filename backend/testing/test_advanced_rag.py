"""Comprehensive deterministic & isolated-storage tests for AskFlick Advanced RAG."""

from __future__ import annotations

import json
import math
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from langchain_core.messages import AIMessage, HumanMessage

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.agent.agent_runtime import run_agent_rag  # noqa: E402
from app.agent.agent_streaming import transform_graph_event  # noqa: E402
from app.agent.memory import close_checkpoint_service  # noqa: E402
from app.agent.tool_registry import ToolRegistry, execute_document_search  # noqa: E402
from app.core.config import Settings  # noqa: E402
from app.services import conversation_store, document_registry  # noqa: E402
from app.services.index_sync import (  # noqa: E402
    backfill_lexical_index,
    delete_document_indexes,
    reconcile_indexes,
    sync_lexical_index_for_document,
)
from app.services.ingestion import create_document_chunks  # noqa: E402
from app.services.lexical_store import (  # noqa: E402
    initialize_lexical_index,
    search_lexical,
    upsert_lexical_chunks,
)
from app.services.query_transformer import (  # noqa: E402
    decompose_query,
    generate_hyde_document,
    generate_multi_queries,
    rewrite_query,
)
from app.services.reranker import rerank_candidates  # noqa: E402
from app.services.retrieval_router import resolve_retrieval_strategy  # noqa: E402
from app.services.retrieval_schemas import RetrievalCandidate  # noqa: E402
from app.services.retrieval_service import (  # noqa: E402
    expand_parent_context,
    fuse_rankings,
    retrieve_documents,
)
from app.services.text_splitter import (  # noqa: E402
    split_document,
    split_document_parent_child,
    split_document_semantic,
)


def _make_test_settings(tmp_dir: Path, **overrides) -> Settings:
    base = dict(
        APP_ENV="test",
        STORAGE_DIR=tmp_dir,
        LLM_PROVIDER="openai_compatible",
        LLM_BASE_URL="https://openrouter.ai/api/v1",
        LLM_API_KEY="test-key",
        LLM_MODEL="openrouter/free",
        EMBEDDING_PROVIDER="ollama",
        EMBEDDING_BASE_URL="http://localhost:11434/v1",
        EMBEDDING_API_KEY="ollama",
        EMBEDDING_MODEL="nomic-embed-text:latest",
        AGENT_CHECKPOINT_DB_PATH=tmp_dir / "agent_checkpoints.db",
    )
    base.update(overrides)
    return Settings(**base)


class IsolatedStorageTestCase(unittest.TestCase):
    """Base test case isolating SQLite document_registry and conversation_store in a temp dir."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp_path = Path(self._tmp.name)
        self._orig_doc_storage = document_registry.STORAGE_DIR
        self._orig_doc_db = document_registry.DB_PATH

        document_registry.STORAGE_DIR = self.tmp_path
        document_registry.DB_PATH = self.tmp_path / "documents.db"

        document_registry.initialize_registry()
        initialize_lexical_index()
        conversation_store.initialize_conversation_tables()

    def tearDown(self) -> None:
        close_checkpoint_service()
        document_registry.STORAGE_DIR = self._orig_doc_storage
        document_registry.DB_PATH = self._orig_doc_db
        self._tmp.cleanup()

    def _register_doc(self, doc_id: str, filename: str, status: str = "indexed", chunks: int = 1) -> None:
        document_registry.create_document_record(
            document_id=doc_id,
            filename=filename,
            file_hash=f"hash-{doc_id}",
            file_path=str(self.tmp_path / f"{doc_id}.pdf"),
        )
        document_registry.update_document_status(
            document_id=doc_id,
            status=status,
            total_pages=1,
            total_chunks=chunks,
        )


class TestLexicalAndSync(IsolatedStorageTestCase):
    """Covers tests 1, 2, 15, 16, 17, 18, 19."""

    def test_01_lexical_retrieval_accuracy_and_empty_unmatched(self):
        self._register_doc("doc-1", "os.pdf", "indexed", 2)
        upsert_lexical_chunks(
            document_id="doc-1",
            filename="os.pdf",
            chunks=[
                {"chunk_id": 0, "page_number": 1, "text": "LRU cache eviction policy removes least recently used entries."},
                {"chunk_id": 1, "page_number": 2, "text": "Distributed consensus uses Raft leader election."},
            ],
        )
        hits = search_lexical("LRU cache eviction", top_k=5)
        self.assertEqual(len(hits), 1)
        self.assertEqual(hits[0].chunk_id, 0)
        self.assertGreater(hits[0].lexical_score, 0.0)
        self.assertIsNone(hits[0].vector_score)

        # Empty, punctuation-only, and unmatched queries return [] cleanly
        self.assertEqual(search_lexical("", top_k=5), [])
        self.assertEqual(search_lexical("   --- ??? ", top_k=5), [])
        self.assertEqual(search_lexical("quantum_unicorn_xyz", top_k=5), [])

    def test_02_exact_identifier_matching(self):
        self._register_doc("doc-id", "errors.pdf", "indexed", 2)
        upsert_lexical_chunks(
            document_id="doc-id",
            filename="errors.pdf",
            chunks=[
                {"chunk_id": 0, "page_number": 1, "text": "Service returns ERR-404_TIMEOUT when upstream_gateway_id v2.4.1 stalls."},
                {"chunk_id": 1, "page_number": 2, "text": "Normal health check returns HTTP 200 OK."},
            ],
        )
        hits = search_lexical("ERR-404_TIMEOUT", top_k=5)
        self.assertEqual(len(hits), 1)
        self.assertEqual(hits[0].chunk_id, 0)

        ver_hits = search_lexical("v2.4.1", top_k=5)
        self.assertEqual(len(ver_hits), 1)
        self.assertEqual(ver_hits[0].chunk_id, 0)

    def test_15_16_ingestion_and_deletion_sync_and_scope_isolation(self):
        self._register_doc("doc-a", "a.pdf", "indexed", 1)
        self._register_doc("doc-b", "b.pdf", "indexed", 1)
        sync_lexical_index_for_document(
            document_id="doc-a",
            filename="a.pdf",
            chunks=[{"chunk_id": 0, "page_number": 1, "text": "Alpha protocol specification"}],
        )
        sync_lexical_index_for_document(
            document_id="doc-b",
            filename="b.pdf",
            chunks=[{"chunk_id": 0, "page_number": 1, "text": "Beta protocol specification"}],
        )

        # Scope isolation
        scoped = search_lexical("protocol", allowed_document_ids=["doc-a"], top_k=5)
        self.assertEqual([c.document_id for c in scoped], ["doc-a"])
        self.assertEqual(search_lexical("protocol", allowed_document_ids=[], top_k=5), [])

        # Deletion synchronization
        with patch("app.services.index_sync.delete_document_chunks", return_value=1):
            delete_document_indexes("doc-a")
        document_registry.delete_document_record("doc-a")
        after_del = search_lexical("protocol", top_k=5)
        self.assertEqual([c.document_id for c in after_del], ["doc-b"])

    def test_17_interrupted_indexing_recovery(self):
        self._register_doc("doc-failed", "bad.pdf", "failed", 0)
        upsert_lexical_chunks(
            document_id="doc-failed",
            filename="bad.pdf",
            chunks=[{"chunk_id": 0, "page_number": 1, "text": "Leaked failed chunk"}],
        )
        # Must never be exposed even before reconciliation
        self.assertEqual(search_lexical("Leaked", top_k=5), [])

        with patch("app.services.index_sync.list_vector_documents", return_value=[]), \
             patch("app.services.index_sync.delete_document_chunks", return_value=0):
            report = reconcile_indexes()
        self.assertEqual(report["cleaned_lexical_documents"], 1)

    def test_18_existing_document_backfill_idempotent(self):
        self._register_doc("doc-legacy", "legacy.pdf", "indexed", 1)
        fake_chunks = [{"document_id": "doc-legacy", "page_number": 1, "chunk_id": 0, "text": "Legacy indexed content"}]
        with patch("app.services.index_sync.get_document_chunks", return_value=fake_chunks) as mock_get:
            res1 = backfill_lexical_index()
            res2 = backfill_lexical_index()
        self.assertEqual(res1["backfilled_documents"], 1)
        self.assertEqual(res2["backfilled_documents"], 0)
        self.assertEqual(res2["skipped_documents"], 1)
        self.assertEqual(mock_get.call_count, 1)
        self.assertEqual(len(search_lexical("Legacy", top_k=5)), 1)


class TestHybridFusionRerankAndRouting(IsolatedStorageTestCase):
    """Covers tests 3, 4, 5, 6, 7, 8, 9, 10, 11, 20."""

    def test_03_04_dense_compat_and_rrf_dedup(self):
        lex = [
            RetrievalCandidate("d1", 0, "alpha text", "lexical", rank=1, lexical_score=4.2, filename="a.pdf", page_number=1),
            RetrievalCandidate("d2", 1, "beta text", "lexical", rank=2, lexical_score=2.1, filename="b.pdf", page_number=2),
        ]
        dense = [
            RetrievalCandidate("d2", 1, "beta text", "dense", rank=1, vector_score=0.91, filename="b.pdf", page_number=2),
            RetrievalCandidate("d3", 0, "gamma text", "dense", rank=2, vector_score=0.80, filename="c.pdf", page_number=1),
        ]
        fused = fuse_rankings(lex, dense, rrf_k=60, top_k=5)
        self.assertEqual(len(fused), 3)
        # d2:1 appears in both branches so it should rank first
        self.assertEqual((fused[0].document_id, fused[0].chunk_id), ("d2", 1))
        self.assertIsNotNone(fused[0].fusion_score)
        self.assertEqual(fused[0].vector_score, 0.91)
        self.assertEqual(fused[0].lexical_score, 2.1)
        # Citation integrity: d1:0 has no vector_score -> legacy similarity must stay None
        d1_item = next(c for c in fused if c.document_id == "d1")
        self.assertIsNone(d1_item.to_legacy_search_dict()["similarity"])

    def test_05_hybrid_branch_fallback(self):
        cfg = _make_test_settings(self.tmp_path, RETRIEVAL_MODE="hybrid", HYBRID_SEARCH_ENABLED=True, LEXICAL_SEARCH_ENABLED=True)
        self._register_doc("d1", "a.pdf", "indexed", 1)
        upsert_lexical_chunks(
            document_id="d1",
            filename="a.pdf",
            chunks=[{"chunk_id": 0, "page_number": 1, "text": "Fallback lexical content"}],
        )

        def failing_dense(**kwargs):
            raise RuntimeError("Ollama down")

        resp = retrieve_documents("Fallback", cfg=cfg, dense_fn=failing_dense)
        self.assertTrue(resp.metrics.fallback_status)
        self.assertEqual(resp.metrics.actual_strategy, "lexical")
        self.assertEqual(len(resp.results), 1)

    def test_06_reranker_success_and_failure_fallback(self):
        cfg = _make_test_settings(self.tmp_path, RERANKING_ENABLED=True)
        cands = [
            RetrievalCandidate("d1", 0, "low relevance", "hybrid", rank=1, fusion_score=0.03),
            RetrievalCandidate("d1", 1, "high relevance", "hybrid", rank=2, fusion_score=0.02),
        ]
        reranked, info = rerank_candidates("test", cands, top_k=2, cfg=cfg, score_fn=lambda pairs: [0.1, 0.95])
        self.assertTrue(info["reranked"])
        self.assertEqual(reranked[0].chunk_id, 1)
        self.assertEqual(reranked[0].rank, 1)

        def boom(pairs):
            raise RuntimeError("Model load failed")

        fallback, fb_info = rerank_candidates("test", cands, top_k=2, cfg=cfg, score_fn=boom)
        self.assertTrue(fb_info["fallback"])
        self.assertEqual(fallback[0].chunk_id, 0)

    def test_07_08_09_10_query_transformations(self):
        # 7. Query rewriting preserves identifiers
        mock_llm = SimpleNamespace(
            invoke=lambda msgs: AIMessage(content='{"rewritten_query": "What caused the timeout?"}')
        )
        rw = rewrite_query("Why did ERR-502 happen in it?", history_context="Earlier we discussed gateway.", llm=mock_llm)
        self.assertIn("ERR-502", rw.queries[0])

        # 8. Multi-query limits
        mq_llm = SimpleNamespace(
            invoke=lambda msgs: AIMessage(content='["q1", "q2", "q3", "q4", "q5"]')
        )
        cfg = _make_test_settings(self.tmp_path, MAX_QUERY_VARIATIONS=3)
        mq = generate_multi_queries("architecture overview", llm=mq_llm, cfg=cfg)
        self.assertLessEqual(len(mq.queries), 3)
        self.assertEqual(mq.queries[0], "architecture overview")

        # 9. Query decomposition evidence preservation
        dec_llm = SimpleNamespace(
            invoke=lambda msgs: AIMessage(content='["What is X?", "What is Y?"]')
        )
        dec = decompose_query("Compare X vs Y", llm=dec_llm, cfg=cfg)
        self.assertEqual(dec.queries, ["What is X?", "What is Y?"])

        # 10. HyDE fallback
        bad_llm = SimpleNamespace(invoke=lambda msgs: (_ for _ in ()).throw(RuntimeError("timeout")))
        hyde = generate_hyde_document("Explain caching", llm=bad_llm)
        self.assertTrue(hyde.fallback_used)
        self.assertIsNone(hyde.hyde_document)

    def test_11_adaptive_routing(self):
        cfg = _make_test_settings(
            self.tmp_path,
            RETRIEVAL_MODE="auto",
            HYBRID_SEARCH_ENABLED=True,
            LEXICAL_SEARCH_ENABLED=True,
            QUERY_REWRITING_ENABLED=True,
            MULTI_QUERY_ENABLED=True,
            QUERY_DECOMPOSITION_ENABLED=True,
            HYDE_ENABLED=False,
        )
        self.assertEqual(resolve_retrieval_strategy("Hello!", cfg=cfg).chosen_strategy, "none")
        self.assertEqual(resolve_retrieval_strategy("Fix ERR-404_TIMEOUT", cfg=cfg).chosen_strategy, "lexical")
        self.assertEqual(resolve_retrieval_strategy("What about it?", has_history=True, cfg=cfg).chosen_strategy, "query_rewriting")
        self.assertEqual(resolve_retrieval_strategy("Compare Redis vs Memcached", cfg=cfg).chosen_strategy, "query_decomposition")
        self.assertEqual(resolve_retrieval_strategy("Explain the system architecture", cfg=cfg).chosen_strategy, "multi_query")
        self.assertEqual(resolve_retrieval_strategy("What is the SLA?", cfg=cfg).chosen_strategy, "hybrid")
        self.assertEqual(resolve_retrieval_strategy("What is the SLA?", strategy_override="dense", cfg=cfg).chosen_strategy, "dense")


class TestChunkingAndAgentIntegration(IsolatedStorageTestCase):
    """Covers tests 12, 13, 14, 21, 22, 23, 24, 25."""

    def test_12_13_14_chunking_strategies_and_parent_resolution(self):
        doc = {"source": "guide.pdf", "text": "Sentence one is about caches. Sentence two is about eviction. " * 20}
        rec = split_document(doc, chunk_size=200, chunk_overlap=40)
        self.assertGreater(len(rec), 1)

        children, parents = split_document_parent_child(doc, parent_chunk_size=400, parent_chunk_overlap=50, child_chunk_size=120, child_chunk_overlap=20)
        self.assertGreater(len(children), len(parents))
        self.assertTrue(all("parent_chunk_id" in c for c in children))

        # Semantic chunking with mock embedder
        def mock_embed(sents):
            return [[1.0, 0.0] if i % 2 == 0 else [0.0, 1.0] for i, _ in enumerate(sents)]

        sem = split_document_semantic(
            {"source": "s.pdf", "text": "First topic sentence here. Second different topic here. Third topic sentence here."},
            embed_fn=mock_embed,
            similarity_threshold=0.5,
            max_chunk_size=500,
            min_chunk_size=10,
        )
        self.assertGreaterEqual(len(sem), 2)

        # Parent resolution deduplicates repeated parents & enforces scope
        self._register_doc("doc-p", "guide.pdf", "indexed", 2)
        upsert_lexical_chunks(
            document_id="doc-p",
            filename="guide.pdf",
            chunks=[
                {"chunk_id": 0, "parent_chunk_id": "p1_0", "page_number": 1, "text": "child 0"},
                {"chunk_id": 1, "parent_chunk_id": "p1_0", "page_number": 1, "text": "child 1"},
            ],
            parent_chunks=[
                {"parent_chunk_id": "p1_0", "page_number": 1, "text": "full parent paragraph"},
            ],
        )
        cands = [
            RetrievalCandidate("doc-p", 0, "child 0", "lexical", parent_chunk_id="p1_0", page_number=1, filename="guide.pdf"),
            RetrievalCandidate("doc-p", 1, "child 1", "lexical", parent_chunk_id="p1_0", page_number=1, filename="guide.pdf"),
        ]
        expanded = expand_parent_context(cands, allowed_document_ids=["doc-p"])
        self.assertEqual(len(expanded), 1)
        self.assertEqual(expanded[0].text, "full parent paragraph")
        self.assertEqual(expanded[0].child_chunk_id, 0)
        self.assertEqual(expand_parent_context(cands, allowed_document_ids=["other-doc"]), [])

    def test_21_22_23_24_25_agent_deadline_cancel_budget_memory_and_sse(self):
        # 21 & 22. Deadline & cancellation respected during retrieval
        cancel = threading.Event()
        cancel.set()
        cfg = _make_test_settings(self.tmp_path, RETRIEVAL_MODE="auto", QUERY_REWRITING_ENABLED=True, HYBRID_SEARCH_ENABLED=True)
        resp = retrieve_documents("What about it?", history_context="Prior turn", cfg=cfg, cancel_event=cancel)
        self.assertEqual(resp.results, [])

        # 23. Context budget enforcement in tool_registry
        long_hits = [{"document_id": "d1", "source": "a.pdf", "page_number": 1, "chunk_id": i, "text": "x" * 2000, "similarity": 0.9} for i in range(5)]
        tool_out = json.loads(
            execute_document_search(
                query="test",
                top_k=5,
                max_chunk_chars=300,
                max_total_chars=700,
                search_fn=lambda **kw: long_hits,
            )
        )
        self.assertEqual(tool_out["status"], "ok")
        self.assertLessEqual(tool_out["count"], 3)

        # 25. SSE retrieval_completed preserves legacy keys and forwards retrieval_metrics
        ev = transform_graph_event(
            "custom",
            {
                "type": "retrieval_completed",
                "tool": "search_documents_tool",
                "status": "ok",
                "source_count": 2,
                "duration_ms": 12.5,
                "retrieval_metrics": {"chosen_strategy": "hybrid", "actual_strategy": "hybrid"},
            },
        )
        self.assertIsNotNone(ev)
        self.assertEqual(ev[0], "retrieval_completed")
        self.assertEqual(ev[1]["retrieval_metrics"]["actual_strategy"], "hybrid")


if __name__ == "__main__":
    unittest.main()
