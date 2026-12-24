"""
PR-06 Persistent Full-Document Vector Index & Versioned Embedding Cache.

Eliminates pre-embedding pool truncation on large documents (500+ chunks) by indexing
missing chunks during retrieval and persisting normalized float32 vectors
in SQLite keyed by:
  (document_sha256, chunk_id, chunk_content_hash, parser_version,
   preprocess_config_hash, model_id, model_revision, dimension).

Explicit index lifecycle states: PENDING, BUILDING, READY, FAILED, STALE.
"""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
import hashlib
import os
from pathlib import Path
import sqlite3
import threading
import time
from typing import Any, Iterable, Mapping

import httpx
import numpy as np

from agents.agent1_retrieval.tools.remote_dense import DenseRetrievalError, RemoteDenseRetriever
from agents.agent1_retrieval.tools.worker_capabilities import (
    resolve_embedding_batch_size,
    resolve_embedding_max_chars,
    resolve_embedding_query_max_chars,
)
from core.config import get_run_settings
from core.pdf_ingest import parser_version
from core.state import compute_content_hash
from core.task_scheduler import effective_http_timeout, raise_if_task_cancelled


class VectorIndexState(str, Enum):
    PENDING = "PENDING"
    BUILDING = "BUILDING"
    READY = "READY"
    FAILED = "FAILED"
    STALE = "STALE"


def _utc_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def compute_preprocess_config_hash(*, passage_max_len: int, input_type: str = "passage") -> str:
    raw = f"max_len={int(passage_max_len)}|input_type={input_type}|norm=l2"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


class PersistentVectorIndex:
    """Thread-safe SQLite-backed vector index with versioned cache keys and lifecycle state tracking."""

    def __init__(self, db_path: str | Path | None = None) -> None:
        self._explicit_path = str(db_path) if db_path else None
        self._lock = threading.RLock()
        self._inflight_lock = threading.Lock()
        self._inflight_events: dict[tuple[str, str, str, str, str, str, str, int], threading.Event] = {}
        self._initialized_paths: set[str] = set()

    @property
    def db_path(self) -> str:
        if self._explicit_path:
            return self._explicit_path
        idx_dir = getattr(get_run_settings(), "INDEX_DIR", "") or os.path.join(
            getattr(get_run_settings(), "DATA_DIR", "."), "index"
        )
        return os.path.join(idx_dir, "vector_index.db")

    def _connect(self) -> sqlite3.Connection:
        path = self.db_path
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(path, timeout=30.0, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        if path not in self._initialized_paths:
            with self._lock:
                if path not in self._initialized_paths:
                    self._init_schema(conn)
                    self._initialized_paths.add(path)
        return conn

    @staticmethod
    def _init_schema(conn: sqlite3.Connection) -> None:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS vector_index_status (
                document_sha256 TEXT NOT NULL,
                parser_version TEXT NOT NULL,
                preprocess_config_hash TEXT NOT NULL,
                model_id TEXT NOT NULL,
                model_revision TEXT NOT NULL,
                dimension INTEGER NOT NULL,
                state TEXT NOT NULL,
                total_chunks INTEGER DEFAULT 0,
                indexed_chunks INTEGER DEFAULT 0,
                error_message TEXT DEFAULT '',
                updated_at TEXT NOT NULL,
                PRIMARY KEY (
                    document_sha256, parser_version, preprocess_config_hash,
                    model_id, model_revision, dimension
                )
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS chunk_embeddings (
                document_sha256 TEXT NOT NULL,
                chunk_id TEXT NOT NULL,
                chunk_content_hash TEXT NOT NULL,
                parser_version TEXT NOT NULL,
                preprocess_config_hash TEXT NOT NULL,
                model_id TEXT NOT NULL,
                model_revision TEXT NOT NULL,
                dimension INTEGER NOT NULL,
                vector_blob BLOB NOT NULL,
                created_at TEXT NOT NULL,
                PRIMARY KEY (
                    document_sha256, chunk_id, chunk_content_hash,
                    parser_version, preprocess_config_hash,
                    model_id, model_revision, dimension
                )
            )
            """
        )
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_chunk_emb_doc_model ON chunk_embeddings "
            "(document_sha256, model_id, model_revision, dimension)"
        )
        conn.commit()

    def _notify_volume(self, reason: str) -> None:
        try:
            from core.db import notify_persistent_write

            notify_persistent_write(reason)
        except Exception:
            pass

    def set_status(
        self,
        *,
        document_sha256: str,
        parser_ver: str,
        preprocess_hash: str,
        model_id: str,
        model_revision: str,
        dimension: int,
        state: VectorIndexState,
        total_chunks: int = 0,
        indexed_chunks: int = 0,
        error_message: str = "",
    ) -> None:
        with self._lock:
            conn = self._connect()
            try:
                conn.execute(
                    """
                    INSERT INTO vector_index_status (
                        document_sha256, parser_version, preprocess_config_hash,
                        model_id, model_revision, dimension, state,
                        total_chunks, indexed_chunks, error_message, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(
                        document_sha256, parser_version, preprocess_config_hash,
                        model_id, model_revision, dimension
                    ) DO UPDATE SET
                        state = excluded.state,
                        total_chunks = excluded.total_chunks,
                        indexed_chunks = excluded.indexed_chunks,
                        error_message = excluded.error_message,
                        updated_at = excluded.updated_at
                    """,
                    (
                        document_sha256,
                        parser_ver,
                        preprocess_hash,
                        model_id,
                        model_revision,
                        int(dimension),
                        state.value,
                        int(total_chunks),
                        int(indexed_chunks),
                        str(error_message or "")[:500],
                        _utc_iso(),
                    ),
                )
                # Mark older revisions / dimensions / parser versions of the same doc as STALE when READY
                if state == VectorIndexState.READY:
                    conn.execute(
                        """
                        UPDATE vector_index_status
                        SET state = ?, updated_at = ?
                        WHERE document_sha256 = ?
                          AND NOT (
                              parser_version = ?
                              AND preprocess_config_hash = ?
                              AND model_id = ?
                              AND model_revision = ?
                              AND dimension = ?
                          )
                          AND state != ?
                        """,
                        (
                            VectorIndexState.STALE.value,
                            _utc_iso(),
                            document_sha256,
                            parser_ver,
                            preprocess_hash,
                            model_id,
                            model_revision,
                            int(dimension),
                            VectorIndexState.STALE.value,
                        ),
                    )
                conn.commit()
            finally:
                conn.close()
        self._notify_volume("vector_index_status")

    def get_status(
        self,
        document_sha256: str,
        *,
        model_id: str | None = None,
        model_revision: str | None = None,
        dimension: int | None = None,
        parser_ver: str | None = None,
    ) -> list[dict[str, Any]]:
        with self._lock:
            conn = self._connect()
            try:
                clauses = ["document_sha256 = ?"]
                params: list[Any] = [document_sha256]
                if model_id is not None:
                    clauses.append("model_id = ?")
                    params.append(model_id)
                if model_revision is not None:
                    clauses.append("model_revision = ?")
                    params.append(model_revision)
                if dimension is not None:
                    clauses.append("dimension = ?")
                    params.append(int(dimension))
                if parser_ver is not None:
                    clauses.append("parser_version = ?")
                    params.append(parser_ver)
                rows = conn.execute(
                    f"SELECT * FROM vector_index_status WHERE {' AND '.join(clauses)} ORDER BY updated_at DESC",
                    params,
                ).fetchall()
                return [dict(r) for r in rows]
            finally:
                conn.close()

    def mark_stale(self, document_sha256: str) -> int:
        with self._lock:
            conn = self._connect()
            try:
                cur = conn.execute(
                    "UPDATE vector_index_status SET state = ?, updated_at = ? WHERE document_sha256 = ?",
                    (VectorIndexState.STALE.value, _utc_iso(), document_sha256),
                )
                conn.commit()
                return int(cur.rowcount or 0)
            finally:
                conn.close()

    def invalidate_document(self, document_sha256: str) -> None:
        if not document_sha256:
            return
        with self._lock:
            conn = self._connect()
            try:
                conn.execute("DELETE FROM chunk_embeddings WHERE document_sha256 = ?", (document_sha256,))
                conn.execute("DELETE FROM vector_index_status WHERE document_sha256 = ?", (document_sha256,))
                conn.commit()
            finally:
                conn.close()
        self._notify_volume("vector_index_invalidate")

    def get_vectors(
        self,
        keys: list[tuple[str, str, str]],  # (doc_sha256, chunk_id, chunk_content_hash)
        *,
        parser_ver: str,
        preprocess_hash: str,
        model_id: str,
        model_revision: str,
        dimension: int,
    ) -> dict[tuple[str, str, str], np.ndarray]:
        if not keys:
            return {}
        doc_shas = sorted({k[0] for k in keys})
        want = set(keys)
        out: dict[tuple[str, str, str], np.ndarray] = {}
        with self._lock:
            conn = self._connect()
            try:
                placeholders = ",".join("?" for _ in doc_shas)
                rows = conn.execute(
                    f"""
                    SELECT document_sha256, chunk_id, chunk_content_hash, vector_blob
                    FROM chunk_embeddings
                    WHERE document_sha256 IN ({placeholders})
                      AND parser_version = ?
                      AND preprocess_config_hash = ?
                      AND model_id = ?
                      AND model_revision = ?
                      AND dimension = ?
                    """,
                    [*doc_shas, parser_ver, preprocess_hash, model_id, model_revision, int(dimension)],
                ).fetchall()
                for row in rows:
                    k = (row["document_sha256"], row["chunk_id"], row["chunk_content_hash"])
                    if k not in want:
                        continue
                    arr = np.frombuffer(row["vector_blob"], dtype=np.float32).copy()
                    if arr.shape == (int(dimension),) and np.isfinite(arr).all():
                        out[k] = arr
            finally:
                conn.close()
        return out

    def put_vectors(
        self,
        items: list[tuple[str, str, str, np.ndarray]],
        *,
        parser_ver: str,
        preprocess_hash: str,
        model_id: str,
        model_revision: str,
        dimension: int,
    ) -> None:
        if not items:
            return
        now = _utc_iso()
        rows_to_write = [
            (
                doc_sha,
                cid,
                c_hash,
                parser_ver,
                preprocess_hash,
                model_id,
                model_revision,
                int(dimension),
                np.asarray(vec, dtype=np.float32).tobytes(),
                now,
            )
            for doc_sha, cid, c_hash, vec in items
        ]
        with self._lock:
            conn = self._connect()
            try:
                conn.executemany(
                    """
                    INSERT OR REPLACE INTO chunk_embeddings (
                        document_sha256, chunk_id, chunk_content_hash,
                        parser_version, preprocess_config_hash,
                        model_id, model_revision, dimension, vector_blob, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    rows_to_write,
                )
                conn.commit()
            finally:
                conn.close()
        self._notify_volume("vector_index_put")

    def index_document_chunks(
        self,
        chunks: list[dict[str, Any]],
        *,
        document_sha256: str,
        client: httpx.Client,
        url: str,
        model: str,
        timeout: float = 120.0,
        retriever: RemoteDenseRetriever | None = None,
        parser_ver: str | None = None,
        passage_max_len: int | None = None,
    ) -> dict[str, Any]:
        """
        Explicitly pre-index a document (separate from the upload API) via
        `REMOTE_EMBEDDING_URL` / `url`, transitioning state PENDING -> BUILDING -> READY (or FAILED).
        Skips already-cached chunks with matching content_hash, parser_version, model_revision & dim.
        """
        ret = retriever or RemoteDenseRetriever()
        clean_url = url.rstrip("/")
        document_sha256 = document_sha256.strip().lower()
        p_ver = parser_ver or parser_version()
        max_len = resolve_embedding_max_chars(
            clean_url,
            model,
            legacy_qwen_chars=ret.QWEN3_LARGE_PASSAGE_MAX_LENGTH,
            default_chars=ret.MAX_TEXT_LENGTH,
        )
        if passage_max_len is not None:
            max_len = min(max_len, max(1, int(passage_max_len)))
        prep_hash = compute_preprocess_config_hash(passage_max_len=max_len)

        valid_entries: list[tuple[str, str, str, str]] = []
        for idx, ch in enumerate(chunks or []):
            if not isinstance(ch, Mapping):
                continue
            txt = str(ch.get("text") or ch.get("content") or "").strip()[:max_len]
            if not txt:
                continue
            cid = str(ch.get("id") or ch.get("chunk_id") or f"idx_{idx}")
            c_hash = compute_content_hash(txt)
            valid_entries.append((document_sha256, cid, c_hash, txt))

        if not valid_entries:
            return {"state": VectorIndexState.READY.value, "total_chunks": 0, "embedded_now": 0}

        deadline = time.monotonic() + effective_http_timeout(timeout)
        batch_size = resolve_embedding_batch_size(clean_url, default_batch=ret.BATCH_SIZE)

        # Probe / embed first missing or first chunk to discover authoritative (worker_model, revision, dim)
        self.set_status(
            document_sha256=document_sha256,
            parser_ver=p_ver,
            preprocess_hash=prep_hash,
            model_id=model,
            model_revision="pending",
            dimension=0,
            state=VectorIndexState.PENDING,
            total_chunks=len(valid_entries),
            indexed_chunks=0,
        )

        embedded_now = 0
        worker_model = model
        revision = ""
        dim = 0
        try:
            # Probe first chunk against the live worker to confirm authoritative (worker_model, revision, dim)
            # so a server dimension/weight upgrade (e.g. 1024d -> 4096d) never silently serves stale cache.
            probe_entry = valid_entries[0]
            worker_model, revision, dim, probe_vecs = ret._embed(
                client,
                clean_url,
                model,
                [probe_entry[3]],
                deadline,
                input_type="passage",
            )
            cached = self.get_vectors(
                [(d, c, h) for d, c, h, _ in valid_entries],
                parser_ver=p_ver,
                preprocess_hash=prep_hash,
                model_id=worker_model,
                model_revision=revision,
                dimension=dim,
            )
            if (probe_entry[0], probe_entry[1], probe_entry[2]) not in cached:
                self.put_vectors(
                    [(probe_entry[0], probe_entry[1], probe_entry[2], probe_vecs[0])],
                    parser_ver=p_ver,
                    preprocess_hash=prep_hash,
                    model_id=worker_model,
                    model_revision=revision,
                    dimension=dim,
                )
                cached[(probe_entry[0], probe_entry[1], probe_entry[2])] = probe_vecs[0]
                embedded_now += 1

            missing = [e for e in valid_entries if (e[0], e[1], e[2]) not in cached]
            if not missing:
                self.set_status(
                    document_sha256=document_sha256,
                    parser_ver=p_ver,
                    preprocess_hash=prep_hash,
                    model_id=worker_model,
                    model_revision=revision,
                    dimension=dim,
                    state=VectorIndexState.READY,
                    total_chunks=len(valid_entries),
                    indexed_chunks=len(valid_entries),
                )
                return {
                    "state": VectorIndexState.READY.value,
                    "model": worker_model,
                    "revision": revision,
                    "dimension": dim,
                    "total_chunks": len(valid_entries),
                    "indexed_chunks": len(valid_entries),
                    "embedded_now": embedded_now,
                    "cache_hits": len(valid_entries) - embedded_now,
                }

            self.set_status(
                document_sha256=document_sha256,
                parser_ver=p_ver,
                preprocess_hash=prep_hash,
                model_id=worker_model,
                model_revision=revision,
                dimension=dim,
                state=VectorIndexState.BUILDING,
                total_chunks=len(valid_entries),
                indexed_chunks=len(cached),
            )
            rem_missing = missing

            for start in range(0, len(rem_missing), batch_size):
                raise_if_task_cancelled("vector_index_build_batch")
                sub = rem_missing[start : start + batch_size]
                bm, brev, bdim, bvecs = ret._embed(
                    client,
                    clean_url,
                    model,
                    [e[3] for e in sub],
                    deadline,
                    input_type="passage",
                    expected_dim=dim,
                )
                if bm != worker_model or brev != revision or bdim != dim:
                    raise DenseRetrievalError("embedding_revision_changed")
                self.put_vectors(
                    [(e[0], e[1], e[2], v) for e, v in zip(sub, bvecs, strict=True)],
                    parser_ver=p_ver,
                    preprocess_hash=prep_hash,
                    model_id=worker_model,
                    model_revision=revision,
                    dimension=dim,
                )
                embedded_now += len(sub)

            self.set_status(
                document_sha256=document_sha256,
                parser_ver=p_ver,
                preprocess_hash=prep_hash,
                model_id=worker_model,
                model_revision=revision,
                dimension=dim,
                state=VectorIndexState.READY,
                total_chunks=len(valid_entries),
                indexed_chunks=len(valid_entries),
            )
            return {
                "state": VectorIndexState.READY.value,
                "model": worker_model,
                "revision": revision,
                "dimension": dim,
                "total_chunks": len(valid_entries),
                "indexed_chunks": len(valid_entries),
                "embedded_now": embedded_now,
                "cache_hits": len(valid_entries) - embedded_now,
            }
        except Exception as exc:
            self.set_status(
                document_sha256=document_sha256,
                parser_ver=p_ver,
                preprocess_hash=prep_hash,
                model_id=worker_model or model,
                model_revision=revision or "pending",
                dimension=dim,
                state=VectorIndexState.FAILED,
                total_chunks=len(valid_entries),
                indexed_chunks=embedded_now,
                error_message=f"{type(exc).__name__}: {exc}",
            )
            raise

    def count_vectors_for_doc(
        self,
        document_sha256: str,
        *,
        parser_ver: str,
        preprocess_hash: str,
        model_id: str,
        model_revision: str,
        dimension: int,
    ) -> int:
        if not document_sha256:
            return 0
        with self._lock:
            conn = self._connect()
            try:
                row = conn.execute(
                    """
                    SELECT COUNT(DISTINCT chunk_id) AS cnt
                    FROM chunk_embeddings
                    WHERE document_sha256 = ?
                      AND parser_version = ?
                      AND preprocess_config_hash = ?
                      AND model_id = ?
                      AND model_revision = ?
                      AND dimension = ?
                    """,
                    (
                        document_sha256,
                        parser_ver,
                        preprocess_hash,
                        model_id,
                        model_revision,
                        int(dimension),
                    ),
                ).fetchone()
                return int(row["cnt"] or 0) if row else 0
            finally:
                conn.close()

    def rank_full_document_pool(
        self,
        query: str,
        passages: list[dict[str, Any]],
        *,
        top_k: int,
        client: httpx.Client,
        url: str,
        model: str,
        timeout: float,
        retriever: RemoteDenseRetriever | None = None,
        parser_ver: str | None = None,
        expected_doc_totals: Mapping[str, int] | None = None,
    ) -> tuple[list[dict[str, Any]], str, dict[str, Any]]:
        """
        Search across ALL passages (even 500+ chunks without 48-chunk truncation) using
        persistent SQLite embeddings. Embeds only the query + any uncached/changed chunks.
        """
        if not query.strip() or not passages:
            raise DenseRetrievalError("missing_embedding_input")
        ret = retriever or RemoteDenseRetriever()
        clean_url = url.rstrip("/")
        deadline = time.monotonic() + effective_http_timeout(timeout)
        p_ver = parser_ver or parser_version()

        query_max_len = resolve_embedding_query_max_chars(clean_url, default_chars=ret.MAX_TEXT_LENGTH)
        raise_if_task_cancelled("vector_index_query_embed")
        worker_model, revision, dim, q_vecs = ret._embed(
            client,
            clean_url,
            model,
            [query.strip()[:query_max_len]],
            deadline,
            input_type="query",
        )
        raise_if_task_cancelled("vector_index_post_query_embed")

        passage_max_len = resolve_embedding_max_chars(
            clean_url,
            worker_model,
            legacy_qwen_chars=ret.QWEN3_LARGE_PASSAGE_MAX_LENGTH,
            default_chars=ret.MAX_TEXT_LENGTH,
        )

        prep_hash = compute_preprocess_config_hash(passage_max_len=passage_max_len)

        entries: list[tuple[int, str, str, str, str]] = []
        for idx, p in enumerate(passages):
            txt = str(p.get("text") or p.get("content") or "").strip()[:passage_max_len]
            if not txt:
                continue
            doc_sha = str(p.get("document_sha256") or "").strip().lower()
            if not doc_sha:
                # Fallback synthetic doc key scoped to doc_id
                doc_sha = f"doc:{str(p.get('doc_id') or 'anon')}"
            cid = str(p.get("id") or p.get("chunk_id") or f"idx_{idx}")
            c_hash = compute_content_hash(txt)
            entries.append((idx, doc_sha, cid, c_hash, txt))

        if not entries:
            raise DenseRetrievalError("missing_embedding_input")

        keys = [(d, c, h) for _, d, c, h, _ in entries]
        vec_map = self.get_vectors(
            keys,
            parser_ver=p_ver,
            preprocess_hash=prep_hash,
            model_id=worker_model,
            model_revision=revision,
            dimension=dim,
        )
        missing_entries = [e for e in entries if (e[1], e[2], e[3]) not in vec_map]
        embedded_now = 0
        batch_size = resolve_embedding_batch_size(clean_url, default_batch=ret.BATCH_SIZE)

        if missing_entries:
            # Single-flight deduplication across concurrent threads for identical versioned chunk keys
            unique_missing: dict[tuple[str, str, str], str] = {}
            for _, d, c, h, txt in missing_entries:
                unique_missing.setdefault((d, c, h), txt)

            def _sf_key(d: str, c: str, h: str) -> tuple[str, str, str, str, str, str, str, int]:
                return (d, c, h, p_ver, prep_hash, worker_model, revision, int(dim))

            wait_events: list[threading.Event] = []
            claimed_keys: list[tuple[str, str, str, str, str, str, str, int]] = []
            claimed_items: list[tuple[tuple[str, str, str], str]] = []
            with self._inflight_lock:
                for (d, c, h), txt in unique_missing.items():
                    sfk = _sf_key(d, c, h)
                    existing_ev = self._inflight_events.get(sfk)
                    if existing_ev is not None:
                        wait_events.append(existing_ev)
                    else:
                        ev = threading.Event()
                        self._inflight_events[sfk] = ev
                        claimed_keys.append(sfk)
                        claimed_items.append(((d, c, h), txt))

            real_docs = sorted({d for _, d, _, _, _ in entries if not d.startswith("doc:")})
            doc_counts = {
                doc_sha: sum(1 for _, d, _, _, _ in entries if d == doc_sha)
                for doc_sha in real_docs
            }

            try:
                if claimed_items:
                    # Transition involved real docs to BUILDING before remote embedding batches
                    for doc_sha in real_docs:
                        already = sum(1 for _, d, c, h, _ in entries if d == doc_sha and (d, c, h) in vec_map)
                        self.set_status(
                            document_sha256=doc_sha,
                            parser_ver=p_ver,
                            preprocess_hash=prep_hash,
                            model_id=worker_model,
                            model_revision=revision,
                            dimension=dim,
                            state=VectorIndexState.BUILDING,
                            total_chunks=doc_counts[doc_sha],
                            indexed_chunks=already,
                        )
                    try:
                        for start in range(0, len(claimed_items), batch_size):
                            raise_if_task_cancelled("vector_index_missing_batch")
                            sub = claimed_items[start : start + batch_size]
                            bm, brev, bdim, bvecs = ret._embed(
                                client,
                                clean_url,
                                model,
                                [txt for _, txt in sub],
                                deadline,
                                input_type="passage",
                                expected_dim=dim,
                            )
                            if bm != worker_model or brev != revision or bdim != dim:
                                raise DenseRetrievalError("embedding_revision_changed")
                            to_store = []
                            for ((d, c, h), _txt), v in zip(sub, bvecs, strict=True):
                                vec_map[(d, c, h)] = v
                                to_store.append((d, c, h, v))
                            self.put_vectors(
                                to_store,
                                parser_ver=p_ver,
                                preprocess_hash=prep_hash,
                                model_id=worker_model,
                                model_revision=revision,
                                dimension=dim,
                            )
                            embedded_now += len(sub)
                    except Exception as exc:
                        for doc_sha in real_docs:
                            done_cnt = sum(1 for _, d, c, h, _ in entries if d == doc_sha and (d, c, h) in vec_map)
                            self.set_status(
                                document_sha256=doc_sha,
                                parser_ver=p_ver,
                                preprocess_hash=prep_hash,
                                model_id=worker_model,
                                model_revision=revision,
                                dimension=dim,
                                state=VectorIndexState.FAILED,
                                total_chunks=doc_counts[doc_sha],
                                indexed_chunks=done_cnt,
                                error_message=f"{type(exc).__name__}: {exc}",
                            )
                        raise
            finally:
                if claimed_keys:
                    with self._inflight_lock:
                        for sfk in claimed_keys:
                            ev = self._inflight_events.pop(sfk, None)
                            if ev is not None:
                                ev.set()

            # Wait for any chunks owned by concurrent threads, then reload them from SQLite
            if wait_events:
                for ev in wait_events:
                    rem = max(0.05, deadline - time.monotonic())
                    raise_if_task_cancelled("vector_index_wait_inflight")
                    if not ev.wait(timeout=rem):
                        raise DenseRetrievalError("embedding_timeout")
                refreshed = self.get_vectors(
                    keys,
                    parser_ver=p_ver,
                    preprocess_hash=prep_hash,
                    model_id=worker_model,
                    model_revision=revision,
                    dimension=dim,
                )
                vec_map.update(refreshed)
                # If peer failed before writing some keys, retry missing ones cleanly
                still_missing = [((d, c, h), txt) for (d, c, h), txt in unique_missing.items() if (d, c, h) not in vec_map]
                if still_missing:
                    try:
                        for start in range(0, len(still_missing), batch_size):
                            raise_if_task_cancelled("vector_index_retry_missing_batch")
                            sub = still_missing[start : start + batch_size]
                            bm, brev, bdim, bvecs = ret._embed(
                                client,
                                clean_url,
                                model,
                                [txt for _, txt in sub],
                                deadline,
                                input_type="passage",
                                expected_dim=dim,
                            )
                            if bm != worker_model or brev != revision or bdim != dim:
                                raise DenseRetrievalError("embedding_revision_changed")
                            to_store = []
                            for ((d, c, h), _txt), v in zip(sub, bvecs, strict=True):
                                vec_map[(d, c, h)] = v
                                to_store.append((d, c, h, v))
                            self.put_vectors(
                                to_store,
                                parser_ver=p_ver,
                                preprocess_hash=prep_hash,
                                model_id=worker_model,
                                model_revision=revision,
                                dimension=dim,
                            )
                            embedded_now += len(sub)
                    except Exception as exc:
                        for doc_sha in real_docs:
                            done_cnt = sum(1 for _, d, c, h, _ in entries if d == doc_sha and (d, c, h) in vec_map)
                            self.set_status(
                                document_sha256=doc_sha,
                                parser_ver=p_ver,
                                preprocess_hash=prep_hash,
                                model_id=worker_model,
                                model_revision=revision,
                                dimension=dim,
                                state=VectorIndexState.FAILED,
                                total_chunks=doc_counts[doc_sha],
                                indexed_chunks=done_cnt,
                                error_message=f"{type(exc).__name__}: {exc}",
                            )
                        raise

            # Only mark a document READY when ALL chunks in the current document catalog are indexed;
            # single-page subset queries must NEVER overwrite or fabricate a full-document READY status.
            for doc_sha in real_docs:
                full_total = max(
                    doc_counts[doc_sha],
                    int((expected_doc_totals or {}).get(doc_sha, 0) or 0),
                )
                persisted_cnt = self.count_vectors_for_doc(
                    doc_sha,
                    parser_ver=p_ver,
                    preprocess_hash=prep_hash,
                    model_id=worker_model,
                    model_revision=revision,
                    dimension=dim,
                )
                is_complete = persisted_cnt >= full_total and full_total > 0
                self.set_status(
                    document_sha256=doc_sha,
                    parser_ver=p_ver,
                    preprocess_hash=prep_hash,
                    model_id=worker_model,
                    model_revision=revision,
                    dimension=dim,
                    state=VectorIndexState.READY if is_complete else VectorIndexState.PENDING,
                    total_chunks=full_total,
                    indexed_chunks=persisted_cnt,
                )

        matrix = np.stack([vec_map[(d, c, h)] for _, d, c, h, _ in entries])
        scores = matrix @ q_vecs[0]
        if time.monotonic() >= deadline:
            raise DenseRetrievalError("embedding_timeout")
        order = np.argsort(-scores, kind="stable")[:top_k]
        ranked = [passages[entries[i][0]] for i in order]
        meta = {
            "persistent_index": True,
            "dimension": dim,
            "indexed_total": len(entries),
            "embedded_now": embedded_now,
            "cache_hits": len(entries) - embedded_now,
        }
        return ranked, revision, meta


_SHARED_VECTOR_INDEX = PersistentVectorIndex()


def get_persistent_vector_index() -> PersistentVectorIndex:
    return _SHARED_VECTOR_INDEX
