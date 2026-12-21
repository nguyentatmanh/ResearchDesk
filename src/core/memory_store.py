"""
PR-07 Persistent SQLite + FTS5 Store for Per-Agent Long-Term Memory.
Provides tenant isolation, strict multi-document superset scope matching,
TTL expiration, parser-version filtering, and document deletion invalidation.
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sqlite3
import threading
from typing import Any, Iterable

from core.agent_memory import AgentMemory, validate_memory_write
from core.config import get_run_settings
from core.pdf_ingest import parser_version as current_parser_version


def _utc_iso(dt: datetime | None = None) -> str:
    val = dt or datetime.now(timezone.utc)
    if val.tzinfo is None:
        val = val.replace(tzinfo=timezone.utc)
    return val.isoformat()


class AgentMemoryStore:
    """Thread-safe SQLite store for Episodic and Semantic per-agent memories."""

    def __init__(self, db_path: str | Path | None = None) -> None:
        self._explicit_path = str(db_path) if db_path else None
        self._lock = threading.RLock()
        self._initialized_paths: set[str] = set()

    @property
    def db_path(self) -> str:
        if self._explicit_path:
            return self._explicit_path
        return getattr(get_run_settings(), "WORKSPACE_DB_PATH", "") or os.path.join(
            getattr(get_run_settings(), "DATA_DIR", "."), "workspace.db"
        )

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
            CREATE TABLE IF NOT EXISTS agent_memories (
                memory_id TEXT PRIMARY KEY,
                agent_id TEXT NOT NULL,
                source_agent_id TEXT NOT NULL,
                source_run_id TEXT NOT NULL,
                owner_id TEXT NOT NULL,
                workspace_id TEXT NOT NULL,
                session_id TEXT DEFAULT '',
                memory_tier TEXT NOT NULL,
                memory_type TEXT NOT NULL,
                document_hashes TEXT NOT NULL DEFAULT '[]',
                evidence_ids TEXT NOT NULL DEFAULT '[]',
                evidence_hashes TEXT NOT NULL DEFAULT '[]',
                content TEXT NOT NULL,
                confidence REAL NOT NULL,
                verification_status TEXT DEFAULT '',
                model_revision TEXT DEFAULT '',
                parser_version TEXT DEFAULT '',
                created_at TEXT NOT NULL,
                expires_at TEXT,
                invalidated_at TEXT,
                metadata TEXT DEFAULT '{}'
            )
            """
        )
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_agent_mem_scope "
            "ON agent_memories (agent_id, owner_id, workspace_id, invalidated_at)"
        )
        try:
            conn.execute(
                """
                CREATE VIRTUAL TABLE IF NOT EXISTS agent_memories_fts
                USING fts5(memory_id UNINDEXED, content, memory_type, tokenize='unicode61')
                """
            )
        except sqlite3.OperationalError:
            pass
        conn.commit()

    def _notify_volume(self, reason: str) -> None:
        try:
            from core.db import notify_persistent_write

            notify_persistent_write(reason)
        except Exception:
            pass

    def save(
        self,
        record: AgentMemory,
        *,
        write_context: dict[str, Any] | None = None,
    ) -> tuple[bool, str]:
        """Validate against per-agent policy + scientific write gate, then persist atomically."""
        ok, reason = validate_memory_write(record, write_context=write_context)
        if not ok:
            return False, reason

        norm_hashes = record.normalized_document_hashes()
        with self._lock:
            conn = self._connect()
            try:
                conn.execute(
                    """
                    INSERT OR REPLACE INTO agent_memories (
                        memory_id, agent_id, source_agent_id, source_run_id,
                        owner_id, workspace_id, session_id,
                        memory_tier, memory_type,
                        document_hashes, evidence_ids, evidence_hashes,
                        content, confidence, verification_status,
                        model_revision, parser_version,
                        created_at, expires_at, invalidated_at, metadata
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        record.memory_id,
                        record.agent_id,
                        record.source_agent_id,
                        record.source_run_id,
                        record.owner_id,
                        record.workspace_id,
                        record.session_id,
                        record.memory_tier,
                        record.memory_type,
                        json.dumps(norm_hashes, ensure_ascii=False),
                        json.dumps(list(record.evidence_ids), ensure_ascii=False),
                        json.dumps(list(record.evidence_hashes), ensure_ascii=False),
                        record.content.strip(),
                        float(record.confidence),
                        record.verification_status,
                        record.model_revision,
                        record.parser_version,
                        _utc_iso(record.created_at),
                        _utc_iso(record.expires_at) if record.expires_at else None,
                        _utc_iso(record.invalidated_at) if record.invalidated_at else None,
                        json.dumps(record.metadata or {}, ensure_ascii=False, default=str),
                    ),
                )
                try:
                    conn.execute("DELETE FROM agent_memories_fts WHERE memory_id = ?", (record.memory_id,))
                    conn.execute(
                        "INSERT INTO agent_memories_fts (memory_id, content, memory_type) VALUES (?, ?, ?)",
                        (record.memory_id, record.content.strip(), record.memory_type),
                    )
                except sqlite3.OperationalError:
                    pass
                conn.commit()
            finally:
                conn.close()
        self._notify_volume("agent_memory_save")
        return True, "ok"

    @staticmethod
    def _row_to_model(row: sqlite3.Row) -> AgentMemory:
        return AgentMemory(
            memory_id=row["memory_id"],
            agent_id=row["agent_id"],
            source_agent_id=row["source_agent_id"],
            source_run_id=row["source_run_id"],
            owner_id=row["owner_id"],
            workspace_id=row["workspace_id"],
            session_id=row["session_id"] or "",
            memory_tier=row["memory_tier"],
            memory_type=row["memory_type"],
            document_hashes=json.loads(row["document_hashes"] or "[]"),
            evidence_ids=json.loads(row["evidence_ids"] or "[]"),
            evidence_hashes=json.loads(row["evidence_hashes"] or "[]"),
            content=row["content"],
            confidence=float(row["confidence"]),
            verification_status=row["verification_status"] or "",
            model_revision=row["model_revision"] or "",
            parser_version=row["parser_version"] or "",
            created_at=datetime.fromisoformat(row["created_at"]),
            expires_at=datetime.fromisoformat(row["expires_at"]) if row["expires_at"] else None,
            invalidated_at=datetime.fromisoformat(row["invalidated_at"]) if row["invalidated_at"] else None,
            metadata=json.loads(row["metadata"] or "{}"),
        )

    def query_scoped(
        self,
        *,
        agent_id: str,
        owner_id: str = "shared",
        workspace_id: str = "default",
        active_document_hashes: Iterable[str] = (),
        required_parser_version: str | None = None,
        tiers: Iterable[str] | None = None,
        limit: int = 20,
    ) -> list[AgentMemory]:
        """
        Return active, non-expired, non-invalidated memories strictly matching:
          - exact `(agent_id, owner_id, workspace_id)`
          - multi-document superset rule: if a memory lists `document_hashes`, EVERY hash in
            `memory.document_hashes` MUST be present in `active_document_hashes`!
          - matching `parser_version` for document-bound memories.
        """
        active_set = {str(h).strip().lower() for h in (active_document_hashes or ()) if str(h).strip()}
        req_pver = required_parser_version if required_parser_version is not None else current_parser_version()
        tier_set = set(tiers) if tiers is not None else None
        now = datetime.now(timezone.utc)

        with self._lock:
            conn = self._connect()
            try:
                rows = conn.execute(
                    """
                    SELECT * FROM agent_memories
                    WHERE agent_id = ?
                      AND owner_id = ?
                      AND workspace_id = ?
                      AND invalidated_at IS NULL
                    ORDER BY created_at DESC
                    LIMIT ?
                    """,
                    (agent_id, owner_id, workspace_id, max(int(limit) * 5, 50)),
                ).fetchall()
            finally:
                conn.close()

        matched: list[AgentMemory] = []
        for row in rows:
            mem = self._row_to_model(row)
            if not mem.is_active(now=now):
                continue
            if tier_set is not None and mem.memory_tier not in tier_set:
                continue
            mem_hashes = set(mem.normalized_document_hashes())
            if mem_hashes:
                # Strict superset rule: Paper A+B comparison memory MUST NOT fire if only Paper A is active!
                if not mem_hashes.issubset(active_set):
                    continue
                if req_pver and mem.parser_version and mem.parser_version != req_pver:
                    continue
            elif mem.memory_tier == "semantic":
                # Semantic factual memories without document_hashes are never served
                continue
            matched.append(mem)
            if len(matched) >= limit:
                break
        return matched

    def invalidate_by_document_hash(
        self,
        document_hash: str,
        *,
        owner_id: str | None = None,
    ) -> int:
        """Soft-invalidate all memories referencing `document_hash` (e.g., on PDF delete/re-upload)."""
        target = str(document_hash or "").strip().lower()
        if not target:
            return 0
        now_iso = _utc_iso()
        with self._lock:
            conn = self._connect()
            try:
                if owner_id:
                    rows = conn.execute(
                        "SELECT memory_id, document_hashes FROM agent_memories WHERE owner_id = ? AND invalidated_at IS NULL",
                        (owner_id,),
                    ).fetchall()
                else:
                    rows = conn.execute(
                        "SELECT memory_id, document_hashes FROM agent_memories WHERE invalidated_at IS NULL"
                    ).fetchall()
                to_invalidate = [
                    r["memory_id"]
                    for r in rows
                    if target in {str(h).strip().lower() for h in json.loads(r["document_hashes"] or "[]")}
                ]
                for mid in to_invalidate:
                    conn.execute(
                        "UPDATE agent_memories SET invalidated_at = ? WHERE memory_id = ?",
                        (now_iso, mid),
                    )
                conn.commit()
                count = len(to_invalidate)
            finally:
                conn.close()
        if count:
            self._notify_volume("agent_memory_invalidate")
        return count


_SHARED_MEMORY_STORE = AgentMemoryStore()


def get_memory_store() -> AgentMemoryStore:
    return _SHARED_MEMORY_STORE
