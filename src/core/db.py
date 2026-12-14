"""

Persistent SQLite Database Engine for Multi-Agent Research RAG.

Stores documents, research runs, and LangGraph traces persistently in data/workspace.db.

Survives server restarts and worker reloads with zero external dependencies.

"""



from __future__ import annotations



import datetime

import json

import os

import sqlite3

import threading

import time

import uuid

from contextlib import contextmanager
from typing import Any, Optional



from core.config import settings
from core.pdf_targets import compact_target_quote

from utils.logger import logger



DB_PATH = os.path.join(settings.BASE_DIR, "data", "workspace.db")


def _migrate_orphan_runs(cursor: sqlite3.Cursor):
    """Groups existing orphan runs that lack a session_id into sessions."""
    try:
        cursor.execute("SELECT id, question, created_at, document_id FROM research_runs WHERE session_id IS NULL ORDER BY created_at ASC")
        orphans = cursor.fetchall()
        if not orphans:
            return
        doc_session_map = {}
        for r in orphans:
            r_id = r["id"] if isinstance(r, sqlite3.Row) else r[0]
            question = r["question"] if isinstance(r, sqlite3.Row) else r[1]
            created_at = r["created_at"] if isinstance(r, sqlite3.Row) else r[2]
            doc_id = r["document_id"] if isinstance(r, sqlite3.Row) else r[3]
            s_key = doc_id or f"single_{r_id}"
            if s_key not in doc_session_map:
                sess_id = f"session_{uuid.uuid4().hex[:10]}"
                clean_title = (question or "Cuộc trò chuyện").strip()
                if clean_title.startswith("/"):
                    clean_title = clean_title.lstrip("/").replace("-", " ").capitalize()
                if len(clean_title) > 60:
                    clean_title = clean_title[:57] + "..."
                cursor.execute("""
                    INSERT OR IGNORE INTO chat_sessions (id, title, created_at, updated_at, document_id)
                    VALUES (?, ?, ?, ?, ?)
                """, (sess_id, clean_title or "Đoạn nghiên cứu", created_at, created_at, doc_id))
                doc_session_map[s_key] = sess_id
            target_sess_id = doc_session_map[s_key]
            cursor.execute("UPDATE research_runs SET session_id = ? WHERE id = ?", (target_sess_id, r_id))
    except Exception as e:
        logger.warning(f"Session migration notice: {e}")


def _create_tables(conn: sqlite3.Connection):

    """Creates tables if they do not exist."""

    cursor = conn.cursor()



    # 1. Documents Table

    cursor.execute("""

        CREATE TABLE IF NOT EXISTS documents (

            id TEXT PRIMARY KEY,

            name TEXT NOT NULL,

            path TEXT NOT NULL,

            size INTEGER DEFAULT 0,

            doc_type TEXT DEFAULT 'pdf',

            uploaded_at TEXT NOT NULL,

            metadata TEXT DEFAULT '{}'

        );

    """)



    # 2. Research Runs Table

    cursor.execute("""

        CREATE TABLE IF NOT EXISTS research_runs (

            id TEXT PRIMARY KEY,

            question TEXT NOT NULL,

            status TEXT DEFAULT 'processing',

            created_at TEXT NOT NULL,

            final_report TEXT,

            verified_claims TEXT DEFAULT '[]',

            rejected_claims TEXT DEFAULT '[]',

            evidence_spans TEXT DEFAULT '[]',

            reasoning_trace TEXT DEFAULT '[]',

            error TEXT,

            document_id TEXT,

            session_id TEXT

        );
    """)
    try:
        cursor.execute("ALTER TABLE research_runs ADD COLUMN document_id TEXT")
    except Exception:
        pass
    try:
        cursor.execute("ALTER TABLE research_runs ADD COLUMN session_id TEXT")
    except Exception:
        pass

    # 2b. Chat Sessions Table (Conversations / Đoạn chat)
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS chat_sessions (
            id TEXT PRIMARY KEY,
            title TEXT NOT NULL,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL,
            document_id TEXT
        );
    """)

    cursor.execute("CREATE INDEX IF NOT EXISTS idx_runs_session ON research_runs(session_id);")
    cursor.execute("CREATE INDEX IF NOT EXISTS idx_runs_doc ON research_runs(document_id);")
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS run_documents (
            run_id TEXT NOT NULL REFERENCES research_runs(id) ON DELETE CASCADE,
            position INTEGER NOT NULL,
            document_id TEXT NOT NULL,
            name TEXT NOT NULL,
            path TEXT NOT NULL,
            sha256 TEXT NOT NULL,
            PRIMARY KEY (run_id, position),
            UNIQUE (run_id, document_id)
        )
    """)

    _migrate_orphan_runs(cursor)




    # 3. LLM Semantic & Prompt Cache Table

    cursor.execute("""

        CREATE TABLE IF NOT EXISTS llm_cache (

            prompt_hash TEXT PRIMARY KEY,

            prompt TEXT NOT NULL,

            response TEXT NOT NULL,

            created_at TEXT NOT NULL

        );

    """)

    # 4. API Usage Logs Table
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS api_usage_logs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            provider TEXT NOT NULL,
            model TEXT,
            endpoint TEXT,
            timestamp TEXT NOT NULL
        );
    """)

    # 6. Run Checkpoints Table (PR-08: durable per-node state & DAG recovery)
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS run_checkpoints (
            run_id TEXT NOT NULL,
            step_index INTEGER NOT NULL,
            node_name TEXT NOT NULL,
            state_json TEXT NOT NULL,
            evidence_store_json TEXT DEFAULT '{}',
            dag_json TEXT DEFAULT '{}',
            created_at TEXT NOT NULL,
            PRIMARY KEY (run_id, step_index)
        );
    """)

    # 7. Persisted Motion Event History Table (PR 6: full replay across reload/reconnect)
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS run_motion_events (
            run_id TEXT NOT NULL REFERENCES research_runs(id) ON DELETE CASCADE,
            sequence INTEGER NOT NULL,
            event_id TEXT NOT NULL,
            payload_json TEXT NOT NULL,
            created_at TEXT NOT NULL,
            PRIMARY KEY (run_id, sequence),
            UNIQUE (run_id, event_id)
        );
    """)

    conn.commit()





_db_initialized = False
_db_init_lock = threading.Lock()


def get_db_connection() -> sqlite3.Connection:
    """Creates a thread-safe connection with dictionary-like row factory and WAL concurrency mode."""
    global _db_initialized
    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
    conn = sqlite3.connect(DB_PATH, timeout=30.0, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys=ON;")
    try:
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA busy_timeout=30000;")
    except Exception:
        pass
    if not _db_initialized:
        with _db_init_lock:
            if not _db_initialized:
                _create_tables(conn)
                _db_initialized = True
    return conn


@contextmanager
def db_session():
    """Context manager guaranteeing SQLite connection closing and statement finalization."""
    conn = get_db_connection()
    try:
        yield conn
    finally:
        try:
            conn.close()
        except Exception:
            pass


def init_db():
    """Initializes tables for documents, research runs, and system settings once at startup."""
    global _db_initialized
    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
    conn = sqlite3.connect(DB_PATH, timeout=30.0, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys=ON;")
    try:
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA busy_timeout=30000;")
    except Exception:
        pass
    with _db_init_lock:
        _create_tables(conn)
        _db_initialized = True
    conn.close()
    logger.info("Initialized persistent SQLite workspace database at: " + DB_PATH)





# ==================== DOCUMENT OPERATIONS ====================



def save_document(doc_id: str, name: str, path: str, size: int, doc_type: str = "pdf", metadata: dict = None) -> dict[str, Any]:

    conn = get_db_connection()

    cursor = conn.cursor()

    now = datetime.datetime.now().isoformat()

    meta_json = json.dumps(metadata or {}, ensure_ascii=False)



    cursor.execute("""

        INSERT OR REPLACE INTO documents (id, name, path, size, doc_type, uploaded_at, metadata)

        VALUES (?, ?, ?, ?, ?, ?, ?)

    """, (doc_id, name, path, size, doc_type, now, meta_json))



    conn.commit()

    conn.close()



    return {

        "id": doc_id,

        "name": name,

        "path": path,

        "size": size,

        "type": doc_type,

        "uploaded_at": now,

    }





def get_document(doc_id: str) -> Optional[dict[str, Any]]:

    conn = get_db_connection()

    cursor = conn.cursor()

    cursor.execute("SELECT * FROM documents WHERE id = ?", (doc_id,))

    row = cursor.fetchone()

    if not row:

        # Resilient fallback: support prefix, name match, or path match

        cursor.execute(

            "SELECT * FROM documents WHERE ? LIKE id || '%' OR id LIKE ? || '%' OR name LIKE ? OR path LIKE ? LIMIT 1",

            (doc_id, doc_id, f"%{doc_id}%", f"%{doc_id}%")

        )

        row = cursor.fetchone()

    conn.close()

    if not row:

        return None

    return dict(row)





def list_documents() -> list[dict[str, Any]]:

    conn = get_db_connection()

    cursor = conn.cursor()

    cursor.execute("SELECT * FROM documents ORDER BY uploaded_at DESC")

    rows = cursor.fetchall()

    conn.close()

    return [dict(r) for r in rows]





def delete_document(doc_id: str) -> bool:

    conn = get_db_connection()

    cursor = conn.cursor()

    cursor.execute("DELETE FROM documents WHERE id = ?", (doc_id,))

    deleted = cursor.rowcount > 0

    conn.commit()

    conn.close()

    return deleted


def sync_uploads_to_db(upload_dir: Optional[str] = None) -> int:
    """Register any PDF/TXT/MD files in upload_dir that are missing from the documents table."""
    import hashlib
    import re

    target_dir = upload_dir or settings.UPLOAD_DIR
    if not target_dir or not os.path.isdir(target_dir):
        return 0

    existing_paths = {
        os.path.abspath(d.get("path", "")).lower()
        for d in list_documents()
        if d.get("path")
    }
    existing_ids = {d.get("id") for d in list_documents() if d.get("id")}

    added = 0
    allowed_exts = {".pdf", ".txt", ".md"}
    for fname in sorted(os.listdir(target_dir)):
        if fname.startswith("."):
            continue
        full_path = os.path.join(target_dir, fname)
        if not os.path.isfile(full_path):
            continue
        ext = os.path.splitext(fname)[1].lower()
        if ext not in allowed_exts:
            continue
        norm_path = os.path.abspath(full_path).lower()
        if norm_path in existing_paths:
            continue

        m = re.match(r"^(doc_[0-9a-fA-F]{8})_(.+)$", fname)
        if m:
            doc_id = m.group(1)
            display_name = m.group(2)
        else:
            doc_id = f"doc_{hashlib.sha1(fname.encode('utf-8')).hexdigest()[:10]}"
            display_name = fname

        if doc_id in existing_ids:
            doc_id = f"doc_{hashlib.sha1(norm_path.encode('utf-8')).hexdigest()[:10]}"

        try:
            size = os.path.getsize(full_path)
            save_document(
                doc_id=doc_id,
                name=display_name,
                path=full_path,
                size=size,
                doc_type=ext.lstrip("."),
                metadata={"restored_from_uploads": True},
            )
            existing_paths.add(norm_path)
            existing_ids.add(doc_id)
            added += 1
        except Exception as exc:
            logger.warning(f"[DB Sync] Failed to register '{fname}': {exc}")

    if added:
        logger.info(f"[DB Sync] Restored {added} document(s) from '{target_dir}' into workspace.db.")
    return added





# ==================== RUN OPERATIONS ====================



def _write_run_documents(conn: sqlite3.Connection, run_id: str, documents: list[dict[str, Any]]):
    conn.execute("DELETE FROM run_documents WHERE run_id = ?", (run_id,))
    conn.executemany("""
        INSERT INTO run_documents (run_id, position, document_id, name, path, sha256)
        VALUES (?, ?, ?, ?, ?, ?)
    """, (
        (run_id, index, document["id"], document["name"], document["path"], document["sha256"])
        for index, document in enumerate(documents)
    ))


def save_run(
    run_id: str,
    question: str,
    status: str = "processing",
    final_report: Optional[str] = None,
    verified_claims: list = None,
    rejected_claims: list = None,
    evidence_spans: list = None,
    reasoning_trace: list = None,
    error: Optional[str] = None,
    document_id: Optional[str] = None,
    session_id: Optional[str] = None,
    documents: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    now = datetime.datetime.now().isoformat()
    session_id = session_id or f"session_{uuid.uuid4().hex[:10]}"
    if documents is not None:
        document_id = documents[0]["id"] if documents else None

    title = (question or "Cuộc trò chuyện").strip()
    if title.startswith("/"):
        title = title.lstrip("/").replace("-", " ").capitalize()
    if len(title) > 60:
        title = title[:57] + "..."

    with db_session() as conn, conn:
        conn.execute("""
            INSERT INTO chat_sessions (id, title, created_at, updated_at, document_id)
            VALUES (?, ?, ?, ?, ?)
            ON CONFLICT(id) DO UPDATE SET
                updated_at = excluded.updated_at,
                document_id = COALESCE(excluded.document_id, chat_sessions.document_id)
        """, (session_id, title or "Đoạn nghiên cứu", now, now, document_id))
        conn.execute("""
            INSERT OR REPLACE INTO research_runs (
                id, question, status, created_at, final_report,
                verified_claims, rejected_claims, evidence_spans, reasoning_trace, error, document_id, session_id
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            run_id, question, status, now, final_report,
            json.dumps(verified_claims or [], ensure_ascii=False),
            json.dumps(rejected_claims or [], ensure_ascii=False),
            json.dumps(evidence_spans or [], ensure_ascii=False),
            json.dumps(reasoning_trace or [], ensure_ascii=False),
            error, document_id, session_id,
        ))
        if documents is not None:
            _write_run_documents(conn, run_id, documents)
        return _read_runs(conn, "WHERE r.id = ?", (run_id,))[0]


def update_run_result(
    run_id: str,
    status: str,
    final_report: str = "",
    verified_claims: list = None,
    rejected_claims: list = None,
    evidence_spans: list = None,
    reasoning_trace: list = None,
    error: Optional[str] = None,
    documents: list[dict[str, Any]] | None = None,
    deadline_at: float | None = None,
) -> bool:
    """Write progress or a terminal result only while the run is processing."""
    values = (
        status, final_report,
        json.dumps(verified_claims or [], ensure_ascii=False),
        json.dumps(rejected_claims or [], ensure_ascii=False),
        json.dumps(evidence_spans or [], ensure_ascii=False),
        json.dumps(reasoning_trace or [], ensure_ascii=False),
        error, run_id,
    )
    with db_session() as conn, conn:
        if deadline_at is not None:
            # Test the monotonic deadline after acquiring the SQLite write lock.
            conn.execute("BEGIN IMMEDIATE")
            if time.monotonic() >= deadline_at:
                return False
        cursor = conn.execute("""
            UPDATE research_runs SET
                status = ?, final_report = ?, verified_claims = ?, rejected_claims = ?,
                evidence_spans = ?, reasoning_trace = ?, error = ?
            WHERE id = ? AND status = 'processing'
        """, values)
        if not cursor.rowcount:
            return False
        if documents is not None:
            _write_run_documents(conn, run_id, documents)
            document_id = documents[0]["id"] if documents else None
            conn.execute("UPDATE research_runs SET document_id = ? WHERE id = ?", (document_id, run_id))
            if document_id:
                conn.execute("""
                    UPDATE chat_sessions SET document_id = ?
                    WHERE id = (SELECT session_id FROM research_runs WHERE id = ?)
                """, (document_id, run_id))
        return True


def run_is_processing(run_id: str) -> bool:
    with db_session() as conn:
        row = conn.execute("SELECT status FROM research_runs WHERE id = ?", (run_id,)).fetchone()
    return row is not None and row["status"] == "processing"


def cancel_run(run_id: str) -> str | None:
    """Cancel atomically and return the actual status, preserving recorded progress."""
    with db_session() as conn, conn:
        conn.execute(
            "UPDATE research_runs SET status = 'cancelled' WHERE id = ? AND status = 'processing'",
            (run_id,),
        )
        row = conn.execute("SELECT status FROM research_runs WHERE id = ?", (run_id,)).fetchone()
        return row["status"] if row else None


def _read_runs(conn: sqlite3.Connection, clause: str, args: tuple = ()) -> list[dict[str, Any]]:
    rows = conn.execute("""
        SELECT r.*,
            (SELECT json_group_array(json_object('id', document_id, 'name', name, 'sha256', sha256))
             FROM (SELECT document_id, name, sha256 FROM run_documents
                   WHERE run_id = r.id ORDER BY position)) AS documents
        FROM research_runs r
    """ + clause, args)
    runs = []
    for row in rows:
        run = dict(row)
        for key in ("verified_claims", "rejected_claims", "evidence_spans", "reasoning_trace", "documents"):
            run[key] = json.loads(run.get(key) or "[]")
        # Legacy runs only recorded a primary ID. Its historical bytes are unknown.
        run["document_ids"] = [item["id"] for item in run["documents"]]
        if not run["document_ids"] and run.get("document_id"):
            run["document_ids"] = [run["document_id"]]
        runs.append(run)
    return runs


def get_run(run_id: str) -> Optional[dict[str, Any]]:
    with db_session() as conn:
        runs = _read_runs(conn, "WHERE r.id = ?", (run_id,))
    return runs[0] if runs else None


def list_runs() -> list[dict[str, Any]]:
    with db_session() as conn:
        return _read_runs(conn, "ORDER BY r.created_at DESC, r.rowid DESC")


def delete_run(run_id: str) -> bool:

    conn = get_db_connection()

    cursor = conn.cursor()

    cursor.execute("DELETE FROM research_runs WHERE id = ?", (run_id,))

    deleted = cursor.rowcount > 0

    conn.commit()

    conn.close()

    return deleted


def clear_all_runs() -> int:
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute("DELETE FROM research_runs")
    deleted = cursor.rowcount
    conn.commit()
    conn.close()
    return deleted


def cleanup_old_runs(retention_days: int = 30, keep_minimum: int = 200) -> int:
    """
    Cleans up old research runs older than retention_days while preserving at least keep_minimum recent runs.
    """
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute("""
        DELETE FROM research_runs 
        WHERE id NOT IN (
            SELECT id FROM research_runs ORDER BY created_at DESC LIMIT ?
        )
        AND datetime(created_at) < datetime('now', '-' || ? || ' days')
    """, (keep_minimum, retention_days))
    deleted = cursor.rowcount
    conn.commit()
    conn.close()
    return deleted







# ==================== CHAT SESSION OPERATIONS ====================

def create_session(session_id: str, title: str, document_id: Optional[str] = None) -> dict[str, Any]:
    conn = get_db_connection()
    cursor = conn.cursor()
    now = datetime.datetime.now().isoformat()
    cursor.execute("""
        INSERT OR REPLACE INTO chat_sessions (id, title, created_at, updated_at, document_id)
        VALUES (?, ?, ?, ?, ?)
    """, (session_id, title, now, now, document_id))
    conn.commit()
    conn.close()
    return get_session(session_id)


def get_session(session_id: str) -> Optional[dict[str, Any]]:
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM chat_sessions WHERE id = ?", (session_id,))
    row = cursor.fetchone()
    conn.close()
    if not row:
        return None
    return dict(row)


def list_sessions() -> list[dict[str, Any]]:
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute("""
        SELECT s.id, s.title, s.created_at, s.updated_at, s.document_id,
               COUNT(r.id) as message_count
        FROM chat_sessions s
        LEFT JOIN research_runs r ON s.id = r.session_id
        GROUP BY s.id
        ORDER BY s.updated_at DESC, s.created_at DESC
    """)
    rows = cursor.fetchall()
    conn.close()
    return [dict(r) for r in rows]


def rename_session(session_id: str, new_title: str) -> bool:
    conn = get_db_connection()
    cursor = conn.cursor()
    now = datetime.datetime.now().isoformat()
    cursor.execute("""
        UPDATE chat_sessions SET title = ?, updated_at = ? WHERE id = ?
    """, (new_title.strip(), now, session_id))
    updated = cursor.rowcount > 0
    conn.commit()
    conn.close()
    return updated


def delete_session(session_id: str) -> bool:
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute("DELETE FROM chat_sessions WHERE id = ?", (session_id,))
    sess_deleted = cursor.rowcount > 0
    cursor.execute("DELETE FROM research_runs WHERE session_id = ?", (session_id,))
    conn.commit()
    conn.close()
    return sess_deleted


def clear_all_sessions() -> int:
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute("DELETE FROM chat_sessions")
    cursor.execute("DELETE FROM research_runs")
    count = cursor.rowcount
    conn.commit()
    conn.close()
    return count


def get_session_runs(session_id: str) -> list[dict[str, Any]]:
    with db_session() as conn:
        return _read_runs(conn, "WHERE r.session_id = ? ORDER BY r.created_at ASC", (session_id,))


# ==================== LLM CACHE OPERATIONS ====================



def get_cached_llm(prompt_hash: str) -> Optional[str]:

    """Retrieves cached LLM completion by prompt hash."""

    conn = get_db_connection()

    cursor = conn.cursor()

    cursor.execute("SELECT response FROM llm_cache WHERE prompt_hash = ?", (prompt_hash,))

    row = cursor.fetchone()

    conn.close()

    return row["response"] if row else None





def set_cached_llm(prompt_hash: str, prompt: str, response: str):

    """Caches LLM response to eliminate redundant API calls."""

    conn = get_db_connection()

    cursor = conn.cursor()

    now = datetime.datetime.now().isoformat()

    cursor.execute("""

        INSERT OR REPLACE INTO llm_cache (prompt_hash, prompt, response, created_at)

        VALUES (?, ?, ?, ?)

    """, (prompt_hash, prompt, response, now))

    conn.commit()

    conn.close()







def log_api_usage(provider: str, model: str, endpoint: str = "generateContent", timestamp: Optional[str] = None):
    """Logs an external API request (e.g. Gemini API) into api_usage_logs for daily quota tracking."""
    try:
        conn = get_db_connection()
        cursor = conn.cursor()
        ts = timestamp or datetime.datetime.now().isoformat()
        cursor.execute(
            "INSERT INTO api_usage_logs (provider, model, endpoint, timestamp) VALUES (?, ?, ?, ?)",
            (provider, model, endpoint, ts),
        )
        conn.commit()
        conn.close()
    except Exception as e:
        logger.warning(f"Failed to log API usage for {provider}/{model}: {e}")


# ===================== RUN CHECKPOINTS & RECOVERY (PR-08) =====================

def _json_safe_snapshot(data: Any) -> str:
    return json.dumps(data, ensure_ascii=False, default=str)


def _sanitize_motion_payload_for_db(ev: dict[str, Any]) -> dict[str, Any]:
    """Filters a motion event down to minimal replay metadata (no PDF binary, server paths, or secrets)."""
    blocked_keys = {
        "source_path", "pdf_path", "pdf_paths", "path", "file_path", "abs_path",
        "api_key", "secret", "password", "token", "authorization", "cookie",
        "raw_pdf", "pdf_bytes", "content_bytes",
    }

    def _clean_ref(ref: Any) -> dict[str, Any] | None:
        if not isinstance(ref, dict):
            return None
        out: dict[str, Any] = {}
        allowed = (
            "evidence_id", "source_unit_id", "chunk_id", "document_id", "catalog_id",
            "document_sha256", "occurrence_id", "figure_box", "region_verified",
            "doc_id", "doc_name", "page", "bbox", "normalized_bbox", "visual_bbox",
            "regions", "pdfjs_region", "figure_id", "unit_type", "extraction_method",
            "role", "origin_role", "origin_task_id", "is_cited", "verification_state",
            "verdict", "rationale", "claim_ids", "source_origin",
        )
        for k in allowed:
            if k in ref and ref[k] is not None:
                out[k] = _clean_nested(ref[k])
        if "evidence_id" not in out and ref.get("id") is not None:
            out["evidence_id"] = str(ref["id"])
        if "page" not in out and ref.get("page_no") is not None:
            out["page"] = ref["page_no"]
        q = ref.get("quote") or ref.get("text")
        if isinstance(q, str) and q.strip():
            out["quote"] = compact_target_quote(q, 400) if len(q.strip()) > 400 else q.strip()
        return out

    def _clean_nested(val: Any, depth: int = 0) -> Any:
        if depth > 4:
            return None
        if isinstance(val, dict):
            cleaned: dict[str, Any] = {}
            for nk, nv in val.items():
                lnk = str(nk).lower()
                if lnk in blocked_keys or "secret" in lnk or "password" in lnk or "api_key" in lnk:
                    continue
                cleaned[nk] = _clean_nested(nv, depth + 1)
            return cleaned
        if isinstance(val, list):
            return [_clean_nested(item, depth + 1) for item in val[:32]]
        if isinstance(val, (bytes, bytearray)):
            return None
        return val

    sanitized: dict[str, Any] = {}
    for k, v in (ev or {}).items():
        lk = str(k).lower()
        if lk in blocked_keys or "secret" in lk or "password" in lk or "api_key" in lk:
            continue
        if k in ("evidence_refs", "targets") and isinstance(v, list):
            cleaned_refs = [cr for cr in (_clean_ref(item) for item in v[:16]) if cr is not None]
            sanitized[k] = cleaned_refs
        elif k == "detail" and isinstance(v, str):
            sanitized[k] = v[:500]
        elif k == "error" and isinstance(v, str):
            sanitized[k] = v[:400]
        else:
            sanitized[k] = _clean_nested(v, 0)
    return sanitized


def _compute_complete_through(conn: sqlite3.Connection, run_id: str) -> int:
    rows = conn.execute(
        "SELECT sequence FROM run_motion_events WHERE run_id = ? ORDER BY sequence ASC",
        (run_id,),
    ).fetchall()
    contiguous = 0
    for row in rows:
        seq = int(row["sequence"])
        if seq == contiguous + 1:
            contiguous = seq
        elif seq > contiguous + 1:
            break
    return contiguous


def append_motion_batch(run_id: str, events: list[dict[str, Any]]) -> dict[str, Any]:
    """Idempotently persists a batch of sanitized motion events for an existing run."""
    if not run_id or not events:
        return {"written": 0, "skipped_deleted": False, "complete_through": 0}
    now = datetime.datetime.now().isoformat()
    with db_session() as conn, conn:
        exists = conn.execute(
            "SELECT 1 FROM research_runs WHERE id = ?",
            (run_id,),
        ).fetchone()
        if not exists:
            return {"written": 0, "skipped_deleted": True, "complete_through": 0}
        rows_to_insert = []
        for ev in events:
            if not isinstance(ev, dict):
                continue
            eid = str(ev.get("event_id") or "").strip()
            raw_seq = ev.get("sequence")
            if not eid or not isinstance(raw_seq, int) or isinstance(raw_seq, bool) or raw_seq < 1:
                continue
            clean = _sanitize_motion_payload_for_db(ev)
            clean["run_id"] = run_id
            clean["event_id"] = eid
            clean["sequence"] = raw_seq
            rows_to_insert.append((run_id, raw_seq, eid, _json_safe_snapshot(clean), now))
        written = 0
        if rows_to_insert:
            cursor = conn.executemany(
                """
                INSERT OR IGNORE INTO run_motion_events (run_id, sequence, event_id, payload_json, created_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                rows_to_insert,
            )
            written = max(0, int(cursor.rowcount or 0))
        complete_through = _compute_complete_through(conn, run_id)
    return {
        "written": written,
        "skipped_deleted": False,
        "complete_through": complete_through,
    }


def list_run_motion_events(
    run_id: str,
    *,
    after_sequence: int = 0,
    limit: int = 200,
) -> dict[str, Any]:
    """Returns paginated persisted motion events strictly ordered by sequence."""
    safe_after = max(0, int(after_sequence or 0))
    safe_limit = max(1, min(500, int(limit or 200)))
    with db_session() as conn:
        rows = conn.execute(
            """
            SELECT sequence, event_id, payload_json
            FROM run_motion_events
            WHERE run_id = ? AND sequence > ?
            ORDER BY sequence ASC
            LIMIT ?
            """,
            (run_id, safe_after, safe_limit + 1),
        ).fetchall()
        has_more = len(rows) > safe_limit
        page_rows = rows[:safe_limit]
        events: list[dict[str, Any]] = []
        next_sequence = safe_after
        for row in page_rows:
            try:
                payload = json.loads(row["payload_json"])
            except Exception:
                payload = {"run_id": run_id, "event_id": row["event_id"], "sequence": int(row["sequence"])}
            if isinstance(payload, dict):
                payload["run_id"] = run_id
                payload["sequence"] = int(row["sequence"])
                payload["event_id"] = str(row["event_id"])
                events.append(payload)
            next_sequence = max(next_sequence, int(row["sequence"]))
        complete_through = _compute_complete_through(conn, run_id)
    return {
        "run_id": run_id,
        "events": events,
        "next_sequence": next_sequence,
        "has_more": has_more,
        "complete_through": complete_through,
    }


def save_run_checkpoint(
    run_id: str,
    step_index: int,
    node_name: str,
    state_snapshot: dict[str, Any],
    *,
    evidence_store: Optional[dict[str, Any]] = None,
    dag_state: Optional[dict[str, Any]] = None,
    config=None,
    mode: str | None = None,
) -> bool:
    """Persists a recoverable node-level checkpoint for a research run."""
    if not run_id:
        return False
    now = datetime.datetime.now().isoformat()
    try:
        from core.checkpoint_provenance import checkpoint_metadata

        snapshot = json.loads(_json_safe_snapshot(state_snapshot))
        snapshot["_checkpoint_integrity"] = checkpoint_metadata(snapshot, config, mode)
        with db_session() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO run_checkpoints
                    (run_id, step_index, node_name, state_json, evidence_store_json, dag_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    run_id,
                    int(step_index),
                    str(node_name),
                    _json_safe_snapshot(snapshot),
                    _json_safe_snapshot(evidence_store or {}),
                    _json_safe_snapshot(dag_state or {}),
                    now,
                ),
            )
            conn.commit()
        return True
    except Exception as exc:
        logger.warning("Failed to save checkpoint for run %s step %s: %s", run_id, step_index, exc)
        return False


def _decode_checkpoint_row(row: sqlite3.Row) -> dict[str, Any]:
    def _loads(raw: Any) -> dict[str, Any]:
        if not raw:
            return {}
        try:
            val = json.loads(raw)
            return val if isinstance(val, dict) else {}
        except Exception:
            return {}

    state = _loads(row["state_json"])
    integrity = state.pop("_checkpoint_integrity", None)
    return {
        "run_id": row["run_id"],
        "step_index": int(row["step_index"]),
        "node_name": row["node_name"],
        "state": state,
        "integrity": integrity,
        "evidence_store": _loads(row["evidence_store_json"]),
        "dag": _loads(row["dag_json"]),
        "created_at": row["created_at"],
    }


def get_latest_run_checkpoint(run_id: str) -> Optional[dict[str, Any]]:
    """Returns the most recent persisted checkpoint for `run_id`, or None."""
    with db_session() as conn:
        row = conn.execute(
            """
            SELECT run_id, step_index, node_name, state_json, evidence_store_json, dag_json, created_at
            FROM run_checkpoints
            WHERE run_id = ?
            ORDER BY step_index DESC
            LIMIT 1
            """,
            (run_id,),
        ).fetchone()
    return _decode_checkpoint_row(row) if row else None


def list_run_checkpoints(run_id: str) -> list[dict[str, Any]]:
    """Returns all checkpoints for `run_id` ordered chronologically by step_index."""
    with db_session() as conn:
        rows = conn.execute(
            """
            SELECT run_id, step_index, node_name, state_json, evidence_store_json, dag_json, created_at
            FROM run_checkpoints
            WHERE run_id = ?
            ORDER BY step_index ASC
            """,
            (run_id,),
        ).fetchall()
    return [_decode_checkpoint_row(row) for row in rows]


def list_recoverable_runs() -> list[dict[str, Any]]:
    """Returns runs that were interrupted (processing/failed/timed_out) and have a saved checkpoint."""
    with db_session() as conn:
        rows = conn.execute(
            """
            SELECT r.id AS run_id, r.question, r.status, r.created_at,
                   MAX(c.step_index) AS last_step_index
            FROM research_runs r
            INNER JOIN run_checkpoints c ON c.run_id = r.id
            WHERE r.status IN ('processing', 'failed', 'timed_out', 'cancelled')
            GROUP BY r.id
            ORDER BY r.created_at DESC
            """
        ).fetchall()
    return [dict(row) for row in rows]


# Initialize on import

init_db()

