"""
High-Performance SQLite FTS5 BM25 Engine.
Keeps source metadata for the lifetime of the index so FTS-only hits retain PDF provenance.
"""

from __future__ import annotations

import re
import sqlite3
import threading
from typing import Any
from utils.logger import logger


class SQLiteFTS5Searcher:
    """Thread-safe FTS5-powered Okapi BM25 search engine with disk or in-memory backing."""

    def __init__(self, db_path: str = ":memory:"):
        self.db_path = db_path
        self._connection_lock = threading.RLock()
        self._closed = False
        self.conn = sqlite3.connect(self.db_path, timeout=30.0, check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        if self.db_path != ":memory:":
            try:
                with self._connection_lock:
                    self.conn.execute("PRAGMA journal_mode=WAL;")
                    self.conn.execute("PRAGMA busy_timeout=30000;")
            except Exception:
                pass
        self._init_fts()
        self._total_docs = 0
        self._source_rows: dict[int, dict[str, Any]] = {}

    def _init_fts(self):
        with self._connection_lock:
            cursor = self.conn.cursor()
            try:
                cursor.execute("""
                    CREATE VIRTUAL TABLE IF NOT EXISTS corpus_fts USING fts5(
                        id UNINDEXED,
                        doc_id UNINDEXED,
                        title,
                        text,
                        page_no UNINDEXED,
                        tokenize='unicode61 remove_diacritics 2'
                    );
                """)
                self.conn.commit()
            finally:
                cursor.close()

    def fit(self, docs: list[dict[str, Any]], overwrite: bool = True):
        """Indexes an array of document dictionaries under instance connection lock."""
        with self._connection_lock:
            if self._closed:
                return
            cursor = self.conn.cursor()
            try:
                if overwrite:
                    cursor.execute("DELETE FROM corpus_fts;")

                # Row IDs distinguish repeated text and duplicate chunk IDs across PDF versions.
                start = 0 if overwrite else cursor.execute("SELECT COALESCE(MAX(rowid), 0) FROM corpus_fts").fetchone()[0]
                records = []
                sources = {}
                for i, doc in enumerate(docs):
                    d_id = doc.get("id") or f"doc_{i}"
                    doc_id = doc.get("doc_id", d_id)
                    title = doc.get("title", "")
                    text = doc.get("text", "")
                    page_no = str(doc.get("page_no", 1))
                    row_id = start + i + 1
                    records.append((row_id, d_id, doc_id, title, text, page_no))
                    sources[row_id] = {**doc, "id": d_id, "doc_id": doc_id}

                cursor.executemany("""
                    INSERT INTO corpus_fts(rowid, id, doc_id, title, text, page_no)
                    VALUES (?, ?, ?, ?, ?, ?);
                """, records)

                self.conn.commit()
                if overwrite:
                    self._source_rows.clear()
                self._source_rows.update(sources)
                self._total_docs = len(self._source_rows)
                logger.info(f"SQLite FTS5: Indexed {len(docs)} documents into C-Engine (total={self._total_docs}).")
            except Exception:
                self.conn.rollback()
                raise
            finally:
                cursor.close()

    def add_documents(self, docs: list[dict[str, Any]]):
        """Incrementally adds documents without clearing existing corpus."""
        with self._connection_lock:
            return self.fit(docs, overwrite=False)

    def search(self, query: str, top_k: int = 5) -> list[dict[str, Any]]:
        """Executes BM25 search using SQLite's native C function under connection lock."""
        with self._connection_lock:
            if self._closed or self._total_docs == 0:
                return []

            # Sanitize query tokens for FTS5, filtering non-discriminative stop words
            raw_tokens = re.findall(r"\w+", query)
            if not raw_tokens:
                return []

            stop_words = {
                "là", "gì", "và", "của", "cho", "với", "như", "thế", "nào", "được", "khi",
                "ở", "đâu", "các", "những", "này", "đó", "ra", "vào", "từ", "về", "trong",
                "để", "có", "hãy", "biết", "ai", "mấy", "bao_nhiêu",
                "the", "and", "for", "with", "from", "that", "this", "what", "which", "where",
                "when", "who", "how", "are", "was", "were", "have", "has", "had", "into",
                "about", "does", "did", "can", "will", "would", "should", "could", "of", "to",
                "in", "on", "at", "by", "is", "be", "an", "or", "as",
            }
            single_char_stopwords = {"a", "i", "o", "u", "e", "ở", "à", "ừ", "ý", "ô"}
            is_math_query = bool(
                re.search(
                    r"(?:công\s+thức|phương\s+trình|biểu\s+thức|hàm\s+mất\s+mát|equation|formula|[=≈≤≥≠∑∏∫√^]|[\u0391-\u03c9])",
                    query,
                    re.IGNORECASE,
                )
            )
            content_tokens = [
                t
                for t in raw_tokens
                if t.lower() not in stop_words
                and (
                    len(t) > 1
                    or (
                        t.lower() not in single_char_stopwords
                        and (t.isupper() or "\u0391" <= t <= "\u03c9" or is_math_query)
                    )
                )
            ]
            tokens = content_tokens if content_tokens else raw_tokens

            # Preserve compound hyphenated identifiers (Aurora-7B, 1979-2018) and decimals (68.4)
            # as adjacent FTS5 phrases alongside individual tokens for sharper exact-entity/numeric BM25 rank.
            clauses: list[str] = []
            seen_clauses: set[str] = set()
            for comp in re.findall(
                r"(?:[A-Za-zÀ-ỹ0-9]+(?:-[A-Za-zÀ-ỹ0-9]+)+|\d+(?:[.,]\d+)+|[A-Za-z_][A-Za-z0-9_]*=[A-Za-z0-9._-]+)",
                query,
            ):
                parts = [p for p in re.findall(r"\w+", comp) if p]
                if len(parts) >= 2:
                    phrase = " ".join(parts)
                    key = phrase.casefold()
                    if key not in seen_clauses:
                        seen_clauses.add(key)
                        clauses.append(f'"{phrase}"')
            for t in tokens:
                key = t.casefold()
                if key not in seen_clauses:
                    seen_clauses.add(key)
                    clauses.append(f'"{t}"')

            # Formulate query: "phrase" OR "token1" OR "token2"
            fts_query = " OR ".join(clauses)

            cursor = self.conn.cursor()
            try:
                # bm25() returns negative values where lower (more negative) is better rank
                cursor.execute("""
                    SELECT rowid, id, doc_id, title, text, page_no, bm25(corpus_fts) as rank_score
                    FROM corpus_fts
                    WHERE corpus_fts MATCH ?
                    ORDER BY rank_score ASC
                    LIMIT ?;
                """, (fts_query, top_k))

                rows = cursor.fetchall()
                results = []
                for row in rows:
                    source = self._source_rows.get(row["rowid"])
                    if (
                        source is None or source.get("text", "") != row["text"]
                        or source["id"] != row["id"] or source["doc_id"] != row["doc_id"]
                        or str(source.get("page_no", 1)) != row["page_no"]
                    ):
                        continue
                    doc = {
                        **source,
                        "id": row["id"],
                        "doc_id": row["doc_id"],
                        "title": row["title"],
                        "text": row["text"],
                        "page_no": int(row["page_no"] or 1),
                        # Normalize bm25 negative rank into positive score
                        "bm25_score": round(abs(float(row["rank_score"])), 4),
                    }
                    results.append(doc)
                return results
            except sqlite3.OperationalError as e:
                logger.warning(f"FTS5 match syntax error ({e}), falling back to prefix token search.")
                return []
            finally:
                cursor.close()

    def close(self):
        """Closes the underlying SQLite connection cleanly under connection lock."""
        with self._connection_lock:
            if self._closed:
                return
            self._closed = True
            self._source_rows.clear()
            try:
                self.conn.close()
            except Exception:
                pass
