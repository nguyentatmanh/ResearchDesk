"""
Shared Semantic Retrieval Pipeline for Hybrid & Gemini Modes.
Provides:
  1. Cross-lingual bilingual query bridging (Vietnamese <-> English) with zero-latency offline fallback.
  2. Page-diverse passage ordering to maximize multi-page evidence coverage.
  3. Table-aware priority boosting for numeric/table/comparison queries.
  4. Adaptive Dense Retrieval (Kaggle BGE-M3 primary, optional Gemini Embedding secondary)
     + Guarded MiniLM Cross-Encoder Reranking (preserving top-k Hybrid prefix).
"""

from __future__ import annotations

from collections import OrderedDict
from enum import Enum
import math
import os
import re
import threading
import time
from typing import Any, Iterable

import httpx

from agents.agent1_retrieval.tools.hybrid import reciprocal_rank_fusion
from agents.agent1_retrieval.tools.remote_dense import (
    DEFAULT_DENSE_RRF_K,
    DEFAULT_DENSE_WEIGHT,
    DenseRetrievalError,
    RemoteDenseRetriever,
)
from agents.agent1_retrieval.tools.remote_rerank import MAX_CANDIDATES, RerankError, rerank_passages
from agents.agent1_retrieval.tools.worker_capabilities import (
    resolve_embedding_batch_size,
    resolve_rerank_max_candidates,
    resolve_rerank_max_chars,
)
from core.config import get_run_settings
from core.pdf_figures import extract_pdf_figures
from core.provider_router import is_gemini_permitted
from core.task_scheduler import (
    TaskCancelledError,
    effective_http_timeout,
    make_cancellable_post,
    raise_if_task_cancelled,
)
from core.token_usage import metered_post
from utils.bilingual import expand_bilingual_tokens
from utils.logger import logger


_FIGURE_CHUNKS_LOCK = threading.RLock()
_FIGURE_CHUNKS_CACHE: OrderedDict[tuple[Any, ...], list[dict[str, Any]]] = OrderedDict()


def clear_figure_chunks_cache() -> None:
    with _FIGURE_CHUNKS_LOCK:
        _FIGURE_CHUNKS_CACHE.clear()


def extract_searchable_figure_chunks(
    pdf_paths: Iterable[str | None],
    *,
    already_ocr_pages: dict[str, set[int]] | None = None,
) -> list[dict[str, Any]]:
    """
    Indexes PDF figures that carry meaningful captions or embedded axis/legend labels
    as searchable retrieval units (unit_type='figure') so data questions can locate
    relevant charts/diagrams even without explicitly naming 'Figure X'.
    Skips redundant full-page scan OCR for pages already OCR-indexed by `load_or_parse_selected_pdf`,
    and caches per-file outputs so follow-up retrieval rounds run in 0ms.
    """
    chunks: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for raw_path in dict.fromkeys(p for p in pdf_paths if p):
        path = str(raw_path)
        if not path.lower().endswith(".pdf") or not os.path.isfile(path):
            continue
        c_path = canonical_doc_path(path)
        skip_pages = frozenset((already_ocr_pages or {}).get(c_path, ()))
        try:
            st = os.stat(path)
            fig_cache_key: tuple[Any, ...] | None = (
                c_path,
                int(st.st_mtime_ns),
                int(st.st_size),
                id(extract_pdf_figures),
                skip_pages,
            )
        except OSError:
            fig_cache_key = None

        if fig_cache_key is not None:
            with _FIGURE_CHUNKS_LOCK:
                cached_list = _FIGURE_CHUNKS_CACHE.get(fig_cache_key)
                if cached_list is not None:
                    _FIGURE_CHUNKS_CACHE.move_to_end(fig_cache_key)
                    for item in cached_list:
                        cid_c = item.get("id")
                        if cid_c not in seen_ids:
                            seen_ids.add(cid_c)
                            chunks.append(dict(item))
                    continue

        try:
            figures = extract_pdf_figures(path)
        except Exception as exc:
            logger.debug("[SemanticPipeline] Skipping figure indexing for %s: %s", path, exc)
            continue

        file_chunks: list[dict[str, Any]] = []
        scan_doc = None
        from core.pdf_ingest import compute_file_sha256, is_garbled_native_pdf_text

        try:
            doc_sha = compute_file_sha256(path)
        except OSError:
            doc_sha = ""
        try:
            for fig in figures:
                caption = (fig.get("caption") or "").strip()
                embedded = (fig.get("embedded_text") or "").strip()
                if caption and is_garbled_native_pdf_text(caption):
                    caption = ""
                if embedded and is_garbled_native_pdf_text(embedded):
                    embedded = ""
                p_no = int(fig["page_no"])
                ocr_text = ""
                if fig.get("kind") == "scan" and not embedded:
                    if p_no in skip_pages:
                        # Page already has an `ocr_scan` chunk from `load_or_parse_selected_pdf`;
                        # avoid duplicate full-page OCR and duplicate scan chunks.
                        if not caption:
                            continue
                    else:
                        try:
                            import fitz
                            from core.pdf_ingest import ocr_pdf_page_if_needed

                            if scan_doc is None:
                                scan_doc = fitz.open(path)
                            p_idx = p_no - 1
                            if 0 <= p_idx < len(scan_doc):
                                ocr_res = ocr_pdf_page_if_needed(scan_doc[p_idx], doc_sha256=doc_sha, page_no=p_no)
                                ocr_text = str(ocr_res.get("text") or "").strip()
                        except Exception:
                            ocr_text = ""

                fid = fig["figure_id"]
                fig_kind = str(fig.get("kind") or "").lower()
                fig_unit_type = (
                    "chart"
                    if ("chart" in fig_kind or "plot" in fig_kind or "bar" in fig_kind)
                    else "figure"
                )
                # Emit separate canonical units matching `core.figure_qa.add_figure_evidence`
                # (same `id`, `text`, `bbox`, `document_sha256`, `extraction_method`, `metadata`)
                # so Retrieval and Reader never produce conflicting `occurrence_id`s in EvidenceStore.
                candidates: list[tuple[str, str, list[Any], str, str, float, str]] = []
                if caption:
                    candidates.append((
                        f"{fid}:caption",
                        caption[:1800],
                        list(fig.get("caption_bbox") or fig["bbox"]),
                        fig_unit_type,
                        "figure_caption",
                        0.95,
                        "caption",
                    ))
                if embedded:
                    candidates.append((
                        f"{fid}:embedded_text",
                        embedded[:1800],
                        list(fig["bbox"]),
                        fig_unit_type,
                        "figure_embedded_text",
                        0.90,
                        "embedded_text",
                    ))
                if ocr_text and not embedded:
                    candidates.append((
                        f"{fid}:ocr_scan",
                        ocr_text[:1800],
                        list(fig["bbox"]),
                        "ocr_scan",
                        "ocr_fallback",
                        0.75,
                        "ocr_scan",
                    ))

                for cid, body_text, box_coords, u_type, ext_method, ext_conf, fig_field in candidates:
                    if len(body_text) < 8 or cid in seen_ids:
                        continue
                    seen_ids.add(cid)
                    entry = {
                        "id": cid,
                        "chunk_id": cid,
                        "doc_id": fig["doc_id"],
                        "document_sha256": doc_sha,
                        "title": fig["doc_id"],
                        "page_no": p_no,
                        "page": p_no,
                        "text": body_text,
                        "content": body_text,
                        "sentences": [body_text],
                        "source_path": fig["source_path"],
                        "is_selected_pdf": True,
                        "unit_type": u_type,
                        "extraction_method": ext_method,
                        "confidence": ext_conf,
                        "figure_id": fid,
                        "bbox": box_coords,
                        "metadata": {"figure_id": fid, "figure_field": fig_field},
                    }
                    file_chunks.append(entry)
                    chunks.append(entry)
        finally:
            if scan_doc is not None:
                try:
                    scan_doc.close()
                except Exception:
                    pass

        if fig_cache_key is not None:
            with _FIGURE_CHUNKS_LOCK:
                _FIGURE_CHUNKS_CACHE[fig_cache_key] = [dict(c) for c in file_chunks]
                _FIGURE_CHUNKS_CACHE.move_to_end(fig_cache_key)
                while len(_FIGURE_CHUNKS_CACHE) > 24:
                    _FIGURE_CHUNKS_CACHE.popitem(last=False)
    return chunks


from utils.language import detect_corpus_language, is_vietnamese_text

_SHARED_DENSE_RETRIEVER = RemoteDenseRetriever()
MAX_REMOTE_DENSE_POOL = max(16, int(os.getenv("MAX_REMOTE_DENSE_POOL", "48")))
_GEMINI_EMBED_COOLDOWN_UNTIL: float = 0.0
_LEXICAL_INDEX_LOCK = threading.RLock()
_LEXICAL_INDEX_CACHE: OrderedDict[tuple[Any, ...], tuple[list[dict[str, Any]], Any, Any]] = OrderedDict()


def build_cached_pdf_lexical_pool(
    pdf_paths: Iterable[str | None],
    *,
    loader: Any | None = None,
) -> tuple[list[dict[str, Any]], Any, Any] | None:
    """
    Loads selected PDF chunks + searchable figure chunks and builds `(active_pool, active_fts, active_bm25)`
    ONCE per document state, sharing the compiled C-Engine FTS5 and BM25 indexes across parallel DAG
    sub-query branches and follow-up turns in 0ms.
    """
    from agents.agent1_retrieval.tools.bm25 import SimpleBM25
    from agents.agent1_retrieval.tools.fts5_search import SQLiteFTS5Searcher
    from core.tools import load_or_parse_selected_pdf

    effective_loader = loader or load_or_parse_selected_pdf
    valid_paths = [str(p) for p in dict.fromkeys(p for p in pdf_paths if p)]
    if not valid_paths:
        return None

    per_doc_lists: list[list[dict[str, Any]]] = []
    sig_parts: list[Any] = [id(effective_loader)]
    for p in valid_paths:
        raise_if_task_cancelled("semantic_pdf_parse")
        chunks = effective_loader(p)
        if chunks:
            per_doc_lists.append(chunks)
            sig_parts.append((os.path.abspath(p), id(chunks), len(chunks)))
        else:
            sig_parts.append((os.path.abspath(p), 0, 0))

    cache_key = tuple(sig_parts)
    with _LEXICAL_INDEX_LOCK:
        if cache_key in _LEXICAL_INDEX_CACHE:
            _LEXICAL_INDEX_CACHE.move_to_end(cache_key)
            return _LEXICAL_INDEX_CACHE[cache_key]

    raise_if_task_cancelled("semantic_index_build")
    pdf_chunks: list[dict[str, Any]] = []
    for c_list in per_doc_lists:
        pdf_chunks.extend(c_list)
    already_ocr_pages: dict[str, set[int]] = {}
    for ch in pdf_chunks:
        if isinstance(ch, dict) and (
            str(ch.get("unit_type") or "").lower() == "ocr_scan"
            or str(ch.get("extraction_method") or "").startswith("ocr_")
        ):
            ch_src = canonical_doc_path(ch.get("source_path"))
            ch_pno = ch.get("page_no") or ch.get("page")
            if ch_src and isinstance(ch_pno, int) and ch_pno >= 1:
                already_ocr_pages.setdefault(ch_src, set()).add(ch_pno)
    figure_chunks = extract_searchable_figure_chunks(valid_paths, already_ocr_pages=already_ocr_pages)
    if figure_chunks:
        pdf_chunks.extend(figure_chunks)
    if not pdf_chunks:
        return None

    raise_if_task_cancelled("semantic_lexical_fit")
    active_fts = SQLiteFTS5Searcher()
    active_bm25 = SimpleBM25()
    active_fts.fit(pdf_chunks)
    active_bm25.fit(pdf_chunks)

    entry = (pdf_chunks, active_fts, active_bm25)
    with _LEXICAL_INDEX_LOCK:
        _LEXICAL_INDEX_CACHE[cache_key] = entry
        _LEXICAL_INDEX_CACHE.move_to_end(cache_key)
        while len(_LEXICAL_INDEX_CACHE) > 8:
            _LEXICAL_INDEX_CACHE.popitem(last=False)
    return entry


class DocExtractionStatus(str, Enum):
    """Per-document extraction lifecycle status distinguishing scanned PDFs from genuinely broken PDFs."""

    TEXT_EXTRACTED = "TEXT_EXTRACTED"
    OCR_REQUIRED = "OCR_REQUIRED"
    PARSE_ERROR = "PARSE_ERROR"
    OCR_COMPLETED = "OCR_COMPLETED"
    OCR_FAILED = "OCR_FAILED"


def canonical_doc_path(raw_path: str | None) -> str:
    if not raw_path:
        return ""
    return os.path.normcase(os.path.normpath(os.path.abspath(str(raw_path))))


def classify_unextracted_pdf(path: str | None) -> tuple[DocExtractionStatus, str]:
    """
    Distinguishes a valid image/scanned PDF (`OCR_REQUIRED`) from a corrupt or missing PDF (`PARSE_ERROR`)
    so scanned documents are NEVER discarded as parse failures before Reader/OCR/Vision runs.
    """
    raw = str(path or "").strip()
    if not raw or not os.path.exists(raw):
        return DocExtractionStatus.PARSE_ERROR, "file_not_found"
    if not raw.lower().endswith(".pdf"):
        return DocExtractionStatus.PARSE_ERROR, "unsupported_non_pdf_empty"
    try:
        import fitz

        with fitz.open(raw) as doc:
            if len(doc) <= 0:
                return DocExtractionStatus.PARSE_ERROR, "empty_pdf_zero_pages"
            has_visual_content = False
            for idx in range(min(len(doc), 5)):
                pg = doc[idx]
                if pg.get_images(full=True) or pg.get_drawings():
                    has_visual_content = True
                    break
            if has_visual_content:
                return DocExtractionStatus.OCR_REQUIRED, "scanned_pdf_no_text_layer"
            # Readable PDF page structure without embedded text layer -> still allow Reader/OCR fallback
            return DocExtractionStatus.OCR_REQUIRED, "no_text_layer_ocr_required"
    except Exception as exc:
        return DocExtractionStatus.PARSE_ERROR, f"parse_error:{type(exc).__name__}"


def resolve_scoped_retrieval_pool(
    pdf_paths: Iterable[str | None],
    *,
    global_fts: Any,
    global_bm25: Any,
    global_pool: list[dict[str, Any]],
    loader: Any | None = None,
    include_figures: bool = True,
) -> dict[str, Any]:
    """
    Enforces strict per-document scope isolation across all retrieval modes:
      - If NO `pdf_paths` are provided -> uses global corpus (`GLOBAL_CORPUS`).
      - If `pdf_paths` ARE provided -> NEVER falls back to `global_pool` / `global_fts` / `global_bm25`!
        Every selected PDF is classified individually as `TEXT_EXTRACTED`, `OCR_REQUIRED`, or `PARSE_ERROR`.
        * Text-extracted PDFs build a strictly scoped lexical index.
        * Scanned PDFs (`OCR_REQUIRED`) are queued in `ocr_required_pdfs` (NOT `failed_pdfs`) for Reader/OCR.
        * Corrupt/missing PDFs (`PARSE_ERROR`) are recorded in `failed_pdfs` without aborting valid siblings.
    """
    from agents.agent1_retrieval.tools.bm25 import SimpleBM25
    from agents.agent1_retrieval.tools.fts5_search import SQLiteFTS5Searcher
    from core.tools import load_or_parse_selected_pdf

    selected = [str(p).strip() for p in dict.fromkeys(p for p in (pdf_paths or ()) if isinstance(p, str) and p.strip())]
    if not selected:
        return {
            "is_pdf_scoped": False,
            "scope_violation_blocked": False,
            "retrieval_status": "GLOBAL_CORPUS",
            "active_fts": global_fts,
            "active_bm25": global_bm25,
            "active_pool": list(global_pool or []),
            "pdf_chunks": [],
            "doc_statuses": [],
            "ocr_required_pdfs": [],
            "failed_pdfs": [],
            "partial_failure": False,
        }

    effective_loader = loader or load_or_parse_selected_pdf
    pdf_chunks: list[dict[str, Any]] = []
    doc_statuses: list[dict[str, Any]] = []
    ocr_required_pdfs: list[dict[str, Any]] = []
    failed_pdfs: list[dict[str, Any]] = []
    extracted_paths: list[str] = []

    for p in selected:
        raise_if_task_cancelled("scoped_retrieval_pdf_parse")
        c_path = canonical_doc_path(p)
        chunks: list[dict[str, Any]] = []
        load_err = ""
        try:
            loaded = effective_loader(p)
            if isinstance(loaded, list):
                chunks = [c for c in loaded if isinstance(c, dict)]
        except TaskCancelledError:
            raise
        except Exception as exc:
            load_err = f"loader_error:{type(exc).__name__}"
            logger.warning("[ScopedRetrieval] Loader failed for '%s': %s", p, exc)

        if chunks:
            pdf_chunks.extend(chunks)
            extracted_paths.append(p)
            is_pure_ocr = all(str(c.get("unit_type") or "").lower() == "ocr_scan" for c in chunks)
            doc_status = DocExtractionStatus.OCR_COMPLETED if is_pure_ocr else DocExtractionStatus.TEXT_EXTRACTED
            doc_statuses.append({
                "path": p,
                "canonical_path": c_path,
                "status": doc_status.value,
                "chunk_count": len(chunks),
                "reason": "tier1_ocr_extracted" if is_pure_ocr else "ok",
            })
        else:
            if load_err:
                status, reason = DocExtractionStatus.PARSE_ERROR, load_err
            else:
                status, reason = classify_unextracted_pdf(p)
            entry = {
                "path": p,
                "canonical_path": c_path,
                "status": status.value,
                "chunk_count": 0,
                "reason": reason,
            }
            doc_statuses.append(entry)
            if status == DocExtractionStatus.OCR_REQUIRED:
                ocr_required_pdfs.append(entry)
            else:
                failed_pdfs.append({"path": p, "canonical_path": c_path, "error": reason, "status": status.value})

    if include_figures:
        raise_if_task_cancelled("scoped_retrieval_figure_chunks")
        already_ocr_pages: dict[str, set[int]] = {}
        for ch in pdf_chunks:
            if not isinstance(ch, dict):
                continue
            if str(ch.get("unit_type") or "").lower() == "ocr_scan" or str(ch.get("extraction_method") or "").startswith("ocr_"):
                ch_src = canonical_doc_path(ch.get("source_path"))
                ch_pno = ch.get("page_no") or ch.get("page")
                if ch_src and isinstance(ch_pno, int) and ch_pno >= 1:
                    already_ocr_pages.setdefault(ch_src, set()).add(ch_pno)
        figure_chunks = extract_searchable_figure_chunks(selected, already_ocr_pages=already_ocr_pages)
        if figure_chunks:
            existing_cids = {c.get("id") for c in pdf_chunks if isinstance(c, dict)}
            added_figs = [fc for fc in figure_chunks if fc.get("id") not in existing_cids]
            if added_figs:
                pdf_chunks.extend(added_figs)
                # Promote any `OCR_REQUIRED` doc that yielded OCR/figure chunks directly
                fig_paths = {canonical_doc_path(fc.get("source_path")) for fc in added_figs if fc.get("source_path")}
                if fig_paths:
                    still_ocr: list[dict[str, Any]] = []
                    for ds in doc_statuses:
                        if ds["status"] == DocExtractionStatus.OCR_REQUIRED.value and ds["canonical_path"] in fig_paths:
                            ds["status"] = DocExtractionStatus.OCR_COMPLETED.value
                            ds["reason"] = "figure_or_scan_ocr_indexed"
                            ds["chunk_count"] = sum(
                                1 for fc in added_figs if canonical_doc_path(fc.get("source_path")) == ds["canonical_path"]
                            )
                    for item in ocr_required_pdfs:
                        if item["canonical_path"] not in fig_paths:
                            still_ocr.append(item)
                    ocr_required_pdfs = still_ocr

    if pdf_chunks:
        # Use cached lexical index keyed by loader + per-file chunk identity/count
        sig_parts: list[Any] = [id(effective_loader), len(pdf_chunks), pdf_chunks[0].get("id"), pdf_chunks[-1].get("id")]
        for ds in doc_statuses:
            sig_parts.append((ds["canonical_path"], ds["status"], ds["chunk_count"]))
        cache_key = tuple(sig_parts)
        with _LEXICAL_INDEX_LOCK:
            cached = _LEXICAL_INDEX_CACHE.get(cache_key)
            if cached is not None:
                _LEXICAL_INDEX_CACHE.move_to_end(cache_key)
                active_pool, active_fts, active_bm25 = cached
            else:
                active_fts = None
                active_bm25 = None
                active_pool = pdf_chunks
        if active_fts is None:
            raise_if_task_cancelled("scoped_retrieval_lexical_fit")
            active_fts = SQLiteFTS5Searcher()
            active_bm25 = SimpleBM25()
            active_fts.fit(pdf_chunks)
            active_bm25.fit(pdf_chunks)
            active_pool = pdf_chunks
            with _LEXICAL_INDEX_LOCK:
                _LEXICAL_INDEX_CACHE[cache_key] = (active_pool, active_fts, active_bm25)
                _LEXICAL_INDEX_CACHE.move_to_end(cache_key)
                while len(_LEXICAL_INDEX_CACHE) > 8:
                    _LEXICAL_INDEX_CACHE.popitem(last=False)

        partial_failure = bool(failed_pdfs)
        if partial_failure:
            r_status = "SCOPED_PARTIAL_FAILURE"
        elif ocr_required_pdfs:
            r_status = "SCOPED_PARTIAL_OCR_PENDING"
        else:
            r_status = "SCOPED_OK"
        return {
            "is_pdf_scoped": True,
            "scope_violation_blocked": False,
            "retrieval_status": r_status,
            "active_fts": active_fts,
            "active_bm25": active_bm25,
            "active_pool": active_pool,
            "pdf_chunks": pdf_chunks,
            "doc_statuses": doc_statuses,
            "ocr_required_pdfs": ocr_required_pdfs,
            "failed_pdfs": failed_pdfs,
            "partial_failure": partial_failure,
        }

    # ZERO chunks extracted from selected PDF(s): NEVER fall back to global_pool!
    empty_fts = SQLiteFTS5Searcher()
    empty_bm25 = SimpleBM25()
    r_status = "NO_TEXT_CHUNKS_NEED_READER_FALLBACK" if ocr_required_pdfs else "DOCUMENT_PARSE_FAILED"
    return {
        "is_pdf_scoped": True,
        "scope_violation_blocked": True,
        "retrieval_status": r_status,
        "active_fts": empty_fts,
        "active_bm25": empty_bm25,
        "active_pool": [],
        "pdf_chunks": [],
        "doc_statuses": doc_statuses,
        "ocr_required_pdfs": ocr_required_pdfs,
        "failed_pdfs": failed_pdfs,
        "partial_failure": bool(failed_pdfs and ocr_required_pdfs),
    }


def build_retrieval_scope_metadata(scope: dict[str, Any]) -> dict[str, Any]:
    """Extracts JSON-serializable scope status metadata for `document_schema` and `reasoning_trace`."""
    return {
        "is_pdf_scoped": bool(scope.get("is_pdf_scoped")),
        "scope_violation_blocked": bool(scope.get("scope_violation_blocked")),
        "retrieval_status": str(scope.get("retrieval_status") or "GLOBAL_CORPUS"),
        "doc_statuses": list(scope.get("doc_statuses") or []),
        "ocr_required_pdfs": list(scope.get("ocr_required_pdfs") or []),
        "failed_pdfs": list(scope.get("failed_pdfs") or []),
        "partial_failure": bool(scope.get("partial_failure")),
    }


def merge_retrieval_scope_into_schema(state: dict[str, Any], scope: dict[str, Any]) -> dict[str, Any]:
    """Merges `retrieval_scope` metadata into `state["document_schema"]` without clobbering existing fields."""
    existing = dict(state.get("document_schema") or {}) if isinstance(state.get("document_schema"), dict) else {}
    existing["retrieval_scope"] = build_retrieval_scope_metadata(scope)
    return existing


def _select_dense_candidate_pool(
    sparse_docs: list[dict[str, Any]],
    active_pool: list[dict[str, Any]],
    limit: int = MAX_REMOTE_DENSE_POOL,
) -> list[dict[str, Any]]:
    """
    Bounds remote GPU embedding pool size on large PDFs (e.g. 70+ page surveys with 350+ chunks)
    while preserving 100% of sparse lexical hits, structural units (equations/tables/figures),
    and page-diverse coverage across the document.
    """
    if len(active_pool) <= limit:
        return active_pool
    selected: list[dict[str, Any]] = []
    seen_keys: set[Any] = set()

    def _add(chunk: dict[str, Any]) -> None:
        key = chunk.get("id") or chunk.get("chunk_id") or id(chunk)
        if key not in seen_keys:
            seen_keys.add(key)
            selected.append(chunk)

    for doc in sparse_docs:
        _add(doc)
        if len(selected) >= limit:
            return selected[:limit]

    # Prioritize tables first, then figures/OCR, then equations, capping structural slots at half the budget
    # so equation-dense papers still retain broad distinct-page prose coverage.
    structural_budget = max(len(selected), min(limit, len(selected) + max(8, limit // 2)))
    for priority_types in ({"table"}, {"figure", "ocr_scan"}, {"equation"}):
        for doc in active_pool:
            if len(selected) >= structural_budget:
                break
            if str(doc.get("unit_type") or "text").lower() in priority_types:
                _add(doc)
                if len(selected) >= limit:
                    return selected[:limit]

    for doc in prefer_distinct_pages(active_pool):
        _add(doc)
        if len(selected) >= limit:
            break
    return selected[:limit]

_TABLE_QUERY_RE = re.compile(
    r"\b(?:table|tab\.?|bảng|bang|so sánh|so sanh|compare|comparison|metric|score|accuracy|f1|bleu|rouge|ndcg|mrr|recall|"
    r"kết quả|ket qua|results|số liệu|so lieu|bao nhiêu|bao nhieu|tỷ lệ|ty le|phần trăm|phan tram|"
    r"%|giá trị|gia tri|value|row|column|hàng|hang|cột|cot|validation|test\s+set|tập\s+test|tập\s+kiểm\s+tra)\b",
    re.IGNORECASE,
)
_EQUATION_QUERY_RE = re.compile(
    r"(?:\b(?:equation|eq\.?|formula|phương\s+trình|phuong\s+trinh|công\s+thức|cong\s+thuc|biểu\s+thức|bieu\s+thuc|"
    r"fraction|phân\s+số|phan\s+so|domain|miền\s+xác\s+định|điều\s+kiện\s+xác\s+định|derivative|đạo\s+hàm|stepsize)\b"
    r"|[=≈≤≥≠←→∑∏∫√αβγθλμπσΩΔ]|\\frac|\^[0-9a-zA-Z{])",
    re.IGNORECASE,
)
_EQUATION_NUM_REF_RE = re.compile(
    r"(?:(?:equation|eq\.?|phương\s+trình|phuong\s+trinh|công\s+thức|cong\s+thuc)\s*\(?(\d+(?:\.\d+)*[a-z]?)\)?|\((\d+(?:\.\d+)*[a-z]?)\))",
    re.IGNORECASE,
)
_TABLE_NUM_REF_RE = re.compile(r"\b(?:table|tab\.?|bảng|bang)\s*([A-Z]?\d+(?:[.-]\d+)*)\b", re.IGNORECASE)
_TABLE_CHAIN_RE = re.compile(
    r"\b(?:tables?|tab\.?|bảng|bang)\s*([A-Z]?\d+(?:[.-]\d+)*)(?:\s*(?:,|/|&|\band\b|\bvà\b|\bva\b)\s*(?:tables?|tab\.?|bảng|bang)?\s*([A-Z]?\d+(?:[.-]\d+)*))+",
    re.IGNORECASE,
)
_THEOREM_NUM_REF_RE = re.compile(
    r"\b(theorem|thm\.?|định\s+lý|dinh\s+ly|proposition|prop\.?|mệnh\s+đề|lemma|bổ\s+đề|corollary|hệ\s+quả|algorithm|alg\.?|thuật\s+toán)\s*([A-Z]?\d+(?:\.\d+)?)\b",
    re.IGNORECASE,
)
_FIGURE_NUM_REF_RE = re.compile(r"\b(?:figure|fig\.?|hình|hinh|biểu\s+đồ|bieu\s+do)\s*([A-Z]?\d+(?:[.-]\d+)*)\b", re.IGNORECASE)
_MATH_VAR_TOKEN_RE = re.compile(r"(?:[A-Za-z][ππαβγθλσ]|[αβγθλμπσΩΔ]|[A-Za-z]_[A-Za-z0-9{]+|[A-Za-z]\^[A-Za-z0-9{]+)")


def extract_structural_search_subqueries(query: str) -> list[str]:
    """
    Produces targeted structural lookup queries for equation numbers (`Eq. (1)`),
    math variable symbols (`Qπ`, `α`, `d_k`), table IDs (`Table 2`), or figure IDs (`Figure 3`).
    """
    clean_q = (query or "").strip()
    if not clean_q:
        return []
    out: list[str] = []
    eq_nums = [m.group(1) or m.group(2) for m in _EQUATION_NUM_REF_RE.finditer(clean_q) if (m.group(1) or m.group(2))]
    math_vars = list(dict.fromkeys(_MATH_VAR_TOKEN_RE.findall(clean_q)))
    if eq_nums or math_vars:
        parts = [*(f"({n})" for n in eq_nums[:2]), *math_vars[:4]]
        if parts:
            out.append(" ".join(parts))
    tbl_nums = [m.group(1) for m in _TABLE_NUM_REF_RE.finditer(clean_q)]
    if tbl_nums:
        out.append(" ".join(f"Table {n} Bảng {n}" for n in tbl_nums[:2]))
    fig_nums = [m.group(1) for m in _FIGURE_NUM_REF_RE.finditer(clean_q)]
    if fig_nums:
        out.append(" ".join(f"Figure {n} Hình {n}" for n in fig_nums[:2]))
    return list(dict.fromkeys(q.strip() for q in out if q.strip()))[:2]


def is_cross_lingual(query: str, corpus_docs: Iterable[dict[str, Any]]) -> bool:
    """Returns True when query language (VI vs EN) differs from the sampled document pool."""
    q_vi = is_vietnamese_text(query)
    sample = list(corpus_docs)[:8]
    if not sample:
        return False
    doc_vi = detect_corpus_language(sample, default="en") == "vi"
    return q_vi != doc_vi


def build_cross_lingual_subqueries(
    query: str,
    corpus_docs: list[dict[str, Any]],
    *,
    llm_translator: Any | None = None,
) -> list[str]:
    """
    Produces 1-2 bridged cross-lingual sub-queries when query and document languages differ
    (covering all 4 VI/EN combinations plus unaccented Vietnamese) and structural equation/table hints.
    Always runs deterministic bilingual phrase mapping first (offline, <1ms); optionally adds
    one concise LLM translation when an online translator callable is supplied.
    """
    clean_q = (query or "").strip()
    if not clean_q:
        return []
    cross = is_cross_lingual(clean_q, corpus_docs)
    base_tokens = set(re.findall(r"[a-zA-ZÀ-ỹ0-9_.-]+", clean_q.lower()))
    expanded = expand_bilingual_tokens(clean_q, base_tokens)
    novel = [tok for tok in sorted(expanded - base_tokens) if len(tok) >= 2]

    extra: list[str] = []
    if novel and (cross or not corpus_docs):
        # Preserve proper nouns, math symbols, and numbers from original query alongside translated terms
        anchors = re.findall(r"\b(?:[A-Z][A-Za-z0-9_-]{1,}|\d+(?:[.,]\d+)?%?)\b", clean_q)
        math_vars = _MATH_VAR_TOKEN_RE.findall(clean_q)
        bridged = " ".join(dict.fromkeys([*anchors[:4], *math_vars[:3], *novel[:14]]))
        if bridged.strip() and bridged.strip().lower() != clean_q.lower():
            extra.append(bridged.strip())

    # Include direct structural sub-queries for equation numbers, math variables, or table/figure IDs
    for struct_q in extract_structural_search_subqueries(clean_q):
        if struct_q.lower() != clean_q.lower() and struct_q not in extra:
            extra.append(struct_q)

    if cross and llm_translator is not None:
        try:
            translated = str(llm_translator(clean_q) or "").strip()
            if translated and translated.lower() != clean_q.lower() and translated not in extra:
                extra.insert(0, translated[:300])
        except Exception as exc:
            logger.debug("[SemanticPipeline] Optional query translation skipped: %s", exc)

    return extra[:3]


def prefer_distinct_pages(chunks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Keep the first hit per (doc_id, page_no) ahead of lower-ranked passages from the same page."""
    seen_pages: set[tuple[Any, Any]] = set()
    first_hits: list[dict[str, Any]] = []
    remaining: list[dict[str, Any]] = []
    for chunk in chunks:
        document = chunk.get("doc_id")
        page = chunk.get("page_no") or chunk.get("page")
        if document and page:
            key = (document, page)
            if key in seen_pages:
                remaining.append(chunk)
                continue
            seen_pages.add(key)
        first_hits.append(chunk)
    return first_hits + remaining


_NUMERIC_UNIT_RE = re.compile(
    r"(?:%|\b(?:ms/tok|j/tok|gpu-hours|s\^-1|mg/l|km/h|tok/s|tokens/s|ms|msec|gb|mb|kb|hz|mhz|ghz|km|mm|kg|kwh|qps|tps|minutes?|seconds?|hours?|days?|liters?|lít)\b)",
    re.IGNORECASE,
)
_NUMERIC_METRIC_RE = re.compile(
    r"\b(?:p99|p95|p90|p50|auroc|auc|f1|bleu|rouge|ndcg(?:@\d+)?|mrr(?:@\d+)?|rmse|mae|mse|wer|cer|"
    r"vram|latency|độ\s+trễ|accuracy|độ\s+chính\s+xác|precision|recall|throughput|uptime|"
    r"sensitivity|specificity|selectivity|hallucination|sparsity|clearance|tolerance|turnover)\b",
    re.IGNORECASE,
)
_NUMERIC_INTENT_RE = re.compile(
    r"\b(?:bao\s+nhiêu|tỷ\s+lệ|phần\s+trăm|số\s+liệu|giá\s+trị|how\s+many|how\s+much|"
    r"percentage|rate|ratio|score|value|values|cost|reduction|change|increase|decrease|time|hours|years)\b",
    re.IGNORECASE,
)
_STRUCTURAL_NUMBER_PREFIX_RE = re.compile(
    r"(?:table|tab\.?|bảng|bang|figure|fig\.?|hình|hinh|equation|eq\.?|phương\s+trình|"
    r"theorem|thm\.?|định\s+lý|proposition|lemma|algorithm|section|page|trang|stage|category)\s*\(?$",
    re.IGNORECASE,
)
_QUERY_NUMERIC_VALUE_RE = re.compile(
    r"(?:\b\d{4}-\d{4}\b|\b[a-zA-Z_][a-zA-Z0-9_]*=\d+(?:[.,]\d+)?\b|\b\d+(?:\.\d+)?e[+-]?\d+\b|\b\d+(?:[.,]\d+)?%|\b\d+[.,]\d+\b|\b(?:19|20)\d{2}\b)",
    re.IGNORECASE,
)
_MATH_RESCUE_QUERY_RE = re.compile(
    r"(?:\b(?:equation|eq\.?|formula|formulas|latex|softmax|loss\s+function|objective\s+function|"
    r"theorem\s*[A-Z]?\d+|proposition\s*[A-Z]?\d+|lemma\s*[A-Z]?\d+|io-?complexity)\b|"
    r"công\s+thức|phương\s+trình|biểu\s+thức|hàm\s+mất\s+mát|định\s+lý\s*[A-Z]?\d+|độ\s+phức\s+tạp|p\s*\(\s*y\s*\|\s*x\s*\))",
    re.IGNORECASE,
)
_LIST_RESCUE_QUERY_RE = re.compile(
    r"(?:\b(?:which|what)\s+(?:methods|approaches|attempts|techniques|limitations|factors)\b|"
    r"những\s+(?:phương\s+pháp|cách|thử\s+nghiệm|hạn\s+chế|yếu\s+tố)\s+nào|liệt\s+kê|unsuccessful\s+attempts)",
    re.IGNORECASE,
)


def _entity_matches_text(entity: str, text_l: str) -> bool:
    """Case-insensitive entity check tolerating hyphen/underscore/space filename or identifier variants."""
    ent = str(entity or "").strip().lower()
    if not ent or not text_l:
        return False
    if ent in text_l:
        return True
    if "-" in ent and (ent.replace("-", "_") in text_l or ent.replace("-", " ") in text_l):
        return True
    if "_" in ent and (ent.replace("_", "-") in text_l or ent.replace("_", " ") in text_l):
        return True
    return False


def extract_query_numeric_requirements(query: str) -> dict[str, Any]:
    """
    Deterministically extracts target numeric values, physical/metric units, and quantitative
    metric keywords from `query`, ignoring structural numbering like 'Table 2' or 'Page 4'.
    """
    clean_q = str(query or "").strip()
    if not clean_q:
        return {"numbers": [], "units": [], "metrics": [], "expects_numeric": False}

    numbers: list[str] = []
    for m in _QUERY_NUMERIC_VALUE_RE.finditer(clean_q):
        prefix = clean_q[max(0, m.start() - 24): m.start()]
        if _STRUCTURAL_NUMBER_PREFIX_RE.search(prefix):
            continue
        val = m.group(0).strip()
        if val and val.lower() not in {x.lower() for x in numbers}:
            numbers.append(val)

    units: list[str] = []
    for m in _NUMERIC_UNIT_RE.finditer(clean_q):
        u = m.group(0).strip().lower()
        if u and u not in units:
            units.append(u)

    metrics: list[str] = []
    for m in _NUMERIC_METRIC_RE.finditer(clean_q):
        mt = " ".join(m.group(0).split()).lower()
        if mt and mt not in metrics:
            metrics.append(mt)

    expects_numeric = bool(numbers or units or metrics or _NUMERIC_INTENT_RE.search(clean_q))
    return {
        "numbers": numbers[:8],
        "units": units[:8],
        "metrics": metrics[:8],
        "expects_numeric": expects_numeric,
    }


def _numeric_target_in_text(target: str, text_l: str) -> bool:
    t = str(target or "").strip().lower()
    if not t or not text_l:
        return False
    if t == "%":
        return "%" in text_l
    if t in text_l:
        return True
    if t.endswith("%") and t[:-1] in text_l:
        return True
    if "=" in t:
        lhs, rhs = [p.strip() for p in t.split("=", 1)]
        if lhs and rhs and re.search(rf"\b{re.escape(lhs)}\s*=\s*{re.escape(rhs)}\b", text_l):
            return True
    if re.fullmatch(r"[a-z0-9_]+", t):
        return bool(re.search(rf"\b{re.escape(t)}\b", text_l))
    return False


def _doc_matches_pdf_path(doc: dict[str, Any], pdf_path: str) -> bool:
    target_cpath = canonical_doc_path(pdf_path)
    doc_src = str(doc.get("source_path") or "").strip()
    if doc_src and canonical_doc_path(doc_src) == target_cpath:
        return True
    target_base = os.path.basename(pdf_path).lower()
    target_stem = os.path.splitext(target_base)[0]
    target_stem_clean = re.sub(r"^[0-9a-f]{8}_", "", target_stem, flags=re.IGNORECASE)
    doc_id = str(doc.get("doc_id") or "").strip().lower()
    if doc_id and (
        doc_id == target_base
        or doc_id == target_stem
        or doc_id == target_stem_clean
        or os.path.splitext(doc_id)[0] == target_stem_clean
    ):
        return True
    return False


def evaluate_retrieval_coverage(
    query: str,
    docs: list[dict[str, Any]],
    *,
    required_entities: list[str] | None = None,
    pdf_paths: list[str] | None = None,
) -> dict[str, Any]:
    """
    Standardized Entity, Numeric/Metric, Document, and Page Coverage evaluator shared across
    all 6 retrieval modes (`cpu_min`, `cpu_max`, `gemini`, `gpu_finetune`, `gpu_max`, `hybrid`).
    """
    valid_docs = [d for d in (docs or []) if isinstance(d, dict)]
    combined_l = "\n".join(str(d.get("text") or d.get("content") or "") for d in valid_docs).lower()

    clean_ents = list(dict.fromkeys(
        str(e).strip() for e in (required_entities or []) if isinstance(e, str) and len(str(e).strip()) >= 2
    ))
    covered_entities = [e for e in clean_ents if _entity_matches_text(e, combined_l)]
    missing_entities = [e for e in clean_ents if e not in covered_entities]
    entity_cov = round(len(covered_entities) / float(len(clean_ents)), 4) if clean_ents else (1.0 if valid_docs else 0.0)

    num_reqs = extract_query_numeric_requirements(query)
    num_targets = list(dict.fromkeys([*num_reqs["numbers"], *num_reqs["units"], *num_reqs["metrics"]]))
    covered_numerics = [t for t in num_targets if _numeric_target_in_text(t, combined_l)]
    missing_numerics = [t for t in num_targets if t not in covered_numerics]
    has_numeric_evidence = bool(re.search(r"\b\d+(?:[.,]\d+)?%?\b", combined_l))
    if num_targets:
        numeric_cov = round(len(covered_numerics) / float(len(num_targets)), 4)
    elif num_reqs["expects_numeric"]:
        numeric_cov = 1.0 if has_numeric_evidence else 0.0
    else:
        numeric_cov = 1.0 if valid_docs else 0.0

    valid_pdfs = [str(p).strip() for p in dict.fromkeys(pdf_paths or ()) if isinstance(p, str) and p.strip()]
    if valid_pdfs:
        covered_pdfs = sum(1 for p in valid_pdfs if any(_doc_matches_pdf_path(d, p) for d in valid_docs))
        doc_cov = round(covered_pdfs / float(len(valid_pdfs)), 4)
    else:
        doc_cov = 1.0 if valid_docs else 0.0

    distinct_pages = len({
        (str(d.get("doc_id") or d.get("source_path") or ""), int(d.get("page_no") or d.get("page") or 0))
        for d in valid_docs
        if d.get("doc_id") or d.get("source_path") or d.get("page_no") or d.get("page")
    })

    active_dims: list[float] = []
    if clean_ents:
        active_dims.append(entity_cov)
    if num_targets or num_reqs["expects_numeric"]:
        active_dims.append(numeric_cov)
    if valid_pdfs:
        active_dims.append(doc_cov)
    coverage_score = round(sum(active_dims) / float(len(active_dims)), 4) if active_dims else (1.0 if valid_docs else 0.0)

    return {
        "entity_coverage": entity_cov,
        "covered_entities": covered_entities,
        "missing_entities": missing_entities,
        "numeric_coverage": numeric_cov,
        "covered_numerics": covered_numerics,
        "missing_numerics": missing_numerics,
        "expects_numeric": bool(num_reqs["expects_numeric"]),
        "has_numeric_evidence": has_numeric_evidence,
        "doc_coverage": doc_cov,
        "distinct_pages": distinct_pages,
        "coverage_score": coverage_score,
    }


def boost_entities_tables_and_equations(
    query: str,
    candidates: list[dict[str, Any]],
    required_entities: list[str],
    top_k: int,
) -> list[dict[str, Any]]:
    """
    Applies entity coverage, numeric/unit/metric coverage, intact-table, equation-number/variable-symbol,
    and figure/OCR structural priority boosts while preserving RRF rank ordering and promoting
    multi-entity coverage diversity within `top_k`.
    """
    if not candidates:
        return []
    clean_q = query or ""
    wants_table = bool(_TABLE_QUERY_RE.search(clean_q))
    wants_eq = bool(_EQUATION_QUERY_RE.search(clean_q))
    eq_nums = {
        (m.group(1) or m.group(2)).strip()
        for m in _EQUATION_NUM_REF_RE.finditer(clean_q)
        if (m.group(1) or m.group(2))
    }
    tbl_nums = {m.group(1).strip().lower() for m in _TABLE_NUM_REF_RE.finditer(clean_q)}
    fig_nums = {m.group(1).strip().lower() for m in _FIGURE_NUM_REF_RE.finditer(clean_q)}
    math_vars = [v.lower() for v in _MATH_VAR_TOKEN_RE.findall(clean_q)]
    num_reqs = extract_query_numeric_requirements(clean_q)
    num_values = num_reqs["numbers"]
    num_units_metrics = list(dict.fromkeys([*num_reqs["units"], *num_reqs["metrics"]]))

    if (
        not required_entities
        and not wants_table
        and not wants_eq
        and not tbl_nums
        and not fig_nums
        and not num_values
        and not num_units_metrics
    ):
        return candidates[:top_k]

    def _score(idx_doc: tuple[int, dict[str, Any]]) -> float:
        rank_idx, doc = idx_doc
        txt = str(doc.get("text") or doc.get("content") or "")
        txt_l = txt.lower()
        u_type = str(doc.get("unit_type") or "text").lower()
        ent_hits = sum(1 for e in required_entities if e and _entity_matches_text(e, txt_l))
        num_val_hits = sum(1 for nv in num_values if _numeric_target_in_text(nv, txt_l))
        num_um_hits = sum(1 for um in num_units_metrics if _numeric_target_in_text(um, txt_l))
        bonus = 0.0

        bonus += 0.30 * min(num_val_hits, 3)
        bonus += 0.15 * min(num_um_hits, 3)
        if num_reqs["expects_numeric"] and u_type != "figure" and re.search(r"\b\d+(?:[.,]\d+)?%?\b", txt_l):
            bonus += 0.08

        if wants_table and u_type == "table":
            bonus += 0.25
        if tbl_nums and u_type == "table":
            caption_l = str((doc.get("table_metadata") or {}).get("caption") or txt[:120]).lower()
            if any(f"table {n}" in caption_l or f"bảng {n}" in caption_l or f"tab. {n}" in caption_l for n in tbl_nums):
                bonus += 0.55

        if wants_eq and u_type == "equation":
            bonus += 0.30
        if u_type == "equation" and (eq_nums or math_vars):
            eq_meta = doc.get("equation_metadata") or {}
            eq_num = str(doc.get("equation_number") or eq_meta.get("equation_number") or "").strip("() ")
            if eq_num and eq_num in eq_nums:
                bonus += 0.65
            var_hits = sum(1 for v in math_vars if v in txt_l)
            bonus += 0.20 * min(var_hits, 3)

        if fig_nums and u_type in {"figure", "chart", "diagram", "ocr_scan"}:
            if any(
                f"figure {n}" in txt_l
                or f"fig. {n}" in txt_l
                or f"hình {n}" in txt_l
                or f"biểu đồ {n}" in txt_l
                for n in fig_nums
            ):
                bonus += 0.50
        elif u_type == "chart" and re.search(
            r"\b(?:chart|plot|bar|line|graph|figure|fig\.?|biểu\s+đồ|đồ\s+thị|cột)\b",
            clean_q,
            re.IGNORECASE,
        ):
            bonus += 0.30

        return (1.0 / (rank_idx + 1)) + 0.35 * ent_hits + bonus

    ranked = sorted(enumerate(candidates), key=_score, reverse=True)
    ordered = [doc for _, doc in ranked]
    selected = ordered[:top_k]
    overflow = ordered[top_k:]

    # Coverage-aware diversity promotion: when >=2 required entities exist and top_k misses an entity
    # that IS present in overflow, swap it into the lowest-ranked redundant slot (never touching rank 0).
    clean_ents = [str(e).strip() for e in (required_entities or []) if isinstance(e, str) and len(str(e).strip()) >= 2]
    if overflow and len(clean_ents) >= 2 and len(selected) >= 2:
        def _doc_ents(d: dict[str, Any]) -> set[str]:
            tl = str(d.get("text") or d.get("content") or "").lower()
            return {e for e in clean_ents if _entity_matches_text(e, tl)}

        covered = set().union(*(_doc_ents(d) for d in selected)) if selected else set()
        uncovered = [e for e in clean_ents if e not in covered]
        for miss_ent in uncovered:
            cand_idx = next(
                (i for i, d in enumerate(overflow) if miss_ent in _doc_ents(d)),
                None,
            )
            if cand_idx is None:
                continue
            # Find the lowest-ranked slot (> 0) whose removal does not drop any unique covered entity
            replace_pos: int | None = None
            for pos in range(len(selected) - 1, 0, -1):
                others_cov = set().union(*(_doc_ents(d) for idx_s, d in enumerate(selected) if idx_s != pos))
                if covered.issubset(others_cov):
                    replace_pos = pos
                    break
            if replace_pos is not None:
                promoted = overflow.pop(cand_idx)
                selected[replace_pos] = promoted
                covered |= _doc_ents(promoted)

    return selected


_EXPLICIT_PAGE_REF_RE = re.compile(
    r"(?:(?<!\w)(?:trang|page|pages|tr\.)\s*)(\d{1,5})"
    r"(?:\s*(?:[-–]|đến|tới|to)\s*(\d{1,5}))?",
    re.IGNORECASE,
)
_EXPLICIT_PAGE_LIST_RE = re.compile(
    r"(?:(?<!\w)(?:trang|page|pages|tr\.)\s*)(\d{1,5})"
    r"((?:\s*(?:,|và|va|and|&)\s*\d{1,5})+)",
    re.IGNORECASE,
)


def extract_explicit_page_targets(query: str) -> set[int]:
    """
    Extracts explicit page numbers requested by the user (e.g., `"trang 12"`, `"page 5"`,
    `"trang 12-13"`, `"pages 4 and 5"`), ignoring huge journal page spans (> 5 pages).
    """
    q = str(query or "").strip()
    if not q:
        return set()
    pages: set[int] = set()
    for m in _EXPLICIT_PAGE_REF_RE.finditer(q):
        try:
            start_p = int(m.group(1))
        except ValueError:
            continue
        if start_p < 1 or start_p > 5000:
            continue
        end_raw = m.group(2)
        if end_raw:
            try:
                end_p = int(end_raw)
            except ValueError:
                end_p = start_p
            if start_p <= end_p <= start_p + 5:
                pages.update(range(start_p, end_p + 1))
            else:
                # Ignore bibliographic page spans like "50-58" unless single explicit page
                continue
        else:
            pages.add(start_p)
    for m_list in _EXPLICIT_PAGE_LIST_RE.finditer(q):
        try:
            p0 = int(m_list.group(1))
            if 1 <= p0 <= 5000:
                pages.add(p0)
        except ValueError:
            pass
        for extra in re.findall(r"\d{1,5}", m_list.group(2) or ""):
            try:
                pe = int(extra)
                if 1 <= pe <= 5000:
                    pages.add(pe)
            except ValueError:
                pass
    return pages


def _has_printed_page_marker(text: str, page_no: int) -> bool:
    """Checks whether the header/footer lines of a chunk carry the standalone printed page number `page_no`."""
    if not text or page_no < 1:
        return False
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if not lines:
        return False
    edge_lines = lines[:2] + lines[-3:]
    # Only accept an actual page marker. A footer such as "Page 2 / 30" marks
    # page 2, and a score, formula or "see page 30" is not a page marker.
    marker = re.compile(
        rf"(?:(?:page|trang|p\.|tr\.)\s*)?{page_no}(?:\s*(?:/|of|trên)\s*\d+)?"
        rf"|{page_no}\s+(?:toán\s+học|tạp\s+chí|số)\b.*",
        re.I,
    )
    for ln in edge_lines:
        if len(ln) <= 75 and marker.fullmatch(ln):
            return True
    return False


def find_explicit_page_chunks(
    active_pool: list[dict[str, Any]],
    target_pages: set[int],
    query: str = "",
    *,
    max_chunks: int = 12,
) -> list[dict[str, Any]]:
    """
    Locates chunks in `active_pool` belonging to explicitly requested page(s) (`trang X` / `page X`),
    including nearby pages (`[p-2, p+4]`) whose printed header/footer carries page `p` (handling cover-page offsets
    in magazines/journals/books). Prioritizes intact page/text/ocr_scan/table chunks over tiny equation snippets.
    """
    if not active_pool or not target_pages:
        return []

    # Strip the `"trang X"` / `"page X"` phrase before extracting content keywords so the page digit
    # doesn't accidentally boost unrelated equations containing the number `X`.
    content_q = _EXPLICIT_PAGE_REF_RE.sub(" ", str(query or "")).lower()
    q_terms = {w for w in re.findall(r"[a-zA-Z0-9À-ỹ]+", content_q) if len(w) >= 2}

    direct_hits: list[tuple[tuple[int, int, int, int], dict[str, Any]]] = []
    printed_hits: list[tuple[tuple[int, int, int, int], dict[str, Any]]] = []

    for idx, ch in enumerate(active_pool):
        if not isinstance(ch, dict):
            continue
        pno = ch.get("page_no") or ch.get("page")
        if type(pno) is not int or pno < 1:
            continue
        txt = str(ch.get("text") or ch.get("content") or "")
        u_type = str(ch.get("unit_type") or "text").lower()
        method = str(ch.get("extraction_method") or "").lower()
        # Full page text / OCR / table units rank ahead of fragmented regex equation snippets
        type_rank = (
            3 if u_type in {"text", "ocr_scan", "table"} and method != "equation_ocr_regex"
            else (2 if u_type == "figure" else 1)
        )
        txt_l = txt.lower()
        lex_hits = sum(1 for t in q_terms if t in txt_l)
        len_rank = min(len(txt), 2000)

        if pno in target_pages:
            direct_hits.append(((type_rank, lex_hits, len_rank, -idx), ch))
        elif any((p - 2) <= pno <= (p + 4) and _has_printed_page_marker(txt, p) for p in target_pages):
            printed_hits.append(((type_rank, lex_hits, len_rank, -idx), ch))

    direct_hits.sort(key=lambda item: item[0], reverse=True)
    printed_hits.sort(key=lambda item: item[0], reverse=True)

    ordered: list[dict[str, Any]] = []
    seen_ids: set[Any] = set()
    # Keep top direct PDF-page chunks AND any detected printed-page-offset chunks together so both
    # PDF page X and printed page X (when cover offset exists) are available to Reader/Vision.
    for bucket in (direct_hits[: max(4, max_chunks // 2)], printed_hits[: max(3, max_chunks // 2)], direct_hits[max(4, max_chunks // 2) :]):
        for _, ch in bucket:
            cid = ch.get("id") or ch.get("chunk_id")
            if cid in seen_ids:
                continue
            seen_ids.add(cid)
            ordered.append(ch)
            if len(ordered) >= max_chunks:
                return ordered
    return ordered


def rescue_structural_anchors(
    active_pool: list[dict[str, Any]],
    queries: Iterable[str],
    current_docs: list[dict[str, Any]],
    seen_ids: set[Any] | None = None,
) -> tuple[list[dict[str, Any]], int]:
    """
    Shared Table + Theorem/Proposition/Lemma/Algorithm anchor rescue across all 6 modes.
    Preserves existing `rrf_score` metadata and assigns rescued anchors a top-tier score
    so multi-branch parallel merges never demote explicitly referenced tables/theorems.
    Returns `(merged_docs, rescued_count)`.
    """
    if not active_pool:
        return list(current_docs), 0
    seen = seen_ids or set()
    targeted_tables = find_referenced_table_chunks(active_pool, queries, seen)
    targeted_theorems = find_referenced_theorem_chunks(active_pool, queries, seen)
    targeted_anchors = [*targeted_tables, *targeted_theorems]
    if not targeted_anchors:
        return list(current_docs), 0

    existing_by_id = {
        d.get("id"): d
        for d in current_docs
        if isinstance(d, dict) and d.get("id") is not None
    }
    top_rrf = max(
        (
            float(d.get("rrf_score") or 0.0)
            for d in current_docs
            if isinstance(d, dict) and isinstance(d.get("rrf_score"), (int, float))
        ),
        default=0.0,
    )
    anchor_floor = round(max(top_rrf + 0.005, 0.025), 5)

    enriched_anchors: list[dict[str, Any]] = []
    target_ids: set[Any] = set()
    for offset, raw_anchor in enumerate(targeted_anchors):
        cid = raw_anchor.get("id")
        if cid in target_ids:
            continue
        target_ids.add(cid)
        prior = existing_by_id.get(cid)
        item = dict(prior) if isinstance(prior, dict) else dict(raw_anchor)
        prev_score = float(item.get("rrf_score") or 0.0) if isinstance(item.get("rrf_score"), (int, float)) else 0.0
        item["rrf_score"] = round(max(prev_score, anchor_floor - offset * 0.0005), 5)
        enriched_anchors.append(item)

    merged = [*enriched_anchors, *(d for d in current_docs if d.get("id") not in target_ids)]
    return merged, len(enriched_anchors)


def rescue_math_equations_and_list_continuations(
    query: str,
    active_pool: list[dict[str, Any]],
    current_docs: list[dict[str, Any]],
    seen_ids: set[Any] | None = None,
    *,
    top_k: int = 8,
    retrieval_scope: Any = None,
) -> tuple[list[dict[str, Any]], int]:
    """
    Shared mathematical equation neighborhood rescue and enumeration next-page continuation rescue:
      - For math/equation/theorem queries: rescues equation chunks on top (doc_key, page_no) pairs
        (and same-document page + 1) that `page_diverse=True` would otherwise suppress behind prose.
      - For multi-item enumeration queries: rescues the top text continuation chunk on `(top_doc_key, page_no + 1)`
        so split lists across page boundaries stay intact without ever leaking across PDFs.
    """
    if not active_pool or not current_docs:
        return list(current_docs), 0

    from core.retrieval_scope import RetrievalScope, canonical_chunk_doc_key

    scope_obj = RetrievalScope.from_state(retrieval_scope)
    if scope_obj is not None and not scope_obj.scope_valid:
        return [], 0

    seen = seen_ids or set()
    fused = list(current_docs)
    rescued_total = 0

    if _MATH_RESCUE_QUERY_RE.search(query or ""):
        top_doc_pages = {
            (canonical_chunk_doc_key(d), d.get("page_no"))
            for d in fused[: max(top_k, 5)]
            if isinstance(d, dict) and d.get("page_no") is not None
        }
        allow_adj = True if scope_obj is None else (not scope_obj.strict_page_scope or scope_obj.allow_adjacent_pages)
        expanded_doc_pages = set(top_doc_pages)
        if allow_adj:
            expanded_doc_pages |= {
                (dkey, p + 1) for dkey, p in top_doc_pages if isinstance(p, int)
            }
        top_doc_keys = {dkey for dkey, _ in top_doc_pages}
        pool_doc_keys = {canonical_chunk_doc_key(c) for c in active_pool if isinstance(c, dict)}
        single_doc_pool = len(pool_doc_keys) <= 1

        q_terms = {w.lower() for w in re.findall(r"[A-Za-z0-9À-ỹ_]{3,}", query or "")}
        eq_cands: list[tuple[float, dict[str, Any]]] = []
        fused_ids = {d.get("id") for d in fused}
        for cand in active_pool:
            if cand.get("unit_type") != "equation" or cand.get("id") in fused_ids or cand.get("id") in seen:
                continue
            if scope_obj is not None and not scope_obj.matches(cand):
                continue
            c_dkey = canonical_chunk_doc_key(cand)
            c_pair = (c_dkey, cand.get("page_no"))
            c_txt_l = str(cand.get("text") or "").lower()
            overlap = sum(1 for t in q_terms if t in c_txt_l)
            on_top = 2.0 if c_pair in top_doc_pages else (1.0 if c_pair in expanded_doc_pages else 0.0)
            same_doc_overlap = overlap >= 2 and (single_doc_pool or c_dkey in top_doc_keys)
            if on_top > 0 or same_doc_overlap:
                eq_cands.append((on_top * 2.0 + overlap, cand))
        if eq_cands:
            eq_cands.sort(key=lambda pair: pair[0], reverse=True)
            rescued = [c for _, c in eq_cands[:3]]
            fused = [*fused[:3], *rescued, *fused[3:]]
            rescued_total += len(rescued)

    if _LIST_RESCUE_QUERY_RE.search(query or "") and fused:
        allow_adj = True if scope_obj is None else (not scope_obj.strict_page_scope or scope_obj.allow_adjacent_pages)
        top_doc_key = canonical_chunk_doc_key(fused[0])
        top_p = fused[0].get("page_no")
        if allow_adj and isinstance(top_p, int) and not top_doc_key.startswith("__unknown_doc__:"):
            fused_ids = {d.get("id") for d in fused}
            next_p_cands = [
                c for c in active_pool
                if canonical_chunk_doc_key(c) == top_doc_key
                and c.get("page_no") == top_p + 1
                and str(c.get("unit_type") or "text").lower() == "text"
                and c.get("id") not in fused_ids
                and c.get("id") not in seen
                and (scope_obj is None or scope_obj.matches(c))
            ]
            if next_p_cands:
                fused = [*fused[:4], next_p_cands[0], *fused[4:]]
                rescued_total += 1

    return fused, rescued_total


def rescue_coverage_gaps(
    query: str,
    current_docs: list[dict[str, Any]],
    active_pool: list[dict[str, Any]],
    active_fts: Any,
    active_bm25: Any,
    *,
    required_entities: list[str] | None = None,
    top_k: int = 8,
    seen_ids: set[Any] | None = None,
    max_added: int = 3,
) -> tuple[list[dict[str, Any]], int]:
    """
    Bounded 1-shot local coverage rescue (zero extra network/Dense/LLM calls):
    Triggered ONLY when `current_docs` misses required entities or numeric/metric targets
    while `active_pool` contains unseen matching chunks.
    """
    if not active_pool:
        return list(current_docs), 0

    cov = evaluate_retrieval_coverage(query, current_docs, required_entities=required_entities)
    missing_ents = list(cov.get("missing_entities") or [])
    missing_nums = list(cov.get("missing_numerics") or [])
    if not missing_ents and not missing_nums:
        return list(current_docs), 0

    existing_ids = {d.get("id") for d in current_docs if isinstance(d, dict) and d.get("id")}
    blocked_ids = set(existing_ids) | set(seen_ids or set())

    gap_queries: list[str] = []
    if missing_ents:
        gap_queries.append(" ".join(missing_ents[:6]))
    if missing_nums:
        gap_queries.append(" ".join([*missing_ents[:3], *missing_nums[:6]]).strip())
    gap_queries = list(dict.fromkeys(q for q in gap_queries if q.strip()))

    candidates: list[dict[str, Any]] = []
    cand_ids: set[Any] = set()

    def _collect(items: Iterable[dict[str, Any]]) -> None:
        for item in items:
            if not isinstance(item, dict):
                continue
            cid = item.get("id") or item.get("chunk_id")
            if cid in blocked_ids or cid in cand_ids:
                continue
            cand_ids.add(cid)
            candidates.append(item)

    for gq in gap_queries[:2]:
        raise_if_task_cancelled("coverage_gap_rescue_search")
        if active_fts is not None:
            _collect(active_fts.search(gq, top_k=max(4, top_k)))
        if active_bm25 is not None:
            _collect(active_bm25.search(gq, top_k=max(4, top_k)))

    # Direct lightweight scan over active_pool catches exact hyphenated/numeric hits missed by index
    for chunk in active_pool:
        if not isinstance(chunk, dict):
            continue
        cid = chunk.get("id") or chunk.get("chunk_id")
        if cid in blocked_ids or cid in cand_ids:
            continue
        txt_l = str(chunk.get("text") or chunk.get("content") or "").lower()
        if any(_entity_matches_text(e, txt_l) for e in missing_ents) or any(
            _numeric_target_in_text(n, txt_l) for n in missing_nums
        ):
            cand_ids.add(cid)
            candidates.append(chunk)

    if not candidates:
        return list(current_docs), 0

    def _gap_hit_score(doc: dict[str, Any]) -> tuple[int, int]:
        txt_l = str(doc.get("text") or doc.get("content") or "").lower()
        e_hits = sum(1 for e in missing_ents if _entity_matches_text(e, txt_l))
        n_hits = sum(1 for n in missing_nums if _numeric_target_in_text(n, txt_l))
        return (e_hits * 2 + n_hits, 1 if str(doc.get("unit_type") or "") in {"table", "equation"} else 0)

    scored = [(doc, _gap_hit_score(doc)) for doc in candidates]
    scored = [(doc, sc) for doc, sc in scored if sc[0] > 0]
    if not scored:
        return list(current_docs), 0
    scored.sort(key=lambda pair: pair[1], reverse=True)
    rescued = [doc for doc, _ in scored[:max_added]]
    merged = [*current_docs, *rescued]
    return merged, len(rescued)


def boost_entities_and_tables(
    query: str,
    candidates: list[dict[str, Any]],
    required_entities: list[str],
    top_k: int,
) -> list[dict[str, Any]]:
    """Backward-compatible wrapper delegating to `boost_entities_tables_and_equations`."""
    return boost_entities_tables_and_equations(query, candidates, required_entities, top_k)


def find_referenced_table_chunks(
    active_pool: list[dict[str, Any]],
    queries: Iterable[str],
    seen_ids: set[Any] | None = None,
    *,
    limit: int = 4,
) -> list[dict[str, Any]]:
    """
    Locates unseen structured table chunks (or table-captioned pages) in `active_pool`
    matching explicit table numbers referenced in queries (e.g. 'Table 2', 'Table 2 and 3', 'Bảng 4').
    Runs on both Round 0 and Reader -> Retrieval handoffs so compact tables aren't buried by verbose prose
    or appendix supplementary tables (`Table S4`).
    """
    if not active_pool:
        return []
    combined_q = " ".join(str(q) for q in queries if isinstance(q, str) and q.strip())
    tbl_nums: list[str] = []
    for m in _TABLE_NUM_REF_RE.finditer(combined_q):
        tbl_nums.append(m.group(1).strip().lower())
    for cm in _TABLE_CHAIN_RE.finditer(combined_q):
        for n_tok in re.findall(r"\b([A-Z]?\d+(?:[.-]\d+)*)\b", cm.group(0), re.IGNORECASE):
            tbl_nums.append(n_tok.strip().lower())
    tbl_nums = list(dict.fromkeys(tbl_nums))
    if not tbl_nums:
        return []

    seen = seen_ids or set()
    scored: list[tuple[float, int, dict[str, Any]]] = []
    cross_ref_re = re.compile(
        r"(?:see|shown\s+in|reported\s+in|presented\s+in|listed\s+in|summarized\s+in|detailed\s+in|"
        r"refer\s+to|xem|trình\s+bày\s+(?:ở|trong|tại)|nêu\s+(?:ở|trong|tại))\s+(?:table|tab\.?|bảng|bang)\s*",
        re.IGNORECASE,
    )

    for idx, chunk in enumerate(active_pool):
        if not isinstance(chunk, dict):
            continue
        cid = chunk.get("id") or chunk.get("chunk_id")
        if cid in seen:
            continue
        txt = str(chunk.get("text") or chunk.get("content") or "")
        if not txt.strip():
            continue
        txt_l = txt.lower()
        u_type = str(chunk.get("unit_type") or "text").lower()
        caption_l = str((chunk.get("table_metadata") or {}).get("caption") or "").lower()

        matched_num = False
        for n in tbl_nums:
            pat = re.compile(rf"\b(?:table|tab\.?|bảng|bang)\s*{re.escape(n)}\b", re.IGNORECASE)
            if pat.search(caption_l) or pat.search(txt_l):
                matched_num = True
                break
        if not matched_num:
            continue

        pipe_lines = sum(1 for ln in txt.splitlines() if ln.count("|") >= 2)
        has_header_caption = any(
            re.search(rf"(?:^|\n)\s*(?:table|tab\.?|bảng|bang)\s*{re.escape(n)}\s*[:.\-–\s]", txt_l, re.IGNORECASE)
            or re.search(rf"\b(?:table|tab\.?|bảng|bang)\s*{re.escape(n)}\s*[:.\-–]", caption_l, re.IGNORECASE)
            for n in tbl_nums
        )
        has_inline_caption = any(
            re.search(rf"\b(?:table|tab\.?|bảng|bang)\s*{re.escape(n)}\s*[:.\-–\n]", txt_l, re.IGNORECASE)
            for n in tbl_nums
        )
        is_pure_cross_ref = bool(cross_ref_re.search(txt_l)) and u_type != "table" and pipe_lines < 2 and not has_header_caption and not has_inline_caption
        if is_pure_cross_ref:
            continue

        score = 0.0
        if u_type == "table":
            score += 3.0
        if pipe_lines >= 2:
            score += 2.0
        if has_header_caption:
            score += 3.0
        elif has_inline_caption:
            score += 1.5
        if re.search(r"\d+(?:[.,]\d+)?", txt):
            score += 0.5
        # Prefer main-body tables over distant appendix pages when scores are close
        page_no = int(chunk.get("page_no") or chunk.get("page") or 99)
        score += 0.4 / (1.0 + 0.05 * max(page_no, 1))
        # Prefer table chunks that also contain the focused query's entity/column tokens (e.g. 'p99', 'hybrid-x')
        focus_tokens = [
            tok for tok in re.findall(r"[a-zA-ZÀ-ỹ0-9_-]{3,}", combined_q.lower())
            if tok not in {"table", "tables", "bảng", "bang", "tab"}
        ]
        if focus_tokens:
            score += 0.75 * sum(1 for tok in dict.fromkeys(focus_tokens) if tok in txt_l)
        if score > 0:
            scored.append((score, -idx, chunk))

    scored.sort(key=lambda item: (item[0], item[1]), reverse=True)
    return [chunk for _, _, chunk in scored[:limit]]


def find_referenced_theorem_chunks(
    active_pool: list[dict[str, Any]],
    queries: Iterable[str],
    seen_ids: set[Any] | None = None,
    *,
    limit: int = 3,
) -> list[dict[str, Any]]:
    """
    Locates chunks containing the formal definition/statement of an explicitly referenced
    Theorem / Proposition / Lemma / Corollary / Algorithm (e.g. 'Theorem 2', 'Định lý 2',
    'Algorithm 1'), prioritizing formal statement headers (e.g. `Theorem 2. ...`) over
    appendix parenthetical cross-references (`similar to the forward pass (Theorem 2)`).
    """
    if not active_pool:
        return []
    combined_q = " ".join(str(q) for q in queries if isinstance(q, str) and q.strip())
    refs: list[tuple[str, str]] = []
    for m in _THEOREM_NUM_REF_RE.finditer(combined_q):
        raw_kind = m.group(1).strip().lower()
        num = m.group(2).strip().lower()
        if raw_kind.startswith(("thm", "theorem", "định", "dinh")):
            kind_pat = r"(?:theorem|thm\.?|định\s+lý)"
        elif raw_kind.startswith(("prop", "mệnh")):
            kind_pat = r"(?:proposition|prop\.?|mệnh\s+đề)"
        elif raw_kind.startswith(("lem", "bổ")):
            kind_pat = r"(?:lemma|bổ\s+đề)"
        elif raw_kind.startswith(("cor", "hệ")):
            kind_pat = r"(?:corollary|hệ\s+quả)"
        else:
            kind_pat = r"(?:algorithm|alg\.?|thuật\s+toán)"
        pair = (kind_pat, num)
        if pair not in refs:
            refs.append(pair)
    if not refs:
        return []

    seen = seen_ids or set()
    scored: list[tuple[float, int, dict[str, Any]]] = []
    for idx, chunk in enumerate(active_pool):
        if not isinstance(chunk, dict):
            continue
        cid = chunk.get("id") or chunk.get("chunk_id")
        if cid in seen:
            continue
        txt = str(chunk.get("text") or chunk.get("content") or "")
        if not txt.strip():
            continue
        txt_l = txt.lower()
        u_type = str(chunk.get("unit_type") or "text").lower()
        if u_type == "figure":
            continue

        best_ref_score = -99.0
        for kind_pat, num in refs:
            mention_re = re.compile(rf"\b{kind_pat}\s*{re.escape(num)}\b", re.IGNORECASE)
            if not mention_re.search(txt_l):
                continue
            # Formal statement header: line/sentence start `Theorem 2.` / `Theorem 2 (` / `Theorem 2:`
            formal_re = re.compile(
                rf"(?:^|\n|\.\s+)\s*{kind_pat}\s*{re.escape(num)}\s*(?:[:.\(]|$)",
                re.IGNORECASE,
            )
            xref_re = re.compile(
                rf"(?:\(\s*{kind_pat}\s*{re.escape(num)}\s*\)|"
                rf"\b(?:see|by|from|in|of|per|using|via|to|as\s+in|similar\s+to|proof\s+of)\s+{kind_pat}\s*{re.escape(num)}\b)",
                re.IGNORECASE,
            )
            sc = 0.0
            has_formal = bool(formal_re.search(txt))
            has_xref = bool(xref_re.search(txt_l))
            if has_formal:
                sc += 6.0
            elif has_xref:
                sc += 0.5
            else:
                sc += 2.0
            # Prefer chunks with mathematical notation / complexity symbols
            if re.search(r"[ΘΩΟ∑∏∫≤≥≈]|\\(?:Theta|Omega|mathcal|frac|sum)|O\s*\(|N\^|d\^", txt):
                sc += 1.5
            # Main-body formal statement appears earlier than appendix proof/recap
            page_no = int(chunk.get("page_no") or chunk.get("page") or 99)
            sc += 1.5 / (1.0 + 0.08 * max(page_no, 1))
            if sc > best_ref_score:
                best_ref_score = sc

        if best_ref_score > 0:
            scored.append((best_ref_score, -idx, chunk))

    scored.sort(key=lambda item: (item[0], item[1]), reverse=True)
    return [chunk for _, _, chunk in scored[:limit]]


def _cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na > 0 and nb > 0 else 0.0


def _embed_gemini_batch(
    texts: list[str],
    *,
    api_key: str,
    model: str,
    client: httpx.Client,
    timeout: float = 20.0,
) -> list[list[float]]:
    """Embeds a small batch of texts via Gemini batchEmbedContents API with 429/404 cooldown."""
    global _GEMINI_EMBED_COOLDOWN_UNTIL
    if time.monotonic() < _GEMINI_EMBED_COOLDOWN_UNTIL:
        raise DenseRetrievalError("gemini_embedding_quota_cooldown")
    clean_model = model if model.startswith("models/") else f"models/{model}"
    url = f"https://generativelanguage.googleapis.com/v1beta/{clean_model}:batchEmbedContents"
    requests_payload = [
        {"model": clean_model, "content": {"parts": [{"text": (t or " ")[:2000]}]}}
        for t in texts
    ]
    req_timeout = effective_http_timeout(timeout)
    response = metered_post(
        make_cancellable_post(client),
        url,
        provider="gemini",
        operation="embedding",
        protocol="gemini",
        headers={"x-goog-api-key": api_key},
        json={"requests": requests_payload},
        timeout=req_timeout,
    )
    if response.status_code in {404, 429, 503}:
        _GEMINI_EMBED_COOLDOWN_UNTIL = time.monotonic() + (3600.0 if response.status_code == 404 else 300.0)
    response.raise_for_status()
    data = response.json()
    embeddings = data.get("embeddings") or []
    vectors = [item.get("values") for item in embeddings if isinstance(item, dict) and isinstance(item.get("values"), list)]
    if len(vectors) != len(texts):
        raise DenseRetrievalError("gemini_embedding_count_mismatch")
    return vectors


def enhance_with_dense_and_rerank(
    query: str,
    sparse_docs: list[dict[str, Any]],
    active_pool: list[dict[str, Any]],
    *,
    top_k: int,
    http_client: httpx.Client,
    dense_retriever: RemoteDenseRetriever | None = None,
    enable_kaggle_dense: bool = False,
    enable_gemini_dense: bool = False,
    enable_rerank: bool = False,
    keep_prefix: int = 3,
    page_diverse: bool = True,
    dense_weight: float = DEFAULT_DENSE_WEIGHT,
    dense_rrf_k: int = DEFAULT_DENSE_RRF_K,
    seen_ids: set[Any] | None = None,
    include_backend: bool = True,
    doc_total_chunks_by_sha: dict[str, int] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any], dict[str, Any]]:
    """
    Fuses sparse lexical candidates with dense multilingual retrieval (Kaggle BGE-M3 / Qwen3 primary,
    optional Gemini embedding secondary), applies page diversity, and runs Guarded Cross-Encoder
    reranking when available. Always fails open to sparse_docs on remote unavailability.
    """
    settings = get_run_settings()
    embedding_url = (
        getattr(settings, "REMOTE_EMBEDDING_URL", "") or settings.REMOTE_INFERENCE_URL or ""
    ).strip().rstrip("/")
    rerank_url = (settings.REMOTE_INFERENCE_URL or "").strip().rstrip("/")
    effective_max_cands = resolve_rerank_max_candidates(rerank_url, default_cap=MAX_CANDIDATES)
    rerank_pool_limit = max(top_k, effective_max_cands) if enable_rerank else top_k
    candidate_limit = max(2 * top_k if page_diverse else top_k, rerank_pool_limit)
    fused = list(sparse_docs)
    dense_trace: dict[str, Any] = {"status": "disabled"}
    sparse_hashes: set[str] | None = None
    kaggle_dense_failed = False

    raise_if_task_cancelled("semantic_pre_dense")

    # 1. Primary Dense: Remote Embedding Worker (/api/embed via dedicated REMOTE_EMBEDDING_URL or Gateway)
    if enable_kaggle_dense and active_pool:
        retriever = dense_retriever or _SHARED_DENSE_RETRIEVER
        try:
            if not embedding_url:
                raise DenseRetrievalError("embedding_worker_not_configured")
            dense_pool_cap = max(16, int(os.getenv("MAX_REMOTE_DENSE_POOL", str(MAX_REMOTE_DENSE_POOL))))
            use_persistent_idx = (
                bool(getattr(settings, "PERSISTENT_VECTOR_INDEX_ENABLED", False))
                and bool(active_pool)
                and all(bool(str(c.get("document_sha256") or "").strip()) for c in active_pool[:8] if isinstance(c, dict))
            )
            dense_pool_used = len(active_pool)
            dense_dim_used: int | None = None
            if use_persistent_idx:
                from agents.agent1_retrieval.tools.vector_index import get_persistent_vector_index

                dense_docs, revision, _idx_meta = get_persistent_vector_index().rank_full_document_pool(
                    query,
                    active_pool,
                    top_k=candidate_limit,
                    client=http_client,
                    url=embedding_url,
                    model=settings.EMBEDDING_MODEL,
                    timeout=float(settings.REMOTE_TIMEOUT_SECONDS),
                    retriever=retriever,
                    expected_doc_totals=doc_total_chunks_by_sha,
                )
                dense_dim_used = _idx_meta.get("dimension") if isinstance(_idx_meta, dict) else None
            else:
                bounded_kaggle_pool = _select_dense_candidate_pool(sparse_docs, active_pool, limit=dense_pool_cap)
                dense_pool_used = len(bounded_kaggle_pool)
                dense_docs, revision = retriever.rank(
                    query,
                    bounded_kaggle_pool,
                    top_k=candidate_limit,
                    client=http_client,
                    url=embedding_url,
                    model=settings.EMBEDDING_MODEL,
                    timeout=float(settings.REMOTE_TIMEOUT_SECONDS),
                    batch_size=resolve_embedding_batch_size(embedding_url),
                )
                dense_dim_used = getattr(retriever, "last_dimension", None)
            raise_if_task_cancelled("semantic_post_kaggle_dense")
            sparse_hashes = {
                str(doc.get("context_hash") or doc.get("id") or "")
                for doc in fused
                if isinstance(doc, dict)
            }
            fusion_limit = max(2 * candidate_limit if page_diverse else top_k, rerank_pool_limit)
            fused = reciprocal_rank_fusion(
                [fused, dense_docs] if fused else [dense_docs],
                k=dense_rrf_k,
                top_n=fusion_limit,
                weights=[1.0, dense_weight] if fused else [1.0],
            )
            dense_trace = {
                "status": "used",
                "model": settings.EMBEDDING_MODEL,
                "revision": revision,
                "pool_size": dense_pool_used,
            }
            if use_persistent_idx and isinstance(_idx_meta, dict):
                dense_trace.update({
                    key: _idx_meta[key]
                    for key in ("persistent_index", "embedded_now", "cache_hits")
                    if key in _idx_meta
                })
            if dense_dim_used is not None:
                dense_trace["dimension"] = int(dense_dim_used)
            if include_backend:
                dense_trace["backend"] = "kaggle_bge_m3"
        except DenseRetrievalError as exc:
            kaggle_dense_failed = True
            dense_trace = {"status": "fallback", "reason": str(exc)}
            if include_backend:
                dense_trace["backend"] = "kaggle_bge_m3"
            logger.warning("[SemanticPipeline] Remote dense fallback to sparse (%s): %s", settings.EMBEDDING_MODEL, exc)

    # 2. Secondary Dense: Gemini Embedding API (when Kaggle dense wasn't used & Gemini dense is permitted by policy)
    if dense_trace.get("status") != "used" and enable_gemini_dense and active_pool and settings.GEMINI_API_KEY:
        active_mode = (settings.get_inference_mode() or "").strip().lower()
        hybrid_profile = (getattr(settings, "HYBRID_PROVIDER_PROFILE", "auto") or "auto").strip().lower()
        gemini_dense_permitted = is_gemini_permitted(active_mode, role="embedding") and not (
            hybrid_profile == "local_only" and active_mode != "gemini"
        )
        if not gemini_dense_permitted:
            dense_trace = {
                "status": "blocked_by_policy",
                "reason": "gemini_dense_not_permitted",
            }
            if include_backend:
                dense_trace["backend"] = "gemini_embedding"
            logger.info(
                "[SemanticPipeline] Blocked Gemini dense embedding by policy (mode=%s, profile=%s)",
                active_mode or "unknown",
                hybrid_profile,
            )
        else:
            raise_if_task_cancelled("semantic_pre_gemini_dense")
            try:
                # Cap pool size per request to keep latency & API quota bounded
                bounded_pool = active_pool[:64]
                texts = [query] + [str(d.get("text") or d.get("content") or "") for d in bounded_pool]
                vectors = _embed_gemini_batch(
                    texts,
                    api_key=settings.GEMINI_API_KEY,
                    model=settings.GEMINI_EMBEDDING_MODEL,
                    client=http_client,
                    timeout=min(float(settings.REMOTE_TIMEOUT_SECONDS), 25.0),
                )
                raise_if_task_cancelled("semantic_post_gemini_dense")
                q_vec, doc_vecs = vectors[0], vectors[1:]
                scored = sorted(
                    zip(bounded_pool, (_cosine(q_vec, v) for v in doc_vecs)),
                    key=lambda item: item[1],
                    reverse=True,
                )
                dense_docs = [doc for doc, _ in scored[:candidate_limit]]
                sparse_hashes = {
                    str(doc.get("context_hash") or doc.get("id") or "")
                    for doc in fused
                    if isinstance(doc, dict)
                }
                fusion_limit = max(2 * candidate_limit if page_diverse else top_k, rerank_pool_limit)
                fused = reciprocal_rank_fusion(
                    [fused, dense_docs] if fused else [dense_docs],
                    k=dense_rrf_k,
                    top_n=fusion_limit,
                    weights=[1.0, dense_weight] if fused else [1.0],
                )
                dense_trace = {
                    "status": "used",
                    "model": settings.GEMINI_EMBEDDING_MODEL,
                }
                if include_backend:
                    dense_trace["backend"] = "gemini_embedding"
            except TaskCancelledError:
                raise
            except Exception as exc:
                dense_trace = {"status": "fallback", "reason": type(exc).__name__}
                if include_backend:
                    dense_trace["backend"] = "gemini_embedding"
                logger.warning("[SemanticPipeline] Gemini dense fallback to sparse: %s", exc)

    if not fused and active_pool:
        fused = active_pool[:candidate_limit]

    blocked = seen_ids or set()
    if blocked and fused:
        unseen_fused = [d for d in fused if d.get("id") not in blocked]
        if unseen_fused:
            fused = unseen_fused

    if page_diverse and fused:
        fused = prefer_distinct_pages(fused)

    raise_if_task_cancelled("semantic_pre_rerank")

    # 3. Guarded Cross-Encoder Reranking BEFORE final top-k truncation so passages ranked
    #    top_k+1 .. MAX_CANDIDATES can be promoted into the final top-k result set.
    rerank_pool = fused[:rerank_pool_limit]
    rerank_trace: dict[str, Any] = {"status": "disabled"}
    safe_prefix = max(0, min(int(keep_prefix), effective_max_cands - 1))
    if enable_rerank:
        same_gateway_unreachable = (
            kaggle_dense_failed
            and dense_trace.get("reason") == "embedding_worker_unreachable"
            and bool(embedding_url and rerank_url and embedding_url == rerank_url)
        )
        if same_gateway_unreachable:
            rerank_trace = {"status": "skipped", "reason": "dense_unreachable"}
        elif safe_prefix >= int(top_k):
            rerank_trace = {
                "status": "skipped",
                "reason": "prefix_locks_top_k",
                "kept_prefix": safe_prefix,
                "changed": False,
            }
        elif min(len(rerank_pool), effective_max_cands) - safe_prefix < 2:
            rerank_trace = {"status": "skipped", "reason": "insufficient_candidates"}
        elif not rerank_url:
            rerank_trace = {"status": "fallback", "reason": "reranker_not_configured"}
        else:
            try:
                from agents.agent1_retrieval.tools.remote_rerank import (
                    clear_last_rerank_model,
                    get_last_rerank_meta,
                    get_last_rerank_model,
                )

                candidate_count = min(len(rerank_pool), effective_max_cands)
                pre_top_k_ids = [id(d) for d in rerank_pool[:top_k]]
                clear_last_rerank_model()
                rerank_pool, revision, pool_changed = rerank_passages(
                    query,
                    rerank_pool,
                    client=http_client,
                    url=rerank_url,
                    model=settings.RERANKER_MODEL,
                    timeout=float(settings.REMOTE_TIMEOUT_SECONDS),
                    keep_prefix=safe_prefix,
                    max_text_length=resolve_rerank_max_chars(rerank_url),
                    max_candidates=effective_max_cands,
                )
                raise_if_task_cancelled("semantic_post_rerank")
                rk_meta = get_last_rerank_meta()
                reported_model = rk_meta.get("model") or get_last_rerank_model() or settings.RERANKER_MODEL
                top_k_changed = [id(d) for d in rerank_pool[:top_k]] != pre_top_k_ids
                rerank_trace = {
                    "status": "used",
                    "model": reported_model,
                    "revision": revision,
                    "changed": bool(top_k_changed),
                    "pool_changed": bool(pool_changed),
                    "kept_prefix": safe_prefix,
                    "candidate_count": int(rk_meta.get("candidates_sent") or candidate_count),
                    "effective_max_tokens": rk_meta.get("effective_max_tokens"),
                }
            except RerankError as exc:
                rerank_trace = {"status": "fallback", "reason": str(exc)}
                logger.warning("[SemanticPipeline] Reranker fallback to fused order: %s", exc)

    final_docs = rerank_pool[:top_k]
    if sparse_hashes is not None and dense_trace.get("status") == "used":
        dense_trace["admitted_passages"] = sum(
            str(doc.get("context_hash") or doc.get("id") or "") not in sparse_hashes
            for doc in final_docs
            if isinstance(doc, dict)
        )

    return final_docs, dense_trace, rerank_trace
