"""
Unified Agentic Tool Registry & Document-Scoped Tool Executor.
Provides 7 standardized tools for L3-L4 Autonomous RAG Agents across all 6 modes:
  1. search_selected_doc(query, top_k=5)
  2. search_hybrid_corpus(query, alpha=0.5, top_k=5)
  3. read_pdf_page(doc_id_or_path, page_number)
  4. extract_table_or_equations(doc_id_or_path, page_number)
  5. python_math_eval(expression)
  6. request_more_context(missing_points)
  7. finish_answer(answer, citations, confidence)

Also resolves the Critical Retrieval Scope Bug by ensuring user-selected PDFs
(state["pdf_path"]) are dynamically parsed, cached, and prioritized across EVERY mode.
"""

from __future__ import annotations

import ast
import math
import operator
import os
import re
import threading
from collections import OrderedDict
from copy import deepcopy
from pathlib import Path
from typing import Any, Callable, Optional

from core.config import get_run_settings
from core.pdf_ingest import (
    EXTRACTOR_VERSION,
    clear_ingest_caches,
    parser_version,
    compute_file_sha256,
    extract_page_diagrams_graph,
    extract_page_equations_2d,
    extract_page_tables_sharded,
    is_garbled_native_pdf_text,
    ocr_pdf_page_if_needed,
    record_ingest_manifest,
    stitch_cross_page_tables,
)
from utils.logger import logger


# In-memory LRU cache of parsed PDF chunks keyed by file path, content, parser and chunking parameters
_PDF_CHUNK_CACHE: OrderedDict[str, list[dict[str, Any]]] = OrderedDict()
_PDF_CACHE_LOCK = threading.Lock()
_MAX_PDF_CACHE_ENTRIES = 16

def clear_pdf_cache() -> None:
    """Clears the in-memory parsed PDF chunks cache to free memory and force re-index."""
    with _PDF_CACHE_LOCK:
        _PDF_CHUNK_CACHE.clear()
    clear_ingest_caches()


_SECTION_HEADING_RE = re.compile(
    r"^(?:(?:\d+(?:\.\d+)*|[IVX]+)[.)]?\s+[A-ZÀ-Ỹ][^\n]{2,90}"
    r"|(?:Abstract|Introduction|Related Work|Background|Methodology|Method|Methods|Approach|"
    r"Experiments?|Experimental Results?|Evaluation|Results?|Discussion|Limitations?|Conclusion|Conclusions|References|"
    r"Tóm tắt|Giới thiệu|Tổng quan|Phương pháp|Thực nghiệm|Kết quả|Thảo luận|Hạn chế|Kết luận|Tài liệu tham khảo))\s*$",
    re.IGNORECASE,
)
_TABLE_CAPTION_RE = re.compile(
    r"^\s*(?:Table|Tab\.|Bảng)\s*[A-Z]?\d+(?:[.-]\d+)*\b",
    re.IGNORECASE,
)
_EQUATION_LINE_RE = re.compile(
    r"(?:"
    r"[A-Za-zΑ-Ωα-ω0-9_)\]}]\s*(?:=|≈|≤|≥|≠|∈|→|⇒)\s*[A-Za-zΑ-Ωα-ω0-9_(\[{−+\-√∑∏∫\\]"
    r"|[∑∏∫√∂∇]|\\(?:frac|sum|prod|sqrt|int|mathcal|mathbf|text|alpha|beta|gamma|theta|lambda|sigma)\b"
    r"|\b(?:softmax|argmax|argmin|LayerNorm|Attention|MultiHead|CrossEntropy|KL)\s*\("
    r"|\(\s*\d+(?:\.\d+)*\s*\)\s*$"
    r")",
    re.UNICODE,
)


def _is_math_equation_line(text: str) -> bool:
    """Detects whether a text line or sentence contains a mathematical formula or numbered equation."""
    s = (text or "").strip()
    if len(s) < 3:
        return False
    # Exclude plain URLs or key=value config lines without math structure
    if s.startswith(("http://", "https://")):
        return False
    if _EQUATION_LINE_RE.search(s):
        # Verify it has either a math relation/operator or function call, not just a trailing "(1)" list item
        if any(op in s for op in ("=", "≈", "≤", "≥", "≠", "∈", "∑", "∏", "∫", "√", "^", "²", "³", "₁", "₂", "\\frac", "\\sum", "softmax", "log(")):
            return True
    return False


_TRAILING_MATH_OP_RE = re.compile(r"(?:[=≈≤≥≠+−\-*/×⋅∑∏∫√^(\[{])$")
_LEADING_MATH_CONTINUATION_RE = re.compile(
    r"^(?:[)\]}]|[+−\-*/×⋅=≈≤≥≠]|\(\s*\d+(?:\.\d+)*\s*\)$)"
)


def _reconstruct_broken_pdf_equations(raw_text: str) -> str:
    """
    Reconstructs display equations that PyMuPDF split across consecutive short lines
    (e.g., unbalanced parentheses, trailing math operators '=', '+', '/', '√', or
    a standalone equation number '(1)' on the following line).
    """
    if not raw_text:
        return ""
    raw_lines = raw_text.splitlines()
    merged_lines: list[str] = []
    i = 0
    n = len(raw_lines)
    while i < n:
        curr = raw_lines[i].strip()
        if not curr:
            merged_lines.append("")
            i += 1
            continue

        # Check if `curr` starts or is part of a multi-line equation block
        open_parens = curr.count("(") - curr.count(")")
        looks_math = _is_math_equation_line(curr) or bool(_TRAILING_MATH_OP_RE.search(curr))
        steps = 0
        while (
            i + 1 < n
            and steps < 4
            and len(curr) < 180
        ):
            nxt = raw_lines[i + 1].strip()
            if not nxt:
                break
            should_join = False
            if looks_math and open_parens > 0 and len(nxt) < 100:
                should_join = True
            elif looks_math and _TRAILING_MATH_OP_RE.search(curr) and len(nxt) < 100:
                should_join = True
            elif (looks_math or "=" in curr) and _LEADING_MATH_CONTINUATION_RE.match(nxt) and len(nxt) < 80:
                should_join = True
            if not should_join:
                break
            curr = f"{curr} {nxt}"
            open_parens = curr.count("(") - curr.count(")")
            looks_math = True
            i += 1
            steps += 1

        merged_lines.append(curr)
        i += 1
    return "\n".join(merged_lines)


def _extract_page_equation_chunks(
    raw_text: str,
    *,
    doc_title: str,
    page_no: int,
    resolved: str,
    section_title: str,
) -> list[dict[str, Any]]:
    """
    Extracts mathematical equation blocks from page text together with their immediate
    preceding/following explanatory context (e.g. 'where Q, K, V are...').
    """
    if not raw_text or not raw_text.strip():
        return []
    lines = [re.sub(r"[ \t]+", " ", ln).strip() for ln in raw_text.splitlines() if ln.strip()]
    eq_chunks: list[dict[str, Any]] = []
    seen_bodies: set[str] = set()
    eq_idx = 0

    for i, line in enumerate(lines):
        if not _is_math_equation_line(line):
            continue
        start_i = max(0, i - 1)
        end_i = min(len(lines), i + 3)
        window_lines = lines[start_i:end_i]
        body = " ".join(window_lines).strip()
        norm_sig = re.sub(r"\s+", "", body.lower())
        if not body or norm_sig in seen_bodies:
            continue
        seen_bodies.add(norm_sig)
        eq_idx += 1
        cid = f"{doc_title}_p{page_no}_eq{eq_idx}"
        eq_chunks.append(
            {
                "id": cid,
                "chunk_id": cid,
                "doc_id": doc_title,
                "title": doc_title,
                "page_no": page_no,
                "page": page_no,
                "text": body,
                "content": body,
                "equation": line,
                "sentences": window_lines,
                "source_path": resolved,
                "is_selected_pdf": True,
                "unit_type": "equation",
                "extraction_method": "equation_text_regex",
                "confidence": 0.80,
                "section_title": section_title,
            }
        )
    return eq_chunks


_WRAPPED_HYPHEN_RE = re.compile(r"([a-zà-ỹ]{2,})-\s*\n\s*([a-zà-ỹ]{2,})")
_RUNNING_PAGE_FOOTER_RE = re.compile(r"^(?:page\s+|trang\s+)?\d{1,4}(?:\s*/\s*\d{1,4})?$", re.IGNORECASE)


def _rejoin_wrapped_hyphens(text: str) -> str:
    """
    Rejoins academic end-of-line word wraps (e.g. `evalua-\ntion` -> `evaluation`) while
    strictly preserving genuine hyphenated identifiers (`Hybrid-X`, `MMLU-Pro`, `BGE-M3`, `top-1`).
    """
    if not text or "-\n" not in text and "- \n" not in text:
        return text
    return _WRAPPED_HYPHEN_RE.sub(r"\1\2", text)


def _extract_page_text_layout_aware_with_meta(page: Any) -> tuple[str, bool]:
    """
    Extracts page text while preserving band-aware 2-column reading order (including
    mid-page spanning figures/tables and rotated pages), stripping isolated running
    page-number footers, rejoining line-wrapped hyphens, and normalizing Symbol-font operators.
    Returns `(normalized_text, is_two_column)`.
    """
    from core.claim_semantics import normalize_pdf_symbol_font_text

    try:
        import fitz

        derot = getattr(page, "derotation_matrix", fitz.Identity)
        vis_rect = page.rect
        unrot_rect = (vis_rect * derot) if vis_rect else None
        raw_blocks = page.get_text("blocks") or []
    except Exception:
        return _rejoin_wrapped_hyphens(normalize_pdf_symbol_font_text(page.get_text("text") or "")), False

    raw_text_blocks = [
        (float(b[0]), float(b[1]), float(b[2]), float(b[3]), str(b[4]).strip())
        for b in raw_blocks
        if len(b) >= 7 and int(b[6]) == 0 and str(b[4]).strip()
    ]
    if not raw_text_blocks:
        return _rejoin_wrapped_hyphens(normalize_pdf_symbol_font_text(page.get_text("text") or "")), False

    # Match (page_w, page_h) to the exact coordinate space of get_text("blocks") on rotated pages
    # (PyMuPDF returns unrotated mediabox coords for upright text even when /Rotate is 90/270).
    rot = int(getattr(page, "rotation", 0) or 0) % 360
    if rot in (90, 270) and unrot_rect is not None and vis_rect is not None:
        max_bx = max(b[2] for b in raw_text_blocks)
        max_by = max(b[3] for b in raw_text_blocks)
        fits_unrot = max_bx <= float(unrot_rect.width) + 6.0 and max_by <= float(unrot_rect.height) + 6.0
        fits_vis = max_bx <= float(vis_rect.width) + 6.0 and max_by <= float(vis_rect.height) + 6.0
        if fits_unrot and not fits_vis:
            page_w, page_h = float(unrot_rect.width), float(unrot_rect.height)
        elif fits_vis and not fits_unrot:
            page_w, page_h = float(vis_rect.width), float(vis_rect.height)
        else:
            page_w, page_h = float(unrot_rect.width), float(unrot_rect.height)
    else:
        page_w = float(vis_rect.width) if vis_rect else 0.0
        page_h = float(vis_rect.height) if vis_rect else 0.0

    text_blocks: list[tuple[float, float, float, float, str]] = []
    for x0, y0, x1, y1, txt in raw_text_blocks:
        # Drop pure numeric page-number footers/headers in extreme margins
        if page_h > 200.0 and (y0 >= page_h * 0.945 or y1 <= page_h * 0.045) and _RUNNING_PAGE_FOOTER_RE.match(txt):
            continue
        text_blocks.append((x0, y0, x1, y1, txt))

    if page_w <= 0 or len(text_blocks) < 4:
        return _rejoin_wrapped_hyphens(normalize_pdf_symbol_font_text(page.get_text("text") or "")), False

    mid_x = page_w * 0.5
    left_col: list[tuple[float, float, float, float, str]] = []
    right_col: list[tuple[float, float, float, float, str]] = []
    spanning: list[tuple[float, float, float, float, str]] = []

    for blk in text_blocks:
        x0, y0, x1, y1, _ = blk
        w = x1 - x0
        if w > page_w * 0.58 or (x0 < mid_x * 0.85 and x1 > mid_x * 1.15):
            spanning.append(blk)
        elif x1 <= mid_x * 1.08:
            left_col.append(blk)
        elif x0 >= mid_x * 0.92:
            right_col.append(blk)
        else:
            spanning.append(blk)

    # Only switch to column-sorted reading order when a genuine 2-column layout is present
    if len(left_col) < 2 or len(right_col) < 2:
        return _rejoin_wrapped_hyphens(normalize_pdf_symbol_font_text(page.get_text("text") or "")), False

    left_col.sort(key=lambda b: (b[1], b[0]))
    right_col.sort(key=lambda b: (b[1], b[0]))
    spanning.sort(key=lambda b: (b[1], b[0]))

    col_top = min(left_col[0][1], right_col[0][1])
    col_bottom = max(left_col[-1][3], right_col[-1][3])
    header_blocks = [b for b in spanning if b[3] <= col_top + 12.0]
    footer_blocks = [b for b in spanning if b[1] >= col_bottom - 12.0]
    mid_spanning = [b for b in spanning if b not in header_blocks and b not in footer_blocks]

    if not mid_spanning:
        ordered = header_blocks + left_col + right_col + footer_blocks
    else:
        # Band-aware 2-column order: left->right above each mid-page spanning block, then spanning block, then next band
        ordered = list(header_blocks)
        prev_y = -1e9
        for span_blk in mid_spanning:
            sy0, sy1 = span_blk[1], span_blk[3]
            band_left = [b for b in left_col if prev_y <= b[1] < sy0]
            band_right = [b for b in right_col if prev_y <= b[1] < sy0]
            ordered.extend(band_left)
            ordered.extend(band_right)
            ordered.append(span_blk)
            prev_y = sy1
        ordered.extend([b for b in left_col if b[1] >= prev_y])
        ordered.extend([b for b in right_col if b[1] >= prev_y])
        ordered.extend(footer_blocks)

    joined = "\n\n".join(b[4] for b in ordered if b[4])
    return _rejoin_wrapped_hyphens(normalize_pdf_symbol_font_text(joined)), True


def _extract_page_text_layout_aware(page: Any) -> str:
    """Backwards-compatible wrapper returning band-aware layout text string."""
    text, _ = _extract_page_text_layout_aware_with_meta(page)
    return text


def _extract_page_table_chunks(
    page: Any,
    *,
    doc_title: str,
    page_no: int,
    resolved: str,
    section_title: str,
) -> list[dict[str, Any]]:
    """Extracts intact Markdown table chunks from a PDF page using PyMuPDF find_tables()."""
    if not hasattr(page, "find_tables"):
        return []
    table_chunks: list[dict[str, Any]] = []
    try:
        from core.pdf_ingest import _extract_page_table_entries_robust, _format_markdown_rows

        table_entries = _extract_page_table_entries_robust(page)
    except Exception:
        return []
    if not table_entries:
        return []

    # Collect nearby caption candidates (Table N / Bảng N)
    caption_blocks: list[tuple[float, float, float, float, str]] = []
    try:
        for b in page.get_text("blocks") or []:
            if len(b) >= 7 and int(b[6]) == 0:
                txt = re.sub(r"[ \t]+", " ", str(b[4]).replace("\n", " ")).strip()
                if txt and _TABLE_CAPTION_RE.match(txt):
                    caption_blocks.append((float(b[0]), float(b[1]), float(b[2]), float(b[3]), txt))
    except Exception:
        caption_blocks = []

    for idx, (bbox, extracted_rows) in enumerate(table_entries, start=1):
        try:
            if len(extracted_rows) < 2:
                continue
            max_cols = max((len(r) for r in extracted_rows if isinstance(r, list)), default=0)
            if max_cols < 2:
                continue
            non_empty_cells = sum(
                1 for row in extracted_rows if isinstance(row, list)
                for cell in row if cell is not None and str(cell).strip()
            )
            if non_empty_cells < 3:
                continue
            md = _format_markdown_rows(extracted_rows[0], extracted_rows[1:]).strip()
            if not md:
                continue
        except Exception:
            continue
        # Match closest Table caption within 65pt above or below the table
        matched_caption = ""
        best_dist = 65.0
        for cx0, cy0, cx1, cy1, ctxt in caption_blocks:
            dist_above = bbox[1] - cy1
            dist_below = cy0 - bbox[3]
            if -6.0 <= dist_above <= best_dist:
                best_dist = max(0.0, dist_above)
                matched_caption = ctxt
            elif -6.0 <= dist_below <= best_dist:
                best_dist = max(0.0, dist_below)
                matched_caption = ctxt

        table_body = f"{matched_caption}\n{md}" if matched_caption else md
        cid = f"{doc_title}_p{page_no}_t{idx}"
        table_chunks.append(
            {
                "id": cid,
                "chunk_id": cid,
                "doc_id": doc_title,
                "title": doc_title,
                "page_no": page_no,
                "page": page_no,
                "text": table_body,
                "content": table_body,
                "sentences": [line.strip() for line in table_body.splitlines() if line.strip()],
                "source_path": resolved,
                "is_selected_pdf": True,
                "unit_type": "table",
                "bbox": [round(float(v), 2) for v in bbox[:4]],
                "section_title": section_title,
            }
        )
    return table_chunks


def _detect_section_heading(text: str, current_section: str) -> str:
    """Scans leading lines of a page/chunk for an academic section heading."""
    for line in (text or "").splitlines():
        clean = re.sub(r"[ \t]+", " ", line).strip()
        if 3 <= len(clean) <= 100 and _SECTION_HEADING_RE.match(clean):
            return clean
    return current_section


def load_or_parse_selected_pdf(
    pdf_path: Optional[str],
    chunk_size_words: Any = 240,
    overlap_words: int = 50,
    root_dir: Optional[str] = None,
    doc_id: Optional[str] = None,
) -> list[dict[str, Any]]:
    """
    Dynamically parses and caches the user-selected PDF document with:
      - 2-column academic reading-order preservation,
      - intact Markdown table chunk extraction (unit_type='table'),
      - section heading tracking, and sentence-window preservation.
    Guarantees that when a user selects a document in the UI, ALL modes retrieve directly from it.
    """
    if not pdf_path:
        return []
    # Support legacy/convenience call load_or_parse_selected_pdf(selected_doc, root_dir_str)
    if isinstance(chunk_size_words, (str, Path)):
        root_dir = str(chunk_size_words)
        chunk_size_words = 240
    else:
        try:
            chunk_size_words = int(chunk_size_words)
        except Exception:
            chunk_size_words = 240
    chunk_size_words = max(1, chunk_size_words)
    explicit_doc_id = str(doc_id).strip() if isinstance(doc_id, str) and doc_id.strip() else None

    resolved = str(pdf_path).strip()
    if not os.path.isfile(resolved):
        if not resolved or "/" in resolved or "\\" in resolved:
            return []
        roots = [Path(get_run_settings().UPLOAD_DIR)]
        if root_dir:
            roots.append(Path(root_dir) / "uploads")
        candidates = {(root / resolved).resolve() for root in roots if (root / resolved).is_file()}
        if len(candidates) != 1:
            return []
        resolved = str(candidates.pop())
    try:
        digest = compute_file_sha256(resolved)
    except OSError:
        return []
    cache_key = (
        f"{os.path.abspath(resolved)}::{digest}::cs{chunk_size_words}"
        f"::ov{int(overlap_words or 0)}::v{parser_version()}::doc{explicit_doc_id or ''}"
    )
    with _PDF_CACHE_LOCK:
        if cache_key in _PDF_CHUNK_CACHE:
            _PDF_CHUNK_CACHE.move_to_end(cache_key)
            return deepcopy(_PDF_CHUNK_CACHE[cache_key])
        parse_locks = getattr(load_or_parse_selected_pdf, "_parse_locks", None)
        if parse_locks is None:
            parse_locks = {}
            setattr(load_or_parse_selected_pdf, "_parse_locks", parse_locks)
        file_lock = parse_locks.get(cache_key)
        if file_lock is None:
            file_lock = threading.Lock()
            parse_locks[cache_key] = file_lock
            if len(parse_locks) > 64:
                oldest_k = next(iter(parse_locks))
                if oldest_k != cache_key:
                    parse_locks.pop(oldest_k, None)

    # Single-flight per-file lock prevents 4 parallel DAG threads from parsing a 70-page PDF 4x concurrently
    with file_lock:
        with _PDF_CACHE_LOCK:
            if cache_key in _PDF_CHUNK_CACHE:
                _PDF_CHUNK_CACHE.move_to_end(cache_key)
                return deepcopy(_PDF_CHUNK_CACHE[cache_key])
        return _parse_and_cache_selected_pdf_locked(
            resolved,
            cache_key,
            chunk_size_words,
            expected_sha256=digest,
            explicit_doc_id=explicit_doc_id,
        )


def _resolve_stable_doc_identity(
    resolved: str,
    doc_sha256: str,
    explicit_doc_id: Optional[str] = None,
) -> tuple[str, str]:
    """Return `(stable_doc_id, display_title)` preventing collisions between same-named PDFs."""
    raw_stem = Path(resolved).stem
    m_doc_upload = re.match(r"^(doc_[0-9a-f]{8})_(.+)$", raw_stem, re.IGNORECASE)
    m_hex_upload = re.match(r"^([0-9a-f]{8})_(.+)$", raw_stem, re.IGNORECASE)
    if m_doc_upload:
        upload_id: Optional[str] = raw_stem
        display_title = m_doc_upload.group(2)
    elif m_hex_upload:
        upload_id = raw_stem
        display_title = m_hex_upload.group(2)
    else:
        upload_id = None
        display_title = raw_stem

    if explicit_doc_id:
        stable_doc_id = explicit_doc_id
    elif upload_id:
        stable_doc_id = upload_id
    elif doc_sha256:
        stable_doc_id = f"{display_title}__{doc_sha256[:8]}"
    else:
        import hashlib as _hashlib

        path_hash = _hashlib.sha256(os.path.abspath(resolved).encode("utf-8")).hexdigest()[:8]
        stable_doc_id = f"{display_title}__{path_hash}"
    return stable_doc_id, display_title


def _parse_and_cache_selected_pdf_locked(
    resolved: str,
    cache_key: str,
    chunk_size_words: int,
    *,
    expected_sha256: str,
    explicit_doc_id: Optional[str] = None,
) -> list[dict[str, Any]]:

    chunks: list[dict[str, Any]] = []
    pages_status: list[dict[str, Any]] = []
    doc_sha256 = expected_sha256
    doc_title, display_title = _resolve_stable_doc_identity(resolved, doc_sha256, explicit_doc_id)

    # Support plain text / markdown files selected via local path
    if Path(resolved).suffix.lower() in {".txt", ".md"}:
        try:
            txt_content = Path(resolved).read_text(encoding="utf-8", errors="replace").strip()
            if txt_content:
                cid = f"{doc_title}_p1_c1"
                chunks.append({
                    "id": cid,
                    "chunk_id": cid,
                    "doc_id": doc_title,
                    "document_sha256": doc_sha256,
                    "title": display_title,
                    "page_no": 1,
                    "page": 1,
                    "page_rotation": 0,
                    "coordinate_space": "text_offset",
                    "extractor_version": EXTRACTOR_VERSION,
                    "text": txt_content,
                    "raw_text": txt_content,
                    "normalized_text": txt_content,
                    "content": txt_content,
                    "sentences": [s.strip() for s in txt_content.splitlines() if s.strip()],
                    "source_path": resolved,
                    "is_selected_pdf": True,
                    "unit_type": "text",
                    "extraction_method": "plain_text",
                    "confidence": 1.0,
                    "section_title": "",
                })
                record_ingest_manifest(resolved, {
                    "sha256": doc_sha256,
                    "doc_id": doc_title,
                    "title": display_title,
                    "extractor_version": EXTRACTOR_VERSION,
                    "page_count": 1,
                    "status": "completed",
                    "pages": [{"page_no": 1, "status": "text_ready", "tier": "tier1_native", "chunks_count": 1}],
                })
        except Exception as exc:
            logger.warning(f"[ToolRegistry] Text file read failed on '{resolved}': {exc}")
        if chunks:
            with _PDF_CACHE_LOCK:
                if len(_PDF_CHUNK_CACHE) >= _MAX_PDF_CACHE_ENTRIES:
                    _PDF_CHUNK_CACHE.popitem(last=False)
                if compute_file_sha256(resolved) != expected_sha256:
                    return []
                _PDF_CHUNK_CACHE[cache_key] = deepcopy(chunks)
        return chunks

    try:
        import fitz  # PyMuPDF
        from core.pdf_charts import detect_unparsed_visual_regions, extract_page_charts_structured

        pdf_doc = fitz.open(resolved)
        current_section = ""
        total_pages = len(pdf_doc)
        page_heights_map: dict[int, float] = {}
        try:
            for page_idx in range(total_pages):
                page_no = page_idx + 1
                try:
                    page = pdf_doc[page_idx]
                    rotation = int(page.rotation or 0)
                    derot = page.derotation_matrix
                    unrot_bounds = page.rect * derot
                    page_heights_map[page_no] = float(unrot_bounds.height)
                    default_page_bbox = [round(float(v), 2) for v in unrot_bounds]

                    layout_text, is_two_col = _extract_page_text_layout_aware_with_meta(page)
                    raw_text = _reconstruct_broken_pdf_equations(layout_text)
                    clean_text = re.sub(r"[ \t]+", " ", raw_text).strip()
                    native_text_garbled = bool(clean_text) and is_garbled_native_pdf_text(clean_text)
                    if not native_text_garbled:
                        current_section = _detect_section_heading(raw_text, current_section)
                    native_text_method = "native_text_2col" if is_two_col else "native_text"
                    native_text_conf = 0.96 if is_two_col else 0.98

                    if native_text_garbled:
                        page_tables = []
                        page_diagrams = []
                        page_charts = []
                        page_equations = []
                        page_visual_suspects = []
                    else:
                        # 1. Extract structured vector charts FIRST so outer page borders around
                        #    mixed table+chart layouts (e.g. USDA weekly reports) never blind chart detection.
                        page_charts = extract_page_charts_structured(
                            page,
                            doc_title=doc_title,
                            doc_sha256=doc_sha256,
                            page_no=page_no,
                            resolved=resolved,
                            section_title=current_section,
                            excluded_bboxes=[],
                        )
                        chart_bboxes_on_page = [
                            list(cc.get("bbox") or [])
                            for cc in page_charts
                            if cc.get("bbox")
                        ]
                        page_tables = extract_page_tables_sharded(
                            page,
                            doc_title=doc_title,
                            doc_sha256=doc_sha256,
                            page_no=page_no,
                            resolved=resolved,
                            section_title=current_section,
                        )
                        # Flag low-confidence tables or tables whose outer bbox collides with detected charts
                        for tc in page_tables:
                            t_box = list((tc.get("table_metadata") or {}).get("table_bbox_on_page") or tc.get("bbox") or [])
                            collides_chart = False
                            if t_box and len(t_box) == 4 and chart_bboxes_on_page:
                                for cb in chart_bboxes_on_page:
                                    if len(cb) == 4:
                                        ix = max(0.0, min(t_box[2], cb[2]) - max(t_box[0], cb[0]))
                                        iy = max(0.0, min(t_box[3], cb[3]) - max(t_box[1], cb[1]))
                                        c_area = max((cb[2] - cb[0]) * (cb[3] - cb[1]), 1.0)
                                        if (ix * iy) / c_area >= 0.40:
                                            collides_chart = True
                                            break
                            if float(tc.get("confidence") or 1.0) < 0.80 or collides_chart:
                                tc["needs_vision_verification"] = True
                                if isinstance(tc.get("table_metadata"), dict):
                                    tc["table_metadata"]["needs_vision_verification"] = True
                                    if collides_chart:
                                        tc["table_metadata"]["overlaps_detected_chart"] = True
                        table_bboxes_on_page = [
                            list((tc.get("table_metadata") or {}).get("table_bbox_on_page") or tc.get("bbox") or [])
                            for tc in page_tables
                            if tc.get("bbox")
                        ]
                        page_diagrams = extract_page_diagrams_graph(
                            page,
                            doc_title=doc_title,
                            doc_sha256=doc_sha256,
                            page_no=page_no,
                            resolved=resolved,
                            section_title=current_section,
                            excluded_table_bboxes=table_bboxes_on_page,
                        )
                        diagram_bboxes_on_page = [
                            list(dc.get("bbox") or [])
                            for dc in page_diagrams
                            if dc.get("bbox")
                        ]
                        page_visual_suspects = detect_unparsed_visual_regions(
                            page,
                            doc_title=doc_title,
                            doc_sha256=doc_sha256,
                            page_no=page_no,
                            resolved=resolved,
                            section_title=current_section,
                            parsed_tables=page_tables,
                            parsed_diagrams=page_diagrams,
                            parsed_charts=page_charts,
                        )
                        page_equations = extract_page_equations_2d(
                            page,
                            doc_title=doc_title,
                            doc_sha256=doc_sha256,
                            page_no=page_no,
                            resolved=resolved,
                            section_title=current_section,
                            excluded_bboxes=[*diagram_bboxes_on_page, *chart_bboxes_on_page],
                            table_bboxes=table_bboxes_on_page,
                        )
                        if not page_equations and clean_text:
                            page_equations = _extract_page_equation_chunks(
                                raw_text,
                                doc_title=doc_title,
                                page_no=page_no,
                                resolved=resolved,
                                section_title=current_section,
                            )
                            for eq_c in page_equations:
                                eq_c.setdefault("bbox", default_page_bbox)
                                eq_c.setdefault("page_rotation", rotation)
                                eq_c.setdefault("document_sha256", doc_sha256)
                                eq_c.setdefault("extractor_version", EXTRACTOR_VERSION)
                                eq_c.setdefault("extraction_method", "equation_text_regex")
                                eq_c.setdefault("confidence", 0.80)

                    page_chunk_start = len(chunks)
                    tier_used = "tier1_native"

                    # Collect block-level bboxes on this page to localize text chunks accurately
                    page_text_blocks: list[tuple[list[float], str]] = []
                    try:
                        for b in page.get_text("blocks") or []:
                            if len(b) >= 7 and int(b[6]) == 0 and str(b[4]).strip():
                                rb = fitz.Rect(b[:4]) * derot
                                page_text_blocks.append(([round(float(v), 2) for v in rb], " ".join(str(b[4]).split())))
                    except Exception:
                        page_text_blocks = []

                    def _infer_chunk_bbox(sents_group: list[str]) -> list[float]:
                        matched_boxes = []
                        for sb, btxt in page_text_blocks:
                            b_low = btxt.lower()
                            if any(st[:32].lower() in b_low or b_low[:32] in st.lower() for st in sents_group if st):
                                matched_boxes.append(sb)
                        if not matched_boxes:
                            return default_page_bbox
                        return [
                            round(min(b[0] for b in matched_boxes), 2),
                            round(min(b[1] for b in matched_boxes), 2),
                            round(max(b[2] for b in matched_boxes), 2),
                            round(max(b[3] for b in matched_boxes), 2),
                        ]

                    # Tier-1 Scan OCR: pure scan (<15 chars), hybrid scan (watermark/header <85 chars + >=55% raster),
                    # OR broken/shifted ToUnicode CMap native text layer (e.g. Caesar-shifted legacy IEEE PDFs).
                    ocr_info: dict[str, Any] | None = None
                    needs_scan_ocr = False
                    if native_text_garbled:
                        needs_scan_ocr = True
                        logger.info(
                            "[ToolRegistry] Detected corrupted ToUnicode native text on %s p.%d; switching to visual OCR.",
                            doc_title,
                            page_no,
                        )
                    elif len(clean_text) < 15:
                        needs_scan_ocr = bool(page.get_image_info()) or bool(page.get_drawings())
                    elif len(clean_text) < 85:
                        try:
                            page_area = max(float(page.rect.width * page.rect.height), 1.0)
                            img_area = 0.0
                            for info_img in (page.get_image_info() or []):
                                ib = info_img.get("bbox")
                                if ib and len(ib) >= 4:
                                    img_area += max(0.0, float(ib[2]) - float(ib[0])) * max(0.0, float(ib[3]) - float(ib[1]))
                            if (img_area / page_area) >= 0.55:
                                needs_scan_ocr = True
                        except Exception:
                            needs_scan_ocr = False

                    if needs_scan_ocr:
                        ocr_info = ocr_pdf_page_if_needed(page, doc_sha256=doc_sha256 or doc_title, page_no=page_no)
                        ocr_txt = (ocr_info.get("text") or "").strip()
                        if ocr_txt:
                            tier_used = "tier1_ocr"
                            current_section = _detect_section_heading(ocr_txt, current_section)
                            ocr_method = str(ocr_info.get("extraction_method") or "ocr_fallback")
                            ocr_conf = float(ocr_info.get("confidence", 0.80))
                            ocr_lines = [l for l in (ocr_info.get("lines") or []) if isinstance(l, dict) and str(l.get("text") or "").strip()]
                            if ocr_lines and len(ocr_txt.split()) > chunk_size_words:
                                # Split dense OCR pages into localized ~chunk_size_words chunks with exact line-union bboxes
                                ocr_groups: list[list[dict[str, Any]]] = []
                                cur_grp: list[dict[str, Any]] = []
                                cur_w = 0
                                for ln in ocr_lines:
                                    lw = len(str(ln.get("text") or "").split())
                                    if cur_w + lw > chunk_size_words and cur_grp:
                                        ocr_groups.append(cur_grp)
                                        cur_grp = cur_grp[-2:]
                                        cur_w = sum(len(str(x.get("text") or "").split()) for x in cur_grp)
                                    cur_grp.append(ln)
                                    cur_w += lw
                                if cur_grp:
                                    ocr_groups.append(cur_grp)
                                for o_idx, grp in enumerate(ocr_groups, 1):
                                    g_txt = "\n".join(str(x["text"]) for x in grp).strip()
                                    if not g_txt:
                                        continue
                                    g_boxes = [x["bbox"] for x in grp if isinstance(x.get("bbox"), (list, tuple)) and len(x["bbox"]) == 4]
                                    g_bbox = (
                                        [
                                            round(min(float(b[0]) for b in g_boxes), 2),
                                            round(min(float(b[1]) for b in g_boxes), 2),
                                            round(max(float(b[2]) for b in g_boxes), 2),
                                            round(max(float(b[3]) for b in g_boxes), 2),
                                        ]
                                        if g_boxes
                                        else (ocr_info.get("bbox") or default_page_bbox)
                                    )
                                    current_section = _detect_section_heading(g_txt, current_section)
                                    cid = f"{doc_title}_p{page_no}_ocr{o_idx}"
                                    chunks.append({
                                        "id": cid,
                                        "chunk_id": cid,
                                        "doc_id": doc_title,
                                        "document_sha256": doc_sha256,
                                        "title": doc_title,
                                        "page_no": page_no,
                                        "page": page_no,
                                        "page_rotation": rotation,
                                        "coordinate_space": "pdf_points_top_left",
                                        "extractor_version": EXTRACTOR_VERSION,
                                        "bbox": g_bbox,
                                        "text": g_txt,
                                        "raw_text": g_txt,
                                        "normalized_text": g_txt,
                                        "content": g_txt,
                                        "sentences": [str(x["text"]) for x in grp],
                                        "source_path": resolved,
                                        "is_selected_pdf": True,
                                        "unit_type": "ocr_scan",
                                        "extraction_method": ocr_method,
                                        "confidence": ocr_conf,
                                        "ocr_engine": ocr_info.get("engine", ""),
                                        "ocr_confidence": ocr_conf,
                                        "section_title": current_section,
                                    })
                            else:
                                cid = f"{doc_title}_p{page_no}_ocr1"
                                chunks.append({
                                    "id": cid,
                                    "chunk_id": cid,
                                    "doc_id": doc_title,
                                    "document_sha256": doc_sha256,
                                    "title": doc_title,
                                    "page_no": page_no,
                                    "page": page_no,
                                    "page_rotation": rotation,
                                    "coordinate_space": "pdf_points_top_left",
                                    "extractor_version": EXTRACTOR_VERSION,
                                    "bbox": ocr_info.get("bbox") or default_page_bbox,
                                    "text": ocr_txt,
                                    "raw_text": ocr_txt,
                                    "normalized_text": ocr_txt,
                                    "content": ocr_txt,
                                    "sentences": [l["text"] for l in ocr_lines],
                                    "source_path": resolved,
                                    "is_selected_pdf": True,
                                    "unit_type": "ocr_scan",
                                    "extraction_method": ocr_method,
                                    "confidence": ocr_conf,
                                    "ocr_engine": ocr_info.get("engine", ""),
                                    "ocr_confidence": ocr_conf,
                                    "section_title": current_section,
                                })
                            # Also extract any math equations present in scanned OCR lines
                            if not page_equations:
                                ocr_eqs = _extract_page_equation_chunks(
                                    ocr_txt,
                                    doc_title=doc_title,
                                    page_no=page_no,
                                    resolved=resolved,
                                    section_title=current_section,
                                )
                                for eq_c in ocr_eqs:
                                    eq_c["bbox"] = ocr_info.get("bbox") or default_page_bbox
                                    eq_c["page_rotation"] = rotation
                                    eq_c["document_sha256"] = doc_sha256
                                    eq_c["extractor_version"] = EXTRACTOR_VERSION
                                    eq_c["extraction_method"] = "equation_ocr_regex"
                                    eq_c["confidence"] = round(min(ocr_conf, 0.76), 4)
                                page_equations = ocr_eqs

                    if clean_text and not (native_text_garbled and tier_used == "tier1_ocr"):
                        # Split into sentences first so chunks never cut mid-sentence; keep short math equations intact
                        sentences = []
                        pending_label = ""
                        for part in re.split(r"(?<=[.!?।])\s+|\n{2,}", clean_text):
                            # "Table 1." belongs to the following caption even when it is short.
                            if re.fullmatch(r"(?:Table|Tab\.?|Bảng|Figure|Fig\.?|Hình)\s*[A-Z]?\d+(?:[.-]\d+)*\.", part.strip(), re.I):
                                pending_label = part.strip() + " "
                                continue
                            sentence = pending_label + part.strip()
                            if pending_label or len(sentence) > 12 or _is_math_equation_line(sentence):
                                sentences.append(sentence.strip())
                            pending_label = ""
                        if pending_label:
                            sentences.append(pending_label.strip())
                        if not sentences:
                            sentences = [clean_text]

                        current_sents: list[str] = []
                        current_words = 0
                        sub_idx = 1

                        for sent in sentences:
                            current_section = _detect_section_heading(sent, current_section)
                            w_count = len(sent.split())
                            if current_words + w_count > chunk_size_words and current_sents:
                                chunk_body = " ".join(current_sents).strip()
                                cid = f"{doc_title}_p{page_no}_c{sub_idx}"
                                chunks.append(
                                    {
                                        "id": cid,
                                        "chunk_id": cid,
                                        "doc_id": doc_title,
                                        "document_sha256": doc_sha256,
                                        "title": doc_title,
                                        "page_no": page_no,
                                        "page": page_no,
                                        "page_rotation": rotation,
                                        "coordinate_space": "pdf_points_top_left",
                                        "extractor_version": EXTRACTOR_VERSION,
                                        "bbox": _infer_chunk_bbox(current_sents),
                                        "text": chunk_body,
                                        "raw_text": chunk_body,
                                        "normalized_text": chunk_body,
                                        "content": chunk_body,
                                        "sentences": list(current_sents),
                                        "source_path": resolved,
                                        "is_selected_pdf": True,
                                        "unit_type": "text",
                                        "extraction_method": native_text_method,
                                        "confidence": native_text_conf,
                                        "section_title": current_section,
                                    }
                                )
                                sub_idx += 1
                                current_sents = current_sents[-2:] if len(current_sents) >= 2 else current_sents[-1:]
                                current_words = sum(len(x.split()) for x in current_sents)

                            current_sents.append(sent)
                            current_words += w_count

                        if current_sents:
                            chunk_body = " ".join(current_sents).strip()
                            cid = f"{doc_title}_p{page_no}_c{sub_idx}"
                            chunks.append(
                                {
                                    "id": cid,
                                    "chunk_id": cid,
                                    "doc_id": doc_title,
                                    "document_sha256": doc_sha256,
                                    "title": doc_title,
                                    "page_no": page_no,
                                    "page": page_no,
                                    "page_rotation": rotation,
                                    "coordinate_space": "pdf_points_top_left",
                                    "extractor_version": EXTRACTOR_VERSION,
                                    "bbox": _infer_chunk_bbox(current_sents),
                                    "text": chunk_body,
                                    "raw_text": chunk_body,
                                    "normalized_text": chunk_body,
                                    "content": chunk_body,
                                    "sentences": list(current_sents),
                                    "source_path": resolved,
                                    "is_selected_pdf": True,
                                    "unit_type": "text",
                                    "extraction_method": native_text_method,
                                    "confidence": native_text_conf,
                                    "section_title": current_section,
                                }
                            )

                    if page_tables:
                        chunks.extend(page_tables)
                    if page_diagrams:
                        chunks.extend(page_diagrams)
                    if page_charts:
                        chunks.extend(page_charts)
                    if page_equations:
                        chunks.extend(page_equations)
                    if page_visual_suspects:
                        chunks.extend(page_visual_suspects)

                    added_on_page = len(chunks) - page_chunk_start
                    p_status = "ocr_completed" if tier_used == "tier1_ocr" else ("text_ready" if added_on_page > 0 else "empty_or_pending_ocr")
                    pages_status.append({
                        "page_no": page_no,
                        "status": p_status,
                        "tier": tier_used,
                        "is_two_column": is_two_col,
                        "page_rotation": rotation,
                        "chunks_count": added_on_page,
                        "tables_count": len(page_tables),
                        "diagrams_count": len(page_diagrams),
                        "charts_count": len(page_charts),
                        "equations_count": len(page_equations),
                    })
                except Exception as page_exc:
                    # Per-page fault isolation: one damaged page NEVER aborts remaining valid pages!
                    logger.warning(f"[ToolRegistry] Page {page_no} parse error on '{resolved}': {page_exc}")
                    pages_status.append({
                        "page_no": page_no,
                        "status": "failed",
                        "tier": "failed",
                        "chunks_count": 0,
                        "error": str(page_exc),
                    })

            # M2b: Stitch multi-page tables across consecutive pages while preserving per-page (page_no, bbox)
            stitched_tables_info: list[dict[str, Any]] = []
            if chunks:
                chunks, stitched_tables_info = stitch_cross_page_tables(
                    chunks,
                    doc_title=doc_title,
                    page_heights=page_heights_map,
                )

            # Normalize display title on all emitted chunks while keeping stable `doc_id` / `chunk_id`
            for c in chunks:
                if isinstance(c, dict):
                    c["doc_id"] = doc_title
                    c["title"] = display_title
                    if doc_sha256 and not c.get("document_sha256"):
                        c["document_sha256"] = doc_sha256

            failed_pages = [p["page_no"] for p in pages_status if p["status"] == "failed"]
            overall = "completed" if not failed_pages else ("partial_completed" if chunks else "failed")
            confs_all = [float(c.get("confidence", 1.0)) for c in chunks if isinstance(c, dict)]
            methods_counts: dict[str, int] = {}
            for c in chunks:
                if isinstance(c, dict):
                    em = str(c.get("extraction_method") or "native_text")
                    methods_counts[em] = methods_counts.get(em, 0) + 1
            record_ingest_manifest(resolved, {
                "sha256": doc_sha256,
                "extractor_version": EXTRACTOR_VERSION,
                "page_count": total_pages,
                "chunks_count": len(chunks),
                "stitched_logical_tables": stitched_tables_info,
                "diagrams_count": sum(1 for c in chunks if c.get("unit_type") == "diagram"),
                "charts_count": sum(1 for c in chunks if c.get("unit_type") == "chart"),
                "equations_count": sum(1 for c in chunks if c.get("unit_type") == "equation"),
                "ocr_pages_count": sum(1 for p in pages_status if p.get("tier") == "tier1_ocr"),
                "extraction_methods": methods_counts,
                "avg_confidence": round(sum(confs_all) / len(confs_all), 4) if confs_all else 0.0,
                "failed_pages": failed_pages,
                "status": overall,
                "pages": pages_status,
            })
        finally:
            pdf_doc.close()
    except Exception as exc:
        logger.warning(f"[ToolRegistry] PyMuPDF parse failed on '{resolved}': {exc}")
        record_ingest_manifest(resolved, {
            "sha256": doc_sha256,
            "extractor_version": EXTRACTOR_VERSION,
            "page_count": 0,
            "chunks_count": 0,
            "failed_pages": [],
            "status": "failed",
            "error": str(exc),
            "pages": [],
        })

    if chunks:
        with _PDF_CACHE_LOCK:
            if cache_key in _PDF_CHUNK_CACHE:
                _PDF_CHUNK_CACHE.move_to_end(cache_key)
            else:
                if len(_PDF_CHUNK_CACHE) >= _MAX_PDF_CACHE_ENTRIES:
                    _PDF_CHUNK_CACHE.popitem(last=False)
            if compute_file_sha256(resolved) != expected_sha256:
                return []
            _PDF_CHUNK_CACHE[cache_key] = deepcopy(chunks)
    return chunks


def read_pdf_page_tool(pdf_path: Optional[str], page_number: int = 1) -> str:
    """Reads the full text of a specific page (1-indexed) from the selected PDF."""
    chunks = load_or_parse_selected_pdf(pdf_path)
    if not chunks:
        return f"Không tìm thấy tài liệu PDF tại đường dẫn: {pdf_path}"
    page_chunks = [c["text"] for c in chunks if int(c.get("page_no", 1)) == int(page_number)]
    if not page_chunks:
        max_page = max((int(c.get("page_no", 1)) for c in chunks), default=1)
        return f"Trang {page_number} không có nội dung (Tài liệu có tối đa {max_page} trang)."
    return f"[Trang {page_number}]:\n" + "\n\n".join(page_chunks)


def extract_table_or_equations_tool(pdf_path: Optional[str], page_number: int = 1) -> str:
    """Extracts structured Markdown tables and mathematical equations from a specific PDF page."""
    if not pdf_path or not os.path.exists(str(pdf_path)):
        return "Không có đường dẫn PDF hợp lệ để trích xuất bảng hoặc công thức."
    try:
        import fitz

        doc = fitz.open(str(pdf_path))
        try:
            if page_number < 1 or page_number > len(doc):
                return f"Số trang {page_number} nằm ngoài phạm vi tài liệu (1..{len(doc)})."
            page = doc[page_number - 1]
            sections: list[str] = []
            doc_stem = Path(str(pdf_path)).stem
            sharded_tabs = extract_page_tables_sharded(
                page,
                doc_title=doc_stem,
                doc_sha256="",
                page_no=page_number,
                resolved=str(pdf_path),
                section_title="",
            )
            for idx, tchunk in enumerate(sharded_tabs, start=1):
                sections.append(f"### Bảng {idx} (Trang {page_number})\n{tchunk['text']}")

            eq_chunks = extract_page_equations_2d(
                page,
                doc_title=doc_stem,
                doc_sha256="",
                page_no=page_number,
                resolved=str(pdf_path),
                section_title="",
            )
            if not eq_chunks:
                raw_text = _reconstruct_broken_pdf_equations(_extract_page_text_layout_aware(page))
                eq_chunks = _extract_page_equation_chunks(
                    raw_text,
                    doc_title=doc_stem,
                    page_no=page_number,
                    resolved=str(pdf_path),
                    section_title="",
                )
            if eq_chunks:
                eq_lines = []
                for idx, c in enumerate(eq_chunks, start=1):
                    latex_part = f" | LaTeX: `${c['latex']}$`" if c.get("latex") and c.get("latex") != c.get("equation") else ""
                    bbox_part = f" | BBox: `{c['bbox']}`" if c.get("bbox") else ""
                    eq_lines.append(
                        f"- **Công thức {idx}:** `{c['equation']}`{latex_part}{bbox_part}\n  *Ngữ cảnh:* {c['text']}"
                    )
                sections.append(f"### Công thức / Biểu thức Toán học (Trang {page_number})\n" + "\n".join(eq_lines))

            if not sections:
                return f"Không phát hiện bảng biểu hoặc công thức toán học trên trang {page_number}."
            return "\n\n".join(sections)
        finally:
            doc.close()
    except Exception as exc:
        return f"Lỗi trích xuất bảng biểu/công thức: {exc}"


def _safe_pow(base: float, exp: float) -> float:
    """Safe power calculation strictly bounded to avoid CPU/RAM exhaustion DoS."""
    if abs(exp) > 100:
        raise ValueError(f"Số mũ {exp} vượt quá giới hạn an toàn (tối đa 100).")
    if abs(base) > 1e6 and exp > 10:
        raise ValueError("Cơ số và số mũ quá lớn, có nguy cơ gây tràn tài nguyên.")
    try:
        res = operator.pow(base, exp)
        if math.isinf(res) or math.isnan(res):
            raise OverflowError("Kết quả lũy thừa vượt quá giá trị số thực.")
        return float(res)
    except OverflowError:
        raise OverflowError("Phép tính lũy thừa gây tràn số học.")


_SAFE_OPS: dict[type, Callable[..., Any]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: _safe_pow,
    ast.Mod: operator.mod,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}


def safe_math_eval(expression: str) -> str:
    """
    Safely evaluates mathematical & scientific expressions (sum, diff, percentage, ratio,
    exponents, log/ln/exp/sqrt/trig, constants pi/e) without eval().
    """
    safe_constants = {
        "pi": math.pi,
        "e": math.e,
    }
    safe_funcs: dict[str, Callable[..., Any]] = {
        "round": lambda val, ndigits=0: round(float(val), int(ndigits)),
        "abs": abs,
        "min": min,
        "max": max,
        "sqrt": math.sqrt,
        "log": math.log,
        "ln": math.log,
        "log10": math.log10,
        "log2": math.log2,
        "exp": math.exp,
        "sin": math.sin,
        "cos": math.cos,
        "tan": math.tan,
        "pow": _safe_pow,
    }

    def _eval_node(node: ast.AST) -> float:
        if isinstance(node, ast.Expression):
            return _eval_node(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return float(node.value)
        if isinstance(node, ast.Num):  # Python 3.7 compat
            return float(node.n)  # type: ignore[arg-type]
        if isinstance(node, ast.Name) and node.id in safe_constants:
            return float(safe_constants[node.id])
        if isinstance(node, ast.BinOp) and type(node.op) in _SAFE_OPS:
            return float(_SAFE_OPS[type(node.op)](_eval_node(node.left), _eval_node(node.right)))
        if isinstance(node, ast.UnaryOp) and type(node.op) in _SAFE_OPS:
            return float(_SAFE_OPS[type(node.op)](_eval_node(node.operand)))
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            fn_name = node.func.id
            args = [_eval_node(a) for a in node.args]
            if fn_name in safe_funcs:
                return float(safe_funcs[fn_name](*args))
        raise ValueError(f"Biểu thức không được phép: {ast.dump(node)}")

    try:
        clean_expr = (
            expression.strip()
            .replace("−", "-")
            .replace("×", "*")
            .replace("⋅", "*")
            .replace("^", "**")
            .replace("%", "/100.0")
        )
        tree = ast.parse(clean_expr, mode="eval")
        result = _eval_node(tree)
        return f"{result:.6g}"
    except Exception as exc:
        return f"MathError: {exc}"


def get_gemini_tool_declarations() -> list[dict[str, Any]]:
    """Returns OpenAI / Gemini compatible tool schemas for L3-L4 ReAct agents."""
    return [
        {
            "name": "search_selected_doc",
            "description": "Tìm kiếm đoạn văn bản trong tài liệu PDF người dùng đang chọn theo câu truy vấn.",
            "parameters": {
                "type": "OBJECT",
                "properties": {
                    "query": {"type": "STRING", "description": "Câu truy vấn tìm kiếm cụ thể."},
                    "top_k": {"type": "INTEGER", "description": "Số lượng đoạn văn cần lấy (mặc định 5)."},
                },
                "required": ["query"],
            },
        },
        {
            "name": "read_pdf_page",
            "description": "Đọc toàn văn nội dung của một trang cụ thể trong tài liệu PDF đang chọn.",
            "parameters": {
                "type": "OBJECT",
                "properties": {
                    "page_number": {"type": "INTEGER", "description": "Số trang PDF cần đọc (bắt đầu từ 1)."},
                },
                "required": ["page_number"],
            },
        },
        {
            "name": "extract_table_or_equations",
            "description": "Trích xuất bảng số liệu hoặc công thức từ một trang PDF cụ thể dưới dạng Markdown.",
            "parameters": {
                "type": "OBJECT",
                "properties": {
                    "page_number": {"type": "INTEGER", "description": "Số trang PDF chứa bảng biểu."},
                },
                "required": ["page_number"],
            },
        },
        {
            "name": "python_math_eval",
            "description": "Tính toán biểu thức toán học chính xác (tỷ lệ %, tổng, hiệu, trung bình).",
            "parameters": {
                "type": "OBJECT",
                "properties": {
                    "expression": {"type": "STRING", "description": "Biểu thức số học hợp lệ, ví dụ '(125 - 100) / 100 * 100'."},
                },
                "required": ["expression"],
            },
        },
    ]
