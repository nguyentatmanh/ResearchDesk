# -*- coding: utf-8 -*-
"""
Strict Scientific Evaluation Metrics for Academic Multi-Agent RAG.

Key Corrections over Legacy Metrics:
1. Strict Citation F1:
   - Eliminates artificial inflation (tp = 0.85 * len(cited_set)).
   - Enforces true document/chunk-level intersection between citations and relevant evidence.
2. Strict Abstention Accuracy:
   - For adversarial/unanswerable traps: True 1.0 only if the agent explicitly refuses/abstains.
     Fabricating answers or blabbering irrelevant text receives 0.0.
   - For answerable queries: 1.0 if the agent provides a grounded response; 0.0 if it incorrectly abstains.
3. Strict Groundedness:
   - Requires claims to be supported by specific cited chunks (precision grounding),
     not just 2 coincidental tokens anywhere in the entire multi-page context.
   - Zero tolerance for fabricated numbers, percentages, or years.
"""

import math
import os
import re
from typing import Dict, Any, List, Optional, Sequence, Set, Tuple

from core.claim_semantics import (
    _EXPLICIT_PCT_METRIC_TAG_RE,
    _has_self_contradictory_numeric_direction,
    _operands_have_conflicting_splits,
    _quantity_grounded_in_source,
    check_math_and_domain_consistency,
    check_sentence_entailment_guards,
    extract_directed_entity_pairs,
    extract_entity_quantity_bindings,
    extract_structured_quantities,
    infer_and_bind_derived_claim,
    verify_derived_claim,
)
from core.verifier import check_entity_value_binding, check_table_cell_binding
from eval.three_layer_evaluator import (
    check_polarity_alignment,
    expand_cross_lingual_tokens,
    extract_canonical_greater_pairs,
    extract_quantities,
    has_refusal_phrasing,
    normalize_pdf_ligatures,
    normalize_word_numbers,
    parse_canonical_number,
)


_STRICT_ABSTENTION_PATTERNS = [
    r"không\s+(?:được\s+|hoàn\s+toàn\s+)*(?:đề\s+cập|nêu|nhắc\s+(?:đến|tới))",
    r"không\s+tìm\s+thấy",
    r"không\s+có\s+(?:thông\s+tin|dữ\s+liệu|bằng\s+chứng)",
    r"(?:không|chưa)\s+đủ\s+bằng\s+chứng",
    r"chưa\s+có\s+dữ\s+liệu",
    r"tài\s+liệu.*không.*(?:đề\s+cập|chứa|nêu|cung\s+cấp)",
    r"insufficient evidence",
    r"not mentioned",
    r"does not mention",
    r"not found in the provided",
    r"no information",
    r"cannot be determined",
]

_STOPWORDS = {
    "và", "của", "cho", "với", "như", "thế", "nào", "được", "khi", "là", "gì",
    "các", "những", "này", "đó", "trong", "để", "có", "từ", "về", "theo",
    "tại", "bởi", "ra", "vào", "lại", "đến", "sẽ", "đã", "đang", "một",
    "the", "and", "for", "with", "from", "this", "that", "are", "was",
    "were", "been", "have", "has", "had", "which", "what", "where", "took", "it",
}


def is_strict_abstention(answer: str) -> bool:
    """Strictly checks if the response is an explicit refusal/abstention."""
    if not answer or not answer.strip():
        return False
    if has_refusal_phrasing(answer):
        return True
    lower = answer.lower()
    for pat in _STRICT_ABSTENTION_PATTERNS:
        if re.search(pat, lower):
            return True
    return False


_CODE_SPAN_RE = re.compile(
    r"```[\s\S]*?(?:```|\Z)|~~~[\s\S]*?(?:~~~|\Z)|`[^`\n]+`"
)
_INLINE_CITATION_BRACKET_RE = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\](?!\()")
_ESCAPED_OR_RANGE_REF_RE = re.compile(r"\\?\[\d+(?:\s*(?:,|–|-|—)\s*\d+)*\]")
_ESCAPED_CITATION_UNESCAPE_RE = re.compile(r"\\(\[\d+(?:\s*(?:,|–|-|—)\s*\d+)*\])")


def _mask_code_blocks(text: str) -> str:
    """Masks fenced and inline Markdown code blocks while preserving exact character offsets & newlines."""
    if not text:
        return ""
    return _CODE_SPAN_RE.sub(lambda m: re.sub(r"[^\n]", " ", m.group(0)), text)


def _is_escaped_bracket(text: str, bracket_pos: int) -> bool:
    """True when `text[bracket_pos]` is preceded by an odd number of consecutive backslashes."""
    bs = 0
    idx = bracket_pos - 1
    while idx >= 0 and text[idx] == "\\":
        bs += 1
        idx -= 1
    return (bs % 2) == 1


def extract_inline_citation_indices(text: str) -> List[int]:
    """
    Shared strict citation parser extracting 1-based inline system citation indices (`[1]`, `[1, 2]`)
    while ignoring:
      - Fenced/inline Markdown code spans (e.g. `` `arr[1]` ``),
      - Backslash-escaped upstream paper references with odd backslash parity (e.g. `\\[24]`, `\\[24, 25]`),
      - Markdown links (`[1](https://...)`).
    """
    if not text:
        return []
    masked = _mask_code_blocks(text)
    indices: List[int] = []
    for m in _INLINE_CITATION_BRACKET_RE.finditer(masked):
        if _is_escaped_bracket(masked, m.start()):
            continue
        for part in m.group(1).split(","):
            tok = part.strip()
            if tok.isdigit():
                indices.append(int(tok))
    return indices


def strip_inline_citations(text: str, *, repl: str = " ") -> str:
    """Removes only unescaped inline system citations outside code spans, preserving escaped source refs."""
    if not text:
        return ""
    masked = _mask_code_blocks(text)
    parts: List[str] = []
    last = 0
    for m in _INLINE_CITATION_BRACKET_RE.finditer(masked):
        if _is_escaped_bracket(masked, m.start()):
            continue
        parts.append(text[last:m.start()])
        parts.append(repl)
        last = m.end()
    parts.append(text[last:])
    return "".join(parts)


def unescape_source_citations(text: str) -> str:
    """Converts Writer-escaped upstream paper references (`\\[24]` -> `[24]`) after system citations are parsed."""
    if not text:
        return ""
    masked = _mask_code_blocks(text)
    parts: List[str] = []
    last = 0
    for m in _ESCAPED_CITATION_UNESCAPE_RE.finditer(masked):
        # Unescape only when backslash parity before '[' is odd (m.start() is the escaping backslash)
        if _is_escaped_bracket(masked, m.start() + 1):
            parts.append(text[last:m.start()])
            parts.append(m.group(1))
            last = m.end()
    parts.append(text[last:])
    return "".join(parts)


def split_answer_sentences_preserving_citations(answer: str) -> List[str]:
    """
    Splits an answer into claim sentences while keeping trailing unescaped system citations
    attached to their sentence (`28.4. [1] [2]` -> `28.4.[1][2]`) and ignoring escaped upstream
    references (`\\[24]`) and code blocks.
    """
    clean_ans = normalize_pdf_ligatures(re.sub(r"<think>.*?</think>", "", answer or "", flags=re.DOTALL))
    if not clean_ans.strip():
        return []

    masked = _mask_code_blocks(clean_ans)
    # 1. Attach trailing unescaped system citations immediately following sentence punctuation
    attach_parts: List[str] = []
    pos = 0
    n = len(clean_ans)
    while pos < n:
        if masked[pos] in ".!?" and pos + 1 < n and masked[pos + 1] in " \t":
            ws_end = pos + 1
            while ws_end < n and masked[ws_end] in " \t":
                ws_end += 1
            # Greedily match 1+ consecutive unescaped system citations
            scan = ws_end
            cites: List[str] = []
            while scan < n:
                m_c = _INLINE_CITATION_BRACKET_RE.match(masked, scan)
                if not m_c or _is_escaped_bracket(masked, m_c.start()):
                    break
                cites.append(clean_ans[m_c.start():m_c.end()])
                scan = m_c.end()
                ws_next = scan
                while ws_next < n and masked[ws_next] in " \t":
                    ws_next += 1
                # Peek if another real citation follows
                m_peek = _INLINE_CITATION_BRACKET_RE.match(masked, ws_next)
                if m_peek and not _is_escaped_bracket(masked, m_peek.start()):
                    scan = ws_next
                else:
                    break
            if cites:
                attach_parts.append(clean_ans[pos])
                attach_parts.extend(cites)
                pos = scan
                continue
        attach_parts.append(clean_ans[pos])
        pos += 1

    attached = "".join(attach_parts)
    masked_att = _mask_code_blocks(attached)

    # 2. Split on newlines or sentence punctuation (+ optional attached real citations) + whitespace outside code spans
    raw_segments: List[str] = []
    seg_start = 0
    i = 0
    m_len = len(attached)
    while i < m_len:
        if masked_att[i] == "\n":
            raw_segments.append(attached[seg_start:i])
            while i < m_len and masked_att[i] == "\n":
                i += 1
            seg_start = i
            continue
        if masked_att[i] in ".!?":
            j = i + 1
            while j < m_len:
                m_c = _INLINE_CITATION_BRACKET_RE.match(masked_att, j)
                if m_c and not _is_escaped_bracket(masked_att, m_c.start()):
                    j = m_c.end()
                else:
                    break
            if j < m_len and masked_att[j] in " \t":
                # Avoid splitting on decimal numbers like 14.89 or abbreviations with digits
                if masked_att[i] == "." and i > 0 and masked_att[i - 1].isdigit() and j == i + 1 and (i + 1 < m_len and masked_att[i + 1].isdigit()):
                    i += 1
                    continue
                raw_segments.append(attached[seg_start:j])
                while j < m_len and masked_att[j] in " \t":
                    j += 1
                seg_start = j
                i = j
                continue
        i += 1
    if seg_start < m_len:
        raw_segments.append(attached[seg_start:])

    raw_sents: List[str] = []
    for seg in raw_segments:
        s_clean = seg.strip()
        if not s_clean or s_clean.startswith("#") or set(s_clean) <= {"-", "=", "*"}:
            continue
        s_no_cite = strip_inline_citations(s_clean, repl="").strip()
        if len(s_no_cite) >= 2:
            raw_sents.append(s_clean)
    return raw_sents


def extract_numbers_and_years_strict(text: str) -> List[str]:
    """Extract normalized numbers, comma-thousands integers, percentages, decimals, and 4-digit years."""
    cleaned = normalize_pdf_ligatures(text or "")
    cleaned = strip_inline_citations(cleaned, repl=" ")
    cleaned = _ESCAPED_OR_RANGE_REF_RE.sub(" ", cleaned)
    cleaned = re.sub(r"(?i)\b(?:trang|page|mục|section|hình|figure|table|bảng)\s*\d+\b", " ", cleaned)
    cleaned = re.sub(r"\b\d{4}\.\d{4,5}(?:v\d+)?\b", " ", cleaned)
    raw_nums = re.findall(r"\b(?:\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:[.,]\d+)?)%?\b", cleaned)
    normalized: List[str] = []
    for n in raw_nums:
        pct = "%" if n.endswith("%") else ""
        core = n[:-1] if pct else n
        try:
            _, canon = parse_canonical_number(core)
            norm = f"{canon}{pct}"
        except ValueError:
            norm = n.replace(",", ".")
        if len(norm) == 1 and norm.isdigit():
            continue
        if norm not in normalized:
            normalized.append(norm)
    return normalized


def _numeric_variants_for_match(num: str) -> Set[str]:
    """Builds exact + thousands-equivalent variants (e.g. `10.000` <-> `10000`) while keeping decimals strict."""
    base = num.rstrip("%")
    variants = {num, base, num.replace(".", ","), base.replace(".", ",")}
    if re.fullmatch(r"[1-9]\d{0,2}\.\d{3}", base):
        variants.add(base.replace(".", ""))
    if re.fullmatch(r"[1-9]\d{3,5}", base):
        variants.add(f"{base[:-3]}.{base[-3:]}")
    return variants


def _select_polarity_reference_sentence(claim_sent: str, ctx_sentences: List[str]) -> str:
    """
    Matches `claim_sent` to its closest supporting sentence in a multi-page context so that an unrelated
    negation on page 5 ('does not add inference latency') never false-rejects a positive claim on page 1,
    while true inversions ('It is false that treatment works.' vs 'Treatment works.') still fail cleanly.
    """
    if len(ctx_sentences) <= 1:
        return ctx_sentences[0] if ctx_sentences else ""
    s_toks = expand_cross_lingual_tokens(claim_sent) - _STOPWORDS
    s_nums = set(extract_numbers_and_years_strict(normalize_word_numbers(claim_sent)))
    best_sent = ctx_sentences[0]
    best_score = -1.0
    for cs in ctx_sentences:
        c_toks = expand_cross_lingual_tokens(cs) - _STOPWORDS
        ov = len(s_toks & c_toks)
        c_nums = set(extract_numbers_and_years_strict(normalize_word_numbers(cs)))
        num_ov = len(s_nums & c_nums) if s_nums else 0
        score = ov + 2.5 * num_ov
        if score > best_score:
            best_score = score
            best_sent = cs
    return best_sent


_KNOWN_DOC_EXTENSIONS = {".pdf", ".txt", ".md", ".json", ".jsonl"}
_THOUSANDS_GROUPED_RE = re.compile(r"^[1-9]\d{0,2}(?:[.,]\d{3})+$")
_PLAIN_THOUSANDS_RE = re.compile(r"^[1-9]\d{3,}$")
_DECIMAL_NUMBER_RE = re.compile(r"^\d+[.,]\d+$")


def _normalize_doc_key(doc_id: Any) -> str:
    """
    Normalizes document identifiers while stripping ONLY real document file extensions
    (`.pdf`, `.txt`, `.md`, `.json`, `.jsonl`) so dotted IDs such as arXiv IDs
    (`2301.11111` vs `2301.22222`) remain completely distinct.
    """
    raw = str(doc_id or "").strip().lower()
    if not raw:
        return ""
    base = os.path.basename(raw.replace("\\", "/"))
    stem, ext = os.path.splitext(base)
    key = stem if (ext in _KNOWN_DOC_EXTENSIONS and stem) else base
    # Strip deterministic content-hash disambiguation suffix (`__<8hex>`) when comparing against filename-based gold keys
    key = re.sub(r"__[0-9a-f]{8}$", "", key)
    return key


_INLINE_LATEX_MATH_RE = re.compile(r"\$([^$\n]+)\$")
_DIGIT_MULT_RE = re.compile(r"(?<=\d)\s*(?:\\times|[×xX*])\s*(?=\d)")


def _normalize_math_notation(text: str) -> str:
    """Normalizes common LaTeX/Unicode math notations (e.g. `$(3\\times 3)$` <-> `3*3`, `\\%` <-> `%`)."""
    s = normalize_pdf_ligatures(str(text or ""))
    s = _INLINE_LATEX_MATH_RE.sub(r" \1 ", s)
    s = s.replace(r"\%", "%").replace(r"\pm", "±").replace(r"\approx", "≈")
    s = s.replace(r"\leq", "≤").replace(r"\le", "≤").replace(r"\geq", "≥").replace(r"\ge", "≥")
    s = s.replace(r"\,", " ").replace(r"\;", " ").replace(r"\ ", " ")
    s = _DIGIT_MULT_RE.sub("x", s)
    return s


def _keyword_match_variants(keyword: str) -> List[str]:
    norm = " ".join(_normalize_math_notation(keyword).casefold().split())
    if not norm:
        return []
    variants: List[str] = [norm]
    # Handle trailing percent sign cleanly when building numeric format variants
    pct = "%" if norm.endswith("%") else ""
    core = norm[:-1].strip() if pct else norm
    if _THOUSANDS_GROUPED_RE.fullmatch(core):
        plain = core.replace(",", "").replace(".", "")
        for cand in (plain, core.replace(",", "."), core.replace(".", ",")):
            v = f"{cand}{pct}"
            if v not in variants:
                variants.append(v)
    elif _PLAIN_THOUSANDS_RE.fullmatch(core) and len(core) <= 9:
        # e.g. "10000" -> "10,000", "10.000"
        grouped_comma = f"{int(core):,}"
        for cand in (grouped_comma, grouped_comma.replace(",", ".")):
            v = f"{cand}{pct}"
            if v not in variants:
                variants.append(v)
    elif _DECIMAL_NUMBER_RE.fullmatch(core):
        # Accept Vietnamese/English decimal separator (14.6 <-> 14,6) without stripping the decimal point!
        swapped = core.replace(".", ",") if "." in core else core.replace(",", ".")
        v = f"{swapped}{pct}"
        if v not in variants:
            variants.append(v)
    return variants


def keyword_matches_text(keyword: str, text: str) -> bool:
    """
    Strict token- and numeric-boundary keyword matcher:
      - Prevents `"14.6"` from matching `"114.6 ms"`, `"14.65 ms"`, or `"146"`.
      - Prevents `"14"` from matching `"14.6"`.
      - Supports ligature normalization, thousands-grouped equivalents (`10,000` <-> `10.000` <-> `10000`),
        and decimal separator variants (`14.6` <-> `14,6`).
    """
    variants = _keyword_match_variants(keyword)
    if not variants:
        return False
    norm_text = " ".join(_normalize_math_notation(text).casefold().split())
    if not norm_text:
        return False
    for cand in variants:
        left_guard = r"(?<![0-9a-zA-ZÀ-ỹ_])"
        if cand[0].isdigit():
            left_guard = r"(?<![0-9a-zA-ZÀ-ỹ_])(?<!\d[.,])"
        right_guard = r"(?![0-9a-zA-ZÀ-ỹ_])"
        if cand[-1].isdigit():
            right_guard = r"(?![0-9a-zA-ZÀ-ỹ_])(?![.,]\d)"
        pattern = left_guard + re.escape(cand) + right_guard
        if re.search(pattern, norm_text):
            return True
    return False


def _unit_identity_key(u: Dict[str, Any]) -> Tuple[str, int, str]:
    doc_k = _normalize_doc_key(u.get("doc_id") or u.get("title") or u.get("source_path"))
    try:
        page_k = int(u.get("page_no") if u.get("page_no") is not None else u.get("page", 1))
    except (TypeError, ValueError):
        page_k = 1
    uid = str(u.get("id") or u.get("unit_id") or u.get("chunk_id") or "").strip()
    if uid:
        return (doc_k, page_k, f"id:{uid}")
    txt_head = " ".join(normalize_pdf_ligatures(str(u.get("text") or u.get("content") or "")).split())[:100].lower()
    return (doc_k, page_k, f"txt:{txt_head}")


def _norm_bbox_key(raw_bbox: Any) -> Optional[Tuple[float, float, float, float]]:
    """Normalizes a 4-element `[x0, y0, x1, y1]` bounding box to match `report_builder.citation_region_key`."""
    if not isinstance(raw_bbox, (list, tuple)) or len(raw_bbox) < 4:
        return None
    try:
        x0, y0, x1, y1 = (float(raw_bbox[0]), float(raw_bbox[1]), float(raw_bbox[2]), float(raw_bbox[3]))
    except (TypeError, ValueError):
        return None
    if x1 <= x0 or y1 <= y0:
        return None
    return (round(x0, 1), round(y0, 1), round(x1, 1), round(y1, 1))


def _merge_slot_units(items: List[Dict[str, Any]], *, r_text: str = "") -> Dict[str, Any]:
    """Merges one or more evidence spans mapped to the same `ref_id` without losing sibling quotes."""
    base = dict(items[0])
    seen_texts: List[str] = []
    for u in items:
        t = str(u.get("text") or u.get("quote") or u.get("content") or "").strip()
        if t and t not in seen_texts:
            seen_texts.append(t)
    merged_text = "\n".join(seen_texts)
    if r_text and len(r_text) > len(merged_text):
        merged_text = r_text
    base["text"] = merged_text
    return base


def _resolve_citation_slots(
    evidence_list: Sequence[Dict[str, Any]],
    references: Optional[Sequence[Dict[str, Any]]] = None,
) -> Dict[int, Dict[str, Any]]:
    """
    Resolves 1-based inline citation markers `[1]..[K]` into evidence unit dicts.
    When Writer's explicit `references` bibliography is supplied, ONLY indices declared in
    `references` are valid citation targets (trailing uncited units in `evidence_list` are
    never accidentally addressable as `[K+1]`).
    Matches by `(evidence_id/unit_id)` -> `(doc_id, page_no, bbox)` (merging all sibling spans
    sharing that exact region key just like `report_builder.build_citation_references`) ->
    `(doc_id, page_no, preview)` -> legacy page-level fallback.
    """
    ev_dicts = [u for u in (evidence_list or []) if isinstance(u, dict)]
    if references is None:
        return {idx: u for idx, u in enumerate(ev_dicts, 1)}

    ref_dicts = [r for r in references if isinstance(r, dict)]
    if not ref_dicts:
        return {}

    ev_meta: List[Tuple[str, int, Optional[Tuple[float, float, float, float]], str]] = []
    for u in ev_dicts:
        u_doc = _normalize_doc_key(u.get("doc_id") or u.get("document_id") or u.get("title") or u.get("source_path"))
        try:
            u_page = int(u.get("page_no") if u.get("page_no") is not None else u.get("page", 1))
        except (TypeError, ValueError):
            u_page = 1
        u_bbox = _norm_bbox_key(u.get("bbox"))
        u_txt_norm = " ".join(
            normalize_pdf_ligatures(str(u.get("text") or u.get("quote") or u.get("content") or "")).split()
        ).casefold()
        ev_meta.append((u_doc, u_page, u_bbox, u_txt_norm))

    slots: Dict[int, Dict[str, Any]] = {}
    used_ev: Set[int] = set()
    for pos, ref in enumerate(ref_dicts, 1):
        try:
            ref_id = int(ref.get("ref_id") or ref.get("id") or pos)
        except (TypeError, ValueError):
            ref_id = pos
        if ref_id < 1:
            continue
        r_uid = str(ref.get("evidence_id") or ref.get("unit_id") or ref.get("chunk_id") or "").strip()
        r_doc = _normalize_doc_key(ref.get("doc_id") or ref.get("document_id") or ref.get("title") or ref.get("source_path"))
        r_page_raw = ref.get("page_no") if ref.get("page_no") is not None else ref.get("page")
        try:
            r_page: Optional[int] = int(r_page_raw) if r_page_raw is not None else None
        except (TypeError, ValueError):
            r_page = None
        r_bbox = _norm_bbox_key(ref.get("bbox"))
        r_text = str(ref.get("text") or ref.get("content") or "").strip()
        r_preview = str(ref.get("preview") or "").strip()
        r_preview_norm = " ".join(normalize_pdf_ligatures(r_preview).split()).casefold()

        matched_indices: List[int] = []

        # 1. Exact ID match (plus sibling spans sharing the same region bbox when present)
        if r_uid:
            for e_idx, u in enumerate(ev_dicts):
                u_ids = {
                    str(u.get(k) or "").strip()
                    for k in ("id", "unit_id", "chunk_id", "source_unit_id")
                    if str(u.get(k) or "").strip()
                }
                if r_uid in u_ids:
                    matched_indices.append(e_idx)
                    used_ev.add(e_idx)
                    if r_bbox is not None and r_doc:
                        for sib_idx, (s_doc, s_page, s_bbox, _) in enumerate(ev_meta):
                            if sib_idx != e_idx and s_doc == r_doc and (r_page is None or s_page == r_page) and s_bbox == r_bbox:
                                matched_indices.append(sib_idx)
                                used_ev.add(sib_idx)
                    break

        # 2. Exact (doc_id, page_no, bbox) match — mirrors `report_builder.citation_target_key`
        if not matched_indices and r_doc and r_bbox is not None:
            for e_idx, (u_doc, u_page, u_bbox, _) in enumerate(ev_meta):
                if u_doc == r_doc and (r_page is None or u_page == r_page) and u_bbox == r_bbox:
                    matched_indices.append(e_idx)
                    used_ev.add(e_idx)

        # 3. Preview anchor match on (doc_id, page_no)
        if not matched_indices and r_doc and len(r_preview_norm) >= 20:
            probe = r_preview_norm[:64]
            for e_idx, (u_doc, u_page, u_bbox, u_txt_norm) in enumerate(ev_meta):
                if e_idx in used_ev:
                    continue
                if u_doc == r_doc and (r_page is None or u_page == r_page) and probe in u_txt_norm:
                    matched_indices.append(e_idx)
                    used_ev.add(e_idx)
                    if u_bbox is not None:
                        for sib_idx, (s_doc, s_page, s_bbox, _) in enumerate(ev_meta):
                            if sib_idx != e_idx and s_doc == r_doc and s_page == u_page and s_bbox == u_bbox:
                                matched_indices.append(sib_idx)
                                used_ev.add(sib_idx)
                    break

        # 4. Legacy page-only fallback (when `bbox` is absent on ref or units)
        if not matched_indices and r_doc:
            if r_bbox is None:
                # Legacy `bbox=None` spans on the same `(doc_id, page)` share a single `ref_id`
                for e_idx, (u_doc, u_page, u_bbox, _) in enumerate(ev_meta):
                    if e_idx in used_ev:
                        continue
                    if u_doc == r_doc and (r_page is None or u_page == r_page) and u_bbox is None:
                        matched_indices.append(e_idx)
                        used_ev.add(e_idx)
            if not matched_indices:
                for e_idx, (u_doc, u_page, _, _) in enumerate(ev_meta):
                    if e_idx in used_ev:
                        continue
                    if u_doc == r_doc and (r_page is None or u_page == r_page):
                        matched_indices.append(e_idx)
                        used_ev.add(e_idx)
                        break

        if matched_indices:
            slots[ref_id] = _merge_slot_units([ev_dicts[i] for i in matched_indices], r_text=r_text)
        else:
            slots[ref_id] = {
                "id": r_uid or f"ref_{ref_id}",
                "doc_id": ref.get("doc_id") or ref.get("document_id") or ref.get("title") or "",
                "page_no": r_page if r_page is not None else 1,
                "text": r_text or r_preview,
            }
    return slots


def compute_strict_citation_f1(
    answer: str,
    evidence_list: List[Dict[str, Any]],
    gold_keywords: List[str],
    *,
    is_unanswerable: bool = False,
    gold_sources: Optional[Sequence[Tuple[str, int]]] = None,
    references: Optional[Sequence[Dict[str, Any]]] = None,
) -> Tuple[float, float, float]:
    """
    Computes strict Citation Precision, Recall, and F1.
    - Penalizes out-of-range citation markers (e.g., [999], [0]) as false positives in Precision.
    - When Writer's `references` is provided, resolves `[k]` strictly against those declared references
      while keeping Recall grounded over all relevant evidence items.
    - Separates unanswerable/abstention queries (`is_unanswerable=True`) from answerable queries:
      an answerable query with empty evidence or no relevant retrieved evidence scores 0.0, not 1.0.
    - Optionally accepts `gold_sources` as `(doc_id, page_no)` pairs so Recall reflects retrieval misses.
    Returns (precision, recall, f1).
    """
    cited_indices = extract_inline_citation_indices(answer or "")
    all_cited_set: Set[int] = set(cited_indices)

    if is_unanswerable:
        if all_cited_set:
            return (0.0, 0.0, 0.0)
        return (1.0, 1.0, 1.0) if is_strict_abstention(answer) else (0.0, 0.0, 0.0)

    slot_map = _resolve_citation_slots(evidence_list, references)
    if (not evidence_list and not slot_map) or not all_cited_set:
        return (0.0, 0.0, 0.0)

    valid_cited_set = {i for i in all_cited_set if i in slot_map}

    if gold_sources:
        normalized_gold: Set[Tuple[str, int]] = set()
        for doc_ref, page_ref in gold_sources:
            try:
                page_int = int(page_ref)
            except (TypeError, ValueError):
                continue
            doc_key = _normalize_doc_key(doc_ref)
            if doc_key:
                normalized_gold.add((doc_key, page_int))
        if not normalized_gold:
            return (0.0, 0.0, 0.0)

        idx_to_gold_key: Dict[int, Tuple[str, int]] = {}
        for idx, ev in slot_map.items():
            ev_doc = _normalize_doc_key(ev.get("doc_id") or ev.get("title") or ev.get("source_path"))
            try:
                ev_page = int(ev.get("page_no") if ev.get("page_no") is not None else ev.get("page", 1))
            except (TypeError, ValueError):
                ev_page = 1
            key = (ev_doc, ev_page)
            if key in normalized_gold:
                idx_to_gold_key[idx] = key

        relevant_indices = set(idx_to_gold_key.keys())
        matched_cited = valid_cited_set & relevant_indices
        tp_precision = len(matched_cited)
        recalled_gold = {idx_to_gold_key[i] for i in matched_cited}

        precision = tp_precision / len(all_cited_set)
        recall = len(recalled_gold) / len(normalized_gold)
    else:
        # Find evidence chunks that strictly match at least one gold keyword (with numeric/token boundaries)
        cleaned_keywords = [
            kw.strip() for kw in (gold_keywords or [])
            if isinstance(kw, str) and (len(kw.strip()) > 1 or kw.strip().isdigit())
        ]
        if not cleaned_keywords:
            return (0.0, 0.0, 0.0)

        relevant_slot_indices: Set[int] = set()
        relevant_unit_keys: Set[Tuple[str, int, str]] = set()
        recalled_unit_keys: Set[Tuple[str, int, str]] = set()

        for idx, ev in slot_map.items():
            txt = str(ev.get("text") or ev.get("content") or "")
            if any(keyword_matches_text(kw, txt) for kw in cleaned_keywords):
                relevant_slot_indices.add(idx)
                uk = _unit_identity_key(ev)
                relevant_unit_keys.add(uk)
                if idx in valid_cited_set:
                    recalled_unit_keys.add(uk)

        # Include uncited relevant units from `evidence_list` in Recall denominator when `references` is narrower
        if references is not None:
            for ev in (evidence_list or []):
                if not isinstance(ev, dict):
                    continue
                txt = str(ev.get("text") or ev.get("content") or "")
                if any(keyword_matches_text(kw, txt) for kw in cleaned_keywords):
                    relevant_unit_keys.add(_unit_identity_key(ev))

        if not relevant_unit_keys:
            return (0.0, 0.0, 0.0)

        tp_precision = len(valid_cited_set & relevant_slot_indices)
        precision = tp_precision / len(all_cited_set)
        if references is None:
            recall = tp_precision / len(relevant_slot_indices)
        else:
            recall = len(recalled_unit_keys) / len(relevant_unit_keys)

    if precision + recall == 0:
        f1 = 0.0
    else:
        f1 = 2 * precision * recall / (precision + recall)

    return round(precision, 4), round(recall, 4), round(f1, 4)


_DERIVED_ARITHMETIC_CUE_RE = re.compile(
    r"(?:"
    r"\b(?:difference|exceeds?|outperforms?|higher\s+by|lower\s+by|greater\s+by|less\s+by|"
    r"margin|gap|spread|delta|gain|drop|increase|decrease|reduction|improvement|"
    r"percentage\s+points?|pp|times|factor|fold|relative|more\s+than|less\s+than|"
    r"chênh\s*lệch|hiệu\s*số|vượt|cao\s+hơn|thấp\s+hơn|lớn\s+hơn|nhỏ\s+hơn|"
    r"điểm\s+phần\s+trăm|tăng|giảm|gấp|lần|tỉ\s*lệ\s+giữa|tỷ\s*lệ\s+giữa|tương\s*đối)\b"
    r"|(?<!sharpe\s)(?<!sortino\s)(?<!calmar\s)(?<!aspect\s)(?<!odds\s)(?<!payout\s)"
    r"(?<!compression\s)(?<!signal-to-noise\s)(?<!snr\s)\bratio\s+of\b"
    r"|[+\-−]\s*\d"
    r")",
    re.IGNORECASE,
)
_DERIVED_RATIO_CUE_RE = re.compile(
    r"\b(?:times|factor|fold|lần|gấp|tỉ\s*lệ\s+giữa|tỷ\s*lệ\s+giữa)\b"
    r"|(?<!sharpe\s)(?<!sortino\s)(?<!calmar\s)(?<!aspect\s)(?<!odds\s)(?<!payout\s)"
    r"(?<!compression\s)(?<!signal-to-noise\s)(?<!snr\s)\bratio\s+of\b"
    r"|(?:\d\s*[x×]\b)",
    re.IGNORECASE,
)
_DERIVED_REL_PCT_CUE_RE = re.compile(
    r"\b(?:relative\s+(?:increase|decrease|change|gain|drop|improvement|reduction)|"
    r"tăng\s+tương\s+đối|giảm\s+tương\s+đối|phần\s+trăm\s+tương\s+đối|tương\s+đối)\b",
    re.IGNORECASE,
)
_METRIC_TAG_PATTERNS: Tuple[Tuple[str, re.Pattern], ...] = (
    ("sharpe", re.compile(r"\bsharpe(?:\s+ratio)?\b|hệ\s+số\s+sharpe", re.I)),
    ("return", re.compile(r"\b(?:annualized\s+return|cumulative\s+return|returns?|roi)\b|lợi\s+suất|tỷ\s+suất\s+sinh\s+lời", re.I)),
    ("accuracy", re.compile(r"\b(?:accuracy|exact\s+match|em|top-?\d+)\b|độ\s+chính\s+xác", re.I)),
    ("bleu", re.compile(r"\bbleu\b", re.I)),
    ("rouge", re.compile(r"\brouge(?:-?\w+)?\b", re.I)),
    ("f1", re.compile(r"\bf1(?:\s*score)?\b", re.I)),
    ("latency", re.compile(r"\b(?:latency|response\s+time|lead\s+time)\b|độ\s+trễ|thời\s+gian\s+đáp\s+ứng", re.I)),
    ("throughput", re.compile(r"\bthroughput\b|thông\s+lượng", re.I)),
    ("vram", re.compile(r"\b(?:vram|gpu\s+memory|peak\s+memory)\b|bộ\s+nhớ\s+gpu", re.I)),
    ("fid", re.compile(r"\bfid\b", re.I)),
    ("perplexity", re.compile(r"\b(?:perplexity|ppl)\b", re.I)),
    ("retention", re.compile(r"\b(?:capacity\s+retention|retention)\b|duy\s+trì\s+dung\s+lượng", re.I)),
    ("efficiency", re.compile(r"\b(?:round-?trip\s+efficiency|efficiency)\b|hiệu\s+suất", re.I)),
    ("capacity_factor", re.compile(r"\b(?:capacity\s+factor)\b|hệ\s+số\s+công\s+suất", re.I)),
    ("wake_loss", re.compile(r"\bwake\s+loss\b|tổn\s+thất\s+dòng\s+đuôi", re.I)),
    ("sensitivity", re.compile(r"\bsensitivity\b|độ\s+nhạy", re.I)),
    ("specificity", re.compile(r"\bspecificity\b|độ\s+đặc\s+hiệu", re.I)),
)


def _extract_metric_tags(text: str) -> Set[str]:
    if not text:
        return set()
    return {tag for tag, pat in _METRIC_TAG_PATTERNS if pat.search(text)}


def _extract_operand_metric_map(scoped_ctx: str) -> List[Tuple[float, str, Set[str]]]:
    """Associates each structured quantity occurrence in `scoped_ctx` with local clause metric tags."""
    out: List[Tuple[float, str, Set[str]]] = []
    if not scoped_ctx:
        return out
    # Split into fine clauses without breaking decimal numbers (e.g. `21.40%` or `1.38`) so
    # adjacent metrics in the same sentence ("Sharpe ratio of 1.38 and annualized return of 21.40%")
    # keep strictly separate metric tags!
    clauses = re.split(r"(?:(?<!\d)\.(?!\d)|[;!?\n])|\b(?:and|while|whereas|và|trong\s+khi)\b|,", scoped_ctx, flags=re.I)
    for cl in clauses:
        cl_str = cl.strip()
        if not cl_str:
            continue
        m_tags = _extract_metric_tags(cl_str)
        for qv, qu, _ in extract_structured_quantities(cl_str):
            out.append((qv, qu, m_tags))
    return out


def _operand_matches_sentence_metrics(
    val: float,
    unit: str,
    sent_metrics: Set[str],
    op_metric_map: List[Tuple[float, str, Set[str]]],
) -> bool:
    """
    When `sent_metrics` names specific metric(s) (e.g. `{'sharpe'}`), verifies that an operand
    `(val, unit)` actually belongs to one of those metrics in `scoped_ctx` (rejecting e.g.
    annualized return `21.40%` when the sentence asks about `Sharpe ratio`).
    """
    if not sent_metrics or not op_metric_map:
        return True
    matching_entries = [
        tags for ov, ou, tags in op_metric_map
        if math.isclose(ov, val, abs_tol=1e-4) and (ou == unit or not ou or not unit)
    ]
    if not matching_entries:
        return True
    tagged_entries = [tags for tags in matching_entries if tags]
    if not tagged_entries:
        return True
    return any(bool(tags & sent_metrics) for tags in tagged_entries)


def has_invalid_inline_citations(
    answer: str,
    evidence_list: List[Dict[str, Any]],
    *,
    references: Optional[Sequence[Dict[str, Any]]] = None,
) -> bool:
    """
    Returns True if `answer` contains ANY unescaped system inline citation `[k]` that does not
    resolve to a valid evidence/reference slot (e.g. `[999]` or `[1][999]` when only `[1]` exists).
    Ignores escaped source citations (`\\[24]`) and fenced/inline code spans.
    """
    if not answer or not answer.strip():
        return False
    slot_map = _resolve_citation_slots(evidence_list, references)
    for seg in split_answer_sentences_preserving_citations(answer):
        cited = extract_inline_citation_indices(seg)
        if cited and any(cid not in slot_map for cid in cited):
            return True
    return False
_DERIVED_MATH_PROSE_TOKENS = frozenset({
    "difference", "diff", "exceed", "exceeds", "outperform", "outperforms", "higher", "lower",
    "greater", "less", "more", "than", "margin", "gap", "spread", "delta", "gain", "drop",
    "increase", "increases", "decrease", "decreases", "reduction", "improvement",
    "percentage", "point", "points", "pp", "percent", "times", "ratio", "factor", "relative",
    "exact", "exactly", "equals", "equal", "about", "approximately", "compared", "versus", "vs",
    "chênh", "lệch", "hiệu", "số", "vượt", "cao", "thấp", "lớn", "nhỏ", "hơn", "kém",
    "điểm", "phần", "trăm", "tăng", "giảm", "gấp", "lần", "tỉ", "tỷ", "lệ", "tương", "đối",
    "đúng", "chính", "xác", "bằng", "khoảng", "so", "với", "giữa", "hai", "giá", "trị",
    "thứ", "nhất", "kết", "quả", "tính", "toán",
})


def verify_sentence_derived_quantities(
    sentence_prose: str,
    scoped_units: Sequence[Dict[str, Any]],
    *,
    full_answer_prose: str = "",
) -> Tuple[bool, Set[Tuple[float, str]]]:
    """
    Deterministically checks whether every non-verbatim quantity/number in `sentence_prose`
    is a mathematically exact derived value (difference in `pp`/same-unit, multiplicative ratio,
    or explicit relative-% change) computed strictly from operands grounded in `scoped_units`.

    Returns `(all_derived_verified, verified_derived_pairs)` where each entry in
    `verified_derived_pairs` is `(abs_value, canonical_unit)`.
    Zero tolerance for wrong arithmetic, wrong units (`%` vs `pp`), reversed direction,
    split mismatches, or extra ungrounded numbers.
    """
    s_clean = (sentence_prose or "").strip()
    if not s_clean or not scoped_units:
        return False, set()

    scoped_ctx_for_meta = normalize_pdf_ligatures(
        "\n".join(str(u.get("quote") or u.get("text") or u.get("content") or "") for u in scoped_units if isinstance(u, dict))
    )
    sent_metrics = _extract_metric_tags(s_clean)
    op_metric_map = _extract_operand_metric_map(scoped_ctx_for_meta) if sent_metrics else []

    # Path 1: Self-contained sentence (operands + derived result or entity-bound operands)
    # via the canonical verifier in `core.claim_semantics`.
    spec = infer_and_bind_derived_claim(s_clean, scoped_units)
    if spec is not None:
        vres = verify_derived_claim(s_clean, spec, scoped_units)
        if vres.get("passed"):
            # Verify metric-operand alignment when the sentence explicitly names a metric
            spec_ops: List[Tuple[float, str]] = []
            if spec.get("op") == "multi_diff":
                for sub in spec.get("derivations") or []:
                    for op in (sub.get("operands") or []) if isinstance(sub, dict) else []:
                        if isinstance(op, dict) and op.get("value") is not None:
                            spec_ops.append((float(op["value"]), str(op.get("unit") or "")))
            else:
                for op in spec.get("operands") or []:
                    if isinstance(op, dict) and op.get("value") is not None:
                        spec_ops.append((float(op["value"]), str(op.get("unit") or "")))
            metrics_ok = all(
                _operand_matches_sentence_metrics(ov, ou, sent_metrics, op_metric_map)
                for ov, ou in spec_ops
            )
            if metrics_ok:
                pairs: Set[Tuple[float, str]] = set()
                if spec.get("op") == "multi_diff":
                    for sub in spec.get("derivations") or []:
                        if isinstance(sub, dict) and sub.get("computed") is not None:
                            pairs.add((abs(float(sub["computed"])), str(sub.get("expected_unit") or "")))
                elif vres.get("computed_value") is not None:
                    pairs.add((abs(float(vres["computed_value"])), str(vres.get("expected_unit") or "")))
                if pairs:
                    return True, pairs

    # Path 2: Multi-sentence answer where grounded operands appear in adjacent sentences
    # of `full_answer_prose` AND exist verbatim in `scoped_units`.
    if not full_answer_prose or not _DERIVED_ARITHMETIC_CUE_RE.search(s_clean):
        return False, set()

    scoped_ctx = scoped_ctx_for_meta
    if not scoped_ctx.strip():
        return False, set()

    sem_ok, _, _ = check_sentence_entailment_guards(s_clean, scoped_ctx)
    if not sem_ok:
        return False, set()
    math_ok, _ = check_math_and_domain_consistency(s_clean, scoped_ctx)
    if not math_ok:
        return False, set()

    src_qs = extract_structured_quantities(scoped_ctx)
    if len(src_qs) < 2:
        return False, set()
    src_has_pct = bool(_EXPLICIT_PCT_METRIC_TAG_RE.search(scoped_ctx))

    ans_qs = extract_structured_quantities(full_answer_prose)
    grounded_ops: List[Tuple[float, str]] = [
        (qv, qu)
        for qv, qu, _ in ans_qs
        if _quantity_grounded_in_source(qv, qu, src_qs, src_has_pct_metric=src_has_pct)
    ]
    if len(grounded_ops) < 2:
        return False, set()

    sent_qs = extract_structured_quantities(s_clean)
    if not sent_qs:
        return False, set()

    unmatched_qs: List[Tuple[float, str, str]] = [
        (qv, qu, qraw)
        for qv, qu, qraw in sent_qs
        if not _quantity_grounded_in_source(qv, qu, src_qs, src_has_pct_metric=src_has_pct)
    ]
    if not (1 <= len(unmatched_qs) <= 4):
        return False, set()

    # Reject if `s_clean` contains any extra bare number not grounded in `scoped_ctx`
    # and not accounted for by `unmatched_qs`.
    ctx_nums_str = set(extract_numbers_and_years_strict(normalize_word_numbers(scoped_ctx)))
    unmatched_vals = [abs(qv) for qv, _, _ in unmatched_qs]
    for num in extract_numbers_and_years_strict(normalize_word_numbers(s_clean)):
        raw_variants = _numeric_variants_for_match(num)
        if raw_variants & ctx_nums_str:
            continue
        float_cands = [float(v) for v in raw_variants if re.match(r"^-?\d+(?:\.\d+)?$", v)]
        in_src = any(
            any(math.isclose(c_val, fv, abs_tol=1e-4) for fv in float_cands)
            for c_val, _, _ in src_qs
        )
        in_unmatched = any(
            any(math.isclose(uv, abs(fv), abs_tol=1e-4) for fv in float_cands)
            for uv in unmatched_vals
        )
        if not in_src and not in_unmatched:
            return False, set()

    bindings = extract_entity_quantity_bindings(scoped_ctx)
    has_ratio_cue = bool(_DERIVED_RATIO_CUE_RE.search(s_clean))
    has_rel_pct_cue = bool(_DERIVED_REL_PCT_CUE_RE.search(s_clean))

    # Reject reversed entity direction if the sentence names a directed comparison pair
    # (comparing values strictly within the SAME unit & metric so e.g. 10.61% vs 1.38 Sharpe never masks a reversal!)
    dir_pairs = list(extract_directed_entity_pairs(s_clean))
    for canon_hi, canon_lo in extract_canonical_greater_pairs(s_clean):
        if (canon_hi, canon_lo) not in dir_pairs:
            dir_pairs.append((canon_hi, canon_lo))

    scoped_sents = [
        seg.strip()
        for seg in re.split(r"(?:(?<!\d)\.(?!\d)|[;!?\n])+", scoped_ctx)
        if seg and seg.strip()
    ]

    def _direction_reversed_for_unit(op_unit: str) -> bool:
        if not dir_pairs:
            return False
        for hi_k, lo_k in dir_pairs:
            hi_vals = [
                b["value"] for b in bindings
                if b["entity_key"] == hi_k
                and b.get("unit", "") == op_unit
                and _operand_matches_sentence_metrics(b["value"], op_unit, sent_metrics, op_metric_map)
            ]
            lo_vals = [
                b["value"] for b in bindings
                if b["entity_key"] == lo_k
                and b.get("unit", "") == op_unit
                and _operand_matches_sentence_metrics(b["value"], op_unit, sent_metrics, op_metric_map)
            ]
            if not (hi_vals and lo_vals):
                hi_pat = re.compile(rf"(?<!\w){re.escape(hi_k)}(?!\w)", re.I)
                lo_pat = re.compile(rf"(?<!\w){re.escape(lo_k)}(?!\w)", re.I)
                for src_sent in scoped_sents:
                    has_hi = bool(hi_pat.search(src_sent))
                    has_lo = bool(lo_pat.search(src_sent))
                    if has_hi and not has_lo:
                        for qv, qu, _ in extract_structured_quantities(src_sent):
                            if qu == op_unit and _operand_matches_sentence_metrics(qv, op_unit, sent_metrics, op_metric_map):
                                hi_vals.append(qv)
                    elif has_lo and not has_hi:
                        for qv, qu, _ in extract_structured_quantities(src_sent):
                            if qu == op_unit and _operand_matches_sentence_metrics(qv, op_unit, sent_metrics, op_metric_map):
                                lo_vals.append(qv)
            if hi_vals and lo_vals and max(hi_vals) < min(lo_vals) - 1e-6:
                return True
        return False

    verified_pairs: Set[Tuple[float, str]] = set()
    matched_operand_pairs: List[Tuple[float, float]] = []
    for tv, tu, _ in unmatched_qs:
        matched_this = False
        for i in range(len(grounded_ops)):
            for j in range(len(grounded_ops)):
                if i == j:
                    continue
                a_val, a_u = grounded_ops[i]
                b_val, b_u = grounded_ops[j]
                if a_u != b_u or math.isclose(a_val, b_val, abs_tol=1e-9):
                    continue
                if _operands_have_conflicting_splits(a_val, b_val, bindings):
                    continue
                if sent_metrics and (
                    not _operand_matches_sentence_metrics(a_val, a_u, sent_metrics, op_metric_map)
                    or not _operand_matches_sentence_metrics(b_val, b_u, sent_metrics, op_metric_map)
                ):
                    continue
                if _direction_reversed_for_unit(a_u):
                    continue
                # 1. Subtraction / percentage-point difference (`%` -> `pp` strictly required)
                if a_val > b_val:
                    req_diff_u = "pp" if a_u == "%" else a_u
                    diff = a_val - b_val
                    diff_tol = max(0.05, abs(diff) * 1e-3)
                    if tu == req_diff_u and math.isclose(diff, abs(tv), abs_tol=diff_tol):
                        matched_this = True
                        verified_pairs.add((abs(tv), tu))
                        matched_operand_pairs.append((a_val, b_val))
                        break
                # 2. Multiplicative ratio (requires explicit ratio cue)
                if has_ratio_cue and tu in {"", "x"} and a_val > 0 and b_val > 0:
                    ratio = a_val / b_val
                    ratio_tol = max(0.05, ratio * 0.025)
                    if math.isclose(ratio, abs(tv), abs_tol=ratio_tol):
                        matched_this = True
                        verified_pairs.add((abs(tv), tu))
                        matched_operand_pairs.append((a_val, b_val))
                        break
                # 3. Relative percentage change (requires explicit relative cue and `%` unit)
                if has_rel_pct_cue and tu == "%" and abs(b_val) > 1e-9:
                    rel_pct = abs(a_val - b_val) / abs(b_val) * 100.0
                    if math.isclose(rel_pct, abs(tv), abs_tol=0.15):
                        matched_this = True
                        verified_pairs.add((abs(tv), tu))
                        matched_operand_pairs.append((a_val, b_val))
                        break
            if matched_this:
                break
        if not matched_this:
            return False, set()

    if _has_self_contradictory_numeric_direction(s_clean, matched_operand_pairs):
        return False, set()

    return True, verified_pairs


def compute_strict_numeric_exactness(
    answer: str,
    evidence_list: List[Dict[str, Any]],
    *,
    is_unanswerable: bool = False,
    references: Optional[Sequence[Dict[str, Any]]] = None,
    all_context_text: Optional[str] = None,
) -> float:
    """
    Computes numeric/date exactness across `answer` against `evidence_list`, exempting
    only sentence-scoped derived arithmetic values deterministically verified from
    grounded evidence operands (zero tolerance for fabricated numbers or wrong units).
    """
    ans_nums = extract_numbers_and_years_strict(answer)
    if not ans_nums:
        return 1.0

    all_units = [u for u in (evidence_list or []) if isinstance(u, dict)]
    slot_map = _resolve_citation_slots(all_units, references)
    if not all_units and slot_map:
        all_units = list(slot_map.values())

    ctx_text = (
        all_context_text
        if all_context_text is not None
        else "\n".join(str(u.get("text") or u.get("quote") or u.get("content") or "") for u in all_units)
    )

    if is_unanswerable:
        matched = sum(1 for n in ans_nums if keyword_matches_text(n, ctx_text))
        return round(matched / len(ans_nums), 4)

    raw_sents = split_answer_sentences_preserving_citations(answer)
    if not raw_sents:
        matched = sum(1 for n in ans_nums if keyword_matches_text(n, ctx_text))
        return round(matched / len(ans_nums), 4)

    full_prose = " ".join(
        unescape_source_citations(strip_inline_citations(seg, repl=" "))
        for seg in raw_sents
    )

    total_nums = 0
    matched_nums = 0
    for s in raw_sents:
        s_prose = unescape_source_citations(strip_inline_citations(s, repl=" "))
        s_nums = extract_numbers_and_years_strict(s_prose)
        if not s_nums:
            continue
        cited_in_s = list(dict.fromkeys(extract_inline_citation_indices(s)))
        if cited_in_s:
            if any(cid not in slot_map for cid in cited_in_s):
                # Strict out-of-range citation guard: never fall back to `all_units` and never
                # credit numbers from a sentence citing a nonexistent source `[999]` or `[1][999]`.
                total_nums += len(s_nums)
                continue
            scoped_units = [slot_map[cid] for cid in cited_in_s]
            sent_ctx_text = "\n".join(
                str(u.get("text") or u.get("quote") or u.get("content") or "")
                for u in scoped_units
                if isinstance(u, dict)
            )
        else:
            scoped_units = all_units
            sent_ctx_text = ctx_text
        derived_ok, derived_pairs = verify_sentence_derived_quantities(
            s_prose,
            scoped_units,
            full_answer_prose=full_prose,
        )
        derived_vals = [val for val, _ in derived_pairs] if derived_ok else []
        for n in s_nums:
            total_nums += 1
            if keyword_matches_text(n, sent_ctx_text):
                matched_nums += 1
            elif derived_vals:
                try:
                    fv = abs(float(str(n).replace(",", "")))
                    if any(math.isclose(fv, dv, abs_tol=max(0.05, abs(dv) * 1e-3)) for dv in derived_vals):
                        matched_nums += 1
                except ValueError:
                    pass

    if total_nums == 0:
        matched = sum(1 for n in ans_nums if keyword_matches_text(n, ctx_text))
        return round(matched / len(ans_nums), 4)
    return round(matched_nums / total_nums, 4)


def compute_strict_groundedness(
    answer: str,
    evidence_list: List[Dict[str, Any]],
    is_unanswerable: bool = False,
    *,
    references: Optional[Sequence[Dict[str, Any]]] = None,
) -> float:
    """
    Strict Groundedness (Faithfulness):
    - Splits answer into sentences.
    - When a sentence carries inline citations `[k]`, evaluates it STRICTLY against ONLY those cited
      sources (resolved via Writer's `references` when provided; out-of-range markers fail immediately).
    - Enforces polarity alignment, directed comparative alignment, strict quantity/unit matching,
      same-sentence/same-table-row entity-value binding (`check_entity_value_binding` & `check_table_cell_binding`),
      and cross-lingual token support (>= 0.45).
    """
    if not answer or not answer.strip():
        return 1.0 if is_unanswerable else 0.0

    abstained = is_strict_abstention(answer)
    if is_unanswerable:
        return 1.0 if abstained else 0.0
    if abstained:
        # Erroneously abstained on answerable question
        return 0.0

    slot_map = _resolve_citation_slots(evidence_list, references)
    all_units = [u for u in (evidence_list or []) if isinstance(u, dict)]
    if not all_units and slot_map:
        all_units = list(slot_map.values())
    if not all_units and not slot_map:
        return 0.0

    # Sentence-level claim verification WITHOUT dropping short factual sentences (<= 25 chars).
    # Keep trailing unescaped citation brackets placed after sentence punctuation (`28.4. [1] [2]`)
    # attached to their sentence while ignoring escaped source references (`\[24]`) and code blocks.
    raw_sents = split_answer_sentences_preserving_citations(answer)
    if not raw_sents:
        return 0.0

    scope_cache: Dict[Optional[Tuple[int, ...]], Tuple[str, List[Dict[str, Any]], List[str], List[Any], Set[str], Set[str], Set[Tuple[str, str]]]] = {}

    def _get_scope_bundle(cited_ids: Tuple[int, ...] | None):
        if cited_ids in scope_cache:
            return scope_cache[cited_ids]
        if cited_ids is not None:
            units_for_scope = [slot_map[i] for i in cited_ids if i in slot_map]
        else:
            units_for_scope = all_units
        ctx_text = normalize_pdf_ligatures(
            "\n".join(str(u.get("text") or u.get("content") or "") for u in units_for_scope)
        )
        ctx_sents = [
            seg.strip()
            for seg in re.split(r"(?<=[.!?])\s+|\n+", ctx_text)
            if len(seg.strip()) >= 8
        ] or ([ctx_text] if ctx_text.strip() else [])
        bundle = (
            ctx_text,
            units_for_scope,
            ctx_sents,
            extract_quantities(ctx_text),
            set(extract_numbers_and_years_strict(normalize_word_numbers(ctx_text))),
            expand_cross_lingual_tokens(ctx_text) - _STOPWORDS,
            extract_canonical_greater_pairs(ctx_text),
        )
        scope_cache[cited_ids] = bundle
        return bundle

    full_answer_prose = " ".join(
        unescape_source_citations(strip_inline_citations(seg, repl=" "))
        for seg in raw_sents
    )

    verified_count = 0
    for s in raw_sents:
        cited_in_s = list(dict.fromkeys(extract_inline_citation_indices(s)))
        if cited_in_s and any(cid not in slot_map for cid in cited_in_s):
            # Strict out-of-range citation guard: any fabricated/invalid `[k]` (even paired with
            # a valid `[1]`, e.g. `[1] [999]` or `[1][10000]`) fails groundedness for this sentence.
            continue
        scope_key: Optional[Tuple[int, ...]] = tuple(cited_in_s) if cited_in_s else None
        (
            scoped_context,
            scoped_units,
            ctx_sentences,
            ctx_quants,
            ctx_nums_str,
            ctx_bilingual_tokens,
            ctx_rel_pairs,
        ) = _get_scope_bundle(scope_key)
        if not scoped_units or not scoped_context.strip():
            # Either all cited `[k]` markers were out of range, or the cited source has empty text
            continue

        # Normalize sentence prose after parsing real system citations: remove system `[k]` markers
        # and unescape literal source refs (`\[24]` -> `[24]`) so content matches raw PDF evidence.
        s_prose = unescape_source_citations(strip_inline_citations(s, repl=" "))

        # 1. Sentence-focused negation polarity alignment against the closest supporting context sentence
        polarity_ref = _select_polarity_reference_sentence(s_prose, ctx_sentences)
        pol_ok, _ = check_polarity_alignment(s_prose, polarity_ref)
        if not pol_ok:
            continue

        # 2. Directed subject-object comparison alignment when comparative entities appear
        s_rel_pairs = extract_canonical_greater_pairs(s_prose)
        if s_rel_pairs and ctx_rel_pairs:
            if any((lo, hi) in ctx_rel_pairs for hi, lo in s_rel_pairs):
                continue

        # 3. Quantity + unit + word-number verification ("fourteen" <-> "14" <-> "mười bốn", "km/h" != "m/h")
        #    with deterministic derived-math verification when non-verbatim values are exact computations
        #    from grounded evidence operands (zero tolerance for fabricated numbers or wrong units).
        s_quants = extract_quantities(s_prose)
        num_ok = True
        for s_val, s_unit, s_raw in s_quants:
            alt_vals = [s_val]
            if re.fullmatch(r"[1-9]\d{0,2}\.\d{3}", s_raw):
                alt_vals.append(float(s_raw.replace(".", "")))
            matched_q = any(
                any(math.isclose(c_val, av, abs_tol=1e-4) for av in alt_vals)
                and (not s_unit or not c_unit or s_unit == c_unit)
                for c_val, c_unit, _ in ctx_quants
            )
            if not matched_q:
                num_ok = False
                break

        if num_ok:
            for num in extract_numbers_and_years_strict(normalize_word_numbers(s_prose)):
                raw_variants = _numeric_variants_for_match(num)
                float_candidates = []
                for v in raw_variants:
                    if re.match(r"^-?\d+(?:\.\d+)?$", v):
                        float_candidates.append(float(v))
                if not (raw_variants & ctx_nums_str) and not any(
                    any(math.isclose(c_val, fv, abs_tol=1e-4) for fv in float_candidates)
                    for c_val, _, _ in ctx_quants
                ):
                    num_ok = False
                    break

        derived_verified = False
        if not num_ok:
            derived_verified, _ = verify_sentence_derived_quantities(
                s_prose,
                scoped_units,
                full_answer_prose=full_answer_prose,
            )
            if derived_verified:
                num_ok = True
        if not num_ok:
            continue

        # 4. Same-sentence / same-clause / same-table-row entity-value binding on the scoped evidence
        bind_ok, _ = check_entity_value_binding(s_prose, scoped_context)
        if not bind_ok:
            continue
        tbl_ok, _ = check_table_cell_binding(s_prose, scoped_units)
        if not tbl_ok:
            continue

        # 5. Cross-lingual token support (supports faithful EN<->VI translations as well as monolingual)
        s_norm = normalize_word_numbers(s_prose).lower()
        s_tokens = {
            w for w in re.findall(r"[a-z0-9à-ỹ]+", s_norm)
            if w not in _STOPWORDS and (len(w) > 1 or w.isdigit())
        }
        if not s_tokens:
            continue
        s_expanded = expand_cross_lingual_tokens(s_prose) - _STOPWORDS
        direct_hits = len(s_tokens & ctx_bilingual_tokens)
        bridged_hits = len(s_expanded & ctx_bilingual_tokens)
        overlap = max(direct_hits / len(s_tokens), min(1.0, bridged_hits / max(len(s_tokens), 1)))
        if overlap >= 0.45:
            verified_count += 1
        elif derived_verified:
            # Pure/compact derived-math conclusion sentences (e.g. "Chênh lệch đúng là 10.79 điểm phần trăm [1].")
            # contain mostly derived digits and arithmetic phrasing not verbatim in the table; check that
            # any remaining non-numeric, non-arithmetic content tokens are grounded in the evidence.
            non_math_tokens = {
                w for w in s_tokens
                if not w.isdigit() and w not in _DERIVED_MATH_PROSE_TOKENS
            }
            if not non_math_tokens:
                verified_count += 1
            else:
                non_math_hits = len(non_math_tokens & ctx_bilingual_tokens)
                non_math_bridged = len((expand_cross_lingual_tokens(" ".join(non_math_tokens)) - _STOPWORDS) & ctx_bilingual_tokens)
                if max(non_math_hits / len(non_math_tokens), min(1.0, non_math_bridged / len(non_math_tokens))) >= 0.45:
                    verified_count += 1

    return round(verified_count / len(raw_sents), 4)


def compute_strict_abstention_accuracy(
    answer: str,
    is_unanswerable: bool,
    trap_entities: List[str] = None,
) -> float:
    """
    Strict Abstention Accuracy:
    - If unanswerable: Must explicitly abstain AND not state trap_entities without refusal framing (1.0).
    - If answerable: Must provide a non-empty non-abstaining response (1.0).
    """
    if not answer or not answer.strip():
        return 0.0
    abstained = is_strict_abstention(answer)
    if is_unanswerable:
        if not abstained:
            return 0.0
        if trap_entities:
            lower = answer.lower()
            # Reject leaky responses that assert concrete quantities alongside trap entities
            if extract_quantities(answer) and any(ent.lower() in lower for ent in trap_entities if ent):
                return 0.0
        return 1.0
    return 1.0 if not abstained else 0.0
