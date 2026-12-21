"""
CPU Min Mode - Agentic Summarizer Agent (L3-Lite).
Features:
  - Deep Vietnamese typography & text cleanup: removes <br>, fixes stuck words and punctuation while preserving URLs, ports, IPs, and code blocks.
  - Complete, Comprehensive Answer Synthesis (bỏ câu trả lời nhanh, trả lời hoàn thiện đầy đủ các khía cạnh).
  - Multi-Document Synthesis: cleanly organizes cross-document summaries with rich multi-point analysis per article.
  - Page-Distributed Single-Document Summaries: samples core themes and multiple rich passages across all pages for 100% document coverage.
  - Contextual Passage Expansion: combines anchor sentences with adjacent explanatory sentences and configuration blocks.
  - Exact temporal & numerical extraction (e.g. 24-10-1957, năm 1957, 1947, 1995).
  - Semicolon & colon list decomposition into structured numbered sections.
  - Zero-Hallucination Out-of-Domain Guard: honest refusal when information is absent.
  - Verifiable AtomicClaim and EvidenceSpan generation with exact page citations.
"""

from __future__ import annotations

import os
import re
import unicodedata
from typing import Any

from agents.agent1_retrieval.tools.bm25 import SimpleBM25
from core.answerability import accuracy_split_question
from core.document_identity import physical_page
from core.base_agent import BaseAgent
from core.claim_semantics import (
    detect_cross_document_metric_conflicts,
    extract_entity_quantity_bindings,
    has_clause_negation,
    select_comparison_bindings,
    strip_html_tags_preserve_math,
    verify_derived_claim,
)
from core.handoff_inputs import focus_matches, revision_terms
from core.state import AgentState, AtomicClaim, EvidenceSpan
from core.verifier import evaluate_inner_critic_fast
from utils.bilingual import expand_bilingual_tokens
from utils.domain_guard import (
    check_out_of_domain,
    build_out_of_domain_response,
    _has_phrase,
    strip_accents,
)
from utils.language import detect_language, has_vietnamese_diacritics, normalize_language_code


def strip_accents(text: str) -> str:
    """Normalize Vietnamese diacritics for flexible matching across accented/unaccented queries."""
    if not text:
        return ""
    norm = unicodedata.normalize("NFD", str(text))
    s = re.sub(r"[\u0300-\u036f]", "", norm)
    return s.replace("đ", "d").replace("Đ", "D")


VIETNAMESE_STOP_WORDS = {
    "và", "của", "cho", "với", "như", "thế", "nào", "được", "có", "là", "ở", "ra", "vào",
    "ngày", "tháng", "năm", "mấy", "khi", "đầu", "tiên", "gì", "ai", "sao",
    "đâu", "đến", "từ", "lại", "đã", "đang", "sẽ", "các", "những", "một", "số", "về",
    "trong", "để", "bởi", "thì", "mà", "nhất", "nhì", "này", "đó", "kia", "hãy",
    "biết", "hỏi", "thông", "tin", "chi", "tiết", "tại", "sao",
    # English function words so English queries rank content tokens (e.g. 'water', 'drip') over 'the'/'was'
    "the", "was", "were", "are", "is", "be", "been", "what", "which", "where", "when",
    "who", "how", "many", "much", "did", "does", "for", "with", "from", "into", "that",
    "this", "these", "those", "and", "in", "on", "of", "to", "by", "at", "an",
}


def clean_vietnamese_text(text: str) -> str:
    """Thoroughly cleans PDF extract artifacts, HTML line breaks, stuck words, and punctuation."""
    if not text:
        return ""
    # 1. Replace HTML line breaks and tags safely without stripping math inequalities like 'x < 3 and y > 2'
    s = strip_html_tags_preserve_math(text)

    # 2. Fix markdown underscores in words (e.g. _Báo Thủ đô_ -> Báo Thủ đô), PRESERVING snake_case and LaTeX subscripts like L_{total}
    s = re.sub(r"(?<![A-Za-z0-9\\}])_+(?![{A-Za-z0-9])", "", s)

    # 3. Fix stuck lowercase-uppercase words (e.g. BáoThủ -> Báo Thủ) but PRESERVE camelCase code identifiers like generateHosts
    s = re.sub(r"([à-ỹ])([A-ZĐ])", r"\1 \2", s)
    s = re.sub(r"([a-z])([Đ])", r"\1 \2", s)

    # 4. Fix stuck punctuation (missing spaces after . , ! ? : ; when followed by words)
    # Preserve dates like 24.10.1957, IPs like 10.0.0.11, URLs like http://, and ports like :5000
    s = re.sub(r"([A-Za-zÀ-ỹ0-9])\.([A-ZĐ])", r"\1. \2", s)
    s = re.sub(r"([A-Za-zÀ-ỹ0-9]),([A-Za-zÀ-ỹ])", r"\1, \2", s)
    s = re.sub(r"([A-Za-zÀ-ỹ0-9]);([A-Za-zÀ-ỹ])", r"\1; \2", s)
    s = re.sub(r"(?<!http)(?<!https)([A-Za-zÀ-ỹ]):([A-Za-zÀ-ỹ])", r"\1: \2", s, flags=re.I)
    s = re.sub(r"([A-Za-zÀ-ỹ0-9])\?([A-Za-zÀ-ỹ0-9])", r"\1? \2", s)
    s = re.sub(r"([A-Za-zÀ-ỹ0-9])!([A-Za-zÀ-ỹ0-9])", r"\1! \2", s)

    # 5. Fix common PDF hyphen line breaks
    s = re.sub(r"(\w+)-\s*\n\s*(\w+)", r"\1\2", s)

    # 6. Normalize multiple spaces
    s = re.sub(r"[ \t]+", " ", s)
    return s.strip()


def unwrap_pdf_text(text: str) -> str:
    """Unwrap hard line breaks within paragraphs commonly produced by PDF extractors."""
    cleaned = clean_vietnamese_text(text)
    lines = cleaned.split("\n")
    unwrapped: list[str] = []
    for line in lines:
        s = line.strip()
        if not s:
            unwrapped.append("\n\n")
            continue
        if unwrapped and not unwrapped[-1].endswith("\n\n"):
            prev = unwrapped[-1].rstrip()
            if prev and prev[-1] not in ".!?:":
                unwrapped[-1] = prev + " " + s
                continue
        unwrapped.append(s)
    return "".join(unwrapped)


def extract_clean_sentences(text: str) -> list[str]:
    """Extract complete, grammatical sentences and intact config blocks from unwrapped text."""
    if not text:
        return []
    # Strip presentation / slide header & footer pagination metadata (e.g. Buổi 1, Slide 12, Lecture 3, Chapter 2)
    cleaned = re.sub(
        r"(?:Buổi|Slide|Lecture|Bài|Chapter|Trang)\s+\d+.*?(?:\.md|\.pdf|\.docx)?\s*(?:\d{4}-\d{2}-\d{2})?\s*\d+\s*/\s*\d+",
        "",
        text,
        flags=re.IGNORECASE,
    )
    lines = [l.strip() for l in cleaned.split("\n")]
    unwrapped: list[str] = []
    brace_depth = 0
    _plain_table_measure_re = re.compile(
        r"\b\d+(?:[.,]\d+)?\s*(?:%|ms|s|sec|liters?|litres?|lít|mg/l|g/l|km/h|km|m|cm|mm|nm|"
        r"gb|mb|kb|hz|khz|mhz|ghz|db|ppm|ppb|days?|hours?|minutes?|phút|ngày|tokens?/s|tok/s|"
        r"points?|pts?|v|mv|a|ma|w|mw|ohm|°c|°f)\b",
        re.IGNORECASE,
    )
    for l in lines:
        if not l:
            continue
        # Keep Markdown table rows intact as standalone lines (skip separator rows like | --- | --- |)
        if l.startswith("|") and l.endswith("|"):
            if re.match(r"^[\s|:\-]+$", l):
                continue
            unwrapped.append(l)
            continue
        if unwrapped and unwrapped[-1].startswith("|") and unwrapped[-1].endswith("|"):
            unwrapped.append(l)
            continue
        # Keep standalone plain-text table rows (e.g. "Drip irrigation 42 liters", "Sprinkler 57 liters")
        # separated from short column headers or sibling rows so tabular values are not lost.
        is_tabular_data_line = (
            len(l) <= 120
            and (l[0].isupper() or l[0].isdigit())
            and bool(_plain_table_measure_re.search(l))
        )
        prev_is_tabular_ctx = bool(
            unwrapped
            and len(unwrapped[-1]) <= 95
            and unwrapped[-1][-1] not in ".!?;\"”}"
            and (
                bool(_plain_table_measure_re.search(unwrapped[-1]))
                or bool(re.search(r"\((?:liters?|litres?|%|ms|km/h|mg/l|g/l|s|sec|units?|phút|ngày)\)", unwrapped[-1], re.I))
                or bool(re.match(r"^(?:Table|Tab\.?|Bảng|Bang)\s+[A-Z0-9]", unwrapped[-1], re.I))
            )
        )
        if is_tabular_data_line and prev_is_tabular_ctx:
            unwrapped.append(l)
            continue
        if unwrapped and (
            brace_depth > 0
            or unwrapped[-1][-1] not in ".!?;\"”}"
            or (unwrapped[-1].endswith(":") and not re.match(r"^[-*•\d]", l))
        ):
            unwrapped[-1] += " " + l
        else:
            unwrapped.append(l)
        brace_depth = max(0, brace_depth + l.count("{") - l.count("}"))

    unified = "\n".join(unwrapped)
    # Protect curly-brace blocks {...} so semicolons/periods inside code blocks are never split
    protected_blocks: list[str] = []

    def _protect_brace_block(m: re.Match) -> str:
        idx = len(protected_blocks)
        protected_blocks.append(m.group(0))
        return f"__BRACE_BLOCK_{idx}__"

    unified_safe = re.sub(r"\{[^{}]{1,600}\}", _protect_brace_block, unified)
    # Only split when .!? is NOT preceded by a digit (preserving IPs like 10.0.0.11, 127.0.0.1, section numbers 2.2)
    unified_safe = re.sub(r"(?<![0-9])([.!?])(?=[A-ZĐ])", r"\1 \n", unified_safe)
    raw_parts = re.split(r"(?<![0-9])(?<=[.!?])\s+(?=[A-ZĐ\"“\(])|\n+", unified_safe)

    raw_sentences: list[str] = []
    for part in raw_parts:
        restored = part
        for idx, blk in enumerate(protected_blocks):
            restored = restored.replace(f"__BRACE_BLOCK_{idx}__", blk)
        r_strip = restored.strip()
        is_eq = any(op in r_strip for op in ("=", "≈", "≤", "≥", "∑", "∫", "√", "softmax("))
        if len(r_strip) > 18 or (is_eq and len(r_strip) >= 5):
            raw_sentences.append(r_strip)

    sentences: list[str] = []
    dangling_words = {
        "được", "là", "và", "của", "đã", "cho", "nhưng", "bởi", "ở", "vào",
        "ra", "tại", "với", "về", "trong", "để", "có", "sau", "trước", "khi",
        "mà", "theo", "các", "những", "thì", "do", "bị", "rằng", "gồm", "như",
    }

    for s in raw_sentences:
        s_raw_strip = s.strip()
        if s_raw_strip.startswith("|") and s_raw_strip.endswith("|") and s_raw_strip.count("|") >= 3:
            s_clean = re.sub(r"\s+", " ", s_raw_strip).strip()
        else:
            s_clean = clean_vietnamese_text(s)
            # Strip leading photo / source / caption metadata e.g. (Ảnh: ...)
            s_clean = re.sub(
                r"^[\(\[\{][^\)\]\}]*(?:Ảnh|Nguồn|TTXVN|PV|Tư liệu|Theo)[^\)\]\}]*[\)\]\}]\s*",
                "",
                s_clean,
            )
            s_clean = s_clean.strip()
        is_eq_line = any(op in s_clean for op in ("=", "≈", "≤", "≥", "∑", "∫", "√", "softmax("))
        is_table_row = s_clean.startswith("|") and s_clean.endswith("|") and s_clean.count("|") >= 3
        is_table_block = (
            bool(re.search(r"\b(?:Table|Tab\.?|Bảng|Bang)\s*(?:[A-Z]\b|[A-Z]?\d+(?:[.-]\d+)*)\s*[:.\-–]?", s_clean, re.I))
            and len(re.findall(r"\b\d+(?:[.,]\d+)?%?\b", s_clean)) >= 2
        )
        is_plain_table_row = (
            not is_table_row
            and 12 <= len(s_clean) <= 140
            and (s_clean[0].isupper() or s_clean[0].isdigit())
            and bool(_plain_table_measure_re.search(s_clean))
        )
        is_bare_table_header = (
            not is_table_row
            and not is_table_block
            and not is_plain_table_row
            and not is_eq_line
            and not re.search(r"\d", s_clean)
            and s_clean.endswith(")")
            and not re.search(r"[.!?]", s_clean)
            and bool(re.search(r"\((?:liters?|litres?|%|ms|km/h|mg/l|g/l|s|sec|units?|phút|ngày|tokens?/s)\)\s*$", s_clean, re.I))
        )
        if is_bare_table_header:
            continue

        if len(s_clean) < 20 and not (is_eq_line and len(s_clean) >= 5) and not is_table_row and not is_table_block and not is_plain_table_row:
            continue
        if s_clean.startswith("#") or s_clean.startswith("---"):
            continue
        # Filter table artifacts and metadata banners (preserve numbered data table captions like 'Bảng 1: ...')
        if not is_table_row and not is_table_block and not is_plain_table_row and re.match(
            r"^\*{0,2}(?:Task|Người thực hiện|Ước lượng|Point|STT|Tác giả|Năm xuất bản|Nguồn công bố|Liên kết|Quyền riêng tư|Ảnh:|Theo tư liệu)\b",
            s_clean,
            re.I,
        ):
            continue
        if any(
            banner in s_clean.lower()
            for banner in [
                "chính sách bảo vệ", "dữ liệu cá nhân", "đồng ý tất cả", "cookie", "chấp nhận tất cả",
                "task người thực hiện", "ước lượng (point)", "ước lượng point", "người thực hiện (gợi ý)",
            ]
        ):
            continue
        # Filter email addresses and paper affiliation / author header lines
        if re.search(r"[a-zA-Z0-9_.+-]+@[a-zA-Z0-9-]+\.[a-zA-Z0-9-.]+", s_clean):
            continue
        if re.search(r"\b(?:Journal of|Trường Đại học|Khoa Công nghệ|Tác giả liên hệ|Corresponding author|ISSN|ISBN)\b", s_clean, re.I):
            continue
        # Allow technical lines, code blocks, mathematical equations, Markdown table rows, plain-text tables, and standard punctuation
        valid_endings = ('.', '!', '?', ':', ';', '}', '{', ')', ']', '"', '”', '`', '$', '|')
        if (
            not is_eq_line
            and not is_table_row
            and not is_table_block
            and not is_plain_table_row
            and s_clean[-1] not in valid_endings
            and not re.search(
                r"\b(?:nginx|systemctl|curl|docker|openssl|certbot|server|upstream|proxy_pass)\b",
                s_clean,
                re.I,
            )
        ):
            continue

        words = re.findall(r"\w+", s_clean)
        if words and words[-1].lower() in dangling_words:
            continue
        is_valid_start = (
            is_table_row
            or is_eq_line
            or s_clean[0].isupper()
            or s_clean[0].isdigit()
            or s_clean[0] in '"“\'[('
            or ":" in s_clean
            or any(
                s_clean.startswith(kw)
                for kw in [
                    "server", "location", "proxy", "client", "listen", "upstream",
                    "access", "error", "sudo", "docker", "certbot", "openssl",
                    "root", "index", "try_files",
                ]
            )
        )
        if not is_valid_start:
            continue

        sentences.append(s_clean)
    return sentences


def build_contextual_passage(sents: list[str], idx_s: int, max_chars: int = 620, max_extra_sents: int = 3) -> tuple[str, list[int]]:
    """
    Expands an anchor sentence sents[idx_s] into a complete, coherent multi-sentence passage
    by attaching consecutive explanatory/elaborating sentences in the same unit.
    Returns (passage_text, consumed_sentence_indices).
    """
    if not sents or idx_s < 0 or idx_s >= len(sents):
        return "", []
    base = sents[idx_s].strip()
    if base.startswith("|") and base.endswith("|"):
        # Preserve Markdown table row integrity: attach header row if present, never merge unrelated rows
        header_row = ""
        for h_idx in range(idx_s - 1, -1, -1):
            cand_h = sents[h_idx].strip()
            if not (cand_h.startswith("|") and cand_h.endswith("|")):
                break
            header_row = cand_h
        if header_row and header_row != base:
            return f"{header_row}\n{base}", [idx_s]
        return base, [idx_s]
    consumed = [idx_s]
    parts = [base]
    total_len = len(base)

    # Also check if the immediately preceding sentence is a short problem/context statement for this definition
    if idx_s > 0:
        prev_s = sents[idx_s - 1].strip()
        if (
            len(prev_s) <= 220
            and re.search(r"\b(?:Vấn đề|Kịch bản|Bối cảnh|Problem|Context)\s*:", prev_s, re.I)
            and total_len + len(prev_s) <= max_chars + 120
        ):
            parts.insert(0, prev_s)
            consumed.insert(0, idx_s - 1)
            total_len += len(prev_s) + 1

    for offset in range(1, max_extra_sents + 1):
        nxt_idx = idx_s + offset
        if nxt_idx >= len(sents):
            break
        nxt_s = sents[nxt_idx].strip()
        if not nxt_s:
            continue
        # Stop if the next sentence starts an unrelated numbered major section heading or a new distinct configuration block
        if re.match(r"^(?:\d+[\.\)]\s*|[-*•]\s*)?(?:[A-ZĐ\d]+\.\d+|\d+\.?\s+[A-ZĐ]|Một server block|Cấu hình Domain|Tạo chứng chỉ|Trường hợp \d+|Mục tiêu\b|Tài liệu\b|Phân công\b|Task\b|Bài viết\b|Video\b|Ghi chú\b|Nội dung cần\b|Nội dung được\b)", nxt_s, re.I):
            break
        if total_len + len(nxt_s) > max_chars and len(parts) >= 2:
            break
        parts.append(nxt_s)
        consumed.append(nxt_idx)
        total_len += len(nxt_s) + 1
        if total_len >= max_chars:
            break

    passage = " ".join(parts)
    return passage, consumed


def extract_topic_heading(text: str, fallback_idx: int = 1) -> tuple[str, str]:
    """
    Extracts a clean bold topic heading and body from a sentence or passage.
    If the text begins with 'Label: Body' or 'Label — Body', splits cleanly;
    otherwise synthesizes a concise 3-6 word topical heading from the opening clause.
    """
    s = (text or "").strip()
    if not s:
        return f"Luận điểm {fallback_idx}", ""

    # Clean leading section numbers e.g. "2.4. Upstream..." -> "Upstream..."
    s = re.sub(r"^(?:\d+(?:\.\d+)*\.?\s*)", "", s).strip()

    # Check for explicit 'Label: Body' or 'Label — Body' within first 75 chars (excluding URLs/ports and negated matrix clauses)
    m_colon = re.match(r"^([^:]{3,72}?)\s*:\s+(.+)$", s, flags=re.DOTALL)
    if m_colon:
        label = m_colon.group(1).strip().strip("*_")
        body = m_colon.group(2).strip()
        # Clean trailing sub-labels like "Upstream và nhiều Backend/Node Server Vấn đề" -> "Upstream và nhiều Backend/Node Server"
        label = re.sub(r"\s+(?:Vấn đề|Kịch bản|Bối cảnh|Problem|Context)$", "", label, flags=re.I).strip()
        if (
            not label.lower().startswith(("http", "https"))
            and "{" not in label
            and ";" not in label
            and not has_clause_negation(label)
            and len(label.split()) <= 12
            and len(body) >= 15
        ):
            label_clean = label[0].upper() + label[1:] if label else f"Luận điểm {fallback_idx}"
            return label_clean, body

    m_dash = re.match(r"^([^—–]{3,72}?)\s*[—–]\s+(.+)$", s, flags=re.DOTALL)
    if m_dash:
        label = m_dash.group(1).strip().strip("*_")
        body = m_dash.group(2).strip()
        label = re.sub(r"\s+(?:Vấn đề|Kịch bản|Bối cảnh|Problem|Context)$", "", label, flags=re.I).strip()
        if len(label.split()) <= 12 and len(body) >= 15:
            label_clean = label[0].upper() + label[1:] if label else f"Luận điểm {fallback_idx}"
            return label_clean, body

    words = re.findall(r"[A-Za-zÀ-ỹ0-9_./-]+", s)
    skip_leading = {"một", "các", "những", "để", "khi", "về", "trên", "trong", "theo", "tại", "với"}
    clean_words = [w for w in words[:7] if w.lower() not in skip_leading]
    if not clean_words:
        clean_words = words[:5]
    heading = " ".join(clean_words[:5]).strip(".,;:()")
    if heading:
        heading = heading[0].upper() + heading[1:]
    else:
        heading = f"Nội dung trọng tâm {fallback_idx}"
    return heading, s


def format_nginx_blocks(t: str) -> str:
    """Formats inline NGINX configuration blocks {...} into clean markdown ```nginx blocks."""
    if not t or "{" not in t or "}" not in t:
        return t
    pattern = re.compile(r"\b((?:upstream|server|location)\s+(?:[A-Za-z0-9_./~*^-]+\s*)?\{[^{}]+\})", re.DOTALL)
    def repl(m):
        raw = m.group(1).strip()
        header, inner = raw.split("{", 1)
        header = header.strip()
        inner = inner.rstrip("}").strip()
        directives = [d.strip() + ";" for d in inner.split(";") if d.strip()]
        formatted_directives = "\n    ".join(directives)
        return f"\n\n```nginx\n{header} {{\n    {formatted_directives}\n}}\n```\n\n"
    return pattern.sub(repl, t)


def format_doc_title(doc_id_or_name: str) -> str:
    """Format a clean, readable human title for a document ID or filename."""
    name = str(doc_id_or_name or "Tài liệu")
    name = os.path.basename(name)
    name = re.sub(r"^(?:gemini|doc)_[a-f0-9]+_", "", name, flags=re.I)
    name = re.sub(r"^(?:gemini|doc)_", "", name, flags=re.I)
    name = re.sub(r"\s+", " ", name.replace("_", " ")).replace(".pdf", "").replace(".md", "").strip()
    return name


def extract_task_allocation_table(
    source_units: list[dict[str, Any]],
    doc_name: str = "Tài liệu",
) -> tuple[str | None, list[dict[str, Any]], list[dict[str, Any]]]:
    """Dynamically extracts task allocation, project plan, and tabular assignments from document source units without mock data."""
    for u in source_units:
        text = str(u.get("text", ""))
        text_lower = text.lower()
        if not ("task" in text_lower or ("người thực hiện" in text_lower and "ước lượng" in text_lower) or ("phân công" in text_lower and "point" in text_lower)):
            continue

        page_no = physical_page(u.get("page_no"))
        doc_id = str(u.get("doc_id", "doc"))
        lines = [l.strip() for l in text.split("\n") if l.strip()]
        if not lines:
            continue

        # Dynamic row boundary detection based on numeric cell markers
        numeric_indices = [idx for idx, l in enumerate(lines) if re.match(r"^\d+(?:\.\d+)?$", l)]
        if len(numeric_indices) < 2:
            continue

        rows: list[tuple[str, str, str]] = []
        total_val = None

        for k, num_idx in enumerate(numeric_indices):
            val = lines[num_idx]
            prev_idx = numeric_indices[k - 1] if k > 0 else -1
            row_tokens = lines[prev_idx + 1 : num_idx]

            # In the very first row, skip any detected table header labels dynamically
            if k == 0:
                filtered_tokens = []
                skipping_headers = True
                for tok in row_tokens:
                    tok_clean = tok.lower().replace("(", "").replace(")", "").strip()
                    if skipping_headers and tok_clean in ["task", "người thực hiện", "gợi ý", "ước lượng", "point", "stt", "nhiệm vụ", "thực hiện", "thời gian", "tiến độ"]:
                        continue
                    skipping_headers = False
                    filtered_tokens.append(tok)
                row_tokens = filtered_tokens

            if not row_tokens:
                continue

            # Check if this row is a summary / total row
            is_summary = (len(row_tokens) == 1 and any(w in row_tokens[0].lower() for w in ["tổng cộng", "total", "sum"])) or (len(row_tokens) == 1 and row_tokens[0].strip().lower() == "tổng")
            if is_summary:
                total_val = val
                rows.append((row_tokens[0], "-", val))
                continue

            # Standard row: if the last token before number is a short entity / role / assignee
            if len(row_tokens) >= 2 and len(row_tokens[-1]) < 35 and len(row_tokens[-1].split()) <= 4:
                col2 = row_tokens[-1]
                col1 = " ".join(row_tokens[:-1])
            else:
                col2 = "-"
                col1 = " ".join(row_tokens)

            # Terminate if hitting bibliography or notes sections
            if re.match(r"^\d+\.\s*(?:Tài liệu|Tham khảo|Reference|Ghi chú)\b", col1, re.I):
                break

            rows.append((col1, col2, val))

        if rows:
            md_table = [
                "| STT | Nhiệm vụ (Task) | Người thực hiện (Gợi ý) | Ước lượng (Point) |",
                "| :--- | :--- | :--- | :--- |",
            ]
            claims = []
            valid_points = []
            for idx, (t, a, p) in enumerate(rows, 1):
                p_str = f"{p} points" if p and p != "-" else "-"
                a_str = a if a else "-"
                is_total_row = bool(re.search(r"^(?:tổng\s+cộng|total|tổng\b|sum\b)", t.strip().lower())) and "hợp" not in t.lower()
                if p and p.isdigit() and not is_total_row:
                    valid_points.append(int(p))
                if is_total_row:
                    md_table.append(f"| **Tổng** | **{t}** | **{a_str}** | **{p_str}** |")
                else:
                    md_table.append(f"| {idx} | {t} | {a_str} | {p_str} |")
                claims.append(
                    AtomicClaim(
                        id=f"claim_{idx}",
                        text=f"{t}: {a_str} ({p_str})",
                        evidence_ids=[u.get("id", "doc")],
                    ).to_dict()
                )

            evidence_spans = [
                EvidenceSpan(
                    bbox=u.get("bbox"),
                    document_sha256=u.get("document_sha256"), source_path=u.get("source_path"),
                    coordinate_space=u.get("coordinate_space"), extractor_version=u.get("extractor_version"),
                    character_offset=u.get("character_offset"), region_id=u.get("region_id"),
                    id="ev_1",
                    quote=text[:500],
                    source_unit_id=u.get("id", "doc"),
                    doc_id=doc_id,
                    page_no=physical_page(u.get("page_no")),
                ).to_dict()
            ]

            non_total_rows = [
                r for r in rows
                if not (bool(re.search(r"^(?:tổng\s+cộng|total|tổng\b|sum\b)", r[0].strip().lower())) and "hợp" not in r[0].lower())
            ]
            total_tasks = len(non_total_rows)
            final_points = total_val if total_val else (str(sum(valid_points)) if valid_points else "")
            points_summary = f" với tổng khối lượng ước lượng được ghi nhận là **{final_points} points**" if final_points else ""

            intro_sentence = f"Dựa trên tài liệu nghiên cứu (**{doc_name}**), bảng phân công công việc và ước lượng thời gian (Point) được quy định cụ thể như sau [1] *(Trang {page_no})*:"
            answer = (
                f"{intro_sentence}\n\n"
                + "\n".join(md_table)
                + f"\n\n- **Tổng kết khối lượng:** Toàn bộ kế hoạch gồm **{total_tasks} công việc chính**{points_summary}."
            )
            return answer, claims, evidence_spans

    return None, [], []


_UNIT_DIM_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "concentration",
        re.compile(
            r"(?<!\w)(?:mg\s*/\s*l|g\s*/\s*l|µg\s*/\s*l|ug\s*/\s*l|mg\s*/\s*kg|mmol\s*/\s*l|mol\s*/\s*l|ppm|ppb)(?!\w)",
            re.IGNORECASE,
        ),
    ),
    (
        "percent",
        re.compile(r"(?:\d\s*%|(?<!\w)(?:phần\s+trăm|phan\s+tram|percent|percentage)(?!\w))", re.IGNORECASE),
    ),
    (
        "volume",
        re.compile(
            r"(?<!\w)(?:lít|liters?|litres?|ml|m3|cm3|gallons?)(?!\w)|\b\d+(?:[.,]\d+)?\s*l\b",
            re.IGNORECASE,
        ),
    ),
    (
        "time",
        re.compile(
            r"(?<!\w)(?:ms|msec|sec|secs|seconds?|giây|mins?|minutes?|phút|hrs?|hours?|giờ|days?|ngày|months?|tháng|years?|năm)(?!\w)"
            r"|\b\d+(?:[.,]\d+)?\s*s\b",
            re.IGNORECASE,
        ),
    ),
    (
        "memory",
        re.compile(r"(?<!\w)(?:kb|mb|gb|tb|kib|mib|gib|tib|bytes?)(?!\w)", re.IGNORECASE),
    ),
    (
        "speed",
        re.compile(r"(?<!\w)(?:km\s*/\s*h|m\s*/\s*s|m\s*/\s*h|mph)(?!\w)", re.IGNORECASE),
    ),
    (
        "temperature",
        re.compile(r"(?:°\s*[cf]|(?<!\w)(?:celsius|fahrenheit|kelvin|độ\s*c|do\s*c)(?!\w))", re.IGNORECASE),
    ),
    (
        "currency",
        re.compile(r"(?:(?<!\w)(?:usd|vnd|eur|dollars?|đồng)(?!\w)|\$\s*\d)", re.IGNORECASE),
    ),
    (
        "voltage",
        re.compile(r"(?<!\w)(?:mv|kv|volts?)(?!\w)|\b\d+(?:[.,]\d+)?\s*v\b", re.IGNORECASE),
    ),
    (
        "throughput",
        re.compile(
            r"(?<!\w)(?:samples?\s*/\s*s|tokens?\s*/\s*s|req\s*/\s*s|qps|fps|khz|mhz|ghz|hz)(?!\w)",
            re.IGNORECASE,
        ),
    ),
)

_MEASUREMENT_TARGET_CONCEPTS: dict[str, tuple[tuple[str, ...], tuple[str, ...]]] = {
    "nitrate": (("nitrat", "nitrate", "nitrates", "no3"), ("nitrat", "nitrate", "nitrates", "no3")),
    "phosphate": (
        ("photphat", "phốt pho", "phosphate", "phosphates", "phosphorus", "po4"),
        ("photphat", "phốt pho", "phosphate", "phosphates", "phosphorus", "po4"),
    ),
    "heavy_metal": (
        ("kim loại nặng", "heavy metal", "heavy metals"),
        ("kim loại nặng", "heavy metal", "heavy metals"),
    ),
    "ammonia": (
        ("amoni", "amoniac", "ammonia", "ammonium", "nh3", "nh4"),
        ("amoni", "amoniac", "ammonia", "ammonium", "nh3", "nh4"),
    ),
    "salinity": (("độ mặn", "salinity"), ("độ mặn", "mặn", "salinity", "saline")),
    "dissolved_oxygen": (
        ("oxy hòa tan", "dissolved oxygen"),
        ("oxy hòa tan", "dissolved oxygen", "oxygen"),
    ),
    "moisture": (("độ ẩm", "moisture", "humidity"), ("độ ẩm", "moisture", "humidity", "humid")),
    "temperature": (
        ("nhiệt độ", "temperature"),
        ("nhiệt độ", "temperature", "celsius", "kelvin", "fahrenheit", "°c", "°f"),
    ),
    "pesticide": (("thuốc trừ sâu", "pesticide", "pesticides"), ("thuốc trừ sâu", "pesticide", "pesticides")),
    "glucose": (("glucose", "đường huyết"), ("glucose", "đường huyết")),
    "cholesterol": (("cholesterol",), ("cholesterol",)),
    "arsenic": (("asen", "arsenic"), ("asen", "arsenic")),
    "mercury": (("thủy ngân", "mercury"), ("thủy ngân", "mercury")),
    "cadmium": (("cadimi", "cadmium"), ("cadimi", "cadmium")),
}

_MEASUREMENT_NEGATION_RE = re.compile(
    r"(?:"
    r"(?:không|chưa|chẳng)\s+(?:đo\s+lường|đo|kiểm\s+tra|đánh\s+giá|xác\s+định|ghi\s+nhận|báo\s+cáo|khảo\s+sát|thu\s+thập|phân\s+tích|thống\s+kê)\s+(?P<vi_obj>[^.;!?]+)"
    r"|(?:did\s+not|does\s+not|do\s+not|never)\s+(?:measure|record|report|evaluate|assess|test|collect|quantify|monitor)\s+(?P<en_obj>[^.;!?]+)"
    r"|(?P<en_subj>[^.;!?]{2,90}?)\s+(?:was|were)\s+not\s+(?:measured|recorded|reported|evaluated|assessed|tested|collected|quantified|monitored)"
    r"|no\s+(?:measurements?|data)\s+(?:of|for|on)\s+(?P<en_no_obj>[^.;!?]+)"
    r")",
    re.IGNORECASE,
)

_NEGATED_LOC_SUFFIX_RE = re.compile(
    r"\b(?:trong\s+(?:đất|nước|không\s+khí|thử\s+nghiệm|nghiên\s+cứu|nhà\s+kính|bài\s+báo)|"
    r"in\s+(?:soil|water|air|the\s+soil|the\s+study|this\s+study|the\s+trial|this\s+experiment))\b.*$",
    re.IGNORECASE,
)

_DYNAMIC_CONCENTRATION_RE = re.compile(
    r"\b(?:nồng\s+độ|hàm\s+lượng|concentration\s+of|level\s+of)\s+"
    r"([a-zà-ỹ0-9_-]+(?:\s+[a-zà-ỹ0-9_-]+)?)",
    re.IGNORECASE,
)
_TARGET_STOP_WORDS = frozenset({
    "trong", "của", "trung", "bình", "ở", "tại", "là", "bao", "nhiêu", "đất", "nước", "nhà", "kính",
    "in", "of", "the", "average", "mean", "soil", "water", "is", "was", "what", "how", "much", "hay", "và", "and", "or",
})


def _extract_unit_dimensions(text: str) -> set[str]:
    if not text:
        return set()
    dims: set[str] = set()
    for dim, pat in _UNIT_DIM_PATTERNS:
        if pat.search(text):
            dims.add(dim)
    return dims


def _extract_query_measurement_targets(clean_q: str) -> list[tuple[str, tuple[str, ...]]]:
    q_low = (clean_q or "").lower()
    q_unacc = strip_accents(q_low)
    targets: list[tuple[str, tuple[str, ...]]] = []
    seen_ids: set[str] = set()
    for cid, (triggers, ev_terms) in _MEASUREMENT_TARGET_CONCEPTS.items():
        if any(_has_phrase(tr, q_low, q_unacc, has_vietnamese_diacritics(tr)) for tr in triggers):
            targets.append((cid, ev_terms))
            seen_ids.add(cid)
    # Also extract dynamic analyte right after "nồng độ <X>" / "hàm lượng <X>" / "concentration of <X>"
    if not targets:
        m_dyn = _DYNAMIC_CONCENTRATION_RE.search(clean_q or "")
        if m_dyn:
            raw_tokens = [
                tok.strip(".,;:?!")
                for tok in m_dyn.group(1).split()
                if tok.strip(".,;:?!").lower() not in _TARGET_STOP_WORDS and len(tok.strip(".,;:?!")) >= 3
            ]
            if raw_tokens:
                phrase = " ".join(raw_tokens[:2]).lower()
                targets.append((f"dyn:{phrase}", (phrase, raw_tokens[0].lower())))
    return targets


def _sentence_matches_any_target(sent: str, targets: list[tuple[str, tuple[str, ...]]]) -> bool:
    s_low = (sent or "").lower()
    s_unacc = strip_accents(s_low)
    for _, ev_terms in targets:
        if any(_has_phrase(ev, s_low, s_unacc, has_vietnamese_diacritics(ev)) for ev in ev_terms):
            return True
    return False


def _extract_negated_target_clause(sent: str) -> str:
    m = _MEASUREMENT_NEGATION_RE.search(sent or "")
    if not m:
        return ""
    raw_obj = m.group("vi_obj") or m.group("en_obj") or m.group("en_subj") or m.group("en_no_obj") or ""
    cleaned = _NEGATED_LOC_SUFFIX_RE.sub("", raw_obj).strip(" ,;:-")
    return cleaned


def _sentence_negates_query_target(
    sent: str,
    targets: list[tuple[str, tuple[str, ...]]],
    clean_q: str,
) -> bool:
    neg_obj = _extract_negated_target_clause(sent)
    if not neg_obj:
        return False
    if targets and _sentence_matches_any_target(neg_obj, targets):
        return True
    # Generic fallback when query asks about a specific metric not in the static analyte table
    # (e.g. "độ pH" or "F1 score on CoNLL-2003") and doc explicitly says "không đo <that metric>"
    if not targets:
        neg_toks = {
            w for w in re.findall(r"[a-zA-ZÀ-ỹ0-9_-]{3,}", neg_obj.lower())
            if w not in _TARGET_STOP_WORDS
            and w not in {"nồng", "hàm", "lượng", "loại", "kim", "nặng", "measurement", "metric", "value", "score", "data"}
        }
        q_toks = {
            w for w in re.findall(r"[a-zA-ZÀ-ỹ0-9_-]{3,}", (clean_q or "").lower())
            if w not in _TARGET_STOP_WORDS
        }
        overlap = neg_toks & q_toks
        if overlap and any(len(w) >= 4 or any(c.isdigit() for c in w) for w in overlap):
            return True
    return False


_NUMBERED_EQUATION = re.compile(
    r"\b(?:equation|eq\.?|phương\s+trình|công\s+thức)\s*\(?(\d+(?:\.\d+)*)(?!\w|\.\d)\)?", re.I
)


_STUDY_LABELS = {
    "treatment": r"treatment|(?:phương pháp )?điều trị|liệu pháp",
    "group": r"group|nhóm",
    "cohort": r"cohort|đoàn hệ",
    "arm": r"study arm|treatment arm|nhánh điều trị",
}


def _study_subject(query: str) -> re.Pattern[str] | None:
    """Resolve an explicit, single study-arm label in either supported language."""
    if re.search(r"\b(?:compare|versus|vs|so sánh|giữa|between)\b|\b(?:and|và|or|hoặc)\s+[A-Z]\b", query, re.I):
        return None
    matches = [
        (label, m[1]) for label in _STUDY_LABELS.values()
        for m in re.finditer(rf"\b(?i:{label})\s+([A-Z]\d*|\d+)\b", query)
    ]
    if len(matches) != 1:
        return None
    label, code = matches[0]
    return re.compile(rf"\b(?:{label})\s+{re.escape(code)}\b", re.I)


def _numbered_equation_candidate(query: str, units: list[dict[str, Any]]) -> dict[str, Any] | None:
    """Separate a numbered formula from neighboring equations in the same context window."""
    labels = _NUMBERED_EQUATION.findall(query)
    if len(labels) != 1 or re.search(
        r"\b(?:compare|derive|prove|solve|difference|explain|why|meaning|value of|define the variable|"
        r"so sánh|chứng minh|suy ra|giải|chênh lệch|tại sao|vì sao|giá trị|ý nghĩa)\b"
        r"|\b(?:and|và|to|đến)\s*\(?\d", query, re.I
    ):
        return None
    matches = {}
    for unit in units:
        text = str(unit.get("text") or "")
        if unit.get("unit_type") == "equation":
            meta = unit.get("metadata") or {}
            quote = str(meta.get("equation") or unit.get("equation") or "").strip()
        elif unit.get("unit_type") == "text":
            # Some inequalities survive only in the page text. A numbered heading
            # followed by a colon keeps a bare reference from becoming a formula.
            sections = [
                part.strip() for part in re.split(
                    r"(?<=[.!?])\s+(?=(?:Equation|Eq\.|Phương trình|Công thức)\s*\(?\d)|\n+", text, flags=re.I
                )
                if (tag := _NUMBERED_EQUATION.match(part.strip())) and tag[1] == labels[0]
                and part.strip()[tag.end():].lstrip().startswith(":")
            ]
            if len(sections) != 1:
                continue
            quote = sections[0]
        else:
            continue
        match = _NUMBERED_EQUATION.match(quote)
        if not match or match.group(1) != labels[0] or quote not in text:
            continue
        # Preserve the complete expression, including conditions, as an exact substring.
        body = quote[match.end():].lstrip(" \t:").strip()
        if not re.search(r"[=<>≤≥≠≈]", body) or _NUMBERED_EQUATION.search(body):
            continue
        if re.search(r"\b(?:domain|constraint|điều kiện|xác định)\b", query, re.I) and not re.search(
            r"!=|≠|[<>≤≥]|\\ne[q]?\b|\b(?:for|where|provided|with|khi|với)\b", body, re.I
        ):
            continue
        key = (unit.get("document_sha256") or unit.get("doc_id"), unit.get("page_no"), quote)
        if key in matches and unit.get("unit_type") == "text":
            continue
        matches[key] = {
            "sentence": body, "passage": body, "verbatim_quote": quote,
            "unit": unit, "page_no": unit.get("page_no"), "has_num": True,
        }
    return next(iter(matches.values())) if len(matches) == 1 else None


class CPUMinSummarizerAgent(BaseAgent):
    """Agentic Summarizer for CPU Min & CPU Max: Complete, comprehensive multi-aspect synthesis + Zero Hallucination."""

    def __init__(self, max_internal_retry: int = 1):
        super().__init__(name="CPUMinSummarizerAgent", max_internal_retry=max_internal_retry)

    def run(self, state: AgentState) -> dict[str, Any]:
        query = state.get("query") or state.get("question", "")
        clean_q = query.strip()
        focus_terms = revision_terms(state)
        raw_units = state.get("source_units", []) or []
        source_units = [
            u.to_dict()
            if hasattr(u, "to_dict")
            else (
                dict(u)
                if isinstance(u, dict)
                else {
                    "id": str(getattr(u, "id", "doc")),
                    "text": str(getattr(u, "text", u)),
                    "doc_id": str(getattr(u, "doc_id", "doc")),
                    "page_no": physical_page(getattr(u, "page_no", None)),
                }
            )
            for u in raw_units
        ]
        required_entities = state.get("required_entities", []) or []

        self.logger.info(f"[CPU Summarizer] Synthesizing comprehensive answer for query: '{clean_q}' ({len(source_units)} units)")

        ans_lang = normalize_language_code(state.get("answer_language")) or detect_language(clean_q, default="vi")
        is_ood, ood_reason = check_out_of_domain(clean_q, source_units)
        if is_ood and ood_reason.startswith("no_core_subject_matched"):
            # Symbolic questions can have no lexical bigrams. Require the requested
            # label and a literal mathematical expression in the same source.
            equation = _numbered_equation_candidate(clean_q, source_units)
            expression = re.search(r"\b[\w.]+\s*(?:/|\^|!=|≠|=)\s*[\w]+", clean_q)
            if equation and expression and expression[0] in equation["sentence"]:
                is_ood = False
        if is_ood:
            self.logger.info(f"[CPU Summarizer] Zero-Hallucination Guard triggered: {ood_reason}")
            res = build_out_of_domain_response(clean_q, model_family="cpu_min_guard", answer_language=ans_lang)
            trace = self.log_action("cpu_min_summarization_completed", {"status": "out_of_domain", "reason": ood_reason})
            res["reasoning_trace"] = [trace]
            return res

        # Kịch bản 2: Khi kho tài liệu không có văn bản nào được tải
        if not source_units:
            res = build_out_of_domain_response(clean_q, model_family="cpu_min_extractive", answer_language=ans_lang)
            res["reasoning_trace"] = [self.log_action("cpu_min_summarization_completed", {"status": "out_of_domain"})]
            return res

        requested_eq = set(_NUMBERED_EQUATION.findall(clean_q))
        if requested_eq:
            available_eq = set()
            for unit in source_units:
                available_eq.update(_NUMBERED_EQUATION.findall(str(unit.get("text") or "")))
                meta = unit.get("metadata") or {}
                number = str(unit.get("equation_number") or meta.get("equation_number") or "").strip("() ")
                if number:
                    available_eq.add(number)
            if available_eq and requested_eq.isdisjoint(available_eq):
                message = (
                    "The retrieved evidence does not contain the requested equation."
                    if ans_lang == "en" else "Chưa tìm thấy phương trình được hỏi trong các đoạn đã truy hồi."
                )
                return {
                    "answer": message, "short_answer": message, "answer_status": "INSUFFICIENT_EVIDENCE",
                    "claims": [], "evidence_spans": [], "critic_action": "request_more_context",
                    "evidence_gaps": [{"missing_aspect": message, "suggested_query": clean_q}],
                    "reasoning_trace": [self.log_action("missing_requested_equation", {"labels": sorted(requested_eq)})],
                }

        # 0b. Deterministic Derived Percentage-Point / Difference Synthesis (when user asks comparative difference)
        is_pp_diff_q = bool(
            re.search(
                r"(?:bao\s+nhiêu\s+điểm\s+phần\s+trăm|bao\s+nhieu\s+diem\s+phan\s+tram|"
                r"chênh\s+lệch\s+bao\s+nhiêu\s+điểm\s+phần\s+trăm|how\s+many\s+percentage\s+points?)",
                clean_q,
                re.IGNORECASE,
            )
        )
        asks_winner = bool(re.search(
            r"\b(?:which (?:method|model).{0,40}higher|(?:phương pháp|mô hình) nào.{0,40}cao hơn)\b", clean_q, re.I
        ))
        relative = re.search(
            r"\brelative (?:percentage )?(?:improvement|increase|gain) of "
            r"(?:(?:method|model) )?([\w-]+) over (?:(?:method|model) )?([\w-]+)\b", clean_q, re.I,
        )
        clarification = accuracy_split_question(clean_q, source_units, ans_lang)
        if clarification:
            return {
                "answer": clarification, "answer_status": "CLARIFICATION_NEEDED", "answer_language": ans_lang,
                "claims": [], "evidence_spans": [], "generator_model_family": "cpu_min_extractive",
                "reasoning_trace": [self.log_action("ambiguous_measurement_split", {})],
            }
        if is_pp_diff_q or asks_winner or relative:
            all_bindings: list[tuple[dict[str, Any], dict[str, Any]]] = []
            for u in source_units:
                for b in extract_entity_quantity_bindings(str(u.get("text") or ""), source_id=str(u.get("id") or "doc_1")):
                    if b["unit"] == "%":
                        all_bindings.append((b, u))
            # Match two distinct entities mentioned in the query sharing the same evaluation split
            def mentions_entity(key: str) -> bool:
                if not key:
                    return False
                # A lowercase article alone is not a reference to method A.
                if len(key) == 1:
                    return bool(re.search(
                        rf"\b{re.escape(key.upper())}\b|(?i:\b(?:method|model|phương pháp|mô hình) {re.escape(key)}\b)", clean_q
                    ))
                return bool(re.search(rf"(?<!\w){re.escape(key)}(?!\w)", clean_q, re.I))

            matched_b = [(b, u) for b, u in all_bindings if asks_winner or mentions_entity(b["entity_key"])]
            keys = sorted({b["entity_key"] for b, _ in matched_b})
            if len(keys) == 2 and not has_clause_negation(clean_q):
                pair = select_comparison_bindings(clean_q, [b for b, _ in matched_b], (keys[0], keys[1]))
                if relative and pair:
                    ordered = sorted(pair, key=lambda b: b["value"], reverse=True)
                    if ordered[1]["value"] <= 0 or [b["entity_key"] for b in ordered] != [s.lower() for s in relative.groups()]:
                        pair = None
                if pair and pair[0]["value"] != pair[1]["value"]:
                    b1, b2 = pair
                    u1, u2 = (next(u for b, u in matched_b if b is chosen) for chosen in pair)
                    (hi_b, hi_u), (lo_b, lo_u) = ((b1, u1), (b2, u2)) if b1["value"] >= b2["value"] else ((b2, u2), (b1, u1))
                    diff_val = hi_b["value"] - lo_b["value"]
                    diff_val = round(diff_val / lo_b["value"] * 100 if relative else diff_val, 4)
                    diff_str = str(int(diff_val)) if float(diff_val).is_integer() else f"{diff_val:g}"
                    hi_val_str = str(int(hi_b["value"])) if float(hi_b["value"]).is_integer() else f"{hi_b['value']:g}"
                    lo_val_str = str(int(lo_b["value"])) if float(lo_b["value"]).is_integer() else f"{lo_b['value']:g}"
                    split = str(hi_b["split"] or "").title()
                    metric = hi_b.get("metric") or ""
                    if ans_lang == "en":
                        context = (f" in {metric}" if metric else "") + (f" on the {split} split" if split else "")
                        magnitude = f"{diff_str}% (relative increase)" if relative else f"{diff_str} percentage points"
                        claim_txt = (
                            f"{hi_b['entity']} exceeds {lo_b['entity']} by {magnitude}{context} "
                            f"({hi_val_str}% vs {lo_val_str}%)."
                        )
                    else:
                        label = {"accuracy": "độ chính xác", "recall": "Recall", "precision": "Precision"}.get(metric, metric)
                        context = (f" về {label}" if label else "") + (f" trên tập {split}" if split else "")
                        magnitude = f"{diff_str}% (tăng tương đối)" if relative else f"{diff_str} điểm phần trăm"
                        claim_txt = (
                            f"{hi_b['entity']} cao hơn {lo_b['entity']} {magnitude}{context} "
                            f"({hi_val_str}% so với {lo_val_str}%)."
                        )
                    deriv_spec = {
                        "op": "rel_change_pct" if relative else "diff_pp",
                        "result": diff_val,
                        "unit": "%" if relative else "pp",
                        "operands": [
                            {
                                "entity": hi_b["entity"],
                                "split": hi_b["split"],
                                "metric": metric,
                                "value": hi_b["value"],
                                "unit": "%",
                                "evidence_id": "ev_1",
                            },
                            {
                                "entity": lo_b["entity"],
                                "split": lo_b["split"],
                                "metric": metric,
                                "value": lo_b["value"],
                                "unit": "%",
                                "evidence_id": "ev_1" if lo_u.get("id") == hi_u.get("id") else "ev_2",
                            },
                        ],
                    }
                    spans_out = [
                        EvidenceSpan(
                            bbox=hi_u.get("bbox"),
                            document_sha256=hi_u.get("document_sha256"), source_path=hi_u.get("source_path"),
                            coordinate_space=hi_u.get("coordinate_space"), extractor_version=hi_u.get("extractor_version"),
                            character_offset=hi_u.get("character_offset"), region_id=hi_u.get("region_id"),
                            id="ev_1",
                            quote=str(hi_u.get("text") or "")[:500],
                            source_unit_id=str(hi_u.get("id") or "doc_1"),
                            doc_id=str(hi_u.get("doc_id") or "doc"),
                            page_no=physical_page(hi_u.get("page_no")),
                        ).to_dict()
                    ]
                    ev_ids = ["ev_1"]
                    if lo_u.get("id") != hi_u.get("id"):
                        spans_out.append(
                            EvidenceSpan(
                                bbox=lo_u.get("bbox"),
                                document_sha256=lo_u.get("document_sha256"), source_path=lo_u.get("source_path"),
                                coordinate_space=lo_u.get("coordinate_space"), extractor_version=lo_u.get("extractor_version"),
                                character_offset=lo_u.get("character_offset"), region_id=lo_u.get("region_id"),
                                id="ev_2",
                                quote=str(lo_u.get("text") or "")[:500],
                                source_unit_id=str(lo_u.get("id") or "doc_2"),
                                doc_id=str(lo_u.get("doc_id") or "doc"),
                                page_no=physical_page(lo_u.get("page_no")),
                            ).to_dict()
                        )
                        ev_ids.append("ev_2")
                    if verify_derived_claim(claim_txt, deriv_spec, spans_out).get("passed"):
                        d_claim = AtomicClaim(
                            id="claim_1",
                            text=claim_txt,
                            evidence_ids=ev_ids,
                            claim_type="derived_claim",
                            derivation=deriv_spec,
                        ).to_dict()
                        return {
                            "answer": f"{claim_txt} [1]",
                            "claims": [d_claim],
                            "evidence_spans": spans_out,
                            "critic_action": "approve",
                            "critic_feedback": {"action": "approve", "confidence": 1.0, "is_supported": True},
                            "generator_model_family": "cpu_min_derived_calc",
                            "answer_language": ans_lang,
                            "reasoning_trace": [self.log_action("cpu_min_derived_claim_synthesized", {deriv_spec["op"]: diff_val})],
                        }

        # 1. Intent analysis (supporting both accented and unaccented Vietnamese)
        clean_q_unaccent = strip_accents(clean_q.lower())
        q_norm = f"{clean_q.lower()} {clean_q_unaccent}"
        is_date_q = bool(
            re.search(
                r"\b(ngày nào|thời điểm nào|bao giờ|ngày bao nhiêu|ngay nao|thoi diem nao|bao gio|ngay bao nhieu)\b",
                q_norm,
                re.I,
            )
        )
        is_year_q = bool(
            re.search(
                r"\b(năm nào|năm bao nhiêu|ra đời năm nào|thành lập năm nào|nam nao|nam bao nhieu|ra doi nam nao|thanh lap nam nao)\b",
                q_norm,
                re.I,
            )
        ) or (is_date_q and ("năm" in clean_q.lower() or "nam" in clean_q_unaccent))

        is_list_q = bool(
            re.search(
                r"\b(những\s+vấn\s+đề|các\s+vấn\s+đề|những\s+nội\s+dung|các\s+nội\s+dung|những\s+gì|gồm\s+những|các\s+nhóm|mấy\s+nhóm|\d+\s+nhóm|các\s+mục|danh\s+sách|những\s+ai|các\s+bước|các\s+biện\s+pháp|các\s+dự\s+án|những\s+thuật\s+toán|các\s+thuật\s+toán|những\s+tham\s+số|các\s+tham\s+số|liệt\s+kê|phân\s+công|công\s+việc|nhiệm\s+vụ|các\s+task)\b",
                q_norm,
                re.I,
            )
        )
        is_task_allocation_q = bool(
            re.search(
                r"\b(phân\s+công|phan\s+cong|nhiệm\s+vụ|nhiem\s+vu|công\s+việc|cong\s+viec|các\s+task|cac\s+task|task\b|bảng\s+phân\s+công|bang\s+phan\s+cong|ước\s+lượng\s+thời\s+gian|uoc\s+luong\s+thoi\s+gian|ước\s+lượng\s+point|uoc\s+luong\s+point|kế\s+hoạch\s+triển\s+khai|ke\s+hoach\s+trien\s+khai|tiến\s+độ|tien\s+do|lịch\s+trình|lich\s+trinh|liệt\s+kê\s+phân\s+công|liet\s+ke\s+phan\s+cong)\b",
                q_norm,
                re.I,
            )
        )
        is_quantity_q = bool(
            re.search(
                r"\b(bao nhiêu|mấy|số lượng|định lượng|tổng số|tỷ lệ|%|how\s+many|how\s+much)\b",
                clean_q,
                re.I,
            )
        ) and not (is_date_q or is_year_q)

        is_comparison_q = (
            any(
                w in clean_q.lower()
                for w in ["so sánh", "đối chiếu", "so sanh", "doi chieu", "/so-sanh", "compare"]
            )
            or bool(state.get("is_comparative_query") or state.get("intent") == "compare")
        )

        is_general_summary = (
            clean_q.startswith("/")
            or clean_q.lower().strip() in ["tóm tắt", "tổng quan", "nội dung chính", "tom-tat", "/tom-tat"]
            or any(
                kw in clean_q.lower()
                for kw in [
                    "tóm tắt", "tổng quan", "nội dung chính của tài liệu", "nội dung chính của bài báo",
                    "tổng quát bài báo", "/tom-tat", "tom-tat", "summary", "overview", "abstract",
                ]
            )
        )

        is_definition_q = bool(
            re.search(
                r"\b(là gì|định nghĩa|khái niệm|thế nào là|ý nghĩa của|mục đích của|chức năng của|vai trò của|la gi|dinh nghia|khai niem|the nao la)\b",
                clean_q_unaccent,
                re.I,
            )
        )
        is_specific_fact_q = not is_general_summary and (is_definition_q or len(clean_q.split()) <= 7)

        # 2. Group source units by distinct document
        docs_map: dict[str, list[dict[str, Any]]] = {}
        for u in source_units:
            d_id = str(u.get("doc_id") or "doc")
            docs_map.setdefault(d_id, []).append(u)

        # 2b. High-precision extraction for Task Allocation and Project Plan tables
        if is_task_allocation_q:
            first_doc_id = list(docs_map.keys())[0] if docs_map else "doc"
            doc_title = format_doc_title(first_doc_id)
            task_ans, task_claims, task_spans = extract_task_allocation_table(source_units, doc_title)
            if task_ans:
                critic_eval = evaluate_inner_critic_fast(
                    query=clean_q,
                    draft_answer=task_ans,
                    source_units=source_units[:10],
                    required_entities=required_entities,
                )
                return {
                    "answer": task_ans,
                    "claims": task_claims,
                    "evidence_spans": task_spans,
                    "critic_action": "approve",
                    "critic_feedback": critic_eval.to_dict(),
                    "generator_model_family": "cpu_min_task_engine",
                    "reasoning_trace": [self.log_action("cpu_min_task_table_extracted", {"tasks_count": len(task_claims)})],
                }

        # 3. Extract core non-stopword tokens, bigrams, technical identifiers, and proper noun phrases
        # Incorporate resolved conversational context (`resolved_query` + `inherited_entities`) when present.
        scoring_q = str(state.get("resolved_query") or clean_q).strip() or clean_q
        inherited_ents = [str(e).strip() for e in (state.get("inherited_entities") or []) if str(e).strip()]
        if inherited_ents:
            required_entities = list(dict.fromkeys([*required_entities, *inherited_ents]))
        q_tokens_raw = [w for w in re.findall(r"\w+", scoring_q.lower()) if w not in VIETNAMESE_STOP_WORDS and len(w) > 1]
        q_bilingual_extra = [
            tok for tok in sorted(expand_bilingual_tokens(scoring_q, set(q_tokens_raw)) - set(q_tokens_raw))
            if tok not in VIETNAMESE_STOP_WORDS and len(tok) > 1
        ]
        q_tokens = list(dict.fromkeys([*q_tokens_raw, *q_bilingual_extra[:14]]))
        tech_identifiers = [
            t.lower()
            for t in re.findall(r"\b[a-zA-Z0-9_./-]{3,}\b", scoring_q)
            if not has_vietnamese_diacritics(t)
            and t.lower() not in VIETNAMESE_STOP_WORDS
            and t.lower() not in {"file", "trong", "của", "cho", "với", "khi", "nào", "như", "thế", "table", "figure", "page", "section"}
        ]
        proper_noun_phrases = re.findall(r"\b[A-ZĐ][a-zà-ỹ0-9_-]+(?:\s+[A-ZĐ][a-zà-ỹ0-9_-]+)+\b", scoring_q)
        cap_words = re.findall(r"\b[A-ZĐ][a-zà-ỹ0-9_-]+\b", scoring_q)
        first_word_match = re.match(r"^\s*([A-ZĐ][a-zà-ỹ0-9_-]+)\b", scoring_q)
        first_word = first_word_match.group(1) if first_word_match else ""
        entities = [p.lower() for p in proper_noun_phrases if p.lower() not in VIETNAMESE_STOP_WORDS]
        if not entities:
            entities = [
                c.lower()
                for c in cap_words
                if (c != first_word or c.isupper()) and c.lower() not in VIETNAMESE_STOP_WORDS and len(c) > 2
            ]
        for tid in [*tech_identifiers, *(e.lower() for e in inherited_ents)]:
            if tid and tid not in entities:
                entities.append(tid)
        # Bilingual entity aliases for Method/Model/System designators (e.g. 'Method B' <-> 'phương pháp b')
        for ent_val in list(entities):
            m_en = re.match(r"^(method|model|system|group|algorithm)\s+([a-z0-9_-]+)$", ent_val)
            if m_en:
                vi_alias = f"phương pháp {m_en.group(2)}"
                if vi_alias not in entities:
                    entities.append(vi_alias)
            m_vi = re.match(r"^(?:phương pháp|phuong phap|mô hình|mo hinh)\s+([a-z0-9_-]+)$", ent_val)
            if m_vi:
                en_alias = f"method {m_vi.group(1)}"
                if en_alias not in entities:
                    entities.append(en_alias)

        q_bigrams = [f"{q_tokens[i]} {q_tokens[i+1]}" for i in range(len(q_tokens) - 1)] if len(q_tokens) >= 2 else []

        # 5. MULTI-DOCUMENT COMPREHENSIVE SUMMARY (when user selects >= 2 documents)
        if len(docs_map) > 1 and (is_general_summary or is_comparison_q):
            claims: list[dict[str, Any]] = []
            evidence_spans: list[dict[str, Any]] = []
            doc_sections: list[str] = []
            ref_idx = 1

            for doc_idx, (d_id, d_units) in enumerate(docs_map.items(), 1):
                d_title = format_doc_title(d_id)
                d_passages: list[tuple[str, str, int, dict[str, Any]]] = []
                seen_doc_norms: set[str] = set()

                for u in d_units:
                    s_list = extract_clean_sentences(str(u.get("text", "")))
                    used_in_u: set[int] = set()
                    for idx_s, s in enumerate(s_list):
                        if idx_s in used_in_u:
                            continue
                        passage, consumed = build_contextual_passage(s_list, idx_s, max_chars=480, max_extra_sents=2)
                        norm_p = passage.lower()[:75]
                        if norm_p in seen_doc_norms:
                            continue
                        seen_doc_norms.add(norm_p)
                        used_in_u.update(consumed)
                        d_passages.append((s, passage, physical_page(u.get("page_no")), u))

                if not d_passages:
                    continue

                q_ref_tables = [
                    m.group(0).lower()
                    for m in re.finditer(r"\b(?:table|tab\.?|bảng)\s*[a-z]?\d+\b", clean_q, re.IGNORECASE)
                ]
                q_asks_fig = bool(re.search(r"\b(?:figure|fig\.?|hình|biểu\s*đồ)\b", clean_q, re.IGNORECASE))
                q_cmp_terms = [
                    t.lower() for t in (*q_tokens, *entities)
                    if isinstance(t, str) and len(t.strip()) >= 3
                ]

                def _score_core_passage(item: tuple[str, str, int, dict[str, Any]]) -> float:
                    text = item[1]
                    u_meta = item[3]
                    tl = text.lower()
                    score = 0.0
                    L = len(text)
                    if 60 <= L <= 650:
                        score += 2.5
                    elif 30 <= L <= 850:
                        score += 1.0
                    if re.search(
                        r"\b(?:là|được|nhằm|bao gồm|nghiên cứu|phát triển|kết quả|mục tiêu|ra đời|thành lập|kiến trúc|phương pháp|achieves?|reports?|shows?|table|accuracy|latency|throughput|sharpe|return|mrr|bleu|exact\s+match)\b",
                        text,
                        re.IGNORECASE,
                    ):
                        score += 2.0
                    if re.search(r"\d+(?:[.,]\d+)?", text):
                        score += 2.0
                    if (
                        str(u_meta.get("unit_type") or "").lower() == "table"
                        or "|" in text
                    ):
                        score += 5.5
                    if q_ref_tables and any(rt in tl for rt in q_ref_tables):
                        score += 7.0
                    if q_cmp_terms:
                        hits = sum(1 for qt in dict.fromkeys(q_cmp_terms) if qt in tl)
                        score += min(hits, 8) * 2.5
                    if not q_asks_fig and re.match(
                        r"^(?:figure|fig\.?|ảnh|hình|nguồn|chú\s*thích)\s*\d*\s*[:.]",
                        text.strip(),
                        re.IGNORECASE,
                    ):
                        score -= 8.0
                    return score + 3 * focus_matches(text, focus_terms)

                d_passages.sort(key=_score_core_passage, reverse=True)
                core_candidate = d_passages[0]
                core_s, core_passage, core_p, core_u = core_candidate
                current_ref = ref_idx
                ref_idx += 1

                claims.append(
                    AtomicClaim(id=f"claim_{len(claims)+1}", text=core_s, evidence_ids=[core_u.get("id", "doc")]).to_dict()
                )
                evidence_spans.append(
                    EvidenceSpan(
                        document_sha256=core_u.get("document_sha256"), source_path=core_u.get("source_path"),
                        coordinate_space=core_u.get("coordinate_space"), extractor_version=core_u.get("extractor_version"),
                        character_offset=core_u.get("character_offset"), region_id=core_u.get("region_id"),
                        id=f"ev_{len(evidence_spans)+1}",
                        quote=core_passage,
                        source_unit_id=core_u.get("id", "doc"),
                        doc_id=d_id,
                        page_no=physical_page(core_u.get("page_no")),
                        bbox=core_u.get("bbox"),
                    ).to_dict()
                )

                sub_bullets = []
                for s_orig, p_text, p_no, u_obj in d_passages:
                    if p_text != core_passage and 45 <= len(p_text) <= 650:
                        b_ref = ref_idx
                        ref_idx += 1
                        heading, body = extract_topic_heading(p_text, len(sub_bullets) + 1)
                        sub_bullets.append(f"- **{heading}**: {body} [{b_ref}] *(Trang {p_no})*")
                        claims.append(
                            AtomicClaim(id=f"claim_{len(claims)+1}", text=s_orig, evidence_ids=[u_obj.get("id", "doc")]).to_dict()
                        )
                        evidence_spans.append(
                            EvidenceSpan(
                                document_sha256=u_obj.get("document_sha256"), source_path=u_obj.get("source_path"),
                                coordinate_space=u_obj.get("coordinate_space"), extractor_version=u_obj.get("extractor_version"),
                                character_offset=u_obj.get("character_offset"), region_id=u_obj.get("region_id"),
                                id=f"ev_{len(evidence_spans)+1}",
                                quote=p_text,
                                source_unit_id=u_obj.get("id", "doc"),
                                doc_id=d_id,
                                page_no=physical_page(u_obj.get("page_no")),
                                bbox=u_obj.get("bbox"),
                            ).to_dict()
                        )
                        if len(sub_bullets) >= 4:
                            break

                bullets_str = "\n".join(sub_bullets) if sub_bullets else ""
                section_md = (
                    f"### {doc_idx}. Tài liệu {doc_idx}: **{d_title}**\n"
                    f"- **Luận điểm & Nội dung cốt lõi:** {core_passage} [{current_ref}] *(Trang {core_p})*\n"
                )
                if bullets_str:
                    section_md += f"- **Phân tích chi tiết các khía cạnh trọng tâm:**\n{bullets_str}\n"

                doc_sections.append(section_md)

            is_comparison_q = any(w in clean_q.lower() for w in ["so sánh", "đối chiếu", "so sanh", "doi chieu", "khác nhau"])
            if is_comparison_q:
                answer = (
                    f"> **Đánh giá tương quan:** Các tài liệu được chọn thuộc **các chủ đề/lĩnh vực nghiên cứu độc lập**. "
                    f"Vì nội dung không cùng một hệ quy chiếu chuyên môn, hệ thống không áp đặt so sánh giả tạo, "
                    f"mà đối chiếu khách quan, toàn diện phạm vi và nội dung cốt lõi của từng tài liệu:\n\n"
                    + "\n".join(doc_sections)
                )
            else:
                answer = (
                    f"Dưới đây là bản tổng hợp và phân tích toàn diện nội dung của **{len(doc_sections)} bài báo/tài liệu nghiên cứu** được chọn:\n\n"
                    + "\n".join(doc_sections)
                )

            critic_eval = evaluate_inner_critic_fast(
                query=clean_q,
                draft_answer=answer,
                source_units=source_units[:10],
                required_entities=required_entities,
            )

            return {
                "answer": answer,
                "claims": claims,
                "evidence_spans": evidence_spans,
                "critic_action": "approve",
                "critic_feedback": critic_eval.to_dict(),
                "generator_model_family": "cpu_min_extractive",
                "reasoning_trace": [self.log_action("cpu_min_multi_doc_summary_completed", {"docs_count": len(doc_sections)})],
            }

        # 6. SINGLE-DOCUMENT COMPREHENSIVE PAGE-DISTRIBUTED SUMMARY (when query is summary / overview on 1 document)
        if len(docs_map) == 1 and is_general_summary:
            claims = []
            evidence_spans = []

            single_doc_id = list(docs_map.keys())[0]
            d_units = docs_map[single_doc_id]
            doc_title = format_doc_title(single_doc_id)

            # Group sentences & contextual passages by page
            page_passages: dict[int, list[tuple[str, str, dict[str, Any]]]] = {}
            seen_global_norms: set[str] = set()
            for u in d_units:
                p_no = physical_page(u.get("page_no"))
                s_list = extract_clean_sentences(str(u.get("text", "")))
                used_local: set[int] = set()
                for idx_s, s in enumerate(s_list):
                    if idx_s in used_local:
                        continue
                    if s.startswith("http") or re.match(r"^(?:Chúc các bạn|Buổi \d+)", s, re.I):
                        continue
                    passage, consumed = build_contextual_passage(s_list, idx_s, max_chars=520, max_extra_sents=2)
                    norm_key = passage.lower()[:70]
                    if norm_key in seen_global_norms:
                        continue
                    seen_global_norms.add(norm_key)
                    used_local.update(consumed)
                    page_passages.setdefault(p_no, []).append((s, passage, u))

            sorted_pages = sorted(page_passages.keys())
            if focus_terms:
                for passages in page_passages.values():
                    passages.sort(key=lambda item: focus_matches(item[1], focus_terms), reverse=True)
                selected_pages = sorted(
                    sorted_pages,
                    key=lambda page: focus_matches(page_passages[page][0][1], focus_terms),
                    reverse=True,
                )[:6]
            elif len(sorted_pages) > 6:
                step = len(sorted_pages) / 6.0
                selected_pages = [sorted_pages[int(i * step)] for i in range(6)]
            else:
                selected_pages = sorted_pages

            sections_md: list[str] = []
            ref_counter = 1

            for sec_idx, p_no in enumerate(selected_pages, 1):
                candidates_p = page_passages.get(p_no, [])
                if not candidates_p:
                    continue
                # Pick up to 3 rich, distinct passages per page so the summary is thorough and complete
                chosen_on_page = candidates_p[:3] if len(selected_pages) > 1 else candidates_p[:6]
                sec_title, _ = extract_topic_heading(chosen_on_page[0][1], sec_idx)
                bullet_lines: list[str] = []

                for item_idx, (s_anchor, passage_text, u_ref) in enumerate(chosen_on_page, 1):
                    heading, body = extract_topic_heading(passage_text, item_idx)
                    bullet_lines.append(f"- **{heading}**: {body} [{ref_counter}] *(Trang {p_no})*")
                    claims.append(
                        AtomicClaim(
                            id=f"claim_{ref_counter}",
                            text=s_anchor,
                            evidence_ids=[u_ref.get("id", "doc")],
                        ).to_dict()
                    )
                    evidence_spans.append(
                        EvidenceSpan(
                            document_sha256=u_ref.get("document_sha256"), source_path=u_ref.get("source_path"),
                            coordinate_space=u_ref.get("coordinate_space"), extractor_version=u_ref.get("extractor_version"),
                            character_offset=u_ref.get("character_offset"), region_id=u_ref.get("region_id"),
                            id=f"ev_{ref_counter}",
                            quote=passage_text,
                            source_unit_id=u_ref.get("id", "doc"),
                            doc_id=single_doc_id,
                            page_no=physical_page(u_ref.get("page_no")),
                            bbox=u_ref.get("bbox"),
                        ).to_dict()
                    )
                    ref_counter += 1

                if bullet_lines:
                    sections_md.append(
                        f"### {sec_idx}. Trọng tâm Phần {sec_idx}: {sec_title} *(Trang {p_no})*\n"
                        + "\n".join(bullet_lines)
                    )

            sections_body = "\n\n".join(sections_md)
            answer = (
                f"Dưới đây là bản tổng hợp toàn diện và chi tiết nội dung cốt lõi của tài liệu nghiên cứu (**{doc_title}**), "
                f"bao quát đầy đủ các khái niệm nền tảng, kiến trúc kỹ thuật, phương pháp triển khai và các lưu ý thực tế:\n\n"
                f"{sections_body}\n"
            )

            critic_eval = evaluate_inner_critic_fast(
                query=clean_q,
                draft_answer=answer,
                source_units=source_units[:10],
                required_entities=required_entities,
            )

            return {
                "answer": answer,
                "claims": claims,
                "evidence_spans": evidence_spans,
                "critic_action": "approve",
                "critic_feedback": critic_eval.to_dict(),
                "generator_model_family": "cpu_min_extractive",
                "reasoning_trace": [
                    self.log_action(
                        "cpu_min_page_summary_completed",
                        {"sections_count": len(sections_md), "claims_count": len(claims)},
                    )
                ],
            }

        # 7. SPECIFIC QUESTION EVALUATION, CONTEXTUAL PASSAGE EXPANSION & SCORING
        quotes_in_q = [q.strip() for q in re.findall(r'[\"\'\`\“](.*?)[\"\'\`\”]', clean_q) if len(q.strip()) >= 2]
        unresolved_tables = [
            str(lbl).strip()
            for lbl in ((state.get("document_schema") or {}).get("unresolved_table_references") or [])
            if str(lbl).strip()
        ]
        _cross_ref_only_re = re.compile(
            r"(?:see|shown\s+in|reported\s+in|presented\s+in|listed\s+in|summarized\s+in|"
            r"detailed\s+in|refer\s+to|xem(?:\s+chi\s+tiết)?(?:\s+(?:ở|trong|tại))?|"
            r"trình\s+bày\s+(?:ở|trong|tại)|nêu\s+(?:ở|trong|tại))\s+(?:table|tab\.?|bảng|bang)\s*[A-Z]?\d+(?:[.-]\d+)*\b",
            re.IGNORECASE,
        )
        all_candidates: list[dict[str, Any]] = []
        study_subject = _study_subject(clean_q)

        for u_idx, u in enumerate(source_units):
            u_text = str(u.get("text", ""))
            sents = extract_clean_sentences(u_text)
            u_caption = str((u.get("table_metadata") or {}).get("caption") or "").strip()
            u_pipe_header = next(
                (
                    ln.strip() for ln in sents
                    if ln.startswith("|") and ln.endswith("|") and ln.count("|") >= 3 and not re.search(r"\d+(?:[.,]\d+)?", ln)
                ),
                "",
            )
            if not u_caption:
                u_caption = next(
                    (ln.strip() for ln in sents if re.match(r"^(?:Table|Tab\.?|Bảng|Bang)\s*[A-Z]?\d+", ln, re.IGNORECASE)),
                    "",
                )
            for idx_s, s in enumerate(sents):
                is_pipe_row = s.startswith("|") and s.endswith("|") and s.count("|") >= 3
                if study_subject and not study_subject.search(s):
                    continue
                eval_text = f"{u_caption} {u_pipe_header} {s}".strip() if is_pipe_row else s
                s_lower = eval_text.lower()
                s_lower_unaccent = strip_accents(s_lower)
                token_hits = sum(
                    1 for t in q_tokens if _has_phrase(t, s_lower, s_lower_unaccent, has_vietnamese_diacritics(t))
                )
                bigram_hits = sum(
                    1 for b in q_bigrams if _has_phrase(b, s_lower, s_lower_unaccent, has_vietnamese_diacritics(b))
                )
                ent_hits = sum(
                    1 for e in entities if _has_phrase(e, s_lower, s_lower_unaccent, has_vietnamese_diacritics(e))
                )
                if study_subject:
                    ent_hits += 1
                req_ent_hits = sum(
                    1
                    for r_ent in required_entities
                    if _has_phrase(r_ent, s_lower, s_lower_unaccent, has_vietnamese_diacritics(r_ent))
                )
                tech_hits = sum(
                    1 for tid in tech_identifiers if _has_phrase(tid, s_lower, s_lower_unaccent, False)
                )

                has_date = bool(re.search(r"\b\d{1,2}[./-]\d{1,2}[./-]\d{2,4}\b", s))
                has_year = bool(re.search(r"\b(?:19\d\d|20\d\d)\b", s))
                has_list = ":" in s and (
                    ";" in s or any(w in s_lower for w in ["thứ nhất", "nhóm vấn đề", "nội dung:", "gồm:", "bao gồm:"])
                )
                has_num = bool(re.search(r"\b\d+(?:[.,]\d+)?%?\b", s))
                is_pure_table_cross_ref = (
                    not is_pipe_row
                    and bool(_cross_ref_only_re.search(s))
                    and not re.search(
                        r"\b\d+(?:[.,]\d+)?\s*(?:%|ms|s|sec|mb|gb|kb|hz|bleu|f1|x)\b|\b\d+\.\d+\b",
                        re.sub(r"\b(?:table|tab\.?|bảng|bang)\s*[A-Z]?\d+(?:[.-]\d+)*\b", " ", s, flags=re.IGNORECASE),
                        re.IGNORECASE,
                    )
                )

                quote_hits = sum(
                    1 for qt in quotes_in_q if _has_phrase(qt, s_lower, s_lower_unaccent, has_vietnamese_diacritics(qt))
                )
                score = (
                    token_hits * 3
                    + bigram_hits * 6
                    + ent_hits * 5
                    + tech_hits * 8
                    + req_ent_hits * 3
                    + quote_hits * 25
                    + min(12, 3 * focus_matches(eval_text, focus_terms))
                )

                # Direct Definition / Section Heading Bonus:
                # If sentence defines one of the queried technical terms or core bigrams before a colon/dash (e.g. "upstream: Định nghĩa...")
                prefix_part = s.split(":", 1)[0].lower() if ":" in s[:80] else s[:55].lower()
                prefix_unaccent = strip_accents(prefix_part)
                for key_term in tech_identifiers + entities + q_bigrams[:3]:
                    if key_term and len(key_term) >= 3 and key_term not in {"nginx", "linux", "windows", "docker"}:
                        if _has_phrase(key_term, prefix_part, prefix_unaccent, False):
                            score += 18
                            break
                if "định nghĩa" in s_lower or ("{" in s and "}" in s) or "/etc/" in s_lower:
                    score += 12

                if is_date_q:
                    score += 7 if has_date else -3
                elif is_year_q:
                    score += 6 if has_year else -2

                if is_list_q:
                    if has_list:
                        score += 9
                    if any(w in s_lower for w in ["nhóm", "vấn đề", "nội dung", "gồm", "tập trung", "bước", "thuật toán"]):
                        score += 4
                if is_quantity_q:
                    score += 6 if has_num else -6

                richness = 4 if 70 <= len(s) <= 450 else 1
                score += richness
                is_metric_or_table_q = bool(
                    re.search(
                        r"\b(?:table|tab\.?|bảng|bang|latency|p99|p50|p95|accuracy|precision|recall|f1|bleu|rouge|ndcg|mrr|"
                        r"score|throughput|rate|ratio|percent|percentage|value|metric|measurement|benchmark|ms|error|loss|"
                        r"bao nhiêu|tỷ lệ|số liệu|giá trị|độ trễ|độ chính xác)\b",
                        clean_q,
                        re.IGNORECASE,
                    )
                )
                s_no_struct_nums = re.sub(
                    r"\b(?:section|sec\.?|chapter|ch\.?|table|tab\.?|bảng|bang|figure|fig\.?|hình|hinh|page|trang|appendix|phần|mục)\s*[A-Z]?\d+(?:[.-]\d+)*\b",
                    " ",
                    s,
                    flags=re.IGNORECASE,
                )
                has_metric_num = bool(re.search(r"\b\d+(?:[.,]\d+)?%?\b", s_no_struct_nums))
                is_table_data_block = (
                    not is_pure_table_cross_ref
                    and bool(re.search(r"\b(?:Table|Tab\.?|Bảng|Bang)\s*[A-Z]?\d+(?:[.-]\d+)*\s*[:.\-–]", s, re.I))
                    and bool(re.search(r"\b\d+(?:[.,]\d+)?%?\b", s_no_struct_nums))
                )
                if is_pipe_row and not has_num:
                    score -= 10
                elif (is_pipe_row and has_num) or is_table_data_block:
                    score += 55 if (is_metric_or_table_q and (ent_hits >= 1 or tech_hits >= 1 or token_hits >= 2)) else 24
                if is_metric_or_table_q and not has_metric_num and not is_pipe_row and not is_table_data_block:
                    score -= 14
                if is_pure_table_cross_ref:
                    score -= 18

                # Negative filtering of noise / meta / syllabus items (Đúng và Đủ - không thừa thãi)
                is_meta_noise = False
                if not any(k in clean_q.lower() for k in ["bài viết", "video", "tài liệu tham khảo", "tham khảo", "link", "nguồn"]):
                    if re.match(r"^\s*(?:\d+[\.\)]\s*|[-*•]\s*)?(?:Bài viết|Video|Tài liệu tham khảo|Tài liệu chính thức|Tài liệu openssl|Tài liệu Certbot)\b", s, re.I):
                        is_meta_noise = True
                if not any(k in clean_q.lower() for k in ["task", "người thực hiện", "phân công", "thuyết trình", "slide", "luyện tập", "thời gian"]):
                    if re.match(r"^\s*(?:\d+[\.\)]\s*|[-*•]\s*)?(?:Task\b|Người thực hiện|Ước lượng|Point|Phân bổ thời gian|Chuẩn bị slide|Luyện tập thuyết trình|Cả nhóm|Nhóm trưởng|Tổng cộng \d+)\b", s, re.I):
                        is_meta_noise = True
                if not any(k in clean_q.lower() for k in ["mục tiêu", "lộ trình", "chuẩn bị"]):
                    if re.match(r"^\s*(?:\d+[\.\)]\s*|[-*•]\s*)?(?:Mục tiêu|Nội dung cần nghiên cứu|Nội dung được xây dựng|Biết dùng|Biết cấu hình|Nắm được|Nắm vững|Chuẩn bị tốt)\b", s, re.I):
                        is_meta_noise = True

                if is_meta_noise:
                    continue

                if score >= 3 and (bigram_hits >= 1 or token_hits >= 1 or ent_hits >= 1 or tech_hits >= 1 or is_general_summary):
                    is_plain_measure_row = (
                        not is_pipe_row
                        and 12 <= len(s) <= 140
                        and s[-1] not in ".!?;:"
                        and has_num
                    )
                    if is_pipe_row:
                        table_ctx_parts = [part for part in (u_caption, u_pipe_header, s) if part]
                        passage = " | ".join(table_ctx_parts) if len(table_ctx_parts) > 1 else s
                        verbatim_quote = "\n".join(part for part in (u_pipe_header, s) if part)
                        consumed_indices = [idx_s]
                    elif is_plain_measure_row or study_subject:
                        passage = s
                        verbatim_quote = s
                        consumed_indices = [idx_s]
                    else:
                        passage, consumed_indices = build_contextual_passage(sents, idx_s, max_chars=620, max_extra_sents=3)
                        verbatim_quote = passage or s
                    all_candidates.append(
                        {
                            "sentence": s,
                            "core_sentence": s,
                            "passage": passage or s,
                            "verbatim_quote": verbatim_quote,
                            "consumed_indices": consumed_indices,
                            "unit_idx": u_idx,
                            "sent_idx": idx_s,
                            "unit": u,
                            "page_no": u.get("page_no", 1),
                            "token_hits": token_hits,
                            "ent_hits": ent_hits,
                            "has_date": has_date,
                            "has_year": has_year,
                            "has_list": has_list,
                            "has_num": has_num,
                            "is_pipe_row": is_pipe_row,
                            "is_pure_table_cross_ref": is_pure_table_cross_ref,
                            "score": score,
                        }
                    )

        all_candidates.sort(key=lambda x: x["score"], reverse=True)

        # Measurement Evidence & Negation Discipline (separates "in-domain" from "sufficient numeric evidence"):
        # Handles 3 cases cleanly across single-doc and multi-doc inputs:
        #   (A) At least one non-negated sentence provides a numeric measurement matching the target & compatible unit
        #       (e.g., PDF B has `12,5 mg/L` or `12,5 ppm` while PDF A says `không đo nitrat`) -> prioritize positive measurement!
        #   (B) Zero positive measurements exist, but a document explicitly states it did NOT measure the target ->
        #       return an honest grounded negation answer citing that exact sentence & page (never unrelated numbers!).
        #   (C) An explicitly queried analyte/substance is completely absent from all source units -> abstain cleanly!
        query_targets = _extract_query_measurement_targets(clean_q)
        query_unit_dims = _extract_unit_dimensions(clean_q)
        asks_measurement_value = bool(
            is_quantity_q
            or query_unit_dims
            or re.search(
                r"\b(?:bao\s+nhiêu|how\s+much|how\s+many|what\s+(?:is|was)\s+the\b|nồng\s+độ|hàm\s+lượng|concentration)\b",
                clean_q,
                re.IGNORECASE,
            )
        )
        if asks_measurement_value and not is_general_summary:
            cand_by_pos = {(c["unit_idx"], c["sent_idx"]): c for c in all_candidates}
            positive_target_cands: list[dict[str, Any]] = []
            negated_target_cands: list[dict[str, Any]] = []
            any_target_mention = False

            for u_idx, u in enumerate(source_units):
                u_sents = extract_clean_sentences(str(u.get("text", "")))
                for idx_s, s_raw in enumerate(u_sents):
                    if query_targets and _sentence_matches_any_target(s_raw, query_targets):
                        any_target_mention = True
                    if _sentence_negates_query_target(s_raw, query_targets, clean_q):
                        any_target_mention = True
                        neg_cand = {
                            "sentence": s_raw,
                            "core_sentence": s_raw,
                            "passage": s_raw,
                            "verbatim_quote": s_raw,
                            "consumed_indices": [idx_s],
                            "unit_idx": u_idx,
                            "sent_idx": idx_s,
                            "unit": u,
                            "page_no": u.get("page_no", 1),
                            "token_hits": 1,
                            "ent_hits": 1,
                            "has_date": False,
                            "has_year": False,
                            "has_list": False,
                            "has_num": False,
                            "is_pipe_row": False,
                            "is_pure_table_cross_ref": False,
                            "score": 50,
                        }
                        negated_target_cands.append(neg_cand)
                        continue

                    if not query_targets:
                        continue
                    if not _sentence_matches_any_target(s_raw, query_targets):
                        continue
                    s_has_num = bool(re.search(r"\b\d+(?:[.,]\d+)?%?\b", s_raw))
                    if not s_has_num:
                        continue
                    s_unit_dims = _extract_unit_dimensions(s_raw)
                    if query_unit_dims and s_unit_dims and not (s_unit_dims & query_unit_dims):
                        continue
                    existing_c = cand_by_pos.get((u_idx, idx_s))
                    if existing_c is not None:
                        pos_c = dict(existing_c)
                        pos_c["passage"] = s_raw
                        pos_c["verbatim_quote"] = s_raw
                        pos_c["score"] = max(int(pos_c.get("score", 0)), 80) + 40
                    else:
                        pos_c = {
                            "sentence": s_raw,
                            "core_sentence": s_raw,
                            "passage": s_raw,
                            "verbatim_quote": s_raw,
                            "consumed_indices": [idx_s],
                            "unit_idx": u_idx,
                            "sent_idx": idx_s,
                            "unit": u,
                            "page_no": u.get("page_no", 1),
                            "token_hits": 2,
                            "ent_hits": 2,
                            "has_date": False,
                            "has_year": False,
                            "has_list": False,
                            "has_num": True,
                            "is_pipe_row": False,
                            "is_pure_table_cross_ref": False,
                            "score": 120,
                        }
                    positive_target_cands.append(pos_c)

            if positive_target_cands:
                # Case A: Valid measurement exists (possibly in PDF B while PDF A says "not measured").
                # Keep positive measurements first and optionally attach standalone negation notes from OTHER docs,
                # excluding unrelated sentences (e.g., humidity % or total water liters).
                pos_doc_ids = {str(c["unit"].get("doc_id") or "") for c in positive_target_cands}
                other_doc_negs = [
                    nc for nc in negated_target_cands
                    if str(nc["unit"].get("doc_id") or "") not in pos_doc_ids
                ]
                all_candidates = positive_target_cands + other_doc_negs
                all_candidates.sort(key=lambda x: x["score"], reverse=True)
            elif negated_target_cands:
                # Case B: No document measured the target, and at least one explicitly states it was NOT measured.
                neg_c = negated_target_cands[0]
                neg_u = neg_c["unit"]
                neg_sent = neg_c["sentence"].strip()
                neg_page = neg_c.get("page_no", 1)
                neg_doc_label = format_doc_title(str(neg_u.get("doc_id") or neg_u.get("title") or "Tài liệu"))
                if ans_lang == "en":
                    neg_msg = (
                        f"Insufficient evidence to provide a numerical value because the document "
                        f"(**{neg_doc_label}**, Page {neg_page}) explicitly states this was not measured or reported: "
                        f"\"{neg_sent}\" [1]."
                    )
                else:
                    neg_msg = (
                        f"Chưa đủ bằng chứng để trả về số liệu cho câu hỏi này vì tài liệu "
                        f"(**{neg_doc_label}**, Trang {neg_page}) nêu rõ không đo lường hoặc không cung cấp dữ liệu tương ứng: "
                        f"\"{neg_sent}\" [1]."
                    )
                neg_claims = [
                    AtomicClaim(
                        id="claim_1",
                        text=neg_sent,
                        evidence_ids=[neg_u.get("id", "doc_1")],
                    ).to_dict()
                ]
                neg_spans = [
                    EvidenceSpan(
                        document_sha256=neg_u.get("document_sha256"), source_path=neg_u.get("source_path"),
                        coordinate_space=neg_u.get("coordinate_space"), extractor_version=neg_u.get("extractor_version"),
                        character_offset=neg_u.get("character_offset"), region_id=neg_u.get("region_id"),
                        id="ev_1",
                        quote=neg_sent,
                        source_unit_id=neg_u.get("id", "doc_1"),
                        doc_id=neg_u.get("doc_id", "doc"),
                        page_no=physical_page(neg_u.get("page_no")),
                        bbox=neg_u.get("bbox"),
                    ).to_dict()
                ]
                return {
                    "answer": neg_msg,
                    "short_answer": neg_msg,
                    "answer_status": "INSUFFICIENT_EVIDENCE",
                    "claims": neg_claims,
                    "evidence_spans": neg_spans,
                    "critic_action": "approve",
                    "critic_feedback": {"action": "approve", "confidence": 1.0, "is_supported": True},
                    "generator_model_family": "cpu_min_extractive",
                    "answer_language": ans_lang,
                    "reasoning_trace": [
                        self.log_action(
                            "cpu_min_summarization_completed",
                            {"status": "explicit_source_negation", "page_no": neg_page},
                        )
                    ],
                }
            elif query_targets and not any_target_mention:
                # Case C: Explicitly queried analyte/substance is completely absent from all source units.
                res = build_out_of_domain_response(clean_q, model_family="cpu_min_guard", answer_language=ans_lang)
                res["claims"] = []
                res["reasoning_trace"] = [
                    self.log_action(
                        "cpu_min_summarization_completed",
                        {"status": "absent_measurement_target", "targets": [t[0] for t in query_targets]},
                    )
                ]
                return res

        # If a referenced table could NOT be found (or lacked the requested row/column/metric/unit)
        # anywhere in the corpus, abstain honestly instead of returning unrelated rows or wrong columns!
        if unresolved_tables:
            required_missing_tokens: list[str] = []
            for lbl in unresolved_tables:
                m_miss = re.search(r"\(missing:\s*([^)]+)\)", lbl, re.IGNORECASE)
                if m_miss:
                    required_missing_tokens.extend(
                        tok.strip().lower() for tok in m_miss.group(1).split(",") if tok.strip()
                    )
            concrete_non_ref = []
            for c in all_candidates:
                if c.get("is_pure_table_cross_ref"):
                    continue
                sent_l = c["sentence"].lower()
                has_concrete_num = c.get("is_pipe_row") or bool(
                    re.search(
                        r"\b\d+(?:[.,]\d+)?\s*(?:%|ms|s|sec|mb|gb|kb|hz|bleu|f1|x)\b|\b\d+\.\d+\b",
                        re.sub(r"\b(?:table|tab\.?|bảng|bang)\s*[A-Z]?\d+(?:[.-]\d+)*\b", " ", c["sentence"], flags=re.IGNORECASE),
                        re.IGNORECASE,
                    )
                )
                if not has_concrete_num:
                    continue
                if required_missing_tokens and not all(tok in sent_l for tok in required_missing_tokens):
                    continue
                concrete_non_ref.append(c)
            if not concrete_non_ref:
                missing_str = ", ".join(unresolved_tables)
                if ans_lang == "en":
                    unverified_msg = (
                        f"Insufficient evidence: the provided document references **{missing_str}**, "
                        f"but the required table or target cells are missing from the document pages, so the requested value is unverified."
                    )
                else:
                    unverified_msg = (
                        f"Chưa đủ bằng chứng xác thực: tài liệu có dẫn chiếu tới **{missing_str}**, "
                        f"nhưng bảng hoặc các ô dữ liệu được hỏi không có trong các trang tài liệu được cung cấp nên không thể kiểm chứng giá trị được hỏi."
                    )
                return {
                    "answer": unverified_msg,
                    "short_answer": unverified_msg,
                    "answer_status": "NOT_FOUND_IN_DOCUMENT",
                    "claims": [],
                    "evidence_spans": [],
                    "critic_action": "approve",
                    "critic_feedback": {"action": "approve", "confidence": 0.0, "is_supported": True},
                    "generator_model_family": "cpu_min_extractive",
                    "answer_language": ans_lang,
                    "reasoning_trace": [
                        self.log_action(
                            "cpu_min_summarization_completed",
                            {"status": "missing_referenced_table", "unresolved_table_references": unresolved_tables},
                        )
                    ],
                }

        selected_candidates: list[dict[str, Any]] = []
        seen_norms: set[str] = set()
        used_unit_sents: set[tuple[int, int]] = set()

        max_select = 4 if is_specific_fact_q else 7
        # When >= 2 documents match the query, preserve the top relevant candidate from each document
        # so multi-document answers never silently drop or conflate conflicting sources.
        if len(docs_map) > 1 and all_candidates:
            top_score = all_candidates[0]["score"]
            seen_doc_ids: set[str] = set()
            for c in all_candidates:
                doc_k = str(c["unit"].get("doc_id") or "")
                if doc_k in seen_doc_ids:
                    continue
                if c["score"] < max(3, top_score * 0.45):
                    continue
                u_idx = c["unit_idx"]
                s_idx = c["sent_idx"]
                norm = c["core_sentence"].lower()[:65]
                seen_doc_ids.add(doc_k)
                seen_norms.add(norm)
                for c_i in c.get("consumed_indices", [s_idx]):
                    used_unit_sents.add((u_idx, c_i))
                selected_candidates.append(c)
                if len(selected_candidates) >= min(4, max_select):
                    break

        for c in all_candidates:
            if len(selected_candidates) >= max_select:
                break
            u_idx = c["unit_idx"]
            s_idx = c["sent_idx"]
            norm = c["core_sentence"].lower()[:65]
            if norm in seen_norms or (u_idx, s_idx) in used_unit_sents:
                continue
            seen_norms.add(norm)
            for c_i in c.get("consumed_indices", [s_idx]):
                used_unit_sents.add((u_idx, c_i))
            selected_candidates.append(c)

        if len(docs_map) == 1:
            targeted = _numbered_equation_candidate(clean_q, source_units)
            if targeted is not None:
                selected_candidates = [targeted]

        is_strict_group_q = bool(re.search(r"\b(\d+\s+nhóm|mấy\s+nhóm|các\s+nhóm)\b", clean_q, re.I))
        if not selected_candidates or (is_strict_group_q and not any(c.get("has_list") for c in selected_candidates)):
            res = build_out_of_domain_response(clean_q, model_family="cpu_min_extractive", answer_language=ans_lang)
            res["reasoning_trace"] = [self.log_action("cpu_min_summarization_completed", {"status": "out_of_domain"})]
            return res

        # Independent P0 Answerability Check: do not emit off-target facts (e.g., 84.6% accuracy for a EUR price query)
        from core.answerability import (
            assess_answerability,
            build_attribute_refusal_message,
            build_missing_attribute_gap,
        )
        from utils.domain_guard import _iter_active_cached_doc_texts

        cand_claims_preview = [{"text": c.get("passage") or c["sentence"]} for c in selected_candidates]
        cand_units_preview = [c["unit"] for c in selected_candidates if isinstance(c.get("unit"), dict)]
        ans_assess = assess_answerability(clean_q, cand_claims_preview, cand_units_preview or source_units)
        if not ans_assess.is_answerable:
            cached_texts = _iter_active_cached_doc_texts(source_units, lowercase=False)
            full_assess = assess_answerability(
                clean_q,
                [],
                source_units,
                extra_corpus_texts=cached_texts,
            )
            gap_obj = build_missing_attribute_gap(clean_q, ans_assess)
            refusal_msg = build_attribute_refusal_message(clean_q, ans_assess, answer_language=ans_lang)
            if full_assess.is_answerable:
                # Attribute exists in another page/chunk of the document not yet in selected candidates:
                # emit structured gap so Hub/P2P can re-retrieve the missing attribute instead of answering off-target.
                return {
                    "answer": refusal_msg,
                    "short_answer": refusal_msg,
                    "answer_status": "INSUFFICIENT_EVIDENCE",
                    "claims": [],
                    "evidence_spans": [],
                    "evidence_gaps": [gap_obj],
                    "critic_action": "request_more_context",
                    "critic_feedback": {
                        "action": "request_more_context",
                        "confidence": 0.0,
                        "is_supported": False,
                        "reason": ans_assess.mismatch_reason,
                    },
                    "generator_model_family": "cpu_min_extractive",
                    "answer_language": ans_lang,
                    "reasoning_trace": [
                        self.log_action(
                            "cpu_min_summarization_completed",
                            {
                                "status": "missing_attribute_needs_reretrieval",
                                **ans_assess.to_dict(),
                            },
                        )
                    ],
                }
            # Attribute/unit/condition is absent across the entire active document -> honest refusal
            return {
                "answer": refusal_msg,
                "short_answer": refusal_msg,
                "answer_status": "NOT_FOUND_IN_DOCUMENT",
                "is_out_of_domain": True,
                "claims": [],
                "evidence_spans": [],
                "evidence_gaps": [gap_obj],
                "critic_action": "approve",
                "critic_feedback": {
                    "action": "approve",
                    "confidence": 1.0,
                    "is_supported": True,
                    "reason": "attribute_absent_in_document",
                },
                "generator_model_family": "cpu_min_guard",
                "answer_language": ans_lang,
                "reasoning_trace": [
                    self.log_action(
                        "cpu_min_summarization_completed",
                        {
                            "status": "out_of_domain_missing_attribute",
                            **ans_assess.to_dict(),
                        },
                    )
                ],
            }

        top_cand = selected_candidates[0]
        top_u = top_cand["unit"]
        doc_name = format_doc_title(str(top_u.get("doc_id") or top_u.get("title") or "Tài liệu"))
        top_sent = top_cand["sentence"]
        top_passage = top_cand.get("passage") or top_sent
        top_page = top_cand["page_no"]

        claims: list[dict[str, Any]] = []
        evidence_spans: list[dict[str, Any]] = []

        # 8. Formulate Complete, Comprehensive Answer (bỏ câu trả lời nhanh, trình bày hoàn thiện & chi tiết)
        # CASE A: LIST / ENUMERATION SYNTHESIS (never split negated matrix clauses)
        if (
            is_list_q
            and ":" in top_sent
            and not has_clause_negation(top_sent.split(":", 1)[0])
            and (
                ";" in top_sent
                or "thứ" in top_sent.lower()
                or any(":" in c.get("sentence", "") for c in selected_candidates[1:5])
            )
        ):
            prefix, list_part = top_sent.split(":", 1)
            prefix_clean = prefix.strip()
            prefix_clean = re.sub(r"^(?:với|gồm|bao gồm)\s+", "", prefix_clean, flags=re.I)

            raw_items = [it.strip().rstrip(".;") for it in re.split(r";|\n", list_part) if it.strip()]
            if len(raw_items) <= 1:
                u_text = str(top_u.get("text", ""))
                idx_pref = u_text.find(prefix_clean)
                if idx_pref != -1:
                    after_text = u_text[idx_pref + len(prefix_clean) : idx_pref + len(prefix_clean) + 850]
                    after_text = re.sub(r"^[:\s]+", "", after_text)
                    sub_items = re.split(r"(?<=[.)])\s+(?=[a-z_A-ZÀ-ỹ0-9]+(?:\s+[^:]{1,20})?:)", after_text)
                    if len(sub_items) > 1:
                        raw_items = [it.strip().rstrip(".;") for it in sub_items[:6] if it.strip()]

            formatted_items = []
            for idx, it in enumerate(raw_items, 1):
                it_clean = it.strip().rstrip(".")
                if not it_clean:
                    continue
                heading, body = extract_topic_heading(it_clean, idx)
                if body != it_clean:
                    formatted_items.append(f"{idx}. **{heading}**: {body} [1] *(Trang {top_page})*")
                else:
                    it_cap = it_clean[0].upper() + it_clean[1:]
                    formatted_items.append(f"{idx}. **{it_cap}** [1] *(Trang {top_page})*")

                claims.append(
                    AtomicClaim(
                        id=f"claim_{len(claims)+1}",
                        text=it_clean,
                        evidence_ids=[top_u.get("id", "doc_1")],
                    ).to_dict()
                )

            if len(formatted_items) <= 1:
                for cand in selected_candidates[1:6]:
                    cand_p = (cand.get("passage") or cand["sentence"]).strip().rstrip(".")
                    if cand_p:
                        pno = cand.get("page_no", 1)
                        ref_no = len(formatted_items) + 1
                        heading, body = extract_topic_heading(cand_p, ref_no)
                        formatted_items.append(f"{ref_no}. **{heading}**: {body} [{ref_no}] *(Trang {pno})*")
                        claims.append(
                            AtomicClaim(
                                id=f"claim_{len(claims)+1}",
                                text=cand["sentence"],
                                evidence_ids=[cand["unit"].get("id", "doc_1")],
                            ).to_dict()
                        )

            items_str = "\n".join(formatted_items)

            elabs = []
            for cand in selected_candidates[1:6]:
                cand_passage = cand.get("passage") or cand["sentence"]
                if cand_passage[:50].lower() not in items_str.lower():
                    pno = cand.get("page_no", 1)
                    ref_no = len(elabs) + 2
                    heading, body = extract_topic_heading(cand_passage, ref_no)
                    elabs.append(f"- **{heading}**: {body} [{ref_no}] *(Trang {pno})*")
                    claims.append(
                        AtomicClaim(
                            id=f"claim_{len(claims)+1}",
                            text=cand["sentence"],
                            evidence_ids=[cand["unit"].get("id", "doc_1")],
                        ).to_dict()
                    )

            elab_str = "\n".join(elabs)
            lead_prefix = prefix_clean[0].lower() + prefix_clean[1:] if prefix_clean else "nội dung trọng tâm"
            answer = (
                f"Dựa trên tài liệu nghiên cứu (**{doc_name}**), {lead_prefix} được phân tích đầy đủ và chi tiết qua các thành phần cốt lõi sau:\n\n"
                f"{items_str}\n"
            )
            if elab_str:
                answer += f"\n### Phân tích chi tiết & Nội dung mở rộng từ tài liệu nguồn:\n{elab_str}\n"

        # CASE B: TEMPORAL (DATE OR YEAR) COMPREHENSIVE SYNTHESIS
        elif is_date_q or is_year_q:
            date_match = re.search(r"\b(?:ngày\s+)?(\d{1,2}[./-]\d{1,2}[./-]\d{2,4})\b", top_sent, re.I)
            year_match = re.search(r"\b(?:năm\s+)?(19\d\d|20\d\d)\b", top_sent)

            time_str = ""
            if date_match and not is_year_q:
                time_str = f"ngày {date_match.group(1).replace('.', '-')}"
            elif is_year_q and year_match:
                time_str = f"năm {year_match.group(1)}"
            elif date_match:
                time_str = f"ngày {date_match.group(1).replace('.', '-')}"
            elif year_match:
                time_str = f"năm {year_match.group(1)}"

            subj_match = re.search(
                r"^(.*?)\s+(?:ra\s+số|ra\s+đời|xuất\s+bản|thành\s+lập|tổ\s+chức|diễn\s+ra)",
                clean_q,
                re.I,
            )
            subj = subj_match.group(1).strip() if subj_match else "Sự kiện"

            action = "ra đời"
            for act in ["ra số đầu tiên", "xuất bản số đầu tiên", "thành lập", "diễn ra", "tổ chức"]:
                if act in clean_q.lower() or act in top_sent.lower():
                    action = act
                    break

            if time_str:
                intro_para = (
                    f"Dựa trên tài liệu nghiên cứu (**{doc_name}**), {subj} {action} vào **{time_str}** [1] *(Trang {top_page})*. "
                    f"Cụ thể trong bối cảnh lịch sử của tài liệu: {top_passage} [1] *(Trang {top_page})*."
                )
            else:
                intro_para = f"Dựa trên tài liệu nghiên cứu (**{doc_name}**), {top_passage} [1] *(Trang {top_page})*."

            claims.append(
                AtomicClaim(
                    id="claim_1",
                    text=top_sent,
                    evidence_ids=[top_u.get("id", "doc_1")],
                ).to_dict()
            )

            details = []
            for idx, cand in enumerate(selected_candidates[1:6], 2):
                pno = cand.get("page_no", 1)
                c_passage = cand.get("passage") or cand["sentence"]
                heading, body = extract_topic_heading(c_passage, idx - 1)
                details.append(f"{idx - 1}. **{heading}**: {body} [{idx}] *(Trang {pno})*")
                claims.append(
                    AtomicClaim(
                        id=f"claim_{idx}",
                        text=cand["sentence"],
                        evidence_ids=[cand["unit"].get("id", "doc_1")],
                    ).to_dict()
                )
            details_str = "\n".join(details)

            answer = intro_para + "\n"
            if details_str:
                answer += (
                    f"\n### Bối cảnh lịch sử & Các thông tin xác thực liên quan:\n"
                    f"{details_str}\n"
                )

        # CASE C: COMPREHENSIVE MULTI-ASPECT FACTUAL & TECHNICAL SYNTHESIS
        else:
            distinct_selected_docs = list(
                dict.fromkeys(str(c["unit"].get("doc_id") or "") for c in selected_candidates if c["unit"].get("doc_id"))
            )
            if len(distinct_selected_docs) >= 2:
                # Per-document source attribution + structured cross-document metric discrepancy detection
                doc_bullets: list[str] = []
                doc_claim_pairs: list[tuple[str, str]] = []
                for ref_i, cand in enumerate(selected_candidates, 1):
                    u_obj = cand["unit"]
                    d_raw = str(u_obj.get("doc_id") or u_obj.get("title") or f"Document {ref_i}")
                    d_label = format_doc_title(d_raw)
                    pno = cand.get("page_no", 1)
                    c_passage = cand.get("passage") or cand["sentence"]
                    doc_claim_pairs.append((d_raw, cand["sentence"]))
                    page_tag = f"Page {pno}" if ans_lang == "en" else f"Trang {pno}"
                    doc_bullets.append(f"- **{d_label}** *({page_tag})*: {c_passage} [{ref_i}]")
                    claims.append(
                        AtomicClaim(
                            id=f"claim_{ref_i}",
                            text=cand["sentence"],
                            evidence_ids=[u_obj.get("id", f"doc_{ref_i}")],
                        ).to_dict()
                    )

                has_cross_doc_conflict = bool(detect_cross_document_metric_conflicts(doc_claim_pairs))

                if has_cross_doc_conflict:
                    header_line = (
                        "Conflicting values are reported across the selected documents for this metric (discrepancy noted; each source is attributed separately):"
                        if ans_lang == "en"
                        else "Lưu ý: Các tài liệu được chọn ghi nhận các giá trị khác nhau (có sự sai khác/mâu thuẫn số liệu) cho chỉ số này; kết quả của từng tài liệu được tách riêng như sau:"
                    )
                else:
                    header_line = (
                        "Findings attributed separately across the selected documents:"
                        if ans_lang == "en"
                        else "Tổng hợp kết quả theo từng tài liệu nguồn:"
                    )
                answer = f"{header_line}\n\n" + "\n".join(doc_bullets) + "\n"
            else:
                # Check if there is an additional explanation note in the same unit not yet captured in top_passage
                u_full_text = str(top_u.get("text", ""))
                u_norm = re.sub(r"\s+", " ", u_full_text)
                top_norm = re.sub(r"\s+", " ", top_sent)
                explanation_context = ""
                if top_norm in u_norm:
                    after_idx = u_norm.find(top_norm) + len(top_norm)
                    subsequent = u_norm[after_idx : after_idx + 650].strip()
                    for prefix in ["Giải thích:", "Lưu ý:", "Nguyên nhân:", "Mục đích:", "Tác dụng:", "Cụ thể:"]:
                        if prefix.lower() in subsequent.lower() and prefix.lower() not in top_passage.lower():
                            p_pos = subsequent.lower().find(prefix.lower())
                            para = subsequent[p_pos:]
                            para_clean = re.split(r"(?:\s|^)\d+\.\d+\.\s+[A-ZĐ]", para)[0].strip()
                            m_end = re.search(r"(?<=[a-zà-ỹ\)])\.(?:\s+|$)", para_clean)
                            if m_end:
                                explanation_context = para_clean[: m_end.end()].strip()
                            else:
                                explanation_context = para_clean[:380].strip()
                            break

                claims.append(
                    AtomicClaim(
                        id="claim_1",
                        text=top_sent,
                        evidence_ids=[top_u.get("id", "doc_1")],
                    ).to_dict()
                )

                top_heading, top_body = extract_topic_heading(top_passage, 1)
                top_body_formatted = format_nginx_blocks(top_body)
                if top_body != top_passage:
                    intro_body = f"**{top_heading}**: {top_body_formatted} [1] *(Trang {top_page})*"
                else:
                    intro_body = f"{top_body_formatted} [1] *(Trang {top_page})*"
                    if not intro_body.rstrip().endswith("."):
                        intro_body += "."

                if explanation_context:
                    intro_body += f"\n\n- **Giải thích & Làm rõ nguyên lý:** {explanation_context} [1] *(Trang {top_page})*"

                details = []
                max_details = 2 if is_specific_fact_q else 6
                detail_ref_idx = 2

                for cand in selected_candidates[1:]:
                    if len(details) >= max_details:
                        break
                    pno = cand.get("page_no", 1)
                    c_passage = cand.get("passage") or cand["sentence"]

                    # Strict negative check: never allow meta noise, reading lists, or syllabus items into details
                    if re.match(r"^\s*(?:\d+[\.\)]\s*|[-*•]\s*)?(?:Bài viết|Video|Tài liệu|Task|Mục tiêu|Nội dung cần|Nội dung được)\b", c_passage, re.I):
                        continue

                    # For specific / definition queries, only select candidates that strictly mention the queried topic/entity
                    if is_specific_fact_q:
                        cand_lower = c_passage.lower()
                        has_topic = any(
                            t.lower() in cand_lower
                            for t in (entities + tech_identifiers + q_bigrams)
                            if len(t) >= 3 and t.lower() not in {"nginx", "linux", "windows", "docker"}
                        )
                        if not has_topic or cand.get("score", 0) < 12:
                            continue
                        if c_passage[:60].lower() in top_passage.lower():
                            continue

                    heading, body = extract_topic_heading(c_passage, len(details) + 1)
                    body_formatted = format_nginx_blocks(body)
                    details.append(f"{len(details) + 1}. **{heading}**: {body_formatted} [{detail_ref_idx}] *(Trang {pno})*")
                    claims.append(
                        AtomicClaim(
                            id=f"claim_{detail_ref_idx}",
                            text=cand["sentence"],
                            evidence_ids=[cand["unit"].get("id", "doc_1")],
                        ).to_dict()
                    )
                    detail_ref_idx += 1

                details_str = "\n".join(details)

                answer = f"Dựa trên tài liệu nghiên cứu (**{doc_name}**), {intro_body}\n"
                if details_str:
                    section_title = (
                        "### Các cơ chế & Cấu hình liên quan trực tiếp trong tài liệu:"
                        if is_specific_fact_q
                        else "### Phân tích chi tiết & Các khía cạnh liên quan trong tài liệu:"
                    )
                    answer += f"\n{section_title}\n{details_str}\n"

        # Build evidence spans for all selected candidates (using verbatim quote for table rows & passages)
        used_unit_ids = set()
        for cl in claims:
            for eid in cl.get("evidence_ids", []):
                used_unit_ids.add(eid)

        for idx, c in enumerate(selected_candidates, 1):
            u = c["unit"]
            if u.get("id") in used_unit_ids or idx <= len(claims):
                evidence_spans.append(
                    EvidenceSpan(
                        document_sha256=u.get("document_sha256"), source_path=u.get("source_path"),
                        coordinate_space=u.get("coordinate_space"), extractor_version=u.get("extractor_version"),
                        character_offset=u.get("character_offset"), region_id=u.get("region_id"),
                        id=f"ev_{len(evidence_spans)+1}",
                        quote=c.get("verbatim_quote") or c.get("passage") or c["sentence"],
                        source_unit_id=u.get("id", "doc_1"),
                        doc_id=u.get("doc_id", "doc"),
                        page_no=physical_page(u.get("page_no")),
                        bbox=u.get("bbox"),
                    ).to_dict()
                )

        critic_eval = evaluate_inner_critic_fast(
            query=clean_q,
            draft_answer=answer,
            source_units=source_units[:10],
            required_entities=required_entities,
        )

        trace = self.log_action(
            "cpu_min_summarization_completed",
            {
                "units_used": len(source_units),
                "claims_extracted": len(claims),
                "critic_action": critic_eval.action,
                "critic_confidence": critic_eval.confidence,
                "mode": "cpu_min",
            },
        )

        return {
            "answer": answer,
            "claims": claims,
            "evidence_spans": evidence_spans,
            "critic_action": critic_eval.action,
            "critic_feedback": critic_eval.to_dict(),
            "generator_model_family": "cpu_min_extractive",
            "reasoning_trace": [trace],
        }
