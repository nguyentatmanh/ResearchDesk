"""Number-drift detector for word problems / technical specs when user modifies numeric inputs."""

from __future__ import annotations

import re
from typing import Any

from utils.domain_guard import strip_accents

_NUM_RE = re.compile(r"(?<![A-Za-z0-9_.])\d+(?:[.,]\d+)?(?![0-9])")
_WORD_RE = re.compile(r"[a-zA-Z0-9À-ỹ]{3,}")
_STOPWORDS = {
    "trong", "cua", "nhung", "cac", "mot", "nhu", "the", "nao", "bao", "nhieu",
    "lam", "sao", "cho", "voi", "khi", "thi", "nay", "tai", "den", "tu", "sau",
    "truoc", "hay", "tinh", "tim", "giai", "thich", "neu", "roi", "duoc", "khong",
    "that", "with", "from", "this", "what", "when", "how", "and", "the", "for",
}


_LABEL_NUM_RE = re.compile(
    r"\b(?:thí dụ|thi du|ví dụ|vi du|bài|bai|câu|cau|mục|muc|phần|phan|hình|hinh|trang|bảng|bang|figure|fig\.?|example|section|page)\s*\d+(?:[.,]\d+)?\b",
    re.IGNORECASE,
)


def _extract_numbers(text: str) -> list[str]:
    cleaned = _LABEL_NUM_RE.sub(" ", text or "")
    seen: list[str] = []
    for m in _NUM_RE.findall(cleaned):
        norm = m.replace(",", ".")
        if norm not in seen:
            seen.append(norm)
    return seen


def _content_words(text: str) -> set[str]:
    folded = strip_accents((text or "").lower())
    return {w for w in _WORD_RE.findall(folded) if not w.isdigit() and w not in _STOPWORDS}


_UNIT_NUM_RE = re.compile(
    r"(?<![A-Za-z0-9_.])(\d+(?:[.,]\d+)?)\s*(km/h|m/s|km|m|cm|mm|h|gio|giờ|phút|phut|%|kg|g)\b",
    re.IGNORECASE,
)


def _extract_unit_numbers(text: str) -> list[tuple[str, str]]:
    out: list[tuple[str, str]] = []
    for num, unit in _UNIT_NUM_RE.findall(text or ""):
        n = num.replace(",", ".")
        u = unit.lower().replace("giờ", "h").replace("gio", "h")
        if (n, u) not in out:
            out.append((n, u))
    return out


def detect_number_drift(query: str, source_units: list[Any]) -> dict[str, Any]:
    """Detect when a query matches a source problem structurally but changes numeric values."""
    q_nums = _extract_numbers(query)
    q_unit = _extract_unit_numbers(query)
    if not q_nums or not source_units or not q_unit:
        return {"has_drift": False, "query_numbers": q_nums, "source_numbers": [], "added_in_query": [], "replaced_from_source": []}

    q_words = _content_words(query)
    best_unit_text = ""
    best_overlap = 0
    for u in source_units:
        txt = str(getattr(u, "text", None) or (u.get("text", "") if isinstance(u, dict) else str(u)))
        u_words = _content_words(txt)
        overlap = len(q_words & u_words)
        if overlap > best_overlap:
            best_overlap = overlap
            best_unit_text = txt

    if best_overlap < 3 or not best_unit_text:
        return {"has_drift": False, "query_numbers": q_nums, "source_numbers": [], "added_in_query": [], "replaced_from_source": []}

    s_nums = _extract_numbers(best_unit_text)
    if not s_nums:
        return {"has_drift": False, "query_numbers": q_nums, "source_numbers": [], "added_in_query": [], "replaced_from_source": []}

    # Prefer unit-matched pairs (e.g. '90 km' vs '70 km') to avoid listing unrelated OCR digits
    q_unit = _extract_unit_numbers(query)
    s_unit = _extract_unit_numbers(best_unit_text)
    q_set, s_set = set(q_nums), set(s_nums)
    # If every unit-bearing number in the query already exists in the source text, it is not a drift
    if q_unit and all(n in s_set for n, _ in q_unit):
        return {
            "has_drift": False,
            "query_numbers": q_nums,
            "source_numbers": s_nums,
            "added_in_query": [],
            "replaced_from_source": [],
            "overlap_terms": best_overlap,
        }
    added_unit = [f"{n} {u}" for n, u in q_unit if n not in s_set]
    replaced_unit = [f"{n} {u}" for n, u in s_unit if n not in q_set and any(u == qu for _, qu in q_unit)]

    added_in_query = added_unit[:3] if added_unit else [n for n in q_nums if n not in s_set][:3]
    replaced_from_source = replaced_unit[:3] if replaced_unit else [n for n in s_nums if n not in q_set][:3]
    has_drift = bool(added_in_query and replaced_from_source)
    return {
        "has_drift": has_drift,
        "query_numbers": q_nums,
        "source_numbers": s_nums,
        "added_in_query": added_in_query,
        "replaced_from_source": replaced_from_source,
        "overlap_terms": best_overlap,
    }
