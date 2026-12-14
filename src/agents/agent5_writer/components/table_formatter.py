"""
Smart Adaptive Table Intent Detector & Zero-Hallucination Verified Table Compiler (Wave 59).

Decides when verified research findings should be presented as a structured Markdown table
(explicit table requests, comparisons, benchmarks, experimental results, parameters/metrics)
and provides both:
  1. Strict GFM table formatting + numeric/citation auditing for LLM-structured tables.
  2. A deterministic, 0%-hallucination fallback table compiler that operates strictly over
     already-verified finding lines (never touching raw unverified source chunks).
"""

from __future__ import annotations

import re
from typing import Any

from core.citation_audit import _missing_numeric_literals, _numeric_literals

EXPLICIT_TABLE_REQUEST_RE = re.compile(
    r"(?:\b(?:lập\s+bảng|tạo\s+bảng|dạng\s+bảng|bảng\s+so\s+sánh|bảng\s+tổng\s+hợp|"
    r"bảng\s+kết\s+quả|bảng\s+thông\s+số|kẻ\s+bảng|xuất\s+bảng|"
    r"comparison\s+table|summary\s+table|markdown\s+table|results?\s+table|"
    r"in\s+a\s+table|create\s+a\s+table|build\s+a\s+table|tabulate|table\s+comparing)\b)",
    re.IGNORECASE,
)

SMART_TABULAR_QUERY_RE = re.compile(
    r"(?:\b(?:so\s+sánh|đối\s+chiếu|khác\s+nhau|vượt\s+trội|ưu\s+nhược\s+điểm|"
    r"kết\s+quả\s+thực\s+nghiệm|kết\s+quả\s+đánh\s+giá|kết\s+quả\s+nghiên\s+cứu|"
    r"hiệu\s+năng|hiệu\s+suất|thông\s+số|siêu\s+tham\s+số|tham\s+số|cấu\s+hình|"
    r"chỉ\s+số|độ\s+chính\s+xác|độ\s+nhạy|độ\s+đặc\s+hiệu|bảng\s*\d+|table\s*\d+|"
    r"compare|comparing|comparison|versus|vs\.?|outperform|difference\s+between|trade-?off|"
    r"benchmark|benchmarks|metrics?|parameters?|hyperparameters?|experimental\s+results?|"
    r"evaluation\s+results?|performance|ablation|precision|recall|f1(?:-?score)?|accuracy|"
    r"auc|roc|kappa|sharpe|latency|throughput|fid|bleu|rouge|perplexity)\b)",
    re.IGNORECASE,
)

_PURE_FORMULA_OR_DEF_RE = re.compile(
    r"(?:^\s*(?:nêu|trình\s+bày|viết|giải\s+thích|chứng\s+minh|tại\s+sao).{0,55}"
    r"(?:công\s+thức|phương\s+trình|hàm\s+mất\s+mát|định\s+lý|bước\s+hiệu\s+chỉnh|formula|equation|theorem|bias[- ]correction))|"
    r"(?:\b(?:là\s+gì|là\s+như\s+nào|nghĩa\s+là\s+gì|what\s+is|define)\b)",
    re.IGNORECASE,
)

_QUANT_SIGNAL_RE = re.compile(
    r"(?:\d+(?:[.,]\d+)?\s*%|±\s*\d|\d+[.,]\d+\s*(?:ms|s|Hz|kHz|MHz|GHz|GB|MB|KB|TB|M|B|K|epochs?|lần|điểm|px|mm|cm|km|mg|mL|eV)?\b|"
    r"\b(?:accuracy|precision|recall|f1|loss|auc|kappa|fid|is|sharpe|return|bleu|rouge|score|độ\s+chính\s+xác|độ\s+nhạy|độ\s+đặc\s+hiệu)\b[^.\n]{0,24}\d)",
    re.IGNORECASE,
)

_TRAILING_CITES_RE = re.compile(r"((?:\[\d+\]\s*)+)\.?$")

# Named metric extractors (canonical display label vi/en, regex matching metric + value)
_NAMED_METRICS: list[tuple[str, str, re.Pattern[str]]] = [
    (
        "Độ chính xác",
        "Accuracy",
        re.compile(
            r"(?:độ\s+chính\s+xác(?:\s+chung)?|accuracy)\s*(?:là|đạt|:|=|ở\s+mức|thấp\s+là|cao\s+là)?\s*"
            r"([+\-−]?\d+(?:[.,]\d+)?(?:\s*±\s*\d+(?:[.,]\d+)?)?\s*%?)",
            re.IGNORECASE,
        ),
    ),
    (
        "F1-score",
        "F1-score",
        re.compile(
            r"(?:f1(?:[- ]?score)?)\s*(?:là|đạt|:|=|ở\s+mức)?\s*"
            r"([+\-−]?\d+(?:[.,]\d+)?(?:\s*±\s*\d+(?:[.,]\d+)?)?\s*%?)",
            re.IGNORECASE,
        ),
    ),
    (
        "Precision",
        "Precision",
        re.compile(
            r"(?:precision|độ\s+chính\s+xác\s+tuyệt\s+đối)\s*(?:là|đạt|:|=|ở\s+mức)?\s*"
            r"([+\-−]?\d+(?:[.,]\d+)?(?:\s*±\s*\d+(?:[.,]\d+)?)?\s*%?)",
            re.IGNORECASE,
        ),
    ),
    (
        "Recall / Độ nhạy",
        "Recall / Sensitivity",
        re.compile(
            r"(?:recall|độ\s+nhạy(?:\s+chung)?|sensitivity)\s*(?:là|đạt|:|=|ở\s+mức)?\s*"
            r"([+\-−]?\d+(?:[.,]\d+)?(?:\s*±\s*\d+(?:[.,]\d+)?)?\s*%?)",
            re.IGNORECASE,
        ),
    ),
    (
        "Độ đặc hiệu",
        "Specificity",
        re.compile(
            r"(?:độ\s+đặc\s+hiệu(?:\s+chung)?|specificity)\s*(?:là|đạt|:|=|ở\s+mức)?\s*"
            r"([+\-−]?\d+(?:[.,]\d+)?(?:\s*±\s*\d+(?:[.,]\d+)?)?\s*%?)",
            re.IGNORECASE,
        ),
    ),
    (
        "Loss",
        "Loss",
        re.compile(
            r"(?:(?:valid|train|test)?\s*loss|độ\s+mất\s+mát)\s*(?:là|đạt|:|=|ở\s+mức)?\s*"
            r"([+\-−]?\d+(?:[.,]\d+)?(?:\s*±\s*\d+(?:[.,]\d+)?)?\s*%?)",
            re.IGNORECASE,
        ),
    ),
    (
        "Kappa",
        "Kappa",
        re.compile(
            r"(?:chỉ\s+số\s+)?kappa\s*(?:là|đạt|:|=|ở\s+mức)?\s*"
            r"([+\-−]?\d+(?:[.,]\d+)?(?:\s*±\s*\d+(?:[.,]\d+)?)?)",
            re.IGNORECASE,
        ),
    ),
    (
        "AUC",
        "AUC",
        re.compile(
            r"\b(?:roc[- ]?)?auc\s*(?:là|đạt|:|=|ở\s+mức)?\s*"
            r"([+\-−]?\d+(?:[.,]\d+)?(?:\s*±\s*\d+(?:[.,]\d+)?)?\s*%?)",
            re.IGNORECASE,
        ),
    ),
    (
        "IS",
        "IS",
        re.compile(
            r"(?:inception\s+score|\bis\b)\s*(?:là|đạt|:|=|of)?\s*"
            r"(\d+(?:[.,]\d+)?(?:\s*±\s*\d+(?:[.,]\d+)?)?)",
            re.IGNORECASE,
        ),
    ),
    (
        "FID",
        "FID",
        re.compile(
            r"\bfid\b\s*(?:là|đạt|:|=|of)?\s*"
            r"(\d+(?:[.,]\d+)?(?:\s*±\s*\d+(?:[.,]\d+)?)?)",
            re.IGNORECASE,
        ),
    ),
    (
        "Sharpe Ratio",
        "Sharpe Ratio",
        re.compile(
            r"(?:sharpe(?:\s+ratio)?|tỷ\s+số\s+sharpe)\s*(?:là|đạt|:|=|of)?\s*"
            r"([+\-−]?\d+(?:[.,]\d+)?)",
            re.IGNORECASE,
        ),
    ),
]


def clean_table_cell(val: Any) -> str:
    """Normalizes whitespace and escapes bare pipes outside `$...$` math spans."""
    s = " ".join(str(val or "").split()).strip()
    parts = re.split(r"(\$[^$\n]+\$)", s)
    s = "".join(p if (p.startswith("$") and p.endswith("$")) else p.replace("|", "\\|") for p in parts)
    return s or "—"


def format_gfm_table(headers: list[str], rows: list[list[str]]) -> str:
    """Formats aligned GFM table: left-align text columns, center-align numeric/citation columns."""
    clean_headers = [clean_table_cell(h) for h in headers]
    clean_rows = [[clean_table_cell(c) for c in row] for row in rows]
    align_cells = [":---"]
    for col_idx in range(1, len(clean_headers)):
        col_vals = [r[col_idx] for r in clean_rows]
        mostly_num_or_cite = all(
            v == "—" or (len(v) <= 28 and bool(re.search(r"(?:\d|\[\d+\])", v)))
            for v in col_vals
        )
        align_cells.append(":---:" if mostly_num_or_cite else ":---")
    md_lines = [
        "| " + " | ".join(clean_headers) + " |",
        "| " + " | ".join(align_cells) + " |",
        *["| " + " | ".join(r) + " |" for r in clean_rows],
    ]
    return "\n".join(md_lines)


def should_format_as_table(
    query: str,
    finding_lines: list[str],
    report_data: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """
    Determines whether the verified findings should be presented as a Markdown table.
    Balances smart auto-tabulation for metrics/parameters/comparisons against keeping
    pure definitions and math derivations in crisp readable prose.
    """
    if report_data is not None and report_data.get("status") != "ANSWERED_DIRECT_QUOTE":
        return {"should_table": False, "reason": "non_answered_status", "explicit": False}
    clean_lines = [ln.strip() for ln in (finding_lines or []) if ln and ln.strip() and not ln.strip().startswith(">")]
    if len(clean_lines) < 2:
        return {"should_table": False, "reason": "too_few_findings", "explicit": False}

    q = str(query or "").strip()
    if EXPLICIT_TABLE_REQUEST_RE.search(q):
        return {"should_table": True, "reason": "explicit_table_request", "explicit": True}

    # Avoid turning pure formula/definition explanations into awkward tables
    math_block_lines = sum(1 for ln in clean_lines if "$$" in ln or "\\frac{" in ln or "\\leftarrow" in ln)
    if _PURE_FORMULA_OR_DEF_RE.search(q) and not re.search(
        r"\b(?:so\s+sánh|compare|versus|vs\.?|bảng|table|kết\s+quả\s+thực\s+nghiệm|thông\s+số|siêu\s+tham\s+số|benchmark)\b",
        q,
        re.IGNORECASE,
    ):
        return {"should_table": False, "reason": "pure_formula_or_definition", "explicit": False}
    if math_block_lines >= max(1, len(clean_lines) - 1) and not re.search(
        r"\b(?:so\s+sánh|compare|versus|vs\.?|bảng|table)\b", q, re.IGNORECASE
    ):
        return {"should_table": False, "reason": "equation_heavy_prose", "explicit": False}

    quant_lines = sum(1 for ln in clean_lines if _QUANT_SIGNAL_RE.search(ln))
    if SMART_TABULAR_QUERY_RE.search(q):
        # Comparison / benchmark / metrics / parameter queries: trigger whenever >=2 claims exist
        # and either >=1 claim has quantitative metrics OR it's a direct comparison query
        is_compare = bool(
            re.search(r"\b(?:so\s+sánh|đối\s+chiếu|khác\s+nhau|ưu\s+nhược\s+điểm|compare|comparison|versus|vs\.?)\b", q, re.IGNORECASE)
        )
        if quant_lines >= 2 or (is_compare and len(clean_lines) >= 2):
            return {"should_table": True, "reason": "smart_comparison_or_metric_query", "explicit": False}
        if quant_lines >= 1 and len(clean_lines) >= 2 and re.search(
            r"\b(?:thông\s+số|siêu\s+tham\s+số|kết\s+quả|hiệu\s+năng|chỉ\s+số|parameters?|hyperparameters?|metrics?|results?|performance|bảng|table)\b",
            q,
            re.IGNORECASE,
        ):
            return {"should_table": True, "reason": "smart_metric_or_param_query", "explicit": False}

    # Data-driven fallback: >=3 numeric metric findings even without explicit keywords
    if quant_lines >= 3:
        return {"should_table": True, "reason": "quantitative_findings_cluster", "explicit": False}

    return {"should_table": False, "reason": "prose_preferred", "explicit": False}


def audit_and_format_llm_table(
    parsed: Any,
    finding_lines: list[str],
    allowed_ref_ids: set[int],
) -> tuple[str | None, str]:
    """
    Validates LLM-produced `{headers, rows}` JSON strictly against `finding_lines` and `allowed_ref_ids`,
    returning `(table_markdown, reason)`. Rejects any unapproved number or out-of-range citation.
    """
    if not isinstance(parsed, dict):
        return None, "invalid_json_object"
    headers = parsed.get("headers")
    rows = parsed.get("rows")
    if (
        not isinstance(headers, list)
        or not (2 <= len(headers) <= 7)
        or not all(isinstance(h, str) and h.strip() for h in headers)
        or not isinstance(rows, list)
        or len(rows) < 2
    ):
        return None, "invalid_table_shape"

    clean_headers = [clean_table_cell(h) for h in headers]
    clean_rows: list[list[str]] = []
    for row in rows:
        if not isinstance(row, list) or len(row) != len(clean_headers):
            return None, "row_width_mismatch"
        clean_rows.append([clean_table_cell(cell) for cell in row])

    table_md = format_gfm_table(clean_headers, clean_rows)
    source_blob = "\n".join(finding_lines)
    allowed_nums = _numeric_literals(source_blob, for_source=True)
    table_nums = _numeric_literals(table_md)
    missing_nums = _missing_numeric_literals(table_nums, allowed_nums, table_md, source_blob)
    if missing_nums:
        return None, f"unapproved_numeric_literals:{sorted(missing_nums)}"

    cited_in_table = {int(m.group(1)) for m in re.finditer(r"(?<!\\)\[(\d+)\]", table_md)}
    if not cited_in_table or not (cited_in_table <= allowed_ref_ids):
        return None, f"invalid_citations:{sorted(cited_in_table)}"
    return table_md, "ok"


def _split_finding_and_cites(line: str) -> tuple[str, str]:
    s = line.strip()
    m = _TRAILING_CITES_RE.search(s)
    if not m:
        return s, ""
    cites = " ".join(f"[{n}]" for n in re.findall(r"\[(\d+)\]", m.group(1)))
    body = s[: m.start()].strip()
    return body, cites


def _extract_subject_and_detail(body: str) -> tuple[str, str]:
    """
    Splits a verified claim cleanly into `(subject, detail)` using ONLY verbatim substrings
    so every cell passes strict post-Writer audit without altering words or numbers.
    """
    # 1. Explicit `**Label:** detail` or `Label: detail`
    m_colon = re.match(r"^(?:\*\*)?([^:.\n]{3,64}?)(?:\*\*)?:\s+(.+)$", body)
    if m_colon and not re.search(r"\d+[.,]\d+\s*%", m_colon.group(1)):
        return m_colon.group(1).strip(), m_colon.group(2).strip()

    # 1.5 Embedded comparison clause `..., trong đó <Subject> (chỉ )?đạt ...`
    m_embedded = re.search(
        r",\s*(?:trong\s+đó|còn|nhưng|whereas|while)\s+([^,.\n]{4,70}?)\s+"
        r"((?:chỉ\s+|lại\s+chỉ\s+)?(?:đạt(?:\s+được)?|cho\s+kết\s+quả|có\s+(?:độ|chỉ\s+số|hiệu|giá\s+trị)|achieved?|reached?|scored?).+)$",
        body,
        re.IGNORECASE,
    )
    if m_embedded:
        subj = m_embedded.group(1).strip(" ,;:-")
        detail = m_embedded.group(2).strip()
        if subj and detail:
            return subj, detail

    # 2. Split before main metric/comparison verb (`đạt`, `cho kết quả`, `cho thấy`, `achieved`, etc.)
    m_verb = re.search(
        r"\s+(?=(?:(?:chỉ\s+|lại\s+chỉ\s+)?đạt(?:\s+được)?|cho\s+kết\s+quả|cho\s+thấy|"
        r"có\s+(?:độ|chỉ\s+số|hiệu|giá\s+trị|tỷ\s+lệ)|"
        r"ghi\s+nhận|thu\s+được|vượt|thấp\s+hơn|cao\s+hơn|tốt\s+hơn|"
        r"achieved?|obtained?|reached?|scored?|reported?|shows?|yields?|outperforms?|has\s+(?:a|an)?)\b)",
        body,
        re.IGNORECASE,
    )
    if m_verb and 4 <= m_verb.start() <= 110:
        subj = body[: m_verb.start()].strip(" ,;:-")
        detail = body[m_verb.start() :].strip()
        if subj and detail and len(detail) >= 6:
            return subj, detail

    # 3. Split on first comma after a concise leading clause
    m_comma = re.match(r"^([^,\n]{6,60}),\s+(.+)$", body)
    if m_comma:
        return m_comma.group(1).strip(), m_comma.group(2).strip()

    return "", body


def build_deterministic_verified_table(
    query: str,
    finding_lines: list[str],
    *,
    lang: str = "vi",
) -> str | None:
    """
    Deterministically formats `>= 2` verified finding lines into a clean, aligned Markdown table
    strictly from verbatim verified substrings (0% hallucination, 100% offline-capable).
    Returns `None` if findings do not yield a genuinely cleaner table than prose.
    """
    is_en = str(lang or "").lower().startswith("en")
    parsed_items: list[tuple[str, str, dict[str, str]]] = []
    for raw in finding_lines:
        body, cites = _split_finding_and_cites(raw)
        if not body or not cites:
            continue
        metrics: dict[str, str] = {}
        for vi_lbl, en_lbl, pat in _NAMED_METRICS:
            m = pat.search(body)
            if m:
                key = en_lbl if is_en else vi_lbl
                metrics[key] = m.group(1).strip()
        parsed_items.append((body, cites, metrics))

    if len(parsed_items) < 2:
        return None

    # Strategy 1: Shared Named-Metric Matrix when >=2 rows have extracted named metrics and distinct subjects
    metric_counts: dict[str, int] = {}
    for _, _, m_dict in parsed_items:
        for k in m_dict:
            metric_counts[k] = metric_counts.get(k, 0) + 1
    active_metrics = [k for k, _ in sorted(metric_counts.items(), key=lambda kv: (-kv[1], kv[0]))][:4]

    if len(active_metrics) >= 2 and sum(1 for _, _, md in parsed_items if md) >= 2:
        matrix_rows: list[list[str]] = []
        valid_subjects = 0
        for body, cites, m_dict in parsed_items:
            if not m_dict:
                continue
            subj, _ = _extract_subject_and_detail(body)
            if not subj:
                continue
            valid_subjects += 1
            row = [subj, *[m_dict.get(col, "—") for col in active_metrics], cites]
            matrix_rows.append(row)
        if len(matrix_rows) >= 2 and valid_subjects == len(matrix_rows):
            # Ensure we didn't drop non-metric findings silently — only use matrix when it covers >=70% of findings
            if len(matrix_rows) >= max(2, int(len(parsed_items) * 0.7)):
                subj_hdr = "Method / Subject" if is_en else "Phương pháp / Đối tượng"
                src_hdr = "Source" if is_en else "Nguồn"
                return format_gfm_table([subj_hdr, *active_metrics, src_hdr], matrix_rows)

    # Strategy 2: Clean 3-column structured comparison / parameter summary table (`Subject | Key Result / Value | Source`)
    rows: list[list[str]] = []
    for body, cites, _ in parsed_items:
        subj, detail = _extract_subject_and_detail(body)
        if not subj or not detail:
            return None
        rows.append([subj, detail, cites])

    if len(rows) < 2:
        return None
    # Reject degenerate tables where every row has the exact same subject and no metric structure
    unique_subjs = {r[0].casefold() for r in rows}
    if len(unique_subjs) == 1 and not any(_QUANT_SIGNAL_RE.search(r[1]) for r in rows):
        return None

    headers = (
        ["Subject / Parameter", "Verified Result / Specification", "Source"]
        if is_en
        else ["Hạng mục / Phương pháp", "Kết quả / Thông số đã xác minh", "Nguồn"]
    )
    return format_gfm_table(headers, rows)
