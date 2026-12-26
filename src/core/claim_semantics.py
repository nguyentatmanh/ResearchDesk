"""
Deterministic Semantic, Mathematical, Negation, Comparative-Direction & Derived-Claim Guards.

Shared across Reader, Summarizer, FactChecker (`verifier.py`, `judge.py`), Citation Audit,
and Post-Writer Verification (`write_with_citation_audit`) so every execution mode (`cpu_min`,
`cpu_max`, `gemini`, `gpu_finetune`, `gpu_max`, `hybrid`) enforces identical zero-hallucination
invariants:
  1. Safe HTML tag removal that NEVER strips `<` or `>` mathematical inequalities (`x < 3 and y > 2`).
  2. Structural math normalization preserving superscripts (`^`) vs subscripts (`_`), signs,
     inequalities (`<`, `>`, `<=`, `>=`, `!=`), and domain constraints (`x != 0`, `t >= 0`).
  3. Enclosing-sentence negation/polarity, conditional framing, universal quantifier, and
     directed comparative relation (`A > B` vs `B > A`) verification (EN + VI).
  4. Deterministic `derived_claim` operand & arithmetic verification (`92% - 81% = 11 pp`,
     distinguishing percentage points `pp` from relative change `%`, and blocking cross-split subtraction).
"""

from __future__ import annotations

import math
import re
import unicodedata
from typing import Any, Mapping, Optional, Sequence

from utils.bilingual import expand_bilingual_tokens

# =====================================================================
# 1. Safe HTML Tag Stripping & Structural Math Normalization
# =====================================================================

_KNOWN_HTML_TAG_RE = re.compile(
    r"</?(?:br|p|div|span|b|i|u|em|strong|table|thead|tbody|tfoot|tr|td|th|"
    r"ul|ol|li|a|img|code|pre|blockquote|h[1-6]|hr|font|small|big|mark|del|ins|"
    r"caption|section|article|header|footer|nav|main|figure|figcaption|think)"
    r"(?:\s+[^<>]{0,200})?/?>",
    re.IGNORECASE,
)
_HTML_SUP_RE = re.compile(r"<sup(?:\s+[^<>]{0,80})?>(.*?)</sup>", re.IGNORECASE | re.DOTALL)
_HTML_SUB_RE = re.compile(r"<sub(?:\s+[^<>]{0,80})?>(.*?)</sub>", re.IGNORECASE | re.DOTALL)

_UNICODE_SUPER_MAP = str.maketrans({
    "⁰": "0", "¹": "1", "²": "2", "³": "3", "⁴": "4",
    "⁵": "5", "⁶": "6", "⁷": "7", "⁸": "8", "⁹": "9",
    "⁺": "+", "⁻": "-", "⁼": "=", "⁽": "(", "⁾": ")",
    "ⁿ": "n", "ⁱ": "i",
})
_UNICODE_SUB_MAP = str.maketrans({
    "₀": "0", "₁": "1", "₂": "2", "₃": "3", "₄": "4",
    "₅": "5", "₆": "6", "₇": "7", "₈": "8", "₉": "9",
    "₊": "+", "₋": "-", "₌": "=", "₍": "(", "₎": ")",
    "ₐ": "a", "ₑ": "e", "ₕ": "h", "ᵢ": "i", "ⱼ": "j",
    "ₖ": "k", "ₗ": "l", "ₘ": "m", "ₙ": "n", "ₒ": "o",
    "ₚ": "p", "ᵣ": "r", "ₛ": "s", "ₜ": "t", "ᵤ": "u",
    "ᵥ": "v", "ₓ": "x",
})
_UNICODE_SUPER_RE = re.compile(r"[⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻⁼⁽⁾ⁿⁱ]+")
_UNICODE_SUB_RE = re.compile(r"[₀₁₂₃₄₅₆₇₈₉₊₋₌₍₎ₐₑₕᵢⱼₖₗₘₙₒₚᵣₛₜᵤᵥₓ]+")


def strip_html_tags_preserve_math(text: str) -> str:
    """
    Removes genuine HTML tags (`<br>`, `<p>`, `<div>`, etc.) while converting `<sup>`/`<sub>`
    to explicit `^{...}`/`_{...}` and NEVER deleting mathematical inequalities like `x < 3 and y > 2`.
    """
    if not text:
        return ""
    s = re.sub(r"<br\s*/?>", " ", text, flags=re.IGNORECASE)
    s = _HTML_SUP_RE.sub(lambda m: f"^{{{m.group(1).strip()}}}", s)
    s = _HTML_SUB_RE.sub(lambda m: f"_{{{m.group(1).strip()}}}", s)
    s = _KNOWN_HTML_TAG_RE.sub(" ", s)
    return s


_PDF_LIGATURE_MAP = str.maketrans({
    "\ufb00": "ff",
    "\ufb01": "fi",
    "\ufb02": "fl",
    "\ufb03": "ffi",
    "\ufb04": "ffl",
})


def normalize_pdf_symbol_font_text(text: str) -> str:
    """
    Normalizes legacy APS / Oxford / IOP / MathTime Symbol-font PDF extraction mojibake
    and typographic ligatures while preserving ordinary prose:
      - `þ` (U+00FE) in numeric/uncertainty contexts (`36þ5`, `0.09þ0.03`, ` þ5`) -> ` +`
      - `¼` (U+00BC) as a mathematical equals sign (`z ¼ 0.09`, `SNR ¼ 24`) -> ` = `
      - Standard PDF ligatures (`ﬁ` -> `fi`, `ﬂ` -> `fl`, `ﬀ` -> `ff`, `ﬃ` -> `ffi`, `ﬄ` -> `ffl`).
    """
    if not text:
        return ""
    s = text.translate(_PDF_LIGATURE_MAP)
    if "þ" in s:
        s = re.sub(r"(?<=[\d\)\]}])þ(?=[\d\(\[{.,])", " +", s)
        s = re.sub(r"(?<=[\s(\[{=¼])þ(?=\s*\d)", "+", s)
        s = re.sub(r"(?<=\d)\s+þ\s+(?=\d)", " + ", s)
    if "¼" in s:
        s = re.sub(r"(?<=[A-Za-zΑ-Ωα-ω\)\]}])\s*¼\s*(?=[−+\-\dA-Za-zΑ-Ωα-ω\(\[\{])", " = ", s)
        s = re.sub(r"(?<=\s)¼(?=\s*[−+\-\dA-Za-zΑ-Ωα-ω\(\[\{])", "=", s)
    return s


def expand_unicode_scripts_preserving_role(text: str) -> str:
    """
    Expands Unicode superscripts (`x²` -> `x^2`) and subscripts (`x₂` -> `x_2`) BEFORE any
    NFKC normalization so `^` and `_` are never conflated.
    """
    if not text:
        return ""
    s = _UNICODE_SUPER_RE.sub(
        lambda m: "^" + m.group(0).translate(_UNICODE_SUPER_MAP),
        text,
    )
    s = _UNICODE_SUB_RE.sub(
        lambda m: "_" + m.group(0).translate(_UNICODE_SUB_MAP),
        s,
    )
    return s


def normalize_math_preserving_structure(text: str) -> str:
    """
    Normalizes PDF ligatures (`ﬁ` -> `fi`), legacy Symbol-font math operators (`þ` -> `+`, `¼` -> `=`),
    Unicode math operators (`−` -> `-`, `×` -> `*`, `≤` -> `<=`, `≥` -> `>=`, `≠` -> `!=`),
    and braces (`^{2}` -> `^2`, `_{2}` -> `_2`) while strictly keeping superscripts (`^`) and
    subscripts (`_`) distinct.
    """
    if not text:
        return ""
    expanded = expand_unicode_scripts_preserving_role(normalize_pdf_symbol_font_text(text))
    nfkc = unicodedata.normalize("NFKC", expanded)
    nfkc = (
        nfkc.replace("−", "-")
        .replace("–", "-")
        .replace("×", "*")
        .replace("⋅", "*")
        .replace("∗", "*")
        .replace("\\cdot", "*")
        .replace("\\times", "*")
        .replace("\\leq", "<=")
        .replace("\\le", "<=")
        .replace("≤", "<=")
        .replace("\\geq", ">=")
        .replace("\\ge", ">=")
        .replace("≥", ">=")
        .replace("\\neq", "!=")
        .replace("\\ne", "!=")
        .replace("≠", "!=")
    )
    # Normalize single-token braces x^{2} -> x^2 and x_{2} -> x_2 while keeping ^ vs _
    nfkc = re.sub(r"\^\s*\{\s*([A-Za-z0-9+-]+)\s*\}", r"^\1", nfkc)
    nfkc = re.sub(r"_\s*\{\s*([A-Za-z0-9+-]+)\s*\}", r"_\1", nfkc)
    nfkc = re.sub(r"([\\^_])\s+([A-Za-z0-9])", r"\1\2", nfkc)
    return " ".join(nfkc.split())


_SCRIPT_TOKEN_RE = re.compile(r"(?<![A-Za-z0-9])([A-Za-zΑ-Ωα-ω]+)\s*([\^_])\s*\{?\s*([A-Za-z0-9+-]+)\s*\}?")
_DOMAIN_CONSTRAINT_RE = re.compile(
    r"(?:\b(?:for|with|where|when|provided|given|assuming|if|với|khi|điều\s+kiện)\s+"
    r"[A-Za-zΑ-Ωα-ω0-9_]+\s*(?:!=|≠|\\neq|\\ne|>|<|>=|≤|≥|<=|\bkhác\s+0\b|\bnon-?zero\b))"
    r"|(?:,\s*[A-Za-zΑ-Ωα-ω0-9_]+\s*(?:!=|≠|\\neq|\\ne)\s*0\b)",
    re.IGNORECASE,
)
_UNCONDITIONAL_DOMAIN_CLAIM_RE = re.compile(
    r"\b(?:for\s+all|for\s+every|for\s+any|với\s+mọi|cho\s+mọi|luôn\s+đúng\s+với\s+mọi)\b",
    re.IGNORECASE,
)
_RELATION_EXPR_RE = re.compile(
    r"(?<![A-Za-z0-9_\\^])([A-Za-zΑ-Ωα-ω](?:[\^_][A-Za-z0-9]+)?)\s*(<=|>=|!=|=|<|>)\s*([−+-]?\d+(?:\.\d+)?)(?![A-Za-z0-9_])"
)


def check_math_and_domain_consistency(claim_text: str, evidence_text: str) -> tuple[bool, str]:
    """
    Verifies mathematical formulas, subscripts vs superscripts (`x_2` vs `x^2`),
    inequality directions (`x < 3` vs `x > 3`), signs (`-4` vs `4`), and explicit
    domain constraints (`x / x = 1 for x != 0`).
    """
    if not claim_text or not evidence_text:
        return True, "ok"

    c_norm = normalize_math_preserving_structure(claim_text.replace("$$", " ").replace("$", " "))
    e_norm = normalize_math_preserving_structure(evidence_text.replace("$$", " ").replace("$", " "))

    # 1. Subscript vs superscript role swap on the same base variable & index (e.g., x_2 vs x^2)
    c_scripts = {(m.group(1), m.group(2), m.group(3)) for m in _SCRIPT_TOKEN_RE.finditer(c_norm)}
    e_scripts = {(m.group(1), m.group(2), m.group(3)) for m in _SCRIPT_TOKEN_RE.finditer(e_norm)}
    for base, role, idx in c_scripts:
        if (base, role, idx) in e_scripts:
            continue
        opposite = "_" if role == "^" else "^"
        if (base, opposite, idx) in e_scripts:
            return False, f"math_subscript_superscript_mismatch:{base}{role}{idx}_vs_{base}{opposite}{idx}"

    # 2. Variable relation / inequality / sign conflict (e.g., x > 3 when source says x < 3, or x = -4 vs x = 4)
    c_rels = [(m.group(1), m.group(2), float(m.group(3))) for m in _RELATION_EXPR_RE.finditer(c_norm)]
    e_rels = [(m.group(1), m.group(2), float(m.group(3))) for m in _RELATION_EXPR_RE.finditer(e_norm)]
    if c_rels and e_rels:
        for c_var, c_op, c_val in c_rels:
            same_var = [(e_op, e_val) for e_var, e_op, e_val in e_rels if e_var == c_var]
            if not same_var:
                continue
            # Direct sign flip on same variable & magnitude (e.g. x = 4 vs x = -4)
            if any(
                e_op == c_op and abs(c_val) > 0 and math.isclose(c_val, -e_val, abs_tol=1e-9)
                for e_op, e_val in same_var
            ):
                return False, f"math_sign_mismatch:{c_var}{c_op}{c_val}"
            # Direct inequality reversal on same variable & bound (e.g. x > 3 vs x < 3)
            same_bound = [e_op for e_op, e_val in same_var if math.isclose(c_val, e_val, abs_tol=1e-9)]
            if same_bound and c_op not in same_bound:
                incompatible = {
                    "<": {">", ">=", "="},
                    "<=": {">"},
                    ">": {"<", "<=", "="},
                    ">=": {"<"},
                    "=": {"!=", "<", ">"},
                    "!=": {"="},
                }
                if any(e_op in incompatible.get(c_op, set()) for e_op in same_bound):
                    return False, f"math_operator_mismatch:{c_var}{c_op}{c_val}"

    # 3. Domain constraint preservation on rational/singular identities (e.g., x / x = 1 requires x != 0)
    has_rational_or_log = bool(re.search(r"(?:/|\\frac|\blog\b|\bln\b|\bsqrt\b|√)", c_norm)) and "=" in c_norm
    if has_rational_or_log:
        matching_sents = _find_matching_sentences(claim_text, evidence_text)
        for sent in matching_sents:
            if _DOMAIN_CONSTRAINT_RE.search(sent):
                if _UNCONDITIONAL_DOMAIN_CLAIM_RE.search(claim_text) or not _DOMAIN_CONSTRAINT_RE.search(claim_text):
                    return False, "missing_domain_constraint"

    return True, "ok"


# =====================================================================
# 2. Negation, Conditional Framing, Quantifiers & Directed Relations
# =====================================================================

_MASK_NON_NEGATION_RE = re.compile(
    r"\b(?:"
    r"không\s+(?:khí|gian|hàng|lực|phận|độ|chỉ|những)|chân\s+không|"
    r"không\s+(?:cân\s+(?:đối|bằng)|đồng\s+(?:đều|nhất|bộ)|hợp\s+lệ|tuyến\s+tính|đối\s+xứng|(?:có\s+)?giám\s+sát|liên\s+tục|tập\s+trung)|"
    r"(?:tổng\s+)?bằng\s+không|"
    r"(?:tiến\s+(?:về|tới)|hội\s+tụ\s+về|về(?:\s+phía)?|gần|tại|lớn\s+hơn|nhỏ\s+hơn)\s+không|"
    r"(?:vector|vectơ|véc-?tơ|ma\s+trận|số|mốc|gốc|tọa\s+độ)\s+không"
    r"(?!\s+(?:có|chứa|được|cần|phải|thể|đổi|đạt|giữ|ổn|bền|đúng|bằng|tồn|hội|tăng|giảm|vượt|nhỏ|lớn|khác|cho\s+phép|hỗ\s+trợ|phụ\s+thuộc))|"
    r"(?:hay|hoặc)\s+không|"
    r"(?:có|đúng|đạt|yes|true)\s*/\s*(?:không|sai|chưa|no|false)|"
    r"chẳng\s+(?:hạn|những)|"
    r"chưa\s+kể(?:\s+(?:đến|tới))?|"
    r"chưa\s+từng\s+(?:thấy|gặp|biết|xuất\s+hiện|được\s+(?:thấy|nhìn\s+thấy|huấn\s+luyện))|"
    r"not\s+only|non-?zero|khác\s+0|"
    r"(?:khi|nếu|nhánh|trường\s+hợp|if|when|on|branch)\s+['\"`]?(?:no|false|sai|không|khong|fail|invalid|reject)"
    r")\b"
    r"|\[condition:\s*[^\[\]]{1,32}\]"
    r"|\[(?:no|false|sai|không|khong|fail|invalid|reject)\]"
    r"|(?:!=|≠|\\neq|\\ne)\s*0\b",
    re.IGNORECASE,
)

_SUBGROUP_NEG_DESCRIPTOR_RE = re.compile(
    r"(?:\b(?:farmers?|respondents?|users?|patients?|participants?|subjects?|individuals?|people|"
    r"households?|firms?|workers?|students?|groups?|models?|systems?|methods?|those)\s+"
    r"(?:who|that|which)\s+(?:do|does|did|have|has|had|are|is|were|was)\s+not\b|"
    r"\b(?:for|among|in|of|under|by)\s+['\"`]?(?:no|none)['\"`]?\s+(?:respondents?|group|category|column|arm|cohort|users?|farmers?)\b|"
    r"['\"`]no['\"`]\s+(?:respondents?|group|category|column)\b|"
    r"(?:những\s+)?(?:người|nông\s+dân|hộ|nhóm|bệnh\s+nhân|đối\s+tượng)\s+không\s+(?:sử\s+dụng|dùng|tham\s+gia)\b)",
    re.IGNORECASE,
)

_BINARY_NO_COLUMN_SOURCE_RE = re.compile(
    r"(?:\|\s*no\s*\||(?:\byes\b[^\n]{0,40}\bno\b|\bno\b[^\n]{0,40}\byes\b)|\bnon-[a-z]{3,}\b)",
    re.IGNORECASE,
)

_CONTRASTIVE_REFUTATION_RE = re.compile(
    r"(?:,\s*|;\s*|\s+)(?:"
    r"(?:chứ\s+)?không\s+phải(?:\s+là)?|"
    r"thay\s+vì|"
    r"rather\s+than|"
    r"instead\s+of|"
    r"(?:,\s*|;\s*)not(?=\s+(?:a|an|the|\d|[A-Z]))"
    r")\s+(.+)$",
    re.IGNORECASE,
)

_NEGATED_THRESHOLD_REFUTATION_RE = re.compile(
    r"(?:,\s*|;\s*|\s+(?:và|nhưng|nên|and|but)\s+)"
    r"(?:không\s+(?:đạt(?:\s+(?:mức|ngưỡng))?|vượt(?:\s+quá)?|đáp\s+ứng)|"
    r"(?:does|do|did)\s+not\s+(?:reach|meet|achieve|exceed)|"
    r"fails?\s+to\s+(?:reach|meet|achieve|exceed))"
    r"\s+(.+)$",
    re.IGNORECASE,
)
_THRESHOLD_REFUTATION_CUE_RE = re.compile(
    r"(?:ý\s+nghĩa(?:\s+thống\s+kê)?|ngưỡng|mức|p[- ]?value|\bp\s*[<≤]|"
    r"\bsignifican(?:ce|t)\b|\bthreshold\b|\balpha\b|α)",
    re.IGNORECASE,
)

_ABSENCE_CLAUSE_RE = re.compile(
    r"(?:^|[,;.]\s*|\s+(?:và|nhưng|mà|and|but)\s+)"
    r"(?:[^,;.]{0,48}?\s+)?(?:"
    r"không\s+(?:sử\s+dụng|dùng|áp\s+dụng|chứa|bao\s+gồm|"
    r"cung\s+cấp(?:\s+(?:dữ\s+liệu|kết\s+quả|thông\s+tin|số\s+liệu))?(?:\s+(?:cho|về))?|"
    r"báo\s+cáo|liệt\s+kê|đánh\s+giá|trình\s+bày|đề\s+cập(?:\s+(?:đến|tới))?|"
    r"có\s+(?:cơ\s+chế|dữ\s+liệu|thông\s+tin|kết\s+quả)(?:\s+(?:cho|về))?)|"
    r"(?:does|do|did)\s+not\s+(?:use|employ|utilize|contain|include|"
    r"provide(?:\s+(?:data|results?))?(?:\s+for)?|report|list|evaluate|mention)"
    r")\s+([^,;.]+)",
    re.IGNORECASE,
)

_REFUTATION_FILLER_WORDS = frozenset({
    "the", "and", "for", "with", "from", "into", "that", "this", "these", "those",
    "data", "result", "results", "value", "values", "score", "scores", "method", "methods",
    "model", "models", "mechanism", "architecture", "algorithm", "algorithms", "metric", "metrics",
    "table", "figure", "paper", "document", "using", "used", "only", "any", "all",
    "các", "của", "cho", "với", "trên", "trong", "tại", "khi", "như", "hoặc", "hay",
    "cơ", "chế", "dữ", "liệu", "kết", "quả", "thông", "tin", "số", "mô", "hình",
    "phương", "pháp", "thuật", "toán", "kiến", "trúc", "giá", "trị", "chỉ", "bảng",
})


def _refuted_targets_absent_from_source(refuted_fragment: str, source_text: str) -> bool:
    """
    Returns True iff `refuted_fragment` contains at least one concrete numeric or entity target
    and NONE of those targets appear in `source_text` (preventing false refutation of facts
    that the source actually supports).
    """
    frag = (refuted_fragment or "").strip(" .!?;:()[]\"'")
    if not frag or not source_text:
        return False
    src_low = source_text.lower()
    nums = re.findall(r"\b\d+(?:[.,]\d+)?\b", frag)
    if nums:
        for n in nums:
            norm_n = n.replace(",", ".")
            if re.search(rf"(?<!\d){re.escape(norm_n)}(?!\d)", src_low.replace(",", ".")):
                return False
        return True
    # Check multi-word hyphenated identifiers first (e.g., `Self-Attention`, `Vision-Transformer`)
    hyphen_terms = re.findall(r"\b[A-Za-z0-9]+(?:-[A-Za-z0-9]+)+\b", frag)
    if hyphen_terms:
        for ht in hyphen_terms:
            ht_l = ht.lower()
            ht_space = ht_l.replace("-", " ")
            if ht_l in src_low or ht_space in src_low:
                return False
        return True
    # Check salient tokens (acronyms like PPO/A2C/SAC or content terms >= 3 chars)
    raw_toks = re.findall(r"[A-Za-z0-9À-ỹ]+", frag)
    salient = [
        t for t in raw_toks
        if (t.lower() not in _REFUTATION_FILLER_WORDS)
        and (len(t) >= 3 or (len(t) >= 2 and any(ch.isupper() or ch.isdigit() for ch in t)))
    ]
    if not salient:
        return False
    for tok in salient:
        if re.search(rf"(?<!\w){re.escape(tok.lower())}(?!\w)", src_low):
            return False
    return True


def strip_refuted_contrastive_clause(claim_text: str, source_text: str) -> str:
    """
    For contrastive false-premise refutations (`"U-Net đạt 0.7756, không phải 98.5%"`,
    `"Uses CNNs, rather than Self-Attention"`) or verified negated threshold tails
    (`"p-value là 0.1018, không đạt mức ý nghĩa thống kê p < 0.01"`), returns the affirmed
    positive clause ONLY when the refuted target is demonstrably absent from `source_text`
    (and for threshold tails, mathematically consistent with the observed value). Otherwise
    returns `claim_text` untouched so deceptive claims still fail.
    """
    if not claim_text or not source_text:
        return claim_text or ""
    m = _CONTRASTIVE_REFUTATION_RE.search(claim_text)
    if m:
        positive_part = claim_text[: m.start()].strip(" ,;:")
        refuted_part = m.group(1).strip(" .!?;:")
        if len(positive_part) >= 12 and refuted_part and _refuted_targets_absent_from_source(refuted_part, source_text):
            return positive_part

    m_thr = _NEGATED_THRESHOLD_REFUTATION_RE.search(claim_text)
    if m_thr:
        positive_part = claim_text[: m_thr.start()].strip(" ,;:")
        refuted_part = m_thr.group(1).strip(" .!?;:")
        if (
            len(positive_part) >= 16
            and refuted_part
            and _THRESHOLD_REFUTATION_CUE_RE.search(refuted_part)
            and _refuted_targets_absent_from_source(refuted_part, source_text)
        ):
            thr_nums = [float(n.replace(",", ".")) for n in re.findall(r"\b\d+(?:[.,]\d+)?\b", refuted_part)]
            if len(thr_nums) == 1:
                thr_val = thr_nums[0]
                is_p_thr = bool(re.search(r"(?:p[- ]?value|\bp\s*[<≤]|ý\s+nghĩa|significan|alpha|α)", refuted_part, re.I))
                if is_p_thr:
                    obs_ps = [
                        float(pm.group(1).replace(",", "."))
                        for pm in re.finditer(
                            r"(?:p[- ]?values?\s*(?:là|of|=|:)?|wild\s+p\s*(?:=|:)?)\s*(0[.,]\d+)",
                            positive_part + "\n" + source_text,
                            re.I,
                        )
                    ]
                    if obs_ps and any(p_val >= thr_val for p_val in obs_ps) and all(p_val >= thr_val for p_val in obs_ps[:1]):
                        return positive_part
                else:
                    pos_nums = [float(n.replace(",", ".")) for n in re.findall(r"\b\d+(?:[.,]\d+)?\b", positive_part)]
                    if pos_nums and pos_nums[-1] < thr_val:
                        return positive_part
    return claim_text

_NEGATION_CUE_RE = re.compile(
    r"\b(?:"
    r"it\s+is\s+(?:false|not\s+true|untrue|incorrect)\s+that|"
    r"false\s+that|not\s+true\s+that|untrue\s+that|contrary\s+to\s+the\s+(?:claim|belief|view)\s+that|"
    r"no\s+evidence\s+that|refutes?\s+that|disproves?\s+that|"
    r"not|no|never|neither|nor|cannot|can't|couldn't|wouldn't|shouldn't|won't|"
    r"didn't|doesn't|don't|isn't|aren't|wasn't|weren't|hasn't|haven't|hadn't|"
    r"without|lack|lacks|lacking|fail|fails|failed|unable|ineffective|insignificant|"
    r"sai\s+khi\s+(?:nói|cho)\s+rằng|không\s+(?:đúng|phải)(?:\s+là|\s+rằng)?|"
    r"bác\s+bỏ(?:\s+việc|\s+rằng)?|phủ\s+nhận|không|chưa|chẳng|vô\s+hiệu|thất\s+bại"
    r")\b",
    re.IGNORECASE,
)

_CONDITIONAL_FRAMING_RE = re.compile(
    r"(?:^|[,;]\s*)\b(?:"
    r"if|unless|whether|assuming\s+that|suppose\s+that|hypothesize\s+that|in\s+case|"
    r"nếu|trừ\s+khi|giả\s+sử|giả\s+định\s+rằng|liệu\s+rằng|liệu"
    r")\b",
    re.IGNORECASE,
)

_UNIVERSAL_QUANTIFIER_RE = re.compile(
    r"\b(?:all|every|always|universally|in\s+all\s+cases|tất\s+cả|mọi|luôn\s+luôn|trong\s+mọi\s+trường\s+hợp)\b",
    re.IGNORECASE,
)
_EXISTENTIAL_HEDGE_RE = re.compile(
    r"\b(?:some|sometimes|occasionally|in\s+one\s+case|certain|một\s+số|đôi\s+khi|thỉnh\s+thoảng|vài)\b",
    re.IGNORECASE,
)

_NON_ENTITY_MODIFIERS = frozenset({
    "cao", "thấp", "lớn", "nhỏ", "nhanh", "chậm", "tốt", "kém", "ít", "nhiều", "mạnh", "yếu",
    "hơn", "nhất", "bằng", "vượt", "kết", "quả", "giá", "trị", "tỷ", "lệ", "điểm", "mức",
    "higher", "lower", "greater", "smaller", "faster", "slower", "better", "worse", "less", "more",
    "than", "is", "was", "are", "were", "the", "and", "or", "by", "in", "on", "at", "of",
    "theo", "trong", "với", "cho", "của", "đạt", "có",
})

_ENTITY_PHRASE = (
    r"(?<!\w)(?:(?:phương\s+pháp|mo\s+hinh|mô\s+hình|phuong\s+phap|nhóm|nhom|hệ\s+thống|nghiệm\s+thức|"
    r"method|model|group|system|variant|config|baseline|treatment|approach)\s+)?"
    r"[A-Za-z0-9][A-Za-z0-9._-]*(?!\w)"
)

_GREATER_REL_RE = re.compile(
    rf"(?P<lhs>{_ENTITY_PHRASE})\s+(?:cao\s+hơn|cao\s+hon|lớn\s+hơn|lon\s+hon|nhanh\s+hơn|nhanh\s+hon|"
    rf"tốt\s+hơn|tot\s+hon|mạnh\s+hơn|vượt(?:\s+trội)?(?:\s+hơn)?|vuot(?:\s+troi)?(?:\s+hon)?|"
    rf"(?<!thấp\s)(?<!thap\s)(?<!nhỏ\s)(?<!nho\s)(?<!chậm\s)(?<!cham\s)(?<!kém\s)(?<!kem\s)(?<!ít\s)(?<!it\s)(?<!yếu\s)hơn|"
    rf"outperforms?|exceeds?|surpasses?|beats?|"
    rf"(?:is|was|are|were)\s+(?:higher|greater|larger|faster|better|superior)\s+than)\s+(?P<rhs>{_ENTITY_PHRASE})",
    re.IGNORECASE,
)
_LESS_REL_RE = re.compile(
    rf"(?P<lhs>{_ENTITY_PHRASE})\s+(?:thấp\s+hơn|thap\s+hon|nhỏ\s+hơn|nho\s+hon|chậm\s+hơn|cham\s+hon|"
    rf"kém\s+hơn|kem\s+hon|ít\s+hơn|it\s+hon|yếu\s+hơn|"
    rf"underperforms?|lags?\s+behind|"
    rf"(?:is|was|are|were)\s+(?:lower|smaller|slower|worse|less|inferior)\s+than)\s+(?P<rhs>{_ENTITY_PHRASE})",
    re.IGNORECASE,
)


def has_clause_negation(text: str) -> bool:
    if not text:
        return False
    masked = _MASK_NON_NEGATION_RE.sub(" ", unicodedata.normalize("NFC", text))
    return bool(_NEGATION_CUE_RE.search(masked))


def normalize_entity_key(raw: str) -> str:
    cleaned = re.sub(
        r"^(?:phương\s+pháp|phuong\s+phap|mô\s+hình|mo\s+hinh|nhóm|nhom|hệ\s+thống|nghiệm\s+thức|"
        r"method|model|group|system|variant|config|baseline|treatment|approach)\s+",
        "",
        (raw or "").strip(),
        flags=re.IGNORECASE,
    )
    norm = cleaned.strip(".,;:()[] ").lower()
    return "" if norm in _NON_ENTITY_MODIFIERS else norm


def extract_directed_entity_pairs(text: str) -> list[tuple[str, str]]:
    """Returns canonical `(higher_or_superior_entity, lower_or_inferior_entity)` pairs."""
    norm = unicodedata.normalize("NFC", text or "")
    if has_clause_negation(norm):
        return []
    pairs: list[tuple[str, str]] = []
    for m in _GREATER_REL_RE.finditer(norm):
        lhs = normalize_entity_key(m.group("lhs"))
        rhs = normalize_entity_key(m.group("rhs"))
        if lhs and rhs and lhs != rhs:
            pairs.append((lhs, rhs))
    for m in _LESS_REL_RE.finditer(norm):
        lhs = normalize_entity_key(m.group("lhs"))
        rhs = normalize_entity_key(m.group("rhs"))
        if lhs and rhs and lhs != rhs:
            pairs.append((rhs, lhs))
    return list(dict.fromkeys(pairs))


_BINARY_TABLE_HEADER_RE = re.compile(
    r"\b(?:có\s*/\s*không|đúng\s*/\s*sai|yes\s*/\s*no|true\s*/\s*false)\b",
    re.IGNORECASE,
)
_BINARY_VERDICT_LINE_RE = re.compile(r"^(?:KHÔNG|CÓ|YES|NO|TRUE|FALSE|ĐÚNG|SAI)$")
_BINARY_VERDICT_INLINE_RE = re.compile(r"\b(?:KHÔNG|CÓ|YES|NO|TRUE|FALSE|ĐÚNG|SAI)\b")
_TABLE_CAPTION_LINE_RE = re.compile(r"^\s*(?:Bảng|Table|Tab\.)\s*[A-Z]?\d+[:.\s]", re.IGNORECASE)
_TABLE_END_PROSE_RE = re.compile(r"^\s*(?:Nguồn|Source|Note|Notes|Chú\s+thích)\s*:", re.IGNORECASE)

_MATRIX_NEGATION_RE = re.compile(
    r"\b(?:"
    r"it\s+is\s+(?:false|not\s+true|untrue|incorrect)\s+that|"
    r"false\s+that|not\s+true\s+that|untrue\s+that|"
    r"contrary\s+to\s+the\s+(?:claim|belief|view)\s+that|"
    r"no\s+evidence\s+that|refutes?\s+that|disproves?\s+that|"
    r"sai\s+khi\s+(?:nói|cho)\s+rằng|"
    r"không\s+(?:đúng|phải)(?:\s+là|\s+rằng|\s+khi\s+(?:nói|cho)\s+rằng)|"
    r"bác\s+bỏ(?:\s+việc|\s+rằng)?|phủ\s+nhận(?:\s+việc|\s+rằng)?"
    r")\b",
    re.IGNORECASE,
)
_CONTRASTIVE_CLAUSE_SPLIT_RE = re.compile(
    r";\s*"
    r"|\s*,\s*(?=(?:tuy\s+nhiên|nhưng|song|mà|còn|trong\s+khi|trái\s+lại|ngược\s+lại|"
    r"however|whereas|while|but|yet|not|never|không|chưa|chẳng|rather\s+than|instead\s+of)\b)"
    r"|\s+(?=(?:tuy\s+nhiên|nhưng|song|trong\s+khi|whereas|while|however|rather\s+than|instead\s+of|"
    r"(?:but|and|yet|mà|còn)\s+(?:not|never|no|cannot|did\s+not|does\s+not|do\s+not|was\s+not|were\s+not|"
    r"is\s+not|are\s+not|has\s+not|have\s+not|had\s+not|didn't|doesn't|don't|wasn't|weren't|isn't|aren't|"
    r"không|chưa|chẳng)|"
    r"but\s+[A-Za-zÀ-ỹ0-9_-]+(?:\s+[A-Za-zÀ-ỹ0-9_-]+){0,3}\s+(?:did\s+not|does\s+not|do\s+not|"
    r"was\s+not|were\s+not|is\s+not|are\s+not|has\s+not|have\s+not|had\s+not|cannot|not|never|"
    r"didn't|doesn't|don't|không|chưa|chẳng))\b)",
    re.IGNORECASE,
)


def _expand_binary_verdict_table_segments(source_text: str) -> list[str] | None:
    """
    Regroups binary-verdict tables (e.g., Vietnamese `Có/Không` or English `Yes/No` diagnostic tables)
    into one logical sentence per data row (`<caption> — <row label & test result> <VERDICT>`),
    handling BOTH newline-separated `SourceUnit` text and flattened single-line `EvidenceSpan` quotes.
    Returns None when `source_text` does not contain a binary-verdict table.
    """
    if not source_text or not _BINARY_TABLE_HEADER_RE.search(source_text):
        return None
    if not _BINARY_VERDICT_INLINE_RE.search(source_text):
        return None

    # Multiline vertical table (e.g. PyMuPDF column-per-line extraction of Bảng 4 / Bảng 6)
    if "\n" in source_text:
        raw_lines = [ln.strip() for ln in source_text.splitlines() if ln.strip()]
        has_verdict_line = any(_BINARY_VERDICT_LINE_RE.match(ln) for ln in raw_lines)
        if has_verdict_line:
            out_sents: list[str] = []
            prose_buf: list[str] = []
            in_table = False
            caption = ""
            row_buf: list[str] = []

            def _flush_prose_lines() -> None:
                if not prose_buf:
                    return
                joined = " ".join(prose_buf).strip()
                prose_buf.clear()
                if joined:
                    parts = re.split(
                        r"(?<!\bEq\.)(?<!\bFig\.)(?<!\bTab\.)(?<!\bSec\.)(?<!\bal\.)(?<!\bvs\.)(?<!\be\.g\.)(?<!\bi\.e\.)(?<=[.!?])\s+",
                        joined,
                    )
                    out_sents.extend(p.strip() for p in parts if p and p.strip())

            for ln in raw_lines:
                if _TABLE_CAPTION_LINE_RE.match(ln):
                    _flush_prose_lines()
                    if row_buf:
                        out_sents.append(" ".join(row_buf))
                        row_buf.clear()
                    caption = ln
                    in_table = False
                    continue
                if _BINARY_TABLE_HEADER_RE.search(ln):
                    _flush_prose_lines()
                    in_table = True
                    row_buf.clear()
                    continue
                if in_table:
                    if _TABLE_END_PROSE_RE.match(ln) or (len(ln) >= 55 and ln.endswith(".")):
                        if row_buf:
                            out_sents.append(" ".join(row_buf))
                            row_buf.clear()
                        in_table = False
                        prose_buf.append(ln)
                        continue
                    row_buf.append(ln)
                    if _BINARY_VERDICT_LINE_RE.match(ln):
                        row_text = " ".join(row_buf).strip()
                        out_sents.append(f"{caption} — {row_text}" if caption else row_text)
                        row_buf.clear()
                else:
                    # Skip short column-header labels sitting immediately between a table caption and `Có/Không`
                    if caption and len(ln) <= 32 and not ln.endswith(".") and not prose_buf:
                        continue
                    prose_buf.append(ln)
            if row_buf:
                out_sents.append(" ".join(row_buf))
            _flush_prose_lines()
            if out_sents:
                return out_sents

    # Single-line flattened binary-verdict table quote (e.g. Citation Audit `ev_1`)
    m_hdr = _BINARY_TABLE_HEADER_RE.search(source_text)
    if m_hdr:
        prefix = source_text[: m_hdr.start()].strip()
        body = source_text[m_hdr.end() :].strip()
        if body and _BINARY_VERDICT_INLINE_RE.search(body):
            m_cap = re.search(
                r"((?:Bảng|Table|Tab\.)\s*[A-Z]?\d+[:.\s][^.;]{3,90}?)(?=\s+(?:Sai\s+sót|Tiêu\s+chí|Chỉ\s+tiêu|Biến|Kết\s+quả\s+kiểm\s+định|Metric|Test|Item|Error)\b|$)",
                prefix,
                re.IGNORECASE,
            )
            caption = m_cap.group(1).strip() if m_cap else prefix[:90].strip()
            row_chunks = [
                c.strip()
                for c in re.sub(
                    r"\b(KHÔNG|CÓ|YES|NO|TRUE|FALSE|ĐÚNG|SAI)\b\s+",
                    r"\1\n",
                    body,
                ).splitlines()
                if c and c.strip()
            ]
            if len(row_chunks) >= 2:
                out_flat: list[str] = []
                for chunk in row_chunks:
                    if _BINARY_VERDICT_INLINE_RE.search(chunk):
                        out_flat.append(f"{caption} — {chunk}" if caption else chunk)
                    else:
                        out_flat.append(chunk)
                return out_flat
    return None


def _split_source_sentences(source_text: str) -> list[str]:
    if not source_text:
        return []
    tabular = _expand_binary_verdict_table_segments(source_text)
    if tabular:
        return tabular
    parts = re.split(
        r"(?<!\bEq\.)(?<!\bFig\.)(?<!\bTab\.)(?<!\bSec\.)(?<!\bal\.)(?<!\bvs\.)(?<!\be\.g\.)(?<!\bi\.e\.)(?<=[.!?])\s+|\n+",
        source_text,
    )
    return [p.strip() for p in parts if p and p.strip()]


def _split_mixed_polarity_clauses(sent: str) -> list[str]:
    """
    Splits a compound non-matrix-negated sentence into sibling clauses when it mixes
    affirmative and negated findings (e.g., `"không có đa cộng tuyến, tuy nhiên có phương sai
    sai số thay đổi, không có tự tương quan"`). Never splits matrix-negation frames
    like `"It is false that..."` or `"Sai khi nói rằng..."`.
    """
    if not sent or _MATRIX_NEGATION_RE.search(sent):
        return [sent] if sent else []
    primary = [p.strip(" ,;") for p in _CONTRASTIVE_CLAUSE_SPLIT_RE.split(sent) if p and len(p.strip(" ,;")) >= 8]
    if not primary:
        return [sent]
    expanded: list[str] = []
    for piece in primary:
        if ", " in piece:
            sub = [s.strip(" ,;") for s in re.split(r",\s+", piece) if s and len(s.strip(" ,;")) >= 10]
            if len(sub) >= 2:
                # Re-attach consequence/conclusion clauses (`vậy ...`, `do đó ...`, `nên ...`, `therefore ...`)
                # to their premise so `VIF=4,20, vậy mô hình không có đa cộng tuyến` stays ONE unit.
                merged_sub: list[str] = [sub[0]]
                for nxt in sub[1:]:
                    if re.match(
                        r"^(?:vậy|do\s+đó|vì\s+vậy|vì\s+thế|nên|suy\s+ra|cho\s+nên|qua\s+đó|"
                        r"therefore|thus|hence|consequently|so\s+that|so)\b",
                        nxt,
                        re.IGNORECASE,
                    ):
                        merged_sub[-1] = f"{merged_sub[-1]}, {nxt}"
                    else:
                        merged_sub.append(nxt)
                if len(merged_sub) >= 2:
                    sub_pols = {has_clause_negation(s) for s in merged_sub}
                    # Only split on bare commas when sibling comma-clauses genuinely mix affirmative & negated findings
                    # and are not just a lead-in framing phrase before a single finding.
                    if len(sub_pols) == 2 and not re.search(
                        r"(?:cho\s+thấy|chỉ\s+ra|xác\s+nhận|trình\s+bày|shows?|indicates?|reveals?|demonstrates?)\s*$",
                        merged_sub[0],
                        re.IGNORECASE,
                    ):
                        expanded.extend(merged_sub)
                        continue
        expanded.append(piece)
    if len(expanded) >= 2 and len({has_clause_negation(c) for c in expanded}) == 2:
        return expanded
    return [sent]


def _resolve_sentence_polarity_for_claim(
    sent: str,
    c_exp: set[str],
    c_nums: set[str],
    pol_stop: frozenset[str] | set[str],
) -> tuple[bool, str]:
    """
    Evaluates the polarity (`has_clause_negation`) of `sent` with respect to a specific claim.
    For single-polarity sentences (and all matrix-negated sentences), returns `(has_clause_negation(sent), sent)`.
    For compound sentences mixing affirmative and negated clauses, selects the sibling clause
    that best matches the claim's distinctive content tokens and numbers.
    """
    clauses = _split_mixed_polarity_clauses(sent)
    if len(clauses) < 2:
        return has_clause_negation(sent), sent

    clause_tok_sets: list[set[str]] = []
    token_df: dict[str, int] = {}
    for cl in clauses:
        toks = _with_predicate_stems({
            w for w in re.findall(r"[a-zA-Z0-9À-ỹ]+", cl.lower())
            if len(w) >= 3 and w not in pol_stop
        })
        clause_tok_sets.append(toks)
        for t in toks:
            token_df[t] = token_df.get(t, 0) + 1

    c_pred_exp = _with_predicate_stems(c_exp)
    best_idx = 0
    best_score = -1.0
    for idx, (cl, toks) in enumerate(zip(clauses, clause_tok_sets)):
        shared = c_pred_exp & toks
        raw_score = sum(3.0 if token_df.get(t, 0) == 1 else 0.5 for t in shared)
        if c_nums:
            cl_nums = {n.replace(",", ".") for n in re.findall(r"\b\d+(?:[.,]\d+)?\b", cl)}
            raw_score += 3.0 * len(c_nums & cl_nums)
        # Smoothed clause-containment normalization so a long lead-in clause ("Kết quả kiểm định ... cho thấy ...")
        # never outscores a focused sibling finding clause ("tuy nhiên có phương sai sai số thay đổi").
        score = raw_score / float(len(toks) + 2)
        if score > best_score:
            best_score = score
            best_idx = idx

    if best_score <= 0:
        return has_clause_negation(sent), sent
    chosen = clauses[best_idx]
    return has_clause_negation(chosen), chosen


_CLAIM_CONTRASTIVE_SPLIT_RE = _CONTRASTIVE_CLAUSE_SPLIT_RE


def _split_claim_contrastive_clauses(claim: str) -> list[str]:
    """
    Splits a claim ONLY on explicit contrastive/negation connectors (`, not ...`, `but not ...`,
    `, không ...`, `, whereas ...`, `, tuy nhiên ...`, `; ...`) — never on bare framing commas
    (`"Trên mô hình GPT-3 175B, ..."`).
    Returns multiple clauses ONLY when they genuinely mix affirmative and negated polarity.
    """
    if not claim or _MATRIX_NEGATION_RE.search(claim):
        return [claim] if claim else []
    parts = [p.strip(" ,;") for p in _CLAIM_CONTRASTIVE_SPLIT_RE.split(claim) if p and len(p.strip(" ,;")) >= 8]
    if len(parts) >= 2 and len({has_clause_negation(p) for p in parts}) == 2:
        return parts
    return [claim]


_CONTRASTIVE_GLUE_STOP = frozenset({
    "but", "and", "yet", "while", "whereas", "however", "though", "although", "despite",
    "than", "rather", "instead", "the", "for", "with", "from", "into", "onto", "that",
    "this", "these", "those", "của", "cho", "với", "trên", "trong", "khi", "còn", "mà",
    "song", "hay", "hoặc", "các", "những", "làm", "tuy", "nhiên",
})


def _mixed_polarity_claim_matches_sentence(
    claim_clauses: list[str],
    sent: str,
    pol_stop: frozenset[str] | set[str],
) -> tuple[bool, str]:
    """
    When BOTH the claim and the source sentence contain mixed-polarity sibling clauses
    (e.g., `"91.2% on validation split, not test split"` or `"reduced latency, but did not reduce memory"`),
    verifies both per-clause polarity alignment AND contrastive concept exclusivity so swapped
    metrics, subjects, or splits are deterministically rejected as `CONTRADICT`.
    Returns `(all_aligned, first_mismatched_source_clause)`.
    """
    sent_clauses = _split_mixed_polarity_clauses(sent)
    if len(claim_clauses) < 2 or len(sent_clauses) < 2:
        return False, sent

    pol_stop_ext = set(pol_stop) | _CONTRASTIVE_GLUE_STOP

    def _clause_stems(text: str) -> set[str]:
        raw = {
            w for w in re.findall(r"[a-zA-Z0-9À-ỹ]+", text.lower())
            if len(w) >= 3 and w not in pol_stop_ext
        }
        return _with_predicate_stems(expand_bilingual_tokens(text, raw))

    pos_src_clauses = [sc for sc in sent_clauses if not has_clause_negation(sc)]
    neg_src_clauses = [sc for sc in sent_clauses if has_clause_negation(sc)]
    if not pos_src_clauses or not neg_src_clauses:
        return False, sent

    pos_src_stems = set().union(*(_clause_stems(sc) for sc in pos_src_clauses))
    neg_src_stems = set().union(*(_clause_stems(sc) for sc in neg_src_clauses))
    pos_only_src = pos_src_stems - neg_src_stems
    neg_only_src = neg_src_stems - pos_src_stems

    claim_stems_list = [_clause_stems(cc) for cc in claim_clauses]
    shared_claim_stems = set.intersection(*claim_stems_list) if claim_stems_list else set()

    for c_cl, c_stems in zip(claim_clauses, claim_stems_list):
        c_cl_neg = has_clause_negation(c_cl)
        c_distinctive = c_stems - shared_claim_stems
        if not c_cl_neg:
            # Affirmative claim clause MUST NOT claim a distinctive target that exists ONLY in negated source clauses
            if c_distinctive and (c_distinctive & neg_only_src):
                return False, neg_src_clauses[0]
            if c_distinctive and not (c_distinctive & pos_src_stems):
                return False, neg_src_clauses[0]
        else:
            # Negated claim clause MUST match negated source content and MUST NOT invert a positive-only target
            if c_distinctive:
                if not (c_distinctive & neg_src_stems):
                    return False, pos_src_clauses[0]
                if (c_distinctive & pos_only_src) and not (c_distinctive & neg_only_src):
                    return False, pos_src_clauses[0]

        c_cl_low = c_cl.lower()
        c_cl_toks = {w for w in re.findall(r"[a-zA-Z0-9À-ỹ]+", c_cl_low) if len(w) >= 3}
        c_cl_exp = _with_predicate_stems(expand_bilingual_tokens(c_cl, c_cl_toks))
        c_cl_nums = {n.replace(",", ".") for n in re.findall(r"\b\d+(?:[.,]\d+)?\b", c_cl_low)}
        s_cl_neg, s_cl = _resolve_sentence_polarity_for_claim(sent, c_cl_exp, c_cl_nums, pol_stop)
        if s_cl_neg != c_cl_neg:
            return False, s_cl
        s_cl_toks = _with_predicate_stems({w for w in re.findall(r"[a-zA-Z0-9À-ỹ]+", s_cl.lower()) if len(w) >= 3})
        if not (c_cl_exp & s_cl_toks) and c_cl_low.strip(" .!?") not in s_cl.lower():
            return False, s_cl
    return True, ""


def _extract_clause_markers(text: str) -> set[str]:
    """Extracts sub-figure/clause identifiers like '(a)', '(b)', '(1)', 'model a', 'group b' that 3+ char tokenizers skip."""
    low = (text or "").lower()
    markers: set[str] = set()
    for m in re.finditer(r"\(([a-z0-9]{1,3})\)", low):
        markers.add(f"({m.group(1)})")
    for m in re.finditer(
        r"\b(?:model|method|group|config|variant|system|agent|structure|nhóm|mô\s+hình|phương\s+pháp|cấu\s+trúc|hình|phần|mục)\s+\(?([a-z0-9]{1,2})\)?(?!\w)",
        low,
    ):
        markers.add(f"({m.group(1)})")
    return markers


def _with_plural_stems(words: set[str]) -> set[str]:
    out = set(words)
    for w in words:
        if len(w) >= 4 and w.isascii() and w.isalpha():
            if w.endswith("ies") and len(w) >= 5:
                out.add(w[:-3] + "y")
            elif w.endswith("s") and not w.endswith("ss"):
                out.add(w[:-1])
    return out


def _with_predicate_stems(words: set[str]) -> set[str]:
    """Normalize regular English noun plurals and verb tense inflections (`improved`/`improve` -> `improv`)."""
    base = _with_plural_stems(words)
    out = set(base)
    for w in base:
        if len(w) >= 5 and w.isascii() and w.isalpha():
            if w.endswith("ied") and len(w) >= 6:
                out.add(w[:-3] + "y")
            elif w.endswith("ed"):
                stem = w[:-2]
                if len(stem) >= 3:
                    out.add(stem)
                    out.add(w[:-1])
                    if len(stem) >= 4 and stem[-1] == stem[-2]:
                        out.add(stem[:-1])
            elif w.endswith("ing") and len(w) >= 6:
                stem = w[:-3]
                if len(stem) >= 3:
                    out.add(stem)
                    out.add(stem + "e")
                    if len(stem) >= 4 and stem[-1] == stem[-2]:
                        out.add(stem[:-1])
            elif w.endswith("e") and len(w) >= 5:
                out.add(w[:-1])
    return out


def _find_matching_sentences(claim_text: str, source_text: str) -> list[str]:
    sents = _split_source_sentences(source_text)
    if not sents:
        return [source_text] if source_text else []
    c_clean = re.sub(r"\[\d+\]", " ", claim_text or "").strip().lower().rstrip(".,;:!?")
    if not c_clean:
        return sents[:1]
    exact_sents = [s for s in sents if c_clean in s.lower()]
    if exact_sents:
        return exact_sents
    c_words = {w for w in re.findall(r"[a-zA-Z0-9À-ỹ]+", c_clean) if len(w) >= 3}
    c_expanded = _with_plural_stems(expand_bilingual_tokens(claim_text, c_words))
    c_markers = _extract_clause_markers(claim_text)
    c_nums = {n.replace(",", ".") for n in re.findall(r"\b\d+(?:[.,]\d+)?\b", c_clean) if len(n) >= 2 or "." in n or "," in n}
    scored: list[tuple[float, str]] = []
    for s in sents:
        s_low = s.lower()
        s_words = _with_plural_stems({w for w in re.findall(r"[a-zA-Z0-9À-ỹ]+", s_low) if len(w) >= 3})
        s_markers = _extract_clause_markers(s)
        s_nums = {n.replace(",", ".") for n in re.findall(r"\b\d+(?:[.,]\d+)?\b", s_low)} if c_nums else set()
        overlap = len(c_expanded & s_words) + 3 * len(c_markers & s_markers) + 2 * len(c_nums & s_nums)
        if c_markers and s_markers and not (c_markers & s_markers):
            overlap = max(0, overlap - 2)
        if overlap > 0:
            scored.append((overlap / max(len(c_words) + len(c_markers) + len(c_nums), 1), s))
    scored.sort(key=lambda item: item[0], reverse=True)
    if not scored:
        return sents[:1]
    top_score = scored[0][0]
    # Only keep runner-up sentences when they are genuinely close to the best-matching sentence
    best = [s for sc, s in scored[:2] if sc >= top_score * 0.85]
    return best or [scored[0][1]]


_SPLIT_CONTEXT = re.compile(
    r"\b(?:tập|bộ|dữ liệu)\s+(?:dữ liệu\s+)?(?:huấn luyện|kiểm thử|kiểm tra|xác thực|thẩm định|train|dev|test|validation)"
    r"|\(\s*(?:validation|test|training|train|dev|holdout|huấn luyện|kiểm thử|xác thực)\s*\)"
    r"|\|\s*(?:validation|test|training|train|dev|holdout|huấn luyện|kiểm thử|xác thực)\s*(?:\(%\)\s*)?(?=\|)"
    r"|\b(?:test(?:ing)?|train(?:ing)?|validation|valid|dev(?:elopment)?|val|holdout)(?=[ -]+(?:set|split|data(?:set)?|samples?|accuracy|performance|results?|score|loss|f1|bleu|precision|recall)\b)"
    r"|\b(?:test(?:ing)?|train(?:ing)?|validation|valid|dev(?:elopment)?|val|holdout)\s*:"
    r"|\b(?:on|for|in)\s+(?:the\s+)?(?:test|train|dev|validation|holdout)\b", re.I)
_METRIC = {
    "accuracy": r"accuracy|độ chính xác", "precision": r"precision|độ chính xác dương",
    "recall": r"recall|độ bao phủ", "f1": r"f1(?:[ -]score)?", "bleu": r"bleu",
}
_CHANGE = {
    "up": r"increas(?:e[ds]?|ing)|rose|grew|tăng",
    "down": r"decreas(?:e[ds]?|ing)|reduc(?:e[ds]?|ing)|fell|dropped|giảm",
}
_CAUSE = re.compile(r"\b(?:causes?|caused|causal(?:ity)?|leads? to|led to|results? in|gây ra|dẫn đến|nhân quả|nguyên nhân)\b", re.I)
_ARITHMETIC_OP_CUE_RE = re.compile(
    r"\b(?:multiply(?:ing)?|multiplied|add(?:ing)?|added|subtract(?:ing)?|subtracted|"
    r"divid(?:e|ing|ed)|sum(?:ming)?|averag(?:e|ing)|minus|plus|times|product|difference|"
    r"quotient|mean|nhân|cộng|trừ|chia|tổng|hiệu|tích|thương|trung\s+bình)\b",
    re.IGNORECASE,
)
_ARITHMETIC_RESULTS_IN_RE = re.compile(
    r"\bresults?\s+in\s+(?:a\s+(?:difference|sum|total|product|quotient|mean|average|value|result)\s+of\s+)?"
    r"[−+-]?\d+(?:[.,]\d+)?(?:\s*(?:pp|điểm\s+phần\s+trăm))?(?:\s*[.,;)]|\s*$)",
    re.IGNORECASE,
)


def dataset_splits(text: str) -> set[str]:
    """Use explicit dataset contexts so that 'training time' and 'statistical test' stay distinct."""
    splits = {_normalize_split_name(m[0]) for m in _SPLIT_CONTEXT.finditer(" ".join(text.split()))}
    splits.update(_normalize_split_name(row.strip()) for row in text.splitlines() if _SPLIT_TAG_RE.fullmatch(row.strip()))
    return splits


def _tags(text: str, patterns: Mapping[str, str]) -> set[str]:
    return {key for key, pattern in patterns.items() if re.search(r"\b(?:" + pattern + r")\b", text, re.I)}


def _prepare_source_for_split_validation(source: str) -> str:
    """
    Preserve split-to-metric association in flattened PDF tables (e.g. `Valid` followed by
    `Loss/Accuracy/Precision/Recall/F1-score` lines) and unwrap soft PDF prose line breaks so
    a single sentence wrapped across 2-column PDF lines is never shattered into orphan fragments.
    """
    # PyMuPDF often merges a trailing table split label onto the end of the previous row
    # (e.g. "99,68% Valid\nLoss: 127,69%"). Detach trailing split labels onto their own line.
    pre_lines: list[str] = []
    for raw_ln in source.splitlines():
        m_tail = re.match(r"^(.+?\S)\s+(Train|Valid|Validation|Dev|Test)\s*$", raw_ln.strip())
        if m_tail and re.search(r"[\d%]", m_tail.group(1)):
            pre_lines.append(m_tail.group(1))
            pre_lines.append(m_tail.group(2))
        else:
            pre_lines.append(raw_ln)
    lines = pre_lines
    out_lines: list[str] = []
    active_split = ""
    metric_line_re = re.compile(
        r"^(?:loss|accuracy|precision|recall|f1(?:[ -]score)?|macro\s+avg|micro\s+avg|weighted\s+avg|"
        r"auc|bleu|rouge|mrr|ndcg|\d+(?:[.,]\d+)?\s*%?)\b",
        re.I,
    )
    for raw_ln in lines:
        ln = raw_ln.strip()
        if not ln:
            active_split = ""
            out_lines.append("")
            continue
        if _SPLIT_TAG_RE.fullmatch(ln):
            active_split = ln
            continue
        if active_split:
            if metric_line_re.match(ln):
                out_lines.append(f"{active_split} set {ln}")
                continue
            # Also attach standalone numeric cells right after metric name under same active split
            if re.fullmatch(r"[\d.,%\s/+-]+", ln):
                if out_lines:
                    out_lines[-1] = f"{out_lines[-1]} {ln}"
                else:
                    out_lines.append(f"{active_split} set {ln}")
                continue
            # New method or prose paragraph resets active table split header
            active_split = ""
        # Unwrap soft mid-sentence PDF line breaks in prose (keep hard breaks after sentence punctuation or bullets)
        if (
            out_lines
            and out_lines[-1]
            and not re.search(r"[.!?;:]$", out_lines[-1])
            and not re.match(r"^(?:[•●▪\-–—*]|\d+[.)]|(?:train|test|valid|validation|dev)\s+set\b)", ln, re.I)
            and not re.match(r"^(?:train|test|valid|validation|dev)\s+set\b", out_lines[-1], re.I)
        ):
            out_lines[-1] = f"{out_lines[-1]} {ln}"
        else:
            out_lines.append(ln)
    return "\n".join(out_lines)


_COORD_QUANTITY_CLAUSE_SPLIT_RE = re.compile(
    r"(?<=[.!?;])\s+|\n+|;\s*"
    r"|\s*,\s*(?:and|but|while|whereas|versus|vs\.?|và|còn|nhưng|trong\s+khi)\s+"
    r"|\s+(?:and|but|while|whereas|versus|vs\.?|và|còn|nhưng|trong\s+khi)\s+"
    r"|,\s+(?=[^,\d]{2,48}\d)",
    re.IGNORECASE,
)
_BINDING_METRICS = {
    **_METRIC,
    "loss": r"loss|mất mát",
    "auc": r"auroc|auc",
    "latency": r"latency|độ trễ",
    "memory": r"memory|vram|bộ nhớ",
    "ndcg": r"ndcg(?:@\d+)?",
    "mrr": r"mrr(?:@\d+)?",
}
_AGG_OR_DELTA_EXEMPT_RE = re.compile(
    r"\b(?:difference|delta|higher|lower|chênh\s+lệch|percentage\s+points?|điểm\s+phần\s+trăm|"
    r"between|ranged?|from\s+\d+\S*\s+to\s+\d+|average|mean|total|sum|trung\s+bình|tổng)\b",
    re.IGNORECASE,
)


_BINDING_SUBJECT_RE = re.compile(r"\b(?:model|mô\s+hình|method|phương\s+pháp)\s+([A-Za-z0-9][\w-]*)\b", re.I)


def _quantity_segments(prepared: str, raw: str = "") -> list[str]:
    """Keep table rows independent. Never assign a multi-value row to a single column."""
    if raw and raw.count("|") >= 2:
        rows = []
        for line in raw.splitlines():
            cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
            if len(cells) < 2 or not re.search(r"\d", line):
                continue
            # A standalone split label needs context after the separators are removed.
            if _SPLIT_TAG_RE.fullmatch(cells[0]):
                cells[0] += " set"
            rows.append(" ".join(cells))
        return rows
    segments = []
    for line in prepared.splitlines():
        row_split = re.match(r"^(?:train|test|valid|validation|dev)\s+set\s+", line, re.I)
        for part in _COORD_QUANTITY_CLAUSE_SPLIT_RE.split(line):
            if not re.search(r"\d", part):
                continue
            if row_split and not dataset_splits(part):
                part = row_split.group() + part
            segments.append(part.strip())
    return segments


def _quantity_bindings(segments: list[str]) -> list[tuple[dict[str, str], float, str]]:
    bindings = []
    for segment in segments:
        quantities = extract_structured_quantities(segment)
        # A locator, model size or year must not displace a single measured quantity.
        measured = {(v, u) for v, u, _ in quantities if u}
        if not measured:
            measured = {(v, u) for v, u, token in quantities if "." in token}
        if len(measured) != 1:
            continue
        # Flattened tables may end a row with the next column header, for example
        # "Accuracy: 69,76% Precision" followed by the precision value on its own line.
        labeled = re.match(r"^(.+?:\s*[+-]?\d+(?:[.,]\d+)?\s*%)\s+\D+$", segment)
        labels = {
            "split": dataset_splits(segment),
            "metric": _tags(labeled[1] if labeled else segment, _BINDING_METRICS),
            "subject": {s.casefold() for s in _BINDING_SUBJECT_RE.findall(segment)},
        }
        anchors = {k: next(iter(values)) for k, values in labels.items() if len(values) == 1}
        if anchors:
            value, unit = next(iter(measured))
            bindings.append((anchors, value, unit))
    return bindings


def _verify_multi_anchor_quantity_bindings(claim: str, prepared_source: str, raw_source: str = "") -> tuple[bool, str, str]:
    """Check the association of each value, even when a claim cites just one of several rows."""
    if _AGG_OR_DELTA_EXEMPT_RE.search(claim) or claim.strip() == raw_source.strip():
        return True, "SUPPORT", "ok"
    source_segments = _quantity_segments(prepared_source, raw_source)
    if len(source_segments) < 2:
        return True, "SUPPORT", "ok"
    claims = _quantity_bindings(_quantity_segments(claim, claim))
    if not claims:
        return True, "SUPPORT", "ok"
    sources = _quantity_bindings(source_segments)
    # Vertical PDF tables can contain orphan numeric cells. If the source names
    # metrics, an unlabeled cell cannot contradict a claim about a specific metric.
    has_metric_labels = any("metric" in labels for labels, _, _ in sources)
    for key in ("split", "metric", "subject"):
        # Avoid reading an isolated ID as an independent measurement.
        if len({a[key] for a, _, _ in sources if key in a}) < 2 and len(
            {a[key] for a, _, _ in claims if key in a}
        ) < 2:
            continue
        for anchors, value, unit in claims:
            if key not in anchors:
                continue
            matches = {
                v for labels, v, u in sources
                if u == unit and labels.get(key) == anchors[key]
                and (not has_metric_labels or "metric" not in anchors or "metric" in labels)
                and all(labels.get(k, label) == label for k, label in anchors.items())
            }
            if matches and value not in matches:
                return False, "CONTRADICT", f"different_value_for_{key}"
    return True, "SUPPORT", "ok"


def validate_support(claim: str, source: str) -> tuple[bool, str, str]:
    """Necessary conditions for support. Word overlap alone cannot establish these relations."""
    if not claim.strip() or not source.strip():
        return False, "NOT_ENOUGH_INFO", "missing_source"
    splits = dataset_splits(claim)
    metrics = _tags(claim, _BINDING_METRICS)
    changes = _tags(claim, _CHANGE)
    has_arith_op = bool(_ARITHMETIC_OP_CUE_RE.search(claim))
    causal = (
        any(
            not (has_arith_op and _ARITHMETIC_RESULTS_IN_RE.match(claim, m.start()))
            for m in _CAUSE.finditer(claim)
        )
        and not has_clause_negation(claim)
    )
    has_named_subj = bool(re.search(r"\b(?:model|mô\s+hình|method|phương\s+pháp)\s+[A-Za-z0-9][\w-]*\b", claim, re.I))
    if not (splits or metrics or changes or causal or has_named_subj):
        return True, "SUPPORT", "ok"
    # Associate standalone split row labels with their metric lines and unwrap soft PDF prose line breaks.
    raw_source = source
    source = _prepare_source_for_split_validation(source)
    if re.search(r"\d", claim):
        multi_ok = _verify_multi_anchor_quantity_bindings(claim, source, raw_source=raw_source)
        if not multi_ok[0]:
            return multi_ok
    metrics = _tags(claim, _METRIC)
    if not (splits or metrics or changes or causal):
        return True, "SUPPORT", "ok"
    clauses = re.split(r"(?<=[.!?;])\s+|\n+|,\s*(?:whereas|while|but|còn|nhưng|trong khi)\s+", source, flags=re.I)
    if causal and not any(_CAUSE.search(s) and not has_clause_negation(s) for s in clauses):
        return False, "NOT_ENOUGH_INFO", "causality_not_established"
    if not re.search(r"\d", claim):
        return True, "SUPPORT", "ok"
    # Structured tables have their own row/header binder, including multi-line headers.
    if "|" in source and source.count("|") >= 2:
        return True, "SUPPORT", "structured_table"
    candidates = [s for s in clauses if re.search(r"\d", s)]
    effective_splits = set(splits)
    if len(effective_splits) == 1:
        matched_cands = [s for s in candidates if effective_splits <= dataset_splits(s)]
        # In Vietnamese 2-split (Train / Valid) papers with NO separate Test split, authors routinely
        # refer to the Valid evaluation split as "tập kiểm thử". Allow that mapping ONLY when the
        # source unambiguously has Train + Validation and NO separate Test split.
        if (
            not matched_cands
            and effective_splits == {"test"}
            and re.search(r"\b(?:tập|bộ|dữ liệu)\s+(?:dữ liệu\s+)?kiểm\s+thử\b", claim, re.I)
        ):
            src_all_splits = dataset_splits(source)
            if "validation" in src_all_splits and "test" not in src_all_splits and "train" in src_all_splits:
                effective_splits = {"validation"}
                matched_cands = [s for s in candidates if effective_splits <= dataset_splits(s)]
        candidates = matched_cands
        if not candidates:
            return False, "NOT_ENOUGH_INFO", "missing_dataset_split"
    if len(metrics) == 1 and _tags(source, _METRIC):
        candidates = [s for s in candidates if metrics <= _tags(s, _METRIC)]
        if not candidates:
            return False, "NOT_ENOUGH_INFO", "metric_mismatch"
    if len(changes) == 1:
        dirs = set().union(*(_tags(s, _CHANGE) for s in candidates))
        if dirs and not changes <= dirs:
            return False, "CONTRADICT", "change_direction_reversed"
    quantities = {(v, u) for v, u, _ in extract_structured_quantities(claim) if u}
    if len(quantities) == 1 and len(effective_splits) == 1 and not re.search(
            r"\b(?:difference|delta|higher|lower|chênh lệch|percentage points?|điểm phần trăm)\b", claim, re.I):
        value, unit = next(iter(quantities))
        subject = re.search(r"\b(?:model|mô hình|method|phương pháp)\s+([A-Z][\w-]*)\b", claim, re.I)
        if subject:
            scoped = [s for s in candidates if re.search(r"\b" + re.escape(subject[1]) + r"\b", s, re.I)]
            if scoped:
                candidates = scoped
        values = {v for s in candidates for v, u, _ in extract_structured_quantities(s) if u == unit}
        if values and value not in values:
            return False, "CONTRADICT", "different_value_for_split"
    return True, "SUPPORT", "ok"


def check_sentence_entailment_guards(
    claim_text: str,
    source_text: str,
    *,
    qualitative_comparatives: bool = True,
) -> tuple[bool, str, str]:
    """
    Checks sentence-level semantic invariants that substring/bag-of-words matchers miss:
      1. Polarity / matrix negation (`"It is false that treatment works."` vs `"Treatment works."`).
      2. Counterfactual / conditional framing (`"If treatment works..."` vs `"Treatment works."`).
      3. Existential -> universal quantifier inflation (`"Some samples..."` vs `"All samples..."`).
      4. Directed comparative subject-object reversal (`"Model A exceeds Model B"` vs `"Model B exceeds Model A"`).

    Returns `(passed, failure_verdict, reason)`.
    """
    if not claim_text or not source_text:
        return True, "SUPPORT", "ok"

    # Exemption: explicit meta-refusal claims ("not mentioned in document")
    c_low = claim_text.lower()
    if any(
        neg in c_low
        for neg in (
            "không được đề cập", "không đề cập", "không tìm thấy", "chưa đủ bằng chứng",
            "not mentioned", "does not mention", "insufficient evidence",
        )
    ):
        return True, "SUPPORT", "ok"

    # Contrastive false-premise refutation (e.g. "đạt 0.7756, không phải 98.5%" where 98.5% is absent):
    # strip ONLY the verified-absent refuted tail so the affirmed clause is still strictly audited.
    effective_claim = strip_refuted_contrastive_clause(claim_text, source_text)

    # Scope-absence clause (e.g. "không sử dụng Self-Attention", "không cung cấp dữ liệu cho PPO, A2C, SAC"):
    # allow ONLY when the claimed-absent target terms genuinely do NOT appear anywhere in source_text.
    if has_clause_negation(effective_claim):
        m_abs = _ABSENCE_CLAUSE_RE.search(effective_claim)
        if m_abs and _refuted_targets_absent_from_source(m_abs.group(1), source_text):
            rem = (effective_claim[: m_abs.start()] + " " + effective_claim[m_abs.end() :]).strip(" ,;.")
            if len(rem) < 12:
                return True, "SUPPORT", "ok"
            effective_claim = rem

    conditions = validate_support(effective_claim, source_text)
    if not conditions[0]:
        return conditions
    c_low = effective_claim.lower()
    matching_sents = _find_matching_sentences(effective_claim, source_text)
    claim_neg = has_clause_negation(effective_claim)
    claim_cond = bool(_CONDITIONAL_FRAMING_RE.search(effective_claim))

    c_toks = {w for w in re.findall(r"[a-zA-Z0-9À-ỹ]+", c_low) if len(w) >= 3}
    c_exp = _with_plural_stems(expand_bilingual_tokens(effective_claim, c_toks))
    c_markers = _extract_clause_markers(effective_claim)
    c_nums = {n.replace(",", ".") for n in re.findall(r"\b\d+(?:[.,]\d+)?\b", c_low)}

    _pol_stop = _REFUTATION_FILLER_WORDS | {
        "not", "never", "neither", "nor", "without", "cannot", "did", "does", "was", "were",
        "are", "has", "have", "had", "can", "will", "would", "should", "could", "lack", "lacks",
        "fail", "failed", "không", "chưa", "chẳng", "cần", "thêm", "phải", "được", "nhưng", "một",
    }

    # Check if the top-matching sentence (or any tied top sentence, OR another sentence in source_text
    # sharing >= 2 non-stopword content tokens with the claim) has aligned polarity.
    claim_clauses = _split_claim_contrastive_clauses(effective_claim)
    has_aligned_polarity_sent = any(
        (
            _resolve_sentence_polarity_for_claim(s, c_exp, c_nums, _pol_stop)[0] == claim_neg
            or (len(claim_clauses) >= 2 and _mixed_polarity_claim_matches_sentence(claim_clauses, s, _pol_stop)[0])
        )
        and (
            len(
                c_exp
                & _with_plural_stems({
                    w for w in re.findall(r"[a-zA-Z0-9À-ỹ]+", s.lower())
                    if len(w) >= 3 and (idx == 0 or w not in _pol_stop)
                })
            ) >= (1 if idx == 0 else 2)
            or c_low.strip(" .!?") in s.lower()
        )
        and (not c_markers or not _extract_clause_markers(s) or bool(c_markers & _extract_clause_markers(s)))
        for idx, s in enumerate(matching_sents)
    )
    # Do not let a different row/sentence rescue a claim when the top-matching sentence is an explicit
    # binary-verdict table row or mixed-polarity clause that directly contradicts the claim's polarity.
    top_sent_resolved_neg, top_sent_clause = (
        _resolve_sentence_polarity_for_claim(matching_sents[0], c_exp, c_nums, _pol_stop)
        if matching_sents
        else (claim_neg, "")
    )
    top_sent_mixed_aligned = bool(
        matching_sents
        and len(claim_clauses) >= 2
        and _mixed_polarity_claim_matches_sentence(claim_clauses, matching_sents[0], _pol_stop)[0]
    )
    direct_row_or_clause_contradiction = bool(
        matching_sents
        and not top_sent_mixed_aligned
        and top_sent_resolved_neg != claim_neg
        and (
            _BINARY_VERDICT_INLINE_RE.search(matching_sents[0])
            or top_sent_clause != matching_sents[0]
        )
    )

    if not has_aligned_polarity_sent and claim_neg and not direct_row_or_clause_contradiction:
        all_source_sents = _split_source_sentences(source_text)
        m_neg_pos = _NEGATION_CUE_RE.search(_MASK_NON_NEGATION_RE.sub(" ", unicodedata.normalize("NFC", effective_claim)))
        neg_tail = effective_claim[m_neg_pos.start() :] if m_neg_pos else effective_claim
        neg_tail_toks = {
            w for w in re.findall(r"[a-zA-Z0-9À-ỹ]+", neg_tail.lower())
            if len(w) >= 3 and w not in _pol_stop
        }
        neg_tail_exp = _with_plural_stems(expand_bilingual_tokens(neg_tail, neg_tail_toks))
        is_compound_or_xling = len(c_toks) >= 8 or (
            bool(re.search(r"[àáảãạăằắẳẵặâầấẩẫậđèéẻẽẹêềếểễệìíỉĩịòóỏõọôồốổỗộơờớởỡợùúủũụưừứửữựỳýỷỹỵ]", effective_claim, re.I))
            != bool(re.search(r"[àáảãạăằắẳẵặâầấẩẫậđèéẻẽẹêềếểễệìíỉĩịòóỏõọôồốổỗộơờớởỡợùúủũụưừứửữựỳýỷỹỵ]", source_text, re.I))
        )
        has_adjunctive_without = bool(
            re.search(r"(?:mà\s+không(?:\s+(?:cần|yêu\s+cầu|đòi\s+hỏi|phải))?|không\s+(?:cần|yêu\s+cầu|đòi\s+hỏi)|\bwithout\b)", effective_claim, re.I)
            and m_neg_pos is not None
            and len(effective_claim[: m_neg_pos.start()].strip()) >= 20
        )
        for s in all_source_sents:
            if _resolve_sentence_polarity_for_claim(s, c_exp, c_nums, _pol_stop)[0] == claim_neg:
                s_w = _with_plural_stems({
                    w for w in re.findall(r"[a-zA-Z0-9À-ỹ]+", s.lower())
                    if len(w) >= 3 and w not in _pol_stop
                })
                if not (not c_markers or not _extract_clause_markers(s) or bool(c_markers & _extract_clause_markers(s))):
                    continue
                if len(c_exp & s_w) >= 2 or (is_compound_or_xling and len(neg_tail_exp & s_w) >= 1):
                    has_aligned_polarity_sent = True
                    break
                if (
                    is_compound_or_xling
                    and has_adjunctive_without
                    and re.search(r"\b(?:without|no\s+(?:additional|extra|paired|need)|not\s+(?:require|requiring|need|needing))\b|không\s+(?:cần|yêu\s+cầu)", s, re.I)
                ):
                    has_aligned_polarity_sent = True
                    break
        # Lexical-equivalence alignment for adjectival/statistical negative predicates
        # (e.g. Vietnamese `"không ổn định"` <-> English `"sensitive to ... changes sign"` / `"becomes +X instead of -Y"`,
        # or `"không đạt mức ý nghĩa thống kê"` <-> explicit non-significant `p >= 0.05` / `"does not establish"`).
        if not has_aligned_polarity_sent:
            instab_claim = bool(
                re.search(
                    r"(?:không\s+(?:ổn\s+định|bền\s+vững|nhất\s+quán|"
                    r"(?:giữ(?:\s+nguyên)?|duy\s+trì)\s+(?:dấu|chiều|hướng|tính\s+ổn\s+định))|"
                    r"\b(?:unstable|not\s+(?:stable|robust|consistent)|"
                    r"(?:does|do|did)\s+not\s+(?:preserve|maintain|keep|retain)\s+(?:the\s+)?(?:sign|direction|stability))\b)",
                    effective_claim,
                    re.I,
                )
            )
            if instab_claim and (
                re.search(
                    r"\b(?:changes?\s+sign|flips?\s+sign|sensitive\s+to|unstable|fragile|volatile|inconsistent)\b",
                    source_text,
                    re.I,
                )
                or bool(
                    re.search(r"\binstead\s+of\b", source_text, re.I)
                    and re.search(r"\+\s*\d+(?:\.\d+)?", source_text)
                    and re.search(r"[−-]\s*\d+(?:\.\d+)?", source_text)
                )
            ):
                has_aligned_polarity_sent = True
            nonsig_claim = bool(
                re.search(
                    r"(?:không\s+(?:đạt(?:\s+mức)?\s+ý\s+nghĩa|có\s+ý\s+nghĩa\s+thống\s+kê)|"
                    r"\bnot\s+(?:statistically\s+)?significant\b|\binsignificant\b)",
                    effective_claim,
                    re.I,
                )
            )
            if not has_aligned_polarity_sent and nonsig_claim:
                if re.search(r"\b(?:insignificant|not\s+(?:statistically\s+)?significant|does\s+not\s+establish|imprecision)\b", source_text, re.I):
                    has_aligned_polarity_sent = True
                else:
                    for pm in re.finditer(r"(?:p[- ]?values?\s*(?:of|=|:)?|wild\s+p\s*(?:=|:)?)\s*(0\.\d+)", source_text, re.I):
                        try:
                            if float(pm.group(1)) >= 0.05:
                                has_aligned_polarity_sent = True
                                break
                        except ValueError:
                            pass

    # Double-negative quality preservation (e.g. "không ảnh hưởng tiêu cực" / "không làm suy giảm"
    # / "without degrading quality") is semantically POSITIVE and aligns with "on-par or better" / "preserves"
    # even when the source sentence has multiple comma-separated clauses.
    if (
        not has_aligned_polarity_sent
        and claim_neg
        and not (matching_sents and _BINARY_VERDICT_INLINE_RE.search(matching_sents[0]))
        and re.search(
            r"(?:(?:mà\s+)?không\s+(?:ảnh\s+hưởng\s+tiêu\s+cực|làm\s+(?:suy\s+)?giảm|làm\s+mất|gây\s+hại|gây\s+thêm\s+độ\s+trễ)|"
            r"\b(?:without\s+(?:adversely\s+affecting|degrading|hurting|harming|losing|sacrificing|adding\s+latency)|"
            r"does\s+not\s+(?:degrade|hurt|harm|adversely\s+affect))\b)",
            effective_claim,
            re.I,
        )
        and re.search(
            r"\b(?:on-?par(?:\s+or\s+better)?|matches|comparable|preserves?|maintains?|"
            r"without\s+(?:adversely\s+affecting|degrading|losing|hurting|harming|sacrificing)|no\s+additional\s+(?:inference\s+)?latency)\b|"
            r"tương\s+đương|không\s+(?:làm\s+giảm|ảnh\s+hưởng\s+tiêu\s+cực|gây\s+thêm\s+độ\s+trễ)",
            source_text,
            re.I,
        )
    ):
        has_aligned_polarity_sent = True

    # Binary Yes/No survey table columns (`| Variable | Yes | No |`): allow subgroup-negation phrasing
    # (`farmers who do not adopt ... is 450`) ONLY when `source_text` explicitly has a binary `No`/`Yes-No`/`Non-...`
    # table column or category label, AND no matrix-clause negation exists outside the subgroup descriptor.
    # Affirmative prose without a `No` column (`Farmers who use tractors pay 450`) STILL triggers `CONTRADICT`!
    if (
        not has_aligned_polarity_sent
        and claim_neg
        and _SUBGROUP_NEG_DESCRIPTOR_RE.search(effective_claim)
        and not has_clause_negation(_SUBGROUP_NEG_DESCRIPTOR_RE.sub(" ", effective_claim))
        and _BINARY_NO_COLUMN_SOURCE_RE.search(source_text)
    ):
        has_aligned_polarity_sent = True

    for sent in matching_sents:
        if len(claim_clauses) >= 2 and len(_split_mixed_polarity_clauses(sent)) >= 2:
            aligned_mp, bad_clause = _mixed_polarity_claim_matches_sentence(claim_clauses, sent, _pol_stop)
            if not aligned_mp and not has_aligned_polarity_sent:
                return False, "CONTRADICT", f"polarity_mismatch: source sentence negates/inverts claim ({bad_clause[:120]})"
        else:
            sent_neg, matched_clause = _resolve_sentence_polarity_for_claim(sent, c_exp, c_nums, _pol_stop)
            if claim_neg != sent_neg and not has_aligned_polarity_sent:
                # Verify they actually share the core predicate/subject tokens (not two unrelated clauses)
                s_toks = _with_plural_stems({w for w in re.findall(r"[a-zA-Z0-9À-ỹ]+", matched_clause.lower()) if len(w) >= 3})
                if len(c_exp & s_toks) >= 1 or c_low.strip(" .!?") in sent.lower():
                    return False, "CONTRADICT", f"polarity_mismatch: source sentence negates/inverts claim ({matched_clause[:120]})"

        if not claim_cond and _CONDITIONAL_FRAMING_RE.search(sent):
            # If the claim is an unconditional substring lifted out of an 'if/unless/whether/giả sử' clause
            c_bare = re.sub(r"\[\d+\]", " ", c_low).strip(" .!?")
            if c_bare and c_bare in sent.lower():
                return False, "NOT_ENOUGH_INFO", f"conditional_clause_unconfirmed: ({sent[:120]})"

        if _UNIVERSAL_QUANTIFIER_RE.search(effective_claim) and _EXISTENTIAL_HEDGE_RE.search(sent) and not _UNIVERSAL_QUANTIFIER_RE.search(sent):
            return False, "CONTRADICT", f"quantifier_overgeneralization: ({sent[:120]})"

    # Directed comparative check against explicit comparative sentences (when qualitative_comparatives=True)
    # and always against explicit numeric bindings in source (e.g. A = 81%, B = 92%)
    claim_pairs = extract_directed_entity_pairs(effective_claim)
    if claim_pairs:
        source_pairs = extract_directed_entity_pairs(source_text) if qualitative_comparatives else []
        bindings = extract_entity_quantity_bindings(source_text)
        is_qualitative_superiority = bool(
            re.search(
                r"\b(?:better|faster|superior|outperforms?|surpasses?|beats?|worse|slower|inferior|underperforms?|"
                r"tốt\s+hơn|nhanh\s+hơn|vượt\s+trội|kém\s+hơn|chậm\s+hơn)\b",
                claim_text,
                re.I,
            )
        )
        claim_mentions_lower_better = bool(
            re.search(r"\b(?:latency|delay|error|loss|perplexity|wer|cer|độ\s+trễ|lỗi|mất\s+mát|thời\s+gian\s+chạy)\b", claim_text, re.I)
        )
        claim_split_hint = _normalize_split_name(claim_text)
        claim_metric_hint = _single_metric(claim_text)
        claim_qs = extract_structured_quantities(claim_text)
        claim_unit_hints = {
            ("%" if qu == "pp" else qu)
            for _, qu, _ in claim_qs
            if qu
        }
        filtered_bindings = [
            b for b in bindings
            if (not claim_split_hint or not b["split"] or b["split"] == claim_split_hint)
            and (not claim_metric_hint or not b.get("metric") or b["metric"] == claim_metric_hint)
            and (not claim_unit_hints or not b["unit"] or b["unit"] in claim_unit_hints)
        ]
        active_bindings = filtered_bindings if len(filtered_bindings) >= 2 else bindings
        for i in range(len(active_bindings)):
            for j in range(i + 1, len(active_bindings)):
                b1, b2 = active_bindings[i], active_bindings[j]
                if (b1["unit"] == b2["unit"] and b1["split"] == b2["split"]
                        and b1.get("metric") == b2.get("metric") and b1["entity_key"] != b2["entity_key"]):
                    if not math.isclose(b1["value"], b2["value"], abs_tol=1e-9):
                        col_is_lower_better = bool(
                            re.search(r"\b(?:latency|delay|error|loss|perplexity|wer|cer|độ\s+trễ|lỗi|mất\s+mát|thời\s+gian\s+chạy)\b", str(b1.get("metric") or b1.get("split") or ""), re.I)
                        )
                        use_lower_is_better = is_qualitative_superiority and (claim_mentions_lower_better or col_is_lower_better)
                        if not use_lower_is_better:
                            hi, lo = (b1["entity_key"], b2["entity_key"]) if b1["value"] > b2["value"] else (b2["entity_key"], b1["entity_key"])
                        else:
                            hi, lo = (b1["entity_key"], b2["entity_key"]) if b1["value"] < b2["value"] else (b2["entity_key"], b1["entity_key"])
                        if (hi, lo) not in source_pairs:
                            source_pairs.append((hi, lo))

        for c_hi, c_lo in claim_pairs:
            if (c_lo, c_hi) in source_pairs and (c_hi, c_lo) not in source_pairs:
                return False, "CONTRADICT", f"directed_relation_reversed:{c_hi}>{c_lo}"

    return True, "SUPPORT", "ok"


# =====================================================================
# 3. Canonical Units & Deterministic Derived-Claim Verification
# =====================================================================

_ORDERED_UNIT_RULES: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"^(?:điểm\s+phần\s+trăm|diem\s+phan\s+tram|percentage\s+points?|pct\s+points?|pp)$", re.I), "pp"),
    (re.compile(r"^(?:%|phần\s+trăm|phan\s+tram|percent|pct)$", re.I), "%"),
    (re.compile(r"^(?:km/h|kmh|kph|km/giờ|km/gio)$", re.I), "km/h"),
    (re.compile(r"^(?:m/h|m/giờ|m/gio)$", re.I), "m/h"),
    (re.compile(r"^(?:m/s|mps|m/giây)$", re.I), "m/s"),
    (re.compile(r"^(?:km/s)$", re.I), "km/s"),
    (re.compile(r"^(?:tokens?/s|toks?/s)$", re.I), "tokens/s"),
    (re.compile(r"^(?:gb/s|gbps)$", re.I), "gb/s"),
    (re.compile(r"^(?:mb/s|mbps)$", re.I), "mb/s"),
    (re.compile(r"^(?:milliseconds?|ms)$", re.I), "ms"),
    (re.compile(r"^(?:seconds?|secs?|giây|s)$", re.I), "s"),
    (re.compile(r"^(?:minutes?|mins?|phút)$", re.I), "min"),
    (re.compile(r"^(?:hours?|hrs?|giờ|h)$", re.I), "h"),
    (re.compile(r"^(?:days?|ngày|ngay)$", re.I), "day"),
    (re.compile(r"^(?:liters?|litres?|lít|lit|l)$", re.I), "l"),
    (re.compile(r"^(?:milliliters?|ml)$", re.I), "ml"),
    (re.compile(r"^(?:kilometers?|kilomet|km)$", re.I), "km"),
    (re.compile(r"^(?:meters?|mét|met)$", re.I), "m"),
    (re.compile(r"^m$"), "m"),
    (re.compile(r"^(?:M|millions?|triệu|trieu)$"), "million"),
    (re.compile(r"^(?:millions?|triệu|trieu)$", re.I), "million"),
    (re.compile(r"^(?:B|billions?|tỷ|tỉ|ty|ti)$"), "billion"),
    (re.compile(r"^(?:billions?|tỷ|tỉ|ty|ti)$", re.I), "billion"),
    (re.compile(r"^(?:cm)$", re.I), "cm"),
    (re.compile(r"^(?:mm)$", re.I), "mm"),
    (re.compile(r"^(?:kg)$", re.I), "kg"),
    (re.compile(r"^(?:mg)$", re.I), "mg"),
    (re.compile(r"^g$"), "g"),
    (re.compile(r"^(?:gb)$", re.I), "gb"),
    (re.compile(r"^(?:mb)$", re.I), "mb"),
    (re.compile(r"^(?:layers?|lớp|lop|tầng|tang)$", re.I), "layer"),
]

_QUANTITY_WITH_UNIT_RE = re.compile(
    r"(?<![\w.,])([−+-]?(?:\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d{1,3}(?:\.\d{3})+,\d+|\d{1,3}(?:\.\d{3}){2,}|\d+(?:[.,]\d+)?))"
    r"(?:\s+(?i:consecutive|clear|encoder|attention|total|full|additional))?"
    r"(?:(?<!\s)(M\b(?![⊙☉]|_\s*\\?odot)|B\b)|\s*("
    r"(?i:điểm\s+phần\s+trăm|diem\s+phan\s+tram|percentage\s+points?\b|pct\s+points?\b|\bpp\b|"
    r"%|phần\s+trăm|phan\s+tram|\bpercent\b|\bpct\b|"
    r"km/h|kmh|kph|km/giờ|km/gio|m/h|m/giờ|m/gio|m/s|mps|m/giây|km/s|"
    r"tokens?/s|toks?/s|gb/s|gbps|mb/s|mbps|"
    r"\bmillions?\b|\btriệu\b|\btrieu\b|\bbillions?\b|\btỷ\b|\btỉ\b|"
    r"\bmilliseconds?\b|\bms\b|\bseconds?\b|\bsecs?\b|\bgiây\b|\bminutes?\b|\bmins?\b|\bphút\b|"
    r"\bhours?\b|\bhrs?\b|\bgiờ\b|\bdays?\b|\bngày\b|\bngay\b|"
    r"\bliters?\b|\blitres?\b|\blít\b|\blit\b|\bmilliliters?\b|\bml\b|"
    r"\bkilometers?\b|\bkilomet\b|\bkm\b|\bmeters?\b|\bmét\b|\bmet\b|\bcm\b|\bmm\b|"
    r"\bkg\b|\bmg\b|\bgb\b|\bmb\b|\blayers?\b|\blớp\b|\blop\b|\btầng\b|\btang\b)|"
    r"\bm\b|\bs\b|\bg\b|\bh\b|\bl\b"
    r"))?"
)

_LOCATOR_CLEAN_RE = re.compile(
    r"\[\d+\]|\b(?:trang|page|mục|section|hình|figure|fig\.?|table|tab\.?|bảng|"
    r"equation|eq\.?|formula|công\s+thức|phương\s+trình|biểu\s+thức)\s*\(?\d+(?:\.\d+)*\)?(?!\w)",
    re.IGNORECASE,
)

_SPLIT_TAG_RE = re.compile(r"\b(validation|valid|val|dev|development|test|testing|train|training|holdout|huấn luyện|kiểm thử|kiểm tra|xác thực|thẩm định)\b", re.IGNORECASE)


def canonicalize_unit_strict(raw_unit: Optional[str]) -> str:
    if not raw_unit:
        return ""
    cleaned = " ".join(raw_unit.strip().split())
    for pat, canon in _ORDERED_UNIT_RULES:
        if pat.match(cleaned):
            return canon
    return cleaned.lower()


def extract_structured_quantities(text: str) -> list[tuple[float, str, str]]:
    """Returns `(float_value, canonical_unit, raw_number_str)` tuples from `text`,
    supporting English (`175,255.8`), Vietnamese/European (`175.255,8`, `1.403.337`), and plain decimals."""
    cleaned = _LOCATOR_CLEAN_RE.sub(
        " ",
        expand_unicode_scripts_preserving_role(normalize_pdf_symbol_font_text(text or "")),
    )
    # Ignore exponent/subscript numbers like ^2 or _2 when extracting measurement quantities
    cleaned = re.sub(r"[\^_]\s*\{?[A-Za-z0-9+-]+\}?", " ", cleaned)
    out: list[tuple[float, str, str]] = []
    for m in _QUANTITY_WITH_UNIT_RE.finditer(cleaned):
        raw_tok = m.group(1).replace("−", "-")
        if re.fullmatch(r"[+-]?0,\d+", raw_tok):
            raw_num = raw_tok.replace(",", ".")
        elif re.match(r"^[+-]?\d{1,3}(?:,\d{3})+(?:\.\d+)?$", raw_tok):
            raw_num = raw_tok.replace(",", "")
        elif re.match(r"^[+-]?\d{1,3}(?:\.\d{3})+,\d+$", raw_tok):
            raw_num = raw_tok.replace(".", "").replace(",", ".")
        elif re.match(r"^[+-]?\d{1,3}(?:\.\d{3}){2,}$", raw_tok):
            raw_num = raw_tok.replace(".", "")
        else:
            raw_num = raw_tok.replace(",", ".")
        try:
            val = float(raw_num)
        except ValueError:
            continue
        raw_unit = m.group(2) or m.group(3)
        unit = canonicalize_unit_strict(raw_unit)
        out.append((val, unit, raw_num))
    return out


def _normalize_split_name(text: str) -> str:
    m = _SPLIT_TAG_RE.search(text or "")
    if not m:
        return ""
    tok = m.group(1).lower()
    if tok in {"val", "valid", "validation", "dev", "development", "xác thực", "thẩm định"}:
        return "validation"
    if tok in {"test", "testing", "kiểm thử", "kiểm tra"}:
        return "test"
    if tok in {"train", "training", "huấn luyện"}:
        return "train"
    return tok


_ENTITY_BINDING_RE = re.compile(
    rf"(?P<ent>{_ENTITY_PHRASE})\s*(?:=|:|\bis\b|\bwas\b|\bachieve[ds]\b|\breache[ds]\b|\bscore[ds]\b|\byield(?:ed|s)\b|"
    rf"\bđạt\b|\blà\b|\bcó\s+độ\s+chính\s+xác\b|\bcó\s+giá\s+trị\b)\s*"
    rf"(?P<num>[−+-]?\d+(?:[.,]\d+)?)\s*(?P<unit>điểm\s+phần\s+trăm|percentage\s+points?|pp|%|phần\s+trăm|percent|ms|s|gb|mb|days?|ngày|lít|liters?)?",
    re.IGNORECASE,
)


def _single_metric(label: str) -> str:
    metrics = _tags(label, _BINDING_METRICS)
    return next(iter(metrics)) if len(metrics) == 1 else ""


_PDF_PERCENT_HEADER = re.compile(
    r"\s*(validation|test|train(?:ing)?|dev|holdout|kiểm thử|huấn luyện|xác thực)\s+"
    r"(accuracy|recall|precision|f1|độ chính xác|độ bao phủ)\b(?:\s*\(%\))?", re.I,
)
_PDF_METHOD = re.compile(r"^(?:model|method|mô hình|phương pháp)\s+", re.I)
_PDF_PERCENT_CELL = re.compile(r"\s*(\d+(?:[.,]\d+)?)\s*%(?=\s|$)")


def _pdf_percent_bindings(text: str, source_id: str) -> list[dict[str, Any]]:
    """Read consecutive, explicitly labelled percentage columns in whitespace PDF tables."""
    result = []
    columns = []
    for raw in text.splitlines():
        line = raw.strip()
        prefix = _PDF_METHOD.match(line)
        if prefix:
            pos = prefix.end()
            headers = []
            while match := _PDF_PERCENT_HEADER.match(line, pos):
                headers.append((_normalize_split_name(match[1]), _single_metric(match[2])))
                pos = match.end()
            if headers:
                columns = headers if len(set(headers)) == len(headers) else []
                continue
        if not columns:
            continue
        row = re.match(r"^((?:(?:model|method|mô hình|phương pháp)\s+)?[\w.-]+)\s+", line, re.I)
        if not row or line.count("%") != len(columns):
            columns = []
            continue
        pos = row.end()
        values = []
        for _ in columns:
            cell = _PDF_PERCENT_CELL.match(line, pos)
            if not cell:
                break
            values.append(float(cell[1].replace(",", ".")))
            pos = cell.end()
        if len(values) != len(columns):
            columns = []
            continue
        for (split, metric), value in zip(columns, values):
            result.append(dict(entity=row[1], entity_key=normalize_entity_key(row[1]), value=value,
                               split=split, metric=metric, unit="%", source_id=source_id))
    return result


def select_comparison_bindings(
    text: str, bindings: Sequence[dict[str, Any]], keys: tuple[str, str],
) -> tuple[dict[str, Any], dict[str, Any]] | None:
    """Select only unambiguous operands for the requested dataset and measurement."""
    splits = dataset_splits(text)
    metrics = _tags(text, _BINDING_METRICS)
    requires_pct = bool(re.search(r"\b(?:pp|percentage points?|điểm phần trăm)\b", text, re.I))
    if len(splits) > 1 or len(metrics) > 1 or keys[0] == keys[1]:
        return None
    selected = []
    for key in keys:
        candidates = {}
        for b in bindings:
            if b["entity_key"] != key or (splits and b["split"] not in splits):
                continue
            if metrics and b.get("metric") not in metrics:
                continue
            if requires_pct and b["unit"] != "%":
                continue
            signature = (b["split"], b.get("metric"), b["unit"], b["value"])
            candidates.setdefault(signature, b)
        if len(candidates) != 1:
            return None
        selected.append(next(iter(candidates.values())))
    if any(selected[0].get(k) != selected[1].get(k) for k in ("split", "metric", "unit")):
        return None
    return selected[0], selected[1]


def extract_entity_quantity_bindings(
    text: str,
    *,
    source_id: str = "",
) -> list[dict[str, Any]]:
    """Bind measurements to entities, units, dataset splits and metrics in prose and tables."""
    if not text:
        return []
    bindings = _pdf_percent_bindings(text, source_id)

    # 1. Parse Markdown pipe tables (`| Entity | Col1 | Col2 |`) preserving column split/unit headers
    pipe_rows: list[list[str]] = []
    for ln in text.splitlines():
        st = ln.strip()
        if st.count("|") >= 2:
            cells = [c.strip() for c in st.strip("|").split("|")]
            if all(re.match(r"^[-:\s]*$", c) for c in cells):
                continue
            if len(cells) >= 2:
                pipe_rows.append(cells)
    if len(pipe_rows) >= 2:
        headers = pipe_rows[0]
        header_units: list[str] = []
        header_splits: list[str] = []
        for h in headers:
            um = re.search(r"\(([^()]{1,24})\)|\[([^\[\]]{1,24})\]", h)
            header_units.append(canonicalize_unit_strict((um.group(1) or um.group(2)).strip()) if um else "")
            header_splits.append(_normalize_split_name(h))
        headers_low = [h.lower() for h in headers]
        for drow in pipe_rows[1:]:
            if [c.lower() for c in drow] == headers_low:
                continue
            ent_raw = drow[0].strip()
            ent_key = normalize_entity_key(ent_raw)
            if not ent_key:
                continue
            for c_idx in range(1, min(len(drow), len(headers))):
                cell_str = drow[c_idx].strip()
                qs = extract_structured_quantities(cell_str)
                if len(qs) == 1:
                    val, c_unit, _ = qs[0]
                    eff_unit = c_unit or header_units[c_idx]
                    bindings.append({
                        "entity": ent_raw,
                        "entity_key": ent_key,
                        "value": val,
                        "unit": eff_unit,
                        "split": header_splits[c_idx],
                        "metric": _single_metric(headers[c_idx]),
                        "source_id": source_id,
                    })

    # 2. Parse narrative / inline comparative clauses
    for clause in re.split(r"[;\n]|(?<=[.!?])\s+", text):
        if not clause.strip() or clause.strip().startswith("|"):
            continue
        clause_split = _normalize_split_name(clause)
        sub_clauses = [sc.strip() for sc in re.split(r",\s*(?=[A-Za-zÀ-ỹ])", clause) if sc.strip()]
        for sub in sub_clauses:
            local_split = _normalize_split_name(sub) or clause_split
            for m in _ENTITY_BINDING_RE.finditer(sub):
                ent_raw = m.group("ent").strip()
                ent_key = normalize_entity_key(ent_raw)
                if not ent_key or ent_key in {"accuracy", "f1", "precision", "recall", "score", "loss", "value", "kết", "tỷ"}:
                    continue
                try:
                    val = float(m.group("num").replace("−", "-").replace(",", "."))
                except ValueError:
                    continue
                unit = canonicalize_unit_strict(m.group("unit"))
                bindings.append({
                    "entity": ent_raw,
                    "entity_key": ent_key,
                    "value": val,
                    "unit": unit,
                    "split": local_split,
                    "metric": _single_metric(sub) or _single_metric(clause),
                    "source_id": source_id,
                })
    return bindings


def caption_percentage_point_difference(query: str, span: Mapping[str, Any], *, english: bool) -> str | None:
    """Derive a requested difference only from two unambiguous percentages in a single caption."""
    if not re.search(r"\b(?:percentage points?|điểm phần trăm|which (?:method|model).{0,40}higher|"
                     r"(?:phương pháp|mô hình) nào.{0,40}cao hơn)\b", query, re.I):
        return None
    quote = str(span.get("quote") or "")
    if has_clause_negation(quote) or has_clause_negation(query) or quote.count("%") != 2:
        return None
    metrics = _tags(quote, _BINDING_METRICS)
    if len(metrics) != 1 or not _tags(query, _BINDING_METRICS).issubset(metrics):
        return None
    if len(dataset_splits(quote)) > 1 or not dataset_splits(query).issubset(dataset_splits(quote)):
        return None
    entries = [b for b in extract_entity_quantity_bindings(quote) if b["unit"] == "%"]
    if len(entries) != 2 or entries[0]["split"] != entries[1]["split"]:
        return None
    hi, lo = sorted(entries, key=lambda b: b["value"], reverse=True)
    if hi["value"] == lo["value"] or hi["entity_key"] == lo["entity_key"]:
        return None
    for entry in entries:
        if not re.search(rf"(?<!\w){re.escape(entry['entity_key'])}(?!\w)", query, re.I):
            return None
    difference = round(hi["value"] - lo["value"], 8)
    if english:
        claim = f"{hi['entity']} exceeds {lo['entity']} by {difference:g} percentage points ({hi['value']:g}% vs {lo['value']:g}%)."
    else:
        claim = f"{hi['entity']} cao hơn {lo['entity']} {difference:g} điểm phần trăm ({hi['value']:g}% so với {lo['value']:g}%)."
    spec = infer_and_bind_derived_claim(claim, [span])
    if spec and verify_derived_claim(claim, spec, [span]).get("passed"):
        return claim
    return None


def _infer_ratio_derivation(
    claim_text: str,
    sources: Sequence[Mapping[str, Any]],
) -> Optional[dict[str, Any]]:
    """
    Deterministically infers an `op='ratio'` derivation spec when `claim_text` expresses a
    multiplicative fold/ratio (`giảm 37,288 lần`, `3.5x faster`, `4,649 times fewer`), both
    same-unit operands appear directly in `sources`, and `a / b` matches the derived ratio within 2%.
    Never accepts fabricated ratios or cross-unit divisions.
    """
    if not re.search(
        r"(?:\b(?:lần|lan|gấp|gap|times|fold|ratio|tỷ\s+số|ty\s+so|tỷ\s+lệ|ty\s+le)\b|\d+(?:[.,]\d+)?\s*[×x]\b)",
        claim_text or "",
        re.IGNORECASE,
    ):
        return None
    claim_qs = extract_structured_quantities(claim_text)
    if len(claim_qs) < 3:
        return None
    all_src_text = "\n".join(
        str(src.get("quote") or src.get("text") or src.get("content") or "")
        for src in sources
        if isinstance(src, Mapping)
    )
    src_qs = extract_structured_quantities(all_src_text)
    if len(src_qs) < 2:
        return None

    def _in_src(val: float, unit: str) -> bool:
        return any(
            math.isclose(val, sv, abs_tol=1e-4) and (unit == su if unit else su != "%")
            for sv, su, _ in src_qs
        )

    grounded_ops: list[tuple[float, str]] = []
    derived_cands: list[tuple[float, str, str]] = []
    for qv, qu, qraw in claim_qs:
        if _in_src(qv, qu):
            grounded_ops.append((qv, qu))
        else:
            derived_cands.append((qv, qu, qraw))

    if len(grounded_ops) < 2 or len(derived_cands) != 1:
        return None
    target_val, target_unit, target_raw = derived_cands[0]
    if target_unit not in {"", "x"} or target_val <= 0:
        return None
    target_candidates = [target_val]
    if re.match(r"^[1-9]\d{0,2}\.\d{3}$", target_raw):
        target_candidates.append(float(target_raw.replace(".", "")))

    for i in range(len(grounded_ops)):
        for j in range(len(grounded_ops)):
            if i == j:
                continue
            a_val, a_u = grounded_ops[i]
            b_val, b_u = grounded_ops[j]
            if a_u != b_u or b_val <= 0 or math.isclose(a_val, b_val, abs_tol=1e-9):
                continue
            ratio = a_val / b_val
            tol = max(0.15, abs(ratio) * 0.02)
            if any(math.isclose(ratio, tv, abs_tol=tol) for tv in target_candidates):
                return {
                    "op": "ratio",
                    "operands": [
                        {"value": a_val, "unit": a_u},
                        {"value": b_val, "unit": b_u},
                    ],
                    "tolerance": tol,
                }
    return None


_EXPLICIT_PCT_METRIC_TAG_RE = re.compile(
    r"\(\s*(?:%|pass@\d+(?:[-/][a-z0-9]+)?|cons@\d+|acc(?:uracy|\.)?|resolved|percentile|"
    r"exact\s*match|em|top-[15]|win\s*rate|success\s*rate)\s*\)"
    r"|acc\.?\s*\(\s*%\s*\)|accuracy\s*\(\s*%\s*\)|in\s+%(?:\b|$)|percentage\s*\(\s*%\s*\)",
    re.IGNORECASE,
)

_GROUNDED_DIFF_CUE_RE = re.compile(
    r"(?:\b(?:chênh\s+lệch|khoảng\s+cách|cao\s+hơn|thấp\s+hơn|vượt(?:\s+trội|\s+qua)?|nhỉnh\s+hơn|"
    r"ít\s+hơn|nhiều\s+hơn|tăng\s+thêm|giảm|điểm\s+phần\s+trăm|hiệu\s+số|so\s+với|"
    r"difference|gap|margin|higher|lower|outperforms?|exceeds?|surpasses?|beats?|"
    r"underperforms?|lags?|percentage\s+points?|pp|more\s+than|less\s+than|fewer\s+than|above|below)\b|"
    r"\d+(?:[.,]\d+)?%?\s*[−-]\s*\d+(?:[.,]\d+)?%?)",
    re.IGNORECASE,
)

_SELF_GREATER_CUE_RE = re.compile(
    r"(?:vượt(?:\s+trội|\s+qua)?|cao\s+hơn|nhỉnh\s+hơn|lớn\s+hơn|"
    r"\boutperforms?\b|\bexceeds?\b|\bsurpasses?\b|\bhigher\s+than\b|\bgreater\s+than\b)",
    re.IGNORECASE,
)
_SELF_LESS_CUE_RE = re.compile(
    r"(?:thấp\s+hơn|nhỏ\s+hơn|ít\s+hơn|kém\s+hơn|"
    r"\bunderperforms?\b|\blags?\s+behind\b|\blower\s+than\b|\bless\s+than\b|\bfewer\s+than\b)",
    re.IGNORECASE,
)


def _quantity_grounded_in_source(
    val: float,
    unit: str,
    src_qs: Sequence[tuple[float, str, str]],
    *,
    src_has_pct_metric: bool,
) -> bool:
    for sv, su, sraw in src_qs:
        if not math.isclose(val, sv, abs_tol=1e-4):
            continue
        if unit:
            if su == unit:
                return True
            if (
                unit == "%"
                and not su
                and src_has_pct_metric
                and 0.0 <= sv <= 100.0
                and not re.match(r"^(?:19|20)\d{2}$", sraw.lstrip("+-"))
            ):
                return True
        else:
            if su != "%":
                return True
    return False


_GENUINE_DATASET_SPLITS = frozenset({"train", "validation", "test", "holdout"})


def _operands_have_conflicting_splits(
    a_val: float,
    b_val: float,
    bindings: Sequence[Mapping[str, Any]],
) -> bool:
    a_splits = {
        _normalize_split_name(str(b.get("split") or ""))
        for b in bindings
        if b.get("split") and math.isclose(float(b["value"]), a_val, abs_tol=1e-4)
    } & _GENUINE_DATASET_SPLITS
    b_splits = {
        _normalize_split_name(str(b.get("split") or ""))
        for b in bindings
        if b.get("split") and math.isclose(float(b["value"]), b_val, abs_tol=1e-4)
    } & _GENUINE_DATASET_SPLITS
    if a_splits and b_splits and not (a_splits & b_splits):
        return True
    return False


def _has_self_contradictory_numeric_direction(
    claim_text: str,
    grounded_pairs: Sequence[tuple[float, float]],
) -> bool:
    """Blocks claims that state both source values in reverse comparative direction (e.g. `143.7, thấp hơn OpenAI-o1-1217 (đạt 141.0)`)."""
    if has_clause_negation(claim_text) or not grounded_pairs:
        return False
    pair_sets = [{round(a, 4), round(b, 4)} for a, b in grounded_pairs]

    def _window_nums(frag: str) -> list[float]:
        return [qv for qv, _, _ in extract_structured_quantities(frag)]

    for cue_re, expect_greater in ((_SELF_GREATER_CUE_RE, True), (_SELF_LESS_CUE_RE, False)):
        for m in cue_re.finditer(claim_text):
            before_frag = claim_text[max(0, m.start() - 50) : m.start()]
            after_frag = claim_text[m.end() : min(len(claim_text), m.end() + 70)]
            # Keep within the same sentence boundary (never split decimal points like 143.7)
            before_frag = re.split(r"(?<!\d)\.(?!\d)|[!?\n]", before_frag)[-1]
            after_frag = re.split(r"(?<!\d)\.(?!\d)|[!?\n]", after_frag)[0]
            b_nums = _window_nums(before_frag)
            a_nums = _window_nums(after_frag)
            for v1 in b_nums:
                for v2 in a_nums:
                    if {round(v1, 4), round(v2, 4)} in pair_sets:
                        if expect_greater and v1 < v2 - 1e-6:
                            return True
                        if not expect_greater and v1 > v2 + 1e-6:
                            return True
    return False


_LABEL_BOUND_NUM_RE = re.compile(
    r"\b(?:reviewer|table|tab\.?|figure|fig\.?|block|stage|section|sec\.?|model|group|row|step|"
    r"layer|algorithm|experiment|case|sample|version|trial|run|bảng|hình|mục|bước|nhóm)\s+"
    r"([+-]?\d+(?:[.,]\d+)?)\b",
    re.IGNORECASE,
)

_EXPLICIT_DIFF_RESULT_RE = re.compile(
    r"(?:\b(?:difference|gap|margin|hiệu(?:\s+số)?|chênh\s+lệch)\s+(?:of|is|=|là|bằng)\s*|"
    r"\bresults?\s+in\s+(?:a\s+)?(?:difference|gap|margin)\s+of\s*|"
    r"=\s*)"
    r"([−+-]?\d+(?:[.,]\d+)?)\s*(%|điểm\s+phần\s+trăm|percentage\s+points?|pp\b)?",
    re.IGNORECASE,
)


def _extract_label_bound_values(text: str) -> list[float]:
    vals: list[float] = []
    for m in _LABEL_BOUND_NUM_RE.finditer(text or ""):
        try:
            vals.append(float(m.group(1).replace(",", ".")))
        except ValueError:
            pass
    return vals


def _extract_explicit_diff_results(text: str) -> list[tuple[float, str, str]]:
    out: list[tuple[float, str, str]] = []
    for m in _EXPLICIT_DIFF_RESULT_RE.finditer(text or ""):
        raw_num = m.group(1).replace("−", "-")
        try:
            val = float(raw_num.replace(",", "."))
        except ValueError:
            continue
        raw_u = (m.group(2) or "").strip()
        unit = canonicalize_unit_strict(raw_u) if raw_u else ""
        out.append((val, unit, raw_num))
    return out


def _infer_grounded_difference_derivation(
    claim_text: str,
    sources: Sequence[Mapping[str, Any]],
) -> Optional[dict[str, Any]]:
    """
    Deterministically infers one or more subtraction differences (`multi_diff`) when `claim_text`
    explicitly cites both grounded same-unit operands from `sources` and computes their difference(s)
    (e.g., `143.7 vs 141.0 -> +2.7`, `2061 vs 2029 -> 32`, `10 - 10 = 0`, `9 - 8 = 1`, `9 - 10 = -1`,
    `1.38 - 0.48 = 0.90` and `1.03 - 0.48 = 0.55`, or `21.40% - 10.61% = 10.79 pp`).
    Strictly enforces:
      - `%` operands MUST yield `pp` (`điểm phần trăm`), NEVER bare `%`.
      - Non-`%` operands MUST yield the exact same unit (`""` for scores/ratings/ratios, `ms`, etc.).
      - Every non-source number in `claim_text` MUST be accounted for (zero tolerance for fabricated numbers).
      - Conflicting train/validation/test splits and reversed comparative directions are rejected.
    """
    if not _GROUNDED_DIFF_CUE_RE.search(claim_text or ""):
        return None
    claim_qs = extract_structured_quantities(claim_text)
    if len(claim_qs) < 3:
        return None

    all_src_text = "\n".join(
        str(src.get("quote") or src.get("text") or src.get("content") or "")
        for src in sources
        if isinstance(src, Mapping)
    )
    src_qs = extract_structured_quantities(all_src_text)
    if len(src_qs) < 2:
        return None
    src_has_pct_metric = bool(_EXPLICIT_PCT_METRIC_TAG_RE.search(all_src_text))

    grounded_ops: list[tuple[float, str]] = []
    derived_cands: list[tuple[float, str, str]] = []
    for qv, qu, qraw in claim_qs:
        if _quantity_grounded_in_source(qv, qu, src_qs, src_has_pct_metric=src_has_pct_metric):
            grounded_ops.append((qv, qu))
        else:
            derived_cands.append((qv, qu, qraw))

    # When a small integer difference (e.g. `difference of 1` in `9 - 8 = 1`) happens to also appear
    # elsewhere in `sources` (e.g. `Reviewer 1`), recover it ONLY from explicit difference-result phrasing.
    if not derived_cands:
        explicit_diffs = _extract_explicit_diff_results(claim_text)
        if explicit_diffs:
            remaining_ops = list(grounded_ops)
            recovered: list[tuple[float, str, str]] = []
            for ev, eu, eraw in explicit_diffs:
                for idx_r, (gv, gu) in enumerate(remaining_ops):
                    if gu == eu and math.isclose(gv, ev, abs_tol=1e-4):
                        remaining_ops.pop(idx_r)
                        recovered.append((ev, eu, eraw))
                        break
            if recovered and len(remaining_ops) >= 2:
                grounded_ops = remaining_ops
                derived_cands = recovered

    if len(grounded_ops) < 2 or not (1 <= len(derived_cands) <= 4):
        return None

    # Exclude structural label indices (e.g. `Reviewer 2`, `Table 1`, `Block 4`) from candidate operands
    # when at least two non-label grounded operands remain.
    label_vals = _extract_label_bound_values(claim_text)
    if label_vals:
        filtered_ops = list(grounded_ops)
        for lv in label_vals:
            for idx_l, (gv, gu) in enumerate(filtered_ops):
                if not gu and math.isclose(gv, lv, abs_tol=1e-6):
                    filtered_ops.pop(idx_l)
                    break
        if len(filtered_ops) >= 2:
            grounded_ops = filtered_ops

    bindings = extract_entity_quantity_bindings(all_src_text)
    matched_derivs: list[dict[str, Any]] = []
    matched_pairs: list[tuple[float, float]] = []

    for tv, tu, _ in derived_cands:
        found_sub: dict[str, Any] | None = None
        for i in range(len(grounded_ops)):
            for j in range(len(grounded_ops)):
                if i == j:
                    continue
                a_val, a_u = grounded_ops[i]
                b_val, b_u = grounded_ops[j]
                if a_u != b_u:
                    continue
                if math.isclose(tv, 0.0, abs_tol=1e-9):
                    if not math.isclose(a_val, b_val, abs_tol=1e-9):
                        continue
                    diff = 0.0
                elif tv < 0:
                    if a_val >= b_val:
                        continue
                    diff = a_val - b_val
                else:
                    if a_val <= b_val or math.isclose(a_val, b_val, abs_tol=1e-9):
                        continue
                    diff = a_val - b_val
                if _operands_have_conflicting_splits(a_val, b_val, bindings):
                    continue
                req_unit = "pp" if a_u == "%" else a_u
                if tu != req_unit:
                    continue
                tol = max(0.05, abs(diff) * 1e-3)
                cmp_ok = (
                    math.isclose(diff, tv, abs_tol=tol)
                    if tv <= 0
                    else math.isclose(diff, abs(tv), abs_tol=tol)
                )
                if cmp_ok:
                    found_sub = {
                        "op": "diff_pp" if a_u == "%" else "sub",
                        "operands": [
                            {"value": a_val, "unit": a_u},
                            {"value": b_val, "unit": b_u},
                        ],
                        "expected_unit": req_unit,
                        "computed": round(diff, 4),
                        "tolerance": tol,
                    }
                    matched_pairs.append((a_val, b_val))
                    break
            if found_sub is not None:
                break
        if found_sub is None:
            return None
        matched_derivs.append(found_sub)

    if _has_self_contradictory_numeric_direction(claim_text, matched_pairs):
        return None

    used_sids = [
        str(src.get("id") or src.get("source_unit_id") or src.get("unit_id") or "")
        for src in sources
        if isinstance(src, Mapping) and (src.get("id") or src.get("source_unit_id") or src.get("unit_id"))
    ]
    return {
        "op": "multi_diff",
        "derivations": matched_derivs,
        "used_source_ids": list(dict.fromkeys(used_sids)),
    }


_MEAN_CUE_RE = re.compile(
    r"\b(?:mean|average|avg\.?|arithmetic\s+mean|trung\s+bình(?:\s+cộng)?)\b",
    re.IGNORECASE,
)
_MUL_CUE_RE = re.compile(
    r"(?:\b(?:multiply(?:ing)?|multiplied|product|times|nhân|tích)\b|[×*])",
    re.IGNORECASE,
)
_ADD_CUE_RE = re.compile(
    r"(?:\b(?:add(?:ing)?|added|plus|sum|total|cộng|tổng)\b|\+)",
    re.IGNORECASE,
)
_SUB_CUE_RE = re.compile(
    r"\b(?:subtract(?:ing)?|subtracted|minus|difference|less|trừ|hiệu(?:\s+số)?|chênh\s+lệch)\b",
    re.IGNORECASE,
)


def _strip_pm_uncertainties(text: str) -> str:
    """Removes trailing `± std` uncertainty values so table cells like `45.63±6.22` yield `45.63`."""
    return re.sub(r"[±]\s*\d+(?:[.,]\d+)?%?", " ", text or "")


def _collect_source_ids(sources: Sequence[Mapping[str, Any]]) -> list[str]:
    return list(
        dict.fromkeys(
            str(src.get("id") or src.get("source_unit_id") or src.get("unit_id") or "")
            for src in sources
            if isinstance(src, Mapping) and (src.get("id") or src.get("source_unit_id") or src.get("unit_id"))
        )
    )


_COUNT_WORD_TO_INT: dict[str, int] = {
    "two": 2, "both": 2, "hai": 2, "cả hai": 2,
    "three": 3, "ba": 3,
    "four": 4, "bốn": 4, "tư": 4,
    "five": 5, "năm": 5,
    "six": 6, "sáu": 6,
    "seven": 7, "bảy": 7,
    "eight": 8, "tám": 8,
    "nine": 9, "chín": 9,
    "ten": 10, "mười": 10,
    "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14, "fifteen": 15,
    "sixteen": 16, "seventeen": 17, "eighteen": 18, "nineteen": 19, "twenty": 20,
}

_GROUP_NOUN_RE = (
    r"(?:reviewers?|evaluators?|annotators?|raters?|experts?|models?|methods?|systems?|"
    r"baselines?|runs?|trials?|datasets?|groups?|samples?|folds?|seeds?|subjects?|participants?|"
    r"chuyên\s+gia|người\s+đánh\s+giá|mô\s+hình|phương\s+pháp|nhóm|tập\s+dữ\s+liệu)"
)

_EXPECTED_GROUP_COUNT_RE = re.compile(
    r"\b(?:all|across(?:\s+all)?|of(?:\s+the)?|for(?:\s+all)?|among(?:\s+all)?|cả|tất\s+cả|trên\s+cả)\s+"
    r"(?:the\s+)?(\d{1,2}|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|"
    r"thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen|twenty|"
    r"hai|ba|bốn|năm|sáu|bảy|tám|chín|mười)\s+"
    + _GROUP_NOUN_RE
    + r"\b|\b(both)\s+"
    + _GROUP_NOUN_RE
    + r"\b",
    re.IGNORECASE,
)

_UNIVERSAL_GROUP_CUE_RE = re.compile(
    r"\b(?:all|across\s+all|every|tất\s+cả|toàn\s+bộ|cả)\b",
    re.IGNORECASE,
)

_GENERIC_METRIC_COL_RE = re.compile(
    r"\b(aro-?val|arousal|valence|gesture|accuracy|accuracies|precision|recall|f1(?:-?score)?|"
    r"bleu|rouge|wer|cer|per|auc|rmse|mae|mse|r2|r\^2|sharpe|latency|memory|size|param(?:eter)?s?|"
    r"time|cost|loss|logicality|storytelling|readability|throughput|flops|macs)\b",
    re.IGNORECASE,
)

_TABLE_TAG_RE = re.compile(r"\b(?:table|tab\.?|bảng)\s*([IVX]+|\d+)\b", re.IGNORECASE)


def _strip_label_bound_spans(text: str) -> str:
    """Removes structural index labels (`Block 4`, `Table 1`, `Reviewer 2`) by span without deleting measured values."""
    return _LABEL_BOUND_NUM_RE.sub(" ", text or "")


def _extract_expected_group_count(claim_text: str) -> Optional[int]:
    """Extracts an explicitly stated item count from `claim_text` (e.g. `all seven reviewers` -> 7, `both models` -> 2)."""
    m = _EXPECTED_GROUP_COUNT_RE.search(claim_text or "")
    if not m:
        return None
    raw = (m.group(1) or m.group(2) or "").strip().lower()
    if raw.isdigit():
        val = int(raw)
        return val if 2 <= val <= 50 else None
    return _COUNT_WORD_TO_INT.get(raw)


def _count_distinct_source_group_rows(claim_text: str, sources: Sequence[Mapping[str, Any]]) -> int:
    """Counts distinct indexed group rows in `sources` (e.g. `Reviewer 1`..`Reviewer 7` -> 7) when claim asks over all items."""
    c_low = (claim_text or "").lower()
    all_src = "\n".join(
        str(src.get("quote") or src.get("text") or src.get("content") or "")
        for src in sources
        if isinstance(src, Mapping)
    )
    for plural_re, row_re in (
        (r"\b(?:reviewers?|chuyên\s+gia|người\s+đánh\s+giá)\b", r"\b(?:reviewer|chuyên\s+gia)\s*(\d+)\b"),
        (r"\b(?:folds?)\b", r"\bfold\s*(\d+)\b"),
        (r"\b(?:trials?|runs?)\b", r"\b(?:trial|run)\s*(\d+)\b"),
        (r"\b(?:groups?|nhóm)\b", r"\b(?:group|nhóm)\s*([A-Z0-9]+)\b"),
    ):
        if re.search(plural_re, c_low):
            ids = {m.group(1).lower() for m in re.finditer(row_re, all_src, re.IGNORECASE)}
            if len(ids) >= 2:
                return len(ids)
    return 0


def _extract_claim_subject_entities(text: str) -> list[str]:
    """Extracts distinct named model/method/entity identifiers (e.g. `MobileNetV2`, `MTRCNN`) from a text span."""
    ent_tokens: list[str] = []
    seen_e: set[str] = set()
    _skip = frozenset({
        "table", "figure", "section", "model", "models", "method", "methods", "mean", "average",
        "difference", "accuracy", "accuracies", "score", "scores", "the", "and", "from", "between",
        "aro-val", "arousal", "valence", "gesture", "param", "params", "size", "latency", "memory",
        "logicality", "storytelling", "readability", "reviewer", "reviewers", "across", "all",
    })
    for m in re.finditer(r"\b([A-Z][A-Za-z0-9_-]{2,})\b", text or ""):
        tok = m.group(1)
        tl = tok.lower()
        if tl in _skip or tl in seen_e or re.fullmatch(r"[IVX]+", tok):
            continue
        if any(ch.isupper() for ch in tok[1:]) or any(ch.isdigit() for ch in tok) or tok.isupper():
            seen_e.add(tl)
            ent_tokens.append(tok)
    return ent_tokens


def _extract_metric_column_tags(text: str) -> set[str]:
    """Extracts canonical metric/column qualifiers (`aro-val`, `gesture`, `size`, `accuracy`, etc.) from text."""
    tags: set[str] = set()
    for m in _GENERIC_METRIC_COL_RE.finditer(text or ""):
        raw = m.group(1).lower().replace("accuracies", "accuracy")
        if raw == "aroval":
            raw = "aro-val"
        tags.add(raw)
    # Capture specific hyphenated/capitalized qualifier right before `accuracy`/`score` (e.g. `Top-1 accuracy`)
    for m in re.finditer(r"\b([A-Za-z][A-Za-z0-9]*(?:-[A-Za-z0-9]+)+)\s+(?:accurac(?:y|ies)|scores?|metric|values?)\b", text or "", re.IGNORECASE):
        tags.add(m.group(1).lower())
    return tags


def _extract_table_tags(text: str) -> set[str]:
    return {m.group(1).lower() for m in _TABLE_TAG_RE.finditer(text or "")}


def _extract_indexed_entity_key(text: str) -> str:
    """Extracts an indexed entity label (e.g. `reviewer:4`) from a claim for deduplicating group items."""
    m = re.search(r"\b(reviewer|model|group|fold|trial|run|chuyên\s+gia|nhóm)\s+([A-Za-z0-9]+)\b", text or "", re.IGNORECASE)
    if m:
        return f"{m.group(1).lower()}:{m.group(2).lower()}"
    return ""


def _parse_ordered_mul_expr(claim_text: str) -> Optional[tuple[str, list[tuple[float, str]]]]:
    """
    Strictly parses an explicit ORDERED multiplication / multiply-add / multiply-subtract expression
    from `claim_text` so operands can NEVER be freely permuted (`2 * 16 + 3` can never match `16 * 3 + 2 = 50`).
    Returns `(op_name, [(val, unit), ...])` where for `mul_add`/`mul_sub`, `operands[0] * operands[1] ± operands[2]`.
    """
    cleaned = _strip_label_bound_spans(claim_text)

    def _to_f(s: str) -> Optional[float]:
        try:
            return float(s.replace("−", "-").replace(",", "."))
        except ValueError:
            return None

    def _to_u(u: Optional[str]) -> str:
        return canonicalize_unit_strict(u) if u else ""

    # 1. Explicit symbolic `a * b + c` or `a × b - c`
    m_sym = re.search(
        r"(?<![A-Za-z0-9_.])([−+-]?\d+(?:[.,]\d+)?)\s*(%|ms|s|mb|gb)?\s*[*×⋅]\s*"
        r"([−+-]?\d+(?:[.,]\d+)?)\s*(%|ms|s|mb|gb)?\s*([+−-])\s*"
        r"([−+-]?\d+(?:[.,]\d+)?)\s*(%|ms|s|mb|gb)?(?![A-Za-z0-9_.])",
        cleaned,
        re.IGNORECASE,
    )
    if m_sym:
        a, b, c = _to_f(m_sym.group(1)), _to_f(m_sym.group(3)), _to_f(m_sym.group(6))
        if a is not None and b is not None and c is not None:
            op_name = "mul_add" if m_sym.group(5) == "+" else "mul_sub"
            return op_name, [(a, _to_u(m_sym.group(2))), (b, _to_u(m_sym.group(4))), (c, _to_u(m_sym.group(7)))]

    # 2. Explicit EN prose: `multiply(ing) ... <a> ... by ... <b> ... (and|then) (add(ing)|plus|subtract(ing)|minus) ... <c>`
    m_en = re.search(
        r"\b(?:multiply(?:ing)?|multiplied)\b[^.,;]{0,90}?(?<![A-Za-z0-9_.])([−+-]?\d+(?:[.,]\d+)?)\s*(%|ms|s|mb|gb)?\b"
        r"[^.,;]{0,40}?\bby\b[^.,;]{0,90}?(?<![A-Za-z0-9_.])([−+-]?\d+(?:[.,]\d+)?)\s*(%|ms|s|mb|gb)?\b"
        r"[^.,;]{0,40}?\b(?:(?:and|then)\s+)?(add(?:ing)?|added|plus|subtract(?:ing)?|subtracted|minus)\b"
        r"[^.,;]{0,90}?(?<![A-Za-z0-9_.])([−+-]?\d+(?:[.,]\d+)?)\s*(%|ms|s|mb|gb)?\b",
        cleaned,
        re.IGNORECASE,
    )
    if m_en:
        a, b, c = _to_f(m_en.group(1)), _to_f(m_en.group(3)), _to_f(m_en.group(6))
        if a is not None and b is not None and c is not None:
            op_w = m_en.group(5).lower()
            op_name = "mul_add" if op_w.startswith(("add", "plus")) else "mul_sub"
            return op_name, [(a, _to_u(m_en.group(2))), (b, _to_u(m_en.group(4))), (c, _to_u(m_en.group(7)))]

    # 3. Explicit VI prose: `nhân ... <a> ... với/cho ... <b> ... (rồi/và) (cộng|trừ) ... <c>`
    m_vi = re.search(
        r"\bnhân\b[^.,;]{0,90}?(?<![A-Za-z0-9_.])([−+-]?\d+(?:[.,]\d+)?)\s*(%|ms|s|mb|gb)?\b"
        r"[^.,;]{0,40}?\b(?:với|cho)\b[^.,;]{0,90}?(?<![A-Za-z0-9_.])([−+-]?\d+(?:[.,]\d+)?)\s*(%|ms|s|mb|gb)?\b"
        r"[^.,;]{0,40}?\b(?:(?:rồi|và|sau\s+đó)\s+)?(cộng|trừ)\b"
        r"[^.,;]{0,90}?(?<![A-Za-z0-9_.])([−+-]?\d+(?:[.,]\d+)?)\s*(%|ms|s|mb|gb)?\b",
        cleaned,
        re.IGNORECASE,
    )
    if m_vi:
        a, b, c = _to_f(m_vi.group(1)), _to_f(m_vi.group(3)), _to_f(m_vi.group(6))
        if a is not None and b is not None and c is not None:
            op_name = "mul_add" if m_vi.group(5).lower() == "cộng" else "mul_sub"
            return op_name, [(a, _to_u(m_vi.group(2))), (b, _to_u(m_vi.group(4))), (c, _to_u(m_vi.group(7)))]

    # 4. Pure ordered multiplication (only when NO add/sub cue is present)
    if not _ADD_CUE_RE.search(cleaned) and not _SUB_CUE_RE.search(cleaned):
        for pat in (
            r"(?<![A-Za-z0-9_.])([−+-]?\d+(?:[.,]\d+)?)\s*(%|ms|s|mb|gb)?\s*[*×⋅]\s*([−+-]?\d+(?:[.,]\d+)?)\s*(%|ms|s|mb|gb)?(?![A-Za-z0-9_.])",
            r"\b(?:multiply(?:ing)?|multiplied)\b[^.,;]{0,80}?(?<![A-Za-z0-9_.])([−+-]?\d+(?:[.,]\d+)?)\s*(%|ms|s|mb|gb)?\b[^.,;]{0,40}?\bby\b[^.,;]{0,80}?(?<![A-Za-z0-9_.])([−+-]?\d+(?:[.,]\d+)?)\s*(%|ms|s|mb|gb)?\b",
            r"\b(?:product\s+of|tích\s+(?:của|giữa))\b[^.,;]{0,60}?(?<![A-Za-z0-9_.])([−+-]?\d+(?:[.,]\d+)?)\s*(%|ms|s|mb|gb)?\b[^.,;]{0,40}?\b(?:and|và)\b[^.,;]{0,60}?(?<![A-Za-z0-9_.])([−+-]?\d+(?:[.,]\d+)?)\s*(%|ms|s|mb|gb)?\b",
        ):
            m_m = re.search(pat, cleaned, re.IGNORECASE)
            if m_m:
                a, b = _to_f(m_m.group(1)), _to_f(m_m.group(3))
                if a is not None and b is not None:
                    return "mul", [(a, _to_u(m_m.group(2))), (b, _to_u(m_m.group(4)))]

    return None


def _extract_prior_claim_numeric_facts(
    prior_claims: Sequence[Mapping[str, Any]] | None,
    sources: Sequence[Mapping[str, Any]],
) -> tuple[list[tuple[str, float, str, list[str]]], list[tuple[float, float, str, str]]]:
    """
    Extracts verified single-measurement facts `(claim_text, value, unit, evidence_ids)` and
    verified difference pairs `(a, b, unit, entity_key)` from already-verified claims in the same batch.
    Strictly ignores any non-SUPPORT claim so unverified values can never enter a derivation.
    """
    scalar_facts: list[tuple[str, float, str, list[str]]] = []
    diff_pairs: list[tuple[float, float, str, str]] = []
    if not prior_claims:
        return scalar_facts, diff_pairs
    all_src_text = "\n".join(
        str(src.get("quote") or src.get("text") or src.get("content") or "")
        for src in sources
        if isinstance(src, Mapping)
    )
    src_qs = extract_structured_quantities(all_src_text)
    src_has_pct = bool(_EXPLICIT_PCT_METRIC_TAG_RE.search(all_src_text))
    for pc in prior_claims:
        if not isinstance(pc, Mapping):
            continue
        if str(pc.get("status") or "").upper() not in {"SUPPORT", "SUPPORTED"}:
            continue
        ptxt = str(pc.get("text") or pc.get("claim_text") or "").strip()
        if not ptxt:
            continue
        p_ev = [str(e) for e in (pc.get("evidence_ids") or []) if isinstance(e, str) and e]
        p_ent_key = _extract_indexed_entity_key(ptxt)
        p_deriv = pc.get("derivation")
        if isinstance(p_deriv, Mapping):
            dop = str(p_deriv.get("op") or "").lower()
            if dop == "multi_diff":
                for sub in p_deriv.get("derivations") or []:
                    s_ops = sub.get("operands") or []
                    if len(s_ops) == 2:
                        try:
                            diff_pairs.append((
                                float(s_ops[0]["value"]),
                                float(s_ops[1]["value"]),
                                canonicalize_unit_strict(s_ops[0].get("unit")),
                                p_ent_key,
                            ))
                        except (KeyError, TypeError, ValueError):
                            pass
                continue
            elif dop in {"sub", "diff", "diff_pp"}:
                s_ops = p_deriv.get("operands") or []
                if len(s_ops) == 2:
                    try:
                        diff_pairs.append((
                            float(s_ops[0]["value"]),
                            float(s_ops[1]["value"]),
                            canonicalize_unit_strict(s_ops[0].get("unit")),
                            p_ent_key,
                        ))
                    except (KeyError, TypeError, ValueError):
                        pass
                continue
        # Single-measurement verified claim (skip structural label numbers like `Table 1`, `Reviewer 2`)
        p_cleaned = _strip_label_bound_spans(ptxt)
        p_qs = extract_structured_quantities(p_cleaned)
        grounded_rem = [
            (qv, qu) for qv, qu, _ in p_qs
            if _quantity_grounded_in_source(qv, qu, src_qs, src_has_pct_metric=src_has_pct)
        ]
        if len(grounded_rem) == 1:
            scalar_facts.append((ptxt, grounded_rem[0][0], grounded_rem[0][1], p_ev))
    return scalar_facts, diff_pairs


def _extract_header_bound_table_values(
    sources: Sequence[Mapping[str, Any]],
    entities: Sequence[str],
    col_tags: set[str],
) -> list[tuple[str, float, str, str]]:
    """
    Strictly extracts `(entity, value, unit, source_id)` ONLY from structured Markdown pipe tables
    whose column header explicitly matches `col_tags` (e.g. `Aro-Val` -> exact column index).
    NEVER scans arbitrary columns or guesses columns on headerless flat lines.
    """
    if not col_tags:
        return []
    # Require at least one specific column tag (not just generic `"accuracy"` when a specific header exists)
    specific_tags = {t for t in col_tags if t not in {"accuracy", "score", "value", "values"}}
    match_tags = specific_tags or col_tags

    out: list[tuple[str, float, str, str]] = []
    for src in sources:
        if not isinstance(src, Mapping):
            continue
        sid = str(src.get("id") or src.get("source_unit_id") or src.get("unit_id") or "")
        raw_txt = str(src.get("quote") or src.get("text") or src.get("content") or "")
        pipe_lines = [ln.strip() for ln in raw_txt.splitlines() if ln.strip().startswith("|") and ln.strip().endswith("|")]
        if len(pipe_lines) < 3:
            continue
        # Locate separator line `| --- | --- |`
        sep_idx = next((idx for idx, ln in enumerate(pipe_lines) if re.fullmatch(r"[\|\s:\-]+", ln)), -1)
        if sep_idx < 1:
            continue
        hdr_cells = [c.strip() for c in pipe_lines[sep_idx - 1].strip("|").split("|")]
        matched_cols = [
            ci for ci, hdr in enumerate(hdr_cells)
            if any(re.search(rf"(?<![a-z0-9]){re.escape(tg)}(?![a-z0-9])", hdr.lower()) for tg in match_tags)
        ]
        if len(matched_cols) != 1:
            continue
        target_col = matched_cols[0]
        hdr_unit_m = re.search(r"[\(\[]\s*(%|s|ms|mb|gb|kb|tb|hz|khz|mhz|ghz|db|km|m|cm|mm|kg|g|mg|usd)\s*[\)\]]", hdr_cells[target_col], re.IGNORECASE)
        hdr_unit = canonicalize_unit_strict(hdr_unit_m.group(1)) if hdr_unit_m else ""
        data_rows = [
            [c.strip() for c in ln.strip("|").split("|")]
            for ln in pipe_lines[sep_idx + 1 :]
            if not re.fullmatch(r"[\|\s:\-]+", ln)
        ]
        if entities:
            for ent in entities:
                ent_re = re.compile(rf"(?<![A-Za-z0-9]){re.escape(ent)}(?![A-Za-z0-9])", re.IGNORECASE)
                for row_cells in data_rows:
                    if target_col >= len(row_cells):
                        continue
                    if any(ent_re.search(c) for c in row_cells):
                        cell_clean = _strip_pm_uncertainties(row_cells[target_col])
                        c_qs = extract_structured_quantities(cell_clean)
                        if len(c_qs) == 1:
                            val, u, _ = c_qs[0]
                            out.append((ent, val, u or hdr_unit, sid))
                            break
        elif len(data_rows) == 1 and target_col < len(data_rows[0]):
            cell_clean = _strip_pm_uncertainties(data_rows[0][target_col])
            c_qs = extract_structured_quantities(cell_clean)
            if len(c_qs) == 1:
                val, u, _ = c_qs[0]
                out.append(("", val, u or hdr_unit, sid))
    return out


def _facts_compatible_with_col_and_table(
    fact_text: str,
    req_col_tags: set[str],
    req_table_tags: set[str],
) -> bool:
    """Checks that a verified prior fact matches requested column/metric & table tags with zero cross-column leakage."""
    f_cols = _extract_metric_column_tags(fact_text)
    f_tables = _extract_table_tags(fact_text)
    if req_table_tags and f_tables and not (req_table_tags & f_tables):
        return False
    req_spec = {t for t in req_col_tags if t not in {"accuracy", "score", "value", "values"}}
    f_spec = {t for t in f_cols if t not in {"accuracy", "score", "value", "values"}}
    if req_spec and f_spec and not req_spec.issubset(f_spec):
        return False
    if req_spec and not f_spec:
        return False
    return True


def _named_mean_inputs(
    text: str, sources: Sequence[Mapping[str, Any]], scalar_facts, *, subtract: bool,
) -> list[tuple[float, str]] | None:
    """Resolve each named operand independently of the proposed values and result.

    None denotes a generic mean. An empty list denotes a named mean lacking proof.
    """
    marker = _MEAN_CUE_RE.search(text)
    before = text[:marker.start()] if subtract and marker else ""
    tail = text[len(before):]
    entities = _extract_claim_subject_entities(tail)
    columns = _extract_metric_column_tags(tail) or _extract_metric_column_tags(text)
    if len(entities) < 2 or not columns:
        return None

    def resolve(clause, names, tags, pool):
        tables = _extract_table_tags(clause)
        relevant = []
        for src in pool:
            src_text = str(src.get("quote") or src.get("text") or src.get("content") or "")
            labels = _extract_table_tags(src_text)
            if not tables or not labels or labels <= tables:
                relevant.append(src)
        rows = _extract_header_bound_table_values(relevant, names, tags)
        if rows:
            # Incomplete or conflicting table evidence must not be patched with another column.
            if sorted(row[0] for row in rows) != sorted(names or [""]):
                return [], set()
            return [(v, u) for _, v, u, _ in rows], {sid for _, _, _, sid in rows}
        vals = []
        for name in names or [""]:
            matches = [
                (v, unit) for fact, v, unit, _ in scalar_facts
                if (not name or re.search(rf"(?<!\w){re.escape(name)}(?!\w)", fact, re.I))
                and _facts_compatible_with_col_and_table(fact, tags, tables)
                and (not tables or _extract_table_tags(fact) == tables)
            ]
            if len(matches) != 1:
                return [], set()
            vals.extend(matches)
        return vals, set()

    mean, ids = resolve(tail, entities, columns, sources)
    if not mean or not subtract:
        return mean
    rest = [src for src in sources if str(src.get("id") or src.get("source_unit_id") or src.get("unit_id") or "") not in ids]
    base, _ = resolve(before, _extract_claim_subject_entities(before),
                      _extract_metric_column_tags(before) or columns, rest)
    return base + mean if len(base) == 1 else []


_REVIEWER_ROW = re.compile(r"(?:reviewer|chuyên\s+gia|người\s+đánh\s+giá)\s*(\d+)", re.I)


def _reviewer_pairs_match(context: str, source_text: str, pairs: list[tuple[float, float]]) -> bool:
    """Match the multiset of scores, preserving identical pairs from different reviewers."""
    if not re.search(r"\b(?:reviewers?|chuyên\s+gia|người\s+đánh\s+giá)\b", context, re.I):
        return True
    metrics = list(dict.fromkeys(m.group().casefold() for m in _GENERIC_METRIC_COL_RE.finditer(context)))
    if len(metrics) != 2:
        return False
    columns = None
    rows = {}
    for line in source_text.splitlines():
        cells = [cell.strip().casefold() for cell in line.strip().strip("|").split("|")]
        if all(metric in cells for metric in metrics):
            columns = [cells.index(metric) for metric in metrics]
            continue
        row = _REVIEWER_ROW.fullmatch(cells[0])
        if not row:
            continue
        if not columns or max(columns) >= len(cells):
            return False
        values = [extract_structured_quantities(cells[i]) for i in columns]
        if any(len(v) != 1 for v in values):
            return False
        pair = (values[0][0][0], values[1][0][0])
        key = int(row[1])
        if rows.setdefault(key, pair) != pair:
            return False
    return sorted(rows.values()) == sorted(pairs)


def _dimension_role_error(context: str, source: str, values: list[float]) -> str:
    """Check labeled range, T × F and block-repeat operands against their own cells."""
    path = re.search(r"\b(fast|slow)\s+(?:path\s+)?([tf])\s+dimension\b", context, re.I)
    repeat = re.search(r"\bblock\s+(\d+)\s+(?:repeat count|repetitions?)\b", context, re.I)
    if not path and not repeat:
        return ""
    checks = []
    if repeat:
        # The architecture table flattens each path to "kernel × kernel, channels repeats".
        cells = re.findall(rf"\bBlock\s+{repeat[1]}\s*\|\s*([^|\n]+)", source, re.I)
        counts = {float(n) for cell in cells for n in re.findall(r"\d+\s*[×x]\s*\d+\s*,\s*\d+\s+(\d+)\b", cell)}
        checks.append((counts, values[2]))
    if path:
        block = re.search(r"\bafter\s+block\s+(\d+)\b", context, re.I)
        segments = re.findall(rf"\bBlock\s+{block[1]}\b(.*?)(?=\bBlock\s+\d+\b|$)", source, re.I | re.S) if block else [source]
        axis = 0 if path[2].lower() == "t" else 1
        dims = {float(size[axis]) for seg in segments for size in re.findall(
            rf"\b{path[1]}\s*:\s*(\d+)\s*[×x]\s*(\d+)", seg, re.I)}
        checks.append((dims, values[1]))
    limit = re.search(r"\b(maximum|minimum)\s+(?:band\s+pass\s+)?bandwidth fraction\b", context, re.I)
    if limit:
        idx = 1 if limit[1].lower() == "maximum" else 0
        bounds = re.findall(r"bandwidth fraction\s+(\d+(?:\.\d+)?)\s*/\s*(\d+(?:\.\d+)?)", source, re.I)
        checks.append(({float(pair[idx]) for pair in bounds}, values[0]))
    if any(len(found) == 1 and value not in found for found, value in checks):
        return "operand_role_mismatch"
    return "" if all(len(found) == 1 for found, _ in checks) else "operand_role_unresolved"



def _infer_grounded_arithmetic_derivation(
    claim_text: str,
    sources: Sequence[Mapping[str, Any]],
    *,
    prior_claims: Sequence[Mapping[str, Any]] | None = None,
) -> Optional[dict[str, Any]]:
    """
    Deterministically infers fail-closed arithmetic derivations beyond simple subtraction/ratio:
      1. Ordered `mul_add` (`a * b + c`), `mul_sub` (`a * b - c`), `mul` (`a * b`), `sum` (`sum(all_ops)`)
         from explicit ordered expressions in `claim_text` (NEVER freely permuting operands!).
      2. `mean_of_diffs` (`mean(a_i - b_i)`) from verified prior difference claims ONLY when the
         exact required item count is satisfied (e.g. all 7 distinct reviewers -> 7 pairs, NEVER 2 of 7!).
      3. `mean` (`sum(ops) / k`) and `diff_from_mean` (`x - mean(y_1, ..., y_k)`) ONLY from:
         (a) explicit operands stated in `claim_text`,
         (b) verified prior scalar claims matching every named entity + metric/column + table tag, or
         (c) header-bound Markdown pipe table columns matching the exact requested metric/column label.
    NEVER scans arbitrary columns or guesses operands from headerless tables.
    """
    if not claim_text or not sources:
        return None
    has_mean = bool(_MEAN_CUE_RE.search(claim_text))
    has_mul = bool(_MUL_CUE_RE.search(claim_text))
    has_add = bool(_ADD_CUE_RE.search(claim_text))
    has_sub = bool(_SUB_CUE_RE.search(claim_text))
    if not (has_mean or has_mul or has_add):
        return None

    all_src_text = "\n".join(
        str(src.get("quote") or src.get("text") or src.get("content") or "")
        for src in sources
        if isinstance(src, Mapping)
    )
    src_qs = extract_structured_quantities(all_src_text)
    if not src_qs:
        return None
    src_has_pct = bool(_EXPLICIT_PCT_METRIC_TAG_RE.search(all_src_text))
    claim_qs = extract_structured_quantities(claim_text)
    if not claim_qs:
        return None

    grounded_ops: list[tuple[float, str]] = []
    derived_cands: list[tuple[float, str, str]] = []
    for qv, qu, qraw in claim_qs:
        if _quantity_grounded_in_source(qv, qu, src_qs, src_has_pct_metric=src_has_pct):
            grounded_ops.append((qv, qu))
        else:
            derived_cands.append((qv, qu, qraw))

    used_sids = _collect_source_ids(sources)
    cleaned_claim_for_ops = _strip_label_bound_spans(claim_text)
    non_label_ops = [
        (qv, qu) for qv, qu, _ in extract_structured_quantities(cleaned_claim_for_ops)
        if _quantity_grounded_in_source(qv, qu, src_qs, src_has_pct_metric=src_has_pct)
    ]

    # 1. Strictly ordered `mul_add` / `mul_sub` / `mul` / `sum` (NEVER permute operands!)
    if len(derived_cands) == 1 and (has_mul or (has_add and not has_mean)):
        tv, tu, _ = derived_cands[0]
        tol = max(0.05, abs(tv) * 1e-3)
        if has_mul:
            parsed_mul = _parse_ordered_mul_expr(claim_text)
            if parsed_mul is None:
                return None
            op_name, ordered_ops = parsed_mul
            if not all(
                u == tu and _quantity_grounded_in_source(v, u, src_qs, src_has_pct_metric=src_has_pct)
                for v, u in ordered_ops
            ):
                return None
            if op_name == "mul_add":
                comp = ordered_ops[0][0] * ordered_ops[1][0] + ordered_ops[2][0]
            elif op_name == "mul_sub":
                comp = ordered_ops[0][0] * ordered_ops[1][0] - ordered_ops[2][0]
            else:
                comp = ordered_ops[0][0] * ordered_ops[1][0]
            if math.isclose(comp, tv, abs_tol=tol):
                return {
                    "op": op_name,
                    "operands": [{"value": v, "unit": u} for v, u in ordered_ops],
                    "expected_unit": tu,
                    "tolerance": tol,
                    "used_source_ids": used_sids,
                }
            return None
        if has_add and not has_mul and not has_sub:
            same_u_ops = [(v, u) for v, u in non_label_ops if u == tu]
            if len(same_u_ops) >= 2 and math.isclose(sum(v for v, _ in same_u_ops), tv, abs_tol=tol):
                return {
                    "op": "sum",
                    "operands": [{"value": v, "unit": u} for v, u in same_u_ops],
                    "expected_unit": tu,
                    "tolerance": tol,
                    "used_source_ids": used_sids,
                }

    # 2. `mean_of_diffs`, `diff_from_mean`, and `mean`
    if has_mean:
        target_cand: tuple[float, str, str] | None = derived_cands[0] if len(derived_cands) == 1 else None
        if target_cand is None and not derived_cands:
            m_res = re.search(
                r"(?:\b(?:is|equals?|là|bằng)\s*|=\s*)([−+-]?\d+(?:[.,]\d+)?)\s*(%|điểm\s+phần\s+trăm|percentage\s+points?|pp\b)?(?:\s*[.,;)]|\s*$)",
                claim_text,
                re.IGNORECASE,
            )
            if m_res:
                try:
                    rv = float(m_res.group(1).replace("−", "-").replace(",", "."))
                    ru = canonicalize_unit_strict(m_res.group(2)) if m_res.group(2) else ""
                    target_cand = (rv, ru, m_res.group(1))
                except ValueError:
                    target_cand = None
        if target_cand is None:
            return None
        tv, tu, _ = target_cand
        tol_tight = min(0.05, max(0.015, abs(tv) * 1e-3))

        expected_n = _extract_expected_group_count(claim_text)
        src_row_n = _count_distinct_source_group_rows(claim_text, sources)
        scalar_facts, raw_diff_pairs = _extract_prior_claim_numeric_facts(prior_claims, sources)

        # Deduplicate diff_pairs by indexed entity key when present so repeated claims can't inflate count
        seen_ent_keys: set[str] = set()
        diff_pairs: list[tuple[float, float, str]] = []
        for a, b, u, ekey in raw_diff_pairs:
            if ekey:
                if ekey in seen_ent_keys:
                    continue
                seen_ent_keys.add(ekey)
            diff_pairs.append((a, b, u))

        # 2a. `mean_of_diffs` (strictly enforces complete item count: e.g. all 7 reviewers -> MUST have 7 pairs!)
        if has_sub and len(diff_pairs) >= 2:
            count_ok = True
            if expected_n is not None and len(diff_pairs) != expected_n:
                count_ok = False
            elif expected_n is None and _UNIVERSAL_GROUP_CUE_RE.search(claim_text) and src_row_n >= 2 and len(diff_pairs) < src_row_n:
                count_ok = False
            pair_units = {u for _, _, u in diff_pairs}
            if count_ok and len(pair_units) == 1:
                pu = next(iter(pair_units))
                req_u = "pp" if pu == "%" else pu
                mean_d = sum(a - b for a, b, _ in diff_pairs) / len(diff_pairs)
                if tu == req_u and math.isclose(mean_d, tv, abs_tol=tol_tight):
                    return {
                        "op": "mean_of_diffs",
                        "pairs": [
                            [{"value": a, "unit": u}, {"value": b, "unit": u}]
                            for a, b, u in diff_pairs
                        ],
                        "expected_unit": req_u,
                        "tolerance": 0.05,
                        "used_source_ids": used_sids,
                    }

        # A named mean must be bound even when the answer supplies its own numbers.
        named = _named_mean_inputs(claim_text, sources, scalar_facts, subtract=has_sub)
        if named is not None:
            if not named or len({u for _, u in named}) != 1:
                return None
            base_unit = named[0][1]
            required = "pp" if has_sub and base_unit == "%" else base_unit
            if tu != required:
                return None
            operands = named
        elif not has_sub:
            operands = [(v, u) for v, u in non_label_ops if u == tu]
        else:
            return None
        tail = operands[1:] if has_sub else operands
        if len(tail) < 2 or (expected_n is not None and len(tail) != expected_n):
            return None
        mean = sum(v for v, _ in tail) / len(tail)
        result = operands[0][0] - mean if has_sub else mean
        if math.isclose(result, tv, abs_tol=tol_tight) or (
            has_sub and math.isclose(abs(result), abs(tv), abs_tol=tol_tight)
        ):
            return {
                "op": "diff_from_mean" if has_sub else "mean",
                "operands": [{"value": v, "unit": u} for v, u in operands],
                "expected_unit": tu,
                "tolerance": 0.05,
                "used_source_ids": used_sids,
            }

    return None


def infer_and_bind_derived_claim(
    claim_text: str,
    sources: Sequence[Mapping[str, Any]],
    *,
    prior_claims: Sequence[Mapping[str, Any]] | None = None,
) -> Optional[dict[str, Any]]:
    """
    Attempts to bind an implicit comparative difference, relative-change, or multiplicative ratio claim
    (e.g., `"B cao hơn A 11 điểm phần trăm"`, `"giảm 37,288 lần từ 175,255.8M xuống 4.7M"`,
    `"143.7 vs 141.0 (+2.7 điểm)"`, `"10.79 pp và 7.00 pp"`) into a formal `derivation` specification
    so it can be deterministically verified.
    """
    if not claim_text or not sources:
        return None
    ratio_spec = _infer_ratio_derivation(claim_text, sources)
    if ratio_spec is not None:
        return ratio_spec
    pairs = extract_directed_entity_pairs(claim_text)
    quantities = extract_structured_quantities(claim_text)
    if pairs and quantities:
        hi_key, lo_key = pairs[0]
        all_bindings: list[dict[str, Any]] = []
        for src in sources:
            if not isinstance(src, Mapping):
                continue
            sid = str(src.get("id") or src.get("source_unit_id") or src.get("unit_id") or "")
            txt = str(src.get("quote") or src.get("text") or src.get("content") or "")
            all_bindings.extend(extract_entity_quantity_bindings(txt, source_id=sid))

        hi_matches = [b for b in all_bindings if b["entity_key"] == hi_key]
        lo_matches = [b for b in all_bindings if b["entity_key"] == lo_key]
        if hi_matches and lo_matches:
            chosen_pair = select_comparison_bindings(claim_text, all_bindings, (hi_key, lo_key))
            if chosen_pair is None:
                return None

            op_hi, op_lo = chosen_pair
            is_rel_pct = bool(
                re.search(r"\b(?:tăng\s+tương\s+đối|phần\s+trăm\s+tương\s+đối|relative\s+(?:increase|change|gain|improvement))\b", claim_text, re.I)
            )
            if any(u == "pp" for _, u, _ in quantities):
                op_name = "diff_pp"
            elif is_rel_pct and op_hi["unit"] == "%" and op_lo["unit"] == "%":
                op_name = "rel_change_pct"
            elif op_hi["unit"] == "%" and op_lo["unit"] == "%":
                # Default subtraction of two percentage metrics requires percentage points ('pp'), NOT bare '%'
                op_name = "diff_pp"
            else:
                op_name = "sub"

            single_spec = {
                "op": op_name,
                "operands": [
                    {
                        "entity": op_hi["entity"],
                        "split": op_hi["split"],
                        "metric": op_hi.get("metric", ""),
                        "value": op_hi["value"],
                        "unit": op_hi["unit"],
                        "evidence_id": op_hi["source_id"],
                    },
                    {
                        "entity": op_lo["entity"],
                        "split": op_lo["split"],
                        "metric": op_lo.get("metric", ""),
                        "value": op_lo["value"],
                        "unit": op_lo["unit"],
                        "evidence_id": op_lo["source_id"],
                    },
                ],
            }
            # If the claim carries multiple derived differences (e.g. 2 scenarios in 1 sentence),
            # try multi_diff before returning a single-pair spec that would flag the 2nd diff as extra.
            multi_spec = _infer_grounded_difference_derivation(claim_text, sources)
            if multi_spec is not None and len(multi_spec.get("derivations") or []) > 1:
                return multi_spec
            return single_spec

    diff_spec = _infer_grounded_difference_derivation(claim_text, sources)
    if diff_spec is not None:
        return diff_spec
    return _infer_grounded_arithmetic_derivation(claim_text, sources, prior_claims=prior_claims)


def verify_derived_claim(
    claim_text: str,
    derivation: Mapping[str, Any],
    sources: Sequence[Mapping[str, Any]],
    *,
    query: str = "",
    prior_claims: Sequence[Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """
    Deterministically verifies a `derived_claim` against linked `SourceUnit`s or `EvidenceSpan`s:
      1. Every operand's `(entity, value, unit)` must appear in the supplied `sources`.
      2. All operands must share the same `split` and `metric` (unless `allow_cross_split=True`).
      3. Python computes the exact result and required unit (`diff_pp` -> `pp`, `rel_change_pct` -> `%`, etc.).
      4. `claim_text` must state the computed value with the exact canonical unit, preserve
         subject-object direction (`higher > lower`), and contain no ungrounded extra numbers!
    """
    if not isinstance(derivation, Mapping):
        return {"passed": False, "reason": "invalid_derivation_spec"}
    op = str(derivation.get("op") or "sub").strip().lower()
    operands = [o for o in (derivation.get("operands") or []) if isinstance(o, Mapping)]
    allow_cross_split = bool(derivation.get("allow_cross_split", False))
    allow_cross_split = allow_cross_split and len(dataset_splits(claim_text)) >= 2
    try:
        tolerance = float(derivation.get("tolerance", 0.05))
    except (ValueError, TypeError):
        return {"passed": False, "reason": "invalid_tolerance"}
    max_tol = 0.05
    if op == "ratio" and len(operands) == 2:
        try:
            _v0, _v1 = abs(float(operands[0]["value"])), abs(float(operands[1]["value"]))
            if _v1 > 0:
                max_tol = max(0.05, (_v0 / _v1) * 0.025)
        except (KeyError, TypeError, ValueError):
            max_tol = 0.05
    elif op in {"mul_add", "mul_sub", "mul", "sum", "mean", "diff_from_mean"} and operands:
        try:
            _mag = max(abs(float(o["value"])) for o in operands)
            if op in {"mul_add", "mul_sub", "mul"}:
                _mag = max(_mag, abs(float(operands[0]["value"]) * float(operands[1]["value"])))
            max_tol = max(0.05, _mag * 2e-3)
        except (KeyError, TypeError, ValueError, IndexError):
            max_tol = 0.05
    if not math.isfinite(tolerance) or not 0 <= tolerance <= max_tol:
        return {"passed": False, "reason": "invalid_tolerance"}

    if not sources:
        return {"passed": False, "reason": "no_sources_for_derivation"}

    if op == "multi_diff":
        sub_derivs = [d for d in (derivation.get("derivations") or []) if isinstance(d, Mapping)]
        if not sub_derivs or len(sub_derivs) > 4:
            return {"passed": False, "reason": "invalid_multi_diff_spec"}
        all_text_m = "\n".join(
            str(src.get("quote") or src.get("text") or src.get("content") or "")
            for src in sources
            if isinstance(src, Mapping)
        )
        if not all_text_m.strip():
            return {"passed": False, "reason": "empty_source_text"}
        sem_ok_m, _, sem_reason_m = check_sentence_entailment_guards(claim_text, all_text_m)
        if not sem_ok_m:
            return {"passed": False, "reason": f"semantic_guard_failed:{sem_reason_m}"}
        math_ok_m, math_reason_m = check_math_and_domain_consistency(claim_text, all_text_m)
        if not math_ok_m:
            return {"passed": False, "reason": f"math_guard_failed:{math_reason_m}"}

        src_qs_m = extract_structured_quantities(all_text_m)
        src_has_pct_m = bool(_EXPLICIT_PCT_METRIC_TAG_RE.search(all_text_m))
        bindings_m = extract_entity_quantity_bindings(all_text_m)

        verified_targets: list[tuple[float, str, float]] = []
        grounded_pairs_m: list[tuple[float, float]] = []
        for sub in sub_derivs:
            sub_ops = [o for o in (sub.get("operands") or []) if isinstance(o, Mapping)]
            if len(sub_ops) != 2:
                return {"passed": False, "reason": "invalid_multi_diff_operands"}
            try:
                v0 = float(sub_ops[0]["value"])
                v1 = float(sub_ops[1]["value"])
            except (KeyError, TypeError, ValueError):
                return {"passed": False, "reason": "invalid_operand_value"}
            u0 = canonicalize_unit_strict(sub_ops[0].get("unit"))
            u1 = canonicalize_unit_strict(sub_ops[1].get("unit"))
            if u0 != u1:
                return {"passed": False, "reason": f"incompatible_units:{[u0, u1]}"}
            if not _quantity_grounded_in_source(v0, u0, src_qs_m, src_has_pct_metric=src_has_pct_m):
                return {"passed": False, "reason": f"operand_value_missing:{v0}{u0}"}
            if not _quantity_grounded_in_source(v1, u1, src_qs_m, src_has_pct_metric=src_has_pct_m):
                return {"passed": False, "reason": f"operand_value_missing:{v1}{u1}"}
            if not allow_cross_split and _operands_have_conflicting_splits(v0, v1, bindings_m):
                return {"passed": False, "reason": "split_mismatch"}
            sub_comp = abs(v0 - v1)
            sub_unit = "pp" if u0 == "%" else u0
            max_sub_tol = max(0.05, sub_comp * 1e-3)
            try:
                sub_tol = float(sub.get("tolerance", max_sub_tol))
            except (ValueError, TypeError):
                return {"passed": False, "reason": "invalid_tolerance"}
            if not 0 <= sub_tol <= max_sub_tol:
                return {"passed": False, "reason": "invalid_tolerance"}
            verified_targets.append((sub_comp, sub_unit, sub_tol))
            grounded_pairs_m.append((v0, v1))

        if _has_self_contradictory_numeric_direction(claim_text, grounded_pairs_m):
            return {"passed": False, "reason": "directed_relation_reversed"}

        matched_flags = [False] * len(verified_targets)
        for qv, qu, raw_str in extract_structured_quantities(claim_text):
            if _quantity_grounded_in_source(qv, qu, src_qs_m, src_has_pct_metric=src_has_pct_m):
                continue
            hit_idx = -1
            for t_idx, (t_val, t_unit, t_tol) in enumerate(verified_targets):
                if math.isclose(abs(qv), t_val, abs_tol=t_tol):
                    if qu != t_unit:
                        return {"passed": False, "reason": f"derived_unit_mismatch:{qu or 'none'}_expected_{t_unit}"}
                    hit_idx = t_idx
                    break
            if hit_idx < 0:
                return {"passed": False, "reason": f"ungrounded_extra_number:{raw_str}{qu}"}
            matched_flags[hit_idx] = True

        if not all(matched_flags):
            for ev_val, ev_u, _ in _extract_explicit_diff_results(claim_text):
                for t_idx, (t_val, t_unit, t_tol) in enumerate(verified_targets):
                    if not matched_flags[t_idx] and ev_u == t_unit and math.isclose(abs(ev_val), t_val, abs_tol=t_tol):
                        matched_flags[t_idx] = True
                        break

        if not all(matched_flags):
            return {"passed": False, "reason": "derived_value_missing_in_claim"}

        used_sids_m = [
            str(sid)
            for sid in (derivation.get("used_source_ids") or [])
            if isinstance(sid, str) and sid
        ]
        if not used_sids_m:
            used_sids_m = [
                str(src.get("id") or src.get("source_unit_id") or src.get("unit_id") or "")
                for src in sources
                if isinstance(src, Mapping) and (src.get("id") or src.get("source_unit_id") or src.get("unit_id"))
            ]
        return {
            "passed": True,
            "reason": "verified_multi_diff_derived_claim",
            "computed_value": round(verified_targets[0][0], 4),
            "computed_values": [round(t[0], 4) for t in verified_targets],
            "expected_unit": verified_targets[0][1],
            "used_source_ids": list(dict.fromkeys(used_sids_m)),
        }

    if op == "mean_of_diffs":
        raw_pairs = [p for p in (derivation.get("pairs") or []) if isinstance(p, Sequence) and len(p) == 2]
        if len(raw_pairs) < 2 or len(raw_pairs) > 50:
            return {"passed": False, "reason": "invalid_mean_of_diffs_spec"}
        group_context = f"{query} {claim_text}"
        expected_n_md = _extract_expected_group_count(group_context)
        if expected_n_md is not None and len(raw_pairs) != expected_n_md:
            return {"passed": False, "reason": f"incomplete_operand_count:{len(raw_pairs)}_expected_{expected_n_md}"}
        src_row_n_md = _count_distinct_source_group_rows(group_context, sources)
        if expected_n_md is None and _UNIVERSAL_GROUP_CUE_RE.search(group_context) and src_row_n_md >= 2 and len(raw_pairs) < src_row_n_md:
            return {"passed": False, "reason": f"incomplete_operand_count:{len(raw_pairs)}_expected_{src_row_n_md}"}
        all_text_md = "\n".join(
            str(src.get("quote") or src.get("text") or src.get("content") or "")
            for src in sources
            if isinstance(src, Mapping)
        )
        if not all_text_md.strip():
            return {"passed": False, "reason": "empty_source_text"}
        src_qs_md = extract_structured_quantities(all_text_md)
        src_has_pct_md = bool(_EXPLICIT_PCT_METRIC_TAG_RE.search(all_text_md))
        diffs_md: list[float] = []
        score_pairs: list[tuple[float, float]] = []
        pair_units_md: set[str] = set()
        for pair_item in raw_pairs:
            try:
                va = float(pair_item[0]["value"])
                vb = float(pair_item[1]["value"])
            except (KeyError, TypeError, ValueError):
                return {"passed": False, "reason": "invalid_operand_value"}
            ua = canonicalize_unit_strict(pair_item[0].get("unit"))
            ub = canonicalize_unit_strict(pair_item[1].get("unit"))
            if ua != ub:
                return {"passed": False, "reason": f"incompatible_units:{[ua, ub]}"}
            if not _quantity_grounded_in_source(va, ua, src_qs_md, src_has_pct_metric=src_has_pct_md):
                return {"passed": False, "reason": f"operand_value_missing:{va}{ua}"}
            if not _quantity_grounded_in_source(vb, ub, src_qs_md, src_has_pct_metric=src_has_pct_md):
                return {"passed": False, "reason": f"operand_value_missing:{vb}{ub}"}
            score_pairs.append((va, vb))
            diffs_md.append(va - vb)
            pair_units_md.add(ua)
        if not _reviewer_pairs_match(group_context, all_text_md, score_pairs):
            return {"passed": False, "reason": "reviewer_row_mismatch"}
        if len(pair_units_md) > 1:
            return {"passed": False, "reason": f"incompatible_units:{sorted(pair_units_md)}"}
        base_u_md = next(iter(pair_units_md))
        expected_u_md = "pp" if base_u_md == "%" else base_u_md
        computed_md = sum(diffs_md) / len(diffs_md)
        matched_md = False
        for qv, qu, raw_str in extract_structured_quantities(claim_text):
            if math.isclose(qv, computed_md, abs_tol=tolerance) and (not expected_u_md or qu == expected_u_md):
                matched_md = True
                continue
            if not qu and math.isclose(qv, float(len(raw_pairs)), abs_tol=1e-6):
                continue
            if not _quantity_grounded_in_source(qv, qu, src_qs_md, src_has_pct_metric=src_has_pct_md):
                return {"passed": False, "reason": f"ungrounded_extra_number:{raw_str}{qu}"}
        if not matched_md:
            return {"passed": False, "reason": f"derived_value_missing_in_claim:{round(computed_md, 4)}_{expected_u_md}"}
        used_sids_md = [str(s) for s in (derivation.get("used_source_ids") or []) if isinstance(s, str) and s] or _collect_source_ids(sources)
        return {
            "passed": True,
            "reason": "verified_mean_of_diffs_derived_claim",
            "computed_value": round(computed_md, 4),
            "expected_unit": expected_u_md,
            "used_source_ids": list(dict.fromkeys(used_sids_md)),
        }

    if not operands or (len(operands) < 2 and op != "mean"):
        return {"passed": False, "reason": "insufficient_operands"}

    splits = {_normalize_split_name(str(item["split"])) or str(item["split"]).strip().lower()
              for item in operands if item.get("split")}
    if len(splits) > 1 and not allow_cross_split:
        return {"passed": False, "reason": f"split_mismatch:{sorted(splits)}"}

    metrics = {str(item.get("metric") or "").strip().lower() for item in operands if item.get("metric")}
    if len(metrics) > 1:
        return {"passed": False, "reason": f"metric_mismatch:{sorted(metrics)}"}
    claim_splits = dataset_splits(claim_text)
    claim_metrics = _tags(claim_text, _BINDING_METRICS)
    if not allow_cross_split and len(claim_splits) > 1:
        return {"passed": False, "reason": "split_mismatch"}
    if metrics and claim_metrics and not metrics.issubset(claim_metrics):
        return {"passed": False, "reason": "metric_mismatch"}

    by_id: dict[str, Mapping[str, Any]] = {}
    for src in sources:
        if isinstance(src, Mapping):
            for sid in src.get("_bound_evidence_ids", ()):
                by_id[sid] = src
            for k in ("id", "source_unit_id", "unit_id", "source_id"):
                val_id = src.get(k)
                if isinstance(val_id, str) and val_id and val_id not in by_id:
                    by_id[val_id] = src

    all_text = "\n".join(
        str(src.get("quote") or src.get("text") or src.get("content") or "")
        for src in sources
        if isinstance(src, Mapping)
    )
    if not all_text.strip():
        return {"passed": False, "reason": "empty_source_text"}

    used_source_ids: list[str] = []
    operand_vals: list[float] = []
    operand_units: list[str] = []

    for item in operands:
        try:
            val = float(item["value"])
        except (KeyError, TypeError, ValueError):
            return {"passed": False, "reason": "invalid_operand_value"}
        unit = canonicalize_unit_strict(item.get("unit"))
        ent = str(item.get("entity") or "").strip()
        ref_id = str(item.get("evidence_id") or item.get("source_id") or item.get("unit_id") or "").strip()

        target_src = by_id.get(ref_id) if ref_id else None
        if ref_id and target_src is None:
            return {"passed": False, "reason": "unresolved_operand_source"}
        target_text = (
            str(target_src.get("quote") or target_src.get("text") or target_src.get("content") or "")
            if target_src is not None
            else all_text
        )

        requested = _normalize_split_name(str(item.get("split") or ""))
        if claim_splits and requested and requested not in claim_splits:
            return {"passed": False, "reason": "split_mismatch"}
        if not requested and len(claim_splits) == 1:
            requested = next(iter(claim_splits))
        available = dataset_splits(target_text)
        if requested and available and requested not in available:
            return {"passed": False, "reason": "split_mismatch"}
        # Match the complete cell. A value elsewhere in the same source cannot
        # establish that this entity achieved it on the selected split and metric.
        matched = []
        if ent:
            ent_key = normalize_entity_key(ent)
            bound = [b for b in extract_entity_quantity_bindings(target_text) if b["entity_key"] == ent_key]
            if bound:
                wanted_metrics = metrics or claim_metrics
                matched = [
                    b for b in bound if math.isclose(b["value"], val, abs_tol=1e-4)
                    and (not unit or b["unit"] == unit)
                    and (not requested or b["split"] == requested)
                    and (not wanted_metrics or b.get("metric") in wanted_metrics)
                ]
                if not matched:
                    return {"passed": False, "reason": "operand_binding_mismatch"}
                if not allow_cross_split:
                    splits.update(b["split"] for b in matched if b["split"])
                    if len(splits) > 1:
                        return {"passed": False, "reason": "split_mismatch"}
                metrics.update(b["metric"] for b in matched if b.get("metric"))
                if len(metrics) > 1:
                    return {"passed": False, "reason": "metric_mismatch"}
            t_low = target_text.lower()
            if ent.lower() not in t_low and (not ent_key or not re.search(rf"(?<!\w){re.escape(ent_key)}(?!\w)", t_low)):
                ent_toks = {w for w in re.findall(r"[a-zA-Z0-9À-ỹ]+", ent.lower()) if len(w) >= 2}
                t_expanded = expand_bilingual_tokens(target_text, set(re.findall(r"[a-zA-Z0-9À-ỹ]+", t_low)))
                if not ent_toks or not (ent_toks <= t_expanded):
                    return {"passed": False, "reason": f"operand_entity_missing:{ent}"}

        src_quantities = extract_structured_quantities(target_text)
        if not matched and not any(
            math.isclose(qv, val, abs_tol=1e-4) and (qu == unit if unit else True)
            for qv, qu, _ in src_quantities
        ):
            return {"passed": False, "reason": f"operand_value_missing:{val}{unit}"}

        if target_src is not None and isinstance(target_src.get("id"), str):
            used_source_ids.append(target_src["id"])
        operand_vals.append(val)
        operand_units.append(unit)

    if op in {"mean", "diff_from_mean"}:
        facts, _ = _extract_prior_claim_numeric_facts(prior_claims, sources)
        subtract = op == "diff_from_mean"
        expected = _named_mean_inputs(claim_text, sources, facts, subtract=subtract)
        if expected is None and _MEAN_CUE_RE.search(query):
            expected = _named_mean_inputs(query, sources, facts, subtract=subtract)
        if expected is not None:
            if expected != list(zip(operand_vals, operand_units)):
                return {"passed": False, "reason": "mean_column_mismatch"}
            # A correct result cannot excuse a wrong pair of inputs in the prose.
            prefix = re.split(r"\b(?:is|equals?|là|bằng)\b|=", claim_text, flags=re.I)[0]
            if prefix != claim_text:
                inline = [v for v, _, _ in extract_structured_quantities(_strip_label_bound_spans(prefix))]
                if inline and inline != operand_vals:
                    return {"passed": False, "reason": "mean_column_mismatch"}

    if op in {"diff_pp", "pp_diff"}:
        if any(u != "%" for u in operand_units):
            return {"passed": False, "reason": "diff_pp_requires_percent_operands"}
        computed = operand_vals[0] - operand_vals[1]
        expected_unit = "pp"
    elif op == "rel_change_pct":
        if math.isclose(operand_vals[1], 0.0, abs_tol=1e-12):
            return {"passed": False, "reason": "division_by_zero"}
        computed = ((operand_vals[0] - operand_vals[1]) / abs(operand_vals[1])) * 100.0
        expected_unit = "%"
    elif op in {"sub", "diff"}:
        if len(set(operand_units)) > 1:
            return {"passed": False, "reason": f"incompatible_units:{operand_units}"}
        # Subtracting two percentage values without relative-change framing must use percentage points ('pp'), not '%'
        if operand_units[0] == "%" and not derivation.get("expected_unit"):
            expected_unit = "pp"
        else:
            expected_unit = canonicalize_unit_strict(derivation.get("expected_unit") or derivation.get("unit")) or operand_units[0]
        computed = operand_vals[0] - operand_vals[1]
    elif op in {"add", "sum"}:
        if len(set(operand_units)) > 1:
            return {"passed": False, "reason": f"incompatible_units:{operand_units}"}
        computed = sum(operand_vals)
        expected_unit = canonicalize_unit_strict(derivation.get("expected_unit") or derivation.get("unit")) or operand_units[0]
    elif op == "ratio":
        if math.isclose(operand_vals[1], 0.0, abs_tol=1e-12):
            return {"passed": False, "reason": "division_by_zero"}
        computed = operand_vals[0] / operand_vals[1]
        expected_unit = canonicalize_unit_strict(derivation.get("expected_unit") or derivation.get("unit"))
    elif op == "mean":
        expected_n_mean = _extract_expected_group_count(query) or _extract_expected_group_count(claim_text)
        if expected_n_mean is not None and len(operand_vals) != expected_n_mean:
            return {"passed": False, "reason": f"incomplete_operand_count:{len(operand_vals)}_expected_{expected_n_mean}"}
        computed = sum(operand_vals) / len(operand_vals)
        expected_unit = canonicalize_unit_strict(derivation.get("expected_unit") or derivation.get("unit")) or (operand_units[0] if operand_units else "")
    elif op == "diff_from_mean":
        if len(operand_vals) < 3:
            return {"passed": False, "reason": "insufficient_operands"}
        if len(set(operand_units)) > 1:
            return {"passed": False, "reason": f"incompatible_units:{operand_units}"}
        mean_tail = sum(operand_vals[1:]) / len(operand_vals[1:])
        computed = operand_vals[0] - mean_tail
        if operand_units[0] == "%" and not derivation.get("expected_unit"):
            expected_unit = "pp"
        else:
            expected_unit = canonicalize_unit_strict(derivation.get("expected_unit") or derivation.get("unit")) or operand_units[0]
    elif op in {"mul_add", "mul_sub"}:
        if len(operand_vals) != 3:
            return {"passed": False, "reason": "insufficient_operands"}
        if len(set(operand_units)) > 1:
            return {"passed": False, "reason": f"incompatible_units:{operand_units}"}
        parsed_ord = _parse_ordered_mul_expr(claim_text)
        if parsed_ord is not None:
            p_op, p_ops = parsed_ord
            if (
                p_op != op
                or len(p_ops) != 3
                or not math.isclose(p_ops[2][0], operand_vals[2], abs_tol=1e-4)
                or not (
                    (math.isclose(p_ops[0][0], operand_vals[0], abs_tol=1e-4) and math.isclose(p_ops[1][0], operand_vals[1], abs_tol=1e-4))
                    or (math.isclose(p_ops[0][0], operand_vals[1], abs_tol=1e-4) and math.isclose(p_ops[1][0], operand_vals[0], abs_tol=1e-4))
                )
            ):
                return {"passed": False, "reason": "operand_order_mismatch"}
        role_values = [v for v, _ in parsed_ord[1]] if parsed_ord else operand_vals
        role_error = _dimension_role_error(f"{claim_text} {query}", all_text, role_values)
        if role_error:
            return {"passed": False, "reason": role_error}
        computed = (operand_vals[0] * operand_vals[1]) + (operand_vals[2] if op == "mul_add" else -operand_vals[2])
        expected_unit = canonicalize_unit_strict(derivation.get("expected_unit") or derivation.get("unit")) or operand_units[0]
    elif op == "mul":
        if len(set(operand_units)) > 1:
            return {"passed": False, "reason": f"incompatible_units:{operand_units}"}
        computed = math.prod(operand_vals)
        expected_unit = canonicalize_unit_strict(derivation.get("expected_unit") or derivation.get("unit")) or operand_units[0]
    else:
        return {"passed": False, "reason": f"unsupported_op:{op}"}

    explicit_res = derivation.get("result") if derivation.get("result") is not None else derivation.get("expected_value")
    if explicit_res is not None:
        try:
            if not math.isclose(computed, float(explicit_res), abs_tol=tolerance):
                return {"passed": False, "reason": f"derivation_result_mismatch:{computed}!={explicit_res}"}
        except (TypeError, ValueError):
            return {"passed": False, "reason": "invalid_expected_value"}

    claim_quantities = extract_structured_quantities(claim_text)
    matched_derived = False
    allowed_source_quantities = extract_structured_quantities(all_text)
    # Bare numbers can inherit a percent unit from a verified table header.
    allowed_source_quantities.extend((v, u, str(v)) for v, u in zip(operand_vals, operand_units))

    symmetric_diff_claim = op == "diff_from_mean" and bool(
        re.search(r"\b(?:difference\s+between|chênh\s+lệch\s+giữa|hiệu\s+giữa)\b", claim_text, re.I)
    )
    expected_cmp = abs(computed) if computed < 0 and (_LESS_REL_RE.search(claim_text) or symmetric_diff_claim) else computed
    for qv, qu, raw_str in claim_quantities:
        q_cands = [qv]
        if re.match(r"^[1-9]\d{0,2}\.\d{3}$", raw_str):
            q_cands.append(float(raw_str.replace(".", "")))
        if any(math.isclose(qc, expected_cmp, abs_tol=tolerance) for qc in q_cands) and (
            not matched_derived or not expected_unit or qu == expected_unit
        ):
            if expected_unit and qu != expected_unit:
                return {"passed": False, "reason": f"derived_unit_mismatch:{qu or 'none'}_expected_{expected_unit}"}
            matched_derived = True
            continue
        if op == "mean" and not qu and math.isclose(qv, float(len(operand_vals)), abs_tol=1e-6):
            continue
        # Any OTHER number appearing in the claim must exist directly in the cited sources (no extra fabricated numbers!)
        if not any(
            math.isclose(qv, sv, abs_tol=1e-4) and (qu == su if qu else su != "%")
            for sv, su, _ in allowed_source_quantities
        ):
            return {"passed": False, "reason": f"ungrounded_extra_number:{raw_str}{qu}"}

    if not matched_derived:
        return {"passed": False, "reason": f"derived_value_missing_in_claim:{round(computed, 4)}_{expected_unit}"}

    # Check comparative direction (e.g. "B cao hơn A 11 điểm phần trăm" vs swapped "A cao hơn B 11 điểm phần trăm")
    if op in {"diff_pp", "pp_diff", "sub", "diff", "rel_change_pct"} and len(operands) >= 2:
        ent0 = normalize_entity_key(str(operands[0].get("entity") or ""))
        ent1 = normalize_entity_key(str(operands[1].get("entity") or ""))
        claim_pairs = extract_directed_entity_pairs(claim_text)
        if claim_pairs and (not ent0 or not ent1 or math.isclose(operand_vals[0], operand_vals[1], abs_tol=1e-9)):
            return {"passed": False, "reason": "unresolved_directed_relation"}
        if ent0 and ent1 and not math.isclose(operand_vals[0], operand_vals[1], abs_tol=1e-9):
            true_hi, true_lo = (ent0, ent1) if operand_vals[0] > operand_vals[1] else (ent1, ent0)
            if (true_lo, true_hi) in claim_pairs:
                return {"passed": False, "reason": f"directed_relation_reversed:{true_lo}>{true_hi}"}
            if claim_pairs and any(pair != (true_hi, true_lo) for pair in claim_pairs):
                return {"passed": False, "reason": "directed_entity_mismatch"}
            shown_pair = re.search(r"(\d+(?:[.,]\d+)?)\s*%\s*(?:vs\.?|so với)\s*(\d+(?:[.,]\d+)?)\s*%", claim_text, re.I)
            if claim_pairs and shown_pair and op in {"diff_pp", "pp_diff", "rel_change_pct"}:
                expected = sorted(operand_vals[:2], reverse=not bool(_LESS_REL_RE.search(claim_text)))
                if not all(math.isclose(float(s.replace(",", ".")), v, abs_tol=1e-4)
                           for s, v in zip(shown_pair.groups(), expected)):
                    return {"passed": False, "reason": "displayed_operand_mismatch"}
            if has_clause_negation(claim_text):
                return {"passed": False, "reason": "polarity_mismatch_on_derived_claim"}

    return {
        "passed": True,
        "reason": "verified_derived_claim",
        "computed_value": round(computed, 4),
        "expected_unit": expected_unit,
        "used_source_ids": list(dict.fromkeys(used_source_ids)),
    }


# =====================================================================
# 5. M2b Diagram Node–Edge Directed Path & Branch Condition Verifier
# =====================================================================

_DIRECT_EDGE_CLAIM_CUES = re.compile(
    r"\b(?:đi\s+thẳng\s+(?:vào|tới|sang)|nối\s+trực\s+tiếp\s+(?:vào|tới|với)|chuyển\s+trực\s+tiếp\s+sang|"
    r"đầu\s+ra\s+của\s+.+?\s+(?:đi\s+vào|nối\s+vào|đi\s+tới|chuyển\s+sang)|"
    r"connects?\s+directly\s+to|feeds?\s+directly\s+into|routes?\s+directly\s+to|"
    r"output\s+of\s+.+?\s+(?:goes|feeds|connects|routes)\s+(?:directly\s+)?(?:to|into))\b",
    re.IGNORECASE,
)

_FLOW_FORWARD_CUES = re.compile(
    r"(?:-->|->|→|⟶|⇒|"
    r"\b(?:đi\s+(?:thẳng\s+)?(?:vào|tới|sang)|nối\s+(?:trực\s+tiếp\s+)?(?:vào|tới|với)|chuyển\s+(?:trực\s+tiếp\s+)?(?:sang|tới|về)|dẫn\s+(?:thẳng\s+)?(?:tới|đến)|"
    r"feeds?\s+(?:directly\s+)?into|connects?\s+(?:directly\s+)?to|routes?\s+(?:directly\s+)?to|goes\s+(?:directly\s+)?to|leads?\s+(?:directly\s+)?to|precedes?)\b)",
    re.IGNORECASE,
)

_FLOW_REVERSE_CUES = re.compile(
    r"\b(?:theo\s+sau|diễn\s+ra\s+sau|nhận\s+đầu\s+vào\s+từ|follows?|receives?\s+input\s+from|comes?\s+after)\b",
    re.IGNORECASE,
)

_BRANCH_COND_SYNONYMS: dict[str, set[str]] = {
    "yes": {"yes", "true", "đúng", "dung", "hợp lệ", "valid", "pass", "ok", "accept"},
    "no": {"no", "false", "sai", "không", "khong", "không hợp lệ", "invalid", "fail", "reject"},
}


def _canonical_branch_cond(raw: str) -> str:
    s = (raw or "").strip().lower()
    if not s:
        return ""
    for canon, group in _BRANCH_COND_SYNONYMS.items():
        if s in group:
            return canon
    return s


def check_diagram_graph_consistency(
    claim_text: str,
    units: Sequence[Mapping[str, Any]],
) -> tuple[bool, str, str, Optional[dict[str, Any]]]:
    """
    Deterministically verifies directed diagram flow & conditional branch claims against
    extracted `diagram_metadata` (`nodes`, `edges`, `adjacency`) on `SourceUnit`s:
      - Returns `(passed, status, reason, matched_unit)`:
        * `(True, 'SUPPORT', 'verified_diagram_...', unit)` when claim's directed edge/path & branch condition match the diagram graph!
        * `(False, 'CONTRADICT', 'diagram_flow_reversed:...', None)` when claim reverses a directed flow (`B -> A` vs `A -> B`).
        * `(False, 'CONTRADICT', 'diagram_direct_edge_absent:...', None)` when claim asserts a direct edge (`A -> C`) that skips intermediate nodes (`A -> B -> C`) or does not exist.
        * `(False, 'CONTRADICT', 'diagram_branch_condition_mismatch:...', None)` when claim swaps branch conditions (`Yes` vs `No` / `Đúng` vs `Sai`).
        * `(True, 'NOT_APPLICABLE', 'no_diagram_claim', None)` when no diagram units or flow cues apply.
    """
    if not claim_text or not units or has_clause_negation(claim_text):
        return True, "NOT_APPLICABLE", "no_diagram_claim", None

    diagram_units: list[tuple[Mapping[str, Any], dict[str, Any]]] = []
    for u in units:
        if not isinstance(u, Mapping):
            continue
        dmeta = u.get("diagram_metadata") or ((u.get("metadata") or {}).get("diagram_metadata") if isinstance(u.get("metadata"), Mapping) else None)
        if isinstance(dmeta, dict) and dmeta.get("nodes") and dmeta.get("edges"):
            diagram_units.append((u, dmeta))

    if not diagram_units:
        return True, "NOT_APPLICABLE", "no_diagram_units", None

    has_fwd = bool(_FLOW_FORWARD_CUES.search(claim_text))
    has_rev = bool(_FLOW_REVERSE_CUES.search(claim_text))
    if not (has_fwd or has_rev):
        return True, "NOT_APPLICABLE", "no_flow_relation_cue", None

    requires_direct = bool(_DIRECT_EDGE_CLAIM_CUES.search(claim_text)) or any(sym in claim_text for sym in ("->", "-->", "→", "⟶", "⇒"))
    c_low = unicodedata.normalize("NFC", claim_text).lower()

    # Check if claim specifies an explicit branch condition (`khi Đúng`, `nếu Sai`, `if Yes`, `when No`, `[Yes]`)
    claimed_cond = ""
    m_cond = re.search(
        r"(?:\b(?:khi|nếu|nhánh|trường\s+hợp|if|when|on|branch)\s+['\"`\[]?(yes|no|true|false|đúng|sai|pass|fail|valid|invalid|timeout)['\"`\]]?|"
        r"\[(yes|no|true|false|đúng|sai|pass|fail|valid|invalid|timeout)\])",
        c_low,
        re.IGNORECASE,
    )
    if m_cond:
        claimed_cond = _canonical_branch_cond(m_cond.group(1) or m_cond.group(2) or "")

    for unit_obj, dmeta in diagram_units:
        nodes = list(dmeta.get("nodes") or [])
        edges = list(dmeta.get("edges") or [])
        # Find all diagram nodes mentioned in `claim_text`, ordered by their earliest appearance in `claim_text`
        mentioned: list[tuple[int, dict[str, Any]]] = []
        for n in nodes:
            lbl = str(n.get("label") or "").strip()
            if not lbl:
                continue
            pos = c_low.find(lbl.lower())
            if pos >= 0:
                # Avoid matching a short node label that is merely a substring of a longer matched node label
                mentioned.append((pos, n))
        # Filter substring overlaps (keep longer label when spans overlap)
        filtered_mentions: list[tuple[int, dict[str, Any]]] = []
        for pos, n in sorted(mentioned, key=lambda it: (it[0], -len(str(it[1].get("label") or "")))):
            lbl_len = len(str(n.get("label") or ""))
            if any(p0 <= pos < p0 + len(str(n0.get("label") or "")) for p0, n0 in filtered_mentions):
                continue
            filtered_mentions.append((pos, n))

        if len(filtered_mentions) < 2:
            continue

        # Determine claimed `(src_node, dst_node)` pairs in order
        ordered_nodes = [n for _, n in sorted(filtered_mentions, key=lambda it: it[0])]
        if has_rev and not has_fwd:
            # "Y follows X" / "Y diễn ra sau X" -> X -> Y
            claimed_pairs = [(ordered_nodes[i + 1], ordered_nodes[i]) for i in range(len(ordered_nodes) - 1)]
        else:
            claimed_pairs = [(ordered_nodes[i], ordered_nodes[i + 1]) for i in range(len(ordered_nodes) - 1)]

        # Build graph lookup structures
        direct_edges: dict[tuple[str, str], list[str]] = {}
        adj_ids: dict[str, set[str]] = {}
        for e in edges:
            u_id, v_id = str(e.get("source") or ""), str(e.get("target") or "")
            cond_c = _canonical_branch_cond(str(e.get("condition") or ""))
            direct_edges.setdefault((u_id, v_id), []).append(cond_c)
            adj_ids.setdefault(u_id, set()).add(v_id)

        def _has_path(start_id: str, goal_id: str) -> bool:
            visited: set[str] = set()
            stack = list(adj_ids.get(start_id, ()))
            while stack:
                cur = stack.pop()
                if cur == goal_id:
                    return True
                if cur not in visited:
                    visited.add(cur)
                    stack.extend(adj_ids.get(cur, ()))
            return False

        all_pairs_ok = True
        for u_node, v_node in claimed_pairs:
            uid, vid = str(u_node["id"]), str(v_node["id"])
            ulbl, vlbl = str(u_node["label"]), str(v_node["label"])
            has_direct = (uid, vid) in direct_edges
            has_reachable = _has_path(uid, vid)
            has_reverse = _has_path(vid, uid)

            if has_direct:
                if claimed_cond:
                    edge_conds = [c for c in direct_edges[(uid, vid)] if c]
                    # Check if another outgoing edge from `uid` actually owns `claimed_cond`
                    other_with_cond = [
                        e for e in edges
                        if str(e.get("source")) == uid
                        and str(e.get("target")) != vid
                        and _canonical_branch_cond(str(e.get("condition") or "")) == claimed_cond
                    ]
                    if (edge_conds and claimed_cond not in edge_conds) or (not edge_conds and other_with_cond):
                        return (
                            False,
                            "CONTRADICT",
                            f"diagram_branch_condition_mismatch:{ulbl}->[{claimed_cond}]->{vlbl}",
                            dict(unit_obj),
                        )
                continue

            if requires_direct:
                if (vid, uid) in direct_edges or (has_reverse and not has_reachable):
                    return False, "CONTRADICT", f"diagram_flow_reversed:{ulbl}->{vlbl}", dict(unit_obj)
                return False, "CONTRADICT", f"diagram_direct_edge_absent:{ulbl}->{vlbl}", dict(unit_obj)

            if has_reachable:
                continue

            if has_reverse:
                return False, "CONTRADICT", f"diagram_flow_reversed:{ulbl}->{vlbl}", dict(unit_obj)
            return False, "CONTRADICT", f"diagram_path_absent:{ulbl}->{vlbl}", dict(unit_obj)

        if all_pairs_ok:
            return True, "SUPPORT", "verified_diagram_graph", dict(unit_obj)

    return True, "NOT_APPLICABLE", "diagram_nodes_not_matched", None


# =====================================================================
# 6. Structured Cross-Document Metric Conflict Detection
# =====================================================================

_CROSS_DOC_METRIC_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("latency_p99", re.compile(r"\bp99(?:\s+latency)?\b", re.IGNORECASE)),
    ("latency_p95", re.compile(r"\bp95(?:\s+latency)?\b", re.IGNORECASE)),
    ("latency_p50", re.compile(r"\b(?:p50|median\s+latency)\b", re.IGNORECASE)),
    ("latency", re.compile(r"\b(?:latency|response\s+time|inference\s+time|runtime|độ\s+trễ)\b", re.IGNORECASE)),
    ("accuracy", re.compile(r"\b(?:accuracy|acc\.?|độ\s+chính\s+xác)\b", re.IGNORECASE)),
    ("precision", re.compile(r"\b(?:precision|độ\s+chính\s+xác\s+dương)\b", re.IGNORECASE)),
    ("recall", re.compile(r"\b(?:recall|recall@\d+|độ\s+phủ)\b", re.IGNORECASE)),
    ("f1", re.compile(r"\b(?:f1(?:[- ]?score)?|macro[- ]?f1|micro[- ]?f1)\b", re.IGNORECASE)),
    ("wer", re.compile(r"\b(?:wer|word\s+error\s+rate|cer)\b", re.IGNORECASE)),
    ("bleu", re.compile(r"\b(?:bleu(?:-\d+)?)\b", re.IGNORECASE)),
    ("rouge", re.compile(r"\b(?:rouge(?:-[12l])?)\b", re.IGNORECASE)),
    ("ndcg", re.compile(r"\b(?:ndcg(?:@\d+)?|mrr(?:@\d+)?)\b", re.IGNORECASE)),
    ("vram", re.compile(r"\b(?:vram|gpu\s+memory|memory|ram|bộ\s+nhớ)\b", re.IGNORECASE)),
    ("throughput", re.compile(r"\b(?:throughput|qps|tps|tokens?/s|tok/s|thông\s+lượng)\b", re.IGNORECASE)),
    ("error_rate", re.compile(r"\b(?:error\s+rate|mse|rmse|mae|loss|perplexity|tỷ\s+lệ\s+lỗi)\b", re.IGNORECASE)),
    ("yield", re.compile(r"\b(?:yield|năng\s+suất)\b", re.IGNORECASE)),
    ("energy", re.compile(r"\b(?:energy|power|co2|carbon|điện\s+năng)\b", re.IGNORECASE)),
)

_CROSS_DOC_UNIT_MAP: dict[str, str] = {
    "%": "%",
    "percent": "%",
    "percentage": "%",
    "pp": "pp",
    "ms": "ms",
    "msec": "ms",
    "millisecond": "ms",
    "milliseconds": "ms",
    "s": "s",
    "sec": "s",
    "second": "s",
    "seconds": "s",
    "us": "us",
    "µs": "us",
    "ns": "ns",
    "kb": "kb",
    "mb": "mb",
    "gb": "gb",
    "tb": "tb",
    "qps": "qps",
    "tps": "qps",
    "tok/s": "tok/s",
    "tokens/s": "tok/s",
    "hz": "hz",
    "mhz": "mhz",
    "ghz": "ghz",
    "w": "w",
    "mw": "mw",
    "kw": "kw",
    "kwh": "kwh",
    "kg": "kg",
    "g": "g",
    "mg": "mg",
    "mg/l": "mg/l",
    "tons/ha": "tons/ha",
    "x": "x",
    "times": "x",
}

_CROSS_DOC_MEASUREMENT_RE = re.compile(
    r"(?<![A-Za-z0-9_])"
    r"(-?\d+(?:[.,]\d+)?)"
    r"\s*"
    r"(%|percent|percentage|pp|ms|msec|milliseconds?|sec|seconds?|us|µs|ns|"
    r"kb|mb|gb|tb|qps|tps|tokens?/s|tok/s|mhz|ghz|hz|kwh|kw|mw|w|mg/l|mg|kg|tons/ha|times|x(?=\b)|s(?=\b))?",
    re.IGNORECASE,
)

_CROSS_DOC_CONDITION_GROUPS: tuple[dict[str, re.Pattern[str]], ...] = (
    {
        "train": re.compile(r"\b(?:train(?:ing)?\s+(?:set|split)|tập\s+huấn\s+luyện)\b", re.IGNORECASE),
        "validation": re.compile(r"\b(?:val(?:idation)?\s+(?:set|split)|dev\s+(?:set|split)|tập\s+validation)\b", re.IGNORECASE),
        "test": re.compile(r"\b(?:test\s+(?:set|splits?)|tập\s+(?:test|kiểm\s+tra))\b", re.IGNORECASE),
    },
    {
        "clean": re.compile(r"\b(?:clean\s+(?:recordings?|audio|data|set|split))\b", re.IGNORECASE),
        "noisy": re.compile(r"\b(?:noisy\s+(?:recordings?|audio|data|set|split))\b", re.IGNORECASE),
    },
    {
        "zero_shot": re.compile(r"\bzero[- ]shot\b", re.IGNORECASE),
        "few_shot": re.compile(r"\bfew[- ]shot\b", re.IGNORECASE),
        "fine_tuned": re.compile(r"\bfine[- ]?tuned\b", re.IGNORECASE),
    },
    {
        "int4": re.compile(r"\b(?:4[- ]?bit|int4|nf4)\b", re.IGNORECASE),
        "int8": re.compile(r"\b(?:8[- ]?bit|int8)\b", re.IGNORECASE),
        "fp16": re.compile(r"\b(?:fp16|bf16|16[- ]?bit)\b", re.IGNORECASE),
        "fp32": re.compile(r"\b(?:fp32|32[- ]?bit)\b", re.IGNORECASE),
    },
)

_CROSS_DOC_REF_PREFIX_RE = re.compile(
    r"(?:table|tab\.?|bảng|figure|fig\.?|hình|page|trang|section|mục|study|paper|version|v)\s*$",
    re.IGNORECASE,
)

_CROSS_DOC_GENERIC_TOKENS = frozenset(
    {
        "the", "and", "for", "with", "from", "that", "this", "these", "those", "into", "over", "under",
        "our", "their", "its", "all", "across", "during", "using", "based", "standard", "controlled",
        "independent", "evaluation", "replication", "experiment", "experiments", "benchmark", "study",
        "paper", "report", "reports", "reported", "achieved", "achieves", "reached", "reaches",
        "consumed", "consumes", "measured", "measures", "shows", "showed", "recorded", "observed",
        "result", "results", "value", "values", "score", "scores", "rate", "splits", "split", "set",
        "system", "model", "method", "engine", "encoder", "dataset", "prompting", "recordings",
        "accuracy", "precision", "recall", "latency", "throughput", "memory", "vram", "bleu",
        "rouge", "wer", "cer", "f1", "p99", "p95", "p50", "qps", "tps", "error", "loss", "yield",
        "energy", "power", "carbon", "co2", "test", "train", "validation", "dev", "clean", "noisy",
        "alpha", "beta", "study_alpha", "study_beta", "doc", "document", "trong", "của", "cho",
        "với", "đạt", "được", "các", "những", "trên", "tại", "khi", "sau", "trước", "bằng",
    }
)


def _extract_claim_metric_records(doc_id: str, text: str) -> list[dict[str, Any]]:
    raw = str(text or "").strip()
    if not raw:
        return []
    # Strip citation markers [1] and identify measurement conditions
    cleaned = re.sub(r"\[\d+(?:\s*,\s*\d+)*\]", " ", raw)
    conditions: dict[int, set[str]] = {}
    for g_idx, group in enumerate(_CROSS_DOC_CONDITION_GROUPS):
        matched = {tag for tag, pat in group.items() if pat.search(cleaned)}
        if matched:
            conditions[g_idx] = matched

    # Identify entity/subject tokens (prioritize proper nouns, hyphenated identifiers, and non-generic tokens)
    raw_tokens = re.findall(r"[A-Za-zÀ-ỹ][A-Za-zÀ-ỹ0-9_-]{2,}", cleaned)
    doc_stem_tokens = {
        tok.lower()
        for tok in re.findall(r"[A-Za-zÀ-ỹ0-9]+", str(doc_id or ""))
        if len(tok) >= 3
    }
    entity_tokens = {
        tok.lower()
        for tok in raw_tokens
        if tok.lower() not in _CROSS_DOC_GENERIC_TOKENS
        and tok.lower() not in doc_stem_tokens
    }

    records: list[dict[str, Any]] = []
    for m in _CROSS_DOC_MEASUREMENT_RE.finditer(cleaned):
        num_str = m.group(1).replace(",", ".")
        try:
            val = float(num_str)
        except ValueError:
            continue
        raw_unit = (m.group(2) or "").strip().lower()
        norm_unit = _CROSS_DOC_UNIT_MAP.get(raw_unit, raw_unit)

        # Skip section/table/page/figure numbers and calendar years
        prefix = cleaned[max(0, m.start() - 18) : m.start()]
        if _CROSS_DOC_REF_PREFIX_RE.search(prefix):
            continue
        if not norm_unit and 1900.0 <= val <= 2099.0 and float(int(val)) == val:
            continue

        # Infer metric family from local window first, then full claim sentence
        win_start = max(0, m.start() - 48)
        win_end = min(len(cleaned), m.end() + 48)
        local_window = cleaned[win_start:win_end]

        metric_family = ""
        for fam, pat in _CROSS_DOC_METRIC_PATTERNS:
            if pat.search(local_window):
                metric_family = fam
                break
        if not metric_family:
            for fam, pat in _CROSS_DOC_METRIC_PATTERNS:
                if pat.search(cleaned):
                    metric_family = fam
                    break
        # Fallback metric inference purely from unambiguous physical units
        if not metric_family:
            if norm_unit in {"ms", "us", "ns", "s"}:
                metric_family = "latency"
            elif norm_unit in {"gb", "mb", "kb", "tb"}:
                metric_family = "vram"
            elif norm_unit in {"qps", "tok/s"}:
                metric_family = "throughput"
            elif norm_unit in {"kwh", "kw", "mw", "w"}:
                metric_family = "energy"
        if not metric_family:
            continue

        records.append(
            {
                "doc_id": doc_id,
                "value": val,
                "unit": norm_unit,
                "metric_family": metric_family,
                "entities": entity_tokens,
                "conditions": conditions,
                "text": raw,
            }
        )
    return records


def detect_cross_document_metric_conflicts(
    doc_claims: Sequence[tuple[str, str]],
) -> list[dict[str, Any]]:
    """
    Detects genuine numeric discrepancies across distinct documents ONLY when two documents
    report differing numeric values for the SAME entity/subject, SAME metric family,
    SAME unit, and COMPATIBLE measurement condition/split.

    Prevents false positives such as comparing `92.4% accuracy` vs `14.6 ms latency`,
    `p50` vs `p99`, different entities (`Model Alpha` vs `Model Beta`), or different splits
    (`validation` vs `test`).
    """
    all_records: list[dict[str, Any]] = []
    for doc_id, text in doc_claims:
        if doc_id and text:
            all_records.extend(_extract_claim_metric_records(str(doc_id), str(text)))

    conflicts: list[dict[str, Any]] = []
    seen_pairs: set[tuple[str, str, str, str]] = set()

    for i in range(len(all_records)):
        r1 = all_records[i]
        for j in range(i + 1, len(all_records)):
            r2 = all_records[j]
            if r1["doc_id"] == r2["doc_id"]:
                continue
            if r1["metric_family"] != r2["metric_family"]:
                continue
            if r1["unit"] != r2["unit"]:
                continue
            if math.isclose(r1["value"], r2["value"], rel_tol=1e-3, abs_tol=1e-4):
                continue

            # Reject if measurement conditions/splits explicitly disagree (e.g. validation vs test, clean vs noisy)
            cond_mismatch = False
            for g_idx, tags1 in r1["conditions"].items():
                tags2 = r2["conditions"].get(g_idx)
                if tags2 and not (tags1 & tags2):
                    cond_mismatch = True
                    break
            if cond_mismatch:
                continue

            # Require shared subject/entity tokens when both claims name concrete entities
            shared_entities = r1["entities"] & r2["entities"]
            if (r1["entities"] or r2["entities"]) and not shared_entities:
                continue

            pair_key = (
                min(r1["doc_id"], r2["doc_id"]),
                max(r1["doc_id"], r2["doc_id"]),
                r1["metric_family"],
                r1["unit"],
            )
            if pair_key in seen_pairs:
                continue
            seen_pairs.add(pair_key)
            conflicts.append(
                {
                    "doc_a": r1["doc_id"],
                    "doc_b": r2["doc_id"],
                    "metric_family": r1["metric_family"],
                    "unit": r1["unit"],
                    "value_a": r1["value"],
                    "value_b": r2["value"],
                    "shared_entities": sorted(shared_entities),
                }
            )
    return conflicts
