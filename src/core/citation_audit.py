"""Check report citations and post-Writer prose against audited source units and verified claims."""

import math
from copy import deepcopy
import re
import unicodedata
from collections import Counter, defaultdict
from collections.abc import Mapping
from typing import Any, Callable, Iterator

from core.claim_semantics import (
    _EXPLICIT_PCT_METRIC_TAG_RE,
    check_math_and_domain_consistency,
    check_sentence_entailment_guards,
    expand_unicode_scripts_preserving_role,
    extract_structured_quantities,
    infer_and_bind_derived_claim,
    normalize_math_preserving_structure,
    normalize_pdf_symbol_font_text,
    strip_refuted_contrastive_clause,
    verify_derived_claim,
)
from core.retrieval_scope import RetrievalScope
from core.schemas import (
    VerificationStatus,
    collect_extraction_caveats,
    is_pre_research_control_status,
    legacy_confidence_from_status,
    resolve_verification_status,
)
from core.state import AgentState, compute_context_hash


def citation_location(item: dict[str, Any]) -> tuple[str, int] | None:
    doc_id = item.get("doc_id") or item.get("document_id")
    page = item.get("page_no") if "page_no" in item else item.get("page")
    if not isinstance(doc_id, str) or not doc_id.strip():
        return None
    if doc_id.strip().lower() in {"doc", "unknown"}:
        return None
    if isinstance(page, str) and page.isdecimal():
        page = int(page)
    if type(page) is not int or page < 1:
        return None
    return doc_id.strip(), page


def evidence_quote(item: dict[str, Any]) -> str:
    quote = item.get("quote") or item.get("text")
    return quote if isinstance(quote, str) else ""


def claim_text(item: Mapping[str, Any]) -> str:
    text = item.get("claim_text") or item.get("claim") or item.get("text")
    return text if isinstance(text, str) else ""


def has_ambiguous_claim_identity(item: Mapping[str, Any]) -> bool:
    """Return True when a claim record specifies both `claim_id` and `id` with different non-empty values."""
    raw_cid = item.get("claim_id")
    raw_id = item.get("id")
    s_cid = raw_cid.strip() if isinstance(raw_cid, str) else ""
    s_id = raw_id.strip() if isinstance(raw_id, str) else ""
    return bool(s_cid and s_id and s_cid != s_id)


def published_claim_id(item: Mapping[str, Any], position: int) -> str:
    raw_cid = item.get("claim_id")
    raw_id = item.get("id")
    s_cid = raw_cid.strip() if isinstance(raw_cid, str) else ""
    s_id = raw_id.strip() if isinstance(raw_id, str) else ""
    claim_id = s_cid or s_id
    return claim_id if claim_id else f"claim_{position}"


def _normalized(text: str) -> str:
    return " ".join(unicodedata.normalize("NFC", text).split())


def _conflicting_claim_text(item: Mapping[str, Any], normalized_text: str) -> bool:
    """All populated aliases must describe the same claim before it can be published or saved."""
    return any(
        not isinstance(value, str) or _normalized(value) != normalized_text
        for key in ("claim_text", "claim", "text")
        if (value := item.get(key))
    )


def _math_normalized(text: str) -> str:
    """Normalizes PDF ligatures and Unicode math symbols while keeping ^ (superscript) vs _ (subscript) distinct."""
    return normalize_math_preserving_structure(text)


def _contains(text: str, excerpt: str) -> bool:
    if not excerpt:
        return False
    if excerpt in text:
        start = r"(?<!\w)" if excerpt[0].isalnum() else ""
        end = r"(?!\w)" if excerpt[-1].isalnum() else ""
        if re.search(start + re.escape(excerpt) + end, text):
            return True
    m_text = _math_normalized(text)
    m_excerpt = _math_normalized(excerpt)
    if not m_excerpt or m_excerpt not in m_text:
        return False
    start = r"(?<!\w)" if m_excerpt[0].isalnum() else ""
    end = r"(?!\w)" if m_excerpt[-1].isalnum() else ""
    return bool(re.search(start + re.escape(m_excerpt) + end, m_text))


_NUMBER = re.compile(
    r"(?<!\w)[−+-]?(?:\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d{1,3}(?:\.\d{3})+,\d+|\d{1,3}(?:\.\d{3}){2,}|\d+(?:[.,/\-]\d+)*)"
    r"(?:\s*%|(?=\s|[^\w.,/\-]|[.,/\-](?!\d)|$))"
)
_ATTACHED_UNIT_NUM_RE = re.compile(
    r"(?<!\w)([−+-]?(?:\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d{1,3}(?:\.\d{3})+,\d+|\d{1,3}(?:\.\d{3}){2,}|\d+(?:[.,]\d+)?))"
    r"(?=(?:M(?:[⊙☉]|(?![A-Za-z]))|B(?![A-Za-z])|K(?![A-Za-z])|"
    r"(?:ms|Hz|kHz|MHz|GHz|GB|MB|KB|TB|Mpc|kpc|pc|km|cm|mm|kg|mg|mL|ml|µm|nm|eV|keV|MeV|GeV|TeV)(?![A-Za-z])))"
)
_ASYM_UNCERTAINTY_RE = re.compile(
    r"(?<!\w)(\d+(?:[.,]\d+)?)\s*(?:"
    r"\^\s*\{\s*\+?\s*(\d+(?:[.,]\d+)?)\s*\}\s*_\s*\{\s*[−-]\s*(\d+(?:[.,]\d+)?)\s*\}|"
    r"_\s*\{\s*[−-]\s*(\d+(?:[.,]\d+)?)\s*\}\s*\^\s*\{\s*\+?\s*(\d+(?:[.,]\d+)?)\s*\}"
    r")"
)
_SCRIPT_LITERAL_RE = re.compile(
    r"(?<=[A-Za-zΑ-Ωα-ω0-9\)\}])([\^_])\s*(?:\{\s*([−–+-]?)\s*(\d+)\s*\}|([−–+-]?)(\d+))"
)
_SCI_E_NOTATION_RE = re.compile(
    r"(?<![A-Za-z0-9_.])([−–+-]?\d+(?:\.\d+)?)[eE]([−–+-]\d{1,3})(?![A-Za-z0-9_])"
    r"|(?<![A-Za-z0-9_.\-])(\d+(?:\.\d+)?)[eE](\d{1,2})(?![A-Za-z0-9_\-])"
)
_LOCATOR = re.compile(
    r"\[\d+\]|\b(?:trang|page|mục|section|hình|figure|fig\.?|table|tab\.?|bảng|"
    r"equation|eq\.?|formula|công\s+thức|phương\s+trình|biểu\s+thức)\s*\(?\d+(?:\.\d+)*\)?(?!\w)"
    r"|\b(?:rouge|bleu|top|pass|hit|recall|precision|ndcg|mrr)[-\s@]*\d+(?:/\d+)*(?:/[a-z]+)?\b"
    r"|\bR\d+(?:/R\d+)*(?:/RL)?\b",
    re.I,
)


def _strip_inline_math_dollars(text: str) -> str:
    out = re.sub(r"\$\$([\s\S]*?)\$\$", r" \1 ", text or "")

    def _unwrap(m: re.Match) -> str:
        inner = m.group(1)
        if re.match(r"^\d+(?:[.,]\d+)?\s+[A-Za-zÀ-ỹ]{2,}", inner) and not re.search(r"[\\^_=<>+\-*/{}()]", inner):
            return m.group(0)
        return f" {inner} "

    return re.sub(r"(?<!\\)\$([^\$\n]+?)\$(?!\d)", _unwrap, out)


def _canonical_num_str(raw: str) -> str:
    s = re.sub(r"\s+", "", raw or "").replace("−", "-")
    pct = s.endswith("%")
    body = s[:-1] if pct else s
    if re.match(r"^[+-]?\d{1,3}(?:,\d{3})+(?:\.\d+)?$", body):
        body = body.replace(",", "")
    elif re.match(r"^[+-]?\d{1,3}(?:\.\d{3})+,\d+$", body):
        body = body.replace(".", "").replace(",", ".")
    elif re.match(r"^[+-]?[1-9]\d{0,2}(?:\.\d{3})+$", body):
        body = body.replace(".", "")
    else:
        body = body.replace(",", ".")
    return f"{body}%" if pct else body


_PDF_SCI_SOURCE_RE = re.compile(
    r"(?<![\d.])(\d+(?:[.,]\d+)?)\s*(?:\\cdot|\\times|[×·⋅*])\s*10"
    r"(?:\s*\^\s*\{?\s*([−–+-]?\d{1,2})\s*\}?|\s*([−–+-]\d{1,2})|(\d{1,2}))(?!\d)",
    re.IGNORECASE,
)
# PDF-flattened bare negative powers of 10 (e.g. `ε = 10−8`, `< 10−9`, `1 −10−8`, `10-4`, `ε = 10-12`)
# while strictly rejecting ISO dates (`2025-10-09`, `2021-10-11`), ranges (`pp. 10–18`, `10-20%`,
# `10-15 epochs`), and spaced arithmetic subtraction (`10 − 8 = 2`).
_PDF_BARE_POW10_UNICODE_MINUS_RE = re.compile(
    r"(?<!\d\d\d\d−)(?<![\d.,/\-])10−([1-9]\d?)(?![\d%]|\.\d)"
)
_PDF_BARE_POW10_ASCII_SINGLE_RE = re.compile(
    r"(?<![\d.,/\-])10-([1-9])(?![\d%/-]|\.\d)"
)
_PDF_BARE_POW10_MATH_CTX_RE = re.compile(
    r"(?<=[=<>≤≥≈~∼∈(\[])\s*10\s*[−–-]([1-9]\d?)(?![\d%/-]|\.\d)"
)


def _canonical_script_token(role: str, sign: str, digits: str) -> str:
    norm_sign = "-" if sign in ("-", "−", "–") else ""
    norm_digits = str(int(digits)) if digits.isdigit() else digits
    return f"{role}{norm_sign}{norm_digits}"


def _expand_sci_e_notation(text: str) -> tuple[str, set[str]]:
    """
    Canonicalizes computer scientific notation (`1e-8`, `1e-08`, `2.5e-4`, `1E+6`) into base-10
    power syntax (`10^{-8}`, `2.5 * 10^{-4}`, `10^{6}`) so e-notation and LaTeX powers of 10
    verify bidirectionally while strictly preserving mantissa, exponent magnitude, and sign.
    Also returns explicit unit-mantissa tokens (`'1'`) observed in source `1e...` forms.
    """
    explicit_unit_mantissas: set[str] = set()

    def _repl(m: re.Match) -> str:
        raw_m = (m.group(1) if m.group(1) is not None else m.group(3)) or ""
        raw_e = (m.group(2) if m.group(2) is not None else m.group(4)) or ""
        norm_m = raw_m.replace("−", "-").replace("–", "-")
        norm_e = raw_e.replace("−", "-").replace("–", "-")
        try:
            exp_int = int(norm_e)
        except ValueError:
            return m.group(0)
        try:
            m_val = float(norm_m)
        except ValueError:
            m_val = None
        if m_val is not None and math.isclose(m_val, 1.0, abs_tol=1e-12) and not norm_m.startswith("-"):
            explicit_unit_mantissas.add("1")
            return f" 10^{{{exp_int}}} "
        if m_val is not None and math.isclose(m_val, -1.0, abs_tol=1e-12) and norm_m.startswith("-"):
            return f" -10^{{{exp_int}}} "
        return f" {norm_m} * 10^{{{exp_int}}} "

    return _SCI_E_NOTATION_RE.sub(_repl, text), explicit_unit_mantissas

# Standard Gregorian calendar month names (universal date notation for EN<->VI translation, e.g. "September 14" <-> "14 tháng 9")
_UNAMBIGUOUS_MONTH_TO_NUM = {
    "january": "1",
    "february": "2",
    "april": "4",
    "june": "6",
    "july": "7",
    "august": "8",
    "september": "9",
    "october": "10",
    "november": "11",
    "december": "12",
}
_DATE_CONTEXT_MONTH_TO_NUM = {
    **_UNAMBIGUOUS_MONTH_TO_NUM,
    "jan": "1",
    "feb": "2",
    "mar": "3",
    "march": "3",
    "apr": "4",
    "may": "5",
    "jun": "6",
    "jul": "7",
    "aug": "8",
    "sep": "9",
    "sept": "9",
    "oct": "10",
    "nov": "11",
    "dec": "12",
}
_UNAMBIGUOUS_MONTH_RE = re.compile(
    r"\b(" + "|".join(_UNAMBIGUOUS_MONTH_TO_NUM.keys()) + r")\b",
    re.IGNORECASE,
)
_DATE_CONTEXT_MONTH_RE = re.compile(
    r"(?:\b(" + "|".join(_DATE_CONTEXT_MONTH_TO_NUM.keys()) + r")\.?\s+(?:\d{1,2}(?:st|nd|rd|th)?|(?:19|20)\d{2})\b"
    r"|\b\d{1,2}(?:st|nd|rd|th)?\s+(" + "|".join(_DATE_CONTEXT_MONTH_TO_NUM.keys()) + r")\.?\b)",
    re.IGNORECASE,
)


def _normalize_math_alphanum(text: str) -> str:
    """Normalizes Unicode Mathematical Alphanumeric Symbols (U+1D400..U+1D7FF, e.g. `𝑁` -> `N`, `𝑑` -> `d`)
    WITHOUT touching superscripts (`²`) or subscripts (`₂`) so `^` vs `_` stays strictly distinct."""
    if not text:
        return ""
    out: list[str] = []
    for ch in text:
        cp = ord(ch)
        if 0x1D400 <= cp <= 0x1D7FF:
            out.append(unicodedata.normalize("NFKC", ch))
        else:
            out.append(ch)
    return "".join(out)


def _missing_numeric_literals(
    claim_lits: set[str],
    quoted_values: set[str],
    claim_text: str = "",
    source_text: str = "",
) -> list[str]:
    """
    Computes missing claim numeric literals against `quoted_values` with strict numeric soundness:
      - Exact string match always passes.
      - Explicit script tokens (`^2`, `_2`) match ONLY exact script tokens (never cross-matching `^` vs `_`),
        with one narrow mathematical exception: big-O `O(n^2)` against prose explicitly stating `quadratic`.
      - Plain decimal/integer tokens honor float equality (`1.0` <-> `1`, `21.0` <-> `21`) while preserving
        exact `%` suffix and exact sign (`-4` never matches `4`, `85%` never matches `85`).
    """
    if not claim_lits:
        return []
    plain_quoted_floats: list[tuple[float, bool]] = []
    for qv in quoted_values:
        if qv.startswith(("^", "_")):
            continue
        q_pct = qv.endswith("%")
        q_body = qv[:-1] if q_pct else qv
        try:
            plain_quoted_floats.append((float(q_body), q_pct))
        except ValueError:
            pass

    src_has_quadratic = bool(re.search(r"\bquadratic\b", source_text or "", re.IGNORECASE))
    claim_has_big_o_sq = bool(re.search(r"\bO\s*\(\s*[A-Za-z]\s*\^\s*\{?\s*2\s*\}?\s*\)", claim_text or ""))

    missing: list[str] = []
    for tok in sorted(claim_lits):
        if tok in quoted_values:
            continue
        if tok.startswith(("^", "_")):
            if tok == "^2" and claim_has_big_o_sq and src_has_quadratic:
                continue
            missing.append(tok)
            continue
        t_pct = tok.endswith("%")
        t_body = tok[:-1] if t_pct else tok
        matched_float = False
        try:
            t_val = float(t_body)
            for q_val, q_pct in plain_quoted_floats:
                if q_pct == t_pct and math.isclose(t_val, q_val, abs_tol=1e-9, rel_tol=0.0):
                    matched_float = True
                    break
        except ValueError:
            pass
        if not matched_float:
            missing.append(tok)
    return missing


def _numeric_literals(text: str, *, for_source: bool = False) -> set[str]:
    """
    Extracts numeric literals, dates, percentages, and explicit superscript (`^2`) vs subscript (`_2`)
    numeric indices so `x_2 = 4` is never accepted against `x^2 = 4`, while `x²` matches `x^2`.
    Handles asymmetric error bars (`36^{+5}_{-4}` <-> `36 +5 -4`), attached SI/scale suffixes (`4.7M`, `175B`, `-4M⊙`),
    slash-delimited table tuples (`53.8/29.8/45.9`), space-grouped thousands (`203 000`), PDF math-italic
    flattened exponents (`Θ(𝑁2𝑑2𝑀−1)`), and table `(%)` headers.
    """
    cleaned = _LOCATOR.sub(" ", _strip_inline_math_dollars(normalize_pdf_symbol_font_text(text or "")))
    cleaned = expand_unicode_scripts_preserving_role(cleaned)
    cleaned = _normalize_math_alphanum(cleaned)

    # Expand paired asymmetric error bars (e.g. `36^{+5}_{-4}` or `0.09^{+0.03}_{-0.04}`) BEFORE
    # algebraic script extraction while strictly keeping explicit `+`/`-` signs.
    def _expand_asym(m: re.Match) -> str:
        val = m.group(1)
        hi = m.group(2) or m.group(5)
        lo = m.group(3) or m.group(4)
        return f" {val} +{hi} -{lo} "

    cleaned = _ASYM_UNCERTAINTY_RE.sub(_expand_asym, cleaned)
    cleaned, e_unit_mantissas = _expand_sci_e_notation(cleaned)
    script_tokens = {
        _canonical_script_token(
            m.group(1),
            m.group(2) if m.group(3) is not None else (m.group(4) or ""),
            m.group(3) if m.group(3) is not None else (m.group(5) or ""),
        )
        for m in _SCRIPT_LITERAL_RE.finditer(cleaned)
    }
    without_scripts = _SCRIPT_LITERAL_RE.sub(" ", cleaned)
    plain_tokens = {
        _canonical_num_str(value)
        for value in _NUMBER.findall(without_scripts)
    }
    for am in _ATTACHED_UNIT_NUM_RE.finditer(without_scripts):
        plain_tokens.add(_canonical_num_str(am.group(1)))
    if for_source:
        plain_tokens |= e_unit_mantissas
        # Allow unsigned equivalent of explicit positive offsets (`+5` <-> `5`) while never dropping `-` signs
        for tok in list(plain_tokens):
            if tok.startswith("+") and len(tok) > 1:
                plain_tokens.add(tok[1:])
            if "/" in tok and not tok.endswith("%"):
                parts = tok.split("/")
                if len(parts) >= 2 and all(re.match(r"^[−+-]?\d+(?:\.\d+)?$", p) for p in parts):
                    for p in parts:
                        plain_tokens.add(p)
        # Support spaced slash tuples in PDF tables (`0.2 / 4` <-> `0.2/4`, `-15 / 5` <-> `-15/5`)
        for sl_m in re.finditer(
            r"(?<!\w)([−+-]?\d+(?:[.,]\d+)?(?:\s*/\s*[−+-]?\d+(?:[.,]\d+)?)+)(?!\w)",
            without_scripts,
        ):
            if " " in sl_m.group(1) or "\t" in sl_m.group(1):
                plain_tokens.add(_canonical_num_str(sl_m.group(1)))
        # Support ISO/APS space-grouped thousands (`203 000` <-> `203,000` / `203000`)
        for sp_m in re.finditer(r"(?<!\d)(\d{1,3}(?:[ \u00a0\u2009]\d{3})+)(?!\d)", without_scripts):
            plain_tokens.add(re.sub(r"[ \u00a0\u2009]+", "", sp_m.group(1)))
        for sm in _PDF_SCI_SOURCE_RE.finditer(cleaned):
            mantissa = sm.group(1).replace(",", ".")
            raw_exp = (sm.group(2) or sm.group(3) or sm.group(4) or "").replace("−", "-").replace("–", "-").lstrip("+")
            if raw_exp:
                try:
                    exp = str(int(raw_exp))
                except ValueError:
                    exp = raw_exp
                plain_tokens.add(mantissa)
                plain_tokens.add("10")
                plain_tokens.add(exp)
                script_tokens.add(f"^{exp}")
        # Recognize PDF-flattened bare negative powers of 10 (`ε = 10−8`, `< 10−9`, `1 −10−8`,
        # `10-4`, `ε = 10-12`, `lr = 10 -2`) strictly after explicit scripts are stripped so
        # `10_8` never matches `10^8`, and without matching dates (`2025-10-09`), ranges
        # (`pp. 10–18`, `10-20%`, `10-15 epochs`), or spaced subtraction (`10 − 8 = 2`).
        for bare_re in (
            _PDF_BARE_POW10_UNICODE_MINUS_RE,
            _PDF_BARE_POW10_ASCII_SINGLE_RE,
            _PDF_BARE_POW10_MATH_CTX_RE,
        ):
            for bm in bare_re.finditer(without_scripts):
                exp_neg = f"-{int(bm.group(1))}"
                plain_tokens.add("10")
                plain_tokens.add(exp_neg)
                script_tokens.add(f"^{exp_neg}")
        for yr in re.findall(r"(?<=[A-Za-z])((?:19|20)\d{2})(?!\d)", cleaned):
            plain_tokens.add(yr)
        # Recognize alphanumeric-attached identifier/dataset digits (e.g. `CIFAR10` <-> `CIFAR-10`,
        # `S&P500` <-> `S&P-500`, `ResNet50` <-> `ResNet-50`, `ChestX-ray14` <-> `ChestX-ray 14`).
        for att in re.findall(r"(?<=[A-Za-z])(\d{1,4})(?!\d)", cleaned):
            plain_tokens.add(att)
        # Recognize PDF-flattened Greek math subscripts (`β1` -> `_1`, `β2` -> `_2`, `θ0` -> `_0`)
        # strictly after explicit `^`/`_` scripts are removed so `x^2` never matches `x_2`.
        for g_sub in re.findall(r"(?<=[Α-Ωα-ω])(\d)(?!\d)", without_scripts):
            plain_tokens.add(g_sub)
            script_tokens.add(f"_{g_sub}")
        # Recognize PDF-flattened exponents on single-letter math variables inside formal math expressions
        # (e.g. PyMuPDF flattening `Θ(𝑁𝑑 + 𝑁2)` / `Θ(𝑁2𝑑2𝑀−1)` -> `^2`, `^-1`), strictly after explicit `^`/`_`
        # scripts were removed so `x^2` never cross-matches `x_2`.
        if re.search(r"[ΘΩΟ∑∏∫≤≥≈∈]|\\(?:Theta|Omega)|\b[OΘΩ]\s*\(", without_scripts):
            for exp_m in re.finditer(r"(?<![A-Za-z0-9])[A-Za-z]([−-]\d|[23])(?![A-Za-z0-9])", without_scripts):
                exp_tok = exp_m.group(1).replace("−", "-")
                plain_tokens.add(exp_tok)
                script_tokens.add(f"^{exp_tok}")
            # Also handle concatenated flattened monomials inside complexity parens like `Θ(N2d2M-1)`
            for paren_m in re.finditer(r"[OΘΩo]\s*\(([^()]{1,40})\)", without_scripts):
                inner = paren_m.group(1)
                for var_exp in re.finditer(r"[A-Za-z]([−-]\d|\d)(?!\d)", inner):
                    exp_tok = var_exp.group(1).replace("−", "-")
                    plain_tokens.add(exp_tok)
                    script_tokens.add(f"^{exp_tok}")
        # Recognize PDF-flattened SI / physics unit exponents (e.g. `M⊙c2` -> `^2`, `m/s2` -> `^2`, `cm2` -> `^2`, `s-1` -> `^-1`)
        for u_exp in re.finditer(
            r"(?:[⊙☉]|/|\b)(?:c|m|cm|mm|km|s|kg|Hz|eV|MeV|GeV|TeV)([−-]\d|[23])(?![A-Za-z0-9])",
            without_scripts,
        ):
            exp_tok = u_exp.group(1).replace("−", "-")
            plain_tokens.add(exp_tok)
            script_tokens.add(f"^{exp_tok}")
        # Recognize standard Gregorian calendar month names so translated dates ("September 14, 2015" <-> "ngày 14 tháng 9 năm 2015") verify cleanly.
        for mm in _UNAMBIGUOUS_MONTH_RE.finditer(cleaned):
            m_num = _UNAMBIGUOUS_MONTH_TO_NUM.get(mm.group(1).lower())
            if m_num:
                plain_tokens.add(m_num)
                plain_tokens.add(m_num.zfill(2))
        for dm in _DATE_CONTEXT_MONTH_RE.finditer(cleaned):
            m_tok = (dm.group(1) or dm.group(2) or "").lower()
            m_num = _DATE_CONTEXT_MONTH_TO_NUM.get(m_tok)
            if m_num:
                plain_tokens.add(m_num)
                plain_tokens.add(m_num.zfill(2))
        # Recognize standard English ordinal words (`first`/`second`/`third` <-> `bậc 1`/`bậc 2`/`bậc 3`)
        _ORDINAL_MAP = {
            "first": "1", "1st": "1", "second": "2", "2nd": "2", "third": "3", "3rd": "3",
            "fourth": "4", "4th": "4", "fifth": "5", "5th": "5", "sixth": "6", "6th": "6",
            "seventh": "7", "7th": "7", "eighth": "8", "8th": "8", "ninth": "9", "9th": "9",
            "tenth": "10", "10th": "10",
        }
        for om in re.finditer(
            r"\b(first|1st|second|2nd|third|3rd|fourth|4th|fifth|5th|sixth|6th|seventh|7th|eighth|8th|ninth|9th|tenth|10th)\b",
            cleaned,
            re.IGNORECASE,
        ):
            o_num = _ORDINAL_MAP.get(om.group(1).lower())
            if o_num:
                plain_tokens.add(o_num)
        # When a structured table explicitly declares percentage columns or row metrics
        # (`Acc. (%)`, `(%)`, `in %`, `(Pass@1-COT)`, `(Percentile)`, `(Resolved)`, `(Acc.)`),
        # allow bare cell numbers in [0, 100] to verify against claims written with explicit `%`.
        if _EXPLICIT_PCT_METRIC_TAG_RE.search(cleaned):
            for tok in list(plain_tokens):
                if not tok.endswith("%") and not tok.startswith("-") and re.match(r"^\d+(?:\.\d+)?$", tok):
                    if not re.match(r"^(?:19|20)\d{2}$", tok):
                        try:
                            v = float(tok)
                            if 0.0 <= v <= 100.0:
                                plain_tokens.add(f"{tok}%")
                        except ValueError:
                            pass
    return plain_tokens | script_tokens


def _span_source_matches(state: AgentState) -> Iterator[tuple[dict[str, Any], list[dict[str, Any]]]]:
    active_scope = RetrievalScope.from_state(state.get("retrieval_scope"))
    enforce_scope = active_scope is not None and (
        (not active_scope.scope_valid)
        or active_scope.strict_page_scope
        or bool(active_scope.document_ids or active_scope.document_hashes)
    )
    source_index = defaultdict(list)
    for unit in state.get("source_units") or []:
        if isinstance(unit, dict) and isinstance(unit.get("id"), str):
            if enforce_scope and active_scope is not None and not active_scope.matches(unit):
                continue
            text = _normalized(evidence_quote(unit))
            source_index[unit["id"], citation_location(unit)].append((text, unit))

    candidates = state.get("evidence_spans") or []
    counts = Counter(span["id"] for span in candidates if isinstance(span, dict) and isinstance(span.get("id"), str))
    for span in candidates:
        if not isinstance(span, dict):
            continue
        if enforce_scope and active_scope is not None and not active_scope.matches(span):
            continue
        evidence_id = span.get("id")
        unit_id = span.get("source_unit_id") or span.get("unit_id")
        location = citation_location(span)
        quote = evidence_quote(span)
        if not isinstance(evidence_id, str) or not evidence_id.strip() or counts[evidence_id] != 1:
            continue
        if not isinstance(unit_id, str) or not location or not quote.strip():
            continue
        source_hash = span.get("context_hash")
        if source_hash and source_hash != compute_context_hash(quote, *location):
            continue
        excerpt = _normalized(quote)
        matches = [
            unit for text, unit in source_index.get((unit_id, location), ()) if _contains(text, excerpt)
        ]
        if len(matches) != 1:
            continue
        unit = matches[0]
        if any(span.get(key) and span[key] != unit.get(key) for key in
               ("document_sha256", "region_id", "source_path", "extractor_version")):
            continue
        if unit.get("context_hash") and unit["context_hash"] != compute_context_hash(evidence_quote(unit), *location):
            continue
        yield span, matches


def citation_source_units(state: AgentState, evidence_ids: set[str]) -> dict[str, dict[str, Any]]:
    """Recover the exact Reader unit behind each requested, unambiguous citation."""
    if not evidence_ids:
        return {}
    return {
        span["id"]: matches[0] for span, matches in _span_source_matches(state)
        if span["id"] in evidence_ids and all(unit == matches[0] for unit in matches)
    }


def _link_ids(item: dict[str, Any]) -> list[str]:
    links = item.get("evidence_ids")
    if not isinstance(links, list) or not links:
        links = [item.get("source_unit_id") or item.get("unit_id")]
    return [link for link in links if isinstance(link, str) and link]


def _table_span_for_math(span: dict[str, Any], parent: dict[str, Any]) -> dict[str, Any]:
    """Supply column labels only for whole rows of one provenance-checked table."""
    quote = evidence_quote(span)
    if not quote.lstrip().startswith("|"):
        return span

    def cells(line: str) -> tuple[str, ...]:
        line = line.strip()
        if not (line.startswith("|") and line.endswith("|")):
            return ()
        return tuple(_normalized(c) for c in line[1:-1].split("|"))

    rows = [cells(line) for line in quote.strip().splitlines()]
    if not rows or not all(rows):
        return span
    lines = evidence_quote(parent).splitlines()
    parsed = [cells(line) for line in lines]
    matches = [i for i, row in enumerate(parsed) if row == rows[0] and parsed[i:i + len(rows)] == rows]
    if len(matches) != 1:
        return span
    width = len(rows[0])
    for i in range(matches[0] - 1, 0, -1):
        if len(parsed[i]) != width:
            break
        if not all(re.fullmatch(r":?-{3,}:?", col) for col in parsed[i]):
            continue
        header = lines[i - 1]
        # A malformed PDF header can itself contain flattened, uncited data.
        if len(parsed[i - 1]) != width or extract_structured_quantities(header):
            break
        return {**span, "quote": "\n".join((header, lines[i], quote))}
    return span


def audit_claim_citations(state: AgentState) -> dict[str, Any]:
    """
    Resolve explicit claim links, verify numeric literals & math scripts within cited quotes,
    check sentence-level polarity / comparative direction, and deterministically validate
    `derived_claim` calculations (`92% - 81% = 11 pp`).
    """
    span_matches = list(_span_source_matches(state))
    checked = {span["id"]: span for span, _ in span_matches}
    units_by_span = {span["id"]: matched_units for span, matched_units in span_matches}
    unverified_count = len(state.get("evidence_spans") or []) - len(checked)
    by_unit = defaultdict(list)
    for evidence_id, span in checked.items():
        by_unit[span.get("source_unit_id") or span.get("unit_id")].append(evidence_id)

    claims_by_text = defaultdict(list)
    for claim in state.get("claims") or []:
        if isinstance(claim, dict) and claim_text(claim):
            claims_by_text[_normalized(claim_text(claim))].append(claim)

    verified = [
        (position, published_claim_id(claim, position), claim)
        for position, claim in enumerate(state.get("verified_claims") or [], start=1)
        if isinstance(claim, dict)
    ]
    counts = Counter(claim_id for _, claim_id, _ in verified)
    alias_owners: dict[str, set[int]] = defaultdict(set)
    for pos, pub_id, clm in verified:
        alias_owners[pub_id].add(pos)
        for k in ("claim_id", "id"):
            v = clm.get(k)
            if isinstance(v, str) and v.strip():
                alias_owners[v.strip()].add(pos)
    claims = {}
    pending = {}
    math_spans = {}
    for _, claim_id, check in verified:
        text = _normalized(claim_text(check))
        status_raw = str(check.get("status", "")).lower()
        if not text or counts[claim_id] != 1 or status_raw not in {"", "support", "supported"}:
            continue
        if has_ambiguous_claim_identity(check) or len(alias_owners.get(claim_id, ())) > 1:
            claims[claim_id] = {
                "status": "ambiguous_claim_identity",
                "evidence_ids": [],
                "missing_values": [],
                "reason": "conflicting_or_crossed_claim_id",
            }
            continue
        if _conflicting_claim_text(check, text):
            claims[claim_id] = {
                "status": "ambiguous_claim_text",
                "evidence_ids": [],
                "missing_values": [],
                "reason": "conflicting_claim_text",
            }
            continue
        links = _link_ids(check)
        matched_summary_claim: dict[str, Any] | None = None
        matches = claims_by_text.get(text, [])
        exact_ids = [claim for claim in matches if published_claim_id(claim, 0) == claim_id]
        matching_claims = exact_ids or matches
        if len(matching_claims) == 1:
            matched_summary_claim = matching_claims[0]
            if not links:
                links = _link_ids(matched_summary_claim)
        if not links:
            # Legacy checkers can omit links. A verbatim match on one source page is unambiguous.
            exact_spans = {
                eid: citation_location(span) for eid, span in checked.items()
                if _contains(_normalized(evidence_quote(span)), text)
            }
            if len(exact_spans) == 1:
                links = list(exact_spans)

        evidence_ids = []
        missing_link = False
        for link in links:
            if link in checked:
                evidence_ids.append(link)
                continue
            unit_spans = by_unit.get(link, [])
            if len(unit_spans) > 1:
                narrowed = [eid for eid in unit_spans if _contains(_normalized(evidence_quote(checked[eid])), text)]
                if len(narrowed) == 1:
                    unit_spans = narrowed
                elif len(narrowed) > 1:
                    exact_narrow = [eid for eid in narrowed if _normalized(evidence_quote(checked[eid])) == text]
                    if len(exact_narrow) == 1:
                        unit_spans = exact_narrow
                    else:
                        locs = {citation_location(checked[eid]) for eid in narrowed}
                        unit_spans = (
                            [min(narrowed, key=lambda eid: len(evidence_quote(checked[eid])))]
                            if len(locs) == 1
                            else []
                        )
                else:
                    unit_spans = []
            if unit_spans:
                evidence_ids.extend(unit_spans)
            else:
                missing_link = True

        evidence_ids = list(dict.fromkeys(evidence_ids))
        cited_spans = [checked[eid] for eid in evidence_ids if eid in checked]
        combined_quotes = "\n".join(evidence_quote(sp) for sp in cited_spans)

        quoted_values = (
            set().union(*(_numeric_literals(evidence_quote(sp), for_source=True) for sp in cited_spans))
            if cited_spans
            else set()
        )
        # Allow table header years/numbers (e.g. `Yao et al. (2017)`) and same-page `Table X` caption
        # numbers (e.g. `Table 2. ... all 14 pathologies`, `Table 2: ... newstest2014`) when a claim
        # cites a structured table SourceUnit, without relaxing verification on unrelated prose.
        table_pages: set[tuple[str, int]] = set()
        for eid in evidence_ids:
            for src_u in units_by_span.get(eid) or []:
                u_txt = evidence_quote(src_u)
                is_tbl_u = (
                    str(src_u.get("unit_type") or "").lower() == "table"
                    or "|" in u_txt
                    or bool(re.search(r"(?m)^\s*(?:Table|Tab\.|Bảng)\s*[A-Z]?\d+[:.\s]", u_txt, re.IGNORECASE))
                )
                if not is_tbl_u:
                    continue
                loc_u = citation_location(src_u)
                if loc_u:
                    table_pages.add(loc_u)
                u_lines = u_txt.splitlines()
                for ln_idx, ln in enumerate(u_lines[:4]):
                    if "|" in ln or re.match(r"^\s*(?:Table|Tab\.|Bảng)\s*[A-Z]?\d+", ln, re.IGNORECASE):
                        for tok in _numeric_literals(ln, for_source=True):
                            if re.match(r"^(?:19|20)\d{2}$", tok):
                                quoted_values.add(tok)
                        # Inherit hyphenated model identifier tags from the table header row only
                        # (e.g., `OpenAI-o1-1217` -> `1217`, `GPT-4o-0513` -> `0513`) without leaking data cells.
                        if ln_idx < 2 and "|" in ln:
                            for model_tag in re.findall(r"(?<=[A-Za-z0-9]-)(\d{3,4})(?!\d)", ln):
                                quoted_values.add(model_tag)
        if table_pages:
            for su in state.get("source_units") or []:
                if not isinstance(su, dict):
                    continue
                if citation_location(su) not in table_pages:
                    continue
                su_txt = evidence_quote(su)
                for cap_m in re.finditer(
                    r"(?:^|\n)\s*(?:Table|Tab\.|Bảng)\s*[A-Z]?\d+[:.\s][^\n]{0,280}",
                    su_txt,
                    re.IGNORECASE,
                ):
                    for tok in _numeric_literals(cap_m.group(0), for_source=True):
                        if not tok.startswith(("^", "_")):
                            quoted_values.add(tok)
        effective_claim_for_nums = strip_refuted_contrastive_clause(text, combined_quotes) if combined_quotes else text
        missing_values = (
            _missing_numeric_literals(_numeric_literals(effective_claim_for_nums), quoted_values, text, combined_quotes)
            if evidence_ids
            else []
        )

        derivation_spec = (
            check.get("derivation")
            or check.get("derivation_spec")
            or ((matched_summary_claim or {}).get("derivation") or (matched_summary_claim or {}).get("derivation_spec"))
        )
        is_explicit_derived = (
            isinstance(derivation_spec, dict)
            or check.get("claim_type") == "derived_claim"
            or (matched_summary_claim or {}).get("claim_type") == "derived_claim"
        )
        status = "verified"
        conflict_reason = ""
        if not evidence_ids or missing_link:
            status = "unresolved_evidence"
        elif cited_spans:
            sem_ok, _, sem_reason = check_sentence_entailment_guards(text, combined_quotes)
            math_ok, math_reason = check_math_and_domain_consistency(text, combined_quotes)
            if not sem_ok or not math_ok:
                status = "semantic_or_math_conflict"
                conflict_reason = (sem_reason if not sem_ok else math_reason) or status
            elif is_explicit_derived or missing_values:
                # Defer arithmetic until every direct fact has passed the same audit.
                status = "missing_numeric_evidence"
                for span in cited_spans:
                    eid = span["id"]
                    if eid not in math_spans:
                        math_spans[eid] = _table_span_for_math(span, units_by_span[eid][0])
                pending[claim_id] = (text, derivation_spec, evidence_ids)

        entry: dict[str, Any] = {
            "status": status,
            "evidence_ids": evidence_ids if status == "verified" else [],
            "missing_values": missing_values,
        }
        if conflict_reason:
            entry["reason"] = conflict_reason
        claims[claim_id] = entry

    # Each pass can use only completed facts backed by the same citations.
    # A dependency cycle cannot certify itself. Keep the original publication order.
    while pending:
        ready = [(c, set(claims[cid]["evidence_ids"])) for _, cid, c in verified
                 if claims.get(cid, {}).get("status") == "verified"]
        resolved = []
        for cid, (text, spec, ids) in pending.items():
            prior = [c for c, links in ready if links and links.issubset(ids)]
            sources = [math_spans[eid] for eid in ids]
            candidate = spec if isinstance(spec, dict) else infer_and_bind_derived_claim(
                text, sources, prior_claims=prior,
            )
            result = verify_derived_claim(
                text, candidate, sources, query=str(state.get("query") or ""), prior_claims=prior,
            ) if isinstance(candidate, dict) else {}
            entry = claims[cid]
            if not result.get("passed"):
                if not entry["missing_values"]:
                    entry["missing_values"] = [result.get("reason") or "invalid_derivation"]
                continue
            scripts = [mv for mv in entry["missing_values"] if mv.startswith(("^", "_"))]
            if scripts:
                entry["missing_values"] = scripts
                continue
            entry.update(status="verified", evidence_ids=ids, missing_values=[],
                         claim_type="derived_claim", computed_value=result.get("computed_value"),
                         expected_unit=result.get("expected_unit"))
            resolved.append(cid)
        if not resolved:
            break
        for cid in resolved:
            del pending[cid]

    return {"claims": claims, "unverified_evidence_count": unverified_count, "references": []}


def _verify_post_writer_prose(
    published_answer: str,
    *,
    approved_claims: list[dict[str, Any]],
    approved_spans: list[dict[str, Any]],
    allowed_ref_ids: set[int],
    references: list[dict[str, Any]] | None = None,
) -> tuple[bool, str]:
    """Only certified statements may be rendered. A marker terminates each statement."""
    if not published_answer.strip():
        return False, "empty_writer_answer"
    if references is None:
        from agents.agent5_writer.components.report_builder import build_citation_references
        references = build_citation_references(approved_spans)
    lookup = {r["ref_id"]: r["evidence_id"] for r in references
              if type(r.get("ref_id")) is int and r.get("evidence_id")}
    if len(lookup) != len(references) or set(lookup) != allowed_ref_ids:
        return False, "ambiguous_reference_map"
    spans = {s["id"]: s for s in approved_spans if s.get("id")}
    if len(spans) != len(approved_spans) or not set(lookup.values()) <= spans.keys():
        return False, "unresolved_evidence"
    def normalized(value):
        return _normalized(value.replace(r"\[", "[").replace(r"\]", "]")).rstrip(".!? ")
    approved = {(normalized(claim_text(c)), frozenset(_link_ids(c))) for c in approved_claims}
    end = 0
    for match in re.finditer(r"(?:(?<!\\)\[\d+\](?!\()[ \t]*)+[.!?]?", published_answer):
        statement = published_answer[end:match.start()].strip()
        end = match.end()
        ids = {int(m) for m in re.findall(r"\[(\d+)\]", match[0])}
        if ids - allowed_ref_ids:
            return False, "unauthorized_citation_markers"
        evidence = frozenset(lookup[i] for i in ids)
        if (normalized(statement), evidence) not in approved:
            return False, "unapproved_statement_or_reference"
        source = "\n".join(evidence_quote(spans[eid]) for eid in evidence)
        if not check_sentence_entailment_guards(statement, source)[0]:
            return False, "writer_semantic_drift"
        if not check_math_and_domain_consistency(statement, source)[0]:
            return False, "writer_math_drift"
    if not end or published_answer[end:].strip():
        return False, "uncited_content"
    return True, "ok"


_TABLE_PLACEHOLDER_CELLS = {
    "", "—", "–", "-", "--", "n/a", "na", "none",
    "không nêu", "chưa nêu", "không báo cáo", "chưa báo cáo", "not reported",
}


def _verified_table(data: dict, approved: list[dict]) -> str | None:
    if not data.get("has_verified_table"):
        return None
    table = str(data.get("answer") or "").partition("\n\n")[0].strip()
    raw_lines = [ln.strip() for ln in table.splitlines() if ln.strip()]
    if len(raw_lines) < 3:
        return None
    rows = [
        [cell.strip() for cell in re.split(r"(?<!\\)\|", line.strip("|"))]
        for line in raw_lines
    ]
    if any(len(row) != len(rows[0]) or len(row) < 3 for row in rows):
        return None
    if not all(re.fullmatch(r":?-{2,}:?", cell) for cell in rows[1]):
        return None

    def _norm_dec(text: str) -> str:
        return re.sub(r"(?<=\d),(?=\d)", ".", text or "")

    def _compact(value: str) -> str:
        cleaned = _norm_dec(value.replace(r"\text", "").replace(r"\|", "|"))
        return re.sub(r"[^\w%±.]+|_", "", cleaned).casefold()

    def _tokens(value: str) -> list[str]:
        cleaned = _norm_dec(value.replace(r"\text", "").replace(r"\|", "|"))
        return [t for t in re.findall(r"[a-z0-9à-ỹ]+(?:[.%][a-z0-9]+)*", cleaned.casefold()) if len(t) >= 2]

    def _cell_grounded_in_claim(cell: str, c_text: str, c_compact: str, c_nums: set[str]) -> bool:
        c_strip = cell.strip()
        if c_strip.casefold() in _TABLE_PLACEHOLDER_CELLS:
            return True
        val_compact = _compact(c_strip)
        if not val_compact:
            return True
        # Numeric literals inside the cell MUST be strictly grounded in this exact claim
        cell_nums = _numeric_literals(c_strip)
        if cell_nums and _missing_numeric_literals(cell_nums, c_nums, c_strip, c_text):
            return False
        if val_compact in c_compact:
            return True
        toks = _tokens(c_strip)
        if not toks:
            return bool(cell_nums)
        c_tok_set = set(_tokens(c_text))
        hits = sum(1 for t in toks if t in c_tok_set or t in c_compact)
        return (hits / len(toks)) >= 0.60

    by_ref = {r.get("ref_id"): r.get("evidence_id") for r in data.get("citation_references", [])}
    claim_cache = [
        (
            c,
            set(_link_ids(c)),
            claim_text(c),
            _compact(claim_text(c)),
            _numeric_literals(claim_text(c), for_source=True),
        )
        for c in approved
    ]

    for row in rows[2:]:
        if not re.fullmatch(r"(?:\[\d+\]\s*)+", row[-1]):
            return None
        links = {by_ref.get(int(num)) for num in re.findall(r"\d+", row[-1])}
        if not links or None in links:
            return None

        # Row-level strict numeric audit across claims bound to `links`
        linked_claims = [entry for entry in claim_cache if entry[1] and entry[1] <= links]
        if not linked_claims:
            return None
        row_body = " | ".join(row[:-1])
        combined_claim_text = "\n".join(entry[2] for entry in linked_claims)
        row_nums = _numeric_literals(row_body)
        if row_nums and _missing_numeric_literals(
            row_nums, _numeric_literals(combined_claim_text, for_source=True), row_body, combined_claim_text
        ):
            return None

        # Path A: Single approved claim supplies all non-placeholder cells for this exact citation set
        single_ok = False
        for _, c_links, c_text, c_compact, c_nums in linked_claims:
            if c_links != links:
                continue
            if all(_cell_grounded_in_claim(cell, c_text, c_compact, c_nums) for cell in row[:-1]):
                single_ok = True
                break
        if single_ok:
            continue

        # Path B: Multi-claim row for the SAME subject — subject (col 0) MUST appear in every
        # contributing claim so values from two different entities can NEVER be cross-swapped!
        subj_cell = row[0].strip()
        if subj_cell.casefold() in _TABLE_PLACEHOLDER_CELLS or not _compact(subj_cell):
            return None
        subj_claims = [
            entry for entry in linked_claims
            if _cell_grounded_in_claim(subj_cell, entry[2], entry[3], entry[4])
        ]
        if not subj_claims:
            return None
        used_links: set[Any] = set()
        for cell in row[1:-1]:
            if cell.strip().casefold() in _TABLE_PLACEHOLDER_CELLS:
                continue
            matched_entry = next(
                (entry for entry in subj_claims if _cell_grounded_in_claim(cell, entry[2], entry[3], entry[4])),
                None,
            )
            if matched_entry is None:
                return None
            used_links.update(matched_entry[1])
        if used_links != links:
            return None
    return table


def write_with_citation_audit(
    state: AgentState, write: Callable[[AgentState], dict[str, Any]]
) -> dict[str, Any]:
    audit = audit_claim_citations(state)
    writer_state = state.copy()
    # Never expose raw unverified source_units to Writer; Writer operates strictly on audited claims & spans.
    # Enforce Option A publication invariant:
    #   - `writer_state["verified_claims"]` contains ONLY audit-approved claims.
    #   - Claims failing `semantic_or_math_conflict` move out of `verified_claims` into `rejected_claims` (`status="CONTRADICT"`).
    #   - Non-conflict audit drops (`missing_numeric_evidence`, `unresolved_evidence`, etc.) move into `unverified_claims`.
    writer_state["source_units"] = []
    approved_claims: list[dict[str, Any]] = []
    audit_dropped_ids: list[str] = []
    audit_conflict_ids: list[str] = []
    audit_rejected_claims: list[dict[str, Any]] = []
    audit_unverified_claims: list[dict[str, Any]] = []

    for position, claim in enumerate(state.get("verified_claims") or [], start=1):
        if not isinstance(claim, dict):
            continue
        cid = published_claim_id(claim, position)
        check = audit["claims"].get(cid, {})
        ev_ids = check.get("evidence_ids", [])
        status_code = str(check.get("status") or "").strip()
        if status_code == "verified" and ev_ids:
            approved_claims.append({**claim, "evidence_ids": ev_ids})
            continue

        audit_dropped_ids.append(cid)
        missing_vals = check.get("missing_values") or []
        detail_bits: list[str] = []
        if check.get("reason"):
            detail_bits.append(str(check["reason"]))
        if missing_vals:
            detail_bits.append(f"unmatched_values={missing_vals}")
        reason_str = "; ".join(detail_bits) if detail_bits else (status_code or "citation_audit_failed")

        if status_code == "semantic_or_math_conflict":
            audit_conflict_ids.append(cid)
            audit_rejected_claims.append(
                {
                    **claim,
                    "id": cid,
                    "evidence_ids": [],
                    "status": "CONTRADICT",
                    "audit_status": status_code,
                    "reason": f"Citation audit conflict: {reason_str}",
                }
            )
        else:
            audit_unverified_claims.append(
                {
                    **claim,
                    "id": cid,
                    "evidence_ids": [],
                    "status": "UNVERIFIED",
                    "audit_status": status_code or "unresolved_evidence",
                    "reason": f"Citation audit dropped: {reason_str}",
                }
            )

    raw_rejected = list(state.get("rejected_claims") or [])
    raw_unverified = list(state.get("unverified_claims") or [])
    writer_state["verified_claims"] = list(approved_claims)
    writer_state["rejected_claims"] = [*raw_rejected, *audit_rejected_claims]
    writer_state["unverified_claims"] = [*raw_unverified, *audit_unverified_claims]

    audit["audit_dropped_claim_ids"] = list(audit_dropped_ids)
    audit["audit_conflict_claim_ids"] = list(audit_conflict_ids)

    state_contradicted = sum(
        1 for r in raw_rejected
        if isinstance(r, dict) and str(r.get("status") or "").strip().lower() in {"contradict", "contradicted", "refuted"}
    )
    state_insufficient = len(raw_rejected) - state_contradicted
    doc_schema = state.get("document_schema") if isinstance(state.get("document_schema"), dict) else {}
    gate_meta = doc_schema.get("publication_gate") if isinstance(doc_schema.get("publication_gate"), dict) else {}
    vr_meta = doc_schema.get("verification_result") if isinstance(doc_schema.get("verification_result"), dict) else {}
    prior_summary = state.get("verification_summary") if isinstance(state.get("verification_summary"), dict) else {}

    # Count truly unverified claims (excluding rejected claims to prevent double-counting)
    if isinstance(vr_meta.get("unverified_claim_ids"), list):
        unverified_cnt = len(vr_meta["unverified_claim_ids"])
    else:
        rejected_keys = {
            str(r.get("id") or r.get("claim_id") or r.get("claim_text") or r.get("text") or "").strip()
            for r in raw_rejected if isinstance(r, dict)
        }
        verified_keys = {
            str(c.get("id") or c.get("claim_id") or c.get("claim_text") or c.get("text") or "").strip()
            for c in (state.get("verified_claims") or []) if isinstance(c, dict)
        }
        unverified_cnt = sum(
            1 for u in (state.get("unverified_claims") or [])
            if isinstance(u, dict)
            and str(u.get("id") or u.get("claim_id") or u.get("claim_text") or u.get("text") or "").strip()
            not in (rejected_keys | verified_keys)
        )

    caveats = list(prior_summary.get("extraction_caveats") or [])
    if not caveats:
        caveats = collect_extraction_caveats(
            approved_claims,
            state.get("source_units") or state.get("retrieved_docs") or [],
            state.get("evidence_spans") or [],
        )

    def _compute_post_audit_status(
        *,
        effective_answer_status: Any = None,
        post_writer_fallback: bool = False,
        is_figure_report: bool = False,
    ) -> tuple[VerificationStatus, dict[str, Any]]:
        return resolve_verification_status(
            supported_count=len(approved_claims),
            contradicted_count=state_contradicted + len(audit_conflict_ids),
            insufficient_count=state_insufficient,
            unverified_count=unverified_cnt,
            audit_dropped_count=len(audit_dropped_ids),
            evidence_gap_count=len(state.get("evidence_gaps") or []),
            fact_check_label=state.get("fact_check_label"),
            answer_status=effective_answer_status if effective_answer_status is not None else state.get("answer_status"),
            processing_status=state.get("processing_status"),
            verification_complete=not bool(state.get("verification_incomplete")),
            budget_exhausted=bool(state.get("budget_exhausted")),
            is_escalation=bool(gate_meta.get("is_escalation")),
            critic_action=state.get("critic_action"),
            audit_failed=bool(prior_summary.get("audit_failed")),
            verification_error=state.get("verification_error") or prior_summary.get("error"),
            abstention_justified=bool(prior_summary.get("abstention_justified")),
            visual_pixel_interpretation=(
                is_figure_report
                or str(state.get("answer_status") or "").strip().upper() == "FIGURE_RESPONSE"
            ),
            extraction_caveats=caveats,
            nli_degraded_to_deterministic=bool(prior_summary.get("nli_degraded_to_deterministic")),
            post_writer_fallback_triggered=post_writer_fallback,
        )

    pre_write_status, pre_write_summary = _compute_post_audit_status()
    writer_state["verification_status"] = pre_write_status.value
    writer_state["verification_summary"] = pre_write_summary

    approved_ids = {eid for check in audit["claims"].values() for eid in check["evidence_ids"]}
    approved_spans = [s for s in state.get("evidence_spans") or []
                      if isinstance(s, dict) and s.get("id") in approved_ids]
    writer_state["evidence_spans"] = approved_spans
    result = write(deepcopy(writer_state))
    report_data = result.get("written_report_data") or {}
    post_writer_fallback = False
    is_figure_renderer = isinstance(report_data, dict) and report_data.get("citation_renderer") == "figure_report"
    # Legacy writers return plain prose with no trusted numbering. Re-render only
    # approved claims, with fresh references, instead of publishing their raw text.
    if approved_claims and (not isinstance(report_data, dict) or report_data.get("citation_renderer") not in {"academic_report", "figure_report"}):
        report_data = {"citation_renderer": "academic_report"}
        result = {key: result[key] for key in ("reasoning_trace", "tools_used", "agent_decision") if key in result}
    # Only the shared renderer owns the numbering. A raw external report has no trusted mapping.
    if isinstance(report_data, dict) and report_data.get("citation_renderer") in {"academic_report", "figure_report"}:
        approved_refs = [r for r in report_data.get("citation_references", [])
                         if isinstance(r, dict) and r.get("evidence_id") in approved_ids]
        if report_data.get("citation_renderer") == "academic_report":
            if approved_claims:
                from agents.agent5_writer.components.report_builder import build_academic_report

                # Compare all visible surfaces with a fresh render from the audited inputs.
                # Headings, localized notices and bibliography are fixed by this renderer.
                table = _verified_table(report_data, approved_claims)
                safe_md, safe_data = build_academic_report(
                    verified_table_md=table,
                    query=str(writer_state.get("query") or ""), verified_claims=approved_claims,
                    rejected_claims=writer_state["rejected_claims"], retrieved_docs=writer_state.get("retrieved_docs") or [],
                    answer_status=writer_state.get("answer_status"), evidence_spans=approved_spans,
                    answer_language=writer_state.get("answer_language"), verification_status=pre_write_status.value,
                    verification_summary=pre_write_summary, evidence_gaps=writer_state.get("evidence_gaps") or [],
                    unverified_claims=writer_state["unverified_claims"],
                )
                audit["writer_missing_evidence"] = sorted(approved_ids - {r["evidence_id"] for r in approved_refs})
                approved_refs = safe_data["citation_references"]
                ids = {r["ref_id"] for r in approved_refs}
                for row in safe_data["published_claims"]:
                    text = re.sub(r"(?<!\\)\[(\d+)\]", r"\\[\1]", row["text"])
                    marks = " ".join(f"[{ref}]" for ref in row["ref_ids"])
                    ok, reason = _verify_post_writer_prose(
                        f"{text} {marks}", approved_claims=approved_claims, approved_spans=approved_spans,
                        allowed_ref_ids=ids, references=approved_refs,
                    )
                    if not ok:
                        raise ValueError(f"Unverified canonical statement: {reason}")
                if (any(obj.get(key, safe_data["answer"]) != safe_data["answer"]
                        for obj in (result, report_data) for key in ("answer", "short_answer"))
                        or result.get("final_report") != safe_md or report_data.get("academic_report") != safe_data["academic_report"]
                        or report_data.get("citation_references") != approved_refs):
                    post_writer_fallback = True
                    audit["post_writer_fallback"] = {"triggered": True, "reason": "writer_output_mismatch"}
                    result["final_report"] = safe_md
                    safe_data["has_verified_table"] = bool(table)
                    result["written_report_data"] = report_data = safe_data
                audit["published_claims"] = safe_data["published_claims"]
            result["answer"] = report_data["answer"]
            result["short_answer"] = report_data["answer"]
            if report_data["status"] in {"NOT_FOUND_IN_DOCUMENT", "CLARIFICATION_NEEDED", "INSUFFICIENT_EVIDENCE"}:
                result["answer_status"] = report_data["status"]
            if report_data["status"] == "INSUFFICIENT_EVIDENCE":
                result["confidence"] = "low"
        audit["references"] = approved_refs
    effective_ans_status = result.get("answer_status") or (
        report_data.get("status") if isinstance(report_data, dict) else None
    ) or state.get("answer_status")
    final_v_status, final_v_summary = _compute_post_audit_status(
        effective_answer_status=effective_ans_status,
        post_writer_fallback=post_writer_fallback,
        is_figure_report=is_figure_renderer,
    )
    if is_pre_research_control_status(effective_ans_status):
        result["verification_status"] = None
    else:
        result["verification_status"] = final_v_status.value
    result["verification_summary"] = final_v_summary
    result["confidence"] = legacy_confidence_from_status(final_v_status)
    if isinstance(report_data, dict):
        report_data["verification_status"] = result["verification_status"]
        report_data["verification_summary"] = final_v_summary
    result["verified_claims"] = list(approved_claims)
    result["rejected_claims"] = list(writer_state["rejected_claims"])
    result["unverified_claims"] = list(writer_state["unverified_claims"])
    audit["verification_status"] = result["verification_status"]

    result["reasoning_trace"] = [
        *(result.get("reasoning_trace") or []),
        {"node": "writer_node", "action": "citation_audit", "citation_audit": audit},
    ]
    return result


def get_citation_audit(trace: list[dict[str, Any]]) -> dict[str, Any]:
    for event in reversed(trace):
        if isinstance(event, dict) and event.get("action") == "citation_audit":
            audit = event.get("citation_audit")
            if isinstance(audit, dict):
                return audit
    return {}
