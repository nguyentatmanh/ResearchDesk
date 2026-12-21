"""
Deterministic Query-Answer Answerability & Slot-Attribute Relevance Guard (P0).

Separates two independent verification dimensions:
  1. Faithfulness (handled by Fact-Checker / NLI / numeric guards): does the source support the claim?
  2. Answerability (this module): does the claim / retrieved evidence actually answer the specific
     attribute, measurement unit, and entity condition requested by the user's question?

When evidence matches only the entity (e.g. a model's accuracy = 84.6%) while missing the requested
attribute/unit (e.g. purchase price in EUR, profit vs revenue, sensitivity vs accuracy, pp vs %,
or an absent named condition entity like KAGRA), this guard blocks false `SUPPORTED` verdicts and
emits a structured `EvidenceGap` so `SupervisorHub` (or Peer Negotiation) can issue targeted
re-retrieval for the missing attribute before falling back to an honest refusal.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping

from utils.language import detect_language, normalize_language_code


def accuracy_split_question(query: str, units: Iterable[Mapping[str, Any]], language: str) -> str:
    """Ask about the evaluation split only when one named model has multiple results."""
    from core.claim_semantics import dataset_splits, extract_entity_quantity_bindings

    if not re.search(r"\b(?:accuracy|độ chính xác)\b", query, re.I) or dataset_splits(query):
        return ""
    if re.search(r"\b(?:all|both|compare|across|tất cả|cả hai|so sánh|từng)\b", query, re.I):
        return ""
    entities = re.findall(r"\b(?:model|method|phương pháp|mô hình)\s+([\w-]+)", query, re.I)
    if len(entities) != 1:
        return ""
    options = {
        b["split"].title()
        for u in units if isinstance(u, Mapping)
        for b in extract_entity_quantity_bindings(str(u.get("text") or ""))
        if b["entity_key"] == entities[0].lower() and b.get("metric") == "accuracy"
        and b["split"] in {"test", "train", "validation", "holdout"} and b["unit"] == "%"
    }
    if len(options) < 2:
        return ""
    choices = ", ".join(sorted(options))
    if language == "en":
        return f"Please clarify which dataset split you want the accuracy for ({choices})."
    return f"Bạn muốn biết độ chính xác trên tập nào ({choices})? Vui lòng cung cấp thêm chi tiết để tôi hỗ trợ chính xác hơn dựa trên tài liệu."


def _strip_accents(text: str) -> str:
    if not text:
        return ""
    norm = unicodedata.normalize("NFD", str(text))
    s = re.sub(r"[\u0300-\u036f]", "", norm)
    return s.replace("đ", "d").replace("Đ", "D")


def _norm_ws(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").strip())


# =====================================================================
# 1. Attribute & Unit Specifications (Bilingual VI / EN)
# =====================================================================

@dataclass(frozen=True)
class AttributeRule:
    key: str
    label_vi: str
    label_en: str
    query_patterns: tuple[str, ...]
    evidence_patterns: tuple[str, ...]
    retry_keywords: tuple[str, ...]


ATTRIBUTE_RULES: tuple[AttributeRule, ...] = (
    AttributeRule(
        key="power_draw",
        label_vi="công suất tiêu thụ",
        label_en="power consumption",
        query_patterns=(r"\b(?:watts?|power (?:draw|consumption)|công suất tiêu thụ)\b",),
        evidence_patterns=(r"\b(?:watts?|power (?:draw|consumption)|công suất tiêu thụ)\b", r"\d\s*[kmg]?w\b"),
        retry_keywords=("power consumption", "watts", "công suất"),
    ),
    AttributeRule(
        key="page_throughput",
        label_vi="tốc độ xử lý trang",
        label_en="page throughput",
        query_patterns=(r"\b(?:pages?\s*(?:per|/)\s*minute|trang\s*(?:mỗi|/)\s*phút)\b",),
        evidence_patterns=(r"\b(?:pages?\s*(?:per|/)\s*min(?:ute)?|trang\s*(?:mỗi|/)\s*phút)\b",
                           r"\b(?:scan|print)\w*\b.{0,80}\d\s*ppm\b"),
        retry_keywords=("pages per minute", "trang/phút"),
    ),
    AttributeRule(
        key="survival_rate",
        label_vi="tỷ lệ sống",
        label_en="survival rate",
        query_patterns=(r"\b(?:survival (?:rate|probability)|t[ỉỷ] lệ sống)\b",),
        evidence_patterns=(r"\b(?:survival|survived|sống sót|sống còn|t[ỉỷ] lệ sống)\b",),
        retry_keywords=("survival rate", "tỷ lệ sống"),
    ),
    AttributeRule(
        key="dosage",
        label_vi="liều lượng",
        label_en="dosage",
        query_patterns=(r"\b(?:dosages?|dose|liều lượng|liều dùng)\b",),
        evidence_patterns=(r"\b(?:doses?|dosing|dosages?|administered|application rate|liều|lượng bón)\b",
                           r"\d\s*(?:[µμmkn]?g|m[lL])\s*/\s*(?:kg|day|ngày|ha)\b"),
        retry_keywords=("dosage", "dose", "liều lượng"),
    ),
    AttributeRule(
        key="price_cost",
        label_vi="giá mua / chi phí",
        label_en="purchase price / cost",
        query_patterns=(
            r"\bgiá\s*(?:mua|bán|tiền|thành|niêm\s*yết|thuê|dịch\s*vụ|sản\s*phẩm|bằng|bao\s*nhiêu)\b",
            r"\bmức\s*giá\b",
            r"\bchi\s*phí\s*(?:mua|bán|sản\s*xuất|vận\s*hành|triển\s*khai|bằng|bao\s*nhiêu)?\b",
            r"\bngân\s*sách\b",
            r"\b(?:purchase|selling|retail|unit|subscription|license|market)\s+price\b",
            r"\bprice\s+(?:in|of|for|per)\b",
            r"\bwhat\s+is\s+the\s+(?:price|cost|fee|budget)\b",
            r"\bhow\s+much\s+does\b.*\bcost\b",
            r"\b(?:cost|price|fee|pricing)\b(?=.{0,40}\b(?:eur|euro|euros|usd|dollar|dollars|vnd|gbp|jpy)\b|[€$£¥])",
            r"(?:€|\$|£|¥|\beuro(?:s)?\b|\beur\b|\busd\b|\bvnd\b|\bvnđ\b|\bgbp\b|\bjpy\b)",
        ),
        evidence_patterns=(
            r"\b(?:price|prices|pricing|cost|costs|fee|fees|budget|expense|expenses|tariff|paid|pay|payment|invoice|bill)\b",
            r"\b(?:giá\s*(?:mua|bán|tiền|thành|niêm\s*yết|thuê|là|:)|chi\s*phí|ngân\s*sách|học\s*phí|lệ\s*phí|mức\s*giá|đơn\s*giá)\b",
            r"(?:€|\$|£|¥|\beuro(?:s)?\b|\beur\b|\busd\b|\bdollar(?:s)?\b|\bvnd\b|\bvnđ\b|\bgbp\b|\bjpy\b|\bđô\s*la\b|\btriệu\s*đồng\b|\btỷ\s*đồng\b)",
        ),
        retry_keywords=("price", "cost", "purchase", "fee", "budget", "giá"),
    ),
    AttributeRule(
        key="revenue",
        label_vi="doanh thu",
        label_en="revenue",
        query_patterns=(
            r"\bdoanh\s*thu\b",
            r"\b(?:total|net|annual|quarterly|gross)?\s*revenues?\b",
            r"\b(?:net|total|annual)\s+sales\b",
            r"\bturnover\b",
        ),
        evidence_patterns=(
            r"\bdoanh\s*thu\b",
            r"\brevenues?\b",
            r"\bsales\b",
            r"\bturnover\b",
            r"\btop[\s-]*line\b",
        ),
        retry_keywords=("revenue", "sales", "turnover", "doanh thu"),
    ),
    AttributeRule(
        key="profit",
        label_vi="lợi nhuận",
        label_en="profit",
        query_patterns=(
            r"\blợi\s*nhuận\b",
            r"\blãi\s*(?:ròng|thuần|gộp|trước\s*thuế|sau\s*thuế)\b",
            r"\b(?:net|gross|operating|annual|quarterly)?\s*profits?\b",
            r"\bnet\s+income\b",
            r"\bebitda?\b",
            r"\bearnings\b",
        ),
        evidence_patterns=(
            r"\blợi\s*nhuận\b",
            r"\blãi\s*(?:ròng|thuần|gộp|trước\s*thuế|sau\s*thuế)\b",
            r"\bprofits?\b",
            r"\bnet\s+income\b",
            r"\bebitda?\b",
            r"\bearnings\b",
            r"\bprofit\s+margin\b",
            r"\bbottom[\s-]*line\b",
        ),
        retry_keywords=("profit", "net income", "earnings", "ebitda", "lợi nhuận"),
    ),
    AttributeRule(
        key="sensitivity_recall",
        label_vi="độ nhạy (sensitivity / recall)",
        label_en="sensitivity / recall",
        query_patterns=(
            r"\bđộ\s*nhạy\b",
            r"\bsensitivity\b",
            r"\btrue\s+positive\s+rate\b",
            r"\btpr\b",
        ),
        evidence_patterns=(
            r"\bđộ\s*nhạy\b",
            r"\bsensitivity\b",
            r"\bsens\.?\b",
            r"\brecall\b",
            r"\btrue\s+positive\s+rate\b",
            r"\btpr\b",
        ),
        retry_keywords=("sensitivity", "recall", "TPR", "độ nhạy"),
    ),
    AttributeRule(
        key="specificity",
        label_vi="độ đặc hiệu (specificity)",
        label_en="specificity",
        query_patterns=(
            r"\bđộ\s*đặc\s*hiệu\b",
            r"\bspecificity\b",
            r"\btrue\s+negative\s+rate\b",
            r"\btnr\b",
        ),
        evidence_patterns=(
            r"\bđộ\s*đặc\s*hiệu\b",
            r"\bspecificity\b",
            r"\bspec\.?\b",
            r"\btrue\s+negative\s+rate\b",
            r"\btnr\b",
        ),
        retry_keywords=("specificity", "TNR", "độ đặc hiệu"),
    ),
    AttributeRule(
        key="accuracy",
        label_vi="độ chính xác (accuracy)",
        label_en="accuracy",
        query_patterns=(
            r"\bđộ\s*chính\s*xác\b",
            r"\baccuracy\b",
        ),
        evidence_patterns=(
            r"\bđộ\s*chính\s*xác\b",
            r"\baccuracy\b",
            r"\bacc\.?\b",
            r"\btop[\s-]*[15]\b",
            r"\bexact\s+match\b",
            r"\berror\s+rate\b",
            r"\bcorrect(?:ness)?\b",
        ),
        retry_keywords=("accuracy", "acc", "độ chính xác"),
    ),
    AttributeRule(
        key="percentage_point",
        label_vi="điểm phần trăm (pp)",
        label_en="percentage points (pp)",
        query_patterns=(
            r"\bđiểm\s*phần\s*trăm\b",
            r"\bpercentage\s+points?\b",
            r"(?:chênh\s*lệch|hơn|tăng|giảm|cao\s*hơn|thấp\s*hơn|exceeds|difference|gain|drop|margin).{0,35}\bpp\b",
            r"\bhow\s+many\s+percentage\s+points\b",
            r"\bbao\s*nhiêu\s*điểm\s*phần\s*trăm\b",
        ),
        evidence_patterns=(
            r"\bđiểm\s*phần\s*trăm\b",
            r"\bpercentage\s+points?\b",
            r"\b\d+(?:[.,]\d+)?\s*pp\b",
            r"\bpp\b",
        ),
        retry_keywords=("percentage points", "pp", "điểm phần trăm"),
    ),
)

ATTRIBUTE_RULE_MAP: dict[str, AttributeRule] = {r.key: r for r in ATTRIBUTE_RULES}


@dataclass(frozen=True)
class UnitRule:
    code: str
    label_vi: str
    label_en: str
    query_patterns: tuple[str, ...]
    evidence_patterns: tuple[str, ...]
    retry_keywords: tuple[str, ...]


CURRENCY_UNIT_RULES: tuple[UnitRule, ...] = (
    UnitRule(
        code="EUR",
        label_vi="EUR (euro)",
        label_en="EUR (euro)",
        query_patterns=(r"\beuro(?:s)?\b", r"\beur\b", r"€"),
        evidence_patterns=(r"\beuro(?:s)?\b", r"\beur\b", r"€"),
        retry_keywords=("EUR", "euro", "€"),
    ),
    UnitRule(
        code="USD",
        label_vi="USD (đô la Mỹ)",
        label_en="USD (US dollars)",
        query_patterns=(r"\busd\b", r"\bdollar(?:s)?\b", r"\bđô\s*la\b", r"\bMỹ\s*kim\b"),
        evidence_patterns=(r"\busd\b", r"\bdollar(?:s)?\b", r"\bđô\s*la\b", r"us\$", r"\$\s*\d"),
        retry_keywords=("USD", "dollar", "$"),
    ),
    UnitRule(
        code="VND",
        label_vi="VND (đồng Việt Nam)",
        label_en="VND",
        query_patterns=(r"\bvnd\b", r"\bvnđ\b", r"\bviệt\s*nam\s*đồng\b"),
        evidence_patterns=(r"\bvnd\b", r"\bvnđ\b", r"\b(?:nghìn|ngàn|triệu|tỷ)\s*đồng\b", r"\b\d[\d.,]*\s*đ\b"),
        retry_keywords=("VND", "VNĐ", "đồng"),
    ),
    UnitRule(
        code="GBP",
        label_vi="GBP (bảng Anh)",
        label_en="GBP (pounds)",
        query_patterns=(r"\bgbp\b", r"\bbảng\s*anh\b", r"£"),
        evidence_patterns=(r"\bgbp\b", r"\bpounds?\b", r"\bbảng\s*anh\b", r"£"),
        retry_keywords=("GBP", "pound", "£"),
    ),
    UnitRule(
        code="JPY",
        label_vi="JPY (yên Nhật)",
        label_en="JPY (yen)",
        query_patterns=(r"\bjpy\b", r"\byen\b", r"\byên\s*nhật\b", r"¥"),
        evidence_patterns=(r"\bjpy\b", r"\byen\b", r"\byên\b", r"¥"),
        retry_keywords=("JPY", "yen", "¥"),
    ),
)

UNIT_RULE_MAP: dict[str, UnitRule] = {r.code: r for r in CURRENCY_UNIT_RULES}


# Generic uppercase acronyms/metrics/tech terms that should NOT be treated as rare exclusive
# condition entities (avoiding false refusals on normal papers).
_COMMON_UPPERCASE_ALLOWLIST: frozenset[str] = frozenset({
    "BLEU", "ROUGE", "METEOR", "RMSE", "MAPE", "MAE", "MSE", "PSNR", "SSIM", "FID", "IS",
    "MRR", "NDCG", "MAP", "AUC", "AUROC", "AUPRC", "F1", "EM", "ACC", "SNR", "TPR", "TNR",
    "FPR", "FNR", "ECE", "MCE", "NLI", "RAG", "LLM", "LLMS", "NLP", "OCR", "PDF", "PDFS",
    "API", "CPU", "GPU", "GPUS", "TPU", "VRAM", "RAM", "SQL", "HTTP", "HTTPS", "JSON",
    "HTML", "XML", "CSV", "URL", "URI", "UUID", "SHA", "MD5", "UTF", "ASCII", "LATEX",
    "FLOP", "FLOPS", "GFLOPS", "TFLOPS", "MS", "SEC", "FPS", "RPM", "KHZ", "MHZ", "GHZ",
    "EUR", "USD", "VND", "GBP", "JPY", "CNY", "AUD", "CAD", "CHF", "KRW",
    "EBITDA", "EBIT", "ROI", "ROE", "ROA", "CAGR", "GDP", "CPI", "YOY", "QOQ",
    "TABLE", "FIGURE", "FIG", "TAB", "SECTION", "SEC", "APPENDIX", "PAGE", "EQ",
    "WHAT", "WHICH", "WHERE", "WHEN", "WHY", "HOW", "WHO", "DOES", "DID", "ARE", "THE",
    "AND", "FOR", "WITH", "FROM", "INTO", "OVER", "THAN", "THAT", "THIS", "BOTH",
    "SINGLE", "MULTI", "BASE", "LARGE", "SMALL", "BIG", "HIGH", "LOW", "MAX", "MIN",
    "STD", "AVG", "MEAN", "TOTAL", "ONLY", "ALL", "NOT", "YES", "NO",
    "EN", "DE", "FR", "VI", "JA", "ZH", "ES", "RU", "KO", "AR", "PT", "IT",
    "QA", "IR", "ML", "DL", "AI", "RL", "DRL", "CV", "SOTA", "OOD", "DAG", "HUB",
    "PPO", "TD3", "SAC", "DDPG", "DQN", "A2C", "GRPO", "DPO", "RLHF",
})


@dataclass(frozen=True)
class QuerySlotSpec:
    query: str
    requested_attributes: tuple[str, ...] = ()
    requested_units: tuple[str, ...] = ()
    required_condition_entities: tuple[str, ...] = ()
    required_splits: tuple[str, ...] = ()

    @property
    def has_strict_slots(self) -> bool:
        return bool(
            self.requested_attributes
            or self.requested_units
            or self.required_condition_entities
            or self.required_splits
        )


@dataclass
class AnswerabilityAssessment:
    is_answerable: bool
    slots: QuerySlotSpec
    matched_attributes: list[str] = field(default_factory=list)
    missing_attributes: list[str] = field(default_factory=list)
    matched_units: list[str] = field(default_factory=list)
    missing_units: list[str] = field(default_factory=list)
    matched_conditions: list[str] = field(default_factory=list)
    missing_conditions: list[str] = field(default_factory=list)
    observed_attributes: list[str] = field(default_factory=list)
    mismatch_reason: str = ""
    targeted_retry_query: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "is_answerable": self.is_answerable,
            "requested_attributes": list(self.slots.requested_attributes),
            "requested_units": list(self.slots.requested_units),
            "required_condition_entities": list(self.slots.required_condition_entities),
            "required_splits": list(self.slots.required_splits),
            "matched_attributes": list(self.matched_attributes),
            "missing_attributes": list(self.missing_attributes),
            "matched_units": list(self.matched_units),
            "missing_units": list(self.missing_units),
            "matched_conditions": list(self.matched_conditions),
            "missing_conditions": list(self.missing_conditions),
            "observed_attributes": list(self.observed_attributes),
            "mismatch_reason": self.mismatch_reason,
            "targeted_retry_query": self.targeted_retry_query,
        }


def _matches_any_pattern(patterns: Iterable[str], text_l: str, text_unaccent: str) -> bool:
    for pat in patterns:
        if re.search(pat, text_l, re.IGNORECASE):
            return True
        pat_unaccent = _strip_accents(pat)
        if pat_unaccent != pat and re.search(pat_unaccent, text_unaccent, re.IGNORECASE):
            return True
    return False


def _extract_condition_entities(query: str) -> tuple[str, ...]:
    """
    Extract strong named condition entities (e.g. `KAGRA`, `Swahili`, `Bitcoin` when explicitly
    named in uppercase/facility/instrument form) that must appear in evidence for an answer to
    satisfy the question's condition.
    Conservative by design to prevent false refusals on normal academic terms.
    """
    q = _norm_ws(query)
    if not q:
        return ()
    found: list[str] = []
    seen: set[str] = set()

    # 1. All-caps proper identifiers >= 4 alphabetic chars (e.g. KAGRA, VIRGO, CERN, NASDAQ)
    #    Skip sentence-wide ALL CAPS queries.
    alpha_chars = [ch for ch in q if ch.isalpha()]
    mostly_upper = bool(alpha_chars) and (sum(1 for ch in alpha_chars if ch.isupper()) / len(alpha_chars) > 0.65)
    if not mostly_upper:
        for tok in re.findall(r"\b[A-Z]{4,14}\b", q):
            if tok in _COMMON_UPPERCASE_ALLOWLIST:
                continue
            low = tok.lower()
            if low not in seen:
                seen.add(low)
                found.append(tok)

    return tuple(found)


def extract_query_slots(query: str) -> QuerySlotSpec:
    """Parse requested attributes, currency units, and strict condition entities from `query`."""
    clean_q = _norm_ws(query)
    if not clean_q:
        return QuerySlotSpec(query="")

    q_l = clean_q.lower()
    q_un = _strip_accents(q_l)

    req_attrs: list[str] = []
    for rule in ATTRIBUTE_RULES:
        if _matches_any_pattern(rule.query_patterns, q_l, q_un):
            req_attrs.append(rule.key)

    req_units: list[str] = []
    for urule in CURRENCY_UNIT_RULES:
        if _matches_any_pattern(urule.query_patterns, q_l, q_un):
            req_units.append(urule.code)

    # If a currency unit is requested, ensure `price_cost` is also tracked
    if req_units and "price_cost" not in req_attrs:
        req_attrs.append("price_cost")

    # Meta-summary commands should never trigger strict slot refusal
    if clean_q.startswith("/") or any(
        kw in q_l for kw in ("tóm tắt", "tổng quan", "nội dung chính", "overview", "summarize", "summary of")
    ):
        if not req_units:
            req_attrs = []

    from core.claim_semantics import dataset_splits

    cond_ents = _extract_condition_entities(clean_q)
    return QuerySlotSpec(
        query=clean_q,
        requested_attributes=tuple(dict.fromkeys(req_attrs)),
        requested_units=tuple(dict.fromkeys(req_units)),
        required_condition_entities=cond_ents,
        required_splits=tuple(sorted(dataset_splits(clean_q))),
    )


def _collect_text_blob(
    claims: Iterable[Any] | None,
    source_units: Iterable[Any] | None,
) -> tuple[str, str]:
    """Build combined lowercased + accent-stripped text from claims and supporting source units."""
    parts: list[str] = []
    for c in claims or ():
        if isinstance(c, Mapping):
            txt = str(c.get("text") or c.get("claim_text") or c.get("claim") or "").strip()
        else:
            txt = str(c or "").strip()
        if txt:
            parts.append(txt)
    for u in source_units or ():
        if isinstance(u, Mapping):
            txt = str(u.get("text") or u.get("content") or u.get("quote") or "").strip()
        else:
            txt = str(getattr(u, "text", "") or getattr(u, "quote", "") or u or "").strip()
        if txt:
            parts.append(txt)
    joined = _norm_ws(" ".join(parts))
    low = joined.lower()
    return low, _strip_accents(low)


def _has_percentage_point_evidence(text_l: str, text_un: str, *, query_asks_diff: bool) -> bool:
    """
    Check whether text supports a percentage-point (`pp`) question:
      - Explicit `pp` / `percentage point` / `điểm phần trăm` marker, OR
      - When the query explicitly asks to compute a difference between two percentages (e.g.
        "compute by how many percentage points TD3 exceeds DJIA"), at least two distinct percentage
        values are present in the evidence so a derived difference can be verified/computed.
    """
    rule = ATTRIBUTE_RULE_MAP["percentage_point"]
    if _matches_any_pattern(rule.evidence_patterns, text_l, text_un):
        return True
    if query_asks_diff:
        pct_vals = re.findall(r"\b\d+(?:[.,]\d+)?\s*%", text_l)
        if len(set(pct_vals)) >= 2:
            return True
    return False


def _detect_observed_attributes(text_l: str, text_un: str) -> list[str]:
    observed: list[str] = []
    for rule in ATTRIBUTE_RULES:
        if rule.key == "percentage_point":
            if _matches_any_pattern(rule.evidence_patterns, text_l, text_un):
                observed.append(rule.key)
            continue
        if _matches_any_pattern(rule.evidence_patterns, text_l, text_un):
            observed.append(rule.key)
    return observed


def _entity_present_in_text(entity: str, text_l: str) -> bool:
    el = entity.strip().lower()
    if not el:
        return True
    return bool(re.search(rf"(?<![a-z0-9]){re.escape(el)}(?![a-z0-9])", text_l))


def assess_answerability(
    query: str,
    claims: Iterable[Any] | None = None,
    source_units: Iterable[Any] | None = None,
    *,
    extra_corpus_texts: Iterable[str] | None = None,
) -> AnswerabilityAssessment:
    """
    Verify whether the provided `claims` + `source_units` actually contain the requested
    attributes, currency units, and strict condition entities from `query`.

    Note on `claims` vs `source_units`:
      - When `claims` are supplied, we check BOTH the claims and the supporting `source_units`
        so a faithful claim citing a relevant table/passage passes cleanly, while a claim like
        "Model achieves 84.6% accuracy" against a source that only mentions accuracy fails a
        "purchase price in EUR" query.
      - When `extra_corpus_texts` is supplied (e.g. full cached PDF pages for abstention review),
        it is merged into the evidence check to decide whether the attribute exists anywhere in
        the document.
    """
    slots = extract_query_slots(query)
    if not slots.has_strict_slots:
        return AnswerabilityAssessment(is_answerable=True, slots=slots)

    claims_list = list(claims or ())
    units_list = list(source_units or ())
    extra_list = [{"text": t} for t in (extra_corpus_texts or ()) if isinstance(t, str) and t.strip()]

    # Primary check pool: claims + active source_units (+ optional extra full-doc text)
    text_l, text_un = _collect_text_blob(claims_list, [*units_list, *extra_list])
    evidence_l, evidence_un = _collect_text_blob([], [*units_list, *extra_list])
    claims_l, claims_un = _collect_text_blob(claims_list, []) if claims_list else ("", "")

    observed = _detect_observed_attributes(text_l, text_un)
    q_l = slots.query.lower()
    has_multi_entity_compare_cue = bool(
        re.search(
            r"(?:\b(?:compare|contrast|versus|vs\.?|what\s+about)\b|"
            r"\b(?:so\s+sánh|đối\s+chiếu|còn\s+(?:trên|ở|với))\b|"
            r"\([^)]*(?:method\s+[a-z0-9]|phương\s+pháp\s+[a-z0-9]|model\s+[a-z0-9]|mô\s+hình\s+[a-z0-9])[^)]*,[^)]*(?:điểm\s*phần\s*trăm|percentage\s*points?|\bpp\b)[^)]*\))",
            q_l,
            re.IGNORECASE,
        )
    )
    query_asks_diff = bool(
        re.search(
            r"(?:compute|calculate|difference|exceeds?|higher\s+than|lower\s+than|more\s+than|by\s+how\s+many|"
            r"tính|chênh\s*lệch|hơn\s*bao\s*nhiêu|cao\s*hơn|thấp\s*hơn|tăng\s*bao\s*nhiêu)",
            q_l,
            re.IGNORECASE,
        )
        or ("percentage_point" in slots.requested_attributes and has_multi_entity_compare_cue)
    )

    matched_attrs: list[str] = []
    missing_attrs: list[str] = []
    for attr_key in slots.requested_attributes:
        rule = ATTRIBUTE_RULE_MAP[attr_key]
        if attr_key == "percentage_point":
            ok = _has_percentage_point_evidence(text_l, text_un, query_asks_diff=query_asks_diff)
            # If claims were produced and the query specifically contrasts `%` vs `pp` without a diff
            # request, verify the claim/evidence does not silently pass a bare single `%` as `pp`.
            if ok and claims_list and not query_asks_diff:
                if not _matches_any_pattern(rule.evidence_patterns, text_l, text_un):
                    ok = False
        elif attr_key in {"power_draw", "page_throughput", "survival_rate", "dosage"}:
            # The proposed answer cannot establish an attribute missing from the sources.
            ok = _matches_any_pattern(rule.evidence_patterns, evidence_l, evidence_un)
        else:
            ok = _matches_any_pattern(rule.evidence_patterns, text_l, text_un)
            # Avoid confusing "cost function" / "computational cost" / "training cost" (non-monetary)
            # with a purchase price when the query specifically asks for purchase price / currency.
            if ok and attr_key == "price_cost" and slots.requested_units:
                # Must also have monetary or explicit price signal, not just "computational cost"
                has_monetary_or_price = bool(
                    re.search(
                        r"(?:€|\$|£|¥|\beuro(?:s)?\b|\beur\b|\busd\b|\bdollar(?:s)?\b|\bvnd\b|\bvnđ\b|\bgbp\b|\bjpy\b|"
                        r"\b(?:purchase|selling|retail|unit|subscription|license)\s+price\b|\bprice\b|\bgiá\s*(?:mua|bán|tiền|thành)\b)",
                        text_l,
                        re.IGNORECASE,
                    )
                )
                if not has_monetary_or_price:
                    ok = False
            # If claims exist and the source has BOTH e.g. revenue AND profit, ensure the selected
            # claim itself (not just an unrelated sentence in the chunk) mentions the requested attr
            # when claims ONLY mention a conflicting sibling attribute (e.g. revenue vs profit,
            # accuracy vs sensitivity).
            if ok and claims_list and attr_key in {"revenue", "profit", "sensitivity_recall", "specificity", "accuracy"}:
                claim_has_req = _matches_any_pattern(rule.evidence_patterns, claims_l, claims_un)
                if not claim_has_req:
                    # Allow if claim is a table/numeric snippet linked to a unit containing the header,
                    # UNLESS claim explicitly names ONLY a competing sibling attribute.
                    sibling_map = {
                        "profit": ("revenue",),
                        "revenue": ("profit",),
                        "sensitivity_recall": ("accuracy", "specificity"),
                        "specificity": ("accuracy", "sensitivity_recall"),
                        "accuracy": ("sensitivity_recall", "specificity"),
                    }
                    siblings = sibling_map.get(attr_key, ())
                    claim_has_sibling = any(
                        _matches_any_pattern(ATTRIBUTE_RULE_MAP[s].evidence_patterns, claims_l, claims_un)
                        for s in siblings
                    )
                    if claim_has_sibling:
                        ok = False

        if ok:
            matched_attrs.append(attr_key)
        else:
            missing_attrs.append(attr_key)

    matched_units: list[str] = []
    missing_units: list[str] = []
    for ucode in slots.requested_units:
        urule = UNIT_RULE_MAP[ucode]
        if _matches_any_pattern(urule.evidence_patterns, text_l, text_un):
            matched_units.append(ucode)
        else:
            missing_units.append(ucode)

    matched_conds: list[str] = []
    missing_conds: list[str] = []
    _FUTURE_ONLY_RE = re.compile(
        r"\b(?:future|planned|under\s+construction|will\s+(?:join|begin|start|be\s+reported)|"
        r"efforts?\s+are\s+under\s+way|upcoming|expected\s+to)\b",
        re.IGNORECASE,
    )
    if slots.required_splits:
        from core.claim_semantics import dataset_splits
        available = dataset_splits(claims_l if claims_list else text_l)
        for split in slots.required_splits:
            (matched_conds if split in available else missing_conds).append(split)
    for ent in slots.required_condition_entities:
        if claims_list and _entity_present_in_text(ent, claims_l):
            matched_conds.append(ent)
            continue
        if not _entity_present_in_text(ent, text_l):
            missing_conds.append(ent)
            continue
        # Entity appears somewhere in retrieved units but NOT in any extracted claim:
        # require at least one concrete (non-future-only) sentence mentioning the entity with a numeric/metric signal
        # or co-occurring in the same sentence as the queried measurement.
        concrete_hit = False
        for u in [*units_list, *extra_list]:
            u_txt = str(u.get("text") or u.get("content") or u.get("quote") or "") if isinstance(u, Mapping) else str(u or "")
            if not _entity_present_in_text(ent, u_txt.lower()):
                continue
            for sent in re.split(r"(?<=[.!?])\s+|\n+", u_txt):
                sl = sent.lower()
                if not _entity_present_in_text(ent, sl):
                    continue
                if _FUTURE_ONLY_RE.search(sl) and not re.search(r"\b\d+(?:[.,]\d+)?\s*(?:%|ms|s|hz|snr|bleu|f1|pp|eur|usd)\b", sl):
                    continue
                if re.search(r"\d", sl) or not claims_list:
                    concrete_hit = True
                    break
            if concrete_hit:
                break
        if concrete_hit:
            matched_conds.append(ent)
        else:
            missing_conds.append(ent)

    is_answerable = not (missing_attrs or missing_units or missing_conds)
    if is_answerable:
        return AnswerabilityAssessment(
            is_answerable=True,
            slots=slots,
            matched_attributes=matched_attrs,
            matched_units=matched_units,
            matched_conditions=matched_conds,
            observed_attributes=observed,
        )

    # Compose clear mismatch explanation & targeted retry query
    missing_parts: list[str] = []
    retry_tokens: list[str] = []
    for k in missing_attrs:
        r = ATTRIBUTE_RULE_MAP[k]
        missing_parts.append(f"{r.label_vi} ({k})")
        retry_tokens.extend(r.retry_keywords[:3])
    for u in missing_units:
        ur = UNIT_RULE_MAP[u]
        missing_parts.append(f"đơn vị {ur.label_vi}")
        retry_tokens.extend(ur.retry_keywords[:2])
    for c in missing_conds:
        missing_parts.append(f"thực thể/điều kiện '{c}'")
        retry_tokens.append(c)

    obs_str = ", ".join(ATTRIBUTE_RULE_MAP[k].label_vi for k in observed if k in ATTRIBUTE_RULE_MAP)
    if obs_str:
        reason = (
            f"Bằng chứng hiện tại chỉ đề cập {obs_str}, chưa cung cấp thông tin được hỏi về "
            f"{', '.join(missing_parts)}."
        )
    else:
        reason = f"Bằng chứng hiện tại chưa cung cấp thông tin được hỏi về {', '.join(missing_parts)}."

    dedup_retry = list(dict.fromkeys(t for t in retry_tokens if t))
    targeted_q = f"{slots.query} {' '.join(dedup_retry[:6])}".strip()

    return AnswerabilityAssessment(
        is_answerable=False,
        slots=slots,
        matched_attributes=matched_attrs,
        missing_attributes=missing_attrs,
        matched_units=matched_units,
        missing_units=missing_units,
        matched_conditions=matched_conds,
        missing_conditions=missing_conds,
        observed_attributes=observed,
        mismatch_reason=reason,
        targeted_retry_query=targeted_q,
    )


def build_missing_attribute_gap(query: str, assessment: AnswerabilityAssessment) -> dict[str, Any]:
    """Construct a structured EvidenceGap dict for Hub / Peer-Negotiation targeted re-retrieval."""
    tags: list[str] = []
    if assessment.missing_attributes:
        tags.append("missing_attributes=" + ",".join(assessment.missing_attributes))
    if assessment.missing_units:
        tags.append("missing_units=" + ",".join(assessment.missing_units))
    if assessment.missing_conditions:
        tags.append("missing_conditions=" + ",".join(assessment.missing_conditions))
    aspect = "; ".join(tags) if tags else (assessment.mismatch_reason or query)
    return {
        "missing_aspect": f"answerability_mismatch: {aspect}",
        "suggested_query": assessment.targeted_retry_query or query,
        "gap_type": "missing_attribute",
        "missing_attributes": list(assessment.missing_attributes),
        "missing_units": list(assessment.missing_units),
        "missing_conditions": list(assessment.missing_conditions),
        "observed_attributes": list(assessment.observed_attributes),
    }


def build_attribute_refusal_message(
    query: str,
    assessment: AnswerabilityAssessment,
    answer_language: str | None = None,
) -> str:
    """Build a clear, honest refusal message stating exactly which requested attribute/unit is absent."""
    lang = normalize_language_code(answer_language) or detect_language(query, default="vi")
    if lang == "en":
        items: list[str] = []
        for k in assessment.missing_attributes:
            items.append(ATTRIBUTE_RULE_MAP[k].label_en)
        for u in assessment.missing_units:
            items.append(UNIT_RULE_MAP[u].label_en)
        for c in assessment.missing_conditions:
            items.append(f"'{c}'")
        target_str = ", ".join(dict.fromkeys(items)) or "the requested attribute"
        obs_items = [ATTRIBUTE_RULE_MAP[k].label_en for k in assessment.observed_attributes if k in ATTRIBUTE_RULE_MAP]
        obs_clause = (
            f" The retrieved passages only report {', '.join(obs_items)}."
            if obs_items
            else ""
        )
        return (
            f"Based on the selected documents, the requested information about **{target_str}** "
            f"**is not mentioned in the provided sources**.{obs_clause}"
        )

    items_vi: list[str] = []
    for k in assessment.missing_attributes:
        items_vi.append(ATTRIBUTE_RULE_MAP[k].label_vi)
    for u in assessment.missing_units:
        items_vi.append(UNIT_RULE_MAP[u].label_vi)
    for c in assessment.missing_conditions:
        items_vi.append(f"'{c}'")
    target_str_vi = ", ".join(dict.fromkeys(items_vi)) or "thông tin được hỏi"
    obs_vi = [ATTRIBUTE_RULE_MAP[k].label_vi for k in assessment.observed_attributes if k in ATTRIBUTE_RULE_MAP]
    obs_clause_vi = (
        f" Các đoạn nguồn hiện có chỉ đề cập {', '.join(obs_vi)}."
        if obs_vi
        else ""
    )
    return (
        f"Dựa trên các tài liệu được cung cấp, tài liệu **không cung cấp thông tin về {target_str_vi}** "
        f"(thông tin được hỏi **hoàn toàn không được đề cập**).{obs_clause_vi}"
    )
