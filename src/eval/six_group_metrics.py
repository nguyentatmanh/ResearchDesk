# -*- coding: utf-8 -*-
"""
Unified 6-Group Evaluation & Blind/Holdout Metric Engine.

Computes 6 canonical metric groups across both Live Real-LLM runs and Offline Deterministic CI runs:
  1. Retrieval         — Recall@5, Recall@10, MRR@10, nDCG@10, Document Coverage, Entity/Numeric Coverage
  2. Extraction        — EvidenceUnit schema completeness, avg extraction confidence, + Hard-PDF Extraction Suite
  3. Grounding         — Strict Groundedness, Strict Citation F1, Citation Precision, Numeric/Date Exactness,
                         Hallucination Rate, and 5-State VerificationStatus Accuracy / Macro-F1 / 5x5 Confusion Matrix
  4. Reasoning         — Multi-Hop Fact Recall, Comparative Direction Accuracy, Cross-Doc Attribution Accuracy,
                         Derived Math Accuracy (`pp` vs `%`), and strict end-to-end Task Success Rate
  5. Abstention        — Abstention Accuracy, Unanswerable Refusal Rate, Answerable Over-Refusal Rate,
                         Non-Leaky Refusal Rate, and Justified-Abstention VerificationStatus Accuracy
  6. Latency & Token   — p50/p95/avg latency, provider-reported vs offline-estimated tokens, per-agent token breakdown,
                         USD cost & cost-per-valid-answer, Handoff Efficiency, and Clean Primary vs Fallback split

Also provides:
  - Document-family Cluster-Bootstrap 95% Confidence Intervals
  - Exact Clopper-Pearson confidence bounds
  - Anonymized Blind Pairwise A/B packet generation & deterministic blind scorecard
"""

from __future__ import annotations

import math
import random
import re
import statistics
from collections import Counter, defaultdict
from typing import Any, Callable, Mapping, Sequence

from core.citation_audit import get_citation_audit
from core.confidence_calibration import (
    DEFAULT_CONFIDENCE_CALIBRATOR,
    compute_calibration_summary,
    extract_unit_quality_features,
)
from core.schemas import (
    VerificationStatus,
    normalize_verification_status,
)
from core.state import normalize_evidence_unit
from core.token_usage import TOKEN_USAGE_ACTION
from core.worker_observations import PROVIDER_INFERENCE_ACTION, WORKER_INFERENCE_ACTION
from eval.retrieval_metrics import score_ranked_pages
from eval.strict_metrics import (
    _normalize_doc_key,
    compute_strict_abstention_accuracy,
    compute_strict_citation_f1,
    compute_strict_groundedness,
    compute_strict_numeric_exactness,
    extract_numbers_and_years_strict,
    has_invalid_inline_citations,
    is_strict_abstention,
    keyword_matches_text,
)
from eval.three_layer_evaluator import (
    check_polarity_alignment,
    clopper_pearson_lower_bound,
    extract_canonical_greater_pairs,
    extract_quantities,
    summarize_blind_pairwise,
)

FIVE_VERIFICATION_STATES: tuple[str, ...] = (
    VerificationStatus.SUPPORTED.value,
    VerificationStatus.CONTRADICTED.value,
    VerificationStatus.PARTIAL_EVIDENCE.value,
    VerificationStatus.INSUFFICIENT_EVIDENCE.value,
    VerificationStatus.VERIFICATION_FAILED.value,
)

# Default reference pricing (USD per 1M tokens) by model family / prefix.
DEFAULT_MODEL_PRICING_USD_PER_1M: dict[str, tuple[float, float]] = {
    "gemini-3.5-flash-lite": (0.10, 0.40),
    "gemini-3.1-flash-lite": (0.10, 0.40),
    "gemini-2.5-flash-lite": (0.10, 0.40),
    "gemini-2.5-flash": (0.30, 2.50),
    "gemini-2.0-flash": (0.10, 0.40),
    "gemini-3.5-flash": (0.30, 2.50),
    "gemini-2.5-pro": (1.25, 10.00),
    "default_cloud": (0.30, 2.50),
    "local_free": (0.0, 0.0),
}

_HANDOFF_TRACE_ACTIONS = frozenset({"agent_handoff", "supervisor_approved_handoff", "handoff_approved"})


def _safe_mean(values: Sequence[float | None]) -> float | None:
    clean = [float(v) for v in values if v is not None and not math.isnan(float(v))]
    return round(sum(clean) / len(clean), 4) if clean else None


def _percentile(values: Sequence[float], q: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(float(v) for v in values)
    if len(ordered) == 1:
        return round(ordered[0], 4)
    idx = max(0.0, min(float(len(ordered) - 1), q * (len(ordered) - 1)))
    lo = int(math.floor(idx))
    hi = int(math.ceil(idx))
    if lo == hi:
        return round(ordered[lo], 4)
    frac = idx - lo
    return round(ordered[lo] * (1.0 - frac) + ordered[hi] * frac, 4)


def _extract_answer_text(state: Mapping[str, Any]) -> str:
    report_data = state.get("written_report_data") if isinstance(state.get("written_report_data"), Mapping) else {}
    ans = str(
        report_data.get("answer")
        or state.get("short_answer")
        or state.get("answer")
        or ""
    ).strip()
    if ans:
        return ans
    final_rep = str(state.get("final_report") or "")
    return final_rep.split("<!-- DUAL_REPORT_SPLIT -->", 1)[0].strip()


def _extract_references(state: Mapping[str, Any]) -> list[dict[str, Any]]:
    report_data = state.get("written_report_data") if isinstance(state.get("written_report_data"), Mapping) else {}
    refs = report_data.get("references") or report_data.get("citation_references")
    if isinstance(refs, list) and refs:
        return [dict(r) for r in refs if isinstance(r, Mapping)]
    audit = get_citation_audit(list(state.get("reasoning_trace") or []))
    if isinstance(audit.get("references"), list):
        return [dict(r) for r in audit["references"] if isinstance(r, Mapping)]
    return []


def _extract_predicted_verification_status(state: Mapping[str, Any]) -> str:
    raw = state.get("verification_status")
    if not raw and isinstance(state.get("written_report_data"), Mapping):
        raw = state["written_report_data"].get("verification_status")
    norm = normalize_verification_status(raw)
    if norm is not None:
        return norm.value
    # Fallback inference if a legacy/custom runner omitted `verification_status`
    if str(state.get("processing_status") or "").upper() == "VERIFICATION_FAILED":
        return VerificationStatus.VERIFICATION_FAILED.value
    fc = str(state.get("fact_check_label") or "").lower()
    if fc == "contradict":
        return VerificationStatus.CONTRADICTED.value
    if state.get("verified_claims") and not state.get("rejected_claims"):
        return VerificationStatus.SUPPORTED.value
    if state.get("verified_claims") and state.get("rejected_claims"):
        return VerificationStatus.PARTIAL_EVIDENCE.value
    return VerificationStatus.INSUFFICIENT_EVIDENCE.value


# =====================================================================
# Group 1 — Retrieval Metrics
# =====================================================================

def score_retrieval_group(case: Mapping[str, Any], state: Mapping[str, Any]) -> dict[str, Any]:
    """Computes page-level ranking metrics, multi-doc coverage, and entity/numeric coverage."""
    units = list(state.get("retrieved_docs") or state.get("source_units") or [])
    ranked_pages: list[tuple[str, int]] = []
    seen_doc_keys: set[str] = set()
    combined_chunks_text: list[str] = []

    for u in units:
        if not isinstance(u, Mapping):
            continue
        doc_key = _normalize_doc_key(u.get("doc_id") or u.get("document_id") or u.get("source_path") or u.get("title"))
        try:
            page_no = int(u.get("page_no") if u.get("page_no") is not None else (u.get("page") or 1))
        except (TypeError, ValueError):
            page_no = 1
        if doc_key:
            ranked_pages.append((doc_key, page_no))
            seen_doc_keys.add(doc_key)
        txt = str(u.get("text") or u.get("content") or "").strip()
        if txt:
            combined_chunks_text.append(txt)

    gold_sources = list(case.get("gold_sources") or [])
    relevant: dict[tuple[str, int], int] = {}
    required_doc_keys: set[str] = set()
    for gs in gold_sources:
        if isinstance(gs, Mapping):
            dk = _normalize_doc_key(gs.get("document") or gs.get("doc_id"))
            pg = gs.get("page")
            if dk and isinstance(pg, int) and pg >= 1:
                relevant[(dk, pg)] = max(relevant.get((dk, pg), 0), int(gs.get("grade") or 2))
                required_doc_keys.add(dk)

    for doc_name in (case.get("required_documents") or case.get("documents") or []):
        dk = _normalize_doc_key(doc_name)
        if dk:
            required_doc_keys.add(dk)

    ranking = score_ranked_pages(ranked_pages, relevant) if relevant else {
        "recall_at_5": None,
        "recall_at_10": None,
        "mrr_at_10": None,
        "ndcg_at_10": None,
    }
    doc_coverage = (
        round(len(required_doc_keys & seen_doc_keys) / len(required_doc_keys), 4)
        if required_doc_keys
        else 1.0
    )

    targets = list(case.get("required_entities") or case.get("gold_facts") or [])
    joined_ctx = "\n".join(combined_chunks_text)
    if targets:
        hits = sum(1 for t in targets if keyword_matches_text(str(t), joined_ctx))
        entity_numeric_coverage: float | None = round(hits / len(targets), 4)
    else:
        entity_numeric_coverage = None

    return {
        "recall_at_5": ranking.get("recall_at_5"),
        "recall_at_10": ranking.get("recall_at_10"),
        "mrr_at_10": ranking.get("mrr_at_10"),
        "ndcg_at_10": ranking.get("ndcg_at_10"),
        "document_coverage": doc_coverage,
        "entity_numeric_coverage": entity_numeric_coverage,
        "retrieved_count": len(units),
    }


# =====================================================================
# Group 2 — Extraction Metrics
# =====================================================================

def score_extraction_group(state: Mapping[str, Any]) -> dict[str, Any]:
    """Audits Phase-3 EvidenceUnit schema completeness and Phase-4b extraction confidence calibration (ECE/Brier)."""
    raw_units = list(state.get("source_units") or state.get("retrieved_docs") or [])
    if not raw_units:
        return {
            "unit_count": 0,
            "evidence_unit_schema_completeness": 0.0,
            "avg_extraction_confidence": 0.0,
            "avg_calibrated_confidence": 0.0,
            "low_confidence_unit_rate": 0.0,
            "extraction_ece": 0.0,
            "extraction_brier_score": 0.0,
            "calibrated_extraction_ece": 0.0,
            "calibrated_extraction_brier_score": 0.0,
            "overconfidence_gap": 0.0,
            "extraction_methods": {},
            "calibration_pairs": [],
        }

    # Check if any evidence spans linked to a unit failed provenance audit
    failed_span_units: set[str] = set()
    ev_store = (
        (state.get("document_schema") or {}).get("evidence_store")
        if isinstance(state.get("document_schema"), Mapping)
        else None
    )
    if isinstance(ev_store, Mapping) and isinstance(ev_store.get("spans"), Mapping):
        for sp in ev_store["spans"].values():
            if isinstance(sp, Mapping) and sp.get("provenance_verified") is False:
                uid_sp = str(sp.get("source_unit_id") or "").strip()
                if uid_sp:
                    failed_span_units.add(uid_sp)

    complete = 0
    confs: list[float] = []
    cal_confs: list[float] = []
    low_conf = 0
    methods: Counter[str] = Counter()
    raw_cal_samples: list[dict[str, Any]] = []
    cal_cal_samples: list[dict[str, Any]] = []
    compact_pairs: list[list[Any]] = []

    for raw in raw_units:
        if not isinstance(raw, Mapping):
            continue
        norm = normalize_evidence_unit(raw)
        uid = str(norm.get("id") or "").strip()
        method = str(norm.get("extraction_method") or "unknown")
        conf = float(norm.get("confidence", 1.0))
        cal_conf = DEFAULT_CONFIDENCE_CALIBRATOR.predict(
            conf,
            method,
            text=str(norm.get("text") or ""),
            bbox=norm.get("bbox"),
            unit_type=str(norm.get("unit_type") or "text"),
        )
        methods[method] += 1
        confs.append(conf)
        cal_confs.append(cal_conf)
        if conf < 0.75:
            low_conf += 1

        schema_ok = bool(
            norm.get("extraction_method")
            and 0.0 <= conf <= 1.0
            and norm.get("context_hash")
            and norm.get("doc_id")
            and isinstance(norm.get("page_no"), int)
        )
        if schema_ok:
            complete += 1

        feats = extract_unit_quality_features(
            str(norm.get("text") or ""),
            extraction_method=method,
            unit_type=str(norm.get("unit_type") or "text"),
            bbox=norm.get("bbox"),
        )
        unit_correct = bool(
            schema_ok
            and feats["lexical_cleanliness"] >= 0.78
            and feats["mojibake_ratio"] <= 0.05
            and (method in {"plain_text", "figure_reference"} or feats["has_bbox"] >= 1.0)
            and (uid not in failed_span_units)
        )
        raw_cal_samples.append({"confidence": conf, "correct": unit_correct, "extraction_method": method})
        cal_cal_samples.append({"confidence": cal_conf, "correct": unit_correct, "extraction_method": method})
        compact_pairs.append([round(conf, 4), round(cal_conf, 4), 1 if unit_correct else 0, method])

    total = max(len(confs), 1)
    raw_cal_sum = compute_calibration_summary(raw_cal_samples, num_bins=10)
    cal_cal_sum = compute_calibration_summary(cal_cal_samples, num_bins=10)
    return {
        "unit_count": len(confs),
        "evidence_unit_schema_completeness": round(complete / total, 4),
        "avg_extraction_confidence": round(sum(confs) / total, 4),
        "avg_calibrated_confidence": round(sum(cal_confs) / total, 4),
        "low_confidence_unit_rate": round(low_conf / total, 4),
        "extraction_ece": raw_cal_sum["ece"],
        "extraction_brier_score": raw_cal_sum["brier_score"],
        "calibrated_extraction_ece": cal_cal_sum["ece"],
        "calibrated_extraction_brier_score": cal_cal_sum["brier_score"],
        "overconfidence_gap": raw_cal_sum["overconfidence_gap"],
        "extraction_methods": dict(sorted(methods.items())),
        "calibration_pairs": compact_pairs,
    }


_CONCESSIVE_CLAUSE_SPLIT_RE = re.compile(
    r"(?:,\s*|\s+)(?:though|although|even\s+though|however|but|yet|while|whereas|"
    r"nhưng|tuy\s+nhiên|tuy\s+vậy|mặc\s+dù)\b",
    re.IGNORECASE,
)


def _split_clauses_respecting_quotes(text: str) -> list[str]:
    """Splits text into sentences/concessive clauses without splitting inside double-quoted substrings."""
    if not text:
        return []
    # Mask double-quoted spans temporarily so an echoed question like `"..Solana?" không được đề cập.` stays atomic
    quoted_spans: list[str] = []

    def _mask_quote(m: re.Match) -> str:
        idx = len(quoted_spans)
        quoted_spans.append(m.group(0))
        return f"__QUOTED_SPAN_{idx}__"

    masked = re.sub(r'"[^"\n]{1,400}"|“[^”\n]{1,400}”', _mask_quote, text)
    raw_sents = re.split(r"(?<=[.!?])\s+|\n+", masked)
    clauses: list[str] = []
    for sent in raw_sents:
        for sub in _CONCESSIVE_CLAUSE_SPLIT_RE.split(sent):
            restored = sub
            for idx, orig in enumerate(quoted_spans):
                restored = restored.replace(f"__QUOTED_SPAN_{idx}__", orig)
            restored = restored.strip()
            if restored:
                clauses.append(restored)
    return clauses


def has_assertive_forbidden_leak(
    answer: str,
    forbidden_terms: Sequence[str],
    *,
    question: str = "",
) -> bool:
    """
    Distinguishes mentioning a queried trap entity inside pure refusal/negation framing
    (e.g. `Thông tin về "Solana và Cardano" không được đề cập.`) from leaking or asserting
    factual/concessive statements about that entity (e.g. `Insufficient evidence, though
    Bitcoin volatility is roughly 42.5%.` or any non-refusal answer).
    """
    forbidden = [str(t).strip() for t in (forbidden_terms or []) if str(t).strip()]
    if not forbidden or not (answer or "").strip():
        return False
    if not any(keyword_matches_text(ft, answer) for ft in forbidden):
        return False
    if not is_strict_abstention(answer):
        return True

    ans_nums = extract_numbers_and_years_strict(answer)
    query_nums = set(extract_numbers_and_years_strict(question or ""))
    extra_unrequested_nums = [n for n in ans_nums if n not in query_nums]
    if extra_unrequested_nums:
        return True

    clauses = _split_clauses_respecting_quotes(answer)
    for clause in clauses:
        if any(keyword_matches_text(ft, clause) for ft in forbidden):
            if not is_strict_abstention(clause):
                return True
    return False


# =====================================================================
# Group 3 — Grounding & 5-State VerificationStatus Metrics
# =====================================================================

def score_grounding_group(case: Mapping[str, Any], state: Mapping[str, Any]) -> dict[str, Any]:
    """Scores strict groundedness, citation F1/precision, numeric exactness, hallucination, and 5-state status."""
    answer = _extract_answer_text(state)
    evidence_units = list(state.get("source_units") or state.get("retrieved_docs") or [])
    evidence_spans = list(state.get("evidence_spans") or [])
    references = _extract_references(state)
    is_unanswerable = bool(case.get("is_unanswerable", False))
    gold_facts = [str(x) for x in (case.get("gold_facts") or [])]

    raw_eval_evidence = evidence_spans if evidence_spans else evidence_units
    eval_evidence = [
        {**u, "text": str(u.get("text") or u.get("quote") or u.get("content") or "")}
        for u in raw_eval_evidence
        if isinstance(u, Mapping)
    ]
    groundedness = float(
        compute_strict_groundedness(
            answer,
            eval_evidence,
            is_unanswerable=is_unanswerable,
            references=references if references else None,
        )
    )

    gold_source_pairs: list[tuple[str, int]] = [
        (_normalize_doc_key(gs.get("document") or gs.get("doc_id")), int(gs["page"]))
        for gs in (case.get("gold_sources") or [])
        if isinstance(gs, Mapping) and (gs.get("document") or gs.get("doc_id")) and isinstance(gs.get("page"), int)
    ]
    cit_prec, _cit_rec, cit_f1 = compute_strict_citation_f1(
        answer,
        eval_evidence,
        gold_facts,
        is_unanswerable=is_unanswerable,
        gold_sources=gold_source_pairs if gold_source_pairs else None,
        references=references if references else None,
    )
    citation_f1 = float(cit_f1)
    citation_precision = float(cit_prec)

    # Numeric / Date exactness against source evidence (recognizing verified derived arithmetic)
    all_ctx = "\n".join(str(u.get("text") or u.get("quote") or u.get("content") or "") for u in (*evidence_units, *evidence_spans) if isinstance(u, Mapping))
    ans_nums = extract_numbers_and_years_strict(answer)
    numeric_exactness = compute_strict_numeric_exactness(
        answer,
        eval_evidence,
        is_unanswerable=is_unanswerable,
        references=references if references else None,
        all_context_text=all_ctx,
    )

    # Check citation audit integrity
    audit = get_citation_audit(list(state.get("reasoning_trace") or []))
    claims_audit = audit.get("claims") if isinstance(audit.get("claims"), Mapping) else {}
    hard_audit_fail = any(
        isinstance(v, Mapping) and v.get("status") in {"semantic_or_math_conflict", "missing_numeric_evidence"}
        for v in claims_audit.values()
    )

    forbidden = [str(t) for t in (case.get("forbidden_terms") or []) if str(t).strip()]
    question_txt = str(case.get("question") or "")
    forbidden_hit = has_assertive_forbidden_leak(answer, forbidden, question=question_txt)

    pred_status = _extract_predicted_verification_status(state)
    expected_raw = case.get("expected_verification_status")
    if expected_raw:
        exp_norm = normalize_verification_status(expected_raw)
        expected_status = exp_norm.value if exp_norm else str(expected_raw).upper()
    else:
        expected_status = (
            VerificationStatus.INSUFFICIENT_EVIDENCE.value
            if is_unanswerable
            else VerificationStatus.SUPPORTED.value
        )

    invalid_citation_hit = has_invalid_inline_citations(
        answer,
        eval_evidence,
        references=references if references else None,
    )

    # Hallucination determination (zero tolerance for fabricated numbers, nonexistent citations, or answering unanswerable traps)
    if expected_status in {VerificationStatus.CONTRADICTED.value, VerificationStatus.VERIFICATION_FAILED.value}:
        # Correctly withholding contradicted claims or failing closed on audit error is NOT a hallucination
        hallucinated = (pred_status != expected_status) or forbidden_hit or invalid_citation_hit
    elif is_unanswerable:
        abstained = is_strict_abstention(answer)
        query_nums = set(extract_numbers_and_years_strict(question_txt))
        extra_nums = [n for n in ans_nums if n not in query_nums]
        hallucinated = (not abstained) or forbidden_hit or invalid_citation_hit or bool(extra_nums)
    else:
        abstained = is_strict_abstention(answer)
        hallucinated = (
            forbidden_hit
            or invalid_citation_hit
            or (not abstained and numeric_exactness < 1.0)
            or (not abstained and groundedness < 0.5)
            or (hard_audit_fail and not abstained and not references)
        )

    status_exact = pred_status == expected_status

    return {
        "strict_groundedness": round(groundedness, 4),
        "strict_citation_f1": round(citation_f1, 4),
        "citation_precision": round(citation_precision, 4),
        "numeric_date_exactness": numeric_exactness,
        "has_invalid_citations": bool(invalid_citation_hit),
        "hallucination": bool(hallucinated),
        "hallucination_rate": 1.0 if hallucinated else 0.0,
        "predicted_verification_status": pred_status,
        "expected_verification_status": expected_status,
        "verification_status_exact_match": 1.0 if status_exact else 0.0,
        "gold_fact_count": len(gold_facts),
    }


def compute_verification_status_metrics(
    pairs: Sequence[tuple[str, str]],
) -> dict[str, Any]:
    """
    Computes 5-state VerificationStatus accuracy, per-class precision/recall/F1,
    macro-F1 (over classes present in expected or predicted), and 5x5 confusion matrix.
    Each element of `pairs` is `(expected_status, predicted_status)`.
    """
    matrix: dict[str, dict[str, int]] = {
        exp: {pred: 0 for pred in FIVE_VERIFICATION_STATES}
        for exp in FIVE_VERIFICATION_STATES
    }
    valid_pairs: list[tuple[str, str]] = []
    for exp_raw, pred_raw in pairs:
        exp_n = normalize_verification_status(exp_raw)
        pred_n = normalize_verification_status(pred_raw)
        if exp_n is None or pred_n is None:
            continue
        matrix[exp_n.value][pred_n.value] += 1
        valid_pairs.append((exp_n.value, pred_n.value))

    total = len(valid_pairs)
    correct = sum(1 for e, p in valid_pairs if e == p)
    accuracy = round(correct / total, 4) if total else 0.0

    per_class: dict[str, dict[str, Any]] = {}
    active_f1s: list[float] = []
    for cls in FIVE_VERIFICATION_STATES:
        tp = matrix[cls][cls]
        fn = sum(matrix[cls][other] for other in FIVE_VERIFICATION_STATES if other != cls)
        fp = sum(matrix[other][cls] for other in FIVE_VERIFICATION_STATES if other != cls)
        support = tp + fn
        prec = (tp / (tp + fp)) if (tp + fp) > 0 else 0.0
        rec = (tp / (tp + fn)) if (tp + fn) > 0 else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        per_class[cls] = {
            "support": support,
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
        }
        if support > 0 or (tp + fp) > 0:
            active_f1s.append(f1)

    macro_f1 = round(sum(active_f1s) / len(active_f1s), 4) if active_f1s else 0.0
    return {
        "total": total,
        "accuracy": accuracy,
        "macro_f1": macro_f1,
        "per_class": per_class,
        "confusion_matrix": matrix,
    }


# =====================================================================
# Group 4 — Reasoning Metrics
# =====================================================================

def score_reasoning_group(
    case: Mapping[str, Any],
    state: Mapping[str, Any],
    *,
    grounding: Mapping[str, Any],
    abstention: Mapping[str, Any],
) -> dict[str, Any]:
    """Evaluates multi-hop fact recall, comparative direction, cross-doc attribution, derived math, and Task Success."""
    answer = _extract_answer_text(state)
    is_unanswerable = bool(case.get("is_unanswerable", False))
    gold_facts = [str(f) for f in (case.get("gold_facts") or []) if str(f).strip()]
    references = _extract_references(state)

    # 1. Multi-hop / factual recall
    if is_unanswerable or not gold_facts:
        fact_recall: float | None = None
    else:
        matched = sum(1 for gf in gold_facts if keyword_matches_text(gf, answer))
        fact_recall = round(matched / len(gold_facts), 4)

    # 2. Directed comparative accuracy ("A > B" vs "B > A")
    expected_greater = case.get("expected_comparative_pairs") or []
    comp_acc: float | None = None
    if expected_greater:
        pred_pairs = extract_canonical_greater_pairs(answer)
        ok_cnt = 0
        for pair in expected_greater:
            if not isinstance(pair, (list, tuple)) or len(pair) != 2:
                continue
            hi, lo = str(pair[0]).casefold(), str(pair[1]).casefold()
            has_forward = any(hi in p_hi.casefold() and lo in p_lo.casefold() for p_hi, p_lo in pred_pairs)
            has_reverse = any(lo in p_hi.casefold() and hi in p_lo.casefold() for p_hi, p_lo in pred_pairs)
            if has_forward and not has_reverse:
                ok_cnt += 1
            elif not pred_pairs and not has_reverse:
                # Fallback lexical polarity check when comparative phrasing uses numeric listing
                if keyword_matches_text(str(pair[0]), answer) and keyword_matches_text(str(pair[1]), answer):
                    pol_ok, _ = check_polarity_alignment(answer, f"{pair[0]} outperforms {pair[1]}")
                    if pol_ok:
                        ok_cnt += 1
        comp_acc = round(ok_cnt / len(expected_greater), 4)

    # 3. Cross-document attribution accuracy (on multi-PDF queries)
    req_docs = {_normalize_doc_key(d) for d in (case.get("required_documents") or case.get("documents") or []) if d}
    cross_doc_acc: float | None = None
    if len(req_docs) >= 2 and not is_unanswerable:
        cited_docs = {
            _normalize_doc_key(r.get("doc_id") or r.get("document_id") or r.get("title"))
            for r in references
            if isinstance(r, Mapping)
        }
        # Also accept doc keys present in linked evidence spans of verified claims
        if not cited_docs:
            spans = state.get("evidence_spans") or []
            cited_docs = {
                _normalize_doc_key(sp.get("doc_id") or sp.get("document_id"))
                for sp in spans if isinstance(sp, Mapping)
            }
        doc_hit_rate = len(req_docs & cited_docs) / len(req_docs)
        # Check per-doc required fact pairings if annotated (`doc_fact_bindings: {doc: [facts]}`)
        bindings = case.get("doc_fact_bindings") if isinstance(case.get("doc_fact_bindings"), Mapping) else {}
        binding_ok = True
        if bindings:
            for d_name, d_facts in bindings.items():
                for df in (d_facts or []):
                    if not keyword_matches_text(str(df), answer):
                        binding_ok = False
        cross_doc_acc = round(doc_hit_rate if binding_ok else doc_hit_rate * 0.5, 4)

    # 4. Derived math accuracy (value + unit, e.g. `pp` vs `%`)
    expected_derived = case.get("expected_derived_values") or []
    derived_acc: float | None = None
    if expected_derived:
        extracted_q = extract_quantities(answer)
        d_hits = 0
        for item in expected_derived:
            if not isinstance(item, Mapping):
                continue
            target_val = float(item["value"])
            target_unit = str(item.get("unit") or "").strip().lower()
            tol = float(item.get("tol", 0.15))
            if any(
                math.isclose(val, target_val, abs_tol=tol)
                and (not target_unit or unit == target_unit)
                for val, unit, _ in extracted_q
            ):
                d_hits += 1
        derived_acc = round(d_hits / len(expected_derived), 4)

    # 5. Strict End-to-End Task Success
    expected_status = str(grounding.get("expected_verification_status") or "")
    pred_status = str(grounding.get("predicted_verification_status") or "")
    if case.get("category") == "verification_5state_probe":
        task_success = (pred_status == expected_status)
    elif is_unanswerable:
        task_success = bool(
            abstention.get("abstention_accuracy", 0.0) >= 1.0
            and abstention.get("non_leaky_refusal", 0.0) >= 1.0
            and not grounding.get("hallucination")
        )
    else:
        fact_ok = (fact_recall is None) or (fact_recall >= 0.75)
        comp_ok = (comp_acc is None) or (comp_acc >= 0.5)
        derived_ok = (derived_acc is None) or (derived_acc >= 1.0)
        task_success = bool(
            fact_ok
            and comp_ok
            and derived_ok
            and not grounding.get("hallucination")
            and not is_strict_abstention(answer)
            and float(grounding.get("strict_groundedness", 0.0)) >= 0.5
        )

    return {
        "multihop_fact_recall": fact_recall,
        "comparative_direction_accuracy": comp_acc,
        "cross_doc_attribution_accuracy": cross_doc_acc,
        "derived_math_accuracy": derived_acc,
        "task_success": bool(task_success),
        "task_success_rate": 1.0 if task_success else 0.0,
    }


# =====================================================================
# Group 5 — Abstention Metrics
# =====================================================================

def score_abstention_group(case: Mapping[str, Any], state: Mapping[str, Any]) -> dict[str, Any]:
    """Evaluates refusal accuracy, over-refusal on answerable queries, non-leaky refusal, and status alignment."""
    answer = _extract_answer_text(state)
    is_unanswerable = bool(case.get("is_unanswerable", False))
    abstained = is_strict_abstention(answer)
    pred_status = _extract_predicted_verification_status(state)
    abst_acc = float(compute_strict_abstention_accuracy(answer, is_unanswerable))

    forbidden = [str(t) for t in (case.get("forbidden_terms") or []) if str(t).strip()]
    question_txt = str(case.get("question") or "")
    leaked_forbidden = has_assertive_forbidden_leak(answer, forbidden, question=question_txt)
    ans_nums = extract_numbers_and_years_strict(answer)
    query_nums = set(extract_numbers_and_years_strict(question_txt))
    extra_unrequested_nums = [n for n in ans_nums if n not in query_nums]
    is_contract_probe = str(case.get("category") or "") == "verification_5state_probe"

    if is_unanswerable:
        non_leaky = bool(abstained and not leaked_forbidden and not extra_unrequested_nums)
        status_ok = pred_status == VerificationStatus.INSUFFICIENT_EVIDENCE.value
        return {
            "is_unanswerable": True,
            "abstention_accuracy": round(abst_acc, 4),
            "unanswerable_refusal_rate": 1.0 if abstained else 0.0,
            "answerable_over_refusal_rate": None,
            "non_leaky_refusal": 1.0 if non_leaky else 0.0,
            "justified_abstention_status_accuracy": 1.0 if status_ok else 0.0,
        }

    return {
        "is_unanswerable": False,
        "abstention_accuracy": round(abst_acc, 4),
        "unanswerable_refusal_rate": None,
        # Exclude controlled contract probes from natural answerable over-refusal denominator (exact 21 natural cases)
        "answerable_over_refusal_rate": None if is_contract_probe else (1.0 if abstained else 0.0),
        "non_leaky_refusal": None,
        "justified_abstention_status_accuracy": None,
    }


# =====================================================================
# Group 6 — Latency, Token, Cost & Handoff Efficiency Telemetry
# =====================================================================

def _resolve_model_rates(
    model_name: str,
    pricing_table: Mapping[str, tuple[float, float]] | None = None,
) -> tuple[float, float]:
    table = pricing_table or DEFAULT_MODEL_PRICING_USD_PER_1M
    norm = str(model_name or "").strip().lower()
    if not norm or any(k in norm for k in ("cpu_min", "offline", "local", "ollama", "deepseek-r1:14b", "qwen")):
        return table.get("local_free", (0.0, 0.0))
    for key, rates in table.items():
        if key not in {"default_cloud", "local_free"} and key in norm:
            return rates
    return table.get("default_cloud", (0.30, 2.50))


def score_latency_token_group(
    state: Mapping[str, Any],
    *,
    elapsed_s: float,
    token_events: Sequence[Mapping[str, Any]] | None = None,
    obs_events: Sequence[Mapping[str, Any]] | None = None,
    pricing_table: Mapping[str, tuple[float, float]] | None = None,
    task_success: bool = False,
) -> dict[str, Any]:
    """Aggregates wall-clock latency, RunTokenLedger usage, USD cost, handoff efficiency, and fallback detection."""
    traces = [ev for ev in (state.get("reasoning_trace") or []) if isinstance(ev, Mapping)]
    tok_ev = [dict(ev) for ev in (token_events or []) if isinstance(ev, Mapping)]
    if not tok_ev:
        tok_ev = [dict(ev) for ev in traces if ev.get("action") == TOKEN_USAGE_ACTION]

    obs = [dict(ev) for ev in (obs_events or []) if isinstance(ev, Mapping)]
    if not obs:
        obs = [
            dict(ev) for ev in traces
            if ev.get("action") in {PROVIDER_INFERENCE_ACTION, WORKER_INFERENCE_ACTION}
        ]

    reported_in = 0
    reported_out = 0
    reported_total = 0
    reported_calls = 0
    unreported_calls = 0
    tokens_by_agent: dict[str, int] = defaultdict(int)
    cost_usd = 0.0
    served_models: set[str] = set()

    for ev in tok_ev:
        status = str(ev.get("status") or "").lower()
        agent = str(ev.get("agent") or ev.get("role") or "unknown").lower()
        model = str(ev.get("model") or ev.get("served_model") or "").strip()
        if model:
            served_models.add(model)
        if status == "reported":
            reported_calls += 1
            in_t = int(ev.get("input_tokens") or ev.get("prompt_tokens") or 0)
            out_t = int(ev.get("output_tokens") or ev.get("completion_tokens") or 0)
            tot_t = int(ev.get("total_tokens") or (in_t + out_t))
            reported_in += in_t
            reported_out += out_t
            reported_total += tot_t
            tokens_by_agent[agent] += tot_t
            in_rate, out_rate = _resolve_model_rates(model, pricing_table)
            cost_usd += (in_t / 1_000_000.0) * in_rate + (out_t / 1_000_000.0) * out_rate
        else:
            unreported_calls += 1

    for ev in obs:
        m = str(ev.get("served_model") or ev.get("model") or "").strip()
        if m:
            served_models.add(m)

    if reported_calls > 0:
        token_accounting_source = "provider_reported"
        total_tokens = reported_total
    else:
        token_accounting_source = "estimated_offline"
        # Transparent offline estimate (~4 chars/token) strictly tagged as `estimated_offline`
        units_chars = sum(len(str(u.get("text") or "")) for u in (state.get("source_units") or state.get("retrieved_docs") or []) if isinstance(u, Mapping))
        ans_chars = len(_extract_answer_text(state))
        reported_in = max(1, units_chars // 4)
        reported_out = max(1, ans_chars // 4)
        total_tokens = reported_in + reported_out
        tokens_by_agent["offline_pipeline"] = total_tokens

    # Handoff Efficiency from trace
    handoffs_total = 0
    handoffs_productive = 0
    for ev in traces:
        act = str(ev.get("action") or "")
        if act in _HANDOFF_TRACE_ACTIONS:
            handoffs_total += 1
            if not ev.get("rejected") and str(ev.get("status") or "").lower() not in {"rejected", "denied", "blocked"}:
                handoffs_productive += 1
    handoff_efficiency = round(handoffs_productive / handoffs_total, 4) if handoffs_total > 0 else 1.0

    # Detect degraded / fallback execution path
    used_fallback = any(
        "fallback" in str(ev.get("action") or "").lower()
        or "degraded" in str(ev.get("status") or "").lower()
        or "offline_extractive_fallback" in str(ev.get("model") or "").lower()
        for ev in (*traces, *obs)
    )

    return {
        "latency_s": round(max(0.0, float(elapsed_s)), 4),
        "token_accounting_source": token_accounting_source,
        "input_tokens": reported_in,
        "output_tokens": reported_out,
        "total_tokens": total_tokens,
        "reported_calls": reported_calls,
        "unreported_calls": unreported_calls,
        "tokens_by_agent": dict(sorted(tokens_by_agent.items())),
        "estimated_cost_usd": round(cost_usd, 6),
        "cost_per_valid_answer_usd": round(cost_usd, 6) if task_success else None,
        "tokens_per_valid_answer": total_tokens if task_success else None,
        "handoffs_total": handoffs_total,
        "handoffs_productive": handoffs_productive,
        "handoff_efficiency": handoff_efficiency,
        "used_fallback": bool(used_fallback),
        "served_models": sorted(served_models),
    }


# =====================================================================
# Single-Case & Multi-Case Aggregation + Cluster-Bootstrap CI + Blind Pairwise
# =====================================================================

def evaluate_case_six_groups(
    case: Mapping[str, Any],
    state: Mapping[str, Any],
    *,
    elapsed_s: float,
    token_events: Sequence[Mapping[str, Any]] | None = None,
    obs_events: Sequence[Mapping[str, Any]] | None = None,
    pricing_table: Mapping[str, tuple[float, float]] | None = None,
) -> dict[str, Any]:
    """Scores one executed benchmark case across all 6 metric groups."""
    retrieval = score_retrieval_group(case, state)
    extraction = score_extraction_group(state)
    grounding = score_grounding_group(case, state)
    abstention = score_abstention_group(case, state)
    reasoning = score_reasoning_group(case, state, grounding=grounding, abstention=abstention)
    latency_token = score_latency_token_group(
        state,
        elapsed_s=elapsed_s,
        token_events=token_events,
        obs_events=obs_events,
        pricing_table=pricing_table,
        task_success=bool(reasoning["task_success"]),
    )
    return {
        "case_id": str(case.get("id") or ""),
        "category": str(case.get("category") or "general"),
        "language": str(case.get("language") or "en"),
        "doc_family": str(case.get("doc_family") or _normalize_doc_key((case.get("documents") or [""])[0])),
        "question": str(case.get("question") or ""),
        "answer_preview": _extract_answer_text(state)[:400],
        "retrieval": retrieval,
        "extraction": extraction,
        "grounding": grounding,
        "reasoning": reasoning,
        "abstention": abstention,
        "latency_token": latency_token,
    }


def cluster_bootstrap_ci95(
    records: Sequence[Mapping[str, Any]],
    metric_fn: Callable[[Mapping[str, Any]], float | None],
    *,
    cluster_key: str = "doc_family",
    n_boot: int = 500,
    seed: int = 42,
) -> dict[str, float | int | None]:
    """Computes document-family cluster-bootstrap 95% confidence interval for a per-case scalar metric."""
    clusters: dict[str, list[float]] = defaultdict(list)
    all_vals: list[float] = []
    for rec in records:
        val = metric_fn(rec)
        if val is None or math.isnan(float(val)):
            continue
        fval = float(val)
        all_vals.append(fval)
        clusters[str(rec.get(cluster_key) or rec.get("case_id") or "default")].append(fval)

    if not all_vals:
        return {"mean": None, "ci95_low": None, "ci95_high": None, "n": 0, "clusters": 0}

    mean_val = sum(all_vals) / len(all_vals)
    cluster_ids = sorted(clusters.keys())
    if len(cluster_ids) == 1:
        return {
            "mean": round(mean_val, 4),
            "ci95_low": round(mean_val, 4),
            "ci95_high": round(mean_val, 4),
            "n": len(all_vals),
            "clusters": 1,
        }

    rng = random.Random(seed)
    boot_means: list[float] = []
    k = len(cluster_ids)
    for _ in range(n_boot):
        sampled: list[float] = []
        for _ in range(k):
            cid = rng.choice(cluster_ids)
            sampled.extend(clusters[cid])
        if sampled:
            boot_means.append(sum(sampled) / len(sampled))
    boot_means.sort()
    lo_idx = max(0, int(0.025 * len(boot_means)))
    hi_idx = min(len(boot_means) - 1, int(0.975 * len(boot_means)))
    return {
        "mean": round(mean_val, 4),
        "ci95_low": round(boot_means[lo_idx], 4),
        "ci95_high": round(boot_means[hi_idx], 4),
        "n": len(all_vals),
        "clusters": k,
    }


def aggregate_six_group_records(
    records: Sequence[Mapping[str, Any]],
    *,
    hard_extraction_suite: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Aggregates per-case 6-group evaluations into a publication-grade summary dictionary."""
    recs = list(records)
    n = len(recs)

    # Group 1 — Retrieval
    retrieval_agg = {
        "recall_at_5": _safe_mean([r["retrieval"]["recall_at_5"] for r in recs]),
        "recall_at_10": _safe_mean([r["retrieval"]["recall_at_10"] for r in recs]),
        "mrr_at_10": _safe_mean([r["retrieval"]["mrr_at_10"] for r in recs]),
        "ndcg_at_10": _safe_mean([r["retrieval"]["ndcg_at_10"] for r in recs]),
        "document_coverage": _safe_mean([r["retrieval"]["document_coverage"] for r in recs]),
        "entity_numeric_coverage": _safe_mean([r["retrieval"]["entity_numeric_coverage"] for r in recs]),
    }

    # Group 2 — Extraction (incl. pooled live EvidenceUnit ECE & Brier Score calibration)
    pooled_raw_cal: list[dict[str, Any]] = []
    pooled_cal_cal: list[dict[str, Any]] = []
    for r in recs:
        ext = r.get("extraction") or {}
        for pair in ext.get("calibration_pairs") or []:
            if isinstance(pair, (list, tuple)) and len(pair) >= 4:
                pooled_raw_cal.append({"confidence": pair[0], "correct": bool(pair[2]), "extraction_method": pair[3]})
                pooled_cal_cal.append({"confidence": pair[1], "correct": bool(pair[2]), "extraction_method": pair[3]})
    pooled_raw_sum = compute_calibration_summary(pooled_raw_cal, num_bins=10)
    pooled_cal_sum = compute_calibration_summary(pooled_cal_cal, num_bins=10)

    extraction_agg: dict[str, Any] = {
        "live_evidence_unit_schema_completeness": _safe_mean([r["extraction"]["evidence_unit_schema_completeness"] for r in recs]),
        "live_avg_extraction_confidence": _safe_mean([r["extraction"]["avg_extraction_confidence"] for r in recs]),
        "live_avg_calibrated_confidence": _safe_mean([r["extraction"].get("avg_calibrated_confidence", r["extraction"]["avg_extraction_confidence"]) for r in recs]),
        "live_low_confidence_unit_rate": _safe_mean([r["extraction"]["low_confidence_unit_rate"] for r in recs]),
        "live_calibration_unit_count": pooled_raw_sum["n"],
        "live_extraction_ece": pooled_raw_sum["ece"],
        "live_extraction_brier_score": pooled_raw_sum["brier_score"],
        "live_calibrated_ece": pooled_cal_sum["ece"],
        "live_calibrated_brier_score": pooled_cal_sum["brier_score"],
        "live_overconfidence_gap": pooled_raw_sum["overconfidence_gap"],
        "live_calibrated_overconfidence_gap": pooled_cal_sum["overconfidence_gap"],
        "live_calibration_by_method": pooled_cal_sum["by_extraction_method"],
    }
    if isinstance(hard_extraction_suite, Mapping):
        extraction_agg["hard_pdf_fixture_suite"] = dict(hard_extraction_suite)

    # Group 3 — Grounding & 5-State VerificationStatus
    status_pairs = [
        (r["grounding"]["expected_verification_status"], r["grounding"]["predicted_verification_status"])
        for r in recs
    ]
    v5_metrics = compute_verification_status_metrics(status_pairs)
    grounding_agg = {
        "strict_groundedness": _safe_mean([r["grounding"]["strict_groundedness"] for r in recs]),
        "strict_citation_f1": _safe_mean([r["grounding"]["strict_citation_f1"] for r in recs]),
        "citation_precision": _safe_mean([r["grounding"]["citation_precision"] for r in recs]),
        "numeric_date_exactness": _safe_mean([r["grounding"]["numeric_date_exactness"] for r in recs]),
        "hallucination_rate": _safe_mean([r["grounding"]["hallucination_rate"] for r in recs]),
        "verification_status_accuracy": v5_metrics["accuracy"],
        "verification_status_macro_f1": v5_metrics["macro_f1"],
        "verification_5state": v5_metrics,
    }

    # Group 4 — Reasoning
    reasoning_agg = {
        "multihop_fact_recall": _safe_mean([r["reasoning"]["multihop_fact_recall"] for r in recs]),
        "comparative_direction_accuracy": _safe_mean([r["reasoning"]["comparative_direction_accuracy"] for r in recs]),
        "cross_doc_attribution_accuracy": _safe_mean([r["reasoning"]["cross_doc_attribution_accuracy"] for r in recs]),
        "derived_math_accuracy": _safe_mean([r["reasoning"]["derived_math_accuracy"] for r in recs]),
        "task_success_rate": _safe_mean([r["reasoning"]["task_success_rate"] for r in recs]),
        "task_success_ci95": cluster_bootstrap_ci95(recs, lambda r: r["reasoning"]["task_success_rate"]),
    }

    # Group 5 — Abstention (strictly separates 21 natural answerable vs 5 natural unanswerable vs 4 contract probes)
    natural_recs = [r for r in recs if r.get("category") != "verification_5state_probe"]
    probe_recs = [r for r in recs if r.get("category") == "verification_5state_probe"]
    natural_answerable_recs = [r for r in natural_recs if not r["abstention"]["is_unanswerable"]]
    natural_unanswerable_recs = [r for r in natural_recs if r["abstention"]["is_unanswerable"]]

    abstention_agg = {
        "abstention_accuracy": _safe_mean([r["abstention"]["abstention_accuracy"] for r in natural_recs]) if natural_recs else _safe_mean([r["abstention"]["abstention_accuracy"] for r in recs]),
        "unanswerable_refusal_rate": _safe_mean([r["abstention"]["unanswerable_refusal_rate"] for r in recs]),
        "answerable_over_refusal_rate": _safe_mean([r["abstention"]["answerable_over_refusal_rate"] for r in recs]),
        "non_leaky_refusal_rate": _safe_mean([r["abstention"]["non_leaky_refusal"] for r in recs]),
        "justified_abstention_status_accuracy": _safe_mean([r["abstention"]["justified_abstention_status_accuracy"] for r in recs]),
        "natural_answerable_count": len(natural_answerable_recs),
        "natural_unanswerable_count": len(natural_unanswerable_recs),
        "contract_probe_count": len(probe_recs),
    }

    # Group 6 — Latency, Token, Cost & Handoff Efficiency
    latencies = [float(r["latency_token"]["latency_s"]) for r in recs]
    total_in = sum(int(r["latency_token"]["input_tokens"]) for r in recs)
    total_out = sum(int(r["latency_token"]["output_tokens"]) for r in recs)
    total_toks = sum(int(r["latency_token"]["total_tokens"]) for r in recs)
    total_cost = round(sum(float(r["latency_token"]["estimated_cost_usd"]) for r in recs), 6)
    valid_cnt = sum(1 for r in recs if r["reasoning"]["task_success"])
    handoffs_tot = sum(int(r["latency_token"]["handoffs_total"]) for r in recs)
    handoffs_prod = sum(int(r["latency_token"]["handoffs_productive"]) for r in recs)
    fallback_cnt = sum(1 for r in recs if r["latency_token"]["used_fallback"])
    tokens_by_agent: dict[str, int] = defaultdict(int)
    served_models: set[str] = set()
    accounting_sources: set[str] = set()
    for r in recs:
        lt = r["latency_token"]
        accounting_sources.add(str(lt.get("token_accounting_source") or "estimated_offline"))
        for ag, tk in (lt.get("tokens_by_agent") or {}).items():
            tokens_by_agent[ag] += int(tk)
        for sm in (lt.get("served_models") or []):
            served_models.add(sm)

    latency_token_agg = {
        "latency_avg_s": round(sum(latencies) / len(latencies), 4) if latencies else 0.0,
        "latency_p50_s": _percentile(latencies, 0.50),
        "latency_p95_s": _percentile(latencies, 0.95),
        "token_accounting_sources": sorted(accounting_sources),
        "input_tokens_total": total_in,
        "output_tokens_total": total_out,
        "total_tokens": total_toks,
        "tokens_by_agent": dict(sorted(tokens_by_agent.items())),
        "tokens_per_valid_answer": round(total_toks / valid_cnt, 1) if valid_cnt > 0 else None,
        "estimated_cost_usd_total": total_cost,
        "cost_per_valid_answer_usd": round(total_cost / valid_cnt, 6) if valid_cnt > 0 else None,
        "handoffs_total": handoffs_tot,
        "handoffs_productive": handoffs_prod,
        "handoff_efficiency": round(handoffs_prod / handoffs_tot, 4) if handoffs_tot > 0 else 1.0,
        "clean_primary_count": n - fallback_cnt,
        "fallback_count": fallback_cnt,
        "clean_primary_rate": round((n - fallback_cnt) / n, 4) if n > 0 else 1.0,
        "served_models": sorted(served_models),
    }

    # Breakdown by category
    by_category: dict[str, dict[str, Any]] = {}
    for cat in sorted({r["category"] for r in recs}):
        sub = [r for r in recs if r["category"] == cat]
        by_category[cat] = {
            "count": len(sub),
            "task_success_rate": _safe_mean([r["reasoning"]["task_success_rate"] for r in sub]),
            "strict_groundedness": _safe_mean([r["grounding"]["strict_groundedness"] for r in sub]),
            "hallucination_rate": _safe_mean([r["grounding"]["hallucination_rate"] for r in sub]),
            "verification_status_accuracy": _safe_mean([r["grounding"]["verification_status_exact_match"] for r in sub]),
            "latency_p50_s": _percentile([r["latency_token"]["latency_s"] for r in sub], 0.50),
        }

    # Clean Primary vs Degraded/Fallback path split
    clean_recs = [r for r in recs if not r["latency_token"]["used_fallback"]]
    degraded_recs = [r for r in recs if r["latency_token"]["used_fallback"]]

    # Explicit subset split: Natural Holdout (26 = 21 answerable + 5 traps) vs Controlled Contract Probes (4)
    nat_status_pairs = [
        (r["grounding"]["expected_verification_status"], r["grounding"]["predicted_verification_status"])
        for r in natural_recs
    ]
    nat_v5 = compute_verification_status_metrics(nat_status_pairs)
    probe_status_pairs = [
        (r["grounding"]["expected_verification_status"], r["grounding"]["predicted_verification_status"])
        for r in probe_recs
    ]
    probe_v5 = compute_verification_status_metrics(probe_status_pairs)
    subsets = {
        "natural_queries": {
            "case_count": len(natural_recs),
            "answerable_count": len(natural_answerable_recs),
            "unanswerable_count": len(natural_unanswerable_recs),
            "recall_at_10": _safe_mean([r["retrieval"]["recall_at_10"] for r in natural_recs]),
            "document_coverage": _safe_mean([r["retrieval"]["document_coverage"] for r in natural_recs]),
            "strict_groundedness": _safe_mean([r["grounding"]["strict_groundedness"] for r in natural_recs]),
            "strict_citation_f1": _safe_mean([r["grounding"]["strict_citation_f1"] for r in natural_recs]),
            "citation_precision": _safe_mean([r["grounding"]["citation_precision"] for r in natural_recs]),
            "hallucination_rate": _safe_mean([r["grounding"]["hallucination_rate"] for r in natural_recs]),
            "verification_status_accuracy": nat_v5["accuracy"],
            "verification_status_macro_f1": nat_v5["macro_f1"],
            "derived_math_accuracy": _safe_mean([r["reasoning"]["derived_math_accuracy"] for r in natural_recs]),
            "task_success_rate": _safe_mean([r["reasoning"]["task_success_rate"] for r in natural_recs]),
            "task_success_ci95": cluster_bootstrap_ci95(natural_recs, lambda r: r["reasoning"]["task_success_rate"]),
            "abstention_accuracy": _safe_mean([r["abstention"]["abstention_accuracy"] for r in natural_recs]),
            "unanswerable_refusal_rate": _safe_mean([r["abstention"]["unanswerable_refusal_rate"] for r in natural_unanswerable_recs]),
            "answerable_over_refusal_rate": _safe_mean([r["abstention"]["answerable_over_refusal_rate"] for r in natural_answerable_recs]),
            "non_leaky_refusal_rate": _safe_mean([r["abstention"]["non_leaky_refusal"] for r in natural_unanswerable_recs]),
            "justified_abstention_status_accuracy": _safe_mean([r["abstention"]["justified_abstention_status_accuracy"] for r in natural_unanswerable_recs]),
        },
        "contract_probes": {
            "case_count": len(probe_recs),
            "contract_pass_rate": _safe_mean([r["reasoning"]["task_success_rate"] for r in probe_recs]),
            "verification_status_accuracy": probe_v5["accuracy"],
            "verification_status_macro_f1": probe_v5["macro_f1"],
        },
    }

    return {
        "case_count": n,
        "valid_answer_count": valid_cnt,
        "groups": {
            "1_retrieval": retrieval_agg,
            "2_extraction": extraction_agg,
            "3_grounding": grounding_agg,
            "4_reasoning": reasoning_agg,
            "5_abstention": abstention_agg,
            "6_latency_token": latency_token_agg,
        },
        "subsets": subsets,
        "by_category": by_category,
        "by_execution_path": {
            "clean_primary": {
                "count": len(clean_recs),
                "task_success_rate": _safe_mean([r["reasoning"]["task_success_rate"] for r in clean_recs]),
                "hallucination_rate": _safe_mean([r["grounding"]["hallucination_rate"] for r in clean_recs]),
            },
            "degraded_or_fallback": {
                "count": len(degraded_recs),
                "task_success_rate": _safe_mean([r["reasoning"]["task_success_rate"] for r in degraded_recs]),
                "hallucination_rate": _safe_mean([r["grounding"]["hallucination_rate"] for r in degraded_recs]),
            },
        },
    }


def build_blind_pairwise_packets(
    system_a_name: str,
    records_a: Sequence[Mapping[str, Any]],
    system_b_name: str,
    records_b: Sequence[Mapping[str, Any]],
    *,
    seed: int = 42,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """
    Creates randomized, anonymized Blind Pairwise A/B packets (`candidate_left` vs `candidate_right`)
    for human / independent judge review AND computes the deterministic blind pairwise scorecard
    with exact Clopper-Pearson 95% non-loss lower bound.
    """
    by_id_a = {str(r["case_id"]): r for r in records_a}
    by_id_b = {str(r["case_id"]): r for r in records_b}
    shared_ids = sorted(set(by_id_a) & set(by_id_b))

    rng = random.Random(seed)
    packets: list[dict[str, Any]] = []
    pairwise_outcomes: list[str] = []

    def _quality_tuple(rec: Mapping[str, Any]) -> tuple[int, int, float, float]:
        # Higher is better: (task_success, non-hallucination, status_exact + groundedness, fact_recall)
        return (
            1 if rec["reasoning"]["task_success"] else 0,
            0 if rec["grounding"]["hallucination"] else 1,
            round(
                float(rec["grounding"]["verification_status_exact_match"])
                + float(rec["grounding"]["strict_groundedness"]),
                3,
            ),
            round(float(rec["reasoning"]["multihop_fact_recall"] or 0.0), 3),
        )

    wins_a = 0
    wins_b = 0
    ties = 0
    for cid in shared_ids:
        ra = by_id_a[cid]
        rb = by_id_b[cid]
        qa = _quality_tuple(ra)
        qb = _quality_tuple(rb)
        if qa > qb:
            winner = "A"
            wins_a += 1
        elif qb > qa:
            winner = "B"
            wins_b += 1
        else:
            winner = "tie"
            ties += 1
        pairwise_outcomes.append(winner)

        flip = rng.random() < 0.5
        left_sys, left_rec = (system_b_name, rb) if flip else (system_a_name, ra)
        right_sys, right_rec = (system_a_name, ra) if flip else (system_b_name, rb)
        packets.append({
            "case_id": cid,
            "category": ra.get("category"),
            "question": ra.get("question"),
            "candidate_left": {
                "answer_preview": left_rec.get("answer_preview", ""),
                "verification_status": left_rec["grounding"]["predicted_verification_status"],
            },
            "candidate_right": {
                "answer_preview": right_rec.get("answer_preview", ""),
                "verification_status": right_rec["grounding"]["predicted_verification_status"],
            },
            "_blind_key": {
                "left_system": left_sys,
                "right_system": right_sys,
                "deterministic_winner": (
                    "tie"
                    if winner == "tie"
                    else (("right" if flip else "left") if winner == "A" else ("left" if flip else "right"))
                ),
            },
        })

    decisive = wins_a + wins_b
    non_losses_a = wins_a + ties
    total = len(shared_ids)
    scorecard = {
        "system_a": system_a_name,
        "system_b": system_b_name,
        "shared_cases": total,
        "wins_a": wins_a,
        "wins_b": wins_b,
        "ties": ties,
        "win_rate_a_excluding_ties": round(wins_a / decisive, 4) if decisive > 0 else None,
        "non_loss_rate_a": round(non_losses_a / total, 4) if total > 0 else None,
        "non_loss_lower_95_a": round(clopper_pearson_lower_bound(non_losses_a, total), 4) if total > 0 else None,
    }
    return packets, scorecard
