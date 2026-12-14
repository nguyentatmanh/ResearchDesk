# -*- coding: utf-8 -*-
"""
Core Evaluation Metrics for the 120-Question Bilingual Benchmark.
Measures:
1. Groundedness (Faithfulness): Verified claims / Total claims
2. Citation F1: Precision and Recall of [n] citations against ground-truth evidence
3. Numeric/Date Exactness: Exact match of numbers/dates in answer vs context & gold
4. Abstention Accuracy: Correct refusal/abstention on unanswerable adversarial traps
5. Latency (p50, p95)
6. Gemini Quota Usage (API calls per query)
"""

import re
from collections import Counter
from typing import Dict, Any, List
from core.citation_audit import get_citation_audit
from core.verifier import (
    check_numerical_and_date_consistency,
    deterministic_verify_claims,
    verify_evidence_span_provenance,
)
from eval.strict_metrics import split_answer_sentences_preserving_citations, strip_inline_citations
from eval.three_layer_evaluator import (
    REFUSAL_STATUSES,
    audit_abstention_and_display,
    evaluate_three_layer_case,
    normalize_pdf_ligatures,
    parse_canonical_number,
)


_ABSTENTION_PATTERNS = [
    r"không tìm thấy",
    r"không đề cập",
    r"không có thông tin",
    r"không đủ bằng chứng",
    r"không được nêu",
    r"không được đề cập",
    r"chưa có dữ liệu",
    r"insufficient evidence",
    r"not mentioned",
    r"does not mention",
    r"not found in the provided",
    r"no information",
    r"cannot be determined",
]


def is_abstention_response(answer: str) -> bool:
    """Detect whether the agent abstained or flagged missing information."""
    if not answer:
        return True
    lower = answer.lower()
    for pat in _ABSTENTION_PATTERNS:
        if re.search(pat, lower):
            return True
    return False


def _document_key(value: Any) -> str:
    # Preserve directory components, version suffixes and case-sensitive IDs.
    return re.sub(r"(?i)\.pdf$", "", str(value or "").strip().replace("\\", "/"))


def _sha(item: dict) -> str:
    return str(item.get("document_sha256") or item.get("sha256") or "").lower()


def _location(item: dict) -> tuple[str, str, int | None]:
    document = item.get("document_id") or item.get("doc_id") or item.get("document") or item.get("filename")
    page = item.get("page_no", item.get("page"))
    return _document_key(document), _sha(item), page if type(page) is int and page > 0 else None


def _normalized_text(value: str) -> str:
    return " ".join(normalize_pdf_ligatures(value or "").split())


def _published_text(value: str) -> str:
    return _normalized_text(strip_inline_citations(value, repl=""))


def _answer_body(report: str) -> str:
    report = re.sub(
        r"\A# (?:Báo cáo Nghiên cứu|Research Report):[^\n]*\n.*?^## 1\. (?:Nội dung Trả lời & Luận điểm Đã Xác minh|Verified Answer & Key Findings)\s*\n",
        "", report, flags=re.DOTALL | re.MULTILINE,
    )
    return re.split(
        r"<!-- DUAL_REPORT_SPLIT -->|^\s*#{1,6}\s+(?:\d+\.\s*)?(?:Danh mục Tài liệu Trích dẫn|Evidence References|References|Sources)\b",
        report, maxsplit=1, flags=re.IGNORECASE | re.MULTILINE,
    )[0].strip()


def _matches_target(item: dict, target: dict, *, citation: bool = False) -> bool:
    doc, sha, page = _location(item)
    g_doc, g_sha, g_page = _location(target)
    if not doc or not page or doc != g_doc or page != g_page or (g_sha and sha != g_sha):
        return False
    if any(obj.get("sha256") and _sha(obj) != str(obj["sha256"]).lower() for obj in (target, item)):
        return False
    if citation and target.get("evidence_id") and item.get("id") != target["evidence_id"]:
        return False
    text = _normalized_text((item.get("quote") if citation else None) or item.get("text") or item.get("content") or "")
    if target.get("passage"):
        return _normalized_text(target["passage"]) in text
    anchors = target.get("keywords") or target.get("anchors") or []
    if anchors and citation:
        keys = {_normalized_text(x).casefold() for x in anchors if x}
        return len(keys) >= 2 and all(k in text.casefold() for k in keys)
    return not citation or bool(target.get("evidence_id"))


def _answer_citation_numbers(report: str) -> set[int]:
    body = _answer_body(report)
    body = re.sub(r"^\s*```[^\n]*\n.*?^\s*```[^\n]*", "", body, flags=re.MULTILINE | re.DOTALL)
    body = re.sub(r"^\s*#{1,6}\s+[^\n]*|`[^`\n]*`", "", body, flags=re.MULTILINE)
    return {int(marker) for marker in re.findall(r"(?<!\\)\[(\d+)\]", body)}


def _score_citations(
    result_state: Dict[str, Any], report: str, targets: List[Dict[str, Any]],
) -> float | None:
    if not targets or not all(t.get("passage") or t.get("evidence_id") or
                              len(t.get("anchors") or t.get("keywords") or []) >= 2 for t in targets):
        return None
    spans = [sp for sp in result_state.get("evidence_spans") or [] if isinstance(sp, dict)]
    references = _references(result_state)
    ids = Counter(str(r.get("ref_id")) for r in references)
    candidates = {}
    for ref in references:
        number = str(ref.get("ref_id"))
        if not number.isdigit() or ids[number] != 1:
            continue
        same = [sp for sp in spans if _location(sp) == _location(ref)]
        if ref.get("evidence_id"):
            same = [sp for sp in same if sp.get("id") == ref["evidence_id"]]
        else:
            preview = _normalized_text(ref.get("preview") or "")
            same = [sp for sp in same if preview and _normalized_text(sp.get("quote") or "").startswith(preview)]
        if len(same) == 1:
            candidates[int(number)] = same[0]

    total = correct = 0
    covered = set()
    for sentence in split_answer_sentences_preserving_citations(_answer_body(report)):
        for marker in _answer_citation_numbers(sentence):
            total += 1
            span = candidates.get(marker)
            matched = {i for i, target in enumerate(targets)
                       if span and _matches_target(span, target, citation=True)
                       and (not target.get("sentence") or _published_text(sentence) == _published_text(target["sentence"]))}
            if matched:
                correct += 1
                covered.update(matched)
    if not correct:
        return 0.0
    precision, recall = correct / total, len(covered) / len(targets)
    return round(2 * precision * recall / (precision + recall), 4)


def _references(state: dict) -> list[dict]:
    audit = get_citation_audit(state.get("reasoning_trace") or [])
    report = state.get("written_report_data") or {}
    refs = audit.get("references") if audit else report.get("citation_references", report.get("references"))
    return [r for r in refs or [] if isinstance(r, dict)]


def _external_support(question: dict, text: str) -> float | None:
    """Only score text adjudicated independently. Unseen paraphrases require review."""
    labels = {}
    for entry in question.get("answer_labels") or []:
        key = _published_text(entry["text"])
        supported = entry["supported"]
        if not key or type(supported) is not bool or labels.get(key, supported) != supported:
            raise ValueError("Invalid or conflicting answer_labels")
        labels[key] = supported
    key = _published_text(text)
    return float(labels[key]) if key in labels else None


def _audit_citations_and_provenance(
    result_state: Dict[str, Any],
    report: str,
    evidence: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """Audit inline [n] citation markers and verify evidence span provenance against SourceUnits."""
    spans = [s for s in (result_state.get("evidence_spans") or []) if isinstance(s, dict)]
    references = _references(result_state)

    # 1. Verify evidence span provenance using PR-02 verifier (supports PR-01 merged provenance).
    provenance_rate: float | None = None
    if spans and evidence:
        valid_spans = sum(1 for span in spans if verify_evidence_span_provenance(span, evidence)[0])
        provenance_rate = round(valid_spans / len(spans), 4)

    # 2. Detect orphan/fabricated inline [n] markers in the answer body.
    cited_numbers = _answer_citation_numbers(report)
    known_ref_ids = {
        int(ref["ref_id"])
        for ref in references
        if isinstance(ref, dict) and ref.get("ref_id") is not None and str(ref.get("ref_id")).isdigit()
    }
    orphan_markers = sorted(n for n in cited_numbers if n not in known_ref_ids)
    valid_citation_ratio: float | None = None
    if cited_numbers:
        valid_citation_ratio = round((len(cited_numbers) - len(orphan_markers)) / len(cited_numbers), 4)

    return {
        "citation_provenance_rate": provenance_rate,
        "orphan_citation_count": len(orphan_markers),
        "valid_citation_ratio": valid_citation_ratio,
    }


def evaluate_single_prediction(
    question_item: Dict[str, Any],
    result_state: Dict[str, Any],
    latency_sec: float,
) -> Dict[str, Any]:
    """Evaluate a single benchmark prediction against ground-truth metadata."""
    category = question_item.get("category", "single_hop")
    is_unanswerable = question_item.get("answerability") == "unanswerable" or bool(question_item.get("is_unanswerable", False)) or category in {
        "adversarial_trap",
        "insufficient_evidence",
    }
    gold_numbers = list(question_item.get("gold_numbers") or [])
    if not gold_numbers and question_item.get("gold_values"):
        gold_numbers = [
            str(item["value"])
            for item in question_item.get("gold_values", [])
            if isinstance(item, dict) and item.get("value") is not None
        ]
    selected_doc = question_item.get("selected_doc", "")
    targets = [] if is_unanswerable else question_item.get("gold_sources", [])
    if not targets and not is_unanswerable and question_item.get("gold_page") and selected_doc:
        targets = [{
            "document": selected_doc,
            "page": question_item["gold_page"],
            "keywords": question_item.get("gold_keywords", []),
        }]

    report_data = result_state.get("written_report_data") or {}
    answer = (
        report_data.get("answer")
        or result_state.get("answer")
        or result_state.get("final_response")
        or ""
    )
    published = _answer_body(result_state.get("final_report", answer) or "")
    status = result_state.get("answer_status") or report_data.get("status")
    abstention_check = audit_abstention_and_display(
        answer=published,
        answer_status=status,
        answerability="unanswerable" if is_unanswerable else str(question_item.get("answerability") or "answerable"),
        forbidden_entities=question_item.get("forbidden_entities") or (),
        forbidden_numbers=question_item.get("forbidden_numbers") or (),
    )
    if status:
        norm_st = str(status).strip().upper()
        abstained = (norm_st in REFUSAL_STATUSES) and not abstention_check["status_display_mismatch"]
    else:
        abstained = bool(published and is_abstention_response(published)) and not abstention_check["status_display_mismatch"]
    abstention_acc = float(bool(published or abstained) and abstained == is_unanswerable and not abstention_check["status_display_mismatch"])
    evidence = (
        result_state.get("source_units")
        or result_state.get("retrieved_docs")
        or result_state.get("filtered_context")
        or result_state.get("retrieved_chunks")
        or []
    )
    full_context = "\n".join(
        f"{u.get('doc_id', '')} Trang {u.get('page_no', 1)}: {str(u.get('text') or u.get('content') or '')}"
        for u in evidence
    )

    # Legacy self-check for historical comparison only.
    state_claims = result_state.get("claims") or []
    if not state_claims and answer and not abstained:
        sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", answer) if len(s.strip()) > 25]
        state_claims = [{"id": f"c_{i+1}", "claim": s} for i, s in enumerate(sents[:6])]

    verified_c = 0
    rejected_c = 0
    total_c = 0
    if abstained:
        # An explicit abstention makes no factual claim (false refusals are penalized via abstention_accuracy).
        groundedness = 1.0
        hallucination_rate = 0.0
    elif state_claims and evidence:
        verified, rejected, _ = deterministic_verify_claims(state_claims, evidence)
        verified_c = len(verified)
        rejected_c = len(rejected)
        total_c = verified_c + rejected_c
        groundedness = verified_c / total_c if total_c > 0 else 1.0
        hallucination_rate = rejected_c / total_c if total_c > 0 else 0.0
        if is_unanswerable:
            # Answering an unanswerable trap instead of abstaining is a hallucination.
            hallucination_rate = 1.0
            groundedness = 0.0
    elif is_unanswerable:
        groundedness = 0.0
        hallucination_rate = 1.0
    else:
        groundedness = 1.0 if result_state.get("fact_check_label") == "support" else 0.5
        hallucination_rate = round(1.0 - groundedness, 4)

    legacy = {"groundedness": round(groundedness, 4), "hallucination_rate": round(hallucination_rate, 4),
              "unsupported_claim_count": rejected_c, "total_claim_count": total_c}
    support = _external_support(question_item, published) if published and not abstained else None
    hallucination = None if support is None else 1.0 - support
    if is_unanswerable and (abstained or published):
        hallucination = float(not abstained)
    expected = question_item.get("gold_answers") or [question_item.get("gold_answer")]
    gold = {_published_text(text) for text in expected if text}

    # Numeric, domain and language checks must see the same published body as the labels.
    answer = published
    three_layer = evaluate_three_layer_case(question_item, {
        **result_state, "answer": published, "final_report": published,
        "written_report_data": {**report_data, "answer": published},
    })
    if isinstance(question_item.get("derivation_spec"), dict):
        derived_res = three_layer.get("derived_audit") or {}
        correct_numbers = bool(answer and not abstained and derived_res.get("passed"))
        consistency_issues = [] if derived_res.get("passed") else [str(derived_res.get("reason") or "derived_mismatch")]
    else:
        num_ok, date_ok, consistency_issues = check_numerical_and_date_consistency(answer, full_context)
        numeric_answer = re.sub(r"\[\d+\]|\b(?:trang|page)\s+\d+\b", " ", normalize_pdf_ligatures(answer), flags=re.IGNORECASE)
        numeric_answer = re.sub(r"(?<!\d)(\d{1,3}(?:,\d{3})+)(?!\d)", lambda m: m.group(1).replace(",", ""), numeric_answer)
        numeric_answer = numeric_answer.replace(",", ".")

        def _gold_num_found(raw_num: Any) -> bool:
            s_num = str(raw_num).strip()
            try:
                _, canon = parse_canonical_number(s_num.rstrip("%"))
                candidates = {canon, s_num.replace(",", ".")}
            except ValueError:
                candidates = {s_num.replace(",", ".")}
            return any(
                re.search(r"(?<!\d)(?<!\d[.,])" + re.escape(c) + r"(?!\d|[.,]\d)", numeric_answer)
                for c in candidates if c
            )

        gold_present = all(_gold_num_found(number) for number in gold_numbers)
        correct_numbers = bool(answer and not abstained and num_ok and date_ok and gold_present)
    numeric_exactness = None if is_unanswerable else float(correct_numbers)

    # 3. Retrieval, Citation F1, and Citation Provenance Audit
    retrieved = result_state.get("retrieved_docs") or []
    def recall(k: int) -> float | None:
        if not targets:
            return None
        return round(sum(any(_matches_target(chunk, target) for chunk in retrieved[:k])
                         for target in targets) / len(targets), 4)

    regions = three_layer.get("region_audit") or {}
    rendered_report = published
    citation_f1 = _score_citations(result_state, rendered_report, targets)
    citation_audit_metrics = _audit_citations_and_provenance(result_state, rendered_report, evidence)

    return {
        "id": question_item.get("id"),
        "category": category,
        "language": question_item.get("language", "vi"),
        "selected_doc": selected_doc,
        "documents": question_item.get("documents") or ([selected_doc] if selected_doc else []),
        "legacy": legacy,
        "groundedness": support,
        "hallucination_rate": hallucination,
        "answer_exact_match": float(_published_text(published) in gold) if gold else None,
        "answered": bool(published and not abstained),
        "is_unanswerable": is_unanswerable,
        "abstained": abstained,
        "region_iou": regions.get("region_iou"),
        "hit_at_0_5": regions.get("hit_at_0_5"),
        "citation_f1": citation_f1,
        "citation_provenance_rate": citation_audit_metrics["citation_provenance_rate"],
        "orphan_citation_count": citation_audit_metrics["orphan_citation_count"],
        "valid_citation_ratio": citation_audit_metrics["valid_citation_ratio"],
        "unit_mismatch_count": len(consistency_issues),
        "recall_at_5": recall(5),
        "recall_at_10": recall(10),
        "retrieval_recall": recall(10),
        "numeric_exactness": numeric_exactness,
        "abstention_accuracy": round(abstention_acc, 4),
        "three_layer_passed": bool(three_layer["passed"]),
        "three_layer_failures": list(three_layer["failures"]),
        "latency_sec": round(latency_sec, 3),
        "retry_count": int(result_state.get("retry_count", 0)),
        "critic_loops": int(result_state.get("critic_iterations", 0)),
        "answer_preview": (published[:180] + "...") if len(published) > 180 else published,
    }
