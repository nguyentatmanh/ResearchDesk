"""
Scientific Report Synthesis Builder.
Synthesizes full, comprehensive academic answers and reports (bỏ câu trả lời nhanh, trình bày câu trả lời hoàn thiện).
Ensures 0% hallucination by enforcing that all statements originate strictly from verified facts.
"""

from __future__ import annotations

import re
from collections import Counter
from typing import Any, Optional
from agents.agent5_writer.components.gap_analyzer import (
    build_cross_paper_matrix,
    detect_research_gaps_and_hypotheses,
    format_gap_radar_markdown,
)
from core.citation_audit import citation_location, evidence_quote
from core.citation_audit import claim_text as get_claim_text
from core.claim_semantics import detect_cross_document_metric_conflicts
from core.schemas import (
    VerificationStatus,
    is_pre_research_control_status,
    legacy_confidence_from_status,
    normalize_verification_status,
    resolve_verification_status,
    verification_status_label,
)
from utils.language import detect_language, localized_status_message, normalize_language_code


_RAW_CITATION_MARKERS = re.compile(
    r"```[\s\S]*?(?:```|\Z)|~~~[\s\S]*?(?:~~~|\Z)|`[^`\n]+`"
    r"|(?<!\\)(?P<marker>\[(?:[uU]?\d+)(?:[ \t]*,[ \t]*\d+)*\])(?!\()"
)


def _escape_raw_citations(text: str) -> str:
    """Display upstream citation numbers literally until a source link is known."""
    return _RAW_CITATION_MARKERS.sub(
        lambda match: "\\" + match[0] if match.group("marker") else match[0],
        text,
    )


def _claim_evidence_ids(claim: dict[str, Any]) -> list[str]:
    ids = claim.get("evidence_ids")
    if not isinstance(ids, list):
        return []
    return [evidence_id for evidence_id in ids if isinstance(evidence_id, str) and evidence_id.strip()]


def _normalized_bbox(raw_bbox: Any) -> list[float] | None:
    if not isinstance(raw_bbox, (list, tuple)) or len(raw_bbox) < 4:
        return None
    try:
        x0, y0, x1, y1 = (float(raw_bbox[0]), float(raw_bbox[1]), float(raw_bbox[2]), float(raw_bbox[3]))
    except (TypeError, ValueError):
        return None
    if x1 <= x0 or y1 <= y0:
        return None
    return [round(x0, 2), round(y0, 2), round(x1, 2), round(y1, 2)]


def citation_region_key(span: dict[str, Any]) -> tuple[Any, ...] | None:
    """
    Distinguishes distinct bounding-box regions (e.g. two equations or table shards on the
    same page) while keeping `None` for legacy page-only spans (`bbox=None`).
    """
    bbox = _normalized_bbox(span.get("bbox"))
    if bbox is not None:
        return ("bbox", round(bbox[0], 1), round(bbox[1], 1), round(bbox[2], 1), round(bbox[3], 1))
    region_id = span.get("region_id")
    if isinstance(region_id, str) and region_id.strip():
        return ("region", region_id.strip())
    return None


def citation_target_key(span: dict[str, Any]) -> tuple[str, int, Any] | None:
    loc = citation_location(span)
    if loc is None:
        return None
    return (loc[0], loc[1], (span.get("document_sha256"), span.get("id"), citation_region_key(span)))


def build_citation_references(evidence_spans: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """
    Number evidence IDs in order of first use.
    Two distinct `bbox` regions on the same page receive distinct `[1]`, `[2]` ref_ids,
    even when the reader has only a page and an offset.
    """
    references: dict[tuple[str, int, Any], dict[str, Any]] = {}
    for span in evidence_spans:
        target_key = citation_target_key(span)
        evidence_id = span.get("id")
        if target_key is None or target_key in references or not evidence_id:
            continue
        document_id, page, region_key = target_key
        entry: dict[str, Any] = {
            "ref_id": len(references) + 1,
            "document_id": document_id,
            "page": page,
            "evidence_id": evidence_id,
        }
        for key in ("document_sha256", "occurrence_id", "region_id", "coordinate_space", "character_offset"):
            if span.get(key) not in (None, ""):
                entry[key] = span[key]
        bbox = _normalized_bbox(span.get("bbox"))
        if region_key is not None and bbox is not None:
            entry["bbox"] = bbox
            if span.get("page_rotation"):
                entry["page_rotation"] = int(span["page_rotation"])
        references[target_key] = entry
    return list(references.values())


def _safe_bibliography_preview(raw_text: str, max_len: int = 180) -> str:
    """
    Truncates a source quote for the bibliography preview without EVER slicing inside a
    `$$...$$` / `$...$` LaTeX expression or leaving a broken `\\command` fragment (e.g. `\\mat...`).
    """
    clean = " ".join(str(raw_text or "").split()).strip()
    if len(clean) <= max_len:
        return clean

    # If a complete `$$...$$` equation starts before `max_len` and closes within a reasonable
    # extended window, include the full equation intact so KaTeX renders it cleanly.
    for m_disp in re.finditer(r"\$\$[\s\S]+?\$\$", clean):
        if m_disp.start() < max_len < m_disp.end():
            if m_disp.end() <= max_len + 180:
                return clean[: m_disp.end()].strip()
            before = clean[: m_disp.start()].rstrip(" :;-")
            if len(before) >= 24:
                return before
            break

    cut = clean[:max_len]
    if cut.count("$$") % 2 == 1:
        idx = cut.rfind("$$")
        cut = cut[:idx] if idx >= 16 else cut.replace("$$", "")
    single_stripped = cut.replace("$$", "")
    if single_stripped.count("$") % 2 == 1:
        idx = cut.rfind("$")
        cut = cut[:idx] if idx >= 16 else cut.replace("$", "")
    cut = re.sub(r"\\[A-Za-z]*$", "", cut).rstrip()
    if len(cut) >= 40 and len(clean) > len(cut) and clean[len(cut)].isalnum() and cut[-1].isalnum():
        sp = cut.rfind(" ")
        if sp >= 30:
            cut = cut[:sp]
    return cut.rstrip(" ,;:-")


def build_academic_report(
    query: str,
    verified_claims: list[dict[str, Any]],
    rejected_claims: list[dict[str, Any]],
    retrieved_docs: list[dict[str, Any]],
    answer: Optional[str] = None,
    answer_status: Optional[str] = None,
    short_answer: Optional[str] = None,
    evidence_spans: Optional[list[dict[str, Any]]] = None,
    statistical_audit: Optional[dict[str, Any]] = None,
    code_verification: Optional[dict[str, Any]] = None,
    answer_language: Optional[str] = None,
    verified_table_md: Optional[str] = None,
    verification_status: Optional[str] = None,
    verification_summary: Optional[dict[str, Any]] = None,
    evidence_gaps: Optional[list[dict[str, Any]]] = None,
    unverified_claims: Optional[list[dict[str, Any]]] = None,
) -> tuple[str, dict[str, Any]]:
    """
    Returns:
      - markdown_report: fully formatted scientific report with comprehensive synthesis
      - report_data: structured metadata
    """
    lang = normalize_language_code(answer_language) or detect_language(query, default="vi")
    title = f"Research Report: {query}" if lang == "en" else f"Báo cáo Nghiên cứu: {query}"
    verified_claims = [
        c if isinstance(c, dict) else (c.to_dict() if hasattr(c, "to_dict") else {"claim": str(c), "claim_text": str(c), "text": str(c)})
        for c in (verified_claims or [])
    ]
    rejected_claims = [
        c if isinstance(c, dict) else (c.to_dict() if hasattr(c, "to_dict") else {"claim": str(c), "claim_text": str(c), "text": str(c)})
        for c in (rejected_claims or [])
    ]
    # Use an explicit terminal status, including for older runners that only emitted a refusal.
    # A contradicted refusal must go through the same evidence checks as other drafts, EXCEPT
    # when zero documents/claims exist (e.g. invalid RetrievalScope like out-of-range page 99).
    terminal = (
        answer_status
        if (
            not rejected_claims
            or (
                answer_status in {"NOT_FOUND_IN_DOCUMENT", "INSUFFICIENT_EVIDENCE"}
                and not retrieved_docs
                and not verified_claims
            )
        )
        else None
    )
    if not terminal and not rejected_claims and not verified_claims:
        ans_cf = (answer or "").casefold()
        if "hoàn toàn không được đề cập" in ans_cf or "is not mentioned in the provided sources" in ans_cf:
            terminal = "NOT_FOUND_IN_DOCUMENT"
        elif "vui lòng cung cấp thêm chi tiết" in ans_cf or "please clarify which specific aspect" in ans_cf:
            terminal = "CLARIFICATION_NEEDED"
    is_ood = terminal == "NOT_FOUND_IN_DOCUMENT"
    is_ambiguous = terminal == "CLARIFICATION_NEEDED"
    sources_to_process = [] if is_ood else list(retrieved_docs or [])
    if is_ood or is_ambiguous:
        verified_claims = []

    rejected_texts = {get_claim_text(c).strip().casefold() for c in rejected_claims}
    verified_claims = [c for c in verified_claims if get_claim_text(c).strip()
                       and get_claim_text(c).strip().casefold() not in rejected_texts
                       and str(c.get("status", "support")).lower() in {"support", "supported"}]
    linked_ids = {
        evidence_id
        for claim in verified_claims
        for evidence_id in _claim_evidence_ids(claim)
    }
    linked_spans = [
        span for span in (evidence_spans or [])
        if isinstance(span, dict) and (
            (isinstance(span.get("id"), str) and span["id"] in linked_ids)
            or (isinstance(span.get("unit_id"), str) and span["unit_id"] in linked_ids)
            or (isinstance(span.get("source_unit_id"), str) and span["source_unit_id"] in linked_ids)
        )
    ]
    span_id_counts = Counter(span["id"] for span in linked_spans if isinstance(span.get("id"), str))
    valid_spans = [
        span for span in linked_spans
        if span_id_counts.get(span.get("id"), 0) == 1 and evidence_quote(span).strip() and citation_location(span)
    ]
    spans_by_id = {}
    for span in valid_spans:
        sid = span.get("id")
        if sid and sid not in spans_by_id:
            spans_by_id[sid] = span
        uid = span.get("unit_id") or span.get("source_unit_id")
        if uid and uid not in spans_by_id:
            spans_by_id[uid] = span

    for u in sources_to_process:
        if not isinstance(u, dict):
            continue
        uid = u.get("id") or u.get("chunk_id") or u.get("unit_id")
        if uid and uid in linked_ids and uid not in spans_by_id and (u.get("text") or u.get("content")):
            loc = citation_location(u)
            if loc:
                synth_span: dict[str, Any] = {
                    "id": uid,
                    "unit_id": uid,
                    "source_unit_id": uid,
                    "doc_id": loc[0],
                    "page_no": loc[1],
                    "quote": (u.get("text") or u.get("content") or "").strip()[:500],
                }
                if u.get("bbox") is not None:
                    synth_span["bbox"] = u.get("bbox")
                if u.get("page_rotation"):
                    synth_span["page_rotation"] = u.get("page_rotation")
                spans_by_id[uid] = synth_span

    unique_spans = list({id(s): s for s in spans_by_id.values()}.values())
    citation_references = build_citation_references(unique_spans)
    refs_by_target = {
        citation_target_key(spans_by_id[ref["evidence_id"]]): ref["ref_id"]
        for ref in citation_references
        if ref.get("evidence_id") in spans_by_id and citation_target_key(spans_by_id[ref["evidence_id"]]) is not None
    }
    doc_title_lookup = {}
    for doc in sources_to_process:
        document_id = str(doc.get("doc_id") or doc.get("document_id") or "").strip()
        title_value = doc.get("title") or doc.get("name") or doc.get("filename") or document_id
        if document_id:
            doc_title_lookup[document_id] = str(title_value).replace("\\", "/").rsplit("/", 1)[-1]

    references = []
    for ref in citation_references:
        document_id = ref["document_id"]
        span = spans_by_id.get(ref["evidence_id"])
        if not span:
            continue
        references.append({
            "ref_id": ref["ref_id"],
            "title": doc_title_lookup.get(document_id, document_id),
            "doc_id": document_id,
            "page_no": ref["page"],
            "preview": _safe_bibliography_preview(evidence_quote(span), max_len=180),
            "bbox": span.get("bbox"),
        })

    published_claims = []
    supported = []
    unlinked = []
    findings_lines = []
    summary_lines = []
    doc_claim_pairs: list[tuple[str, str]] = []
    claim_entries: list[tuple[str, list[int], list[str]]] = []
    ref_doc_lookup = {r["ref_id"]: r["doc_id"] for r in references}
    for claim in verified_claims:
        text = get_claim_text(claim).strip()
        claim_ref_ids: set[int] = set()
        for eid in _claim_evidence_ids(claim):
            if eid not in spans_by_id:
                continue
            sp = spans_by_id[eid]
            t_key = citation_target_key(sp)
            if t_key in refs_by_target:
                claim_ref_ids.add(refs_by_target[t_key])
        refs = sorted(claim_ref_ids)
        if not refs:
            unlinked.append(claim)
            continue
        supported.append(claim)
        published_claims.append({"text": text, "claim_ids": [claim.get("claim_id") or claim.get("id")],
                                 "ref_ids": refs, "evidence_ids": list(_claim_evidence_ids(claim))})
        doc_ids_for_claim = list(dict.fromkeys(ref_doc_lookup[r] for r in refs if r in ref_doc_lookup))
        if len(doc_ids_for_claim) == 1:
            doc_claim_pairs.append((doc_ids_for_claim[0], text))
        claim_entries.append((text, refs, doc_ids_for_claim))

    detected_conflicts = detect_cross_document_metric_conflicts(doc_claim_pairs)
    has_cross_doc_conflict = bool(detected_conflicts)

    for text, refs, doc_ids_for_claim in claim_entries:
        marks = " ".join(f"[{ref}]" for ref in refs)
        escaped = _escape_raw_citations(text)
        if has_cross_doc_conflict and len(doc_ids_for_claim) == 1:
            d_label = doc_title_lookup.get(doc_ids_for_claim[0], doc_ids_for_claim[0])
            line = f"**{_escape_raw_citations(d_label)}:** {escaped} {marks}"
        else:
            line = f"{escaped} {marks}"
        summary_lines.append(line)
        finding_prefix = "Finding" if lang == "en" else "Nhận định"
        findings_lines.append(f"- **{finding_prefix} {len(findings_lines)+1}:** {line}")

    verified_claims = supported
    incoming_summary = dict(verification_summary) if isinstance(verification_summary, dict) else {}
    contradicted_claims = [
        rc for rc in rejected_claims
        if str(rc.get("status") or rc.get("verification_status") or "").strip().lower()
        in {"contradict", "contradicted", "refuted"}
    ]
    insufficient_claims = [rc for rc in rejected_claims if rc not in contradicted_claims]

    seen_claim_texts = {
        get_claim_text(c).strip().casefold()
        for c in (*verified_claims, *rejected_claims, *unlinked)
        if get_claim_text(c).strip()
    }
    truly_unverified: list[dict[str, Any]] = []
    for uv in (unverified_claims or []):
        uv_dict = (
            uv if isinstance(uv, dict)
            else (uv.to_dict() if hasattr(uv, "to_dict") else {"text": str(uv)})
        )
        uv_txt = get_claim_text(uv_dict).strip()
        if uv_txt and uv_txt.casefold() not in seen_claim_texts:
            seen_claim_texts.add(uv_txt.casefold())
            truly_unverified.append(uv_dict)

    effective_audit_dropped = max(
        len(unlinked),
        int(incoming_summary.get("audit_dropped_count", 0) or 0),
    )
    effective_gap_count = max(
        len(evidence_gaps or []),
        int(incoming_summary.get("evidence_gap_count", 0) or 0),
    )
    incoming_norm = normalize_verification_status(verification_status or incoming_summary.get("status"))
    auto_v_status, resolved_v_summary = resolve_verification_status(
        supported_count=len(verified_claims),
        contradicted_count=max(len(contradicted_claims), int(incoming_summary.get("contradicted_count", 0) or 0)),
        insufficient_count=max(len(insufficient_claims), int(incoming_summary.get("insufficient_count", 0) or 0)),
        unverified_count=max(len(truly_unverified), int(incoming_summary.get("unverified_count", 0) or 0)),
        audit_dropped_count=effective_audit_dropped,
        evidence_gap_count=effective_gap_count,
        answer_status=answer_status or terminal,
        verification_complete=bool(incoming_summary.get("verification_complete", True)),
        budget_exhausted=bool(incoming_summary.get("budget_exhausted", False)),
        is_escalation=("escalated_report" in (incoming_summary.get("reasons") or [])),
        audit_failed=bool(incoming_summary.get("audit_failed", False)),
        verification_error=incoming_summary.get("error"),
        abstention_justified=bool(incoming_summary.get("abstention_justified", False)),
        extraction_caveats=incoming_summary.get("extraction_caveats") or [],
        nli_degraded_to_deterministic=bool(incoming_summary.get("nli_degraded_to_deterministic", False)),
        post_writer_fallback_triggered=bool(incoming_summary.get("post_writer_fallback_triggered", False)),
    )
    # Honor higher-severity explicit upstream status (e.g. fail-closed VERIFICATION_FAILED or escalated PARTIAL_EVIDENCE)
    _severity_rank = {
        VerificationStatus.SUPPORTED: 0,
        VerificationStatus.PARTIAL_EVIDENCE: 1,
        VerificationStatus.INSUFFICIENT_EVIDENCE: 2,
        VerificationStatus.CONTRADICTED: 3,
        VerificationStatus.VERIFICATION_FAILED: 4,
    }
    if incoming_norm is not None and _severity_rank[incoming_norm] > _severity_rank[auto_v_status]:
        # Never promote to INSUFFICIENT_EVIDENCE if supported claims exist unless incoming was CONTRADICTED/VERIFICATION_FAILED
        if not (incoming_norm == VerificationStatus.INSUFFICIENT_EVIDENCE and len(verified_claims) > 0):
            auto_v_status = incoming_norm
            resolved_v_summary["status"] = auto_v_status.value
            resolved_v_summary["label"] = verification_status_label(auto_v_status, lang="en")
            resolved_v_summary["label_vi"] = verification_status_label(auto_v_status, lang="vi")
            resolved_v_summary["legacy_confidence"] = legacy_confidence_from_status(auto_v_status)

    pre_research_exit = bool(is_ambiguous or is_pre_research_control_status(answer_status))
    resolved_v_status: Optional[str] = None if pre_research_exit else auto_v_status.value

    if resolved_v_status == VerificationStatus.VERIFICATION_FAILED.value:
        status_label = "VERIFICATION_FAILED"
        summary_narrative = (
            "Unable to complete verification for the candidate answer. Output cannot be published as verified."
            if lang == "en"
            else "Không thể hoàn tất quá trình kiểm chứng câu trả lời. Kết quả không được xuất dưới dạng đã xác minh."
        )
    elif summary_lines:
        dedup_summary = list(dict.fromkeys(summary_lines))
        if terminal == "INSUFFICIENT_EVIDENCE":
            status_label = "INSUFFICIENT_EVIDENCE"
            insuff_banner = (
                "Insufficient numerical evidence in the selected documents; the source explicitly states:"
                if lang == "en"
                else "Chưa đủ bằng chứng số liệu trong tài liệu được chọn; tài liệu nêu rõ:"
            )
            summary_narrative = insuff_banner + "\n\n" + "\n\n".join(dedup_summary)
        else:
            status_label = "ANSWERED_DIRECT_QUOTE"
            if has_cross_doc_conflict:
                conflict_banner = (
                    "> **Cross-Document Discrepancy Notice:** Conflicting numeric values are reported across the selected documents; each source is attributed separately below."
                    if lang == "en"
                    else "> **Lưu ý Sai khác Số liệu Giữa các Tài liệu:** Các tài liệu ghi nhận các giá trị khác nhau (có sự mâu thuẫn số liệu); kết quả từng tài liệu được tách riêng bên dưới."
                )
                summary_narrative = conflict_banner + "\n\n" + "\n\n".join(dedup_summary)
            else:
                if verified_table_md and verified_table_md.strip():
                    details_hdr = (
                        "**Verified Key Details:**"
                        if lang == "en"
                        else "**Chi tiết đã xác minh theo nguồn:**"
                    )
                    bullet_notes = "\n".join(f"- {item}" for item in dedup_summary)
                    summary_narrative = f"{verified_table_md.strip()}\n\n{details_hdr}\n{bullet_notes}"
                else:
                    summary_narrative = "\n\n".join(dedup_summary)
    elif is_ood:
        status_label = "NOT_FOUND_IN_DOCUMENT"
        if answer and any(
            tok in answer.lower()
            for tok in (
                "table ", "bảng ", "unverified", "kiểm chứng",
                "không cung cấp thông tin về", "requested information about",
                "không tồn tại", "does not exist", "out of range",
                "phạm vi tài liệu", "document scope", "tối đa ", "maximum ",
            )
        ):
            summary_narrative = _escape_raw_citations(answer)
        else:
            summary_narrative = localized_status_message(
                "NOT_FOUND_IN_DOCUMENT",
                language=lang,
                query=_escape_raw_citations(query),
            )
    elif is_ambiguous:
        status_label = "CLARIFICATION_NEEDED"
        if answer and detect_language(answer, default=lang) == lang:
            summary_narrative = _escape_raw_citations(answer)
        else:
            summary_narrative = localized_status_message("CLARIFICATION_NEEDED", language=lang, query=query)
    else:
        status_label = "INSUFFICIENT_EVIDENCE"
        if resolved_v_status == VerificationStatus.CONTRADICTED.value:
            summary_narrative = (
                "Draft claims contradicted the selected source documents and were withheld from verified findings."
                if lang == "en"
                else "Các nhận định trong bản nháp mâu thuẫn với tài liệu nguồn đã chọn và đã bị loại khỏi kết luận xác minh."
            )
        else:
            attr_gaps = [
                g for g in (evidence_gaps or [])
                if isinstance(g, dict) and g.get("gap_type") == "missing_attribute"
            ]
            if attr_gaps:
                from core.answerability import assess_answerability, build_attribute_refusal_message

                _ans = assess_answerability(query, [], [])
                summary_narrative = build_attribute_refusal_message(query, _ans, answer_language=lang)
            elif answer and any(
                tok in answer.lower()
                for tok in (
                    "ocr", "không trích xuất được", "trang trống", "blank page",
                    "no readable text", "unreadable", "scan mờ", "không thể đọc",
                    "phạm vi tài liệu", "document scope",
                )
            ):
                summary_narrative = _escape_raw_citations(answer)
            else:
                summary_narrative = localized_status_message("INSUFFICIENT_EVIDENCE", language=lang, query=query)

    findings_str = "\n".join(findings_lines) or (
        "> *No verified findings linked to source pages.*"
        if lang == "en"
        else "> *Chưa có nhận định được xác minh và gắn với trang nguồn.*"
    )

    # 3.9 Status-specific structured transparency sections (kept outside `summary_narrative`
    # so post-Writer prose verification strictly audits verified findings only).
    partial_missing_md = ""
    if resolved_v_status == VerificationStatus.PARTIAL_EVIDENCE.value:
        missing_bullets: list[str] = []
        for u_clm in unlinked:
            c_txt = _escape_raw_citations(get_claim_text(u_clm))
            if c_txt:
                missing_bullets.append(
                    f"- {c_txt} *(Unverified citation link)*"
                    if lang == "en"
                    else f"- {c_txt} *(Chưa gắn kết được trích dẫn hợp lệ)*"
                )
        for ic in insufficient_claims:
            c_txt = _escape_raw_citations(get_claim_text(ic))
            rsn = str(ic.get("reason") or ic.get("reasoning") or "").strip()
            if c_txt:
                missing_bullets.append(
                    f"- {c_txt}" + (f" — *{rsn}*" if rsn else "")
                )
        for uv in truly_unverified:
            c_txt = _escape_raw_citations(get_claim_text(uv))
            if c_txt:
                missing_bullets.append(
                    f"- {c_txt} *(Not verified within budget)*"
                    if lang == "en"
                    else f"- {c_txt} *(Chưa kịp kiểm chứng trong ngân sách)*"
                )
        if not missing_bullets:
            for gap in (evidence_gaps or [])[:5]:
                if isinstance(gap, dict) and str(gap.get("missing_aspect") or "").strip():
                    missing_bullets.append(f"- {_escape_raw_citations(str(gap['missing_aspect']).strip())}")
        if missing_bullets:
            partial_missing_md = "\n".join(missing_bullets[:8])

    contradiction_notice_md = ""
    if resolved_v_status == VerificationStatus.CONTRADICTED.value:
        contra_bullets: list[str] = []
        for cc in contradicted_claims:
            c_txt = _escape_raw_citations(get_claim_text(cc))
            rsn = str(cc.get("reason") or cc.get("reasoning") or "").strip()
            if c_txt:
                contra_bullets.append(
                    f"- **{c_txt}** — {rsn or ('Conflicts with source evidence' if lang == 'en' else 'Mâu thuẫn với bằng chứng nguồn')}"
                )
        if contra_bullets:
            contradiction_notice_md = "\n".join(contra_bullets[:8])

    # 4. Disclaimers for ungrounded / contradicted assertions
    disclaimer_block = ""
    if rejected_claims or unlinked or truly_unverified:
        unlinked_suffix = "*(Unverified citation)*" if lang == "en" else "*(Trích dẫn chưa xác minh)*"
        disclaimer_lines = [
            f"- {_escape_raw_citations(get_claim_text(c))} {unlinked_suffix}"
            for c in unlinked
        ]
        for rc in contradicted_claims:
            c_txt = get_claim_text(rc)
            if lang == "en":
                disclaimer_lines.append(
                    f"- **[Contradicted]** *{c_txt}* — Reason: {rc.get('reason') or rc.get('reasoning') or 'Conflicts with source document'}"
                )
            else:
                disclaimer_lines.append(
                    f"- **[Mâu thuẫn]** *{c_txt}* — Lý do: {rc.get('reason') or rc.get('reasoning') or 'Mâu thuẫn với tài liệu nguồn'}"
                )
        for rc in insufficient_claims:
            c_txt = get_claim_text(rc)
            if lang == "en":
                disclaimer_lines.append(
                    f"- [Insufficient Evidence] *{c_txt}* — Reason: {rc.get('reason') or rc.get('reasoning') or 'Insufficient supporting evidence'}"
                )
            else:
                disclaimer_lines.append(
                    f"- [Chưa đủ bằng chứng] *{c_txt}* — Lý do: {rc.get('reason') or rc.get('reasoning') or 'Thiếu bằng chứng xác thực'}"
                )
        for uv in truly_unverified:
            c_txt = get_claim_text(uv)
            if lang == "en":
                disclaimer_lines.append(f"- [Unverified] *{c_txt}* — Reason: Verification did not complete for this claim.")
            else:
                disclaimer_lines.append(f"- [Chưa kiểm chứng] *{c_txt}* — Lý do: Nhận định chưa hoàn tất bước thẩm định.")
        disclaimer_heading = (
            "### [Note] Unverified, Insufficient, or Contradicted Assertions:"
            if lang == "en"
            else "### [Lưu ý] Các nhận định chưa xác minh, thiếu căn cứ hoặc mâu thuẫn:"
        )
        disclaimer_block = f"\n\n{disclaimer_heading}\n" + "\n".join(disclaimer_lines)

    # 5. Bibliography block
    ref_lines = []
    for r in references:
        ref_title = _escape_raw_citations(r["title"])
        preview = _escape_raw_citations(r["preview"])
        page_label = "Page" if lang == "en" else "Trang"
        ref_lines.append(f"[{r['ref_id']}] **{ref_title}** ({page_label} {r['page_no']}). *\"{preview}...\"*")
    bib_str = "\n".join(ref_lines) if ref_lines else (
        "*No citations linked to a verified finding.*"
        if lang == "en"
        else "*Chưa có trích dẫn gắn với một nhận định đã xác minh.*"
    )

    if is_ambiguous:
        display_status_code = "CLARIFICATION_NEEDED"
    elif is_ood and resolved_v_status == VerificationStatus.INSUFFICIENT_EVIDENCE.value:
        display_status_code = "NOT_FOUND_IN_DOCUMENT"
    else:
        display_status_code = resolved_v_status or status_label
    status_tag = f"[`{display_status_code}`]"

    # Format display math blocks `$$...$$` cleanly on their own lines for KaTeX aesthetics,
    # promote bare LaTeX equations without slicing inside `\command{...}`, and wrap bare inline LaTeX symbols.
    _DISPLAY_LATEX_CMD_RE = re.compile(
        r"\\(?:frac|dfrac|tfrac|sqrt|sum|prod|left|right|text|mathcal|mathbf|boldsymbol|mathbb|"
        r"tilde|hat|widehat|widetilde|bar|overline|partial|nabla|begin|leftarrow|gets|rightarrow|mapsto|cdot)\b"
    )
    _INLINE_LATEX_CMD_RE = re.compile(
        r"\\(?:alpha|beta|gamma|delta|epsilon|varepsilon|theta|vartheta|lambda|mu|nu|xi|pi|rho|sigma|Sigma|tau|phi|varphi|psi|omega|Omega|Delta|Gamma|Lambda|Phi|Psi|Theta|"
        r"mathcal|mathbf|boldsymbol|mathbb|tilde|hat|widehat|widetilde|bar|overline|partial|nabla|sqrt|"
        r"leftarrow|gets|rightarrow|to|mapsto|approx|propto|sim|le|ge|leq|geq|neq|times|cdot|infty)\b"
    )
    _BARE_LATEX_TYPO_RE = re.compile(
        r"(?<!\\)\b(mathbf|boldsymbol|mathcal|mathbb|mathrm|text|tilde|hat|widehat|widetilde|bar|overline)\s*\{"
    )
    _GREEK_SUB_TYPO_RE = re.compile(
        r"([_^])\s*(alpha|beta|gamma|delta|epsilon|theta|lambda|mu|sigma|tau|phi|psi|omega)\b"
    )
    _VI_NON_ASCII_RE = re.compile(r"[àáảãạăắằẳẵặâấầẩẫậđèéẻẽẹêếềểễệìíỉĩịòóỏõọôốồổỗộơớờởỡợùúủũụưứừửữựỳýỷỹỵ]", re.IGNORECASE)

    def _braces_balanced(s: str) -> bool:
        depth = 0
        for ch in s:
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth < 0:
                    return False
        return depth == 0

    def _fix_minor_latex_typos(s: str) -> str:
        fixed = _BARE_LATEX_TYPO_RE.sub(r"\\\1{", s)
        fixed = _GREEK_SUB_TYPO_RE.sub(r"\1\\\2", fixed)
        return fixed

    _MATH_RELATION_RE = re.compile(
        r"(?::=|\\leftarrow|\\gets|\\rightarrow|\\mapsto|\\approx|\\propto|\\sim|(?<![<>!=])=(?!=))"
    )

    def _find_bare_equation_span(ln: str) -> tuple[int, int] | None:
        """
        Finds the start and end offsets of a bare LaTeX display equation containing a relation
        (`=`, `:=`, `\\leftarrow`, `\\gets`, `\\rightarrow`, `\\mapsto`, `\\approx`, `\\propto`, `\\sim`)
        without slicing inside a `\\command{...}` token or overlapping existing `$...$` spans.
        """
        existing_math_spans = [
            (m.start(), m.end()) for m in re.finditer(r"(?<!\\)\$[^$\n]+?(?<!\\)\$", ln)
        ]

        def _inside_existing_math(pos: int) -> bool:
            return any(s <= pos < e for s, e in existing_math_spans)

        # Locate the first display-worthy math relation operator outside existing `$...$` spans
        rel_matches = list(_MATH_RELATION_RE.finditer(ln))
        if not rel_matches:
            return None
        for rel_m in rel_matches:
            rel_pos = rel_m.start()
            if _inside_existing_math(rel_pos):
                continue
            # Scan forward in `tail` respecting `{...}` brace depth so we stop cleanly before
            # trailing citations `[1]`, sentence periods, `$` delimiters, or Vietnamese prose outside `{...}`.
            tail = ln[rel_m.end():]
            brace_d_fwd = 0
            tail_end = len(tail)
            idx_f = 0
            while idx_f < len(tail):
                ch_f = tail[idx_f]
                if ch_f == "{":
                    brace_d_fwd += 1
                    idx_f += 1
                    continue
                if ch_f == "}":
                    if brace_d_fwd > 0:
                        brace_d_fwd -= 1
                    idx_f += 1
                    continue
                if brace_d_fwd == 0:
                    if ch_f == "$":
                        tail_end = idx_f
                        break
                    if re.match(r"\s*\[\d+\]", tail[idx_f:]):
                        tail_end = idx_f
                        break
                    if re.match(r"\.\s*(?:\[\d+\]|[A-ZÀ-Ỹ]|$)", tail[idx_f:]):
                        tail_end = idx_f
                        break
                    m_vi = re.match(r"\s+([A-Za-zÀ-Ỹà-ỹ]+)", tail[idx_f:])
                    if m_vi and _VI_NON_ASCII_RE.search(m_vi.group(1)):
                        tail_end = idx_f
                        break
                idx_f += 1
            eq_end = rel_m.end() + tail_end
            # Scan backwards from rel_pos over valid math LHS tokens (balanced (), {}, [], \cmds, identifiers)
            # stopping cleanly at prose separators (`:`, `$`, non-ASCII Vietnamese prose words, or long English words)
            lhs_region = ln[:rel_pos]
            eq_start = rel_pos
            i = rel_pos - 1
            paren_d = 0
            brace_d = 0
            brack_d = 0
            while i >= 0:
                if _inside_existing_math(i):
                    break
                ch = lhs_region[i]
                if ch == "$":
                    break
                if ch == ")":
                    paren_d += 1
                    eq_start = i
                    i -= 1
                    continue
                if ch == "(":
                    if paren_d > 0:
                        paren_d -= 1
                        eq_start = i
                        i -= 1
                        continue
                    break
                if ch == "}":
                    brace_d += 1
                    eq_start = i
                    i -= 1
                    continue
                if ch == "{":
                    if brace_d > 0:
                        brace_d -= 1
                        eq_start = i
                        i -= 1
                        continue
                    break
                if ch == "]":
                    brack_d += 1
                    eq_start = i
                    i -= 1
                    continue
                if ch == "[":
                    if brack_d > 0:
                        brack_d -= 1
                        eq_start = i
                        i -= 1
                        continue
                    break
                if paren_d > 0 or brace_d > 0 or brack_d > 0:
                    eq_start = i
                    i -= 1
                    continue
                if ch in " \t":
                    # Peek left of whitespace: continue only if preceded by a math token/command/operator
                    j = i
                    while j >= 0 and lhs_region[j] in " \t":
                        j -= 1
                    if j < 0 or _inside_existing_math(j):
                        break
                    prev_ch = lhs_region[j]
                    if prev_ch in "})]^_+-*/|":
                        eq_start = j
                        i = j
                        continue
                    # Check if the token ending at j is a LaTeX command, subscripted/superscripted symbol (`m_t`, `g_t^2`), or short math symbol
                    k = j
                    while k >= 0 and (lhs_region[k].isalnum() or lhs_region[k] in "_^\\"):
                        k -= 1
                    tok = lhs_region[k + 1 : j + 1]
                    if (
                        tok.startswith("\\")
                        or ("_" in tok and tok.isascii())
                        or ("^" in tok and tok.isascii())
                        or (len(tok) <= 2 and tok.isascii() and tok.lower() not in {"is", "of", "in", "to", "at", "by", "as", "la", "va", "co"})
                    ):
                        eq_start = k + 1
                        i = k
                        continue
                    break
                if ch in "_^+-*/|,.'\\":
                    eq_start = i
                    i -= 1
                    continue
                if ch.isascii() and ch.isalnum():
                    # Consume the whole word/command ending at i so we NEVER cut mid-token or mid-\command
                    k = i
                    while k >= 0 and (lhs_region[k].isalnum() or lhs_region[k] in "_^\\"):
                        k -= 1
                    tok = lhs_region[k + 1 : i + 1]
                    # Check if this token is prose (non-ASCII / multi-letter plain word not starting with `\`)
                    if tok.startswith("\\") or "_" in tok or "^" in tok or len(tok) <= 2 or (i + 1 < len(lhs_region) and lhs_region[i + 1] in "({_^"):
                        eq_start = k + 1
                        i = k
                        continue
                    break
                break

            cand = ln[eq_start:eq_end].strip().rstrip(".")
            if (
                cand
                and "$" not in cand
                and _DISPLAY_LATEX_CMD_RE.search(cand)
                and _braces_balanced(cand)
                and not any(not (eq_end <= s or eq_start >= e) for s, e in existing_math_spans)
            ):
                return eq_start, eq_end
        return None

    def _wrap_inline_latex_prose(segment: str) -> str:
        """Wraps remaining bare inline LaTeX tokens/short assignments in `$...$` inside a non-math prose segment."""
        if not segment:
            return segment
        if "`" in segment and re.search(r"`[^`]+`", segment):
            # Preserve inline code spans by splitting on paired backticks
            parts = re.split(r"(`[^`]+`)", segment)
            return "".join(
                p if (p.startswith("`") and p.endswith("`") and len(p) >= 2) else _wrap_inline_latex_prose(p)
                for p in parts
            )
        out_seg = _fix_minor_latex_typos(segment)
        # 1. Bare inline LaTeX assignment, e.g. `\alpha_N = 0.076`, `\epsilon = 10^{-8}`, `\tilde{\beta}_t = 0.02`
        out_seg = re.sub(
            r"(?<!\$)(\\(?:[a-zA-Z]+)(?:\{[^{}]+\})*(?:[_^](?:\{[^{}]+\}|\\[a-zA-Z]+|[A-Za-z0-9]+))*\s*(?:=|:=|\\leftarrow|\\gets|\\rightarrow|\\mapsto|\\approx|\\sim|\\propto)\s*[+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?(?:\s*\^\s*(?:\{[^{}]+\}|[+-]?\d+))?)(?!\$)",
            r"$\1$",
            out_seg,
        )
        # 2. Bare inline LaTeX commands/symbols with optional subscripts/superscripts/args, e.g. `\epsilon_\theta`, `\widehat{m}_t`, `\alpha_N`
        parts_math = re.split(r"(\$[^$\n]+\$)", out_seg)
        rebuilt: list[str] = []
        for pm in parts_math:
            if pm.startswith("$") and pm.endswith("$"):
                rebuilt.append(pm)
            else:
                pm_w = re.sub(
                    r"(\\(?:alpha|beta|gamma|delta|epsilon|varepsilon|theta|vartheta|lambda|mu|nu|xi|pi|rho|sigma|Sigma|tau|phi|varphi|psi|omega|Omega|Delta|Gamma|Lambda|Phi|Psi|Theta|"
                    r"tilde|hat|widehat|widetilde|bar|overline|mathbf|boldsymbol|mathcal|mathbb|sqrt|nabla|partial|leftarrow|gets|rightarrow|mapsto|cdot|times)(?:\{[^{}]+\})*(?:[_^](?:\{[^{}]+\}|\\[a-zA-Z]+|[A-Za-z0-9]+))*)",
                    r"$\1$",
                    pm,
                )
                rebuilt.append(pm_w)
        return "".join(rebuilt)

    _LARGE_INLINE_PROMOTE_CMD_RE = re.compile(
        r"\\(?:begin\{|frac|dfrac|sum|prod|int|sqrt|leftarrow|gets|widehat|widetilde|nabla|mathbb\{E\}|mathcal\{N\}|left\s*[\[\(\{])"
    )

    def _clean_post_display_math_tail(tail_text: str) -> str:
        """
        Strips orphan leading `,` / `;` / `.` immediately following a promoted display-math block
        (e.g. `, trong đó $A_i$...` -> `Trong đó $A_i$...`) so the continuation paragraph reads cleanly.
        """
        cleaned = (tail_text or "").lstrip()
        if not cleaned:
            return ""
        if cleaned[0] in ",;.":
            rest = cleaned[1:].lstrip()
            if rest and rest[0].isalpha() and rest[0].islower():
                rest = rest[0].upper() + rest[1:]
            return rest
        return cleaned

    def _promote_large_inline_math(ln: str) -> str:
        """
        Promotes complex inline `$...$` equations (matrices `\\begin{bmatrix}`, multi-level fractions,
        long equations with relations) onto centered textbook display blocks `$$\\n...\\n$$`,
        while keeping short inline symbols/assignments (`$\\alpha_N$`, `$2^{-\\alpha_N} = 0.95$`) inline.
        """
        if "$" not in ln or "$$" in ln:
            return ln
        matches = list(re.finditer(r"(?<!\\)\$([^$\n]+?)(?<!\\)\$", ln))
        if not matches:
            return ln
        # Find the first display-worthy inline math span on this line
        target_m = None
        for m in matches:
            expr = m.group(1).strip()
            if not expr or not _braces_balanced(expr):
                continue
            has_env = "\\begin{" in expr
            has_rel = bool(_MATH_RELATION_RE.search(expr))
            has_big_cmd = bool(_LARGE_INLINE_PROMOTE_CMD_RE.search(expr))
            if has_env or (has_rel and len(expr) >= 24 and (has_big_cmd or len(expr) >= 48)):
                target_m = m
                break
        if target_m is None:
            return ln

        expr_clean = _fix_minor_latex_typos(target_m.group(1).strip())
        before = ln[: target_m.start()].rstrip()
        after = ln[target_m.end() :].lstrip()
        # If only trailing period + citation(s) remain after the promoted equation (e.g. `. [1]`),
        # attach the citation cleanly to the intro sentence so no orphan `. [1]` floats below `$$`.
        m_only_cite = re.match(r"^[.,;]?\s*((?:\[\d+\]\s*)+)\.?$", after)
        if m_only_cite:
            cite_str = m_only_cite.group(1).strip()
            if before:
                before = f"{before} {cite_str}"
                after = ""
            else:
                after = cite_str
        else:
            after = _clean_post_display_math_tail(after)
        parts_out = []
        if before:
            parts_out.append(before)
        parts_out.append(f"$$\n{expr_clean}\n$$")
        if after:
            parts_out.append(_promote_large_inline_math(after))
        return "\n\n".join(parts_out)

    def _polish_display_math(md_text: str) -> str:
        out = md_text
        if "$$" in out:
            # Normalize display blocks `$$...$$` onto their own lines; if an orphan `. [1]`
            # immediately trails the closing `$$`, move the citation onto the preceding intro text.
            def _norm_disp(m: re.Match) -> str:
                eq_body = _fix_minor_latex_typos(m.group(1).strip())
                trail_cite = (m.group(2) or "").strip()
                prefix_cite = f" {trail_cite}" if trail_cite else ""
                return f"{prefix_cite}\n\n$$\n{eq_body}\n$$\n\n"

            out = re.sub(
                r"[ \t]*\$\$\s*([\s\S]*?)\s*\$\$[ \t]*(?:[.,;]?\s*((?:\[\d+\]\s*)+)(?=\s*(?:\n|$)))?",
                _norm_disp,
                out,
            )
            # Clean any orphan leading comma/semicolon at the start of a paragraph immediately after `$$`
            out = re.sub(
                r"(\n\$\$\n\n)[,;][ \t]+([a-zà-ỹ])",
                lambda m: m.group(1) + m.group(2).upper(),
                out,
            )

        in_fence = False
        in_display_math = False
        new_lines: list[str] = []
        for ln in out.splitlines():
            stripped = ln.strip()
            if stripped.startswith("```"):
                in_fence = not in_fence
                new_lines.append(ln)
                continue
            if not in_fence and stripped == "$$":
                in_display_math = not in_display_math
                new_lines.append(ln)
                continue
            if in_fence or in_display_math or stripped.startswith(("#", "|", ">")) or "$$" in ln:
                new_lines.append(ln)
                continue
            ln_fixed = _fix_minor_latex_typos(ln) if ("\\" in ln or _BARE_LATEX_TYPO_RE.search(ln)) else ln
            # Repair split scientific exponents dangling right after a closing `$` (e.g. `$\epsilon = 10$^{-8}` -> `$\epsilon = 10^{-8}$`)
            if "$" in ln_fixed:
                ln_fixed = re.sub(
                    r"(\$[^$\n]+?)\$(\s*(?:\^\s*(?:\{[^{}]+\}|[+-]?[A-Za-z0-9]+)|_\s*(?:\{[^{}]+\}|[A-Za-z0-9]+))+)",
                    r"\1\2$",
                    ln_fixed,
                )
            # If a bare LaTeX equation on this line was fragmented by partial `$...$` wraps around individual Greek symbols
            # (e.g. `m_t \leftarrow $\beta_1$ \cdot m_{t-1}`), merge those inline math fragments before equation detection.
            if "$" in ln_fixed and "$$" not in ln_fixed:
                outside_dollar = re.sub(r"(?<!\\)\$[^$\n]+?(?<!\\)\$", " ", ln_fixed)
                if _DISPLAY_LATEX_CMD_RE.search(outside_dollar) and _MATH_RELATION_RE.search(outside_dollar):
                    ln_merged = re.sub(
                        r"(?<!\\)\$([^$\n]{1,40}?)(?<!\\)\$",
                        lambda m: m.group(1) if not _VI_NON_ASCII_RE.search(m.group(1)) else m.group(0),
                        ln_fixed,
                    )
                    if _find_bare_equation_span(ln_merged) is not None:
                        ln_fixed = ln_merged
            if _DISPLAY_LATEX_CMD_RE.search(ln_fixed):
                span = _find_bare_equation_span(ln_fixed)
                if span is not None:
                    eq_start, eq_end = span
                    eq_s = ln_fixed[eq_start:eq_end].strip().rstrip(".")
                    prefix = _wrap_inline_latex_prose(ln_fixed[:eq_start].rstrip())
                    suffix = ln_fixed[eq_end:].lstrip()
                    m_only_cite = re.match(r"^[.,;]?\s*((?:\[\d+\]\s*)+)\.?$", suffix)
                    if m_only_cite:
                        cite_str = m_only_cite.group(1).strip()
                        if prefix:
                            prefix = f"{prefix} {cite_str}"
                            suffix = ""
                        else:
                            suffix = cite_str
                    else:
                        suffix = _clean_post_display_math_tail(suffix)
                    suffix = _wrap_inline_latex_prose(suffix)
                    new_lines.append(f"{prefix}\n\n$$\n{eq_s}\n$$\n\n{suffix}".strip())
                    continue
            if _INLINE_LATEX_CMD_RE.search(ln_fixed):
                # Split around any existing `$...$` spans so we never double-wrap existing inline math
                segs = re.split(r"((?<!\\)\$[^$\n]+\$)", ln_fixed)
                wrapped_ln = "".join(
                    seg if (seg.startswith("$") and seg.endswith("$")) else _wrap_inline_latex_prose(seg)
                    for seg in segs
                )
                new_lines.append(_promote_large_inline_math(wrapped_ln))
            else:
                new_lines.append(_promote_large_inline_math(ln_fixed))
        return "\n".join(new_lines)

    # 3.1 Peer review & statistical audit block construction (omit when empty)
    audit_lines = []
    if statistical_audit:
        score = statistical_audit.get("score", 7.0)
        rating = statistical_audit.get("rating", "MODERATE_RIGOR")
        if lang == "en":
            audit_lines.append(f"- **Statistical Rigor Score:** `{score}/10.0` — *{rating}*")
        else:
            audit_lines.append(f"- **Điểm Liêm chính Thống kê (Statistical Rigor Score):** `{score}/10.0` — *{rating}*")
        for finding in statistical_audit.get("findings", []):
            audit_lines.append(f"  - {finding}")

    if code_verification and code_verification.get("status") == "PASS":
        if lang == "en":
            audit_lines.append(
                f"- **Formal Code Verification (Python Sandbox REPL):** `[PASS - VERIFIED]` ({code_verification.get('execution_time_ms', 0)}ms)"
            )
        else:
            audit_lines.append(
                f"- **Kiểm chứng Hình thức Mã nguồn (Python Sandbox REPL):** `[PASS - VERIFIED]` ({code_verification.get('execution_time_ms', 0)}ms)"
            )
        audit_lines.append(f"  ```text\n  {code_verification.get('output', '')}\n  ```")

    ext_caveats = resolved_v_summary.get("extraction_caveats") or []
    if ext_caveats:
        if lang == "en":
            audit_lines.append(
                f"- **Document Extraction Confidence Caveats:** {len(ext_caveats)} cited unit(s) came from lower-confidence OCR/chart extraction (`confidence < 0.75`):"
            )
        else:
            audit_lines.append(
                f"- **Lưu ý Độ tin cậy Trích xuất Tài liệu:** {len(ext_caveats)} đơn vị nguồn trích dẫn đến từ OCR/biểu đồ có độ tin cậy thấp (`confidence < 0.75`):"
            )
        for cav in ext_caveats[:5]:
            if isinstance(cav, dict):
                audit_lines.append(
                    f"  - `{cav.get('unit_id')}` ({cav.get('doc_id')}, p.{cav.get('page_no')}) — "
                    f"`{cav.get('extraction_method')}` (confidence={cav.get('confidence')})"
                )

    peer_review_body = "\n".join(audit_lines)

    # 3.2 Cross-Paper Benchmark Matrix & Genuine Research Gap Radar Synthesis
    unique_doc_titles = {
        re.sub(
            r"\.(?:pdf|md|txt)$",
            "",
            re.sub(r"^(?:gemini|doc)_[a-f0-9]+_", "", str(d.get("title") or d.get("name") or d.get("doc_id") or "")),
            flags=re.IGNORECASE,
        ).strip().lower()
        for d in (retrieved_docs or [])
        if str(d.get("title") or d.get("name") or d.get("doc_id") or "").strip()
    }
    if lang == "en":
        matrix_section_title = (
            "## 1. Cross-Paper Benchmark Matrix"
            if len(unique_doc_titles) >= 2
            else "## 1. Core Claims & Evidence Verification Matrix"
        )
    else:
        matrix_section_title = (
            "## 1. Ma trận So sánh Đa bài báo (Cross-Paper Benchmark Matrix)"
            if len(unique_doc_titles) >= 2
            else "## 1. Ma trận Luận điểm Cốt lõi & Đối soát Bằng chứng"
        )
    cited_docs = [{**span, "text": evidence_quote(span)} for span in spans_by_id.values()]
    matrix_md = build_cross_paper_matrix(query, cited_docs, verified_claims, lang=lang) if verified_claims else findings_str
    raw_gaps = detect_research_gaps_and_hypotheses(query, verified_claims, cited_docs, lang=lang) if cited_docs else []
    substantive_gaps = [g for g in raw_gaps if not g.get("is_boilerplate") and g.get("hypothesis_id") != "OBSERVATION-01"]
    gaps_md = format_gap_radar_markdown(substantive_gaps, lang=lang) if substantive_gaps else ""

    def _extract_claim_nli_conf(claim_obj: Any) -> Optional[float]:
        if not isinstance(claim_obj, dict):
            return None
        val = claim_obj.get("confidence")
        if isinstance(val, (int, float)) and not isinstance(val, bool) and 0.0 < float(val) <= 1.0:
            return float(val)
        rsn_txt = str(claim_obj.get("reason") or claim_obj.get("rationale") or claim_obj.get("reasoning") or "")
        m_p = re.search(r"\bp\s*=\s*(0\.\d+|1(?:\.0+)?)\b", rsn_txt)
        if m_p:
            try:
                p_val = float(m_p.group(1))
                if 0.0 < p_val <= 1.0:
                    return p_val
            except ValueError:
                return None
        return None

    def _format_supplementary_conf_tag(claim_obj: Any, rsn_str: str, lang_code: str) -> str:
        if not isinstance(claim_obj, dict):
            return "Needs manual source verification" if lang_code == "en" else "Cần đối chiếu thêm trong tài liệu gốc"
        sp = claim_obj.get("support_prob")
        c_val = _extract_claim_nli_conf(claim_obj)
        semantic_downgrade = "cổng ngữ nghĩa" in rsn_str.lower() or "semantic" in rsn_str.lower()
        if semantic_downgrade and c_val is not None:
            pct = int(round(c_val * 100))
            return (
                f"NLI support {pct}%, semantic guard advises verifying in source"
                if lang_code == "en"
                else f"NLI đồng thuận {pct}%, cổng ngữ nghĩa khuyên đối chiếu đoạn gốc"
            )
        if isinstance(sp, (int, float)) and not isinstance(sp, bool) and 0.0 <= float(sp) <= 1.0:
            pct = int(round(float(sp) * 100))
            return (
                f"NLI support probability {pct}% — verify in source"
                if lang_code == "en"
                else f"Xác suất đồng thuận NLI: {pct}% — nên đối chiếu đoạn gốc"
            )
        if c_val is not None:
            return (
                f"NLI uncertain (p={c_val:.2f}) — verify in source"
                if lang_code == "en"
                else f"NLI chưa đủ chắc chắn (p={c_val:.2f}) — nên đối chiếu đoạn gốc"
            )
        return "Needs manual source verification" if lang_code == "en" else "Cần đối chiếu thêm trong tài liệu gốc"

    verified_confs = [c for vc in verified_claims if (c := _extract_claim_nli_conf(vc)) is not None]
    nli_confidence_mean = round(sum(verified_confs) / len(verified_confs), 3) if verified_confs else None

    # Tier 2 (Supplementary Moderate-Confidence Notes): surface non-contradicted NLI-uncertain claims
    # that passed all deterministic numeric/entity/polarity guards so valid paraphrases are never silently lost,
    # while strictly withholding all CONTRADICT / unlinked / fabricated-number / OOD claims.
    supplementary_notes_md = ""
    if (
        insufficient_claims
        and not is_ood
        and not is_ambiguous
        and (bool(verified_claims) or bool(spans_by_id))
    ):
        corpus_check_txt = "\n".join(
            [evidence_quote(sp) for sp in spans_by_id.values()]
            + [str(d.get("text") or d.get("content") or "") for d in (retrieved_docs or []) if isinstance(d, dict)]
        )
        verified_norm_set = {
            " ".join(get_claim_text(vc).lower().split()) for vc in verified_claims if get_claim_text(vc)
        }
        supp_bullets: list[str] = []
        for ic in insufficient_claims:
            if not isinstance(ic, dict) or ic.get("answerability_mismatch"):
                continue
            c_txt_raw = get_claim_text(ic)
            if not c_txt_raw or " ".join(c_txt_raw.lower().split()) in verified_norm_set:
                continue
            rsn_str = str(ic.get("reason") or ic.get("rationale") or ic.get("reasoning") or "").strip()
            if not re.search(r"\b(?:nli|bge\s*nli|local\s*nli|specialist_nli)\b", rsn_str, re.IGNORECASE):
                continue
            # Never admit any claim whose numbers do not appear in the retrieved document evidence
            c_nums_supp = re.findall(r"(?<![A-Za-z0-9])\d+(?:[.,]\d+)?%?", c_txt_raw)
            if c_nums_supp and corpus_check_txt:
                if any(
                    (num.rstrip("%") not in corpus_check_txt and num.rstrip("%").replace(".", ",") not in corpus_check_txt and num.rstrip("%").replace(",", ".") not in corpus_check_txt)
                    for num in c_nums_supp
                ):
                    continue
            c_esc = _escape_raw_citations(c_txt_raw)
            conf_tag = _format_supplementary_conf_tag(ic, rsn_str, lang)
            supp_bullets.append(f"- {c_esc} *({conf_tag})*")
        if supp_bullets:
            supplementary_notes_md = "\n".join(supp_bullets[:6])

    display_summary = re.sub(r"\n{3,}", "\n\n", _polish_display_math(summary_narrative)).strip()

    if lang == "en":
        sec_idx = 1
        header_notes = f"> **Verification Status:** {status_tag}"
        if nli_confidence_mean is not None and verified_claims:
            header_notes += f"\n> **NLI Verification Confidence:** `{int(round(nli_confidence_mean * 100))}%` *(mean across {len(verified_confs)} verified finding(s))*"
        if resolved_v_status == VerificationStatus.PARTIAL_EVIDENCE.value and partial_missing_md:
            missing_cnt = len(unlinked) + len(insufficient_claims) + len(truly_unverified)
            header_notes += (
                f"\n> **Partial Coverage Notice:** {len(verified_claims)} finding(s) verified with citations; "
                f"{max(missing_cnt, len(evidence_gaps or []))} additional aspect(s) lacked sufficient verified evidence (see Audit Ledger)."
            )
        elif resolved_v_status == VerificationStatus.CONTRADICTED.value and contradiction_notice_md:
            header_notes += (
                f"\n> **Contradiction Notice:** {len(contradicted_claims)} draft assertion(s) conflicted with the source documents and were withheld from verified findings (see Audit Ledger)."
            )
        if resolved_v_status == VerificationStatus.CONTRADICTED.value:
            sec1_heading = (
                f"## {sec_idx}. Verified Findings (Contradicted Draft Assertions Withheld)"
                if verified_claims
                else f"## {sec_idx}. Contradiction Notice (No Verified Findings)"
            )
        else:
            sec1_heading = f"## {sec_idx}. Verified Answer & Key Findings"
        report_sections = [
            f"# {_escape_raw_citations(title)}\n\n{header_notes}\n\n---",
            f"{sec1_heading}\n{display_summary}",
        ]
        if supplementary_notes_md:
            report_sections.append(
                f"### Supplementary Document Notes (Moderate Confidence — Verify in Source)\n{supplementary_notes_md}"
            )
        if gaps_md:
            sec_idx += 1
            report_sections.append(f"## {sec_idx}. Research Limitations & Frontier Gaps\n{_escape_raw_citations(gaps_md)}")
        sec_idx += 1
        report_sections.append(f"## {sec_idx}. Evidence References\n{bib_str}")
        academic_report_md = "\n\n".join(report_sections) + "\n"

        ledger_sections = [
            f"# Audit & Verification Ledger\n\n> **Verification Status:** {status_tag} | {len(verified_claims)} independently verified findings\n\n---",
            f"{matrix_section_title}\n{_escape_raw_citations(matrix_md)}",
        ]
        if peer_review_body:
            ledger_sections.append(f"## 2. Methodology, Extraction & Code Verification Audit\n{_escape_raw_citations(peer_review_body)}")
        if contradiction_notice_md:
            ledger_sections.append(f"### Contradicted Draft Assertions (Withheld)\n{contradiction_notice_md}")
        if partial_missing_md:
            ledger_sections.append(f"### Unverified or Missing Aspects\n{partial_missing_md}")
        if disclaimer_block.strip():
            ledger_sections.append(_escape_raw_citations(disclaimer_block.strip()))
        audit_ledger_md = "\n\n".join(ledger_sections) + "\n"
    else:
        sec_idx = 1
        header_notes = f"> **Trạng thái Thẩm định:** {status_tag}"
        if nli_confidence_mean is not None and verified_claims:
            header_notes += f"\n> **Độ tin cậy đối soát (NLI):** `{int(round(nli_confidence_mean * 100))}%` *(trung bình trên {len(verified_confs)} luận điểm đã xác minh)*"
        if resolved_v_status == VerificationStatus.PARTIAL_EVIDENCE.value and partial_missing_md:
            missing_cnt = len(unlinked) + len(insufficient_claims) + len(truly_unverified)
            header_notes += (
                f"\n> **Lưu ý Bằng chứng Một phần:** Đã xác minh {len(verified_claims)} nhận định kèm trích dẫn; "
                f"còn {max(missing_cnt, len(evidence_gaps or []))} khía cạnh chưa đủ bằng chứng xác thực (xem Sổ cái Thẩm định)."
            )
        elif resolved_v_status == VerificationStatus.CONTRADICTED.value and contradiction_notice_md:
            header_notes += (
                f"\n> **Lưu ý Mâu thuẫn Nguồn:** Có {len(contradicted_claims)} nhận định bản nháp mâu thuẫn với tài liệu gốc và đã bị loại khỏi kết quả xác minh (xem Sổ cái Thẩm định)."
            )
        if resolved_v_status == VerificationStatus.CONTRADICTED.value:
            sec1_heading = (
                f"## {sec_idx}. Luận điểm Đã Xác minh (Các nhận định mâu thuẫn đã bị loại trừ)"
                if verified_claims
                else f"## {sec_idx}. Thông báo Mâu thuẫn Nguồn (Chưa có luận điểm xác minh)"
            )
        else:
            sec1_heading = f"## {sec_idx}. Nội dung Trả lời & Luận điểm Đã Xác minh"
        report_sections = [
            f"# {_escape_raw_citations(title)}\n\n{header_notes}\n\n---",
            f"{sec1_heading}\n{display_summary}",
        ]
        if supplementary_notes_md:
            report_sections.append(
                f"### Thông tin bổ sung cần đối chiếu thêm (Độ tin cậy trung bình)\n{supplementary_notes_md}"
            )
        if gaps_md:
            sec_idx += 1
            report_sections.append(f"## {sec_idx}. Hạn chế & Khoảng trống Nghiên cứu\n{_escape_raw_citations(gaps_md)}")
        sec_idx += 1
        report_sections.append(f"## {sec_idx}. Danh mục Tài liệu Trích dẫn\n{bib_str}")
        academic_report_md = "\n\n".join(report_sections) + "\n"

        ledger_sections = [
            f"# Sổ cái Thẩm định & Đối soát Bằng chứng\n\n> **Trạng thái Xác thực:** {status_tag} | {len(verified_claims)} luận điểm đã đối soát độc lập\n\n---",
            f"{matrix_section_title}\n{_escape_raw_citations(matrix_md)}",
        ]
        if peer_review_body:
            ledger_sections.append(f"## 2. Kiểm toán Thống kê, Trích xuất & Thực thi Mã nguồn\n{_escape_raw_citations(peer_review_body)}")
        if contradiction_notice_md:
            ledger_sections.append(f"### Nhận định Mâu thuẫn với Nguồn (Đã loại trừ)\n{contradiction_notice_md}")
        if partial_missing_md:
            ledger_sections.append(f"### Nội dung Chưa đủ Bằng chứng / Chưa kiểm chứng\n{partial_missing_md}")
        if disclaimer_block.strip():
            ledger_sections.append(_escape_raw_citations(disclaimer_block.strip()))
        audit_ledger_md = "\n\n".join(ledger_sections) + "\n"

    markdown = f"""{academic_report_md.strip()}

<!-- DUAL_REPORT_SPLIT -->

{audit_ledger_md.strip()}"""

    report_data = {
        "title": title,
        "query": query,
        "answer": summary_narrative,
        "short_answer": summary_narrative,
        "status": status_label,
        "verification_status": resolved_v_status,
        "verification_status_label": (
            verification_status_label(resolved_v_status, lang=lang) if resolved_v_status else None
        ),
        "verification_summary": resolved_v_summary,
        "confidence": legacy_confidence_from_status(resolved_v_status),
        "nli_confidence_mean": nli_confidence_mean,
        "answer_language": lang,
        "verified_claims": verified_claims,
        "rejected_claims": rejected_claims,
        "references": references,
        "citation_renderer": "academic_report",
        "has_verified_table": bool(verified_table_md and verified_table_md.strip()),
        "published_claims": published_claims,
        "citation_references": citation_references,
        "statistical_audit": statistical_audit,
        "code_verification": code_verification,
        "academic_report": academic_report_md,
        "audit_ledger": audit_ledger_md,
    }

    return markdown, report_data
