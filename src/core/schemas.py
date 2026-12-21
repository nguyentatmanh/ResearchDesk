"""
Unified Schemas & Contracts (Single Source of Truth) across:
  - training_lab/agent1_retrieval/schemas.py
  - training_lab/agent3_summarizer/Code/prompts_generator.py & prompts_critic.py
  - All 6 Execution Modes: cpu_min, cpu_max, gemini, kaggle_fn, kaggle_max, hybrid
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any, Literal, Mapping, Optional, Sequence


IntentType = Literal[
    "summarize",
    "compare",
    "methodology",
    "results",
    "limitation",
    "code_request",
    "general_question",
    "academic_research",
    "numeric_fact",
]

CriticActionType = Literal[
    "approve",
    "rewrite",
    "request_more_context",
    "lower_confidence",
]

ComplexityLevel = Literal["LOW", "MEDIUM", "HIGH"]


# Canonical Adapter Name Map between src/modes/kaggle_fn and kaggle/kaggle_worker.ipynb
ADAPTER_ALIASES: dict[str, str] = {
    "router": "router",
    "agent1_router": "router",
    "retrieval": "router",
    "fn_router_planner": "router",
    "generator": "generator",
    "generator_qlora": "generator",
    "summarizer": "generator",
    "fn_generator": "generator",
    "critic": "critic",
    "critic_qlora": "critic",
    "factchecker": "critic",
    "fn_critic": "critic",
    "writer": "writer",
    "agent5_writer": "writer",
    "fn_writer": "writer",
}


def canonical_adapter_name(name: Optional[str]) -> str:
    """Normalizes any adapter alias ('generator_qlora', 'agent1_router', etc.) to canonical worker adapter name."""
    if not name:
        return "generator"
    clean = name.strip().lower()
    return ADAPTER_ALIASES.get(clean, clean)


@dataclass
class RouterPlanOutput:
    """Output contract of Agent 0 / Agent 1 Router & Supervisor Planner (matches training_lab/agent1_retrieval/schemas.py)."""
    intent: str = "academic_research"
    complexity: ComplexityLevel = "MEDIUM"
    sub_queries: list[str] = field(default_factory=list)
    required_entities: list[str] = field(default_factory=list)
    is_numeric_query: bool = False
    is_comparative_query: bool = False
    requires_figure_inspection: Optional[bool] = None
    alpha: float = 0.5
    top_k: int = 6
    reasoning: str = ""
    recommended_generator: str = "auto"
    recommended_verifier: str = "auto"

    @classmethod
    def from_dict(cls, data: dict[str, Any], default_query: str = "") -> "RouterPlanOutput":
        if not isinstance(data, dict):
            data = {}
        subs = data.get("sub_queries") or ([default_query] if default_query else [])
        if isinstance(subs, str):
            subs = [subs]
        subs = [str(s).strip() for s in subs if str(s).strip()][:4]
        if not subs and default_query:
            subs = [default_query]
        try:
            alpha = float(data.get("alpha", 0.5))
            alpha = max(0.0, min(1.0, alpha))
        except Exception:
            alpha = 0.5
        try:
            top_k = int(data.get("top_k", 6))
            top_k = max(2, min(15, top_k))
        except Exception:
            top_k = 6

        complexity = str(data.get("complexity", "MEDIUM")).upper()
        if complexity not in ("LOW", "MEDIUM", "HIGH"):
            complexity = "MEDIUM"

        req_fig_raw = data.get("requires_figure_inspection")
        req_fig = req_fig_raw if isinstance(req_fig_raw, bool) else None
        return cls(
            intent=str(data.get("intent", "academic_research")),
            complexity=complexity,  # type: ignore[arg-type]
            sub_queries=subs,
            required_entities=[str(x) for x in (data.get("required_entities") or [])],
            is_numeric_query=bool(data.get("is_numeric_query", False)),
            is_comparative_query=bool(data.get("is_comparative_query", False)),
            requires_figure_inspection=req_fig,
            alpha=alpha,
            top_k=top_k,
            reasoning=str(data.get("reasoning", "")),
            recommended_generator=str(data.get("recommended_generator", "auto")),
            recommended_verifier=str(data.get("recommended_verifier", "auto")),
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class SummarizerGeneratorOutput:
    """Output contract of Summarizer Generator (matches training_lab/agent3_summarizer/Code/prompts_generator.py)."""
    answer: str = ""
    evidence_spans: list[Any] = field(default_factory=list)
    claims: list[dict[str, Any]] = field(default_factory=list)
    thinking: str = ""
    model_family: str = "unknown"

    @classmethod
    def from_dict(cls, data: dict[str, Any], **kwargs: Any) -> "SummarizerGeneratorOutput":
        if not isinstance(data, dict):
            return cls(answer=str(data))
        ans = str(data.get("answer") or data.get("summary") or data.get("raw_text") or "").strip()
        # Extract <think>...</think> if embedded in answer
        thinking = str(data.get("thinking") or "").strip()
        think_match = re.search(r"<think>(.*?)</think>", ans, flags=re.DOTALL)
        if think_match:
            if not thinking:
                thinking = think_match.group(1).strip()
            ans = re.sub(r"<think>.*?</think>", "", ans, flags=re.DOTALL).strip()

        ev_spans = data.get("evidence_spans") or []
        if not isinstance(ev_spans, list):
            ev_spans = []
        claims = data.get("claims") or []
        if not isinstance(claims, list):
            claims = []
        return cls(
            answer=ans,
            evidence_spans=ev_spans,
            claims=claims,
            thinking=thinking,
            model_family=str(data.get("model_family", "unknown")),
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class SummarizerCriticOutput:
    """Output contract of Summarizer Critic (matches training_lab/agent3_summarizer/Code/prompts_critic.py)."""
    is_supported: bool = False
    unsupported_claims: list[str] = field(default_factory=list)
    missing_key_points: list[str] = field(default_factory=list)
    action: CriticActionType = "lower_confidence"
    confidence: float = 0.0
    critique_rationale: str = ""
    issues_found: list[str] = field(default_factory=list)

    @property
    def critique(self) -> str:
        return self.critique_rationale

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SummarizerCriticOutput":
        if not isinstance(data, dict):
            return cls()
        verdict = data.get("is_supported")
        is_sup = verdict is True
        unsup = (
            data.get("unsupported_claims")
            or data.get("Unsupported_claims")
            or data.get("rejected_claims")
            or []
        )
        if not isinstance(unsup, list):
            unsup = [str(unsup)]
        missing = (
            data.get("missing_key_points")
            or data.get("Missing_key_points")
            or data.get("evidence_gaps")
            or []
        )
        if not isinstance(missing, list):
            missing = [str(missing)]

        issues = data.get("issues_found")
        if "issues_found" in data and (
            not isinstance(issues, list) or any(not isinstance(issue, str) for issue in issues)
        ):
            return cls()
        issues = [u for u in issues if isinstance(u, str) and u.strip()] if isinstance(issues, list) else []
        raw_action = str(data.get("action") or data.get("critic_action") or "").lower().strip()
        if raw_action == "accept":
            raw_action = "approve"
        if raw_action == "approve" and (not is_sup or unsup or missing or issues):
            raw_action = "rewrite" if verdict is False or unsup or missing or issues else "lower_confidence"
        if raw_action not in ("approve", "rewrite", "request_more_context", "lower_confidence"):
            raw_action = "lower_confidence"
        is_sup = is_sup and raw_action == "approve"
        try:
            conf = float(data.get("confidence", 0.9 if is_sup else 0.0))
            conf = min(1.0, conf) if 0 <= conf else 0.0
        except (TypeError, ValueError):
            conf = 0.0
        return cls(
            is_supported=is_sup,
            unsupported_claims=[str(u) for u in unsup if str(u).strip()],
            missing_key_points=[str(m) for m in missing if str(m).strip()],
            issues_found=issues,
            action=raw_action,  # type: ignore[arg-type]
            confidence=conf,
            critique_rationale=str(
                data.get("critique_rationale")
                or data.get("reason")
                or data.get("critique")
                or data.get("feedback")
                or ""
            ),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "is_supported": self.is_supported,
            "unsupported_claims": self.unsupported_claims,
            "Unsupported_claims": self.unsupported_claims,
            "missing_key_points": self.missing_key_points,
            "Missing_key_points": self.missing_key_points,
            "action": self.action,
            "confidence": self.confidence,
            "critique_rationale": self.critique_rationale,
            "issues_found": self.issues_found,
        }


def canonical_claim_id(claim: Any, fallback_index: int = 0) -> str:
    """Returns a stable identifier for a claim dict/object/string for VerificationResult & Publication Gate."""
    if isinstance(claim, dict):
        explicit = str(claim.get("id") or claim.get("claim_id") or "").strip()
        if explicit:
            return explicit
        text = " ".join(str(claim.get("text") or claim.get("claim") or claim.get("statement") or "").split()).strip()
        if text:
            import hashlib

            return f"clm_{hashlib.sha256(text.encode('utf-8')).hexdigest()[:12]}"
    elif isinstance(claim, str) and claim.strip():
        import hashlib

        text = " ".join(claim.split()).strip()
        return f"clm_{hashlib.sha256(text.encode('utf-8')).hexdigest()[:12]}"
    return f"clm_idx_{fallback_index}"


class VerificationStatus(str, Enum):
    """Canonical 5-state answer verification status replacing the overloaded binary confidence flag."""

    SUPPORTED = "SUPPORTED"
    CONTRADICTED = "CONTRADICTED"
    PARTIAL_EVIDENCE = "PARTIAL_EVIDENCE"
    INSUFFICIENT_EVIDENCE = "INSUFFICIENT_EVIDENCE"
    VERIFICATION_FAILED = "VERIFICATION_FAILED"


VerificationStatusLiteral = Literal[
    "SUPPORTED",
    "CONTRADICTED",
    "PARTIAL_EVIDENCE",
    "INSUFFICIENT_EVIDENCE",
    "VERIFICATION_FAILED",
]

VERIFICATION_STATUS_LABELS: dict[VerificationStatus, dict[str, str]] = {
    VerificationStatus.SUPPORTED: {
        "en": "Supported",
        "vi": "Đã xác minh (Supported)",
    },
    VerificationStatus.CONTRADICTED: {
        "en": "Contradicted",
        "vi": "Mâu thuẫn với nguồn (Contradicted)",
    },
    VerificationStatus.PARTIAL_EVIDENCE: {
        "en": "Partial Evidence",
        "vi": "Bằng chứng một phần (Partial Evidence)",
    },
    VerificationStatus.INSUFFICIENT_EVIDENCE: {
        "en": "Insufficient Evidence",
        "vi": "Chưa đủ bằng chứng (Insufficient Evidence)",
    },
    VerificationStatus.VERIFICATION_FAILED: {
        "en": "Verification Failed",
        "vi": "Kiểm chứng thất bại (Verification Failed)",
    },
}

_VERIFICATION_STATUS_ALIASES: dict[str, VerificationStatus] = {
    "supported": VerificationStatus.SUPPORTED,
    "support": VerificationStatus.SUPPORTED,
    "verified": VerificationStatus.SUPPORTED,
    "answered_direct_quote": VerificationStatus.SUPPORTED,
    "contradicted": VerificationStatus.CONTRADICTED,
    "contradict": VerificationStatus.CONTRADICTED,
    "refuted": VerificationStatus.CONTRADICTED,
    "partial_evidence": VerificationStatus.PARTIAL_EVIDENCE,
    "partial": VerificationStatus.PARTIAL_EVIDENCE,
    "partial_verified": VerificationStatus.PARTIAL_EVIDENCE,
    "insufficient_evidence": VerificationStatus.INSUFFICIENT_EVIDENCE,
    "insufficient": VerificationStatus.INSUFFICIENT_EVIDENCE,
    "not_enough_info": VerificationStatus.INSUFFICIENT_EVIDENCE,
    "not_found_in_document": VerificationStatus.INSUFFICIENT_EVIDENCE,
    "verification_failed": VerificationStatus.VERIFICATION_FAILED,
    "failed": VerificationStatus.VERIFICATION_FAILED,
}

PRE_RESEARCH_CONTROL_STATUSES: frozenset[str] = frozenset({
    "WAITING_FOR_DOCUMENT",
    "CLARIFICATION_NEEDED",
})

_INSUFFICIENT_ANSWER_STATUSES: frozenset[str] = frozenset({
    "NOT_FOUND_IN_DOCUMENT",
    "INSUFFICIENT_EVIDENCE",
    "NO_RELEVANT_PAPERS",
    "OUT_OF_SCOPE",
    "COMPARISON_INCOMPLETE",
    "DOWNLOAD_FAILED",
    "REFUSED_BY_POLICY",
})


def is_pre_research_control_status(answer_status: Any) -> bool:
    """True when a run exited interactively before retrieval/verification executed."""
    return str(answer_status or "").strip().upper() in PRE_RESEARCH_CONTROL_STATUSES


def normalize_verification_status(value: Any) -> Optional[VerificationStatus]:
    """Normalizes enum/string/display-label inputs into a canonical `VerificationStatus` or None."""
    if isinstance(value, VerificationStatus):
        return value
    if not isinstance(value, str):
        return None
    cleaned = re.sub(r"[\s\-]+", "_", value.strip().lower()).strip("_")
    return _VERIFICATION_STATUS_ALIASES.get(cleaned)


def verification_status_label(status: VerificationStatus | str | None, *, lang: str = "en") -> str:
    """Returns canonical English or Vietnamese display label for a `VerificationStatus`."""
    resolved = normalize_verification_status(status) or VerificationStatus.INSUFFICIENT_EVIDENCE
    norm_lang = "vi" if str(lang or "en").strip().lower().startswith("vi") else "en"
    return VERIFICATION_STATUS_LABELS[resolved][norm_lang]


def legacy_confidence_from_status(status: VerificationStatus | str | None) -> Literal["high", "low"]:
    """Derives legacy binary `confidence` consistently from canonical 5-state `VerificationStatus`."""
    resolved = normalize_verification_status(status)
    return "high" if resolved == VerificationStatus.SUPPORTED else "low"


def collect_extraction_caveats(
    verified_claims: Sequence[Mapping[str, Any]] | None,
    source_units: Sequence[Mapping[str, Any]] | None = None,
    evidence_spans: Sequence[Mapping[str, Any]] | None = None,
    *,
    low_confidence_threshold: float = 0.75,
) -> list[dict[str, Any]]:
    """
    Inspects cited EvidenceUnits linked from `verified_claims` and returns compact caveat records
    for any unit whose Phase-3 extraction `confidence` falls below `low_confidence_threshold`
    (e.g., `ocr_tesseract` or `chart_vector_axis_est`).
    """
    if not verified_claims or not source_units:
        return []

    units_by_id: dict[str, Mapping[str, Any]] = {}
    for u in source_units:
        if isinstance(u, Mapping):
            uid = str(u.get("id") or u.get("unit_id") or "").strip()
            if uid:
                units_by_id[uid] = u

    span_to_unit: dict[str, str] = {}
    for sp in evidence_spans or []:
        if isinstance(sp, Mapping):
            sid = str(sp.get("id") or "").strip()
            suid = str(sp.get("source_unit_id") or sp.get("unit_id") or "").strip()
            if sid and suid:
                span_to_unit[sid] = suid

    cited_unit_ids: set[str] = set()
    for clm in verified_claims:
        if not isinstance(clm, Mapping):
            continue
        for ref in clm.get("evidence_ids") or []:
            r = str(ref or "").strip()
            if not r:
                continue
            if r in units_by_id:
                cited_unit_ids.add(r)
            elif r in span_to_unit and span_to_unit[r] in units_by_id:
                cited_unit_ids.add(span_to_unit[r])

    caveats: list[dict[str, Any]] = []
    for uid in sorted(cited_unit_ids):
        unit = units_by_id[uid]
        raw_conf = unit.get("confidence")
        if raw_conf is None:
            continue
        try:
            conf = float(raw_conf)
        except (TypeError, ValueError):
            continue
        if conf < low_confidence_threshold:
            caveats.append({
                "unit_id": uid,
                "doc_id": str(unit.get("doc_id") or ""),
                "page_no": unit.get("page_no"),
                "unit_type": str(unit.get("unit_type") or "text"),
                "extraction_method": str(unit.get("extraction_method") or "unknown"),
                "confidence": round(conf, 4),
            })
    return caveats


def resolve_verification_status(
    *,
    supported_count: int = 0,
    contradicted_count: int = 0,
    insufficient_count: int = 0,
    unverified_count: int = 0,
    audit_dropped_count: int = 0,
    evidence_gap_count: int = 0,
    fact_check_label: Optional[str] = None,
    answer_status: Optional[str] = None,
    processing_status: Optional[str] = None,
    verification_complete: bool = True,
    budget_exhausted: bool = False,
    is_escalation: bool = False,
    critic_action: Optional[str] = None,
    audit_failed: bool = False,
    verification_error: Optional[str] = None,
    abstention_justified: bool = False,
    visual_pixel_interpretation: bool = False,
    extraction_caveats: Optional[Sequence[Mapping[str, Any]]] = None,
    strict_extraction_confidence_threshold: float = 0.50,
    total_candidate_claims: Optional[int] = None,
    nli_degraded_to_deterministic: bool = False,
    post_writer_fallback_triggered: bool = False,
    explicit_contradiction_count: int = 0,
) -> tuple[VerificationStatus, dict[str, Any]]:
    """
    Deterministic single-source-of-truth resolver mapping verification signals onto one of
    the 5 mutually exclusive `VerificationStatus` states:
      Priority: VERIFICATION_FAILED > CONTRADICTED > (INSUFFICIENT_EVIDENCE | PARTIAL_EVIDENCE | SUPPORTED).
    """
    sup = max(0, int(supported_count or 0))
    contra = max(max(0, int(contradicted_count or 0)), max(0, int(explicit_contradiction_count or 0)))
    insuff = max(0, int(insufficient_count or 0))
    unver = max(0, int(unverified_count or 0))
    dropped = max(0, int(audit_dropped_count or 0))
    gaps = max(0, int(evidence_gap_count or 0))

    fc_label = str(fact_check_label or "").strip().lower()
    ans_status = str(answer_status or "").strip().upper()
    proc_status = str(processing_status or "").strip().upper()
    critic = str(critic_action or "").strip().lower()
    err_msg = str(verification_error or "").strip() or None

    caveats = [dict(c) for c in (extraction_caveats or []) if isinstance(c, Mapping)]
    severe_extraction_caveat = False
    for c in caveats:
        try:
            if float(c.get("confidence", 1.0)) < strict_extraction_confidence_threshold:
                severe_extraction_caveat = True
                break
        except (TypeError, ValueError):
            continue

    evaluated_total = sup + max(0, int(contradicted_count or 0)) + insuff
    candidate_total = (
        max(0, int(total_candidate_claims))
        if total_candidate_claims is not None
        else (evaluated_total + unver + dropped)
    )

    reasons: list[str] = []

    # 1. Highest precedence: VERIFICATION_FAILED (subsystem / audit / verifier failure or unexecuted check)
    fail_reasons: list[str] = []
    if audit_failed:
        fail_reasons.append("citation_audit_failed_closed")
    if err_msg:
        fail_reasons.append("verification_error")
    if proc_status == "VERIFICATION_FAILED" or ans_status == "VERIFICATION_FAILED":
        fail_reasons.append("explicit_verification_failed")
    if ans_status in {"TIMED_OUT", "TOKEN_USAGE_UNAVAILABLE"}:
        fail_reasons.append(f"runtime_abort:{ans_status.lower()}")
    if ans_status == "TOKEN_BUDGET_EXHAUSTED" and sup == 0 and contra == 0:
        fail_reasons.append("token_budget_exhausted_before_verification")
    if (
        candidate_total > 0
        and evaluated_total == 0
        and unver > 0
        and dropped == 0
        and not verification_complete
        and ans_status not in _INSUFFICIENT_ANSWER_STATUSES
    ):
        fail_reasons.append(f"verification_not_executed:{unver}_unverified")

    if fail_reasons:
        status = VerificationStatus.VERIFICATION_FAILED
        reasons = fail_reasons
    # 2. Second precedence: CONTRADICTED (active factual conflict with source evidence)
    elif contra > 0 or fc_label in {"contradict", "contradicted", "refuted"}:
        status = VerificationStatus.CONTRADICTED
        if contra > 0:
            reasons.append(f"contradicted_claims:{contra}")
        if fc_label in {"contradict", "contradicted", "refuted"}:
            reasons.append("fact_check_label_contradict")
    # 3. Third check: 0 verified claims -> INSUFFICIENT_EVIDENCE
    elif sup == 0:
        status = VerificationStatus.INSUFFICIENT_EVIDENCE
        if abstention_justified:
            reasons.append("justified_abstention")
        if ans_status in _INSUFFICIENT_ANSWER_STATUSES:
            reasons.append(f"answer_status:{ans_status.lower()}")
        if insuff > 0:
            reasons.append(f"insufficient_claims:{insuff}")
        if dropped > 0:
            reasons.append(f"citation_audit_dropped:{dropped}")
        if gaps > 0:
            reasons.append(f"evidence_gaps:{gaps}")
        if not reasons:
            reasons.append("no_verified_claims")
    else:
        # 4. >= 1 verified claim: check for any partiality / incompleteness signal -> PARTIAL_EVIDENCE
        partial_reasons: list[str] = []
        if insuff > 0:
            partial_reasons.append(f"insufficient_claims:{insuff}")
        if unver > 0:
            partial_reasons.append(f"unverified_claims:{unver}")
        if dropped > 0:
            partial_reasons.append(f"citation_audit_dropped:{dropped}")
        if gaps > 0:
            partial_reasons.append(f"evidence_gaps:{gaps}")
        if budget_exhausted:
            partial_reasons.append("budget_exhausted")
        if not verification_complete:
            partial_reasons.append("verification_incomplete")
        if is_escalation:
            partial_reasons.append("escalated_report")
        if critic == "lower_confidence":
            partial_reasons.append("critic_lower_confidence")
        if visual_pixel_interpretation:
            partial_reasons.append("visual_pixel_interpretation")
        if ans_status in {"COMPARISON_INCOMPLETE", "INSUFFICIENT_EVIDENCE", "NOT_FOUND_IN_DOCUMENT"}:
            partial_reasons.append(f"answer_status:{ans_status.lower()}")
        if severe_extraction_caveat:
            partial_reasons.append("severe_low_extraction_confidence")

        if partial_reasons:
            status = VerificationStatus.PARTIAL_EVIDENCE
            reasons = partial_reasons
        else:
            # 5. Clean fully verified & audited answer -> SUPPORTED
            status = VerificationStatus.SUPPORTED
            reasons = ["all_claims_supported_and_audited"]

    summary: dict[str, Any] = {
        "status": status.value,
        "label": verification_status_label(status, lang="en"),
        "label_vi": verification_status_label(status, lang="vi"),
        "legacy_confidence": legacy_confidence_from_status(status),
        "supported_count": sup,
        "contradicted_count": contra,
        "insufficient_count": insuff,
        "unverified_count": unver,
        "audit_dropped_count": dropped,
        "evidence_gap_count": gaps,
        "verification_complete": bool(verification_complete),
        "budget_exhausted": bool(budget_exhausted),
        "audit_failed": bool(audit_failed),
        "abstention_justified": bool(abstention_justified),
        "nli_degraded_to_deterministic": bool(nli_degraded_to_deterministic),
        "post_writer_fallback_triggered": bool(post_writer_fallback_triggered),
        "extraction_caveats": caveats,
        "reasons": reasons,
    }
    if err_msg:
        summary["error"] = err_msg
    return status, summary


_CONTRADICTED_CLAIM_STATUSES = frozenset({"contradict", "contradicted", "refuted"})
_INSUFFICIENT_CLAIM_STATUSES = frozenset({"not_enough_info", "insufficient", "insufficient_evidence", "unsupported"})
_REJECTED_CLAIM_STATUSES = frozenset({"reject", "rejected", "contradict", "contradicted", "refuted", "unsupported", "failed"})
_UNVERIFIED_CLAIM_STATUSES = frozenset({"unverified", "pending", "not_enough_info", "unknown", "skipped"})


@dataclass
class VerificationResult:
    """
    Structured output of Fact-Checker verification consumed by the hard Publication Gate.
    Separates supported, contradicted, insufficient, unverified, and audit-dropped claim IDs
    alongside canonical 5-state `verification_status` and `verification_summary`.
    """

    verified_claim_ids: list[str] = field(default_factory=list)
    rejected_claim_ids: list[str] = field(default_factory=list)
    contradicted_claim_ids: list[str] = field(default_factory=list)
    insufficient_claim_ids: list[str] = field(default_factory=list)
    unverified_claim_ids: list[str] = field(default_factory=list)
    audit_dropped_claim_ids: list[str] = field(default_factory=list)
    verification_complete: bool = False
    fact_check_label: str = "not_enough_info"
    verification_status: str = VerificationStatus.INSUFFICIENT_EVIDENCE.value
    verification_summary: dict[str, Any] = field(default_factory=dict)
    budget_exhausted: bool = False
    audit_failed: bool = False
    abstention_justified: bool = False
    verification_error: Optional[str] = None
    extraction_caveats: list[dict[str, Any]] = field(default_factory=list)
    reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "verified_claim_ids": list(self.verified_claim_ids),
            "rejected_claim_ids": list(self.rejected_claim_ids),
            "contradicted_claim_ids": list(self.contradicted_claim_ids),
            "insufficient_claim_ids": list(self.insufficient_claim_ids),
            "unverified_claim_ids": list(self.unverified_claim_ids),
            "audit_dropped_claim_ids": list(self.audit_dropped_claim_ids),
            "verification_complete": bool(self.verification_complete),
            "fact_check_label": self.fact_check_label,
            "verification_status": self.verification_status,
            "verification_summary": dict(self.verification_summary),
            "budget_exhausted": bool(self.budget_exhausted),
            "audit_failed": bool(self.audit_failed),
            "abstention_justified": bool(self.abstention_justified),
            "verification_error": self.verification_error,
            "extraction_caveats": list(self.extraction_caveats),
            "reason": self.reason,
        }

    @classmethod
    def from_state(cls, state: dict[str, Any] | Any) -> "VerificationResult":
        if not isinstance(state, dict):
            st, summary = resolve_verification_status(
                verification_complete=False,
                verification_error="invalid_state",
            )
            return cls(
                verification_status=st.value,
                verification_summary=summary,
                verification_error="invalid_state",
                reason="invalid_state",
            )

        doc_schema = state.get("document_schema") if isinstance(state.get("document_schema"), dict) else {}
        dag_meta = doc_schema.get("research_dag") if isinstance(doc_schema.get("research_dag"), dict) else {}
        explicit_vr = doc_schema.get("verification_result") if isinstance(doc_schema.get("verification_result"), dict) else None
        prior_summary = state.get("verification_summary") if isinstance(state.get("verification_summary"), dict) else {}
        evidence_store_snap = doc_schema.get("evidence_store") if isinstance(doc_schema.get("evidence_store"), dict) else {}

        rejected_ids: list[str] = []
        rejected_set: set[str] = set()
        contradicted_ids: list[str] = []
        contradicted_set: set[str] = set()
        insufficient_ids: list[str] = []
        insufficient_set: set[str] = set()

        for idx, item in enumerate(state.get("rejected_claims") or []):
            cid = canonical_claim_id(item, fallback_index=idx)
            status_val = str(item.get("status") or item.get("verification_status") or "").strip().lower() if isinstance(item, dict) else ""
            if cid not in rejected_set:
                rejected_set.add(cid)
                rejected_ids.append(cid)
            if status_val in _CONTRADICTED_CLAIM_STATUSES:
                if cid not in contradicted_set:
                    contradicted_set.add(cid)
                    contradicted_ids.append(cid)
            else:
                if cid not in insufficient_set:
                    insufficient_set.add(cid)
                    insufficient_ids.append(cid)

        verified_ids: list[str] = []
        verified_set: set[str] = set()
        unverified_ids: list[str] = []
        unverified_set: set[str] = set()

        for idx, item in enumerate(state.get("verified_claims") or []):
            cid = canonical_claim_id(item, fallback_index=idx)
            status_val = str(item.get("status") or item.get("verification_status") or "").strip().lower() if isinstance(item, dict) else ""
            if status_val in _REJECTED_CLAIM_STATUSES or cid in rejected_set:
                if cid not in rejected_set:
                    rejected_set.add(cid)
                    rejected_ids.append(cid)
                if status_val in _CONTRADICTED_CLAIM_STATUSES and cid not in contradicted_set:
                    contradicted_set.add(cid)
                    contradicted_ids.append(cid)
                elif status_val not in _CONTRADICTED_CLAIM_STATUSES and cid not in contradicted_set and cid not in insufficient_set:
                    insufficient_set.add(cid)
                    insufficient_ids.append(cid)
                continue
            if status_val in _UNVERIFIED_CLAIM_STATUSES:
                if cid not in unverified_set:
                    unverified_set.add(cid)
                    unverified_ids.append(cid)
                continue
            if cid not in verified_set:
                verified_set.add(cid)
                verified_ids.append(cid)

        for idx, item in enumerate(state.get("claims") or []):
            cid = canonical_claim_id(item, fallback_index=idx)
            if cid in verified_set or cid in rejected_set:
                continue
            if cid not in unverified_set:
                unverified_set.add(cid)
                unverified_ids.append(cid)

        if explicit_vr:
            for cid in explicit_vr.get("unverified_claim_ids") or []:
                s = str(cid).strip()
                if s and s not in verified_set and s not in rejected_set and s not in unverified_set:
                    unverified_set.add(s)
                    unverified_ids.append(s)

        audit_dropped_ids: list[str] = []
        if explicit_vr:
            for cid in explicit_vr.get("audit_dropped_claim_ids") or []:
                s = str(cid).strip()
                if s and s not in audit_dropped_ids:
                    audit_dropped_ids.append(s)

        budget_exhausted = bool(
            state.get("budget_exhausted")
            or dag_meta.get("budget_exhausted")
            or (explicit_vr.get("budget_exhausted") if explicit_vr else False)
        )
        fc_label = str(state.get("fact_check_label") or "not_enough_info").strip().lower()
        draft_revision_needed = bool(state.get("draft_revision_needed"))
        dag_verif_incomplete = bool(dag_meta.get("verification_incomplete"))

        # Check if DAG has a pending verify node in the active round
        dag_nodes = dag_meta.get("nodes") if isinstance(dag_meta.get("nodes"), list) else []
        active_round = int(dag_meta.get("round_index", 0) or 0)
        pending_verify_in_active_round = any(
            isinstance(n, dict)
            and n.get("kind") == "verify"
            and int(n.get("round_index", 0) or 0) == active_round
            and str(n.get("status") or "").upper() == "PENDING"
            for n in dag_nodes
        )

        incomplete_reasons: list[str] = []
        if draft_revision_needed:
            incomplete_reasons.append("draft_revision_needed")
        if unverified_ids:
            incomplete_reasons.append(f"unverified_claims:{len(unverified_ids)}")
        if dag_verif_incomplete:
            incomplete_reasons.append("dag_verification_incomplete")
        if pending_verify_in_active_round and not (fc_label in {"support", "supported"} and verified_ids and not rejected_ids):
            incomplete_reasons.append("pending_dag_verify_stage")
        if budget_exhausted and (rejected_ids or unverified_ids or state.get("evidence_gaps") or not verified_ids):
            incomplete_reasons.append("budget_exhausted_before_full_verification")
        if state.get("verification_incomplete") is True:
            incomplete_reasons.append("explicit_verification_incomplete")

        verification_complete = len(incomplete_reasons) == 0

        verif_error = (
            str(state.get("verification_error") or "").strip()
            or str(prior_summary.get("error") or "").strip()
            or (str(explicit_vr.get("verification_error") or "").strip() if explicit_vr else "")
            or None
        )
        audit_failed = bool(
            prior_summary.get("audit_failed")
            or (explicit_vr.get("audit_failed") if explicit_vr else False)
            or str(state.get("processing_status") or "").strip().upper() == "VERIFICATION_FAILED"
            or str(state.get("answer_status") or "").strip().upper() == "VERIFICATION_FAILED"
        )
        abstention_justified = bool(
            prior_summary.get("abstention_justified")
            or (explicit_vr.get("abstention_justified") if explicit_vr else False)
            or (
                fc_label in {"support", "supported"}
                and not verified_ids
                and not rejected_ids
                and str(state.get("answer_status") or "").strip().upper() == "NOT_FOUND_IN_DOCUMENT"
            )
        )
        store_contradictions = (
            len(evidence_store_snap.get("contradictions") or [])
            if (
                isinstance(evidence_store_snap.get("contradictions"), list)
                and not verified_ids
                and not rejected_ids
                and fc_label not in {"support", "supported"}
            )
            else 0
        )

        caveats = list(prior_summary.get("extraction_caveats") or [])
        if not caveats:
            caveats = collect_extraction_caveats(
                state.get("verified_claims") or [],
                state.get("source_units") or state.get("retrieved_docs") or [],
                state.get("evidence_spans") or [],
            )

        visual_pixel = bool(
            str(state.get("answer_status") or "").strip().upper() == "FIGURE_RESPONSE"
            and isinstance(doc_schema.get("figure_context"), dict)
            and doc_schema["figure_context"].get("explicit")
        )

        v_status, v_summary = resolve_verification_status(
            supported_count=len(verified_ids),
            contradicted_count=len(contradicted_ids),
            insufficient_count=len(insufficient_ids),
            unverified_count=len(unverified_ids),
            audit_dropped_count=len(audit_dropped_ids),
            evidence_gap_count=len(state.get("evidence_gaps") or []),
            fact_check_label=fc_label,
            answer_status=state.get("answer_status"),
            processing_status=state.get("processing_status"),
            verification_complete=verification_complete,
            budget_exhausted=budget_exhausted,
            critic_action=state.get("critic_action"),
            audit_failed=audit_failed,
            verification_error=verif_error,
            abstention_justified=abstention_justified,
            visual_pixel_interpretation=visual_pixel,
            extraction_caveats=caveats,
            nli_degraded_to_deterministic=bool(prior_summary.get("nli_degraded_to_deterministic")),
            post_writer_fallback_triggered=bool(prior_summary.get("post_writer_fallback_triggered")),
            explicit_contradiction_count=store_contradictions,
        )

        return cls(
            verified_claim_ids=verified_ids,
            rejected_claim_ids=rejected_ids,
            contradicted_claim_ids=contradicted_ids,
            insufficient_claim_ids=insufficient_ids,
            unverified_claim_ids=unverified_ids,
            audit_dropped_claim_ids=audit_dropped_ids,
            verification_complete=verification_complete,
            fact_check_label=fc_label,
            verification_status=v_status.value,
            verification_summary=v_summary,
            budget_exhausted=budget_exhausted,
            audit_failed=audit_failed,
            abstention_justified=abstention_justified,
            verification_error=verif_error,
            extraction_caveats=caveats,
            reason="; ".join(incomplete_reasons) if incomplete_reasons else "verified",
        )
