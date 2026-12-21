"""
Unified State and Data Contracts for Multi-Agent Research RAG System (L3-L4 Agentic Upgrade).
Combines:
  1. LangGraph StateGraph Reducer compatibility (TypedDict + operator.add).
  2. Research-assist strict contracts (SourceUnits, Claims, Evidence Gaps, Verification Guards).
  3. PaperQA2 Context Hashing & Citation Provenance IDs.
  4. Stanford STORM Multi-Perspective Inquiry attributes.
  5. Two-Tier Critic & Cross-Model Verification metadata for Hybrid & 5 upgraded modes.
"""

from __future__ import annotations

import hashlib
import operator
from dataclasses import asdict, dataclass, field
from typing import Annotated, Any, Literal, Mapping, Optional, TypedDict

from core.document_identity import make_occurrence_id, physical_page, raw_offsets, valid_bbox


VALID_UNIT_TYPES = frozenset({
    "text",
    "table",
    "equation",
    "chart",
    "diagram",
    "figure",
    "ocr_scan",
})


def clamp_confidence(value: Any, default: float = 1.0) -> float:
    """Clamps an extraction/verification confidence score cleanly into [0.0, 1.0]."""
    try:
        if value is None or isinstance(value, bool):
            return round(max(0.0, min(1.0, float(default))), 4)
        num = float(value)
        if num != num:  # NaN guard
            return round(max(0.0, min(1.0, float(default))), 4)
        return round(max(0.0, min(1.0, num)), 4)
    except (TypeError, ValueError):
        return round(max(0.0, min(1.0, float(default))), 4)


def infer_extraction_method_and_confidence(
    raw: Mapping[str, Any] | None = None,
    *,
    unit_type: str = "text",
    metadata: Mapping[str, Any] | None = None,
) -> tuple[str, float]:
    """
    Determines canonical `(extraction_method, confidence)` for an EvidenceUnit / SourceUnit
    from explicit fields or typed extraction metadata without dropping caller overrides.
    """
    src = raw if isinstance(raw, Mapping) else {}
    meta = metadata if isinstance(metadata, Mapping) else (
        src.get("metadata") if isinstance(src.get("metadata"), Mapping) else {}
    )
    utype = str(src.get("unit_type") or unit_type or "text").strip().lower()

    explicit_method = str(
        src.get("extraction_method")
        or meta.get("extraction_method")
        or ""
    ).strip()
    explicit_conf = src.get("confidence")
    if explicit_conf is None:
        explicit_conf = meta.get("confidence")
    if explicit_conf is None and utype == "ocr_scan":
        explicit_conf = src.get("ocr_confidence") if src.get("ocr_confidence") is not None else meta.get("ocr_confidence")

    if explicit_method:
        method = explicit_method
    elif utype == "ocr_scan":
        ocr_eng = str(src.get("ocr_engine") or meta.get("ocr_engine") or "").strip().lower()
        if "tesseract" in ocr_eng:
            method = "ocr_tesseract"
        elif "win" in ocr_eng:
            method = "ocr_windows_winrt"
        elif "rapid" in ocr_eng:
            method = "ocr_rapidocr"
        else:
            method = "ocr_fallback"
    elif utype == "table":
        tmeta = src.get("table_metadata") or meta.get("table_metadata") or {}
        t_backend = str(tmeta.get("extraction_method") or "").strip() if isinstance(tmeta, Mapping) else ""
        method = t_backend or "table_vector_grid"
    elif utype == "equation":
        emeta = src.get("equation_metadata") or meta.get("equation_metadata") or {}
        e_backend = str(emeta.get("extraction_method") or "").strip() if isinstance(emeta, Mapping) else ""
        method = e_backend or ("equation_2d_vector" if (src.get("latex") or meta.get("latex")) else "equation_text_regex")
    elif utype == "chart":
        cmeta = src.get("chart_metadata") or meta.get("chart_metadata") or {}
        vsrc = str(cmeta.get("value_source") or "").strip().lower() if isinstance(cmeta, Mapping) else ""
        method = "chart_vector_axis_est" if vsrc == "axis_geometry" else "chart_vector_printed"
    elif utype == "diagram":
        dmeta = src.get("diagram_metadata") or meta.get("diagram_metadata") or {}
        d_src = str(dmeta.get("extraction_source") or "").strip().lower() if isinstance(dmeta, Mapping) else ""
        method = "diagram_inline_arrows" if "inline" in d_src else "diagram_vector_graph"
    elif utype == "figure":
        method = "figure_embedded_text"
    else:
        method = "native_text"

    if explicit_conf is not None:
        conf = clamp_confidence(explicit_conf, default=0.85)
    else:
        default_conf_map = {
            "native_text": 0.98,
            "native_text_2col": 0.96,
            "plain_text": 1.0,
            "table_vector_grid": 0.95,
            "table_booktabs": 0.92,
            "table_layoutlmv3": 0.92,
            "table_pipe_markdown": 0.88,
            "table_layout": 0.86,
            "table_tool_fallback": 0.84,
            "equation_2d_vector": 0.92,
            "equation_text_regex": 0.82,
            "equation_latex_ocr": 0.78,
            "equation_ocr_regex": 0.72,
            "chart_vector_printed": 0.90,
            "chart_vector_axis_est": 0.72,
            "diagram_vector_graph": 0.90,
            "diagram_inline_arrows": 0.84,
            "figure_caption": 0.95,
            "figure_embedded_text": 0.90,
            "figure_reference": 0.95,
            "figure_ocr": 0.75,
            "figure_vision": 0.82,
            "figure_geometry": 0.80,
            "ocr_tesseract": 0.82,
            "ocr_windows_winrt": 0.82,
            "ocr_rapidocr": 0.82,
            "ocr_fallback": 0.75,
            "raw_text_fallback": 0.50,
        }
        conf = clamp_confidence(default_conf_map.get(method, 0.90), default=0.90)

    return method, conf


def compute_context_hash(text: str, doc_id: str = "", page_no: int | None = None) -> str:
    """Computes a SHA-256 fingerprint for a chunk/quote to guarantee citation provenance."""
    raw = f"{doc_id}:{page_no}:{text.strip()}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


def compute_content_hash(text: str) -> str:
    """Computes a whitespace-normalized SHA-256 hash for exact-text deduplication across PDFs."""
    normalized = " ".join((text or "").split())
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()[:16]


@dataclass
class SourceUnit:
    """Canonical EvidenceUnit / SourceUnit with verbatim text, region bbox, provenance, extraction_method & confidence."""
    id: str
    text: str
    doc_id: str = "unknown"
    page_no: int | None = None
    bbox: Optional[list[float]] = None
    character_offset: int | None = None
    context_hash: str = ""
    provenance: list[dict[str, Any]] = field(default_factory=list)
    unit_type: str = "text"
    document_sha256: str = ""
    page_rotation: int = 0
    coordinate_space: str = "pdf_points_top_left"
    extractor_version: str = ""
    source_path: Optional[str] = None
    extraction_method: str = ""
    confidence: Optional[float] = None
    metadata: dict[str, Any] = field(default_factory=dict)

    text_raw: str | None = None
    offset_map: list[int] | None = None
    occurrence_id: str = ""

    def __post_init__(self):
        self.page_no = physical_page(self.page_no)
        if self.text_raw is None:
            self.text_raw = self.text
        if self.offset_map is None and self.text_raw != self.text:
            self.offset_map = raw_offsets(self.text_raw, self.text)
        self.occurrence_id = make_occurrence_id(vars(self))
        inferred_method, inferred_conf = infer_extraction_method_and_confidence(
            {
                "unit_type": self.unit_type,
                "extraction_method": self.extraction_method,
                "confidence": self.confidence,
            },
            unit_type=self.unit_type,
            metadata=self.metadata,
        )
        self.extraction_method = inferred_method
        self.confidence = inferred_conf

        if not self.context_hash:
            self.context_hash = compute_context_hash(self.text, self.doc_id, self.page_no)
        primary = {
            "doc_id": self.doc_id,
            "page_no": self.page_no,
            "unit_id": self.id,
            "occurrence_id": self.occurrence_id,
            "bbox": valid_bbox(self.bbox),
            "character_offset": self.character_offset,
            "extractor_version": self.extractor_version,
            "coordinate_space": self.coordinate_space,
            "page_rotation": self.page_rotation,
            "context_hash": self.context_hash,
            "extraction_method": self.extraction_method,
            "confidence": self.confidence,
        }
        if self.source_path:
            primary["source_path"] = self.source_path
        if self.document_sha256:
            primary["document_sha256"] = self.document_sha256
        if not self.provenance:
            self.provenance = [primary]
        else:
            self.provenance = [dict(p) for p in self.provenance if isinstance(p, Mapping)]
            for entry in self.provenance:
                if entry.get("occurrence_id") == self.occurrence_id:
                    break
                if not entry.get("occurrence_id") and (entry.get("doc_id"), entry.get("page_no"),
                        entry.get("unit_id"), entry.get("source_path")) == (self.doc_id, self.page_no, self.id, self.source_path):
                    entry.update(primary)
                    break
            else:
                self.provenance.insert(0, primary)

    def merge_provenance(self, other: "SourceUnit") -> None:
        """Share normalized content while preserving every original location."""
        if compute_content_hash(self.text) != compute_content_hash(other.text):
            raise ValueError("Cannot merge distinct source texts")
        known = {p.get("occurrence_id") or make_occurrence_id(p) for p in self.provenance}
        for entry in other.provenance:
            key = entry.get("occurrence_id") or make_occurrence_id(entry)
            if key not in known:
                known.add(key)
                self.provenance.append(dict(entry))

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# Canonical Document Intelligence alias for unified EvidenceUnit contracts
EvidenceUnit = SourceUnit


def normalize_evidence_unit(raw: Mapping[str, Any] | SourceUnit) -> dict[str, Any]:
    """Normalizes any legacy chunk/SourceUnit dict into a canonical EvidenceUnit dict with extraction_method & confidence."""
    if isinstance(raw, SourceUnit):
        return raw.to_dict()
    if not isinstance(raw, Mapping):
        return SourceUnit(id="unit_unknown", text=str(raw or "")).to_dict()
    text = str(raw.get("text") or raw.get("content") or "")
    doc_id = str(raw.get("doc_id") or raw.get("title") or "unknown")
    page_no = physical_page(raw.get("page_no", raw.get("page")))
    unit_type = str(raw.get("unit_type") or "text")
    meta = dict(raw.get("metadata") or {}) if isinstance(raw.get("metadata"), Mapping) else {}
    for k in (
        "table_metadata", "equation_metadata", "diagram_metadata", "chart_metadata",
        "figure_id", "ocr_engine", "ocr_confidence", "latex", "equation", "equation_number",
        "variable_definitions", "domain_constraints", "equation_components", "document_scope_id",
    ):
        if k in raw and raw[k] is not None and k not in meta:
            meta[k] = raw[k]
    method, conf = infer_extraction_method_and_confidence(raw, unit_type=unit_type, metadata=meta)
    if "calibrated_confidence" not in meta:
        try:
            from core.confidence_calibration import DEFAULT_CONFIDENCE_CALIBRATOR

            meta["calibrated_confidence"] = DEFAULT_CONFIDENCE_CALIBRATOR.predict(
                conf,
                method,
                text=text,
                bbox=raw.get("bbox"),
                unit_type=unit_type,
            )
            meta["calibration_mode"] = DEFAULT_CONFIDENCE_CALIBRATOR.calibration_mode
        except Exception:
            pass
    unit = SourceUnit(
        id=str(raw.get("id") or raw.get("chunk_id") or f"{doc_id}_p{page_no}_u1"),
        text=text,
        doc_id=doc_id,
        page_no=page_no,
        bbox=list(raw["bbox"]) if isinstance(raw.get("bbox"), (list, tuple)) else None,
        character_offset=raw.get("character_offset", raw.get("start_offset")),
        text_raw=raw.get("text_raw", text),
        offset_map=raw.get("offset_map"),
        context_hash=str(raw.get("context_hash") or ""),
        provenance=list(raw.get("provenance") or []),
        unit_type=unit_type,
        document_sha256=str(raw.get("document_sha256") or ""),
        page_rotation=int(raw.get("page_rotation") or 0),
        coordinate_space=str(raw.get("coordinate_space") or "pdf_points_top_left"),
        extractor_version=str(raw.get("extractor_version") or ""),
        source_path=raw.get("source_path"),
        extraction_method=method,
        confidence=conf,
        metadata=meta,
    )
    return unit.to_dict()


def calibrate_evidence_unit(
    raw: Mapping[str, Any] | SourceUnit,
    *,
    calibrator: Any | None = None,
) -> dict[str, Any]:
    """Normalizes and applies Phase 4b Platt + quality-signal confidence calibration idempotently."""
    from core.confidence_calibration import DEFAULT_CONFIDENCE_CALIBRATOR

    norm = normalize_evidence_unit(raw)
    cal = calibrator or DEFAULT_CONFIDENCE_CALIBRATOR
    return cal.calibrate_unit(norm, inplace=False)


class EvidenceSpan:
    """A verified quotation extracted by the Reader/Summarizer with offset tracking.
    Flexible constructor supporting unit_id, source_unit_id, quote, text, and optional id.
    """
    def __init__(
        self,
        id: Optional[str] = None,
        quote: str = "",
        source_unit_id: Optional[str] = None,
        doc_id: str = "doc",
        page_no: int | None = None,
        context_hash: str = "",
        relevance_score: float = 1.0,
        bbox: Optional[list[float]] = None,
        unit_id: Optional[str] = None,
        text: Optional[str] = None,
        **kwargs: Any,
    ):
        import uuid
        self.id = id or kwargs.get("ev_id") or f"ev_{uuid.uuid4().hex[:8]}"
        self.quote = quote or text or kwargs.get("content", "")
        self.source_unit_id = source_unit_id or unit_id or kwargs.get("evidence_id") or "u1"
        self.unit_id = self.source_unit_id
        self.doc_id = doc_id or "doc"
        self.page_no = physical_page(page_no)
        self.source_path = kwargs.get("source_path")
        self.character_offset = kwargs.get("character_offset", kwargs.get("start_offset"))
        self.extractor_version = kwargs.get("extractor_version") or ""
        self.coordinate_space = kwargs.get("coordinate_space") or "pdf_points_top_left"
        self.context_hash = context_hash or compute_context_hash(self.quote, self.doc_id, self.page_no)
        self.relevance_score = float(relevance_score) if relevance_score is not None else 1.0
        self.bbox = bbox
        self.page_rotation = int(kwargs.get("page_rotation") or 0)
        self.unit_type = str(kwargs.get("unit_type") or "text")
        self.document_sha256 = str(kwargs.get("document_sha256") or "")
        self.region_id = kwargs.get("region_id") or kwargs.get("cell_id")
        self.extraction_method = str(kwargs.get("extraction_method") or "").strip()
        raw_ec = kwargs.get("extraction_confidence")
        if raw_ec is None and "confidence" in kwargs:
            raw_ec = kwargs.get("confidence")
        self.extraction_confidence: Optional[float] = (
            clamp_confidence(raw_ec, default=1.0) if raw_ec is not None else None
        )

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "id": self.id,
            "quote": self.quote,
            "text": self.quote,
            "source_unit_id": self.source_unit_id,
            "unit_id": self.source_unit_id,
            "doc_id": self.doc_id,
            "page_no": self.page_no,
            "context_hash": self.context_hash,
            "relevance_score": self.relevance_score,
            "bbox": self.bbox,
        }
        for key in ("source_path", "character_offset", "coordinate_space", "extractor_version"):
            if getattr(self, key) is not None:
                payload[key] = getattr(self, key)
        if self.page_rotation:
            payload["page_rotation"] = self.page_rotation
        if self.unit_type and self.unit_type != "text":
            payload["unit_type"] = self.unit_type
        if self.document_sha256:
            payload["document_sha256"] = self.document_sha256
        if self.region_id:
            payload["region_id"] = self.region_id
        if self.extraction_method:
            payload["extraction_method"] = self.extraction_method
        if self.extraction_confidence is not None:
            payload["extraction_confidence"] = self.extraction_confidence
        payload["occurrence_id"] = make_occurrence_id(payload)
        return payload


class AtomicClaim:
    """An atomic, independently verifiable proposition generated by the Summarizer.
    Flexible constructor supporting legacy and cross-mode kwargs (unit_id, claim, text)
    as well as structured `derived_claim` specifications (`claim_type`, `derivation`).
    """
    def __init__(
        self,
        id: Optional[str] = None,
        text: str = "",
        evidence_ids: Optional[list[str]] = None,
        confidence: float = 1.0,
        unit_id: Optional[str] = None,
        claim_type: Optional[str] = None,
        derivation: Optional[dict[str, Any]] = None,
        **kwargs: Any,
    ):
        import uuid
        self.text = text or kwargs.get("claim") or kwargs.get("claim_text") or ""
        self.claim = self.text
        self.claim_text = self.text
        default_id = (
            f"claim_{hashlib.sha256(self.text.strip().encode('utf-8')).hexdigest()[:12]}"
            if self.text.strip()
            else f"claim_{uuid.uuid4().hex[:8]}"
        )
        self.id = id or kwargs.get("claim_id") or default_id
        ev = list(evidence_ids) if evidence_ids is not None else []
        u_id = unit_id or kwargs.get("evidence_unit_id") or kwargs.get("source_unit_id")
        if u_id and u_id not in ev:
            ev.append(u_id)
        raw_deriv = derivation or kwargs.get("derivation_spec")
        self.derivation: Optional[dict[str, Any]] = dict(raw_deriv) if isinstance(raw_deriv, dict) else None
        if self.derivation:
            for op in self.derivation.get("operands") or []:
                if isinstance(op, dict):
                    op_ev = op.get("evidence_id") or op.get("source_id") or op.get("unit_id")
                    if isinstance(op_ev, str) and op_ev and op_ev not in ev:
                        ev.append(op_ev)
        self.evidence_ids = ev
        self.confidence = float(confidence) if confidence is not None else 1.0
        self.unit_id = u_id or (ev[0] if ev else None)
        self.claim_type = str(claim_type or ("derived_claim" if self.derivation else "extractive_claim"))

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "id": self.id,
            "claim_id": self.id,
            "text": self.text,
            "claim": self.text,
            "claim_text": self.text,
            "evidence_ids": self.evidence_ids,
            "confidence": self.confidence,
            "unit_id": self.unit_id,
            "claim_type": self.claim_type,
        }
        if self.derivation is not None:
            payload["derivation"] = self.derivation
        return payload


class ClaimCheckResult:
    """Fact-checker decision on an atomic claim.
    Flexible constructor supporting legacy 'claim', 'rationale', and new 'claim_text', 'reason' kwargs,
    plus `claim_type` and `derivation` metadata for derived calculations.
    """
    def __init__(
        self,
        claim_id: str = "",
        claim_text: str = "",
        claim: str = "",
        text: str = "",
        status: str = "SUPPORT",
        reason: str = "",
        rationale: str = "",
        numerical_passed: bool = True,
        dates_passed: bool = True,
        confidence_score: float = 1.0,
        confidence: float = 1.0,
        contradicting_evidence: Optional[list[str]] = None,
        claim_type: Optional[str] = None,
        derivation: Optional[dict[str, Any]] = None,
        **kwargs: Any,
    ):
        self.claim_text = claim_text or claim or text or ""
        self.claim = self.claim_text
        self.text = self.claim_text
        digest = hashlib.sha256(self.claim_text.strip().encode("utf-8")).hexdigest()[:12]
        self.claim_id = claim_id or f"claim_{digest}"
        self.status = str(status).upper() if status else "SUPPORT"
        self.reason = reason or rationale or "Verified by Fact-Checker"
        self.rationale = self.reason
        self.numerical_passed = bool(numerical_passed)
        self.dates_passed = bool(dates_passed)
        self.confidence_score = float(
            confidence_score if confidence_score is not None else (confidence or 1.0)
        )
        self.confidence = self.confidence_score
        self.contradicting_evidence = list(contradicting_evidence or [])
        raw_deriv = derivation or kwargs.get("derivation_spec")
        self.derivation: Optional[dict[str, Any]] = dict(raw_deriv) if isinstance(raw_deriv, dict) else None
        self.claim_type = str(claim_type or ("derived_claim" if self.derivation else "extractive_claim"))

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "claim_id": self.claim_id,
            "claim_text": self.claim_text,
            "claim": self.claim_text,
            "text": self.claim_text,
            "status": self.status,
            "reason": self.reason,
            "rationale": self.rationale,
            "numerical_passed": self.numerical_passed,
            "dates_passed": self.dates_passed,
            "confidence_score": self.confidence_score,
            "confidence": self.confidence,
            "contradicting_evidence": self.contradicting_evidence,
            "claim_type": self.claim_type,
        }
        if self.derivation is not None:
            payload["derivation"] = self.derivation
        return payload


@dataclass
class EvidenceGap:
    """An information void identified by Fact-Checker or Summarizer requiring iterative retrieval."""
    missing_aspect: str
    suggested_query: str
    perspective: str = "general"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class AgentState(TypedDict, total=False):
    """
    Unified LangGraph StateGraph state passed across all 5 Agent nodes.
    Supports incremental state updates and reducer accumulation via Annotated[..., operator.add] (e.g. reasoning_trace).
    """
    # 1. User & Supervisor Planning Context
    owner_id: Optional[str]
    workspace_id: Optional[str]
    session_id: Optional[str]
    query: str
    query_language: Optional[str]
    answer_language: Optional[str]
    source_language: Optional[str]
    intent: str
    complexity: str  # "LOW" | "MEDIUM" | "HIGH"
    required_entities: list[str]
    is_numeric_query: bool
    is_comparative_query: bool
    pdf_path: Optional[str]
    pdf_paths: Optional[list[str]]
    perspectives: list[str]

    # 2. Retrieval Stage
    sub_queries: list[str]
    retrieved_docs: list[dict[str, Any]]
    seen_chunks: list[dict[str, Any]]
    retrieval_scope: dict[str, Any]
    agent_memories: list[dict[str, Any]]
    retrieval_strategy: str
    alpha: float
    top_k: int

    # 3. Document Reading Stage
    document_schema: dict[str, Any]
    source_units: list[dict[str, Any]]

    # 4. Summarization & Inner Critic Stage
    answer: str
    evidence_spans: list[dict[str, Any]]
    claims: list[dict[str, Any]]
    critic_action: str  # "approve" | "rewrite" | "request_more_context" | "lower_confidence"
    critic_feedback: dict[str, Any]
    thinking_trace: str
    generator_model_family: str

    # 5. Fact-Checking & Cross-Model Verification Stage
    verified_claims: list[dict[str, Any]]
    rejected_claims: list[dict[str, Any]]
    unverified_claims: list[dict[str, Any]]
    evidence_gaps: list[dict[str, Any]]
    fact_check_label: Literal["support", "contradict", "not_enough_info"]
    verification_status: Optional[
        Literal[
            "SUPPORTED",
            "CONTRADICTED",
            "PARTIAL_EVIDENCE",
            "INSUFFICIENT_EVIDENCE",
            "VERIFICATION_FAILED",
        ]
    ]
    verification_summary: dict[str, Any]
    verification_error: Optional[str]
    statistical_audit: Optional[dict[str, Any]]
    code_verification: Optional[dict[str, Any]]
    verifier_model_family: str

    # 6. Report Generation Stage
    final_report: str
    short_answer: Optional[str]
    answer_status: Optional[str]
    written_report_data: dict[str, Any]
    publication_policy: Literal["strict", "partial_verified"]

    # 7. Orchestration & Budget Controls
    run_id: Optional[str]
    source_run_id: Optional[str]
    retry_count: int
    max_reflection_loops: int
    enable_reader_handoff: bool
    enable_retrieval_strategy_switch: bool
    allow_scout_handoff: bool
    disabled_agent_handoffs: list[str]
    handoff_budgets: dict[str, int]
    handoff_budget_limits: dict[str, int]
    hub_token_budget: Optional[int]
    token_usage: dict[str, int]
    dag_round_index: int
    draft_revision_needed: bool
    budget_exhausted: bool
    verification_incomplete: bool
    research_completed: bool
    agent_decision: Optional[dict[str, Any]]
    supervisor_mode: str  # "pipeline" | "hub" | "hybrid_p2p"
    workflow_plan: dict[str, Any]
    enable_peer_negotiation: bool
    peer_negotiation_rounds: int
    peer_negotiation_outcome: Optional[dict[str, Any]]
    pending_tasks: list[dict[str, Any]]
    committed_task_commits: dict[str, dict[str, Any]]
    task_proposals: list[dict[str, Any]]
    last_result: dict[str, Any]
    agent_messages: Annotated[list[dict[str, Any]], operator.add]
    chat_history: list[dict[str, str]]
    query_with_context: Optional[str]
    resolved_query: Optional[str]
    inherited_entities: list[str]
    document_scope: list[dict[str, Any]]
    factcheck_calls: int
    confidence: Literal["high", "low"]
    no_new_evidence: bool
    reasoning_trace: Annotated[list[dict[str, Any]], operator.add]
