"""Shared execution and persistence for queued, synchronous and streaming research."""

import asyncio
import hashlib
import inspect
import os
import re
import threading
import time
import uuid
from collections.abc import Mapping
from contextlib import aclosing
from copy import deepcopy
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

from langgraph.graph import END

from api.citations import file_sha256, pin_citation_provenance, republish_valid_claims
from api.figures import pin_answer_figures
from api.run_manifest import RUN_MANIFEST_ACTION, manifest_event
from core import db
from core.citation_audit import get_citation_audit
from core.comparison_plan import (
    COMPARISON_REVIEW, DEFAULT_COMPARISON_TIMEOUT_SECONDS, ComparisonBudget, comparison_schedule,
    incomplete_comparison, resolve_comparison_timeout_seconds, use_comparison_budget,
)
from core.checkpoint_provenance import fingerprint, verify_checkpoint
from core.config import RunConfig
from core.document_identity import physical_page, resolve_item_page, resolve_source
from core.pdf_targets import compact_target_quote, pdf_target_fields, resolve_target_source
from core.graph import build_research_rag_graph, resolve_next_node_after_checkpoint
from core.motion_events import (
    bind_motion_event_emitter,
    build_claim_verifications,
    build_motion_event,
    new_motion_event_id,
    resolve_evidence_verdict_map,
    utc_iso_now,
)
from core.schemas import (
    VerificationStatus,
    is_pre_research_control_status,
    normalize_verification_status,
    resolve_verification_status,
)
from core.supervisor import supervisor_planner
from core.task_scheduler import ParallelPolicy, ScheduleTimeoutError, resolve_parallel_policy, should_enable_parallel_dispatch
from core.token_usage import RunTokenLedger, TOKEN_USAGE_ACTION, capture_token_usage
from core.worker_observations import (
    PROVIDER_INFERENCE_ACTION,
    WORKER_INFERENCE_ACTION,
    capture_worker_observations,
    drain_worker_observations,
)
from utils.language import localized_status_message, resolve_language_bundle
from utils.logger import logger


WAITING_MESSAGE = "Vui lòng chọn một tài liệu trong kho hoặc bật Auto-Scout để bắt đầu nghiên cứu."
WAITING_REPORT = f"# Thông báo Hệ thống\n\n> **Trạng thái:** `WAITING_FOR_DOCUMENT`\n\n{WAITING_MESSAGE}"
DOCUMENT_EXTENSIONS = {".pdf", ".txt", ".md"}
CHECKPOINT_STATE_KEYS = (
    "run_id",
    "source_run_id",
    "owner_id",
    "workspace_id",
    "session_id",
    "query",
    "query_with_context",
    "resolved_query",
    "inherited_entities",
    "chat_history",
    "document_scope",
    "retrieval_scope",
    "query_language",
    "answer_language",
    "source_language",
    "pdf_path",
    "pdf_paths",
    "intent",
    "complexity",
    "sub_queries",
    "required_entities",
    "is_numeric_query",
    "is_comparative_query",
    "alpha",
    "top_k",
    "retry_count",
    "max_reflection_loops",
    "handoff_budgets",
    "handoff_budget_limits",
    "dag_round_index",
    "draft_revision_needed",
    "budget_exhausted",
    "verification_incomplete",
    "research_completed",
    "publication_policy",
    "committed_task_commits",
    "task_proposals",
    "supervisor_mode",
    "workflow_plan",
    "peer_negotiation_rounds",
    "peer_negotiation_outcome",
    "enable_retrieval_strategy_switch",
    "pending_tasks",
    "last_result",
    "agent_messages",
    "retrieved_docs",
    "seen_chunks",
    "no_new_evidence",
    "source_units",
    "answer",
    "short_answer",
    "claims",
    "evidence_spans",
    "critic_action",
    "critic_feedback",
    "verified_claims",
    "rejected_claims",
    "evidence_gaps",
    "fact_check_label",
    "verification_status",
    "verification_summary",
    "verification_error",
    "generator_model_family",
    "verifier_model_family",
    "answer_status",
    "confidence",
    "final_report",
    "statistical_audit",
    "code_verification",
    "document_schema",
    "reasoning_trace",
)


def _source_path(value: str | None) -> Path | None:
    if not value:
        return None
    try:
        path = Path(value).resolve(strict=True)
        return path if path.suffix.lower() in DOCUMENT_EXTENSIONS and path.is_file() else None
    except (OSError, ValueError, RuntimeError):
        return None


def _document_snapshot(path: Path, document: dict[str, Any] | None = None) -> dict[str, Any] | None:
    path = path.resolve()
    digest = file_sha256(path)
    if digest is None:
        return None
    document = document or {}
    document_id = document.get("id")
    source_id = document_id or "local_" + hashlib.sha256(str(path).encode("utf-8")).hexdigest()[:24]
    return {
        "id": source_id,
        "name": document.get("name") or path.name,
        "path": str(path),
        "sha256": digest,
        "catalogued": bool(document_id),
    }


def _resolve_paths(paths: list[str], owner_id: str | None = None) -> list[dict[str, Any]]:
    catalog = {}
    docs = db.list_documents(owner_id=owner_id) if owner_id is not None else db.list_documents()
    for document in docs:
        path = _source_path(document.get("path"))
        if path is not None:
            catalog.setdefault(path, document)
    unique = dict.fromkeys(path for value in paths if (path := _source_path(value)) is not None)
    return [snapshot for path in unique if (snapshot := _document_snapshot(path, catalog.get(path))) is not None]


def _resolve_selection(ids: tuple[str, ...], path: str | None, owner_id: str | None = None) -> list[dict[str, Any]]:
    if not ids:
        return _resolve_paths([path], owner_id=owner_id) if path else []
    selected = []
    seen = set()
    for document_id in dict.fromkeys(ids):
        document = db.get_document(document_id, owner_id=owner_id) if owner_id is not None else db.get_document(document_id)
        source = _source_path(document.get("path")) if document else None
        if len(ids) == 1 and path and _source_path(path) != source:
            return []
        if source is not None and source not in seen:
            snapshot = _document_snapshot(source, document)
            if snapshot is not None:
                selected.append(snapshot)
                seen.add(source)
    return selected


def run_answer_status(record: dict[str, Any]) -> str | None:
    for event in reversed(record.get("reasoning_trace") or []):
        if event.get("action") == "run_outcome":
            return event.get("answer_status")
        if event.get("action") == "waiting_for_document":
            return "WAITING_FOR_DOCUMENT"
    return None


def run_verification_summary(record: dict[str, Any]) -> dict[str, Any]:
    """Extracts persisted verification_summary from a run record, falling back to deterministic synthesis."""
    if not isinstance(record, dict):
        return {}
    traces = [ev for ev in (record.get("reasoning_trace") or []) if isinstance(ev, dict)]
    for event in reversed(traces):
        if event.get("action") == "run_outcome" and isinstance(event.get("verification_summary"), dict):
            return dict(event["verification_summary"])

    ans_status = run_answer_status(record)
    if is_pre_research_control_status(ans_status):
        return {}

    v_claims = list(record.get("verified_claims") or [])
    r_claims = list(record.get("rejected_claims") or [])
    contradicted_cnt = sum(
        1 for r in r_claims
        if isinstance(r, dict) and str(r.get("status") or "").strip().lower() in {"contradict", "contradicted", "refuted"}
    )
    insufficient_cnt = len(r_claims) - contradicted_cnt
    run_status = str(record.get("status") or "").strip().lower()
    audit_failed = any(ev.get("action") == "citation_audit_failed_closed" for ev in traces)
    unresolved = any(ev.get("action") == "unresolved_review" for ev in traces)
    audit_dropped = 0
    for ev in reversed(traces):
        if ev.get("action") == "citation_audit" and isinstance(ev.get("citation_audit"), dict):
            audit_dropped = len(ev["citation_audit"].get("audit_dropped_claim_ids") or [])
            break

    _, summary = resolve_verification_status(
        supported_count=len(v_claims),
        contradicted_count=contradicted_cnt,
        insufficient_count=insufficient_cnt,
        audit_dropped_count=audit_dropped,
        answer_status=ans_status,
        processing_status="VERIFICATION_FAILED" if (audit_failed or run_status == "failed") else None,
        verification_complete=not (audit_failed or run_status == "failed"),
        is_escalation=unresolved,
        audit_failed=audit_failed,
        verification_error=record.get("error") if run_status == "failed" else None,
    )
    return summary


def run_verification_status(record: dict[str, Any]) -> str | None:
    """Returns canonical 5-state `VerificationStatus` for a persisted run record (or None for pre-research waits)."""
    if not isinstance(record, dict):
        return None
    traces = [ev for ev in (record.get("reasoning_trace") or []) if isinstance(ev, dict)]
    for event in reversed(traces):
        if event.get("action") == "run_outcome":
            if "verification_status" in event:
                raw = event.get("verification_status")
                if raw is None:
                    return None
                norm = normalize_verification_status(raw)
                return norm.value if norm else str(raw)
    ans_status = run_answer_status(record)
    if is_pre_research_control_status(ans_status):
        return None
    for event in reversed(traces):
        if event.get("action") == "citation_audit" and isinstance(event.get("citation_audit"), dict):
            raw = event["citation_audit"].get("verification_status")
            norm = normalize_verification_status(raw)
            if norm is not None:
                return norm.value
    if str(record.get("status") or "").strip().lower() in {"queued", "processing", "pending", "cancelled"}:
        return None
    summary = run_verification_summary(record)
    return summary.get("status")


@dataclass(frozen=True)
class ResearchRequest:
    query: str
    config: RunConfig
    mode: str | None = None
    document_ids: tuple[str, ...] = ()
    pdf_path: str | None = None
    auto_scout: bool = False
    max_reflection_loops: int | None = None
    chat_history: list[dict[str, str]] = field(default_factory=list)
    session_id: str | None = None
    parallel_retrieval: bool | None = None
    parallel_policy: ParallelPolicy = ParallelPolicy.AUTO
    comparison_plan: bool = False
    comparison_timeout_seconds: float = field(default_factory=resolve_comparison_timeout_seconds)
    token_budget: int | None = None
    answer_language: str | None = None
    supervisor_mode: str | None = None
    enable_retrieval_strategy_switch: bool = False
    resume_state: dict[str, Any] | None = None
    resume_integrity: dict[str, Any] | None = None
    resumed_from_run_id: str | None = None
    resumed_from_step: int | None = None
    resumed_from_node: str | None = None
    resume_start_at_node: str | None = None
    owner_id: str | None = None
    workspace_id: str | None = None


@dataclass(frozen=True)
class RunStep:
    node: str
    output: dict[str, Any]
    traces: list[dict[str, Any]]


@dataclass(frozen=True)
class ResearchResult:
    record: dict[str, Any]
    state: dict[str, Any]


@dataclass(frozen=True)
class ResearchRun:
    record: dict[str, Any]
    task: asyncio.Task[ResearchResult] | None
    steps: asyncio.Queue[RunStep | None] | None

    async def result(self) -> ResearchResult:
        if self.task is None:
            return ResearchResult(self.record, {})
        return await asyncio.shield(self.task)


def _node_to_live_role(node_name: str) -> str:
    low = str(node_name or "").strip().lower()
    if "supervisor" in low:
        return "supervisor"
    if "scout" in low or "planner" in low:
        return "scout"
    if "parallel" in low or "retrieval" in low:
        return "retrieval"
    if "reader" in low:
        return "reader"
    if "summarizer" in low:
        return "summarizer"
    if "fact" in low or "verify" in low:
        return "fact_checker"
    if "writer" in low or "escalation" in low or "comparison_review" in low:
        return "writer"
    return "supervisor"


def _match_source_catalog_id(raw_doc: Any, sources: list[dict[str, Any]]) -> str | None:
    return resolve_source({"doc_id": str(raw_doc or "").strip()}, sources).document_id


_LIVE_RUNNING_HEADER_RE = re.compile(
    r"^\s*(?:"
    r"TẠ\s*P\s*CHÍ[^\n]{0,80}(?:\n+|\s{2,})|"
    r"TẠP\s+CHÍ\s+(?:NGHIÊN\s+CỨU\s+Y\s+HỌC|KHOA\s+HỌC[^\n]{0,60})(?:\n+|\s+)|"
    r"TCNCYH\s+\d+[^\n]{0,40}(?:\n+|\s+)|"
    r"Published\s+as\s+a\s+conference\s+paper[^\n]{0,80}(?:\n+|\s+)|"
    r"Preprint\.?\s+Under\s+review\.?(?:\n+|\s+)|"
    r"arXiv:\d{4}\.\d+(?:v\d+)?(?:\s*\[[^\]]+\])?(?:\s+\d{1,2}\s+\w+\s+\d{4})?(?:\n+|\s+)|"
    r"Proceedings\s+of\s+the\s+[^\n]{0,90}(?:\n+|\s{2,})|"
    r"IEEE\s+TRANSACTIONS\s+ON\s+[^\n]{0,90}(?:\n+|\s{2,})|"
    r"(?:ISSN|DOI)\s*[:.]\s*\S+(?:\n+|\s+)"
    r")+",
    re.IGNORECASE,
)


def _sanitize_live_quote(raw_text: Any, *, max_chars: int = 240) -> str:
    txt = str(raw_text or "").strip()
    if not txt:
        return ""
    stripped = _LIVE_RUNNING_HEADER_RE.sub("", txt).strip()
    if len(stripped) >= 24:
        txt = stripped
    return compact_target_quote(txt, max_chars)


def _collect_claim_evidence_ids(claims: Any) -> tuple[set[str], set[str]]:
    """Collects explicit `(evidence_ids, source_unit_ids)` referenced by verified/rejected claims."""
    ev_ids: set[str] = set()
    unit_ids: set[str] = set()
    for claim in (claims or []):
        if not isinstance(claim, dict):
            continue
        for key in ("evidence_ids", "evidence_span_ids", "span_ids"):
            vals = claim.get(key)
            if isinstance(vals, (list, tuple)):
                for v in vals:
                    sv = str(v or "").strip()
                    if sv:
                        ev_ids.add(sv)
        for key in ("source_unit_ids", "evidence_unit_ids", "unit_ids"):
            vals = claim.get(key)
            if isinstance(vals, (list, tuple)):
                for v in vals:
                    sv = str(v or "").strip()
                    if sv:
                        unit_ids.add(sv)
        single_ev = str(claim.get("evidence_id") or "").strip()
        if single_ev:
            ev_ids.add(single_ev)
        single_unit = str(claim.get("source_unit_id") or claim.get("unit_id") or "").strip()
        if single_unit:
            unit_ids.add(single_unit)
    return ev_ids, unit_ids


def _extract_live_pdf_targets(
    state: dict[str, Any],
    output: dict[str, Any],
    sources: list[dict[str, Any]],
    *,
    role: str,
    limit: int = 8,
) -> list[dict[str, Any]]:
    """Extracts compact real-time PDF target coordinates, doc identity & quotes from the latest agent step."""
    pool: list[tuple[dict[str, Any], str]] = []
    keys = []
    if role in {"summarizer", "fact_checker", "writer"}:
        keys.append("evidence_spans")
    if role in {"reader", "summarizer", "fact_checker", "writer"}:
        keys.append("source_units")
    keys.append("retrieved_docs")
    for key in keys:
        origin = "output" if key in output else "state"
        for obj in output.get(key, state.get(key)) or []:
            if isinstance(obj, dict):
                pool.append((obj, origin))

    source_name_by_id = {
        str(s.get("id")): str(s.get("name") or s.get("title") or "")
        for s in (sources or [])
        if isinstance(s, dict) and s.get("id")
    }
    verified_ev_ids, verified_unit_ids = _collect_claim_evidence_ids(
        output.get("verified_claims", state.get("verified_claims"))
    )
    rejected_ev_ids, rejected_unit_ids = _collect_claim_evidence_ids(
        output.get("rejected_claims", state.get("rejected_claims"))
    )

    report = output.get("written_report_data") or {}
    refs = report.get("citation_references") if isinstance(report, dict) else None
    if refs is None:
        refs = get_citation_audit(output.get("reasoning_trace", state.get("reasoning_trace")) or []).get("references")
    cited_ids = {
        str(ref["evidence_id"]) for ref in refs or []
        if isinstance(ref, dict) and ref.get("evidence_id")
        and (("ref_id" not in ref and physical_page(ref.get("page"))) or
             (type(ref.get("ref_id")) is int and ref["ref_id"] > 0))
    }
    targets: list[dict[str, Any]] = []
    file_versions = {}
    seen: set[tuple] = set()
    for item, source_origin in pool:
        page = resolve_item_page(item)
        if page is None:
            continue
        ev_id = str(item.get("evidence_id") or item.get("id") or "").strip()
        unit_id = str(item.get("source_unit_id") or item.get("unit_id") or item.get("chunk_id") or "").strip()
        chunk_id = str(item.get("chunk_id") or "").strip() or None
        is_cited = role == "writer" and ev_id in cited_ids
        raw_q = item.get("quote") or item.get("text") or item.get("content") or ""
        quote = _sanitize_live_quote(raw_q, max_chars=320 if is_cited else 240)
        doc_ref = item.get("source_path") or item.get("doc_id") or item.get("document_id") or item.get("title") or ""
        resolution = resolve_target_source(item, sources)
        cat_id = resolution.document_id
        if sources and not cat_id:
            continue
        doc_id = str(item.get("doc_id") or item.get("document_id") or os.path.basename(str(doc_ref)) or "")
        doc_name = source_name_by_id.get(str(cat_id or ""), "") or str(
            item.get("source_name") or item.get("document_name") or item.get("title") or os.path.basename(str(doc_ref)) or doc_id
        )
        geometry = pdf_target_fields(item, resolution.document, page, file_versions)
        sig = (page, str(cat_id or doc_id or doc_ref), geometry["document_sha256"], ev_id, unit_id,
               chunk_id, geometry["occurrence_id"], str(raw_q), str(item.get("bbox")))
        if sig in seen:
            continue
        seen.add(sig)
        verification_state = "retrieved"
        if (ev_id and ev_id in rejected_ev_ids) or (unit_id and unit_id in rejected_unit_ids):
            verification_state = "rejected"
        elif (ev_id and ev_id in verified_ev_ids) or (unit_id and unit_id in verified_unit_ids):
            verification_state = "verified"
        elif is_cited and role == "writer":
            verification_state = "cited"
        target_rec: dict[str, Any] = {
            "page": page,
            "doc_id": doc_id,
            "document_id": str(cat_id or doc_id or ""),
            **geometry,
            "doc_name": doc_name,
            "catalog_id": cat_id,
            "evidence_id": ev_id or None,
            "source_unit_id": unit_id or None,
            "quote": quote,
            "unit_type": str(item.get("unit_type") or geometry.get("unit_type") or "text"),
            "extraction_method": str(item.get("extraction_method") or geometry.get("extraction_method") or ""),
            "role": str(item.get("origin_role") or item.get("role") or role),
            "origin_role": str(item.get("origin_role") or "") or (role if source_origin == "output" and role != "supervisor" else None),
            "origin_task_id": str(item.get("origin_task_id") or "").strip() or None,
            "source_origin": source_origin,
            "is_cited": is_cited,
            "verification_state": verification_state,
        }
        if chunk_id:
            target_rec["chunk_id"] = chunk_id
        targets.append(target_rec)
        if len(targets) >= limit:
            break
    return targets


def _infer_next_active_dispatch(
    node: str,
    output: dict[str, Any],
    state: dict[str, Any],
    sources: list[dict[str, Any]],
) -> tuple[list[str], list[dict[str, Any]], str]:
    """
    Infers the next specialist role(s) and explicitly tags `next_activity_source`:
      - `queued`: backed by concrete `pending_tasks` or `agent_decision.target_agent`
      - `predicted`: heuristic UI hint only (never rendered as confirmed live PDF reading)
      - `completed`: terminal writer completion
    """
    pending = output.get("pending_tasks")
    if isinstance(pending, list) and pending:
        roles: list[str] = []
        tasks_out: list[dict[str, Any]] = []
        for t in pending[:6]:
            if not isinstance(t, dict):
                continue
            r = str(t.get("role") or t.get("agent_role") or "retrieval").strip().lower()
            if r not in roles:
                roles.append(r)
            meta = t.get("metadata") if isinstance(t.get("metadata"), dict) else {}
            tdoc = str(meta.get("target_doc_id") or meta.get("target_pdf") or "").strip()
            tasks_out.append({
                "task_id": str(t.get("task_id") or ""),
                "role": r,
                "status": "queued",
                "objective": str(t.get("objective") or "")[:120],
                "target_doc": os.path.basename(tdoc) if tdoc else "",
                "catalog_id": _match_source_catalog_id(tdoc, sources) if tdoc else None,
                "target_query": str(meta.get("target_query") or "")[:120],
            })
        if roles:
            return roles, tasks_out, "queued"

    dec = output.get("agent_decision") if isinstance(output.get("agent_decision"), dict) else None
    if dec and dec.get("target_agent"):
        tgt = str(dec["target_agent"]).strip().lower()
        if tgt in {"scout", "retrieval", "reader", "summarizer", "fact_checker", "writer"}:
            return [tgt], [], "queued"

    role = _node_to_live_role(node)
    if role == "scout":
        return ["retrieval"], [], "predicted"
    if role == "retrieval":
        return ["reader"], [], "predicted"
    if role == "reader":
        return ["summarizer"], [], "predicted"
    if role == "summarizer":
        return ["fact_checker"], [], "predicted"
    if role == "fact_checker":
        if output.get("evidence_gaps") and str(output.get("fact_check_label") or "").lower() != "support":
            return ["retrieval"], [], "predicted"
        return ["writer"], [], "predicted"
    if role == "writer":
        return [], [], "completed"
    return ["retrieval"], [], "predicted"


def _extract_step_handoff(node_traces: list[dict[str, Any]]) -> dict[str, Any] | None:
    """Extracts an explicit verified handoff/P2P object from this step's own reasoning_trace only."""
    best: dict[str, Any] | None = None
    for ev in node_traces:
        if not isinstance(ev, dict):
            continue
        act = str(ev.get("action") or "").strip().lower()
        if act in {"peer_handoff_executed", "peer_offer_accepted", "peer_offer_rejected", "peer_offer_sent", "peer_negotiation_escalated"}:
            status_map = {
                "peer_handoff_executed": "executed",
                "peer_offer_accepted": "accepted",
                "peer_offer_rejected": "rejected",
                "peer_offer_sent": "offered",
                "peer_negotiation_escalated": "escalated",
            }
            sender_role = str(ev.get("sender") or ev.get("agent") or "").strip().lower() or None
            recipient_role = str(ev.get("recipient") or ev.get("escalate_to") or "").strip().lower() or None
            is_exec = act in {"peer_handoff_executed", "peer_offer_accepted"}
            cand = {
                "event_type": "peer_handoff",
                "action": act,
                "from": sender_role,
                "to": recipient_role,
                "sender": sender_role,
                "recipient": recipient_role,
                "status": status_map.get(act, "offered"),
                "reason": str(ev.get("reason") or ""),
                "task_id": str(ev.get("task_id") or "").strip() or None,
                "offer_id": str(ev.get("offer_id") or "").strip() or None,
                "signature": str(ev.get("signature") or "").strip() or None,
                "evidence_ids": list(ev.get("evidence_ids") or []),
                "evidence_refs": list(ev.get("evidence_refs") or []),
                "is_p2p": True,
                "executed": is_exec,
                "should_draw_arc": is_exec,
            }
            if best is None or cand["executed"]:
                best = cand
        elif act == "agent_handoff":
            sender_role = str(ev.get("sender") or ev.get("agent") or "").strip().lower() or None
            recipient_role = str(ev.get("recipient") or "").strip().lower() or None
            cand = {
                "event_type": "agent_handoff",
                "action": act,
                "from": sender_role,
                "to": recipient_role,
                "sender": sender_role,
                "recipient": recipient_role,
                "status": "executed",
                "reason": str(ev.get("reason") or ""),
                "task_id": str(ev.get("task_id") or "").strip() or None,
                "offer_id": str(ev.get("offer_id") or "").strip() or None,
                "signature": str(ev.get("signature") or "").strip() or None,
                "evidence_ids": list(ev.get("evidence_ids") or []),
                "evidence_refs": list(ev.get("evidence_refs") or []),
                "is_p2p": bool(ev.get("peer_direct")),
                "executed": True,
                "should_draw_arc": True,
            }
            if best is None:
                best = cand
    return best


def _build_live_step_snapshot(
    node: str,
    output: dict[str, Any],
    state: dict[str, Any],
    sources: list[dict[str, Any]],
    *,
    step: int,
    elapsed: float,
    run_id: str | None = None,
) -> dict[str, Any]:
    role = _node_to_live_role(node)
    targets = _extract_live_pdf_targets(state, output, sources, role=role, limit=8)
    next_roles, dispatched_tasks, next_activity_source = _infer_next_active_dispatch(node, output, state, sources)
    raw_traces = [ev for ev in (output.get("reasoning_trace") or []) if isinstance(ev, dict)]
    executed_roles: list[str] = []
    executed_task_ids: list[str] = []
    for ev in raw_traces:
        if isinstance(ev.get("executed_roles"), list):
            for r in ev["executed_roles"]:
                rs = str(r).strip().lower()
                if rs and rs not in executed_roles:
                    executed_roles.append(rs)
        if isinstance(ev.get("executed_task_ids"), list):
            for tid in ev["executed_task_ids"]:
                ts = str(tid).strip()
                if ts and ts not in executed_task_ids:
                    executed_task_ids.append(ts)
    active_roles = executed_roles or [role]
    pages = sorted({t["page"] for t in targets if isinstance(t.get("page"), int)})
    v_claims = state.get("verified_claims") or []
    r_claims = state.get("rejected_claims") or []
    u_claims = state.get("unverified_claims") or []
    claim_verifications = build_claim_verifications(
        verified_claims=v_claims,
        rejected_claims=r_claims,
        unverified_claims=u_claims,
    )
    ev_verdict_map = resolve_evidence_verdict_map(claim_verifications)
    for t in targets:
        key_hit = (
            ev_verdict_map.get(str(t.get("evidence_id") or ""))
            or ev_verdict_map.get(str(t.get("source_unit_id") or ""))
        )
        if key_hit:
            t["verification_state"] = key_hit["verification_state"]
            t["verdict"] = key_hit["verdict"]
            t["claim_ids"] = list(key_hit["claim_ids"])
            if key_hit.get("rationale"):
                t["rationale"] = key_hit["rationale"]

    verified_ev_ids, verified_unit_ids = _collect_claim_evidence_ids(v_claims)
    rejected_ev_ids, rejected_unit_ids = _collect_claim_evidence_ids(r_claims)
    for cv in claim_verifications:
        for er in cv.get("evidence_results") or []:
            v = str(er.get("verdict") or "")
            if v == "SUPPORT":
                if er.get("evidence_id"):
                    verified_ev_ids.add(str(er["evidence_id"]))
                if er.get("source_unit_id"):
                    verified_unit_ids.add(str(er["source_unit_id"]))
            elif v == "CONTRADICT":
                if er.get("evidence_id"):
                    rejected_ev_ids.add(str(er["evidence_id"]))
                if er.get("source_unit_id"):
                    rejected_unit_ids.add(str(er["source_unit_id"]))

    evidence_ids = [t["evidence_id"] for t in targets if t.get("evidence_id")]
    source_unit_ids = [t["source_unit_id"] for t in targets if t.get("source_unit_id")]
    handoff = _extract_step_handoff(raw_traces)
    now_epoch = time.time()
    dur_ms = max(0, int(round(float(elapsed or 0.0) * 1000)))
    finished_iso = utc_iso_now(now_epoch)
    started_iso = utc_iso_now(max(0.0, now_epoch - float(elapsed or 0.0)))
    resolved_run = str(run_id or state.get("run_id") or "").strip() or None
    task_id = executed_task_ids[-1] if executed_task_ids else f"node_{role}_{int(step)}"
    single_origin_task = executed_task_ids[0] if len(executed_task_ids) == 1 else (task_id if len(active_roles) == 1 and role != "supervisor" else None)
    single_origin_role = active_roles[0] if len(active_roles) == 1 and active_roles[0] != "supervisor" else (role if role != "supervisor" else None)
    for t in targets:
        if not t.get("origin_task_id") and single_origin_task and t.get("source_origin") == "output":
            t["origin_task_id"] = single_origin_task
        if not t.get("origin_role") and single_origin_role and t.get("source_origin") == "output":
            t["origin_role"] = single_origin_role
    ev_type = (
        "peer_handoff"
        if (handoff and handoff.get("is_p2p"))
        else ("agent_handoff" if handoff else ("claim_verified" if role == "fact_checker" else "node_completed"))
    )
    primary_doc_id = next(
        (str(t.get("catalog_id") or t.get("document_id") or "") for t in targets if t.get("catalog_id") or t.get("document_id")),
        None,
    )
    return {
        "event_id": f"evt_{int(step):04d}_{ev_type}",
        "sequence": int(step),
        "run_id": resolved_run,
        "task_id": task_id,
        "parent_task_id": None,
        "step": int(step),
        "node": str(node),
        "role": role,
        "event_type": ev_type,
        "status": "completed",
        "activity_source": "actual",
        "document_id": primary_doc_id,
        "active_roles": active_roles,
        "next_active_roles": next_roles,
        "next_activity_source": next_activity_source,
        "dispatched_tasks": dispatched_tasks,
        "round_index": int(state.get("retry_count") or 0),
        "started_at": started_iso,
        "finished_at": finished_iso,
        "duration_ms": dur_ms,
        "duration_sec": elapsed,
        "timestamp": round(now_epoch, 3),
        "pages": pages,
        "targets": targets,
        "targets_total": len(targets),
        "evidence_refs": targets,
        "evidence_ids": evidence_ids,
        "source_unit_ids": source_unit_ids,
        "verified_evidence_ids": sorted(verified_ev_ids),
        "verified_unit_ids": sorted(verified_unit_ids),
        "rejected_evidence_ids": sorted(rejected_ev_ids),
        "rejected_unit_ids": sorted(rejected_unit_ids),
        "claim_verifications": claim_verifications,
        "claim_verifications_total": len(claim_verifications),
        "handoff": handoff,
        "stats": {
            "retrieved_count": len(state.get("retrieved_docs") or []),
            "source_units_count": len(state.get("source_units") or []),
            "claims_count": len(state.get("claims") or []),
            "support_count": len(v_claims),
            "reject_count": len(r_claims),
            "gap_count": len(state.get("evidence_gaps") or []),
            "fact_check_label": state.get("fact_check_label"),
            "verification_status": state.get("verification_status"),
        },
    }


def _compact_snapshot_for_trace(snap: dict[str, Any]) -> dict[str, Any]:
    raw_targets = snap.get("targets") or []
    raw_claims = snap.get("claim_verifications") or []
    targets_total = int(snap.get("targets_total") if isinstance(snap.get("targets_total"), int) else len(raw_targets))
    claims_total = int(snap.get("claim_verifications_total") if isinstance(snap.get("claim_verifications_total"), int) else len(raw_claims))
    compact: dict[str, Any] = {
        "event_id": snap.get("event_id"),
        "sequence": snap.get("sequence"),
        "run_id": snap.get("run_id"),
        "task_id": snap.get("task_id"),
        "parent_task_id": snap.get("parent_task_id"),
        "step": snap["step"],
        "node": snap["node"],
        "role": snap["role"],
        "event_type": snap.get("event_type", "node_completed"),
        "status": snap.get("status", "completed"),
        "activity_source": snap.get("activity_source", "actual"),
        "document_id": snap.get("document_id"),
        "active_roles": snap["active_roles"],
        "next_active_roles": snap["next_active_roles"],
        "next_activity_source": snap.get("next_activity_source", "predicted"),
        "dispatched_tasks": snap["dispatched_tasks"][:4],
        "round_index": snap["round_index"],
        "started_at": snap.get("started_at"),
        "finished_at": snap.get("finished_at"),
        "duration_ms": snap.get("duration_ms"),
        "pages": snap["pages"][:6],
        "targets": raw_targets[:6],
        "targets_total": targets_total,
        "targets_truncated": targets_total > 6,
        "evidence_ids": (snap.get("evidence_ids") or [])[:8],
        "source_unit_ids": (snap.get("source_unit_ids") or [])[:8],
        "verified_evidence_ids": (snap.get("verified_evidence_ids") or [])[:12],
        "verified_unit_ids": (snap.get("verified_unit_ids") or [])[:12],
        "rejected_evidence_ids": (snap.get("rejected_evidence_ids") or [])[:12],
        "rejected_unit_ids": (snap.get("rejected_unit_ids") or [])[:12],
        "claim_verifications": raw_claims[:20],
        "claim_verifications_total": claims_total,
        "claim_verifications_truncated": claims_total > 20,
        "handoff": snap.get("handoff"),
        "stats": snap["stats"],
    }
    raw_attempt = snap.get("attempt")
    if isinstance(raw_attempt, int) and not isinstance(raw_attempt, bool):
        compact["attempt"] = raw_attempt
    raw_accepted = snap.get("accepted")
    if isinstance(raw_accepted, bool):
        compact["accepted"] = raw_accepted
    return compact


def _build_initial_live_progress(
    run_id: str,
    query: str,
    sources: list[dict[str, Any]],
) -> dict[str, Any]:
    now_epoch = time.time()
    now_ts = round(now_epoch, 3)
    now_iso = utc_iso_now(now_epoch)
    init_eid = new_motion_event_id()
    init_motion_ev = build_motion_event(
        run_id=run_id,
        task_id=None,
        role="supervisor",
        event_type="run_started",
        status="running",
        activity_source="actual",
        sequence=1,
        event_id=init_eid,
        attempt=0,
        will_retry=False,
        started_at=now_iso,
        finished_at=None,
        duration_ms=None,
        detail="Supervisor: Đang phân tích câu hỏi & lập kế hoạch điều phối...",
    )
    init_motion_ev["accepted"] = True
    return {
        "run_id": run_id,
        "status": "processing",
        "is_finalized": False,
        "terminal_event_id": None,
        "last_sequence": 1,
        "step": 0,
        "round_index": 0,
        "active_node": "planner_node",
        "active_roles": ["supervisor"],
        "running_tasks": [],
        "queued_tasks": [],
        "retrying_tasks": [],
        "task_states": [],
        "latest_accepted_evidence_event": None,
        "latest_accepted_location_sequence": None,
        "activity_source": "actual",
        "next_active_roles": [],
        "next_activity_source": "predicted",
        "dispatched_tasks": [],
        "pages": [],
        "targets": [],
        "claim_verifications": [],
        "stats": {
            "retrieved_count": 0,
            "source_units_count": 0,
            "claims_count": 0,
            "support_count": 0,
            "reject_count": 0,
            "gap_count": 0,
            "fact_check_label": None,
            "verification_status": None,
        },
        "documents": [
            {"id": s.get("id"), "name": s.get("name")}
            for s in sources
            if isinstance(s, dict)
        ],
        "motion_events": [init_motion_ev],
        "events": [
            {
                "event_id": init_eid,
                "sequence": 1,
                "run_id": run_id,
                "task_id": None,
                "parent_task_id": None,
                "step": 0,
                "node": "planner_node",
                "role": "supervisor",
                "event_type": "run_started",
                "status": "running",
                "activity_source": "actual",
                "attempt": 0,
                "will_retry": False,
                "accepted": True,
                "active_roles": ["supervisor"],
                "next_active_roles": [],
                "next_activity_source": "predicted",
                "round_index": 0,
                "started_at": now_iso,
                "finished_at": None,
                "duration_ms": None,
                "pages": [],
                "duration_sec": 0.0,
                "timestamp": now_ts,
                "label": "Supervisor: Đang phân tích câu hỏi & lập kế hoạch điều phối...",
                "dispatched_tasks": [],
                "targets": [],
                "evidence_ids": [],
                "source_unit_ids": [],
                "claim_verifications": [],
                "handoff": None,
            }
        ],
        "updated_at": now_ts,
    }


@dataclass(frozen=True)
class _ComparisonExecution:
    budget: ComparisonBudget
    cancelled: asyncio.Event = field(default_factory=asyncio.Event)


_TASK_STATUS_RANK: dict[str, int] = {
    "queued": 0,
    "running": 1,
    "waiting_retry": 2,
    "completed": 3,
    "timed_out": 3,
    "failed": 3,
    "cancelled": 3,
    "skipped": 3,
}
_TERMINAL_TASK_STATUSES: frozenset[str] = frozenset(
    {"completed", "timed_out", "failed", "cancelled", "skipped"}
)


def _resolve_task_transition_target(
    ev_type: str,
    raw_attempt: Any,
    will_retry: bool,
) -> tuple[int, str] | None:
    if raw_attempt is not None:
        ev_att = int(raw_attempt)
    elif ev_type in {"task_created", "task_skipped"}:
        ev_att = 0
    elif ev_type == "task_retried":
        ev_att = 2
    else:
        ev_att = 1

    if ev_type == "task_created":
        return 0, "queued"
    if ev_type == "task_started":
        return max(1, ev_att), "running"
    if ev_type == "task_retried":
        return max(2, ev_att), "running"
    if ev_type == "task_timed_out":
        return max(1, ev_att), ("waiting_retry" if will_retry else "timed_out")
    if ev_type == "task_failed":
        return max(1, ev_att), ("waiting_retry" if will_retry else "failed")
    if ev_type == "task_completed":
        return max(1, ev_att), "completed"
    if ev_type == "task_skipped":
        return 0, "skipped"
    if ev_type == "task_cancelled":
        return (0 if ev_att <= 0 else ev_att), "cancelled"
    return None


def _can_transition_task_state(
    cur_state: Mapping[str, Any] | None,
    target_attempt: int,
    target_status: str,
) -> bool:
    if cur_state is None:
        return True
    cur_status = str(cur_state.get("status") or "").lower()
    if cur_status in _TERMINAL_TASK_STATUSES:
        return False
    cur_att = int(cur_state.get("attempt") or 0)
    if target_attempt < cur_att:
        return False
    if target_attempt == cur_att:
        return _TASK_STATUS_RANK.get(target_status, -1) > _TASK_STATUS_RANK.get(cur_status, -1)
    return True


def _has_direct_evidence_refs(motion_ev: Mapping[str, Any]) -> bool:
    """Returns True when an event carries at least one usable direct evidence reference."""
    raw_refs = motion_ev.get("evidence_refs")
    if not isinstance(raw_refs, list) or not raw_refs:
        raw_refs = motion_ev.get("targets")
    if not isinstance(raw_refs, list) or not raw_refs:
        return False
    for ref in raw_refs:
        if not isinstance(ref, Mapping):
            continue
        raw_page = ref.get("page") if ref.get("page") is not None else ref.get("page_no")
        try:
            page_no = int(raw_page)
        except (TypeError, ValueError):
            continue
        if page_no < 1:
            continue
        has_ev_id = bool(str(ref.get("evidence_id") or ref.get("id") or "").strip())
        has_unit_id = bool(str(ref.get("source_unit_id") or ref.get("unit_id") or "").strip())
        has_quote = bool(str(ref.get("quote") or ref.get("text") or "").strip())
        bbox = ref.get("bbox")
        has_bbox = isinstance(bbox, (list, tuple)) and len(bbox) >= 4
        if has_ev_id or has_unit_id or has_quote or has_bbox:
            return True
    return False


_NON_LOCATION_LIFECYCLE_TYPES = frozenset({
    "task_created",
    "task_timed_out",
    "task_failed",
    "task_retried",
    "task_skipped",
    "task_cancelled",
    "run_started",
    "run_completed",
    "run_failed",
    "run_cancelled",
})


def _parse_positive_page(raw_val: Any) -> int | None:
    if isinstance(raw_val, bool) or raw_val is None:
        return None
    try:
        page_no = int(raw_val)
    except (TypeError, ValueError):
        return None
    return page_no if page_no >= 1 else None


def _has_valid_location_ref(motion_ev: Mapping[str, Any]) -> bool:
    """Returns True when a non-supervisor, non-lifecycle event carries a valid page location without direct evidence."""
    ev_type = str(motion_ev.get("event_type") or "").strip().lower()
    if ev_type in _NON_LOCATION_LIFECYCLE_TYPES:
        return False
    role = str(motion_ev.get("role") or "").strip().lower()
    if role in {"supervisor", "planner", "planner_node", "supervisor_node"}:
        return False
    if _has_direct_evidence_refs(motion_ev):
        return False
    top_page = motion_ev.get("page_no") if motion_ev.get("page_no") is not None else motion_ev.get("page")
    if _parse_positive_page(top_page) is not None:
        return True
    loc_ref = motion_ev.get("location_ref")
    if isinstance(loc_ref, Mapping):
        loc_page = loc_ref.get("page") if loc_ref.get("page") is not None else loc_ref.get("page_no")
        if _parse_positive_page(loc_page) is not None:
            return True
    for bucket_key in ("targets", "evidence_refs"):
        items = motion_ev.get(bucket_key)
        if isinstance(items, list):
            for item in items:
                if isinstance(item, Mapping):
                    item_page = item.get("page") if item.get("page") is not None else item.get("page_no")
                    if _parse_positive_page(item_page) is not None:
                        return True
    raw_pages = motion_ev.get("pages")
    if isinstance(raw_pages, list):
        for p in raw_pages:
            if _parse_positive_page(p) is not None:
                return True
    return False


def _serialize_task_states(task_states: Mapping[tuple[int, str], Mapping[str, Any]]) -> list[dict[str, Any]]:
    return [
        {
            "task_id": str(tid),
            "round_index": int(round_idx),
            "attempt": int(st.get("attempt") or 0),
            "status": str(st.get("status") or ""),
        }
        for (round_idx, tid), st in task_states.items()
        if tid and isinstance(st, Mapping)
    ]


class ResearchRunService:
    def __init__(self):
        self.tasks: dict[str, asyncio.Task[ResearchResult]] = {}
        self._comparisons: dict[str, _ComparisonExecution] = {}
        self._token_ledgers: dict[str, RunTokenLedger] = {}
        self._live_progress: dict[str, dict[str, Any]] = {}
        self._running_tasks_by_run: dict[str, dict[tuple[int, str], dict[str, Any]]] = {}
        self._queued_tasks_by_run: dict[str, dict[tuple[int, str], dict[str, Any]]] = {}
        self._retrying_tasks_by_run: dict[str, dict[tuple[int, str], dict[str, Any]]] = {}
        self._task_states_by_run: dict[str, dict[tuple[int, str], dict[str, Any]]] = {}
        self._seq_by_run: dict[str, int] = {}
        self._seen_event_ids_by_run: dict[str, set[str]] = {}
        self._persist_queues_by_run: dict[str, list[dict[str, Any]]] = {}
        self._persist_failed_runs: set[str] = set()
        self._persisted_complete_through: dict[str, int] = {}
        self._persist_lock = threading.Lock()
        self._live_lock = threading.Lock()

    def get_live_progress(self, run_id: str) -> dict[str, Any] | None:
        with self._live_lock:
            snap = self._live_progress.get(run_id)
            return deepcopy(snap) if isinstance(snap, dict) else None

    def _cleanup_evicted_run_locked(self, old_id: str) -> None:
        self._live_progress.pop(old_id, None)
        self._running_tasks_by_run.pop(old_id, None)
        self._queued_tasks_by_run.pop(old_id, None)
        self._retrying_tasks_by_run.pop(old_id, None)
        self._task_states_by_run.pop(old_id, None)
        self._seq_by_run.pop(old_id, None)
        self._seen_event_ids_by_run.pop(old_id, None)
        self._persist_queues_by_run.pop(old_id, None)
        self._persist_failed_runs.discard(old_id)
        self._persisted_complete_through.pop(old_id, None)

    def _evict_old_live_progress_locked(self, keep_run_id: str) -> None:
        if len(self._live_progress) <= 48:
            return
        for old_id in list(self._live_progress.keys()):
            if old_id != keep_run_id and old_id not in self.tasks:
                self._cleanup_evicted_run_locked(old_id)
                if len(self._live_progress) <= 32:
                    break

    def _append_motion_event_locked(
        self,
        run_id: str,
        base: dict[str, Any],
        motion_ev: Mapping[str, Any],
        *,
        accepted: bool | None = None,
        mirror_legacy_event: Mapping[str, Any] | None = None,
    ) -> tuple[dict[str, Any], bool]:
        """
        Single atomic append helper executed strictly under `_live_lock`.
        Deduplicates by `event_id`, assigns the sole monotonic `sequence`, and records
        authoritative backend acceptance so frontend UI never misclassifies evicted history.
        """
        eid = str(motion_ev.get("event_id") or "").strip() or new_motion_event_id()
        seen = self._seen_event_ids_by_run.setdefault(run_id, set())
        if eid in seen:
            return deepcopy(dict(motion_ev)), False

        seq = self._seq_by_run.get(run_id, 0) + 1
        self._seq_by_run[run_id] = seq
        seen.add(eid)

        committed = deepcopy(dict(motion_ev))
        committed["event_id"] = eid
        committed["sequence"] = seq
        committed["run_id"] = run_id
        committed["will_retry"] = bool(committed.get("will_retry"))
        if accepted is not None:
            committed["accepted"] = bool(accepted)

        m_events = list(base.get("motion_events") or [])
        m_events.append(committed)
        base["motion_events"] = m_events[-80:]

        if committed.get("accepted") is not False:
            if _has_direct_evidence_refs(committed):
                base["latest_accepted_evidence_event"] = deepcopy(committed)
            elif _has_valid_location_ref(committed):
                prev_loc_seq = base.get("latest_accepted_location_sequence")
                prev_loc_int = (
                    prev_loc_seq
                    if isinstance(prev_loc_seq, int) and not isinstance(prev_loc_seq, bool)
                    else -1
                )
                if seq > prev_loc_int:
                    base["latest_accepted_location_sequence"] = seq

        if mirror_legacy_event is not None:
            legacy = deepcopy(dict(mirror_legacy_event))
            legacy["event_id"] = eid
            legacy["sequence"] = seq
            legacy["run_id"] = run_id
            if accepted is not None:
                legacy["accepted"] = bool(accepted)
            events = list(base.get("events") or [])
            events.append(legacy)
            base["events"] = events[-36:]

        base["last_sequence"] = seq
        self._persist_queues_by_run.setdefault(run_id, []).append(deepcopy(committed))
        return committed, True

    def flush_motion_events(self, run_id: str) -> dict[str, Any]:
        """Flushes queued immutable motion events to SQLite OUTSIDE `_live_lock` (PR 6)."""
        with self._live_lock:
            pending = self._persist_queues_by_run.pop(run_id, [])
        if not pending:
            return {
                "written": 0,
                "complete_through": self._persisted_complete_through.get(run_id, 0),
                "failed": run_id in self._persist_failed_runs,
            }
        try:
            with self._persist_lock:
                res = db.append_motion_batch(run_id, pending)
            complete_through = int(res.get("complete_through") or 0)
            with self._live_lock:
                if res.get("skipped_deleted"):
                    self._persist_queues_by_run.pop(run_id, None)
                else:
                    self._persisted_complete_through[run_id] = max(
                        self._persisted_complete_through.get(run_id, 0),
                        complete_through,
                    )
                    lp = self._live_progress.get(run_id)
                    if isinstance(lp, dict):
                        lp["persisted_complete_through"] = self._persisted_complete_through[run_id]
                        last_seq = int(lp.get("last_sequence") or 0)
                        lp["history_persisted_complete"] = (
                            last_seq > 0
                            and run_id not in self._persist_failed_runs
                            and self._persisted_complete_through[run_id] >= last_seq
                        )
            return {
                "written": int(res.get("written") or 0),
                "skipped_deleted": bool(res.get("skipped_deleted")),
                "complete_through": complete_through,
                "failed": run_id in self._persist_failed_runs,
            }
        except Exception as exc:
            logger.warning("[PR6 Motion Persist] Failed batch write for run %s: %s", run_id, exc)
            with self._live_lock:
                self._persist_failed_runs.add(run_id)
                lp = self._live_progress.get(run_id)
                if isinstance(lp, dict):
                    lp["history_persisted_complete"] = False
            return {"written": 0, "complete_through": self._persisted_complete_through.get(run_id, 0), "failed": True}

    def _record_live_progress(self, run_id: str, snapshot: dict[str, Any]) -> None:
        with self._live_lock:
            snap = deepcopy(snapshot)
            prev = self._live_progress.get(run_id)
            if isinstance(prev, dict) and "motion_events" not in snap and prev.get("motion_events"):
                snap["motion_events"] = deepcopy(list(prev["motion_events"]))[-80:]
            if isinstance(prev, dict) and "running_tasks" not in snap:
                running_map = self._running_tasks_by_run.get(run_id) or {}
                snap["running_tasks"] = list(running_map.values())

            max_seq = self._seq_by_run.get(run_id, 0)
            seen = self._seen_event_ids_by_run.setdefault(run_id, set())
            for bucket in (snap.get("motion_events"), snap.get("events")):
                if not isinstance(bucket, list):
                    continue
                for ev in bucket:
                    if not isinstance(ev, Mapping):
                        continue
                    eid = str(ev.get("event_id") or "").strip()
                    if eid:
                        seen.add(eid)
                    raw_seq = ev.get("sequence")
                    if isinstance(raw_seq, int) and not isinstance(raw_seq, bool):
                        max_seq = max(max_seq, raw_seq)
            self._seq_by_run[run_id] = max_seq

            snap.setdefault("is_finalized", str(snap.get("status") or "").lower() in {"completed", "failed", "cancelled"})
            snap.setdefault("terminal_event_id", None)
            snap.setdefault("last_sequence", max_seq)
            snap.setdefault("queued_tasks", list((self._queued_tasks_by_run.get(run_id) or {}).values()))
            snap.setdefault("retrying_tasks", list((self._retrying_tasks_by_run.get(run_id) or {}).values()))
            snap.setdefault("task_states", _serialize_task_states(self._task_states_by_run.get(run_id) or {}))
            if "latest_accepted_evidence_event" not in snap:
                snap["latest_accepted_evidence_event"] = (
                    deepcopy(prev.get("latest_accepted_evidence_event"))
                    if isinstance(prev, dict)
                    else None
                )
            if "latest_accepted_location_sequence" not in snap:
                prev_loc_seq = prev.get("latest_accepted_location_sequence") if isinstance(prev, dict) else None
                best_loc_seq = (
                    prev_loc_seq
                    if isinstance(prev_loc_seq, int) and not isinstance(prev_loc_seq, bool)
                    else None
                )
                for ev in snap.get("motion_events") or ():
                    if not isinstance(ev, Mapping):
                        continue
                    if ev.get("accepted") is False or not _has_valid_location_ref(ev):
                        continue
                    raw_seq = ev.get("sequence")
                    if isinstance(raw_seq, int) and not isinstance(raw_seq, bool):
                        if best_loc_seq is None or raw_seq > best_loc_seq:
                            best_loc_seq = raw_seq
                snap["latest_accepted_location_sequence"] = best_loc_seq

            self._live_progress[run_id] = snap
            # Enqueue initial motion events (e.g., sequence=1 run_started) for PR 6 persistence
            for init_ev in (snap.get("motion_events") or ()):
                if isinstance(init_ev, Mapping) and init_ev.get("event_id") and isinstance(init_ev.get("sequence"), int):
                    self._persist_queues_by_run.setdefault(run_id, []).append(deepcopy(dict(init_ev)))
            self._evict_old_live_progress_locked(run_id)
        self.flush_motion_events(run_id)

    def _record_node_step_progress(
        self,
        run_id: str,
        live_snap: Mapping[str, Any],
        query: str,
        sources: list[dict[str, Any]],
    ) -> dict[str, Any] | None:
        """
        Atomically appends a graph node step under `_live_lock` so concurrent scheduler
        events are never overwritten by stale read-copy-write snapshots.
        """
        with self._live_lock:
            existing = self._live_progress.get(run_id)
            if isinstance(existing, dict):
                base = dict(existing)
            else:
                base = _build_initial_live_progress(run_id, query, sources)
                for ev in base.get("motion_events") or ():
                    if isinstance(ev, Mapping):
                        if ev.get("event_id"):
                            self._seen_event_ids_by_run.setdefault(run_id, set()).add(str(ev["event_id"]))
                        if isinstance(ev.get("sequence"), int) and not isinstance(ev.get("sequence"), bool):
                            self._seq_by_run[run_id] = max(self._seq_by_run.get(run_id, 0), int(ev["sequence"]))

            if base.get("is_finalized") or str(base.get("status") or "").lower() in {"completed", "failed", "cancelled"}:
                return None

            node_eid = new_motion_event_id()
            node_task_id = str(live_snap.get("task_id") or "").strip() or None
            node_round_idx = int(live_snap["round_index"])
            known_task_states = self._task_states_by_run.get(run_id) or {}
            known_task_state = known_task_states.get((node_round_idx, node_task_id)) if node_task_id else None
            resolved_node_attempt = (
                int(live_snap["attempt"])
                if isinstance(live_snap.get("attempt"), int) and not isinstance(live_snap.get("attempt"), bool)
                else (int(known_task_state["attempt"]) if known_task_state else 1)
            )
            raw_snap_targets = list(live_snap.get("targets") or [])
            raw_snap_claims = list(live_snap.get("claim_verifications") or [])
            snap_targets_total = int(live_snap.get("targets_total") if isinstance(live_snap.get("targets_total"), int) else len(raw_snap_targets))
            snap_claims_total = int(live_snap.get("claim_verifications_total") if isinstance(live_snap.get("claim_verifications_total"), int) else len(raw_snap_claims))
            node_motion_ev = build_motion_event(
                run_id=run_id,
                task_id=node_task_id,
                parent_task_id=live_snap.get("parent_task_id"),
                role=live_snap["role"],
                event_type=live_snap["event_type"],
                status=live_snap["status"],
                activity_source=live_snap["activity_source"],
                document_id=live_snap.get("document_id"),
                evidence_refs=raw_snap_targets[:6],
                claim_verifications=raw_snap_claims[:20],
                started_at=live_snap.get("started_at"),
                finished_at=live_snap.get("finished_at"),
                duration_ms=live_snap.get("duration_ms"),
                handoff=live_snap.get("handoff"),
                event_id=node_eid,
                sequence=None,
                attempt=resolved_node_attempt,
                round_index=node_round_idx,
                detail=f"{live_snap['role']}: {live_snap['node']}",
                will_retry=False,
                extra={
                    "step": live_snap["step"],
                    "node": live_snap["node"],
                    "pages": list(live_snap["pages"]),
                    "active_roles": list(live_snap["active_roles"]),
                    "next_active_roles": list(live_snap["next_active_roles"]),
                    "next_activity_source": live_snap["next_activity_source"],
                    "dispatched_tasks": list(live_snap["dispatched_tasks"]),
                    "verified_evidence_ids": list(live_snap["verified_evidence_ids"]),
                    "verified_unit_ids": list(live_snap.get("verified_unit_ids") or []),
                    "rejected_evidence_ids": list(live_snap["rejected_evidence_ids"]),
                    "rejected_unit_ids": list(live_snap.get("rejected_unit_ids") or []),
                    "targets_total": snap_targets_total,
                    "targets_truncated": snap_targets_total > 6,
                    "claim_verifications_total": snap_claims_total,
                    "claim_verifications_truncated": snap_claims_total > 20,
                    "stats": dict(live_snap["stats"]),
                },
            )
            legacy_ev = {
                "event_id": node_eid,
                "sequence": None,
                "run_id": run_id,
                "task_id": node_task_id,
                "parent_task_id": live_snap.get("parent_task_id"),
                "step": live_snap["step"],
                "node": live_snap["node"],
                "role": live_snap["role"],
                "event_type": live_snap["event_type"],
                "status": live_snap["status"],
                "activity_source": live_snap["activity_source"],
                "attempt": resolved_node_attempt,
                "will_retry": False,
                "document_id": live_snap.get("document_id"),
                "active_roles": list(live_snap["active_roles"]),
                "next_active_roles": list(live_snap["next_active_roles"]),
                "next_activity_source": live_snap["next_activity_source"],
                "dispatched_tasks": list(live_snap["dispatched_tasks"]),
                "round_index": node_round_idx,
                "started_at": live_snap.get("started_at"),
                "finished_at": live_snap.get("finished_at"),
                "duration_ms": live_snap.get("duration_ms"),
                "pages": list(live_snap["pages"]),
                "duration_sec": live_snap["duration_sec"],
                "timestamp": live_snap["timestamp"],
                "targets": list(live_snap["targets"][:6]),
                "evidence_ids": list(live_snap["evidence_ids"]),
                "source_unit_ids": list(live_snap["source_unit_ids"]),
                "verified_evidence_ids": list(live_snap["verified_evidence_ids"]),
                "verified_unit_ids": list(live_snap.get("verified_unit_ids") or []),
                "rejected_evidence_ids": list(live_snap["rejected_evidence_ids"]),
                "rejected_unit_ids": list(live_snap.get("rejected_unit_ids") or []),
                "claim_verifications": list(live_snap["claim_verifications"][:20]),
                "handoff": live_snap["handoff"],
                "stats": dict(live_snap["stats"]),
            }
            committed, _ = self._append_motion_event_locked(
                run_id, base, node_motion_ev, accepted=True, mirror_legacy_event=legacy_ev
            )

            running_map = self._running_tasks_by_run.get(run_id) or {}
            queued_map = self._queued_tasks_by_run.get(run_id) or {}
            retrying_map = self._retrying_tasks_by_run.get(run_id) or {}

            base["status"] = "processing"
            base["step"] = live_snap["step"]
            base["round_index"] = live_snap["round_index"]
            base["active_node"] = live_snap["node"]
            base["dispatched_tasks"] = list(live_snap["dispatched_tasks"])
            base["pages"] = list(live_snap["pages"]) if live_snap["pages"] else list(base.get("pages") or [])
            base["targets"] = list(live_snap["targets"]) if live_snap["targets"] else list(base.get("targets") or [])
            base["claim_verifications"] = (
                list(live_snap["claim_verifications"])
                if live_snap["claim_verifications"]
                else list(base.get("claim_verifications") or [])
            )
            base["stats"] = dict(live_snap["stats"])
            base["documents"] = [
                {"id": s.get("id"), "name": s.get("name")}
                for s in sources
                if isinstance(s, dict)
            ]
            base["running_tasks"] = list(running_map.values())
            base["queued_tasks"] = list(queued_map.values())
            base["retrying_tasks"] = list(retrying_map.values())
            base["task_states"] = _serialize_task_states(self._task_states_by_run.get(run_id) or {})

            if running_map:
                active_roles_now: list[str] = []
                for rt in running_map.values():
                    rr = str(rt.get("role") or "").strip().lower()
                    if rr and rr not in active_roles_now:
                        active_roles_now.append(rr)
                base["active_roles"] = active_roles_now
                base["activity_source"] = "actual"
                base["next_active_roles"] = active_roles_now
                base["next_activity_source"] = "actual"
            else:
                base["active_roles"] = []
                base["activity_source"] = live_snap["activity_source"]
                base["next_active_roles"] = list(live_snap["next_active_roles"])
                base["next_activity_source"] = live_snap["next_activity_source"]

            base["updated_at"] = live_snap["timestamp"]
            self._live_progress[run_id] = base
            self._evict_old_live_progress_locked(run_id)
            should_flush_batch = len(self._persist_queues_by_run.get(run_id) or ()) >= 8
        if should_flush_batch:
            self.flush_motion_events(run_id)
        return committed

    def _on_live_motion_event(self, run_id: str, motion_ev: dict[str, Any]) -> None:
        """
        Thread-safe real-time lifecycle handler invoked immediately by `TaskScheduler` /
        `AgentTaskExecutor` on `task_created`, `task_started`, `task_retried`, `task_completed`,
        `task_failed`, `task_timed_out`, `task_cancelled`, `task_skipped`.
        """
        if not run_id or not isinstance(motion_ev, dict):
            return
        with self._live_lock:
            base = dict(self._live_progress.get(run_id) or {
                "run_id": run_id,
                "status": "processing",
                "is_finalized": False,
                "terminal_event_id": None,
                "last_sequence": 0,
                "step": 0,
                "round_index": 0,
                "events": [],
                "motion_events": [],
            })
            if base.get("is_finalized") or str(base.get("status") or "").lower() in {"completed", "failed", "cancelled"}:
                return

            running_map = self._running_tasks_by_run.setdefault(run_id, {})
            queued_map = self._queued_tasks_by_run.setdefault(run_id, {})
            retrying_map = self._retrying_tasks_by_run.setdefault(run_id, {})
            task_states = self._task_states_by_run.setdefault(run_id, {})

            ev_type = str(motion_ev.get("event_type") or "").lower()
            tid = str(motion_ev.get("task_id") or "")
            role = str(motion_ev.get("role") or "supervisor").lower()
            round_idx = int(motion_ev.get("round_index") or 0)
            will_retry = bool(motion_ev.get("will_retry"))
            target = _resolve_task_transition_target(ev_type, motion_ev.get("attempt"), will_retry) if tid else None
            task_key = (round_idx, tid)
            if tid and target is not None:
                event_accepted = _can_transition_task_state(
                    task_states.get(task_key), target[0], target[1]
                )
            else:
                event_accepted = True

            committed, appended = self._append_motion_event_locked(
                run_id, base, motion_ev, accepted=event_accepted
            )
            if not appended:
                return

            if tid and target is not None and event_accepted:
                target_att, target_status = target
                task_states[task_key] = {"attempt": target_att, "status": target_status}
                queued_map.pop(task_key, None)
                running_map.pop(task_key, None)
                retrying_map.pop(task_key, None)
                entry: dict[str, Any] = {
                    "task_id": tid,
                    "round_index": round_idx,
                    "parent_task_id": committed.get("parent_task_id"),
                    "role": role,
                    "status": target_status,
                    "attempt": target_att,
                    "document_id": committed.get("document_id"),
                }
                if target_status == "queued":
                    queued_map[task_key] = entry
                elif target_status == "running":
                    entry["event_type"] = ev_type
                    entry["started_at"] = committed.get("started_at")
                    running_map[task_key] = entry
                elif target_status == "waiting_retry":
                    entry["error"] = committed.get("error")
                    retrying_map[task_key] = entry

            base["running_tasks"] = list(running_map.values())
            base["queued_tasks"] = list(queued_map.values())
            base["retrying_tasks"] = list(retrying_map.values())
            base["task_states"] = _serialize_task_states(task_states)

            if running_map:
                active_roles_now: list[str] = []
                for rt in running_map.values():
                    rr = str(rt.get("role") or "").strip().lower()
                    if rr and rr not in active_roles_now:
                        active_roles_now.append(rr)
                base["active_roles"] = active_roles_now
                base["activity_source"] = "actual"
                base["next_active_roles"] = active_roles_now
                base["next_activity_source"] = "actual"
            else:
                base["active_roles"] = []
                if retrying_map:
                    retry_roles: list[str] = []
                    for rt in retrying_map.values():
                        rr = str(rt.get("role") or "").strip().lower()
                        if rr and rr not in retry_roles:
                            retry_roles.append(rr)
                    base["next_active_roles"] = retry_roles
                    base["next_activity_source"] = "queued"
                elif queued_map:
                    queued_roles: list[str] = []
                    for qt in queued_map.values():
                        rr = str(qt.get("role") or "").strip().lower()
                        if rr and rr not in queued_roles:
                            queued_roles.append(rr)
                    base["next_active_roles"] = queued_roles
                    base["next_activity_source"] = "queued"
                else:
                    base["next_active_roles"] = []
                    base["next_activity_source"] = "idle"

            if event_accepted and committed.get("claim_verifications"):
                base["claim_verifications"] = list(committed["claim_verifications"])[:30]
            base["updated_at"] = round(time.time(), 3)
            self._live_progress[run_id] = base
            self._evict_old_live_progress_locked(run_id)
            should_flush_batch = len(self._persist_queues_by_run.get(run_id) or ()) >= 8
        if should_flush_batch:
            self.flush_motion_events(run_id)

    def _finalize_live_progress(
        self,
        run_id: str,
        status: str,
        *,
        error: str | None = None,
        active_roles: list[str] | None = None,
    ) -> None:
        """Centralized, idempotent terminal live_progress updater ensuring DB/API/UI always agree."""
        with self._live_lock:
            base = dict(self._live_progress.get(run_id) or {
                "run_id": run_id,
                "step": 0,
                "round_index": 0,
                "events": [],
                "motion_events": [],
            })
            if base.get("is_finalized") or str(base.get("status") or "").lower() in {"completed", "failed", "cancelled"}:
                return

            self._running_tasks_by_run.pop(run_id, None)
            self._queued_tasks_by_run.pop(run_id, None)
            self._retrying_tasks_by_run.pop(run_id, None)
            self._task_states_by_run.pop(run_id, None)

            now_epoch = time.time()
            now_ts = round(now_epoch, 3)
            now_iso = utc_iso_now(now_epoch)
            term_status = status if status in {"completed", "failed", "cancelled"} else "failed"
            next_step = int(base.get("step") or 0) + 1
            term_role = "writer" if term_status == "completed" else ((active_roles[0] if active_roles else "supervisor"))
            term_eid = new_motion_event_id()
            term_motion = build_motion_event(
                run_id=run_id,
                task_id=None,
                role=term_role,
                event_type=f"run_{term_status}",
                status=term_status,
                activity_source="actual",
                event_id=term_eid,
                sequence=None,
                attempt=0,
                will_retry=False,
                finished_at=now_iso,
                round_index=int(base.get("round_index") or 0),
                error=error,
            )
            legacy_term_ev = {
                "event_id": term_eid,
                "sequence": None,
                "run_id": run_id,
                "task_id": None,
                "parent_task_id": None,
                "step": next_step,
                "node": f"terminal_{term_status}",
                "role": term_role,
                "event_type": f"run_{term_status}",
                "status": term_status,
                "activity_source": "actual",
                "attempt": 0,
                "will_retry": False,
                "active_roles": [],
                "next_active_roles": [],
                "next_activity_source": term_status,
                "round_index": int(base.get("round_index") or 0),
                "started_at": now_iso,
                "finished_at": now_iso,
                "duration_ms": 0,
                "pages": [],
                "duration_sec": 0.0,
                "timestamp": now_ts,
                "targets": [],
                "evidence_ids": [],
                "source_unit_ids": [],
                "handoff": None,
                "error": error,
            }
            committed_term, _ = self._append_motion_event_locked(
                run_id, base, term_motion, accepted=True, mirror_legacy_event=legacy_term_ev
            )
            base["status"] = term_status
            base["is_finalized"] = True
            base["terminal_event_id"] = committed_term["event_id"]
            base["active_roles"] = []
            base["running_tasks"] = []
            base["queued_tasks"] = []
            base["retrying_tasks"] = []
            base["activity_source"] = "actual"
            base["next_active_roles"] = []
            base["next_activity_source"] = term_status
            base["dispatched_tasks"] = []
            if error:
                base["error"] = error
            base["updated_at"] = now_ts
            self._live_progress[run_id] = base
            self._evict_old_live_progress_locked(run_id)
        self.flush_motion_events(run_id)

    def discard_deleted_run(self, run_id: str) -> None:
        """Drops queued motion persistence & live progress buffers for a deleted run (PR 6)."""
        if not run_id:
            return
        with self._live_lock:
            self._cleanup_evicted_run_locked(run_id)

    async def cancel(self, run_id: str) -> str | None:
        status = await asyncio.to_thread(db.cancel_run, run_id)
        execution = self._comparisons.get(run_id)
        if status == "cancelled" and execution:
            execution.cancelled.set()
            execution.budget.stopped.set()
        if status == "cancelled" and (ledger := self._token_ledgers.get(run_id)):
            ledger.close()
        if status == "cancelled":
            self._finalize_live_progress(run_id, "cancelled", active_roles=[])
        return status

    async def start(self, request: ResearchRequest, *, stream: bool = False) -> ResearchRun:
        # Keep acceptance and scheduling together if the HTTP caller disconnects during admission.
        return await asyncio.shield(self._admit(request, stream))

    async def resume(
        self,
        source_run_id: str,
        *,
        config: RunConfig | None = None,
        mode: str | None = None,
        owner_id: str | None = None,
    ) -> ResearchRun:
        """Creates a recovered run initialized from the latest persisted SQLite checkpoint."""
        record = await asyncio.to_thread(db.get_run, source_run_id, owner_id=owner_id)
        if not record:
            raise KeyError(f"Run '{source_run_id}' not found.")
        checkpoint = await asyncio.to_thread(db.get_latest_run_checkpoint, source_run_id)
        if not checkpoint:
            raise ValueError(f"Run '{source_run_id}' has no persisted checkpoints to resume from.")

        manifest_cfg: dict[str, Any] = {}
        for event in record.get("reasoning_trace") or []:
            if isinstance(event, dict) and event.get("action") == RUN_MANIFEST_ACTION:
                if isinstance(event.get("configuration"), dict):
                    manifest_cfg = dict(event["configuration"])
                break

        saved_agent_modes = (
            dict(manifest_cfg["agent_modes"])
            if isinstance(manifest_cfg.get("agent_modes"), dict)
            else None
        )
        effective_mode = mode if mode is not None else manifest_cfg.get("mode_override")
        run_cfg = config or RunConfig.capture(agent_modes=saved_agent_modes)
        if config is not None and saved_agent_modes and effective_mode is None:
            run_cfg = config.with_overrides(
                AGENT_RETRIEVAL_MODE=saved_agent_modes.get("retrieval", config.AGENT_RETRIEVAL_MODE),
                AGENT_READER_MODE=saved_agent_modes.get("reader", config.AGENT_READER_MODE),
                AGENT_SUMMARIZER_MODE=saved_agent_modes.get("summarizer", config.AGENT_SUMMARIZER_MODE),
                AGENT_FACTCHECKER_MODE=saved_agent_modes.get(
                    "fact_checker",
                    saved_agent_modes.get("factchecker", config.AGENT_FACTCHECKER_MODE),
                ),
                AGENT_WRITER_MODE=saved_agent_modes.get("writer", config.AGENT_WRITER_MODE),
            )

        ckpt_state = dict(checkpoint.get("state") or {})
        integrity = checkpoint.get("integrity")
        await asyncio.to_thread(verify_checkpoint, ckpt_state, integrity, run_cfg, effective_mode)
        if ckpt_state.get("query") != record.get("question"):
            raise ValueError("input_changed")
        doc_ids = tuple(d for d in (record.get("document_ids") or []) if isinstance(d, str) and d)
        ckpt_scope = [
            item for item in (ckpt_state.get("document_scope") or [])
            if isinstance(item, dict)
        ]
        # The run table also contains synthetic IDs of uncatalogued local paths.
        # Resolve a mixed set by path, then require the entire saved ID/SHA manifest.
        if ckpt_scope:
            doc_ids = (tuple(item["id"] for item in ckpt_scope)
                       if all(item.get("catalogued", True) for item in ckpt_scope) else ())
        ckpt_paths = list(ckpt_state.get("pdf_paths") or [])
        if not ckpt_paths and ckpt_scope:
            ckpt_paths = [str(item["path"]) for item in ckpt_scope if isinstance(item.get("path"), str) and item.get("path")]
        pdf_path = ckpt_state.get("pdf_path") or (ckpt_paths[0] if ckpt_paths else None)
        saved_chat_history = [
            dict(turn) for turn in (ckpt_state.get("chat_history") or [])
            if isinstance(turn, dict)
        ]
        saved_answer_lang = ckpt_state.get("answer_language")
        comparison_plan = bool(manifest_cfg.get("comparison_plan_requested", False))
        retrieval_cfg = manifest_cfg.get("retrieval") if isinstance(manifest_cfg.get("retrieval"), dict) else {}
        limits_cfg = manifest_cfg.get("limits") if isinstance(manifest_cfg.get("limits"), dict) else {}
        saved_policy = resolve_parallel_policy(
            retrieval_cfg.get("parallel_requested") if "parallel_policy" not in retrieval_cfg else None,
            retrieval_cfg.get("parallel_policy"),
        )
        parallel_retrieval = (
            True if saved_policy == ParallelPolicy.ENABLED
            else (False if saved_policy == ParallelPolicy.DISABLED else None)
        )
        auto_scout = bool(manifest_cfg.get("auto_scout_requested", False))
        max_reflection_loops = limits_cfg.get("requested_reflection_loops")
        if max_reflection_loops is None and "max_reflection_loops" in ckpt_state:
            max_reflection_loops = ckpt_state.get("max_reflection_loops")
        token_budget = manifest_cfg.get("token_budget")
        comparison_timeout_seconds = float(
            manifest_cfg.get("comparison_timeout_seconds") or DEFAULT_COMPARISON_TIMEOUT_SECONDS
        )
        # Legacy checkpoints saved before Hub mode lack `supervisor_mode`; preserve `"pipeline"` for them.
        saved_supervisor_mode = str(
            ckpt_state.get("supervisor_mode")
            or manifest_cfg.get("supervisor_mode")
            or "pipeline"
        )
        saved_strategy_switch = bool(ckpt_state.get("enable_retrieval_strategy_switch", False))
        start_at_node = resolve_next_node_after_checkpoint(
            checkpoint.get("node_name"),
            ckpt_state,
            comparison_plan=comparison_plan,
            supervisor_mode=saved_supervisor_mode,
        )

        saved_owner_id = (
            str(record.get("owner_id") or "").strip()
            or str(ckpt_state.get("owner_id") or "").strip()
            or (owner_id.strip() if isinstance(owner_id, str) and owner_id.strip() else None)
        )
        saved_workspace_id = str(ckpt_state.get("workspace_id") or "").strip() or None
        saved_session_id = (
            str(record.get("session_id") or "").strip()
            or str(ckpt_state.get("session_id") or "").strip()
            or None
        )

        request = ResearchRequest(
            query=str(ckpt_state.get("query") or record.get("question") or ""),
            config=run_cfg,
            mode=effective_mode,
            document_ids=doc_ids,
            pdf_path=pdf_path if not doc_ids else None,
            auto_scout=auto_scout,
            max_reflection_loops=max_reflection_loops,
            chat_history=saved_chat_history,
            parallel_retrieval=parallel_retrieval,
            parallel_policy=saved_policy,
            comparison_plan=comparison_plan,
            comparison_timeout_seconds=comparison_timeout_seconds,
            token_budget=token_budget,
            answer_language=saved_answer_lang,
            supervisor_mode=saved_supervisor_mode,
            enable_retrieval_strategy_switch=saved_strategy_switch,
            session_id=saved_session_id,
            owner_id=saved_owner_id,
            workspace_id=saved_workspace_id,
            resume_state=ckpt_state,
            resume_integrity=integrity,
            resumed_from_run_id=source_run_id,
            resumed_from_step=checkpoint.get("step_index"),
            resumed_from_node=checkpoint.get("node_name"),
            resume_start_at_node=start_at_node,
        )
        return await self.start(request)

    async def _admit(self, request: ResearchRequest, stream: bool) -> ResearchRun:
        resume_paths = (
            [item["path"] for item in (request.resume_state.get("document_scope") or [])]
            if isinstance(request.resume_state, dict)
            else []
        )
        if not request.document_ids and resume_paths:
            sources = await asyncio.to_thread(_resolve_paths, resume_paths, request.owner_id)
        else:
            sources = await asyncio.to_thread(_resolve_selection, request.document_ids, request.pdf_path, request.owner_id)
        if request.resume_state is not None:
            await asyncio.to_thread(verify_checkpoint, request.resume_state, request.resume_integrity,
                                    request.config, request.mode, sources=sources)
        has_checkpoint_evidence = bool(
            isinstance(request.resume_state, dict)
            and (request.resume_state.get("source_units") or request.resume_state.get("retrieved_docs"))
        )
        scout_enabled = request.auto_scout and not sources and not has_checkpoint_evidence
        waiting = not sources and not scout_enabled and not has_checkpoint_evidence
        raw_sup_mode = str(
            request.supervisor_mode
            if request.supervisor_mode is not None
            else getattr(request.config, "SUPERVISOR_MODE", "hub")
        ).strip().lower()
        effective_supervisor_mode = (
            raw_sup_mode if raw_sup_mode in {"pipeline", "hub", "hybrid_p2p"} else "hub"
        )
        resolved_parallel_policy = resolve_parallel_policy(request.parallel_retrieval, request.parallel_policy)
        initial_independent_count = max(
            len(sources),
            len(supervisor_planner.plan_query(request.query).sub_queries),
        )
        admission = manifest_event(
            request.config, mode=request.mode, auto_scout=request.auto_scout, scout_enabled=scout_enabled,
            reflection_loops=request.max_reflection_loops, parallel_retrieval=request.parallel_retrieval,
            parallel_policy=resolved_parallel_policy,
            independent_task_count=initial_independent_count,
            comparison_plan=request.comparison_plan,
            token_budget=request.token_budget,
            supervisor_mode=effective_supervisor_mode,
        )
        traces = [admission]
        if request.resumed_from_run_id:
            if isinstance(request.resume_state, dict):
                prior_graph_traces = [
                    deepcopy(entry)
                    for entry in (request.resume_state.get("reasoning_trace") or [])
                    if isinstance(entry, dict)
                    and entry.get("action") not in {RUN_MANIFEST_ACTION, "run_resumed_from_checkpoint"}
                ]
                traces.extend(prior_graph_traces)
            traces.append({
                "action": "run_resumed_from_checkpoint",
                "source_run_id": request.resumed_from_run_id,
                "resumed_from_step": request.resumed_from_step,
                "resumed_from_node": request.resumed_from_node,
                "resume_start_at_node": request.resume_start_at_node,
            })
        comparison_query = (
            admission["configuration"]["comparison_plan_enabled"]
            and supervisor_planner.plan_query(request.query).is_comparative_query
        )
        requested_doc_count = len(set(request.document_ids))
        missing_comparison_source = comparison_query and requested_doc_count >= 2 and len(sources) < requested_doc_count
        comparison = comparison_query and not missing_comparison_source and (
            scout_enabled or supervisor_planner.plan_document_comparison({
                "pdf_paths": [source["path"] for source in sources], "is_comparative_query": True,
            }) is not None
        )
        if comparison:
            admission["configuration"]["comparison_timeout_seconds"] = request.comparison_timeout_seconds
        report = None
        if missing_comparison_source:
            admission["configuration"]["auto_scout_enabled"] = False
            refusal = incomplete_comparison("selected_source_unavailable")
            report = refusal["final_report"]
            traces.extend(refusal["reasoning_trace"])
            traces.append({"action": "run_outcome", "answer_status": refusal["answer_status"]})
        elif waiting:
            lang_bundle = resolve_language_bundle(
                request.query,
                explicit_answer_language=request.answer_language,
            )
            w_lang = lang_bundle["answer_language"]
            w_msg = localized_status_message("WAITING_FOR_DOCUMENT", language=w_lang, query=request.query)
            if w_lang == "en":
                report = f"# System Notice\n\n> **Status:** `WAITING_FOR_DOCUMENT`\n\n{w_msg}"
            else:
                report = WAITING_REPORT
            traces.append({"action": "waiting_for_document", "message": w_msg})
        terminal = waiting or missing_comparison_source
        record = await asyncio.to_thread(
            db.save_run,
            run_id=f"run_{uuid.uuid4().hex[:10]}",
            question=request.query,
            status="completed" if terminal else "processing",
            final_report=report,
            reasoning_trace=traces,
            session_id=request.session_id,
            documents=sources,
            owner_id=request.owner_id,
        )
        steps = asyncio.Queue() if stream else None
        if terminal:
            if steps is not None:
                steps.put_nowait(None)
            return ResearchRun(record, None, steps)

        execution = None
        if comparison:
            execution = _ComparisonExecution(ComparisonBudget(time.monotonic() + request.comparison_timeout_seconds))
            self._comparisons[record["id"]] = execution
        with (
            capture_worker_observations(),
            use_comparison_budget(execution.budget if execution else None),
            capture_token_usage(request.token_budget) as ledger,
        ):
            self._token_ledgers[record["id"]] = ledger
            self._record_live_progress(record["id"], _build_initial_live_progress(record["id"], request.query, sources))
            task = asyncio.create_task(
                self._execute(
                    record["id"],
                    request,
                    sources,
                    traces,
                    steps,
                    execution,
                    ledger,
                    persisted_session_id=record.get("session_id"),
                    persisted_owner_id=record.get("owner_id"),
                )
            )
        self.tasks[record["id"]] = task
        return ResearchRun(record, task, steps)

    async def _execute(
        self,
        run_id: str,
        request: ResearchRequest,
        sources: list[dict[str, Any]],
        traces: list[dict[str, Any]],
        steps: asyncio.Queue[RunStep | None] | None,
        execution: _ComparisonExecution | None,
        ledger: RunTokenLedger,
        *,
        persisted_session_id: str | None = None,
        persisted_owner_id: str | None = None,
    ) -> ResearchResult:
        run_started_monotonic = time.monotonic()
        paths = [source["path"] for source in sources]
        lang_bundle = resolve_language_bundle(
            request.query,
            explicit_answer_language=request.answer_language,
        )
        raw_sup_mode = str(
            request.supervisor_mode
            if request.supervisor_mode is not None
            else getattr(request.config, "SUPERVISOR_MODE", "hub")
        ).strip().lower()
        effective_supervisor_mode = (
            raw_sup_mode if raw_sup_mode in {"pipeline", "hub", "hybrid_p2p"} else "hub"
        )
        effective_owner_id = (
            str(persisted_owner_id or request.owner_id or "shared").strip() or "shared"
        )
        effective_workspace_id = (
            str(request.workspace_id or "default").strip() or "default"
        )
        effective_session_id = (
            str(persisted_session_id or request.session_id or "").strip() or None
        )
        state: dict[str, Any] = {
            "run_id": run_id,
            "owner_id": effective_owner_id,
            "workspace_id": effective_workspace_id,
            "session_id": effective_session_id,
            "query": request.query,
            "query_language": lang_bundle["query_language"],
            "answer_language": lang_bundle["answer_language"],
            "source_language": lang_bundle["source_language"],
            "pdf_path": paths[0] if paths else None,
            "pdf_paths": paths,
            "document_scope": [
                {
                    "id": s["id"],
                    "name": s["name"],
                    "path": s["path"],
                    "sha256": s["sha256"],
                    "catalogued": bool(s.get("catalogued", False)),
                }
                for s in sources
            ],
            "retry_count": 0,
            "supervisor_mode": effective_supervisor_mode,
            "enable_retrieval_strategy_switch": bool(request.enable_retrieval_strategy_switch),
            "chat_history": request.chat_history,
        }
        if isinstance(request.resume_state, dict):
            for key in CHECKPOINT_STATE_KEYS:
                if key in {"document_scope", "pdf_paths", "pdf_path"}:
                    continue
                if key in request.resume_state and request.resume_state[key] is not None:
                    state[key] = deepcopy(request.resume_state[key])
            if paths:
                state["pdf_path"] = paths[0]
                state["pdf_paths"] = paths
        # Always bind the active executing `run_id`, authenticated `owner_id`/`workspace_id`,
        # and SQLite-accepted `session_id` (distinct from `run_id` so resume never overwrites conversation ID).
        state["run_id"] = run_id
        state["owner_id"] = effective_owner_id
        state["workspace_id"] = effective_workspace_id
        if effective_session_id:
            state["session_id"] = effective_session_id
        if request.resumed_from_run_id:
            state["source_run_id"] = request.resumed_from_run_id
            if isinstance(state.get("pending_tasks"), list):
                rebound_tasks: list[Any] = []
                for item in state["pending_tasks"]:
                    if isinstance(item, dict):
                        tcopy = deepcopy(item)
                        prev_task_run = tcopy.get("run_id")
                        tcopy["run_id"] = run_id
                        if prev_task_run and prev_task_run != run_id:
                            tmeta = dict(tcopy.get("metadata") or {})
                            tmeta.setdefault("source_run_id", prev_task_run)
                            tcopy["metadata"] = tmeta
                        rebound_tasks.append(tcopy)
                    else:
                        rebound_tasks.append(item)
                state["pending_tasks"] = rebound_tasks
        if request.max_reflection_loops is not None:
            state["max_reflection_loops"] = request.max_reflection_loops
        deadline_at = execution.budget.deadline_at if execution else None
        remaining = max(0, deadline_at - time.monotonic()) if deadline_at is not None else None
        timeout = asyncio.timeout(remaining)
        watcher = None
        if execution:
            owner = asyncio.current_task()
            assert owner is not None

            async def interrupt():
                await execution.cancelled.wait()
                owner.cancel()

            watcher = asyncio.create_task(interrupt())
        try:
            async with timeout:
                if request.resume_state is not None:
                    await asyncio.to_thread(verify_checkpoint, request.resume_state, request.resume_integrity,
                                            request.config, request.mode, sources=sources)
                if (
                    request.resume_start_at_node not in {END, "__end__"}
                    and await asyncio.to_thread(db.run_is_processing, run_id)
                ):
                    resolved_par_policy = resolve_parallel_policy(request.parallel_retrieval, request.parallel_policy)
                    effective_par_flag = should_enable_parallel_dispatch(
                        resolved_par_policy,
                        independent_task_count=max(
                            len(paths),
                            len(supervisor_planner.plan_query(request.query).sub_queries),
                        ),
                    )
                    graph_kwargs: dict[str, Any] = {
                        "mode": request.mode,
                        "run_config": request.config.with_overrides(
                            SOURCE_MANIFEST_SHA256=fingerprint([(s["id"], s["sha256"]) for s in sources])
                        ),
                        "auto_scout": request.auto_scout and not sources,
                        "parallel_retrieval": effective_par_flag if request.parallel_retrieval is not None else request.parallel_retrieval,
                        "comparison_plan": request.comparison_plan,
                    }
                    try:
                        _sig_params = inspect.signature(build_research_rag_graph).parameters
                        _accepts_sup = "supervisor_mode" in _sig_params or any(
                            p.kind == inspect.Parameter.VAR_KEYWORD for p in _sig_params.values()
                        )
                        _accepts_pol = "parallel_policy" in _sig_params or any(
                            p.kind == inspect.Parameter.VAR_KEYWORD for p in _sig_params.values()
                        )
                    except (TypeError, ValueError):
                        _accepts_sup = False
                        _accepts_pol = False
                    if _accepts_sup:
                        graph_kwargs["supervisor_mode"] = state.get("supervisor_mode") or effective_supervisor_mode
                    if _accepts_pol:
                        graph_kwargs["parallel_policy"] = resolved_par_policy
                    else:
                        graph_kwargs["parallel_retrieval"] = effective_par_flag
                    if request.auto_scout and sources:
                        graph_kwargs["allow_scout_handoff"] = True
                    if request.resume_start_at_node:
                        graph_kwargs["start_at_node"] = request.resume_start_at_node
                    graph = await asyncio.to_thread(build_research_rag_graph, **graph_kwargs)
                    start_time = time.monotonic()
                    step_counter = int(request.resumed_from_step or 0)
                    cumulative_graph_trace: list[dict[str, Any]] = [
                        deepcopy(entry)
                        for entry in (state.get("reasoning_trace") or [])
                        if isinstance(entry, dict)
                        and entry.get("action") not in {RUN_MANIFEST_ACTION, "run_resumed_from_checkpoint"}
                    ]
                    cumulative_agent_messages: list[dict[str, Any]] = [
                        deepcopy(msg)
                        for msg in (state.get("agent_messages") or [])
                        if isinstance(msg, dict)
                    ]
                    state["reasoning_trace"] = list(cumulative_graph_trace)
                    state["agent_messages"] = list(cumulative_agent_messages)
                    with bind_motion_event_emitter(run_id, lambda ev: self._on_live_motion_event(run_id, ev)):
                        async with aclosing(graph.astream(state.copy(), stream_mode="updates")) as updates:
                            while await asyncio.to_thread(db.run_is_processing, run_id):
                                chunk = await anext(updates, None)
                                traces.extend(ledger.drain())
                                ledger.check()
                                if chunk is None:
                                    break
                                now = time.monotonic()
                                elapsed = round(max(0.1, now - start_time), 1)
                                start_time = now
                                traces.extend(drain_worker_observations())
                                for node, output in chunk.items():
                                    if not isinstance(output, dict):
                                        continue
                                    added = None
                                    if node == "scout_node" and (output.get("pdf_path") or output.get("pdf_paths")):
                                        found_paths = output.get("pdf_paths") or [output["pdf_path"]]
                                        if not sources:
                                            added = await asyncio.to_thread(_resolve_paths, found_paths)
                                            if not added:
                                                raise RuntimeError("Tài liệu Auto-Scout vừa tìm không còn truy cập được.")
                                            sources = added
                                            paths = [source["path"] for source in sources]
                                        else:
                                            existing_path_set = {source["path"] for source in sources}
                                            resolved_found = await asyncio.to_thread(_resolve_paths, found_paths)
                                            newly_added = [s for s in resolved_found if s["path"] not in existing_path_set]
                                            if newly_added:
                                                sources = [*sources, *newly_added]
                                                paths = [source["path"] for source in sources]
                                                added = sources
                                    raw_node_traces = [
                                        deepcopy(trace) for trace in output.get("reasoning_trace") or []
                                        if isinstance(trace, dict)
                                    ]
                                    node_traces = deepcopy(raw_node_traces)
                                    catalogued = [source for source in sources if source["catalogued"]]
                                    pin_answer_figures(node_traces, catalogued, paths)
                                    for trace in node_traces:
                                        trace.update(duration=f"{elapsed}s", duration_sec=elapsed, timestamp=time.time())
                                    traces.extend(node_traces)
                                    cumulative_graph_trace.extend(raw_node_traces)
                                    raw_node_messages = [
                                        deepcopy(msg) for msg in output.get("agent_messages") or []
                                        if isinstance(msg, dict)
                                    ]
                                    cumulative_agent_messages.extend(raw_node_messages)
                                    state.update(output)
                                    if sources:
                                        state["document_scope"] = deepcopy(sources)
                                    state["reasoning_trace"] = list(cumulative_graph_trace)
                                    state["agent_messages"] = list(cumulative_agent_messages)
                                    step_counter += 1
                                    live_snap = _build_live_step_snapshot(
                                        node, output, state, sources, step=step_counter, elapsed=elapsed, run_id=run_id
                                    )
                                    committed_node_ev = self._record_node_step_progress(
                                        run_id, live_snap, request.query, sources
                                    )
                                    if committed_node_ev:
                                        live_snap["event_id"] = committed_node_ev["event_id"]
                                        live_snap["sequence"] = committed_node_ev["sequence"]
                                        raw_att = committed_node_ev.get("attempt")
                                        if isinstance(raw_att, int) and not isinstance(raw_att, bool):
                                            live_snap["attempt"] = raw_att
                                        raw_acc = committed_node_ev.get("accepted")
                                        if isinstance(raw_acc, bool):
                                            live_snap["accepted"] = raw_acc
                                    if node_traces:
                                        node_traces[-1]["live_pdf_snapshot"] = _compact_snapshot_for_trace(live_snap)
                                    schema_snap = state.get("document_schema") or {}
                                    checkpoint_state = {
                                        key: state.get(key)
                                        for key in CHECKPOINT_STATE_KEYS
                                        if key in state
                                    }
                                    await asyncio.to_thread(
                                        db.save_run_checkpoint,
                                        run_id,
                                        step_counter,
                                        node,
                                        checkpoint_state,
                                        config=request.config, mode=request.mode,
                                        evidence_store=schema_snap.get("evidence_store"),
                                        dag_state=schema_snap.get("research_dag"),
                                    )
                                    progress = [
                                        event for event in traces
                                        if event.get("action") not in {"citation_audit", "answer_figures"}
                                    ]
                                    accepted = await asyncio.to_thread(
                                        db.update_run_result, run_id, status="processing",
                                        reasoning_trace=progress, documents=added, deadline_at=deadline_at,
                                    )
                                    if not accepted:
                                        break
                                    if steps is not None:
                                        steps.put_nowait(RunStep(node, output, node_traces))

                traces.extend(drain_worker_observations())
                traces.extend(ledger.drain())
                ledger.check()
                spans = state.get("evidence_spans") or []
                # The stream may still be reading the node traces queued during execution.
                traces = deepcopy(traces)
                await asyncio.to_thread(pin_citation_provenance, traces, state, sources)
                comparison = comparison_schedule(traces) if request.comparison_plan else None
                if comparison and state.get("answer_status") != "INSUFFICIENT_EVIDENCE":
                    cited = {ref.get("catalog_id") for ref in get_citation_audit(traces).get("references", [])}
                    reason = None
                    if comparison.get("stage") != COMPARISON_REVIEW or comparison.get("status") != "COMPLETED":
                        reason = "comparison_review_incomplete"
                    elif get_citation_audit(traces).get("writer_missing_evidence"):
                        reason = "missing_audited_source"
                    elif not cited.issuperset(source["id"] for source in sources):
                        reason = "source_snapshot_unconfirmed"
                    if reason:
                        refusal = incomplete_comparison(reason)
                        state.update(refusal)
                        spans = []
                        traces = [event for event in traces if event.get("action") not in {"citation_audit", "answer_figures"}]
                        traces.extend(refusal["reasoning_trace"])
                provenance = get_citation_audit(traces).get("evidence_provenance", {})
                invalid = next((item["status"] for item in provenance.values() if item["status"] != "linked"), None)
                if invalid:
                    revised = await asyncio.to_thread(republish_valid_claims, traces, state, sources)
                    traces = [event for event in traces if event.get("action") not in {"citation_audit", "answer_figures"}]
                    if revised:
                        state.update(revised)
                        spans = revised["evidence_spans"]
                        traces.extend(revised["reasoning_trace"])
                    else:
                        message = ("Tài liệu đã thay đổi hoặc không còn truy cập được. Vui lòng chạy lại."
                                   if lang_bundle["answer_language"] == "vi" else
                                   "The source changed or is unavailable. Start a new run.")
                        state.update(answer_status="INSUFFICIENT_EVIDENCE", verification_status="INSUFFICIENT_EVIDENCE",
                                     verification_summary={"reason": invalid, "supported_count": 0},
                                     verified_claims=[], answer=message, short_answer=message, final_report=message)
                        spans = []
                    traces.append({"action": "publication_filtered" if revised else "publication_blocked", "reason": invalid})
                final_ans_status = state.get("answer_status")
                if is_pre_research_control_status(final_ans_status):
                    final_v_status = None
                    final_v_summary = {}
                else:
                    raw_vs = state.get("verification_status")
                    raw_vsum = state.get("verification_summary") if isinstance(state.get("verification_summary"), dict) else None
                    if raw_vs and raw_vsum:
                        final_v_status = str(raw_vs)
                        final_v_summary = dict(raw_vsum)
                    else:
                        v_claims_s = list(state.get("verified_claims") or [])
                        r_claims_s = list(state.get("rejected_claims") or [])
                        c_cnt = sum(
                            1 for r in r_claims_s
                            if isinstance(r, dict) and str(r.get("status") or "").strip().lower() in {"contradict", "contradicted", "refuted"}
                        )
                        v_st_enum, final_v_summary = resolve_verification_status(
                            supported_count=len(v_claims_s),
                            contradicted_count=c_cnt,
                            insufficient_count=len(r_claims_s) - c_cnt,
                            evidence_gap_count=len(state.get("evidence_gaps") or []),
                            fact_check_label=state.get("fact_check_label"),
                            answer_status=final_ans_status,
                            processing_status=state.get("processing_status"),
                            verification_complete=not bool(state.get("verification_incomplete")),
                            budget_exhausted=bool(state.get("budget_exhausted")),
                            critic_action=state.get("critic_action"),
                            verification_error=state.get("verification_error"),
                        )
                        final_v_status = v_st_enum.value
                def _count_real_llm_calls(trace_items: list[dict[str, Any]]) -> int:
                    tok_calls = sum(1 for ev in trace_items if isinstance(ev, dict) and ev.get("action") == TOKEN_USAGE_ACTION)
                    if tok_calls > 0:
                        return tok_calls
                    prov_calls = sum(
                        1 for ev in trace_items
                        if isinstance(ev, dict) and ev.get("action") in {PROVIDER_INFERENCE_ACTION, WORKER_INFERENCE_ACTION}
                    )
                    return prov_calls

                def _count_real_rounds(trace_items: list[dict[str, Any]], st_obj: dict[str, Any]) -> int:
                    max_r = int(st_obj.get("retry_count") or 0) + 1
                    for ev in trace_items:
                        if isinstance(ev, dict) and ev.get("action") not in {
                            RUN_MANIFEST_ACTION, WORKER_INFERENCE_ACTION, TOKEN_USAGE_ACTION, PROVIDER_INFERENCE_ACTION, "run_outcome",
                        }:
                            rc = ev.get("retry_count")
                            if isinstance(rc, int) and rc >= 0:
                                max_r = max(max_r, rc + 1)
                    return max_r

                observed_elapsed_ms = max(0, int(round((time.monotonic() - run_started_monotonic) * 1000)))
                observed_llm_calls = _count_real_llm_calls(traces)
                observed_rounds = _count_real_rounds(traces, state)
                outcome_event: dict[str, Any] = {
                    "action": "run_outcome",
                    "verification_status": final_v_status,
                    "verification_summary": final_v_summary,
                    "llm_calls": observed_llm_calls,
                    "rounds": observed_rounds,
                    "elapsed_ms": observed_elapsed_ms,
                }
                if final_ans_status:
                    outcome_event["answer_status"] = final_ans_status
                traces.append(outcome_event)
            accepted = await asyncio.to_thread(
                db.update_run_result, run_id, status="completed", final_report=state.get("final_report") or "",
                verified_claims=state.get("verified_claims"), rejected_claims=state.get("rejected_claims"),
                evidence_spans=spans, reasoning_trace=traces, deadline_at=deadline_at,
            )
            if accepted:
                self._finalize_live_progress(run_id, "completed", active_roles=[])
            elif deadline_at is not None and time.monotonic() >= deadline_at:
                raise ScheduleTimeoutError("Comparison run timed out.")
            else:
                cur_rec = await asyncio.to_thread(db.get_run, run_id)
                cur_st = str((cur_rec or {}).get("status") or "cancelled").lower()
                self._finalize_live_progress(
                    run_id,
                    cur_st if cur_st in {"completed", "failed", "cancelled"} else "cancelled",
                    active_roles=[],
                )
        except asyncio.CancelledError:
            db_st: str | None = None
            if execution is None or not execution.cancelled.is_set():
                try:
                    db_st = await asyncio.to_thread(db.cancel_run, run_id)
                except BaseException:
                    db_st = None
                self._finalize_live_progress(
                    run_id,
                    db_st if db_st in {"completed", "failed", "cancelled"} else "cancelled",
                    active_roles=[],
                )
                raise
            try:
                cur_rec = await asyncio.to_thread(db.get_run, run_id)
                db_st = str((cur_rec or {}).get("status") or "cancelled").lower()
            except BaseException:
                db_st = "cancelled"
            self._finalize_live_progress(
                run_id,
                db_st if db_st in {"completed", "failed", "cancelled"} else "cancelled",
                active_roles=[],
            )
        except Exception as exc:
            traces.extend(drain_worker_observations())
            traces.extend(ledger.drain())
            fail_elapsed_ms = max(0, int(round((time.monotonic() - run_started_monotonic) * 1000)))
            fail_llm_calls = sum(1 for ev in traces if isinstance(ev, dict) and ev.get("action") == TOKEN_USAGE_ACTION) or sum(
                1 for ev in traces
                if isinstance(ev, dict) and ev.get("action") in {PROVIDER_INFERENCE_ACTION, WORKER_INFERENCE_ACTION}
            )
            fail_rounds = max(
                [int(state.get("retry_count") or 0) + 1]
                + [
                    int(ev.get("retry_count") or 0) + 1
                    for ev in traces
                    if isinstance(ev, dict) and isinstance(ev.get("retry_count"), int)
                ]
            )
            if budget_stop := ledger.stop_status:
                traces = [
                    event for event in traces
                    if event.get("action") not in {"citation_audit", "answer_figures", "run_outcome"}
                ]
                v_fail_st, v_fail_sum = resolve_verification_status(
                    answer_status=budget_stop,
                    processing_status="VERIFICATION_FAILED",
                    verification_complete=False,
                    budget_exhausted=True,
                    verification_error=budget_stop,
                )
                traces.append({
                    "action": "run_outcome",
                    "answer_status": budget_stop,
                    "verification_status": v_fail_st.value,
                    "verification_summary": v_fail_sum,
                    "llm_calls": fail_llm_calls,
                    "rounds": fail_rounds,
                    "elapsed_ms": fail_elapsed_ms,
                })
                error = budget_stop
            elif execution and (timeout.expired() or isinstance(exc, ScheduleTimeoutError)):
                execution.budget.stopped.set()
                traces = [
                    event for event in traces
                    if event.get("action") not in {"citation_audit", "answer_figures", "run_outcome"}
                ]
                v_fail_st, v_fail_sum = resolve_verification_status(
                    answer_status="TIMED_OUT",
                    processing_status="VERIFICATION_FAILED",
                    verification_complete=False,
                    verification_error="Comparison run timed out.",
                )
                traces.append({
                    "action": "run_outcome",
                    "answer_status": "TIMED_OUT",
                    "verification_status": v_fail_st.value,
                    "verification_summary": v_fail_sum,
                    "llm_calls": fail_llm_calls,
                    "rounds": fail_rounds,
                    "elapsed_ms": fail_elapsed_ms,
                })
                error = "Comparison run timed out."
            else:
                logger.exception("Research run %s failed", run_id)
                error = str(exc) or type(exc).__name__
                v_fail_st, v_fail_sum = resolve_verification_status(
                    answer_status="VERIFICATION_FAILED",
                    processing_status="VERIFICATION_FAILED",
                    verification_complete=False,
                    verification_error=error,
                )
                traces.append({
                    "action": "run_outcome",
                    "answer_status": "VERIFICATION_FAILED",
                    "verification_status": v_fail_st.value,
                    "verification_summary": v_fail_sum,
                    "llm_calls": fail_llm_calls,
                    "rounds": fail_rounds,
                    "elapsed_ms": fail_elapsed_ms,
                })
            accepted = await asyncio.to_thread(
                db.update_run_result, run_id, status="failed", reasoning_trace=traces, error=error,
            )
            if accepted:
                self._finalize_live_progress(run_id, "failed", error=error, active_roles=[])
            else:
                cur_rec = await asyncio.to_thread(db.get_run, run_id)
                cur_st = str((cur_rec or {}).get("status") or "cancelled").lower()
                self._finalize_live_progress(
                    run_id,
                    cur_st if cur_st in {"completed", "failed", "cancelled"} else "cancelled",
                    error=(cur_rec or {}).get("error") or (error if cur_st == "failed" else None),
                    active_roles=[],
                )
        finally:
            ledger.close()
            try:
                if execution:
                    execution.budget.stopped.set()
                if watcher:
                    watcher.cancel()
                    await asyncio.gather(watcher, return_exceptions=True)
                cur_lp = self.get_live_progress(run_id)
                if isinstance(cur_lp, dict) and not cur_lp.get("is_finalized"):
                    try:
                        cur_rec = await asyncio.to_thread(db.get_run, run_id)
                    except asyncio.CancelledError:
                        self._finalize_live_progress(run_id, "cancelled", active_roles=[])
                        raise
                    except Exception:
                        cur_rec = None
                    cur_st = str((cur_rec or {}).get("status") or "").lower()
                    if cur_st in {"completed", "failed", "cancelled"}:
                        self._finalize_live_progress(
                            run_id,
                            cur_st,
                            error=(cur_rec or {}).get("error"),
                            active_roles=[],
                        )
            finally:
                self._comparisons.pop(run_id, None)
                self._token_ledgers.pop(run_id, None)
                self.tasks.pop(run_id, None)
                if steps is not None:
                    steps.put_nowait(None)
                try:
                    await asyncio.to_thread(db.notify_persistent_write, "run_finished")
                except Exception:
                    pass

        record = await asyncio.to_thread(db.get_run, run_id)
        record = record or {"id": run_id, "status": "cancelled"}
        return ResearchResult(record, state if record["status"] == "completed" else {})
