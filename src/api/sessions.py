"""Chat Sessions Router & Handoff Trace Message Formatter (modularized from `api/app.py`)."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, HTTPException, Request

from api import auth
from api.citations import citation_references, format_run_evidence, hydrate_trace_pdf_targets
from api.figures import answer_figures
from api.run_manifest import get_run_manifest, resolve_run_execution_mode
from api.schemas import RenameSessionRequest
from core import db
from core.citation_audit import get_citation_audit

router = APIRouter()

HANDOFF_ACTIONS = {"agent_handoff", "agent_handoff_received"}
HANDOFF_ROLES = {
    "retrieval": "Retrieval",
    "reader": "Reader",
    "summarizer": "Summarizer",
    "fact_checker": "Fact Checker",
    "writer": "Writer",
    "scout": "Scout",
}
HANDOFF_REASONS = {
    "unread_chunks": "Cần đọc thêm đoạn đã truy hồi",
    "missing_evidence": "Cần tìm thêm bằng chứng",
    "revise_draft": "Cần sửa bản nháp",
    "revise_rejected_claims": "Cần sửa nhận định bị bác bỏ",
}


def format_handoff_trace_message(trace: dict[str, Any]) -> str:
    action = str(trace.get("action") or "Xử lý thành công")
    if action not in HANDOFF_ACTIONS:
        return action
    sender = HANDOFF_ROLES.get(str(trace.get("sender")), "Tác tử gửi")
    recipient = HANDOFF_ROLES.get(str(trace.get("recipient")), "tác tử nhận")
    if action == "agent_handoff_received":
        return f"{recipient} đã nhận yêu cầu từ {sender}"
    reason = HANDOFF_REASONS.get(str(trace.get("reason")))
    message = f"{sender} gửi yêu cầu đến {recipient}"
    return f"{message}. {reason}." if reason else message


@router.get("/api/sessions")
def list_chat_sessions(request: Request = None):
    owner_id = auth.resolve_owner_scope(request)
    return {"sessions": auth.call_scoped(db.list_sessions, owner_id=owner_id)}


@router.get("/api/sessions/{session_id}")
def get_chat_session(session_id: str, request: Request = None):
    owner_id = auth.resolve_owner_scope(request)
    sess = auth.call_scoped(db.get_session, session_id, owner_id=owner_id)
    if not sess:
        raise HTTPException(status_code=404, detail="Session not found.")
    runs = auth.call_scoped(db.get_session_runs, session_id, owner_id=owner_id)
    documents = auth.call_scoped(db.list_documents, owner_id=owner_id) if runs else []
    docs_by_id = {d["id"]: d for d in documents if isinstance(d, dict) and d.get("id")}
    file_versions = {}
    for run in runs:
        spans = run.get("evidence_spans") or []
        traces = run.get("reasoning_trace") or []
        references = citation_references(traces, spans, documents, file_versions=file_versions)
        manifest = get_run_manifest(run)
        resolved_mode = resolve_run_execution_mode(run, manifest)
        run["citation_references"] = references
        run["citation_audit"] = get_citation_audit(traces)
        run["run_manifest"] = manifest
        if resolved_mode:
            run["execution_mode"] = resolved_mode
            run["mode"] = resolved_mode
        run["figures"] = answer_figures(traces, documents_by_id=docs_by_id, file_versions=file_versions)
        run["evidence"] = format_run_evidence(spans, references, documents=documents, file_versions=file_versions)
        hydrated_traces = hydrate_trace_pdf_targets(traces, documents, file_versions=file_versions)
        run["reasoning_trace"] = [
            {**entry, "message": format_handoff_trace_message(entry)}
            if isinstance(entry, dict) and entry.get("action") in HANDOFF_ACTIONS else entry
            for entry in hydrated_traces
        ]
    return {"session": sess, "runs": runs}


@router.post("/api/sessions/{session_id}/rename")
@router.patch("/api/sessions/{session_id}")
def rename_chat_session(session_id: str, req: RenameSessionRequest, request: Request = None):
    owner_id = auth.resolve_owner_scope(request)
    new_title = req.title.strip()
    if not new_title:
        raise HTTPException(status_code=400, detail="Title cannot be empty.")
    ok = auth.call_scoped(db.rename_session, session_id, new_title, owner_id=owner_id)
    if not ok:
        raise HTTPException(status_code=404, detail="Session not found.")
    return {"status": "success", "session_id": session_id, "title": new_title}


@router.delete("/api/sessions/{session_id}")
def delete_chat_session(session_id: str, request: Request = None):
    owner_id = auth.resolve_owner_scope(request)
    ok = auth.call_scoped(db.delete_session, session_id, owner_id=owner_id)
    return {"status": "success", "deleted": ok}


@router.delete("/api/sessions")
def clear_all_chat_sessions(request: Request = None):
    owner_id = auth.resolve_owner_scope(request)
    deleted = auth.call_scoped(db.clear_all_sessions, owner_id=owner_id)
    return {"status": "success", "deleted_count": deleted}
