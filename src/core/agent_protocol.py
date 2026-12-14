"""
Typed Multi-Agent Communication Protocol (`AgentTask`, `AgentResult`, `AgentMessage`).

Provides structured, checkpoint-safe contracts between the Supervisor Hub and all 6 specialist
agents (`scout`, `retrieval`, `reader`, `summarizer`, `fact_checker`, `writer`) plus
`comparison_review`. Keeps blackboard messages compact (metadata & short focus strings only,
never raw chunk or PDF blobs) so SQLite checkpoints stay small and fast.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from graphlib import CycleError, TopologicalSorter
from hashlib import sha256
import json
import os
import time
from typing import Any, Iterable, Literal, Mapping

from core.coordination import ALLOWED_HANDOFF_TARGETS, AgentDecision


# Raw specialist payloads are validated before the scheduler adds its own metadata.
ROLE_RESULT_LISTS: dict[str, tuple[str, ...]] = {
    "scout": ("pdf_paths",),
    "retrieval": ("retrieved_docs",),
    "reader": ("source_units",),
    "summarizer": ("claims", "evidence_spans"),
    "fact_checker": ("verified_claims", "rejected_claims", "unverified_claims", "evidence_gaps"),
    "writer": (),
}
ROLE_REQUIRED_RESULTS = {
    "retrieval": ("retrieved_docs",),
    "reader": ("source_units",),
    "summarizer": ("claims", "evidence_spans"),
    "writer": ("final_report",),
}
CONTROLLED_RESULT_KEYS = frozenset({
    "committed_task_commits", "last_result", "pending_tasks", "handoff_budgets", "handoff_budget_limits",
    "retry_count", "peer_negotiation_outcome", "disabled_agent_handoffs", "supervisor_mode",
})
RESULT_WRITERS = {
    "verified_claims": {"fact_checker"}, "rejected_claims": {"fact_checker"},
    "unverified_claims": {"fact_checker"}, "fact_check_label": {"fact_checker"},
    "final_report": {"writer"}, "written_report_data": {"writer"},
    "retrieved_docs": {"retrieval"}, "source_units": {"reader"}, "claims": {"summarizer"},
    "evidence_spans": {"summarizer", "fact_checker", "writer"},
}


MAX_FOCUS_ITEMS = 4
MAX_FOCUS_LEN = 220
MAX_SOURCE_IDS = 12

# Canonical mapping from protocol `AgentResult.status` / DAG status strings to `TaskStatus` values.
# `blocked` (e.g. Scout rejection/clarification/download_failed) is an explicit terminal non-success
# outcome mapped to `SKIPPED`: it blocks `depends_on_success` while satisfying `depends_on_terminal`,
# distinguishing a finished blocked turn from an unknown/pending dependency.
TERMINAL_RESULT_STATUS_MAP: dict[str, str] = {
    "completed": "COMPLETED",
    "failed": "FAILED",
    "error": "FAILED",
    "skipped": "SKIPPED",
    "blocked": "SKIPPED",
    "insufficient": "SKIPPED",
    "cancelled": "CANCELLED",
}


def resolve_terminal_task_status(raw_status: Any) -> str | None:
    """Resolve a protocol result or task status string into a canonical terminal TaskStatus name, or None."""
    key = str(raw_status or "").strip().lower()
    if not key:
        return None
    return TERMINAL_RESULT_STATUS_MAP.get(key)


def _clean_focus(items: Iterable[Any] | None) -> tuple[str, ...]:
    cleaned: list[str] = []
    for item in items or ():
        if isinstance(item, str):
            text = " ".join(item.split())[:MAX_FOCUS_LEN]
            if text and text not in cleaned:
                cleaned.append(text)
        if len(cleaned) >= MAX_FOCUS_ITEMS:
            break
    return tuple(cleaned)


def _clean_ids(items: Iterable[Any] | None) -> tuple[str, ...]:
    cleaned: list[str] = []
    for item in items or ():
        val = str(item).strip()
        if val and val not in cleaned:
            cleaned.append(val)
        if len(cleaned) >= MAX_SOURCE_IDS:
            break
    return tuple(cleaned)


def _compact_metadata(raw: Mapping[str, Any] | None) -> dict[str, Any]:
    """Keep only JSON-safe scalar/short-list metadata in protocol payloads."""
    if not isinstance(raw, Mapping):
        return {}
    out: dict[str, Any] = {}
    for k, v in raw.items():
        key = str(k)
        if v is None or isinstance(v, (bool, int, float)):
            out[key] = v
        elif isinstance(v, str):
            out[key] = v[:240]
        elif isinstance(v, (list, tuple)):
            compact_list: list[Any] = []
            for elem in list(v)[:8]:
                if elem is None or isinstance(elem, (bool, int, float)):
                    compact_list.append(elem)
                elif isinstance(elem, str):
                    compact_list.append(elem[:160])
            out[key] = compact_list
    return out


@dataclass(frozen=True)
class AgentTask:
    """Typed work order dispatched by the Supervisor Hub to a specialist agent."""

    role: str
    objective: str
    sender: str = "supervisor"
    reason: str = "scheduled"
    focus: tuple[str, ...] = ()
    source_ids: tuple[str, ...] = ()
    budget_category: str | None = None
    round_index: int = 0
    task_id: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)
    parent_task_id: str | None = None
    correlation_id: str | None = None
    run_id: str | None = None
    dependencies: tuple[str, ...] = ()
    depends_on_success: tuple[str, ...] = ()
    depends_on_terminal: tuple[str, ...] = ()
    priority: int = 0
    deadline_seconds: float | None = None
    deadline_at: float | None = None
    status: str = "pending"

    def __post_init__(self):
        object.__setattr__(self, "role", str(self.role or "").strip())
        object.__setattr__(self, "objective", " ".join(str(self.objective or "").split())[:260])
        object.__setattr__(self, "sender", str(self.sender or "supervisor").strip())
        object.__setattr__(self, "reason", str(self.reason or "scheduled").strip())
        object.__setattr__(self, "focus", _clean_focus(self.focus))
        object.__setattr__(self, "source_ids", _clean_ids(self.source_ids))
        object.__setattr__(self, "round_index", max(0, int(self.round_index or 0)))
        object.__setattr__(self, "metadata", _compact_metadata(self.metadata))
        parent_tid = str(self.parent_task_id or "").strip() or None
        run_id_val = str(self.run_id or "").strip() or None
        object.__setattr__(self, "parent_task_id", parent_tid)
        object.__setattr__(self, "run_id", run_id_val)
        object.__setattr__(self, "dependencies", _clean_ids(self.dependencies))
        succ = _clean_ids(self.depends_on_success)
        term = _clean_ids(self.depends_on_terminal)
        object.__setattr__(self, "depends_on_success", succ)
        object.__setattr__(self, "depends_on_terminal", term)
        try:
            object.__setattr__(self, "priority", int(self.priority or 0))
        except (TypeError, ValueError):
            object.__setattr__(self, "priority", 0)
        if self.deadline_seconds is not None:
            try:
                dl = float(self.deadline_seconds)
                object.__setattr__(self, "deadline_seconds", dl if dl > 0 else None)
            except (TypeError, ValueError):
                object.__setattr__(self, "deadline_seconds", None)
        if self.deadline_at is not None:
            try:
                dla = float(self.deadline_at)
                object.__setattr__(self, "deadline_at", dla if dla > 0 else None)
            except (TypeError, ValueError):
                object.__setattr__(self, "deadline_at", None)
        object.__setattr__(self, "status", str(self.status or "pending").strip().lower() or "pending")
        if not self.task_id:
            basis = json.dumps(
                [
                    self.sender,
                    self.role,
                    self.reason,
                    self.round_index,
                    list(self.focus),
                    list(self.source_ids),
                    self.metadata.get("branch_index"),
                    self.metadata.get("target_pdf"),
                    self.metadata.get("target_query"),
                    parent_tid,
                ],
                ensure_ascii=False,
            )
            tid = f"task_{self.role}_{sha256(basis.encode('utf-8')).hexdigest()[:10]}"
            object.__setattr__(self, "task_id", tid)
        corr_id = str(self.correlation_id or "").strip() or self.task_id
        object.__setattr__(self, "correlation_id", corr_id)

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "task_id": self.task_id,
            "role": self.role,
            "objective": self.objective,
            "sender": self.sender,
            "reason": self.reason,
            "focus": list(self.focus),
            "source_ids": list(self.source_ids),
            "budget_category": self.budget_category,
            "round_index": self.round_index,
            "metadata": dict(self.metadata),
            "parent_task_id": self.parent_task_id,
            "correlation_id": self.correlation_id,
            "status": self.status,
            "priority": self.priority,
        }
        if self.run_id:
            payload["run_id"] = self.run_id
        if self.dependencies:
            payload["dependencies"] = list(self.dependencies)
        if self.depends_on_success:
            payload["depends_on_success"] = list(self.depends_on_success)
        if self.depends_on_terminal:
            payload["depends_on_terminal"] = list(self.depends_on_terminal)
        if self.deadline_seconds is not None:
            payload["deadline_seconds"] = self.deadline_seconds
        if self.deadline_at is not None:
            payload["deadline_at"] = self.deadline_at
        return payload

    def to_handoff_request(self) -> dict[str, Any] | None:
        """Convert a corrective task into the legacy handoff request dict consumed by `prepare_handoff_input`."""
        if not self.budget_category and self.reason in {"scheduled", "initial_plan", "normal_progression"}:
            return None
        payload: dict[str, Any] = {
            "action": "agent_handoff",
            "sender": self.sender,
            "recipient": self.role,
            "reason": self.reason,
            "focus": list(self.focus),
            "source_ids": list(self.source_ids),
            "task_id": self.task_id,
            "retry_count": self.round_index,
        }
        if self.parent_task_id:
            payload["parent_task_id"] = self.parent_task_id
        if self.correlation_id:
            payload["correlation_id"] = self.correlation_id
        if self.metadata.get("signature"):
            payload["signature"] = self.metadata["signature"]
        if self.metadata.get("decision_id"):
            payload["decision_id"] = self.metadata["decision_id"]
        if self.metadata.get("strategy_hint"):
            payload["strategy_hint"] = self.metadata["strategy_hint"]
        if self.metadata.get("missing_entities"):
            payload["missing_entities"] = list(self.metadata["missing_entities"])
        if self.metadata.get("decision_reason"):
            payload["decision_reason"] = self.metadata["decision_reason"]
        return payload

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "AgentTask":
        return cls(
            task_id=str(raw.get("task_id") or ""),
            role=str(raw.get("role") or ""),
            objective=str(raw.get("objective") or ""),
            sender=str(raw.get("sender") or "supervisor"),
            reason=str(raw.get("reason") or "scheduled"),
            focus=tuple(raw.get("focus") or ()),
            source_ids=tuple(raw.get("source_ids") or ()),
            budget_category=raw.get("budget_category"),
            round_index=int(raw.get("round_index") or 0),
            metadata=dict(raw.get("metadata") or {}),
            parent_task_id=raw.get("parent_task_id"),
            correlation_id=raw.get("correlation_id"),
            run_id=raw.get("run_id"),
            dependencies=tuple(raw.get("dependencies") or ()),
            depends_on_success=tuple(raw.get("depends_on_success") or ()),
            depends_on_terminal=tuple(raw.get("depends_on_terminal") or ()),
            priority=int(raw.get("priority") or 0),
            deadline_seconds=raw.get("deadline_seconds"),
            deadline_at=raw.get("deadline_at"),
            status=str(raw.get("status") or "pending"),
        )


@dataclass(frozen=True)
class AgentResult:
    """Compact structured outcome returned by a specialist agent to the Supervisor Hub."""

    role: str
    status: str
    decision: dict[str, Any]
    task_id: str | None = None
    summary: dict[str, Any] = field(default_factory=dict)
    tools_used: tuple[str, ...] = ()
    round_index: int = 0
    parent_task_id: str | None = None
    correlation_id: str | None = None
    run_id: str | None = None
    result_ref: str | None = None
    batch_id: str | None = None
    child_task_ids: tuple[str, ...] = ()
    commit_id: str | None = None

    def __post_init__(self):
        object.__setattr__(self, "role", str(self.role or "").strip())
        object.__setattr__(self, "status", str(self.status or "completed").strip())
        object.__setattr__(self, "summary", _compact_metadata(self.summary))
        object.__setattr__(self, "tools_used", tuple(str(t) for t in (self.tools_used or ())[:8] if str(t).strip()))
        object.__setattr__(self, "round_index", max(0, int(self.round_index or 0)))
        object.__setattr__(self, "parent_task_id", str(self.parent_task_id or "").strip() or None)
        corr = str(self.correlation_id or "").strip() or (str(self.task_id or "").strip() or None)
        object.__setattr__(self, "correlation_id", corr)
        object.__setattr__(self, "run_id", str(self.run_id or "").strip() or None)
        object.__setattr__(self, "result_ref", str(self.result_ref or "").strip() or None)
        object.__setattr__(self, "batch_id", str(self.batch_id or "").strip() or None)
        object.__setattr__(self, "child_task_ids", _clean_ids(self.child_task_ids))
        object.__setattr__(self, "commit_id", str(self.commit_id or "").strip() or None)

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "task_id": self.task_id,
            "role": self.role,
            "status": self.status,
            "summary": dict(self.summary),
            "decision": dict(self.decision),
            "tools_used": list(self.tools_used),
            "round_index": self.round_index,
            "parent_task_id": self.parent_task_id,
            "correlation_id": self.correlation_id,
        }
        if self.run_id:
            payload["run_id"] = self.run_id
        if self.result_ref:
            payload["result_ref"] = self.result_ref
        if self.batch_id:
            payload["batch_id"] = self.batch_id
        if self.child_task_ids:
            payload["child_task_ids"] = list(self.child_task_ids)
        if self.commit_id:
            payload["commit_id"] = self.commit_id
        return payload

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "AgentResult":
        return cls(
            task_id=raw.get("task_id"),
            role=str(raw.get("role") or ""),
            status=str(raw.get("status") or "completed"),
            summary=dict(raw.get("summary") or {}),
            decision=dict(raw.get("decision") or {}),
            tools_used=tuple(raw.get("tools_used") or ()),
            round_index=int(raw.get("round_index") or 0),
            parent_task_id=raw.get("parent_task_id"),
            correlation_id=raw.get("correlation_id"),
            run_id=raw.get("run_id"),
            result_ref=raw.get("result_ref"),
            batch_id=raw.get("batch_id"),
            child_task_ids=tuple(raw.get("child_task_ids") or ()),
            commit_id=raw.get("commit_id"),
        )


def _resolve_message_type(kind: str, action: str) -> str:
    k = str(kind or "").strip().lower()
    a = str(action or "").strip().lower()
    if k == "task_assigned":
        return "task_request"
    if k == "decision_approved":
        return "task_accepted"
    if k == "decision_rejected":
        return "task_rejected"
    if k in {"result_reported", "parallel_task_completed"}:
        return "task_completed"
    if k == "parallel_task_skipped":
        return "task_skipped"
    if k == "parallel_task_failed":
        return "task_failed"
    if k == "decision_proposed":
        if a in {"request_more_evidence", "request_unread_chunks", "discover_additional_literature"}:
            return "evidence_request"
        if a in {"request_verification", "revise_draft", "revise_rejected_claims"}:
            return "review_request"
        return "task_request"
    if k == "arbitration":
        return "review_response"
    return k or "task_event"


def make_agent_message(
    *,
    sender: str,
    recipient: str,
    kind: str,
    action: str,
    reason: str = "",
    task_id: str | None = None,
    parent_task_id: str | None = None,
    correlation_id: str | None = None,
    run_id: str | None = None,
    message_type: str | None = None,
    focus: Iterable[str] | None = None,
    summary: Mapping[str, Any] | None = None,
    round_index: int = 0,
) -> dict[str, Any]:
    """Create a compact, checkpoint-safe blackboard message for `state['agent_messages']`."""
    ts = round(time.time(), 3)
    cleaned_focus = list(_clean_focus(focus))
    resolved_corr = str(correlation_id or "").strip() or (str(task_id or "").strip() or None)
    resolved_parent = str(parent_task_id or "").strip() or None
    resolved_run_id = str(run_id or "").strip() or None
    resolved_type = str(message_type or "").strip() or _resolve_message_type(kind, action)
    basis = f"{sender}:{recipient}:{kind}:{action}:{task_id or ''}:{resolved_corr or ''}:{resolved_run_id or ''}:{round_index}:{ts}"
    payload: dict[str, Any] = {
        "message_id": f"msg_{sha256(basis.encode('utf-8')).hexdigest()[:10]}",
        "sender": str(sender),
        "recipient": str(recipient),
        "kind": str(kind),
        "message_type": resolved_type,
        "task_id": task_id,
        "parent_task_id": resolved_parent,
        "correlation_id": resolved_corr,
        "action": str(action),
        "reason": str(reason or "")[:200],
        "focus": cleaned_focus,
        "summary": _compact_metadata(summary),
        "round_index": max(0, int(round_index or 0)),
        "timestamp": ts,
    }
    if resolved_run_id:
        payload["run_id"] = resolved_run_id
    return payload


def compact_result_summary(
    role: str,
    state: Mapping[str, Any],
    update: Mapping[str, Any],
) -> dict[str, Any]:
    """Extract lightweight scalar telemetry for `AgentResult.summary` without storing raw chunk/PDF blobs."""
    merged_units = update.get("source_units") if "source_units" in update else state.get("source_units")
    merged_docs = update.get("retrieved_docs") if "retrieved_docs" in update else state.get("retrieved_docs")
    summary: dict[str, Any] = {}

    if role == "scout":
        pdf_paths = update.get("pdf_paths") or state.get("pdf_paths") or []
        summary["scout_decision"] = str(update.get("scout_decision") or ("retained" if pdf_paths else "none"))
        summary["pdf_count"] = len(pdf_paths)
        if update.get("answer_status"):
            summary["answer_status"] = str(update["answer_status"])
    elif role == "retrieval":
        summary["retrieved_count"] = len(merged_docs or [])
        summary["no_new_evidence"] = bool(update.get("no_new_evidence", state.get("no_new_evidence", False)))
        if update.get("retrieval_strategy"):
            summary["retrieval_strategy"] = str(update["retrieval_strategy"])
    elif role == "reader":
        summary["source_units_count"] = len(merged_units or [])
        summary["retrieved_count"] = len(merged_docs or [])
    elif role == "summarizer":
        summary["has_answer"] = bool(str(update.get("answer") or "").strip())
        summary["claims_count"] = len(update.get("claims") or [])
        summary["critic_action"] = str(update.get("critic_action") or "approve")
        if update.get("answer_status"):
            summary["answer_status"] = str(update["answer_status"])
    elif role == "fact_checker":
        summary["fact_check_label"] = str(update.get("fact_check_label") or "not_enough_info")
        summary["verified_count"] = len(update.get("verified_claims") or [])
        summary["rejected_count"] = len(update.get("rejected_claims") or [])
        summary["gaps_count"] = len(update.get("evidence_gaps") or [])
    elif role == "writer":
        report = str(update.get("final_report") or "")
        summary["report_length"] = len(report)
        summary["confidence"] = str(update.get("confidence") or state.get("confidence") or "")
        if update.get("answer_status"):
            summary["answer_status"] = str(update["answer_status"])
    elif role == "comparison_review":
        summary["answer_status"] = str(update.get("answer_status") or "")
        summary["report_length"] = len(str(update.get("final_report") or ""))

    return summary


def normalize_decision_dict(
    role: str,
    decision: AgentDecision | Mapping[str, Any] | None,
    *,
    round_index: int = 0,
    task_id: str | None = None,
) -> dict[str, Any]:
    """Ensure every specialist emits a valid, serialized `AgentDecision` dict (defaulting to `proceed`)."""
    if isinstance(decision, AgentDecision):
        data = decision.to_dict()
        if task_id and not data.get("task_id"):
            data["task_id"] = task_id
        return data
    if isinstance(decision, Mapping):
        coerced = AgentDecision(
            source_agent=str(decision.get("source_agent") or role),  # type: ignore[arg-type]
            action=decision.get("action") or decision.get("next_action") or "proceed",
            target_agent=decision.get("target_agent") or decision.get("recipient"),
            reason=str(decision.get("reason") or ""),
            evidence_refs=decision.get("evidence_refs") or decision.get("evidence_ids") or (),
            parameters=decision.get("parameters") if isinstance(decision.get("parameters"), Mapping) else {},
            suggested_queries=decision.get("suggested_queries"),
            focus=decision.get("focus"),
            round_index=int(decision.get("round_index") if decision.get("round_index") is not None else round_index),
            status=str(decision.get("status") or "completed"),
            decision_id=decision.get("decision_id"),
            task_id=decision.get("task_id") or task_id,
            signature=decision.get("signature"),
            task_proposal=decision.get("task_proposal") if isinstance(decision.get("task_proposal"), Mapping) else None,
        )
        return coerced.to_dict()
    default_dec = AgentDecision(
        source_agent=role,  # type: ignore[arg-type]
        action="proceed",
        reason="completed",
        round_index=round_index,
        status="completed",
        task_id=task_id,
    )
    return default_dec.to_dict()


# =============================================================================
# Phase 4A: Autonomous TaskProposal Protocol & Deterministic Validation
# =============================================================================

MAX_PROPOSED_SUBTASKS = 4
VALID_PLANNING_MODES: frozenset[str] = frozenset({"policy_driven", "llm_assisted"})
VALID_PROPOSAL_TARGET_ROLES: frozenset[str] = frozenset(
    {"scout", "retrieval", "reader", "summarizer", "fact_checker", "writer"}
)


def _canon_scope_token(raw: str | None) -> str:
    s = str(raw or "").strip()
    if not s:
        return ""
    if ("/" in s) or ("\\" in s) or s.lower().endswith(".pdf"):
        return os.path.normcase(os.path.normpath(os.path.abspath(s)))
    return s.lower()


def compute_deterministic_subtask_id(
    *,
    run_id: str | None,
    parent_task_id: str | None,
    proposal_id: str | None,
    target_role: str,
    objective: str,
    target_doc_id: str | None = None,
    target_query: str | None = None,
) -> str:
    """
    Computes a deterministic, resume-safe `subtask_id` from `(run_id, parent_task_id, proposal_id,
    normalized content)` rather than random UUIDs or list index order.
    """
    basis = json.dumps(
        [
            str(run_id or "").strip(),
            str(parent_task_id or "").strip(),
            str(proposal_id or "").strip(),
            str(target_role or "").strip().lower(),
            " ".join(str(objective or "").split()).strip().lower()[:220],
            _canon_scope_token(target_doc_id),
            " ".join(str(target_query or "").split()).strip().lower()[:220],
        ],
        ensure_ascii=False,
    )
    role_tag = str(target_role or "task").strip().lower() or "task"
    return f"sub_{role_tag}_{sha256(basis.encode('utf-8')).hexdigest()[:12]}"


@dataclass(frozen=True)
class ProposedSubTask:
    """Typed sub-task proposed by a specialist agent inside a `TaskProposal`."""

    objective: str
    target_role: str
    subtask_id: str = ""
    target_doc_id: str | None = None
    target_query: str | None = None
    priority: int = 0
    budget_cost: int = 1
    depends_on_success: tuple[str, ...] = ()
    depends_on_terminal: tuple[str, ...] = ()
    deadline_seconds: float | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        role = str(self.target_role or "").strip().lower()
        obj = " ".join(str(self.objective or "").split())[:260]
        doc_id = str(self.target_doc_id or "").strip() or None
        t_query = " ".join(str(self.target_query or "").split())[:240] or None
        object.__setattr__(self, "target_role", role)
        object.__setattr__(self, "objective", obj)
        object.__setattr__(self, "target_doc_id", doc_id)
        object.__setattr__(self, "target_query", t_query)
        try:
            object.__setattr__(self, "priority", int(self.priority or 0))
        except (TypeError, ValueError):
            object.__setattr__(self, "priority", 0)
        try:
            cost = int(self.budget_cost)
        except (TypeError, ValueError):
            cost = 1
        object.__setattr__(self, "budget_cost", max(1, cost))
        object.__setattr__(self, "depends_on_success", _clean_ids(self.depends_on_success))
        object.__setattr__(self, "depends_on_terminal", _clean_ids(self.depends_on_terminal))
        if self.deadline_seconds is not None:
            try:
                dl = float(self.deadline_seconds)
                object.__setattr__(self, "deadline_seconds", dl if dl > 0 else None)
            except (TypeError, ValueError):
                object.__setattr__(self, "deadline_seconds", None)
        object.__setattr__(self, "metadata", _compact_metadata(self.metadata))
        if not str(self.subtask_id or "").strip():
            auto_id = compute_deterministic_subtask_id(
                run_id=self.metadata.get("run_id"),
                parent_task_id=self.metadata.get("parent_task_id"),
                proposal_id=self.metadata.get("proposal_id"),
                target_role=role,
                objective=obj,
                target_doc_id=doc_id,
                target_query=t_query,
            )
            object.__setattr__(self, "subtask_id", auto_id)
        else:
            object.__setattr__(self, "subtask_id", str(self.subtask_id).strip())

    def content_fingerprint(self) -> str:
        basis = json.dumps(
            [
                self.target_role,
                self.objective.lower(),
                _canon_scope_token(self.target_doc_id),
                (self.target_query or "").lower(),
            ],
            ensure_ascii=False,
        )
        return sha256(basis.encode("utf-8")).hexdigest()[:16]

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "subtask_id": self.subtask_id,
            "objective": self.objective,
            "target_role": self.target_role,
            "priority": self.priority,
            "budget_cost": self.budget_cost,
            "depends_on_success": list(self.depends_on_success),
            "depends_on_terminal": list(self.depends_on_terminal),
            "metadata": dict(self.metadata),
        }
        if self.target_doc_id is not None:
            payload["target_doc_id"] = self.target_doc_id
        if self.target_query is not None:
            payload["target_query"] = self.target_query
        if self.deadline_seconds is not None:
            payload["deadline_seconds"] = self.deadline_seconds
        return payload

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any], *, run_id: str | None = None, parent_task_id: str | None = None, proposal_id: str | None = None) -> "ProposedSubTask":
        meta = dict(raw.get("metadata") or {})
        if run_id and "run_id" not in meta:
            meta["run_id"] = run_id
        if parent_task_id and "parent_task_id" not in meta:
            meta["parent_task_id"] = parent_task_id
        if proposal_id and "proposal_id" not in meta:
            meta["proposal_id"] = proposal_id
        return cls(
            subtask_id=str(raw.get("subtask_id") or ""),
            objective=str(raw.get("objective") or ""),
            target_role=str(raw.get("target_role") or ""),
            target_doc_id=raw.get("target_doc_id"),
            target_query=raw.get("target_query"),
            priority=int(raw.get("priority") or 0),
            budget_cost=int(raw.get("budget_cost") or 1),
            depends_on_success=tuple(raw.get("depends_on_success") or ()),
            depends_on_terminal=tuple(raw.get("depends_on_terminal") or ()),
            deadline_seconds=raw.get("deadline_seconds"),
            metadata=meta,
        )

    def to_agent_task(
        self,
        *,
        sender: str,
        reason: str,
        round_index: int = 0,
        parent_task_id: str | None = None,
        correlation_id: str | None = None,
        run_id: str | None = None,
        proposal_id: str | None = None,
        budget_category: str | None = None,
        now_epoch: float | None = None,
    ) -> AgentTask:
        meta = dict(self.metadata)
        if proposal_id:
            meta["proposal_id"] = proposal_id
        if self.target_doc_id:
            meta["target_pdf"] = self.target_doc_id
            meta["target_doc_id"] = self.target_doc_id
        if self.target_query:
            meta["target_query"] = self.target_query
        meta["budget_cost"] = self.budget_cost
        deadline_at = None
        if self.deadline_seconds is not None and self.deadline_seconds > 0:
            base_now = time.time() if now_epoch is None else float(now_epoch)
            deadline_at = round(base_now + float(self.deadline_seconds), 3)
        focus_items = [self.target_query] if self.target_query else []
        all_deps = tuple(dict.fromkeys([*self.depends_on_success, *self.depends_on_terminal]))
        return AgentTask(
            task_id=self.subtask_id,
            role=self.target_role,
            objective=self.objective,
            sender=sender,
            reason=reason,
            focus=tuple(focus_items),
            budget_category=budget_category,
            round_index=round_index,
            metadata=meta,
            parent_task_id=parent_task_id,
            correlation_id=correlation_id or proposal_id or self.subtask_id,
            run_id=run_id,
            dependencies=all_deps,
            depends_on_success=self.depends_on_success,
            depends_on_terminal=self.depends_on_terminal,
            priority=self.priority,
            deadline_seconds=self.deadline_seconds,
            deadline_at=deadline_at,
            status="pending",
        )


@dataclass(frozen=True)
class TaskProposal:
    """Structured multi-subtask proposal emitted by a specialist agent for Supervisor Gatekeeper approval."""

    agent: str
    objective: str
    proposed_tasks: tuple[ProposedSubTask, ...] = ()
    expected_output: str = ""
    confidence: float = 0.7
    budget_required: int = 0
    reason: str = ""
    planning_mode: Literal["policy_driven", "llm_assisted"] = "policy_driven"
    proposal_id: str = ""
    run_id: str | None = None
    parent_task_id: str | None = None
    round_index: int = 0

    def __post_init__(self):
        agent_clean = str(self.agent or "").strip().lower()
        obj_clean = " ".join(str(self.objective or "").split())[:260]
        reason_clean = " ".join(str(self.reason or "").split())[:220]
        exp_clean = " ".join(str(self.expected_output or "").split())[:220]
        run_id_clean = str(self.run_id or "").strip() or None
        parent_clean = str(self.parent_task_id or "").strip() or None
        mode_clean = str(self.planning_mode or "policy_driven").strip().lower()
        if mode_clean not in VALID_PLANNING_MODES:
            mode_clean = "policy_driven"
        try:
            conf = max(0.0, min(1.0, float(self.confidence)))
        except (TypeError, ValueError):
            conf = 0.5
        object.__setattr__(self, "agent", agent_clean)
        object.__setattr__(self, "objective", obj_clean)
        object.__setattr__(self, "reason", reason_clean)
        object.__setattr__(self, "expected_output", exp_clean)
        object.__setattr__(self, "run_id", run_id_clean)
        object.__setattr__(self, "parent_task_id", parent_clean)
        object.__setattr__(self, "planning_mode", mode_clean)
        object.__setattr__(self, "confidence", conf)
        object.__setattr__(self, "round_index", max(0, int(self.round_index or 0)))

        pid = str(self.proposal_id or "").strip()
        if not pid:
            p_basis = json.dumps(
                [run_id_clean or "", parent_clean or "", agent_clean, obj_clean.lower(), reason_clean.lower(), self.round_index],
                ensure_ascii=False,
            )
            pid = f"prop_{agent_clean}_{sha256(p_basis.encode('utf-8')).hexdigest()[:10]}"
        object.__setattr__(self, "proposal_id", pid)

        normalized_tasks: list[ProposedSubTask] = []
        for item in self.proposed_tasks or ():
            if isinstance(item, ProposedSubTask):
                # Recompute deterministic ID scoped to run_id/parent_task_id/proposal_id if item has default metadata
                if not item.subtask_id:
                    st = ProposedSubTask.from_dict(
                        item.to_dict(),
                        run_id=run_id_clean,
                        parent_task_id=parent_clean,
                        proposal_id=pid,
                    )
                    normalized_tasks.append(st)
                else:
                    normalized_tasks.append(item)
            elif isinstance(item, Mapping):
                normalized_tasks.append(
                    ProposedSubTask.from_dict(
                        item,
                        run_id=run_id_clean,
                        parent_task_id=parent_clean,
                        proposal_id=pid,
                    )
                )
        object.__setattr__(self, "proposed_tasks", tuple(normalized_tasks))
        calc_budget = sum(t.budget_cost for t in normalized_tasks)
        req_budget = int(self.budget_required or 0)
        object.__setattr__(self, "budget_required", max(req_budget, calc_budget))

    def to_dict(self) -> dict[str, Any]:
        return {
            "proposal_id": self.proposal_id,
            "agent": self.agent,
            "objective": self.objective,
            "proposed_tasks": [t.to_dict() for t in self.proposed_tasks],
            "expected_output": self.expected_output,
            "confidence": self.confidence,
            "budget_required": self.budget_required,
            "reason": self.reason,
            "planning_mode": self.planning_mode,
            "run_id": self.run_id,
            "parent_task_id": self.parent_task_id,
            "round_index": self.round_index,
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "TaskProposal":
        return cls(
            proposal_id=str(raw.get("proposal_id") or ""),
            agent=str(raw.get("agent") or ""),
            objective=str(raw.get("objective") or ""),
            proposed_tasks=tuple(raw.get("proposed_tasks") or ()),  # type: ignore[arg-type]
            expected_output=str(raw.get("expected_output") or ""),
            confidence=float(raw.get("confidence") if raw.get("confidence") is not None else 0.7),
            budget_required=int(raw.get("budget_required") or 0),
            reason=str(raw.get("reason") or ""),
            planning_mode=str(raw.get("planning_mode") or "policy_driven"),  # type: ignore[arg-type]
            run_id=raw.get("run_id"),
            parent_task_id=raw.get("parent_task_id"),
            round_index=int(raw.get("round_index") or 0),
        )


@dataclass
class TaskProposalValidationResult:
    """Supervisor Gatekeeper verdict on a specialist `TaskProposal`."""

    proposal_id: str
    decision: Literal["approved", "partially_approved", "rejected"]
    approved_tasks: list[ProposedSubTask] = field(default_factory=list)
    rejected_tasks: list[dict[str, Any]] = field(default_factory=list)
    reasons: list[str] = field(default_factory=list)
    budget_consumed: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "proposal_id": self.proposal_id,
            "decision": self.decision,
            "approved_tasks": [t.to_dict() for t in self.approved_tasks],
            "rejected_tasks": list(self.rejected_tasks),
            "reasons": list(self.reasons),
            "budget_consumed": self.budget_consumed,
        }


FORBIDDEN_EXTRA_STATE_KEYS: frozenset[str] = frozenset({
    "committed_task_commits",
    "agent_messages",
    "reasoning_trace",
    "task_proposals",
    "last_result",
    "final_report",
    "written_report_data",
    "thinking_trace",
    "handoff_budgets",
    "handoff_budget_limits",
    "token_usage",
    "hub_token_budget",
    "disabled_agent_handoffs",
    "planner_llm_fn",
    "specialist_planner_fn",
})

ALLOWED_EXTRA_STATE_KEYS_BY_ROLE: dict[str, frozenset[str]] = {
    "scout": frozenset({"sub_queries", "evidence_gaps"}),
    "retrieval": frozenset({"retrieved_docs", "chat_history", "enable_reader_handoff", "custom_hint"}),
    "reader": frozenset({"evidence_gaps", "seen_chunks", "top_k"}),
    "summarizer": frozenset({"retrieved_docs", "rejected_claims", "evidence_gaps", "chat_history"}),
    "fact_checker": frozenset({"retrieved_docs", "sub_queries", "document_schema"}),
    "writer": frozenset({"sub_queries", "evidence_gaps", "unverified_claims"}),
}


def validate_task_proposal(
    proposal: TaskProposal | Mapping[str, Any],
    *,
    allowed_roles: Iterable[str] | None = None,
    document_scope_ids: Iterable[str] | None = None,
    existing_task_ids: Iterable[str] | None = None,
    existing_fingerprints: Iterable[str] | None = None,
    remaining_budget: int = 6,
    max_tasks_per_proposal: int = MAX_PROPOSED_SUBTASKS,
) -> TaskProposalValidationResult:
    """
    Deterministic Supervisor Gatekeeper validator for `TaskProposal`.
    Enforces:
      - Schema & objective validity + max subtask cap
      - Role permission matrix (`ALLOWED_HANDOFF_TARGETS` / explicit `allowed_roles`)
      - Document scope isolation (`target_doc_id` MUST belong to `document_scope_ids` when scoped)
      - Duplicate subtask rejection (by `subtask_id` and normalized content fingerprint)
      - Cycle & self-dependency rejection via `graphlib.TopologicalSorter`
      - Priority-ordered budget approval (`approved` | `partially_approved` | `rejected`)
      - Downstream cascade rejection if a `depends_on_success` parent was rejected
    """
    prop = proposal if isinstance(proposal, TaskProposal) else TaskProposal.from_dict(proposal)
    reasons: list[str] = []
    rejected_tasks: list[dict[str, Any]] = []

    if not prop.proposed_tasks:
        return TaskProposalValidationResult(
            proposal_id=prop.proposal_id,
            decision="rejected",
            reasons=["empty_proposed_tasks"],
        )

    if allowed_roles is not None:
        permitted_roles = {str(r).strip().lower() for r in allowed_roles if str(r).strip()}
    else:
        permitted_roles = set(ALLOWED_HANDOFF_TARGETS.get(prop.agent, set()))

    scope_tokens = {_canon_scope_token(s) for s in (document_scope_ids or ()) if str(s or "").strip()}
    existing_ids = {str(tid).strip() for tid in (existing_task_ids or ()) if str(tid or "").strip()}
    seen_fps = {str(fp).strip() for fp in (existing_fingerprints or ()) if str(fp or "").strip()}
    seen_batch_ids: set[str] = set()

    # Step 1: Per-subtask structural, permission, scope, and deduplication checks
    candidates: list[tuple[int, ProposedSubTask]] = []
    for idx, st in enumerate(prop.proposed_tasks):
        err = ""
        if idx >= max_tasks_per_proposal:
            err = f"proposal_task_limit_exceeded:{max_tasks_per_proposal}"
        elif not st.objective:
            err = "empty_objective"
        elif st.target_role not in VALID_PROPOSAL_TARGET_ROLES:
            err = f"invalid_target_role:{st.target_role}"
        elif st.target_role not in permitted_roles:
            err = f"unauthorized_target_role:{prop.agent}->{st.target_role}"
        elif st.target_doc_id and scope_tokens and _canon_scope_token(st.target_doc_id) not in scope_tokens:
            err = f"target_doc_out_of_scope:{st.target_doc_id}"
        elif st.subtask_id in existing_ids or st.subtask_id in seen_batch_ids:
            err = f"duplicate_subtask_id:{st.subtask_id}"
        elif st.content_fingerprint() in seen_fps:
            err = f"duplicate_subtask_content:{st.subtask_id}"
        elif st.subtask_id in st.depends_on_success or st.subtask_id in st.depends_on_terminal:
            err = f"self_dependency:{st.subtask_id}"
        else:
            raw_extra = (st.metadata or {}).get("extra_state_keys")
            if raw_extra is not None:
                if not isinstance(raw_extra, (list, tuple, set, frozenset)):
                    err = f"invalid_extra_state_keys_type:{st.subtask_id}"
                else:
                    req_keys = {str(k).strip() for k in raw_extra if str(k).strip()}
                    role_extra_allow = ALLOWED_EXTRA_STATE_KEYS_BY_ROLE.get(st.target_role, frozenset())
                    forbidden_hits = sorted(req_keys & FORBIDDEN_EXTRA_STATE_KEYS)
                    disallowed_hits = sorted((req_keys - role_extra_allow) - FORBIDDEN_EXTRA_STATE_KEYS)
                    if forbidden_hits:
                        err = f"forbidden_extra_state_keys:{','.join(forbidden_hits)}"
                    elif disallowed_hits:
                        err = f"unauthorized_extra_state_keys:{st.target_role}:{','.join(disallowed_hits)}"

        if err:
            rejected_tasks.append({"subtask_id": st.subtask_id, "reason": err})
            reasons.append(err)
            continue
        seen_batch_ids.add(st.subtask_id)
        seen_fps.add(st.content_fingerprint())
        candidates.append((idx, st))

    # Step 2: Cycle detection across remaining candidate subtasks using TopologicalSorter
    cand_ids = {st.subtask_id for _, st in candidates}
    sorter: TopologicalSorter[str] = TopologicalSorter()
    for _, st in candidates:
        intra_deps = [d for d in (*st.depends_on_success, *st.depends_on_terminal) if d in cand_ids]
        sorter.add(st.subtask_id, *intra_deps)
    try:
        list(sorter.static_order())
    except CycleError as exc:
        cycle_nodes = set(exc.args[1]) if len(exc.args) > 1 and isinstance(exc.args[1], (list, tuple, set)) else cand_ids
        filtered_cands: list[tuple[int, ProposedSubTask]] = []
        for idx, st in candidates:
            if st.subtask_id in cycle_nodes:
                err = f"dependency_cycle:{st.subtask_id}"
                rejected_tasks.append({"subtask_id": st.subtask_id, "reason": err})
                reasons.append(err)
            else:
                filtered_cands.append((idx, st))
        candidates = filtered_cands

    # Step 3: Priority-ordered budget approval (with dependency-cascade rejection)
    rejected_id_set = {r["subtask_id"] for r in rejected_tasks}
    # Sort by priority desc, preserving original order for equal priorities; ensure upstream intra-deps evaluated before dependents
    cand_map = {st.subtask_id: (idx, st) for idx, st in candidates}
    topo_order: list[str] = []
    if cand_map:
        ts: TopologicalSorter[str] = TopologicalSorter()
        for sid, (_, st) in cand_map.items():
            intra = [d for d in (*st.depends_on_success, *st.depends_on_terminal) if d in cand_map]
            ts.add(sid, *intra)
        ts.prepare()
        while ts.is_active():
            ready = sorted(ts.get_ready(), key=lambda s: (-cand_map[s][1].priority, cand_map[s][0]))
            for sid in ready:
                topo_order.append(sid)
                ts.done(sid)

    approved: list[ProposedSubTask] = []
    approved_ids: set[str] = set()
    budget_used = 0
    budget_cap = max(0, int(remaining_budget))

    for sid in topo_order:
        _, st = cand_map[sid]
        blocked_parent = next((d for d in st.depends_on_success if d in rejected_id_set), None)
        if blocked_parent is not None:
            err = f"dependency_rejected:{blocked_parent}"
            rejected_tasks.append({"subtask_id": st.subtask_id, "reason": err})
            rejected_id_set.add(st.subtask_id)
            reasons.append(err)
            continue
        if budget_used + st.budget_cost > budget_cap:
            err = f"budget_exceeded:need_{st.budget_cost}_remaining_{budget_cap - budget_used}"
            rejected_tasks.append({"subtask_id": st.subtask_id, "reason": err})
            rejected_id_set.add(st.subtask_id)
            reasons.append(err)
            continue
        approved.append(st)
        approved_ids.add(st.subtask_id)
        budget_used += st.budget_cost

    if not approved:
        verdict: Literal["approved", "partially_approved", "rejected"] = "rejected"
    elif rejected_tasks:
        verdict = "partially_approved"
    else:
        verdict = "approved"

    return TaskProposalValidationResult(
        proposal_id=prop.proposal_id,
        decision=verdict,
        approved_tasks=approved,
        rejected_tasks=rejected_tasks,
        reasons=reasons,
        budget_consumed=budget_used,
    )
