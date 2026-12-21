"""
Phase 4B: AgentTaskAdapter & AgentTaskExecutor with Atomic Commit and Idempotent Resume.

Bridges protocol-level `AgentTask` / `ProposedSubTask` work orders cleanly onto the validated
`ResearchTask` / `TaskScheduler` runtime without breaking existing scheduler contracts:
  1. `AgentTaskAdapter`: maps `task_id -> id`, `depends_on_success`, `depends_on_terminal`,
     `status -> TaskStatus`, priority ordering, remaining `deadline_at -> timeout_seconds`,
     and reconciles scheduler task state against committed `committed_task_commits` on resume.
  2. `AgentTaskExecutor`: dispatches specialist runners by role via `TaskScheduler`, validates
     outputs, computes a deterministic `commit_id`, and commits atomically to state/evidence_store
     so interrupted runs resume idempotently with zero duplicate tasks or re-executed commits.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
import hashlib
from hashlib import sha256
import json
import os
import threading
import time
from typing import Any

from copy import deepcopy

from core.checkpoint_provenance import task_fingerprint
from core.document_identity import canonical_path, physical_page, resolve_document, resolve_item_page, valid_bbox
from core.pdf_targets import compact_target_quote, pdf_target_fields, resolve_target_source
from core.agent_protocol import (
    AgentResult,
    AgentTask,
    CONTROLLED_RESULT_KEYS,
    RESULT_WRITERS,
    ROLE_REQUIRED_RESULTS,
    ROLE_RESULT_LISTS,
    compact_result_summary,
    make_agent_message,
    normalize_decision_dict,
    resolve_terminal_task_status,
)
from core.comparison_plan import run_coro_sync
from core.evidence_store import EvidenceStore
from core.motion_events import (
    build_claim_verifications,
    build_motion_event,
    emit_motion_event,
    utc_iso_now,
)
from core.research_dag import merge_parallel_branch_results
from core.research_tasks import ResearchTask, TaskStatus
from core.task_scheduler import (
    GLOBAL_PROCESS_CONCURRENCY_LIMITER,
    MAX_PER_RUN_CONCURRENT_TASKS,
    TaskCancelledError,
    TaskOutcome,
    TaskPolicy,
    TaskScheduler,
    get_default_concurrency_limiter,
    raise_if_task_cancelled,
    run_in_thread_cancellable,
)


class TaskExecutionValidationError(ValueError):
    """Raised when a specialist runner returns an invalid payload before atomic commit."""


class InsufficientTaskOutputError(ValueError):
    """
    Raised when a specialist runner produces an empty/insufficient result (e.g., retrieval returned
    zero evidence chunks and is not a scanned-PDF OCR fallback) so TaskScheduler records FAILED
    instead of COMPLETED and blocks `depends_on_success` downstream tasks from running on empty data.
    Inherits from ValueError so transient-error retry policies do not waste retries.
    """

    def __init__(
        self,
        message: str,
        *,
        task_id: str,
        role: str,
        reason: str = "no_retrieval_matches",
        validated_output: Mapping[str, Any] | None = None,
        agent_result: AgentResult | None = None,
    ):
        super().__init__(message)
        self.task_id = task_id
        self.role = role
        self.reason = reason
        self.validated_output = dict(validated_output or {})
        self.agent_result = agent_result


class InvalidTaskDependencyError(ValueError):
    """Raised/recorded when a scheduled AgentTask declares an invalid dependency (e.g. self-dependency)."""


def compute_commit_id(
    *,
    run_id: str | None,
    task_id: str,
    role: str,
    round_index: int = 0,
    output_summary: Mapping[str, Any] | None = None,
) -> str:
    """Computes a stable deterministic commit_id for idempotent checkpoint reconciliation."""
    basis = json.dumps(
        [
            str(run_id or "").strip(),
            str(task_id or "").strip(),
            str(role or "").strip().lower(),
            int(round_index or 0),
            dict(sorted((str(k), str(v)) for k, v in (output_summary or {}).items())),
        ],
        ensure_ascii=False,
    )
    return f"cmt_{sha256(basis.encode('utf-8')).hexdigest()[:14]}"


def _to_task_status(raw_status: str | None) -> TaskStatus:
    resolved = resolve_terminal_task_status(raw_status)
    if resolved is not None:
        return TaskStatus(resolved)
    key = str(raw_status or "pending").strip().upper()
    if key in {s.value for s in TaskStatus}:
        return TaskStatus(key)
    return TaskStatus.PENDING


@dataclass
class AdaptedTaskBatch:
    """Result of adapting protocol `AgentTask`s into `TaskScheduler`-ready `ResearchTask`s."""

    research_tasks: list[ResearchTask] = field(default_factory=list)
    policies: dict[str, TaskPolicy] = field(default_factory=dict)
    task_by_id: dict[str, AgentTask] = field(default_factory=dict)
    ordered_tasks: list[AgentTask] = field(default_factory=list)
    skipped_committed_ids: list[str] = field(default_factory=list)
    expired_deadline_ids: list[str] = field(default_factory=list)
    invalid_dependency_errors: dict[str, str] = field(default_factory=dict)
    invalid_dependency_exceptions: dict[str, Exception] = field(default_factory=dict)
    external_sentinels: dict[str, ResearchTask] = field(default_factory=dict)


class AgentTaskAdapter:
    """
    Translates protocol `AgentTask` objects to `ResearchTask` + `TaskPolicy` for `TaskScheduler`
    while reconciling committed vs uncommitted work and recomputing remaining deadlines on resume.
    """

    @staticmethod
    def to_research_tasks(
        agent_tasks: Iterable[AgentTask | Mapping[str, Any]],
        *,
        committed_commits: Mapping[str, Mapping[str, Any]] | None = None,
        external_task_statuses: Mapping[str, TaskStatus | str] | None = None,
        now_epoch: float | None = None,
        default_timeout_seconds: float = 75.0,
        state: Mapping[str, Any] | None = None,
    ) -> AdaptedTaskBatch:
        raw_list = [
            t if isinstance(t, AgentTask) else AgentTask.from_dict(t)
            for t in (agent_tasks or ())
        ]
        # Stable priority sort: higher priority enters TaskScheduler ready queue first.
        ordered = [
            t
            for _, t in sorted(
                enumerate(raw_list),
                key=lambda pair: (-int(pair[1].priority or 0), pair[0]),
            )
        ]

        committed_map = dict(committed_commits or {})
        invalid = {t.task_id for t in ordered
                   if t.task_id not in committed_map
                   or committed_map[t.task_id].get("input_fingerprint") != task_fingerprint(t, state or {})
                   or not committed_map[t.task_id].get("commit_id")
                   or committed_map[t.task_id].get("status", "COMPLETED") != "COMPLETED"}
        while True:
            affected = {t.task_id for t in ordered if t.task_id not in invalid and
                        invalid.intersection(t.dependencies + t.depends_on_success + t.depends_on_terminal)}
            if not affected:
                break
            invalid.update(affected)
        for tid in invalid:
            committed_map.pop(tid, None)
        ext_status_map: dict[str, TaskStatus] = {}
        for tid, st in (external_task_statuses or {}).items():
            ext_status_map[str(tid)] = st if isinstance(st, TaskStatus) else _to_task_status(str(st))
        for tid, rec in committed_map.items():
            if isinstance(rec, Mapping) and str(rec.get("status") or "COMPLETED").upper() == "COMPLETED":
                ext_status_map[str(tid)] = TaskStatus.COMPLETED

        batch_ids = {t.task_id for t in ordered}
        now_ts = time.time() if now_epoch is None else float(now_epoch)

        batch = AdaptedTaskBatch(ordered_tasks=ordered)
        for t in ordered:
            batch.task_by_id[t.task_id] = t
            meta = t.metadata or {}
            try:
                max_retries = max(0, int(meta.get("max_retries") or 0))
            except (TypeError, ValueError):
                max_retries = 0
            try:
                retry_delay = max(0.0, float(meta.get("retry_delay_seconds") or 0.0))
            except (TypeError, ValueError):
                retry_delay = 0.0

            # 1. Reconcile task status with atomic commits (idempotent resume invariant)
            is_committed = (
                t.task_id in committed_map
                and isinstance(committed_map[t.task_id], Mapping)
                and bool(committed_map[t.task_id].get("commit_id"))
            )
            if is_committed:
                reconciled_status = TaskStatus.COMPLETED
                batch.skipped_committed_ids.append(t.task_id)
            else:
                raw_st = _to_task_status(t.status)
                # In-flight (`RUNNING`) or uncommitted `COMPLETED` tasks from a crashed process
                # MUST revert to `PENDING` so they re-execute cleanly without silent data loss.
                if raw_st in {TaskStatus.RUNNING, TaskStatus.COMPLETED}:
                    reconciled_status = TaskStatus.PENDING
                else:
                    reconciled_status = raw_st

            # 2. Recompute remaining timeout from wall-clock `deadline_at` on resume
            timeout_s: float | None = None
            if t.deadline_at is not None and reconciled_status == TaskStatus.PENDING:
                remaining = float(t.deadline_at) - now_ts
                if remaining <= 0.0:
                    reconciled_status = TaskStatus.CANCELLED
                    batch.expired_deadline_ids.append(t.task_id)
                else:
                    timeout_s = remaining
            elif t.deadline_seconds is not None and float(t.deadline_seconds) > 0:
                timeout_s = float(t.deadline_seconds)
            else:
                timeout_s = default_timeout_seconds

            batch.policies[t.task_id] = TaskPolicy(
                timeout_seconds=timeout_s,
                max_retries=max_retries,
                retry_delay_seconds=retry_delay,
            )

            # 3. Map explicit depends_on_success / depends_on_terminal + legacy `dependencies`
            dep_mode = str(meta.get("dependency_mode") or "success").strip().lower()
            raw_succ = list(t.depends_on_success)
            raw_term = list(t.depends_on_terminal)
            if not raw_succ and not raw_term and t.dependencies:
                if dep_mode == "terminal":
                    raw_term = list(t.dependencies)
                else:
                    raw_succ = list(t.dependencies)

            if t.task_id in raw_succ or t.task_id in raw_term:
                msg = f"Task {t.task_id!r} cannot depend on itself."
                batch.invalid_dependency_errors[t.task_id] = msg
                batch.invalid_dependency_exceptions[t.task_id] = InvalidTaskDependencyError(msg)
                batch.research_tasks.append(ResearchTask(id=t.task_id, status=TaskStatus.FAILED))
                continue

            succ_deps: list[str] = []
            term_deps: list[str] = []
            for dep in raw_succ:
                if dep not in batch_ids:
                    ext_st = ext_status_map.get(dep)
                    resolved_ext = ext_st if (ext_st is not None and ext_st.is_terminal) else TaskStatus.FAILED
                    batch.external_sentinels.setdefault(dep, ResearchTask(id=dep, status=resolved_ext))
                succ_deps.append(dep)
            for dep in raw_term:
                if dep not in batch_ids:
                    ext_st = ext_status_map.get(dep)
                    if ext_st is not None and ext_st.is_terminal:
                        batch.external_sentinels.setdefault(dep, ResearchTask(id=dep, status=ext_st))
                        term_deps.append(dep)
                    else:
                        batch.external_sentinels.setdefault(dep, ResearchTask(id=dep, status=TaskStatus.FAILED))
                        succ_deps.append(dep)
                else:
                    term_deps.append(dep)

            # ResearchPlan requires started/completed tasks to have READY dependencies; if a committed
            # task's upstream dependencies are somehow missing/non-terminal in a partial slice, keep
            # external sentinels as COMPLETED so ResearchPlan validates cleanly.
            if reconciled_status == TaskStatus.COMPLETED:
                for dep in (*succ_deps, *term_deps):
                    if dep in batch.external_sentinels and batch.external_sentinels[dep].status != TaskStatus.COMPLETED:
                        batch.external_sentinels[dep] = ResearchTask(id=dep, status=TaskStatus.COMPLETED)

            batch.research_tasks.append(
                ResearchTask(
                    id=t.task_id,
                    depends_on_success=tuple(dict.fromkeys(succ_deps)),
                    depends_on_terminal=tuple(dict.fromkeys(term_deps)),
                    status=reconciled_status,
                )
            )

        return batch


@dataclass
class AgentExecutionBatchResult:
    """Consolidated result of executing a batch of `AgentTask`s via `AgentTaskExecutor`."""

    outcomes: dict[str, TaskOutcome] = field(default_factory=dict)
    agent_results: dict[str, AgentResult] = field(default_factory=dict)
    committed_commits: dict[str, dict[str, Any]] = field(default_factory=dict)
    merged_state_update: dict[str, Any] = field(default_factory=dict)
    ordered_tasks: list[AgentTask] = field(default_factory=list)
    executed_task_ids: list[str] = field(default_factory=list)
    executed_roles: list[str] = field(default_factory=list)
    skipped_committed_ids: list[str] = field(default_factory=list)
    expired_deadline_ids: list[str] = field(default_factory=list)
    failed_task_ids: list[str] = field(default_factory=list)
    terminal_role: str | None = None
    terminal_task_id: str | None = None
    terminal_output: dict[str, Any] = field(default_factory=dict)
    scoped_context_stats: dict[str, Any] = field(default_factory=dict)
    lifecycle_events: list[dict[str, Any]] = field(default_factory=list)


# =====================================================================
# Phase 4a: Role-Scoped Task Context Isolation
# =====================================================================

# Heavyweight orchestration/audit/output ledgers that MUST NEVER leak into specialist task inputs.
ORCHESTRATION_STRIP_KEYS: frozenset[str] = frozenset({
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
})

# Lightweight identity, query, language, and control scalars safe for every specialist role.
COMMON_TASK_STATE_KEYS: frozenset[str] = frozenset({
    "run_id",
    "source_run_id",
    "owner_id",
    "workspace_id",
    "session_id",
    "query",
    "question",
    "resolved_query",
    "query_with_context",
    "query_language",
    "answer_language",
    "source_language",
    "intent",
    "complexity",
    "required_entities",
    "inherited_entities",
    "is_numeric_query",
    "is_comparative_query",
    "retry_count",
    "dag_round_index",
    "max_reflection_loops",
    "supervisor_mode",
    "publication_policy",
    "processing_status",
    "retrieval_scope",
})

# Explicit minimal per-role working-set allowlists (audited across all 6 modes + core helpers).
ROLE_SCOPED_STATE_KEYS: dict[str, frozenset[str]] = {
    "scout": frozenset({
        "pdf_path",
        "pdf_paths",
        "document_scope",
        "allow_scout_handoff",
        "perspectives",
    }),
    "retrieval": frozenset({
        "pdf_path",
        "pdf_paths",
        "sub_queries",
        "seen_chunks",
        "evidence_gaps",
        "top_k",
        "alpha",
        "retrieval_strategy",
        "document_scope",
        "document_schema",
        "enable_retrieval_strategy_switch",
        "no_new_evidence",
        "perspectives",
    }),
    "reader": frozenset({
        "pdf_path",
        "pdf_paths",
        "sub_queries",
        "retrieved_docs",
        "source_units",
        "document_scope",
        "document_schema",
        "enable_reader_handoff",
        "no_new_evidence",
    }),
    "summarizer": frozenset({
        "pdf_path",
        "pdf_paths",
        "sub_queries",
        "source_units",
        "document_schema",
        "critic_feedback",
        "chat_history",
        "perspectives",
    }),
    "fact_checker": frozenset({
        "pdf_path",
        "pdf_paths",
        "source_units",
        "retrieved_docs",
        "seen_chunks",
        "answer",
        "answer_status",
        "claims",
        "evidence_spans",
        "critic_action",
        "critic_feedback",
        "generator_model_family",
        "document_schema",
        "factcheck_calls",
        "budget_exhausted",
        "verification_incomplete",
    }),
    "writer": frozenset({
        "pdf_path",
        "pdf_paths",
        "source_units",
        "retrieved_docs",
        "answer",
        "short_answer",
        "answer_status",
        "claims",
        "evidence_spans",
        "verified_claims",
        "rejected_claims",
        "unverified_claims",
        "evidence_gaps",
        "fact_check_label",
        "verification_status",
        "verification_summary",
        "verification_error",
        "verification_incomplete",
        "budget_exhausted",
        "research_completed",
        "critic_action",
        "confidence",
        "statistical_audit",
        "code_verification",
        "generator_model_family",
        "verifier_model_family",
        "document_schema",
    }),
}

# Heavy nested sub-keys inside `document_schema` stripped per role so serialized ledgers don't bloat tasks.
ROLE_STRIPPED_SCHEMA_KEYS: dict[str, frozenset[str]] = {
    "retrieval": frozenset({"evidence_store", "verification_result", "publication_gate", "research_dag"}),
    "reader": frozenset({"evidence_store", "verification_result", "publication_gate", "research_dag"}),
    "summarizer": frozenset({"evidence_store", "verification_result", "publication_gate", "research_dag"}),
    "fact_checker": frozenset({"evidence_store", "publication_gate", "research_dag"}),
    "writer": frozenset({"evidence_store", "research_dag"}),
}


def _sanitize_document_schema(raw_schema: Any, role: str) -> dict[str, Any]:
    """Returns a shallow sanitized copy of `document_schema` without heavy sub-ledgers unneeded by `role`."""
    if not isinstance(raw_schema, Mapping):
        return {}
    stripped = ROLE_STRIPPED_SCHEMA_KEYS.get(role, frozenset({"evidence_store"}))
    return {k: v for k, v in raw_schema.items() if k not in stripped}


def _doc_matches_target(doc: Any, target_doc: str, paths: Iterable[str] = ()) -> bool:
    """Resolve a catalogue ID or an unambiguous path within this task's scope."""
    if not isinstance(doc, Mapping) or not target_doc:
        return False
    target = canonical_path(target_doc)
    path = canonical_path(doc.get("source_path") or doc.get("pdf_path") or "")
    ids = {str(doc.get(k)) for k in ("catalog_id", "document_id", "doc_id") if doc.get(k)}
    if path and "/" in target:
        return path == target
    if target in ids or target == path:
        return True
    if "/" not in target and not target.lower().endswith(".pdf"):
        return False
    choices = set(map(canonical_path, paths)) | {target}
    rows = [{"id": p, "path": p} for p in choices if p]
    return any(resolve_document(rows, alias=key).document_id == target for key in ids or [path])


def scope_document_inputs(
    inputs: Mapping[str, Any],
    target: str,
    *,
    fail_closed: bool = False,
) -> dict[str, Any]:
    scoped = dict(inputs)
    paths = [p for p in inputs.get("pdf_paths") or [inputs.get("pdf_path")] if p]
    rows = [{"id": p, "path": p} for p in dict.fromkeys(paths)]
    resolved = resolve_document(rows, path=target)
    if not resolved.document and "/" not in canonical_path(target):
        resolved = resolve_document(rows, alias=target)
    selected = resolved.document_id or (target if not paths else "")
    if fail_closed and paths and not selected:
        raise TaskExecutionValidationError(
            f"Scoped target document {target!r} could not be resolved against active pdf_paths (fail-closed)."
        )
    for key in ("retrieved_docs", "source_units", "evidence_spans", "seen_chunks"):
        if key in scoped:
            scoped[key] = [d for d in scoped[key] or [] if _doc_matches_target(d, selected, paths)]
    if not paths and not any(scoped.get(k) for k in ("retrieved_docs", "source_units", "evidence_spans")):
        selected = ""
    scoped["pdf_path"] = selected or None
    scoped["pdf_paths"] = [selected] if selected else []
    if "document_scope" in scoped:
        scoped["document_scope"] = [d for d in scoped["document_scope"] or []
                                    if canonical_path(d.get("path") if isinstance(d, Mapping) else d)
                                    == canonical_path(selected) and selected]
    return scoped


def scope_documents_inputs(
    inputs: Mapping[str, Any],
    targets: Sequence[str],
    *,
    fail_closed: bool = True,
) -> dict[str, Any]:
    """Scopes document inputs to a multi-PDF shard (used by budget-bounded grouped fan-out). Fail-closed on unresolved targets."""
    clean_targets = [str(t).strip() for t in (targets or ()) if isinstance(t, str) and str(t).strip()]
    if not clean_targets:
        return dict(inputs)
    if len(clean_targets) == 1:
        return scope_document_inputs(inputs, clean_targets[0], fail_closed=fail_closed)

    scoped = dict(inputs)
    paths = [p for p in inputs.get("pdf_paths") or [inputs.get("pdf_path")] if p]
    rows = [{"id": p, "path": p} for p in dict.fromkeys(paths)]
    selected_list: list[str] = []
    unresolved_targets: list[str] = []
    for t in clean_targets:
        resolved = resolve_document(rows, path=t)
        if not resolved.document and "/" not in canonical_path(t):
            resolved = resolve_document(rows, alias=t)
        sel = resolved.document_id or (t if not paths else "")
        if sel:
            if sel not in selected_list:
                selected_list.append(sel)
        else:
            unresolved_targets.append(t)

    if fail_closed and paths and (unresolved_targets or len(selected_list) < len(dict.fromkeys(clean_targets))):
        raise TaskExecutionValidationError(
            f"Scoped shard targets could not be resolved cleanly against active pdf_paths: unresolved={unresolved_targets!r}"
        )

    for key in ("retrieved_docs", "source_units", "evidence_spans", "seen_chunks"):
        if key in scoped:
            scoped[key] = [
                d for d in scoped[key] or []
                if any(_doc_matches_target(d, sel, paths) for sel in selected_list)
            ]
    scoped["pdf_path"] = selected_list[0] if selected_list else None
    scoped["pdf_paths"] = list(selected_list)
    if "document_scope" in scoped:
        canon_selected = {canonical_path(s) for s in selected_list if s}
        scoped["document_scope"] = [
            d for d in scoped["document_scope"] or []
            if canonical_path(d.get("path") if isinstance(d, Mapping) else d) in canon_selected
        ]
    return scoped


def _resolve_doc_shard_paths(meta: Mapping[str, Any], base_state: Mapping[str, Any]) -> list[str] | None:
    """
    Resolves lossless PDF shard assignment from compact scalar shard coordinates
    (`doc_shard_offset`, `doc_shard_count`, `doc_shard_scope_sha1`) against `base_state['pdf_paths']`.
    Fails closed with `TaskExecutionValidationError` if the session's PDF selection changed or bounds are invalid.
    """
    if "doc_shard_offset" not in meta or "doc_shard_count" not in meta:
        return None
    offset = meta.get("doc_shard_offset")
    count = meta.get("doc_shard_count")
    if type(offset) is not int or type(count) is not int or offset < 0 or count < 1:
        raise TaskExecutionValidationError(f"Invalid doc shard coordinates: offset={offset!r}, count={count!r}")
    base_pdfs = list(dict.fromkeys(
        p for p in (base_state.get("pdf_paths") or ([base_state["pdf_path"]] if base_state.get("pdf_path") else []))
        if isinstance(p, str) and p.strip()
    ))
    expected_sha1 = str(meta.get("doc_shard_scope_sha1") or "").strip()
    actual_sha1 = hashlib.sha1(json.dumps(base_pdfs, ensure_ascii=False).encode("utf-8")).hexdigest()[:16]
    if expected_sha1 and actual_sha1 != expected_sha1:
        raise TaskExecutionValidationError(
            f"Document shard scope fingerprint mismatch (expected={expected_sha1}, actual={actual_sha1}); aborting fail-closed."
        )
    if offset + count > len(base_pdfs):
        raise TaskExecutionValidationError(
            f"Document shard [{offset}:{offset + count}] exceeds active pdf_paths length ({len(base_pdfs)})."
        )
    return base_pdfs[offset : offset + count]


def _estimate_payload_bytes(payload: Mapping[str, Any]) -> int:
    """Deterministic UTF-8 JSON byte-size estimate for scoped-context reduction telemetry."""
    try:
        return len(json.dumps(payload, ensure_ascii=False, default=str).encode("utf-8"))
    except Exception:
        return len(str(payload).encode("utf-8", errors="ignore"))


def _summarize_scoped_context_stats(per_task: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    if not per_task:
        return {
            "tasks_scoped": 0,
            "avg_base_keys": 0.0,
            "avg_scoped_keys": 0.0,
            "avg_base_bytes": 0,
            "avg_scoped_bytes": 0,
            "avg_byte_reduction_ratio": 0.0,
            "per_task": {},
        }
    items = list(per_task.values())
    n = float(len(items))
    avg_base_keys = round(sum(float(x.get("base_keys", 0)) for x in items) / n, 2)
    avg_scoped_keys = round(sum(float(x.get("scoped_keys", 0)) for x in items) / n, 2)
    avg_base_bytes = int(round(sum(int(x.get("base_bytes", 0)) for x in items) / n))
    avg_scoped_bytes = int(round(sum(int(x.get("scoped_bytes", 0)) for x in items) / n))
    avg_red = round(sum(float(x.get("byte_reduction_ratio", 0.0)) for x in items) / n, 4)
    return {
        "tasks_scoped": len(items),
        "avg_base_keys": avg_base_keys,
        "avg_scoped_keys": avg_scoped_keys,
        "avg_base_bytes": avg_base_bytes,
        "avg_scoped_bytes": avg_scoped_bytes,
        "avg_byte_reduction_ratio": avg_red,
        "per_task": {k: dict(v) for k, v in per_task.items()},
    }


def _compute_task_depths(tasks: Iterable[AgentTask]) -> dict[str, int]:
    """Compute topological dependency depth for each task in a batch (0 = root, >0 = downstream)."""
    by_id = {t.task_id: t for t in tasks}
    memo: dict[str, int] = {}

    def _depth(tid: str, visiting: set[str]) -> int:
        if tid in memo:
            return memo[tid]
        if tid in visiting or tid not in by_id:
            return 0
        visiting.add(tid)
        t = by_id[tid]
        deps = [
            d
            for d in (*t.depends_on_success, *t.depends_on_terminal, *t.dependencies)
            if d in by_id and d != tid
        ]
        val = 0 if not deps else (1 + max(_depth(d, visiting) for d in deps))
        visiting.discard(tid)
        memo[tid] = val
        return val

    for tid in by_id:
        _depth(tid, set())
    return memo


def _merge_schema_retrieval_scope_observations(
    existing: Mapping[str, Any] | None,
    incoming: Mapping[str, Any] | None,
) -> dict[str, Any]:
    """Order-independently merge observed `document_schema['retrieval_scope']` telemetry across branches."""
    a = dict(existing) if isinstance(existing, Mapping) else {}
    b = dict(incoming) if isinstance(incoming, Mapping) else {}
    if not a:
        return b
    if not b:
        return a

    merged: dict[str, Any] = {**a, **b}
    for list_key in ("selected_pdfs", "scoped_doc_ids", "document_ids", "document_hashes", "requested_pages"):
        vals_a = a.get(list_key)
        vals_b = b.get(list_key)
        if isinstance(vals_a, (list, tuple, set)) or isinstance(vals_b, (list, tuple, set)):
            combined = list(vals_a or []) + list(vals_b or [])
            try:
                merged[list_key] = sorted(set(combined))
            except TypeError:
                merged[list_key] = list(dict.fromkeys(combined))

    if isinstance(a.get("allowed_pages"), Mapping) or isinstance(b.get("allowed_pages"), Mapping):
        pages_map: dict[str, set[int]] = {}
        for src in (a.get("allowed_pages"), b.get("allowed_pages")):
            if isinstance(src, Mapping):
                for k, pv in src.items():
                    if isinstance(pv, (list, tuple, set)):
                        pages_map.setdefault(str(k), set()).update(
                            int(x) for x in pv if isinstance(x, int) and not isinstance(x, bool)
                        )
        merged["allowed_pages"] = {k: sorted(v) for k, v in sorted(pages_map.items())}

    if "is_pdf_scoped" in a or "is_pdf_scoped" in b:
        merged["is_pdf_scoped"] = bool(a.get("is_pdf_scoped") or b.get("is_pdf_scoped"))
    return merged


def _merge_role_outputs(
    base_state: Mapping[str, Any],
    ordered_pairs: list[tuple[AgentTask, dict[str, Any]]],
    *,
    round_index: int,
) -> dict[str, Any]:
    """Merge validated outputs from one or more completed specialist tasks in topological order."""
    from core.retrieval_scope import RetrievalScope, merge_parallel_retrieval_scopes

    merged: dict[str, Any] = {}
    retrieval_branches: list[tuple[str, dict[str, Any]]] = []
    doc_path_by_branch: dict[str, str | None] = {}
    new_units: list[dict[str, Any]] = []
    seen_unit_keys: set[tuple[Any, ...]] = set()
    merged_schema: dict[str, Any] = (
        dict(base_state.get("document_schema") or {})
        if isinstance(base_state.get("document_schema"), Mapping)
        else {}
    )
    schema_touched = False
    root_scope = RetrievalScope.from_state(base_state.get("retrieval_scope"))
    branch_scopes: list[RetrievalScope] = []

    retrieval_statuses: list[str] = []
    retrieval_answers: dict[str, str] = {}
    for task, payload in ordered_pairs:
        if not isinstance(payload, Mapping):
            continue
        if payload.get("retrieval_scope") is not None:
            parsed_bscope = RetrievalScope.from_state(payload.get("retrieval_scope"))
            if parsed_bscope is not None:
                branch_scopes.append(parsed_bscope)
        if task.role == "retrieval":
            retrieval_branches.append((task.task_id, dict(payload)))
            meta = task.metadata or {}
            doc_path_by_branch[task.task_id] = (
                str(meta.get("target_doc_id") or meta.get("target_pdf") or "").strip() or None
            )
            st_val = str(payload.get("answer_status") or "").strip().upper()
            if st_val:
                retrieval_statuses.append(st_val)
                if payload.get("answer"):
                    retrieval_answers.setdefault(st_val, str(payload["answer"]))
        if task.role == "reader" and isinstance(payload.get("source_units"), list):
            for u in payload["source_units"]:
                if isinstance(u, dict):
                    uk = (u.get("doc_id"), u.get("page_no"), u.get("id") or u.get("text"))
                    if uk not in seen_unit_keys:
                        seen_unit_keys.add(uk)
                        new_units.append(u)
        if isinstance(payload.get("document_schema"), Mapping):
            incoming_schema = dict(payload["document_schema"])
            inc_obs_scope = incoming_schema.pop("retrieval_scope", None)
            merged_schema.update(incoming_schema)
            if isinstance(inc_obs_scope, Mapping):
                merged_schema["retrieval_scope"] = _merge_schema_retrieval_scope_observations(
                    merged_schema.get("retrieval_scope") if isinstance(merged_schema.get("retrieval_scope"), Mapping) else None,
                    inc_obs_scope,
                )
            schema_touched = True

        # Propagate role-specific state fields cleanly in topological order
        if task.role == "scout":
            for k in ("pdf_path", "pdf_paths", "scout_decision", "answer_status", "no_new_evidence"):
                if k in payload:
                    merged[k] = payload[k]
        elif task.role == "reader":
            for k in ("source_language", "no_new_evidence"):
                if k in payload:
                    merged[k] = payload[k]
        elif task.role == "summarizer":
            for k in (
                "answer",
                "claims",
                "evidence_spans",
                "critic_action",
                "critic_feedback",
                "thinking_trace",
                "generator_model_family",
                "short_answer",
                "answer_status",
                "draft_revision_needed",
            ):
                if k in payload:
                    merged[k] = payload[k]
        elif task.role == "fact_checker":
            for k in (
                "verified_claims",
                "rejected_claims",
                "unverified_claims",
                "evidence_gaps",
                "fact_check_label",
                "statistical_audit",
                "code_verification",
                "verifier_model_family",
                "factcheck_calls",
                "verification_incomplete",
                "budget_exhausted",
                "research_completed",
            ):
                if k in payload:
                    merged[k] = payload[k]
        elif task.role == "writer":
            for k in (
                "final_report",
                "short_answer",
                "answer_status",
                "written_report_data",
                "confidence",
                "budget_exhausted",
                "verification_incomplete",
                "research_completed",
            ):
                if k in payload:
                    merged[k] = payload[k]

    effective_scope = merge_parallel_retrieval_scopes(root_scope, branch_scopes)
    scope_constrains = bool(
        effective_scope is not None
        and (
            not effective_scope.scope_valid
            or effective_scope.strict_page_scope
            or effective_scope.document_ids
            or effective_scope.document_hashes
        )
    )
    if effective_scope is not None:
        merged["retrieval_scope"] = effective_scope.to_state_dict()

    if retrieval_branches:
        top_k = max(4, int(base_state.get("top_k") or 10), len(retrieval_branches) * 2)
        prev_seen = list(base_state.get("seen_chunks") or [])
        merged_docs, merged_seen, no_new_ev = merge_parallel_branch_results(
            retrieval_branches,
            top_k=top_k,
            guarantee_top_per_branch=True,
            previous_seen_chunks=prev_seen,
            round_index=round_index,
            doc_path_by_branch=doc_path_by_branch,
            retrieval_scope=effective_scope if scope_constrains else None,
        )
        if scope_constrains and effective_scope is not None:
            merged_docs = effective_scope.filter_chunks(merged_docs)
            merged_seen = effective_scope.filter_chunks(merged_seen)
        merged["retrieved_docs"] = merged_docs
        merged["seen_chunks"] = merged_seen
        merged["no_new_evidence"] = bool(no_new_ev and prev_seen)
        if not merged_docs:
            if effective_scope is not None and not effective_scope.scope_valid:
                exp_st = effective_scope.expected_answer_status()
                if exp_st:
                    merged["answer_status"] = exp_st
                merged["answer"] = retrieval_answers.get(exp_st or "") or effective_scope.format_user_message(
                    language=str(base_state.get("answer_language") or "vi")
                )
            elif retrieval_statuses:
                chosen_st = (
                    "INSUFFICIENT_EVIDENCE"
                    if "INSUFFICIENT_EVIDENCE" in retrieval_statuses
                    else retrieval_statuses[0]
                )
                merged["answer_status"] = chosen_st
                if chosen_st in retrieval_answers:
                    merged["answer"] = retrieval_answers[chosen_st]

    if new_units:
        for eu in base_state.get("source_units") or []:
            if isinstance(eu, dict):
                if scope_constrains and effective_scope is not None and not effective_scope.matches(eu):
                    continue
                uk = (eu.get("doc_id"), eu.get("page_no"), eu.get("id") or eu.get("text"))
                if uk not in seen_unit_keys:
                    seen_unit_keys.add(uk)
                    new_units.append(eu)
        if scope_constrains and effective_scope is not None:
            new_units = effective_scope.filter_chunks(new_units)
        merged["source_units"] = new_units
    elif scope_constrains and effective_scope is not None and base_state.get("source_units"):
        existing_units = [u for u in (base_state.get("source_units") or []) if isinstance(u, dict)]
        filtered_existing = effective_scope.filter_chunks(existing_units)
        if len(filtered_existing) != len(existing_units):
            merged["source_units"] = filtered_existing

    if schema_touched:
        merged["document_schema"] = merged_schema

    return merged


class AgentTaskExecutor:
    """
    Executes adapted `AgentTask` batches by dispatching specialist runners per `role`
    through `TaskScheduler`, validating every result, and committing atomically with
    deterministic `commit_id`s for idempotent resume.
    """

    def __init__(
        self,
        runners: Mapping[str, Callable[[dict[str, Any]], dict[str, Any]]],
        *,
        max_concurrency: int = 2,
        run_timeout_seconds: float | None = 150.0,
        concurrency_limiter: Any | None = None,
    ):
        self._runners = {str(k).strip().lower(): v for k, v in runners.items()}
        self._max_concurrency = max(1, min(int(max_concurrency or 1), MAX_PER_RUN_CONCURRENT_TASKS))
        self._run_timeout_seconds = run_timeout_seconds
        self._concurrency_limiter = (
            concurrency_limiter if concurrency_limiter is not None else get_default_concurrency_limiter()
        )

    @asynccontextmanager
    async def _acquire_global_slot(self):
        limiter = self._concurrency_limiter
        if limiter is None:
            yield
            return
        async with limiter.slot():
            yield

    @staticmethod
    def _build_task_state(task: AgentTask, base_state: Mapping[str, Any]) -> dict[str, Any]:
        """
        Builds a role-scoped task input payload from `base_state` (Phase 4a):
          - Strips heavyweight orchestration/history ledgers (`ORCHESTRATION_STRIP_KEYS`) from every role.
          - For canonical specialist roles (`scout`, `retrieval`, `reader`, `summarizer`,
            `fact_checker`, `writer`), forwards ONLY `COMMON_TASK_STATE_KEYS | ROLE_SCOPED_STATE_KEYS[role]`
            (plus any explicit `task.metadata["extra_state_keys"]`), and sanitizes `document_schema`
            by removing heavy serialized sub-ledgers unneeded by that role.
          - Applies per-task `target_doc_id` / `target_pdf` scoping (including narrowing `retrieved_docs`
            on per-doc `reader` tasks when matching chunks exist) and `target_query` / `focus` overrides.
        """
        role = str(task.role or "").strip().lower()
        meta = task.metadata or {}
        raw_extra = meta.get("extra_state_keys")
        extra_keys: set[str] = (
            {str(k).strip() for k in raw_extra if isinstance(k, str) and k.strip()}
            if isinstance(raw_extra, (list, tuple, set, frozenset))
            else set()
        )

        role_allow = ROLE_SCOPED_STATE_KEYS.get(role)
        scoped: dict[str, Any] = {}
        if role_allow is not None:
            from core.agent_protocol import ALLOWED_EXTRA_STATE_KEYS_BY_ROLE

            permitted_extra = extra_keys & ALLOWED_EXTRA_STATE_KEYS_BY_ROLE.get(role, frozenset())
            allowed_keys = (COMMON_TASK_STATE_KEYS | role_allow | permitted_extra) - ORCHESTRATION_STRIP_KEYS
            for k in allowed_keys:
                if k not in base_state:
                    continue
                if k == "document_schema":
                    scoped[k] = _sanitize_document_schema(base_state[k], role)
                else:
                    scoped[k] = base_state[k]
        else:
            # Unknown / custom specialist role: strictly isolate orchestration ledgers regardless of extra_state_keys.
            for k, v in base_state.items():
                if k in ORCHESTRATION_STRIP_KEYS:
                    continue
                scoped[k] = _sanitize_document_schema(v, role) if k == "document_schema" else v

        scoped["pending_tasks"] = [task.to_dict()]

        is_retrieval_scope = role == "retrieval"
        shard_paths = _resolve_doc_shard_paths(meta, base_state)
        if shard_paths is not None:
            scoped = scope_documents_inputs(scoped, shard_paths, fail_closed=True)
        else:
            raw_target_pdfs = meta.get("target_pdfs")
            target_pdfs = (
                [str(p).strip() for p in raw_target_pdfs if isinstance(p, str) and str(p).strip()]
                if isinstance(raw_target_pdfs, (list, tuple))
                else []
            )
            target_doc = str(meta.get("target_doc_id") or meta.get("target_pdf") or "").strip()
            if len(target_pdfs) >= 2:
                scoped = scope_documents_inputs(scoped, target_pdfs, fail_closed=is_retrieval_scope)
            elif target_pdfs:
                scoped = scope_document_inputs(scoped, target_pdfs[0], fail_closed=is_retrieval_scope)
            elif target_doc:
                scoped = scope_document_inputs(scoped, target_doc, fail_closed=is_retrieval_scope)
        target_query = str(meta.get("target_query") or "").strip()
        if target_query:
            scoped["query"] = target_query
            scoped["sub_queries"] = [target_query]
        elif task.focus and role == "retrieval":
            scoped["sub_queries"] = list(task.focus)

        # Optional PR-07 advisory per-agent memory injection (strictly scoped by owner & document_hashes)
        try:
            from core.memory_retriever import inject_role_memories

            scoped, _mem_tel = inject_role_memories(role, scoped)
        except Exception:
            pass
        return deepcopy(scoped)

    @staticmethod
    def _validate_runner_output(task: AgentTask, raw_output: Any, *, unit_ids=()) -> dict[str, Any]:
        if not isinstance(raw_output, dict):
            raise TaskExecutionValidationError(
                f"Runner for role {task.role!r} (task {task.task_id!r}) returned {type(raw_output).__name__}, expected dict."
            )
        out = dict(raw_output)
        role = str(task.role or "").strip().lower()
        if role not in ROLE_RESULT_LISTS:
            return out

        def reject(reason: str):
            raise TaskExecutionValidationError(f"{role} ({task.task_id}): {reason}")

        for field, expected in (("role", role), ("task_id", task.task_id), ("run_id", task.run_id)):
            if expected and field in out and out[field] != expected:
                reject(f"conflicting {field}")
        for key in out:
            if key in CONTROLLED_RESULT_KEYS or (key in RESULT_WRITERS and role not in RESULT_WRITERS[key]):
                reject(f"unauthorized field {key}")
        status = str(out.get("status") or "completed").lower()
        if status not in {"completed", "success", "ok", "insufficient", "no_data", "blocked"}:
            reject(f"{status}: {out.get('reason', '')}")
        missing = status in {"blocked", "insufficient", "no_data"}
        if missing and not str(out.get("reason") or "").strip():
            reject("missing data requires a reason")
        for key in ROLE_REQUIRED_RESULTS.get(role, ()):
            if key not in out and not missing:
                reject(f"missing {key}")
        for key in ROLE_RESULT_LISTS[role]:
            if key not in out:
                continue
            rows = out[key]
            if not isinstance(rows, list):
                reject(f"{key} must be a list")
            if missing and key in {"source_units", "retrieved_docs", "verified_claims"} and rows:
                reject("missing-data result must not supply successful evidence")
            if key == "pdf_paths":
                if not all(isinstance(path, str) and path.strip() for path in rows):
                    reject("invalid source paths")
                continue
            for row in rows:
                if not isinstance(row, dict) or not row:
                    reject(f"invalid {key} item")
                if key in {"retrieved_docs", "source_units", "evidence_spans"}:
                    text = row.get("text") or row.get("content") or row.get("quote")
                    if not (isinstance(text, str) and text.strip()) and not valid_bbox(row.get("bbox")):
                        reject(f"{key} item has no text or region")
                    if not any(row.get(k) for k in ("doc_id", "document_id", "source_path", "catalog_id")):
                        reject(f"{key} item has no source")
                    for page_key in ("page", "page_no"):
                        if row.get(page_key) is not None and physical_page(row[page_key]) is None:
                            reject(f"invalid {page_key}")
                    if row.get("bbox") is not None and not valid_bbox(row["bbox"]):
                        reject("invalid region")
                    target = str(task.metadata.get("target_doc_id") or task.metadata.get("target_pdf") or "")
                    if target and role == "reader" and not _doc_matches_target(row, target):
                        reject("source outside task scope")
        if role == "reader" and not out.get("source_units") and not missing:
            reject("empty source_units without an explicit missing-data result")
        if role == "summarizer":
            evidence = set(unit_ids) | {e.get("id") or e.get("evidence_id") for e in out.get("evidence_spans", [])}
            for claim in out.get("claims", []):
                for ref in claim.get("evidence_ids") or []:
                    if not ref or ref not in evidence:
                        reject("orphan evidence ID")
        if role == "fact_checker":
            if not any(k in out for k in ("verified_claims", "rejected_claims", "unverified_claims", "fact_check_label")) and not missing:
                reject("missing verdicts")
            ids = [c.get("id") or c.get("claim_id") for key in ("verified_claims", "rejected_claims", "unverified_claims")
                   for c in out.get(key, []) if c.get("id") or c.get("claim_id")]
            if len(set(ids)) != len(ids):
                reject("duplicate claim verdict")
        if role == "writer" and not missing and not str(out.get("final_report") or "").strip():
            reject("empty final_report")
        if role == "scout" and not missing and not any(out.get(k) for k in ("pdf_paths", "pdf_path", "scout_decision")):
            reject("missing scout decision")
        if role == "fact_checker" and "fact_check_label" in out and out["fact_check_label"] is not None:
            lbl = str(out["fact_check_label"]).strip().lower()
            if lbl not in {"support", "supported", "contradict", "contradicted", "not_enough_info", "insufficient", "partial"}:
                raise TaskExecutionValidationError(
                    f"Role 'fact_checker' emitted invalid fact_check_label={out['fact_check_label']!r}."
                )
        if role == "writer" and "final_report" in out and out["final_report"] is not None and not isinstance(out["final_report"], str):
            raise TaskExecutionValidationError(
                f"Role 'writer' output field 'final_report' must be str, got {type(out['final_report']).__name__}."
            )
        return out

    @staticmethod
    def validate_specialist_result(task: AgentTask, payload: Any, inputs: Mapping[str, Any]) -> dict[str, Any]:
        """Translate earlier runner shapes once, before either execution path can publish results."""
        if not isinstance(payload, dict):
            return AgentTaskExecutor._validate_runner_output(task, payload)
        out = dict(payload)
        role = task.role
        if role == "reader" and out.get("source_units") == [] and "status" not in out:
            out.update(status="insufficient", reason="no_source_units")
        if role == "summarizer" and out.get("critic_action") == "request_more_context":
            out.setdefault("status", "insufficient")
            out.setdefault("reason", "request_more_context")
        if role == "summarizer" and "answer" in out:
            out.setdefault("claims", [])
            out.setdefault("evidence_spans", [])
        if role == "retrieval" and out.get("retrieved_docs") == []:
            r_status = (
                ((out.get("document_schema") or {}).get("retrieval_scope") or {}).get("retrieval_status")
                if isinstance(out.get("document_schema"), Mapping)
                else None
            )
            if r_status != "NO_TEXT_CHUNKS_NEED_READER_FALLBACK":
                out["status"] = "insufficient"
                out.setdefault("reason", "no_retrieval_matches")
        elif "status" in out and isinstance(out.get("status"), str):
            out["status"] = out["status"].strip().lower()
        if role == "retrieval":
            assigned_pdfs = list(dict.fromkeys(
                str(p).strip()
                for p in (inputs.get("pdf_paths") or ([inputs["pdf_path"]] if inputs.get("pdf_path") else []))
                if isinstance(p, str) and str(p).strip()
            ))
            if assigned_pdfs:
                r_scope = (
                    (out.get("document_schema") or {}).get("retrieval_scope")
                    if isinstance(out.get("document_schema"), Mapping)
                    else None
                )
                if isinstance(r_scope, Mapping) and r_scope.get("retrieval_status") == "GLOBAL_CORPUS":
                    raise TaskExecutionValidationError(
                        f"{task.task_id}: retrieval violated PDF scope by falling back to GLOBAL_CORPUS"
                    )
                for row in out.get("retrieved_docs") or []:
                    if not isinstance(row, Mapping):
                        continue
                    row_path = str(row.get("source_path") or row.get("pdf_path") or "").strip()
                    if row_path and not any(_doc_matches_target(row, ap, assigned_pdfs) for ap in assigned_pdfs):
                        raise TaskExecutionValidationError(
                            f"{task.task_id}: retrieved document {row_path!r} is outside assigned PDF scope"
                        )
        units = {u.get("id") for u in inputs.get("source_units") or [] if isinstance(u, Mapping)}
        if role == "summarizer":
            for span in out.get("evidence_spans") or []:
                if isinstance(span, dict) and span.get("source_unit_id") and span["source_unit_id"] not in units:
                    raise TaskExecutionValidationError(f"{task.task_id}: orphan source unit")
        if role == "fact_checker" and inputs.get("claims"):
            assigned = {c.get("id") or c.get("claim_id") for c in inputs["claims"] if isinstance(c, Mapping)}
            assigned.discard(None)
            returned = {c.get("claim_id") or c.get("id") for field in
                        ("verified_claims", "rejected_claims", "unverified_claims")
                        for c in out.get(field) or [] if isinstance(c, Mapping)}
            returned.discard(None)
            if assigned and returned and assigned != returned:
                raise TaskExecutionValidationError(f"{task.task_id}: verdict IDs {returned} do not match claims {assigned}")
        return AgentTaskExecutor._validate_runner_output(task, out, unit_ids=units)

    async def execute_tasks_async(
        self,
        agent_tasks: Iterable[AgentTask | Mapping[str, Any]],
        state: Mapping[str, Any],
        *,
        committed_commits: Mapping[str, Mapping[str, Any]] | None = None,
        external_task_statuses: Mapping[str, TaskStatus | str] | None = None,
        now_epoch: float | None = None,
        on_task_committed: Callable[[AgentTask, AgentResult, dict[str, Any]], None] | None = None,
        on_motion_event: Callable[[dict[str, Any]], None] | None = None,
    ) -> AgentExecutionBatchResult:
        commit_store: dict[str, dict[str, Any]] = {
            str(k): dict(v)
            for k, v in (committed_commits if committed_commits is not None else (state.get("committed_task_commits") or {})).items()
            if isinstance(v, Mapping)
        }
        adapted = AgentTaskAdapter.to_research_tasks(
            agent_tasks,
            state=state,
            committed_commits=commit_store,
            external_task_statuses=external_task_statuses,
            now_epoch=now_epoch,
        )

        for task in adapted.ordered_tasks:
            if task.task_id not in adapted.skipped_committed_ids:
                commit_store.pop(task.task_id, None)

        batch_result = AgentExecutionBatchResult(
            committed_commits=commit_store,
            ordered_tasks=list(adapted.ordered_tasks),
            skipped_committed_ids=list(adapted.skipped_committed_ids),
            expired_deadline_ids=list(adapted.expired_deadline_ids),
        )
        if not adapted.ordered_tasks:
            return batch_result

        round_idx = int(state.get("retry_count") or 0)
        run_id_val = str(
            state.get("run_id")
            or next((t.run_id for t in adapted.ordered_tasks if t.run_id), "")
            or ""
        ).strip() or None
        task_depths = _compute_task_depths(adapted.ordered_tasks)
        commit_lock = threading.Lock()
        live_outputs: dict[str, dict[str, Any]] = {}
        executed_ids: list[str] = []
        scoped_stats_by_task: dict[str, dict[str, Any]] = {}
        lifecycle_events: list[dict[str, Any]] = []

        def _extract_task_doc_id(atask: AgentTask) -> str | None:
            meta = atask.metadata or {}
            raw_doc = str(meta.get("target_doc_id") or meta.get("target_pdf") or "").strip()
            return os.path.basename(raw_doc) if raw_doc else None

        def _extract_output_evidence_refs(atask: AgentTask, output_payload: Any) -> list[dict[str, Any]]:
            if not isinstance(output_payload, Mapping):
                return []
            refs: list[dict[str, Any]] = []
            file_versions = {}
            sources = state.get("document_scope") or []
            seen_keys: set[tuple] = set()
            for bucket_key in ("evidence_spans", "source_units", "retrieved_docs"):
                items = output_payload.get(bucket_key)
                if not isinstance(items, list):
                    continue
                for item in items[:6]:
                    if not isinstance(item, Mapping):
                        continue
                    meta = item.get("metadata") if isinstance(item.get("metadata"), Mapping) else {}
                    page_no = resolve_item_page(item, meta)
                    if page_no is None:
                        continue
                    doc_ref = str(
                        item.get("catalog_id")
                        or item.get("document_id")
                        or item.get("doc_id")
                        or meta.get("doc_id")
                        or _extract_task_doc_id(atask)
                        or ""
                    ).strip() or None
                    source = None
                    if sources:
                        resolution = resolve_target_source(item, sources, doc_ref)
                        if not resolution.document_id:
                            continue
                        source = resolution.document
                        doc_ref = resolution.document_id
                    geometry = pdf_target_fields(item, source, page_no, file_versions)
                    ev_id = str(item.get("evidence_id") or item.get("id") or "").strip() or None
                    unit_id = str(item.get("source_unit_id") or item.get("unit_id") or "").strip() or None
                    quote = compact_target_quote(item.get("quote") or item.get("text") or item.get("content"), 220)
                    k = (doc_ref or "", geometry["document_sha256"], page_no, ev_id, unit_id, geometry["occurrence_id"],
                         str(item.get("bbox")), str(item.get("quote") or item.get("text") or item.get("content") or ""))
                    if k in seen_keys:
                        continue
                    seen_keys.add(k)
                    ref_rec: dict[str, Any] = {
                        "evidence_id": ev_id,
                        "source_unit_id": unit_id,
                        "document_id": doc_ref,
                        **geometry,
                        "page": page_no,
                        "quote": quote,
                        "unit_type": str(item.get("unit_type") or "text"),
                        "extraction_method": str(item.get("extraction_method") or ""),
                        "role": str(atask.role),
                        "origin_task_id": str(atask.task_id),
                        "origin_role": str(atask.role),
                        "is_cited": bool(item.get("is_cited")) if isinstance(item.get("is_cited"), bool) else False,
                        "verification_state": "retrieved",
                    }
                    if item.get("chunk_id"):
                        ref_rec["chunk_id"] = str(item["chunk_id"])
                    refs.append(ref_rec)
                    if len(refs) >= 6:
                        return refs
            return refs

        def _record_and_emit(ev: dict[str, Any]) -> None:
            with commit_lock:
                lifecycle_events.append(ev)
            emit_motion_event(ev, run_id=run_id_val)
            if on_motion_event is not None:
                try:
                    on_motion_event(ev)
                except Exception:
                    pass

        # Emit `task_created` (`status="queued"`) for every pending task entering TaskScheduler
        for rtask in adapted.research_tasks:
            atask = adapted.task_by_id.get(rtask.id)
            if atask is None or rtask.status != TaskStatus.PENDING:
                continue
            created_ev = build_motion_event(
                run_id=atask.run_id or run_id_val,
                task_id=atask.task_id,
                parent_task_id=atask.parent_task_id,
                role=atask.role,
                event_type="task_created",
                status="queued",
                activity_source="queued",
                document_id=_extract_task_doc_id(atask),
                started_at=None,
                finished_at=None,
                duration_ms=None,
                attempt=0,
                will_retry=False,
                round_index=atask.round_index,
                detail=str(atask.objective or f"Queued {atask.role}"),
            )
            _record_and_emit(created_ev)

        def _on_scheduler_lifecycle(raw_ev: dict[str, Any]) -> None:
            tid = str(raw_ev.get("task_id") or "")
            atask = adapted.task_by_id.get(tid)
            if atask is None:
                return
            out_payload = raw_ev.get("output")
            ev_refs = _extract_output_evidence_refs(atask, out_payload) if raw_ev.get("event_type") == "task_completed" else []
            claim_vers: list[dict[str, Any]] = []
            if atask.role == "fact_checker" and isinstance(out_payload, Mapping):
                claim_vers = build_claim_verifications(
                    verified_claims=out_payload.get("verified_claims"),
                    rejected_claims=out_payload.get("rejected_claims"),
                    unverified_claims=out_payload.get("unverified_claims"),
                )
            motion_ev = build_motion_event(
                run_id=atask.run_id or run_id_val,
                task_id=atask.task_id,
                parent_task_id=atask.parent_task_id,
                role=atask.role,
                event_type=str(raw_ev.get("event_type") or "task_started"),
                status=str(raw_ev.get("status") or "running"),
                activity_source="actual",
                document_id=_extract_task_doc_id(atask) or (ev_refs[0].get("document_id") if ev_refs else None),
                evidence_refs=ev_refs,
                claim_verifications=claim_vers,
                started_at=raw_ev.get("started_at"),
                finished_at=raw_ev.get("finished_at"),
                duration_ms=raw_ev.get("duration_ms"),
                attempt=raw_ev.get("attempt"),
                round_index=atask.round_index,
                detail=str(atask.objective or f"{atask.role}: {raw_ev.get('event_type')}"),
                error=raw_ev.get("error"),
                will_retry=bool(raw_ev.get("will_retry")),
            )
            _record_and_emit(motion_ev)

        # Rehydrate outputs from already-committed tasks so downstream tasks & merge see prior evidence without re-running
        for tid in adapted.skipped_committed_ids:
            rec = commit_store.get(tid) or {}
            cached_out = rec.get("output")
            if isinstance(cached_out, Mapping):
                live_outputs[tid] = self.validate_specialist_result(adapted.task_by_id[tid], dict(cached_out), state)
            cached_res = rec.get("agent_result")
            if isinstance(cached_res, Mapping):
                batch_result.agent_results[tid] = AgentResult.from_dict(cached_res)

        all_plan_tasks = [*adapted.external_sentinels.values(), *adapted.research_tasks]
        eff_conc = min(self._max_concurrency, max(1, len(adapted.ordered_tasks)))
        scheduler = TaskScheduler(
            all_plan_tasks,
            max_concurrency=eff_conc,
            task_policies=adapted.policies,
            run_timeout_seconds=self._run_timeout_seconds,
            concurrency_limiter=self._concurrency_limiter,
            on_lifecycle_event=_on_scheduler_lifecycle,
        )

        async def _exec(rtask: ResearchTask, deps: Mapping[str, TaskOutcome]) -> dict[str, Any]:
            atask = adapted.task_by_id[rtask.id]
            runner = self._runners.get(atask.role)
            if runner is None:
                raise KeyError(f"No specialist runner registered for role {atask.role!r}.")

            # Double-check commit store inside lock before running (idempotency guard)
            with commit_lock:
                existing = commit_store.get(atask.task_id)
                if existing and existing.get("commit_id"):
                    return dict(existing.get("output") or {})
                # Collect completed upstream outputs from intra-batch dependencies so downstream tasks
                # (e.g. Reader depending on Retrieval A + Retrieval B) see merged upstream evidence!
                upstream_pairs: list[tuple[AgentTask, dict[str, Any]]] = []
                for dep_id, dep_outcome in deps.items():
                    if dep_outcome.status != TaskStatus.COMPLETED:
                        continue
                    dep_task = adapted.task_by_id.get(dep_id)
                    dep_out = live_outputs.get(dep_id)
                    if dep_out is None and isinstance(dep_outcome.output, Mapping):
                        dep_out = dict(dep_outcome.output)
                    if dep_task is not None and isinstance(dep_out, Mapping):
                        upstream_pairs.append((dep_task, dict(dep_out)))

            if upstream_pairs:
                upstream_pairs.sort(key=lambda pair: task_depths.get(pair[0].task_id, 0))
                upstream_merged = _merge_role_outputs(state, upstream_pairs, round_index=round_idx)
                effective_base: dict[str, Any] = {**dict(state), **upstream_merged}
            else:
                effective_base = dict(state)

            task_state = self._build_task_state(atask, effective_base)
            base_bytes = _estimate_payload_bytes(effective_base)
            scoped_bytes = _estimate_payload_bytes(task_state)
            reduction = round(max(0.0, (base_bytes - scoped_bytes) / float(base_bytes)), 4) if base_bytes > 0 else 0.0
            with commit_lock:
                scoped_stats_by_task[atask.task_id] = {
                    "role": atask.role,
                    "base_keys": len(effective_base),
                    "scoped_keys": len(task_state),
                    "stripped_keys": max(0, len(set(effective_base.keys()) - set(task_state.keys()))),
                    "base_bytes": base_bytes,
                    "scoped_bytes": scoped_bytes,
                    "byte_reduction_ratio": reduction,
                }
            raise_if_task_cancelled(f"agent_executor:{atask.task_id}")
            raw_out = await run_in_thread_cancellable(runner, task_state)
            raise_if_task_cancelled(f"agent_executor_validate:{atask.task_id}")
            validated = self.validate_specialist_result(atask, raw_out, task_state)

            # Atomic commit step: ONLY after validation succeeds and cancellation wasn't triggered!
            summary = compact_result_summary(atask.role, task_state, validated)
            cid = compute_commit_id(
                run_id=atask.run_id or (str(state.get("run_id") or "").strip() or None),
                task_id=atask.task_id,
                role=atask.role,
                round_index=atask.round_index,
                output_summary=summary,
            )
            dec_dict = normalize_decision_dict(
                atask.role,
                validated.get("agent_decision"),
                round_index=atask.round_index,
                task_id=atask.task_id,
            )
            norm_val_status = str(validated.get("status") or "").strip().lower()
            a_result = AgentResult(
                task_id=atask.task_id,
                role=atask.role,
                status="insufficient" if norm_val_status in {"insufficient", "no_data", "blocked"} else "completed",
                decision=dec_dict,
                summary=summary,
                tools_used=tuple(validated.get("tools_used") or ()),
                round_index=atask.round_index,
                parent_task_id=atask.parent_task_id,
                correlation_id=atask.correlation_id,
                run_id=atask.run_id or (str(state.get("run_id") or "").strip() or None),
                commit_id=cid,
            )

            # Empty retrieval (excluding scanned-PDF OCR fallback) MUST NOT commit as COMPLETED:
            # fail the task so TaskScheduler marks it FAILED and blocks `depends_on_success` downstream tasks.
            ret_scope_status = (
                ((validated.get("document_schema") or {}).get("retrieval_scope") or {}).get("retrieval_status")
                if isinstance(validated.get("document_schema"), Mapping)
                else None
            )
            from core.retrieval_scope import is_invalid_retrieval_scope

            is_ocr_fallback = ret_scope_status == "NO_TEXT_CHUNKS_NEED_READER_FALLBACK"
            is_invalid_scope_terminal = is_invalid_retrieval_scope(validated)
            if (
                atask.role == "retrieval"
                and a_result.status == "insufficient"
                and not is_ocr_fallback
                and not is_invalid_scope_terminal
            ):
                with commit_lock:
                    batch_result.agent_results[atask.task_id] = a_result
                reason_str = str(validated.get("reason") or "no_retrieval_matches")
                raise InsufficientTaskOutputError(
                    f"Retrieval task {atask.task_id!r} produced no evidence ({reason_str}).",
                    task_id=atask.task_id,
                    role=atask.role,
                    reason=reason_str,
                    validated_output=validated,
                    agent_result=a_result,
                )

            commit_output = {
                k: v
                for k, v in validated.items()
                if k not in {"committed_task_commits", "agent_messages", "pending_tasks", "last_result"}
            }
            commit_record = {
                "input_fingerprint": task_fingerprint(atask, state),
                "commit_id": cid,
                "task_id": atask.task_id,
                "role": atask.role,
                "status": "COMPLETED",
                "round_index": atask.round_index,
                "committed_at": round(time.time(), 3),
                "output": commit_output,
                "agent_result": a_result.to_dict(),
            }
            with commit_lock:
                raise_if_task_cancelled(f"agent_executor_commit:{atask.task_id}")
                if atask.task_id not in commit_store:
                    commit_store[atask.task_id] = commit_record
                    live_outputs[atask.task_id] = validated
                    batch_result.agent_results[atask.task_id] = a_result
                    executed_ids.append(atask.task_id)
            if on_task_committed is not None:
                on_task_committed(atask, a_result, commit_record)
            return validated

        raw_outcomes = await scheduler.run(_exec)

        # Preserve explicit InvalidTaskDependencyError outcomes for self-dependent tasks (attempts=0)
        for tid, dep_exc in adapted.invalid_dependency_exceptions.items():
            raw_outcomes[tid] = TaskOutcome(TaskStatus.FAILED, error=dep_exc, attempts=0)

        # Collect outcomes strictly for tasks in this batch, ordered topologically by dependency depth
        completed_pairs: list[tuple[AgentTask, dict[str, Any]]] = []
        executed_roles: list[str] = []
        messages: list[dict[str, Any]] = []
        traces: list[dict[str, Any]] = []

        failed_retrieval_scopes: list[dict[str, Any]] = []
        for t in adapted.ordered_tasks:
            out = raw_outcomes[t.task_id]
            batch_result.outcomes[t.task_id] = out
            if out.status == TaskStatus.COMPLETED:
                payload = live_outputs.get(t.task_id) or (out.output if isinstance(out.output, dict) else {})
                completed_pairs.append((t, dict(payload)))
                if t.role not in executed_roles:
                    executed_roles.append(t.role)
                for ev in payload.get("reasoning_trace") or []:
                    if isinstance(ev, dict):
                        traces.append(ev)
                if t.task_id in executed_ids:
                    messages.append(
                        make_agent_message(
                            sender=t.role,
                            recipient="supervisor",
                            kind="parallel_task_completed",
                            action="agent_task_committed",
                            reason=t.reason,
                            task_id=t.task_id,
                            parent_task_id=t.parent_task_id,
                            correlation_id=t.correlation_id,
                            run_id=t.run_id,
                            focus=t.focus,
                            summary={
                                "commit_id": (commit_store.get(t.task_id) or {}).get("commit_id"),
                                "role": t.role,
                            },
                            round_index=t.round_index,
                        )
                    )
            else:
                batch_result.failed_task_ids.append(t.task_id)
                err_name = type(out.error).__name__ if out.error else str(out.status)
                if isinstance(out.error, InsufficientTaskOutputError):
                    for ev in out.error.validated_output.get("reasoning_trace") or []:
                        if isinstance(ev, dict):
                            traces.append(ev)
                    err_schema = out.error.validated_output.get("document_schema")
                    if isinstance(err_schema, Mapping) and isinstance(err_schema.get("retrieval_scope"), Mapping):
                        failed_retrieval_scopes.append(dict(err_schema["retrieval_scope"]))
                messages.append(
                    make_agent_message(
                        sender=t.role,
                        recipient="supervisor",
                        kind="parallel_task_failed" if out.status != TaskStatus.SKIPPED else "parallel_task_skipped",
                        action=f"agent_task_{str(out.status).lower()}",
                        reason=err_name,
                        task_id=t.task_id,
                        parent_task_id=t.parent_task_id,
                        correlation_id=t.correlation_id,
                        run_id=t.run_id,
                        focus=t.focus,
                        summary={"status": str(out.status), "error": err_name},
                        round_index=t.round_index,
                    )
                )

        # Merge all completed role outputs in topological depth order (upstream before downstream)
        topo_completed = sorted(
            completed_pairs,
            key=lambda pair: (task_depths.get(pair[0].task_id, 0), adapted.ordered_tasks.index(pair[0])),
        )
        role_merged = _merge_role_outputs(state, topo_completed, round_index=round_idx)
        if not topo_completed and failed_retrieval_scopes:
            merged_schema = dict(role_merged.get("document_schema") or {})
            merged_schema.setdefault("retrieval_scope", failed_retrieval_scopes[0])
            role_merged["document_schema"] = merged_schema

        # Determine terminal task/role (deepest completed task, or deepest task overall if none completed)
        if topo_completed:
            term_task, term_out = topo_completed[-1]
            batch_result.terminal_role = term_task.role
            batch_result.terminal_task_id = term_task.task_id
            batch_result.terminal_output = dict(term_out)
        else:
            deepest = max(adapted.ordered_tasks, key=lambda t: task_depths.get(t.task_id, 0))
            batch_result.terminal_role = deepest.role
            batch_result.terminal_task_id = deepest.task_id

        scoped_summary = _summarize_scoped_context_stats(scoped_stats_by_task)
        batch_result.scoped_context_stats = scoped_summary

        merged_update: dict[str, Any] = {
            **role_merged,
            "committed_task_commits": dict(commit_store),
            "agent_messages": messages,
            "reasoning_trace": [
                *traces,
                {
                    "agent": "agent_task_executor",
                    "action": "agent_task_batch_executed",
                    "executed_task_ids": list(executed_ids),
                    "executed_roles": list(executed_roles),
                    "terminal_role": batch_result.terminal_role,
                    "skipped_committed_ids": list(adapted.skipped_committed_ids),
                    "expired_deadline_ids": list(adapted.expired_deadline_ids),
                    "failed_task_ids": list(batch_result.failed_task_ids),
                    "total_committed": len(commit_store),
                    "scoped_context_stats": {
                        "tasks_scoped": scoped_summary["tasks_scoped"],
                        "avg_base_keys": scoped_summary["avg_base_keys"],
                        "avg_scoped_keys": scoped_summary["avg_scoped_keys"],
                        "avg_base_bytes": scoped_summary["avg_base_bytes"],
                        "avg_scoped_bytes": scoped_summary["avg_scoped_bytes"],
                        "avg_byte_reduction_ratio": scoped_summary["avg_byte_reduction_ratio"],
                    },
                },
            ],
        }

        # Sync EvidenceStore atomically from committed updates
        doc_schema = (
            dict(merged_update.get("document_schema") or state.get("document_schema") or {})
            if isinstance(merged_update.get("document_schema") or state.get("document_schema"), Mapping)
            else {}
        )
        doc_schema["evidence_store"] = EvidenceStore.from_state({**dict(state), **merged_update}).to_dict()
        merged_update["document_schema"] = doc_schema

        batch_result.executed_task_ids = executed_ids
        batch_result.executed_roles = executed_roles
        batch_result.lifecycle_events = lifecycle_events
        batch_result.merged_state_update = merged_update
        return batch_result

    def execute_tasks(
        self,
        agent_tasks: Iterable[AgentTask | Mapping[str, Any]],
        state: Mapping[str, Any],
        *,
        committed_commits: Mapping[str, Mapping[str, Any]] | None = None,
        external_task_statuses: Mapping[str, TaskStatus | str] | None = None,
        now_epoch: float | None = None,
        on_task_committed: Callable[[AgentTask, AgentResult, dict[str, Any]], None] | None = None,
        on_motion_event: Callable[[dict[str, Any]], None] | None = None,
    ) -> AgentExecutionBatchResult:
        """Synchronous wrapper around `execute_tasks_async`."""
        return run_coro_sync(
            self.execute_tasks_async(
                agent_tasks,
                state,
                committed_commits=committed_commits,
                external_task_statuses=external_task_statuses,
                now_epoch=now_epoch,
                on_task_committed=on_task_committed,
                on_motion_event=on_motion_event,
            )
        )
