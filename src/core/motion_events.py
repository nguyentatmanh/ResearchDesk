"""
PR 0 — Unified MotionEvent Contract & Real-Time Task Lifecycle Event Bus.

Provides a single canonical event schema shared between Backend (`TaskScheduler`,
`AgentTaskExecutor`, `ResearchRunService`, Fact-Checker) and Frontend
(`MotionEventNormalizer`, Inline Live Motion, Motion Studio, PDF Overlay, Evidence Theatre):

  - `MotionEvent`: canonical lifecycle/handoff/verification event with `event_id`,
    `sequence`, `run_id`, `task_id`, `parent_task_id`, `role`, `event_type`, `status`,
    `activity_source` (`actual` | `queued` | `predicted`), `document_id`, `evidence_refs`,
    `claim_verifications`, `started_at`, `finished_at`, `duration_ms`, and `handoff`.
  - Thread-safe per-`run_id` event bus (`bind_motion_event_emitter`, `emit_motion_event`)
    so `TaskScheduler` / `AgentTaskExecutor` running on worker threads or nested event loops
    immediately stream `task_created` / `task_started` / `task_retried` / `task_completed` /
    `task_failed` / `task_timed_out` / `task_cancelled` / `task_skipped` into `live_progress`.
  - Per-claim & per-evidence verification builder (`build_claim_verifications`,
    `resolve_evidence_verdict_map`) so UI renders exact claim->evidence verdicts instead of
    aggregate counts alone.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from contextlib import contextmanager
import contextvars
from datetime import datetime, timezone
import threading
import time
from typing import Any, Literal
import uuid

MotionEventType = Literal[
    "task_created",
    "task_started",
    "task_retried",
    "task_completed",
    "task_failed",
    "task_timed_out",
    "task_cancelled",
    "task_skipped",
    "peer_handoff",
    "agent_handoff",
    "claim_verified",
    "node_completed",
    "run_started",
    "run_completed",
    "run_failed",
    "run_cancelled",
]

MotionTaskStatus = Literal[
    "queued",
    "running",
    "retrying",
    "completed",
    "failed",
    "timed_out",
    "cancelled",
    "skipped",
]

MotionActivitySource = Literal["actual", "queued", "predicted"]

MotionEventCallback = Callable[[dict[str, Any]], None]

_ACTIVE_MOTION_RUN_ID: contextvars.ContextVar[str | None] = contextvars.ContextVar(
    "active_motion_run_id", default=None
)

_BUS_LOCK = threading.Lock()
_EMITTERS_BY_RUN: dict[str, list[MotionEventCallback]] = {}


def new_motion_event_id() -> str:
    """Generates a unique `event_id` completely independent of sequence numbers."""
    return f"evt_{uuid.uuid4().hex}"


def utc_iso_now(epoch: float | None = None) -> str:
    """Returns an ISO-8601 UTC timestamp with millisecond precision (e.g. 2026-12-06T10:00:00.123Z)."""
    ts = time.time() if epoch is None else float(epoch)
    dt = datetime.fromtimestamp(ts, tz=timezone.utc)
    return dt.isoformat(timespec="milliseconds").replace("+00:00", "Z")


def get_active_motion_run_id() -> str | None:
    return _ACTIVE_MOTION_RUN_ID.get()


def register_motion_emitter(run_id: str, callback: MotionEventCallback) -> Callable[[], None]:
    """Registers a live motion callback for `run_id` and returns an idempotent unregister closure."""
    rid = str(run_id or "").strip()
    if not rid or not callable(callback):
        return lambda: None
    with _BUS_LOCK:
        _EMITTERS_BY_RUN.setdefault(rid, []).append(callback)

    unregistered = False

    def _unregister() -> None:
        nonlocal unregistered
        if unregistered:
            return
        unregistered = True
        with _BUS_LOCK:
            listeners = _EMITTERS_BY_RUN.get(rid)
            if listeners:
                try:
                    listeners.remove(callback)
                except ValueError:
                    pass
                if not listeners:
                    _EMITTERS_BY_RUN.pop(rid, None)

    return _unregister


@contextmanager
def bind_motion_event_emitter(run_id: str, callback: MotionEventCallback):
    """Context manager binding both a per-`run_id` listener and the active `ContextVar` run ID."""
    rid = str(run_id or "").strip()
    token = _ACTIVE_MOTION_RUN_ID.set(rid or None)
    unregister = register_motion_emitter(rid, callback) if rid else (lambda: None)
    try:
        yield
    finally:
        unregister()
        _ACTIVE_MOTION_RUN_ID.reset(token)


_STANDARD_MOTION_EVENT_KEYS = frozenset({
    "event_id",
    "sequence",
    "run_id",
    "task_id",
    "parent_task_id",
    "role",
    "event_type",
    "status",
    "activity_source",
    "attempt",
    "round_index",
    "document_id",
    "evidence_refs",
    "claim_verifications",
    "started_at",
    "finished_at",
    "duration_ms",
    "handoff",
    "detail",
    "error",
    "will_retry",
})


def build_motion_event(
    *,
    run_id: str | None = None,
    task_id: str | None = None,
    parent_task_id: str | None = None,
    role: str = "supervisor",
    event_type: MotionEventType | str = "task_started",
    status: MotionTaskStatus | str = "running",
    activity_source: MotionActivitySource | str = "actual",
    document_id: str | None = None,
    evidence_refs: list[dict[str, Any]] | None = None,
    claim_verifications: list[dict[str, Any]] | None = None,
    started_at: str | None = None,
    finished_at: str | None = None,
    duration_ms: int | None = None,
    handoff: dict[str, Any] | None = None,
    sequence: int | None = None,
    event_id: str | None = None,
    attempt: int | None = None,
    round_index: int = 0,
    detail: str = "",
    error: str | None = None,
    will_retry: bool = False,
    extra: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Constructs a normalized `MotionEvent` dictionary conforming to the PR 0/PR 1 contract."""
    resolved_run = str(run_id or get_active_motion_run_id() or "").strip() or None
    seq = int(sequence) if sequence is not None else None
    norm_type = str(event_type or "task_started").strip().lower()
    norm_role = str(role or "supervisor").strip().lower()
    norm_status = str(status or "running").strip().lower()
    norm_source = str(activity_source or "actual").strip().lower()
    if norm_source not in {"actual", "queued", "predicted"}:
        norm_source = "actual"

    eid = str(event_id or "").strip() or new_motion_event_id()
    resolved_will_retry = bool(will_retry or (isinstance(extra, Mapping) and extra.get("will_retry")))

    now_iso = utc_iso_now()
    if started_at is None and norm_status in {"running", "retrying", "completed", "failed", "timed_out"}:
        started_at = now_iso
    if finished_at is None and norm_status in {"completed", "failed", "timed_out", "cancelled", "skipped"}:
        finished_at = now_iso

    payload: dict[str, Any] = {
        "event_id": eid,
        "sequence": seq,
        "run_id": resolved_run,
        "task_id": str(task_id).strip() if task_id else None,
        "parent_task_id": str(parent_task_id).strip() if parent_task_id else None,
        "role": norm_role,
        "event_type": norm_type,
        "status": norm_status,
        "activity_source": norm_source,
        "attempt": int(attempt) if attempt is not None else 1,
        "round_index": int(round_index or 0),
        "document_id": str(document_id).strip() if document_id else None,
        "evidence_refs": list(evidence_refs) if isinstance(evidence_refs, list) else [],
        "claim_verifications": list(claim_verifications) if isinstance(claim_verifications, list) else [],
        "started_at": started_at,
        "finished_at": finished_at,
        "duration_ms": int(duration_ms) if duration_ms is not None else None,
        "handoff": dict(handoff) if isinstance(handoff, Mapping) else None,
        "detail": str(detail or "")[:240],
        "error": str(error)[:240] if error else None,
        "will_retry": resolved_will_retry,
    }
    if extra:
        for k, v in extra.items():
            if k not in payload:
                payload[k] = v
    return payload


def emit_motion_event(event: Mapping[str, Any], *, run_id: str | None = None) -> dict[str, Any]:
    """
    Dispatches a `MotionEvent` to all live listeners bound to `run_id` (or active `ContextVar`).
    Never raises on listener errors so observability cannot disrupt research execution.
    """
    rid = str(run_id or event.get("run_id") or get_active_motion_run_id() or "").strip()
    if isinstance(event, Mapping) and event.get("event_id") and event.get("event_type"):
        normalized = dict(event)
        normalized["will_retry"] = bool(normalized.get("will_retry"))
        if rid and not normalized.get("run_id"):
            normalized["run_id"] = rid
    else:
        extra_fields = {
            k: v
            for k, v in event.items()
            if k not in _STANDARD_MOTION_EVENT_KEYS
        } if isinstance(event, Mapping) else {}
        normalized = build_motion_event(
            run_id=rid or None,
            task_id=event.get("task_id"),
            parent_task_id=event.get("parent_task_id"),
            role=str(event.get("role") or "supervisor"),
            event_type=str(event.get("event_type") or "task_started"),
            status=str(event.get("status") or "running"),
            activity_source=str(event.get("activity_source") or "actual"),
            document_id=event.get("document_id"),
            evidence_refs=event.get("evidence_refs") if isinstance(event.get("evidence_refs"), list) else None,
            claim_verifications=event.get("claim_verifications") if isinstance(event.get("claim_verifications"), list) else None,
            started_at=event.get("started_at"),
            finished_at=event.get("finished_at"),
            duration_ms=event.get("duration_ms"),
            handoff=event.get("handoff") if isinstance(event.get("handoff"), Mapping) else None,
            sequence=event.get("sequence"),
            event_id=event.get("event_id"),
            attempt=event.get("attempt"),
            round_index=int(event.get("round_index") or 0),
            detail=str(event.get("detail") or ""),
            error=event.get("error"),
            will_retry=bool(event.get("will_retry")),
            extra=extra_fields or None,
        )

    if not rid:
        return normalized

    with _BUS_LOCK:
        listeners = list(_EMITTERS_BY_RUN.get(rid) or ())
    for cb in listeners:
        try:
            cb(normalized)
        except Exception:
            pass
    return normalized


# =====================================================================
# Điểm 4: Per-Claim & Per-Evidence Verification Builder
# =====================================================================

def _normalize_verdict(raw: Any, default: str = "NOT_ENOUGH_INFO") -> str:
    txt = str(raw or "").strip().upper()
    if txt in {"SUPPORT", "SUPPORTED", "VERIFIED", "ENTAILMENT", "PASS", "TRUE"}:
        return "SUPPORT"
    if txt in {"CONTRADICT", "CONTRADICTED", "REJECT", "REJECTED", "REFUTED", "FALSE", "CONFLICT"}:
        return "CONTRADICT"
    if txt in {"NOT_ENOUGH_INFO", "NEI", "INSUFFICIENT", "INSUFFICIENT_EVIDENCE", "UNVERIFIED", "UNKNOWN"}:
        return "NOT_ENOUGH_INFO"
    return default


def _str_id_list(raw: Any) -> list[str]:
    if not isinstance(raw, (list, tuple, set)):
        return []
    out: list[str] = []
    for item in raw:
        s = str(item or "").strip()
        if s and s not in out:
            out.append(s)
    return out


def build_claim_verifications(
    *,
    verified_claims: Iterable[Any] | None = None,
    rejected_claims: Iterable[Any] | None = None,
    unverified_claims: Iterable[Any] | None = None,
    limit: int = 40,
) -> list[dict[str, Any]]:
    """
    Builds structured per-claim verification records with per-evidence verdicts:
      [
        {
          "claim_id": "claim_01",
          "claim_text": "...",
          "verdict": "SUPPORT" | "CONTRADICT" | "NOT_ENOUGH_INFO",
          "rationale": "...",
          "evidence_results": [
            {"evidence_id": "ev_01", "source_unit_id": "su_01", "verdict": "SUPPORT", "rationale": "..."}
          ]
        }
      ]
    Preserves mixed evidence verdicts within a single claim (e.g., E1=SUPPORT, E2=CONTRADICT)
    whenever the claim carries `evidence_results`, `supporting_evidence_ids`, or
    `contradicting_evidence_ids`.
    """
    records: list[dict[str, Any]] = []
    seen_claim_ids: set[str] = set()

    buckets: list[tuple[str, Iterable[Any] | None]] = [
        ("SUPPORT", verified_claims),
        ("CONTRADICT", rejected_claims),
        ("NOT_ENOUGH_INFO", unverified_claims),
    ]

    seq_idx = 0
    for default_verdict, items in buckets:
        if not items:
            continue
        for raw_claim in items:
            if len(records) >= limit:
                return records
            if not isinstance(raw_claim, Mapping):
                continue
            seq_idx += 1
            cid = str(
                raw_claim.get("claim_id")
                or raw_claim.get("id")
                or f"claim_{seq_idx:02d}"
            ).strip()
            if cid in seen_claim_ids:
                cid = f"{cid}_{seq_idx}"
            seen_claim_ids.add(cid)

            claim_text = str(
                raw_claim.get("claim_text")
                or raw_claim.get("claim")
                or raw_claim.get("statement")
                or raw_claim.get("text")
                or ""
            ).strip()[:280]
            claim_verdict = _normalize_verdict(
                raw_claim.get("verdict") or raw_claim.get("label") or raw_claim.get("status"),
                default=default_verdict,
            )
            claim_rationale = str(
                raw_claim.get("rationale")
                or raw_claim.get("reason")
                or raw_claim.get("explanation")
                or raw_claim.get("rejection_reason")
                or ""
            ).strip()[:220]

            ev_results: list[dict[str, Any]] = []
            seen_ev_pairs: set[tuple[str, str]] = set()

            def _add_ev_result(
                ev_id: str | None,
                unit_id: str | None,
                v: str,
                rat: str = "",
                doc_id: str | None = None,
                page: int | None = None,
            ) -> None:
                e_str = str(ev_id or "").strip() or None
                u_str = str(unit_id or "").strip() or None
                if not e_str and not u_str:
                    return
                key = (e_str or "", u_str or "")
                if key in seen_ev_pairs:
                    return
                seen_ev_pairs.add(key)
                entry: dict[str, Any] = {
                    "evidence_id": e_str,
                    "source_unit_id": u_str,
                    "verdict": _normalize_verdict(v, default=claim_verdict),
                    "rationale": str(rat or claim_rationale)[:180],
                }
                if doc_id:
                    entry["document_id"] = str(doc_id).strip()
                if isinstance(page, int) and page >= 1:
                    entry["page"] = page
                ev_results.append(entry)

            # 1. Explicit per-evidence results array (highest fidelity — supports mixed SUPPORT/CONTRADICT!)
            raw_ev_results = raw_claim.get("evidence_results") or raw_claim.get("evidence_verdicts")
            if isinstance(raw_ev_results, list):
                for er in raw_ev_results:
                    if not isinstance(er, Mapping):
                        continue
                    raw_p = er.get("page") or er.get("page_no")
                    p_int = int(raw_p) if isinstance(raw_p, int) or (isinstance(raw_p, str) and raw_p.isdigit()) else None
                    _add_ev_result(
                        er.get("evidence_id") or er.get("id"),
                        er.get("source_unit_id") or er.get("unit_id"),
                        er.get("verdict") or er.get("label") or claim_verdict,
                        str(er.get("rationale") or er.get("reason") or claim_rationale),
                        er.get("document_id") or er.get("catalog_id") or er.get("doc_id"),
                        p_int,
                    )

            # 2. Explicit supporting / contradicting ID lists on the claim
            for eid in _str_id_list(raw_claim.get("supporting_evidence_ids")):
                _add_ev_result(eid, None, "SUPPORT", claim_rationale)
            for eid in _str_id_list(raw_claim.get("contradicting_evidence_ids") or raw_claim.get("refuting_evidence_ids")):
                _add_ev_result(eid, None, "CONTRADICT", claim_rationale)

            # 3. General evidence_ids / source_unit_ids inherit the claim's verdict
            for eid in _str_id_list(raw_claim.get("evidence_ids")):
                _add_ev_result(eid, None, claim_verdict, claim_rationale)
            if raw_claim.get("evidence_id"):
                _add_ev_result(str(raw_claim.get("evidence_id")), raw_claim.get("source_unit_id"), claim_verdict, claim_rationale)
            for uid in _str_id_list(raw_claim.get("source_unit_ids")):
                _add_ev_result(None, uid, claim_verdict, claim_rationale)
            if raw_claim.get("source_unit_id") and not raw_claim.get("evidence_id"):
                _add_ev_result(None, str(raw_claim.get("source_unit_id")), claim_verdict, claim_rationale)

            records.append({
                "claim_id": cid,
                "claim_text": claim_text,
                "verdict": claim_verdict,
                "rationale": claim_rationale,
                "evidence_results": ev_results,
            })

    return records


def resolve_evidence_verdict_map(
    claim_verifications: Iterable[Mapping[str, Any]] | None,
) -> dict[str, dict[str, Any]]:
    """
    Aggregates per-evidence verdicts across all claims keyed by `evidence_id` and `source_unit_id`.
    If an evidence item is marked `CONTRADICT` by any claim, `verification_state` resolves to `"rejected"`
    (precedence: `CONTRADICT` > `SUPPORT` > `NOT_ENOUGH_INFO`) while preserving full claim provenance.
    """
    by_id: dict[str, dict[str, Any]] = {}
    for cv in (claim_verifications or ()):
        if not isinstance(cv, Mapping):
            continue
        cid = str(cv.get("claim_id") or "")
        ctext = str(cv.get("claim_text") or "")
        for er in (cv.get("evidence_results") or ()):
            if not isinstance(er, Mapping):
                continue
            verdict = _normalize_verdict(er.get("verdict"), default="NOT_ENOUGH_INFO")
            rationale = str(er.get("rationale") or cv.get("rationale") or "")
            keys = [k for k in (er.get("evidence_id"), er.get("source_unit_id")) if k]
            for key in keys:
                k_str = str(key).strip()
                if not k_str:
                    continue
                cur = by_id.get(k_str)
                if cur is None:
                    cur = {
                        "verdict": verdict,
                        "verification_state": "rejected" if verdict == "CONTRADICT" else ("verified" if verdict == "SUPPORT" else "retrieved"),
                        "claim_ids": [],
                        "rationale": rationale,
                        "claim_text": ctext,
                    }
                    by_id[k_str] = cur
                else:
                    # Precedence: CONTRADICT > SUPPORT > NOT_ENOUGH_INFO
                    if verdict == "CONTRADICT":
                        cur["verdict"] = "CONTRADICT"
                        cur["verification_state"] = "rejected"
                        if rationale:
                            cur["rationale"] = rationale
                    elif verdict == "SUPPORT" and cur["verdict"] != "CONTRADICT":
                        cur["verdict"] = "SUPPORT"
                        cur["verification_state"] = "verified"
                        if rationale and not cur["rationale"]:
                            cur["rationale"] = rationale
                if cid and cid not in cur["claim_ids"]:
                    cur["claim_ids"].append(cid)
    return by_id
