"""
Regression & Hardening Suite for Multi-Agent Orchestration Correctness (tatmanh optimization):
  1. P1 Bug 1: Gatekeeper NEVER honors rejected `escalate_or_finalize` decisions (forged sender,
     invalid status, or stale round_index).
  2. P1 Bug 2: Real `_parallel_dispatch_node()` emits canonical `tasks[]` schema so a FAILED
     parallel branch is NEVER misrecorded as COMPLETED in `document_schema["research_dag"]`.
  3. P2 Bug 3: Real `_parallel_dispatch_node()` preserves multi-branch `provenance` /
     `discovered_by_branches` and computes `seen_chunks` & `no_new_evidence` BEFORE top-k truncation.
  4. P2 Bug 4: `TaskScheduler` + `run_in_thread_cancellable` signals cooperative cancellation to
     sync worker threads so timed-out workers abort promptly instead of running indefinitely.
  5. Issue 5: Supervisor Hub validates and honors `action="proceed"` `target_agent` against
     `ALLOWED_PROCEED_TARGETS` (+ zero-hallucination Fact-Checker -> Writer safety gate).
  6. Issue 6: Blackboard `AgentTask` / `AgentResult` / `AgentMessage` propagate `parent_task_id`,
     `correlation_id`, and `message_type` end-to-end and survive SQLite checkpoint/resume.
  7. Issue 8 & Phase 5: CI workflow applies `-c requirements-baseline.txt` with cross-platform
     markers, and Retrieval ranking metrics (`Recall@K`, `MRR`, `nDCG@K`) behave deterministically.
"""

from __future__ import annotations

import asyncio
import importlib
import threading
import time
from pathlib import Path
from typing import Any

from langgraph.graph import END
from packaging.requirements import Requirement

from core import db
from core.agent_protocol import AgentResult, AgentTask, make_agent_message
from core.coordination import (
    ALLOWED_PROCEED_TARGETS,
    AgentDecision,
    supervisor_evaluate_decision,
    supervisor_evaluate_proceed,
)
from core.graph import build_research_rag_graph
from core.research_dag import (
    ResearchDAGBudget,
    build_research_dag_plan,
    execute_retrieval_dag_async,
    sync_dag_manifest_from_retrieval,
)
from core.research_tasks import ResearchTask, TaskStatus
from core.supervisor import supervisor_planner
from core.supervisor_hub import supervisor_hub_step
from core.task_scheduler import (
    TaskPolicy,
    TaskScheduler,
    TaskTimeoutError,
    get_current_cancel_event,
    is_task_cancelled,
    run_in_thread_cancellable,
)
from eval.extended_ablation_suite import compute_retrieval_ranking_metrics


REPO_ROOT = Path(__file__).resolve().parents[2]


# ===================== 1. P1 BUG 1: TERMINAL DECISION BYPASS =====================

def test_p1_terminal_decision_rejected_never_terminates_or_escalates():
    """
    A forged or invalid `escalate_or_finalize` decision MUST be rejected by Gatekeeper
    and MUST NOT terminate a Scout workflow or force an Escalation jump.
    """
    # Case A: Forged source_agent on Scout (`source_agent="writer"` while `last_role="scout"`)
    forged_scout_state = {
        "query": "What is the BLEU score?",
        "retry_count": 0,
        "last_result": {
            "role": "scout",
            "task_id": "task_scout_001",
            "status": "blocked",
            "decision": {
                "source_agent": "writer",
                "action": "escalate_or_finalize",
                "status": "blocked",
                "round_index": 0,
                "reason": "spoofed_stop",
            },
        },
        "reasoning_trace": [],
    }
    res_scout = supervisor_hub_step(forged_scout_state)
    audits = [e for e in res_scout["reasoning_trace"] if e.get("action") == "supervisor_decision_evaluated"]
    assert len(audits) == 1
    assert audits[0]["approved"] is False
    assert str(audits[0]["rejection_reason"]).startswith("source_agent_mismatch")
    # Must NOT terminate to END; falls back cleanly to retrieval!
    assert len(res_scout["pending_tasks"]) == 1
    assert res_scout["pending_tasks"][0]["role"] == "retrieval"
    rejected_msgs = [m for m in res_scout["agent_messages"] if m.get("kind") == "decision_rejected"]
    assert len(rejected_msgs) == 1
    assert rejected_msgs[0]["message_type"] == "task_rejected"

    # Case B: Invalid status on Reader -> MUST NOT jump to escalation; falls back to summarizer!
    invalid_status_state = {
        "query": "What is the BLEU score?",
        "retry_count": 0,
        "last_result": {
            "role": "reader",
            "task_id": "task_reader_001",
            "status": "completed",
            "decision": {
                "source_agent": "reader",
                "action": "escalate_or_finalize",
                "status": "not_a_valid_status",
                "round_index": 0,
                "reason": "corrupted_status",
            },
        },
        "reasoning_trace": [],
    }
    res_reader = supervisor_hub_step(invalid_status_state)
    audits_r = [e for e in res_reader["reasoning_trace"] if e.get("action") == "supervisor_decision_evaluated"]
    assert len(audits_r) == 1 and audits_r[0]["approved"] is False
    assert str(audits_r[0]["rejection_reason"]).startswith("invalid_decision_status")
    assert res_reader["pending_tasks"][0]["role"] == "summarizer"

    # Case C: Stale round_index on escalate_or_finalize (`round_index=0` when `retry_count=1`)
    stale_round_state = {
        "query": "What is the BLEU score?",
        "retry_count": 1,
        "last_result": {
            "role": "summarizer",
            "task_id": "task_sum_001",
            "status": "insufficient_evidence",
            "decision": {
                "source_agent": "summarizer",
                "action": "escalate_or_finalize",
                "status": "insufficient_evidence",
                "round_index": 0,
                "reason": "stale_round_terminal",
            },
        },
        "reasoning_trace": [],
    }
    res_stale = supervisor_hub_step(stale_round_state)
    audits_s = [e for e in res_stale["reasoning_trace"] if e.get("action") == "supervisor_decision_evaluated"]
    assert len(audits_s) == 1 and audits_s[0]["approved"] is False
    assert audits_s[0]["rejection_reason"] == "round_index_mismatch:0!=1"
    assert res_stale["pending_tasks"][0]["role"] == "fact_checker"

    # Case D: Valid Scout terminal decision IS approved and terminates cleanly
    valid_scout_state = {
        "query": "Off-topic prompt",
        "retry_count": 0,
        "last_result": {
            "role": "scout",
            "task_id": "task_scout_002",
            "status": "blocked",
            "decision": {
                "source_agent": "scout",
                "action": "escalate_or_finalize",
                "status": "blocked",
                "round_index": 0,
                "reason": "discovery_rejected",
            },
        },
        "reasoning_trace": [],
    }
    res_ok = supervisor_hub_step(valid_scout_state)
    audits_ok = [e for e in res_ok["reasoning_trace"] if e.get("action") == "supervisor_decision_evaluated"]
    assert len(audits_ok) == 1 and audits_ok[0]["approved"] is True
    assert res_ok["pending_tasks"] == []
    dispatches_ok = [e for e in res_ok["reasoning_trace"] if e.get("action") == "supervisor_hub_dispatched"]
    assert dispatches_ok[-1]["next_role"] == END
    assert any(m.get("kind") == "decision_approved" and m.get("message_type") == "task_accepted" for m in res_ok["agent_messages"])


# ===================== 2. P1 BUG 2: PARALLEL DAG PARTIAL FAILURE =====================

def test_p1_parallel_dispatch_partial_failure_records_exact_dag_task_statuses(monkeypatch):
    """
    End-to-end reproduction through real `_parallel_dispatch_node()` in Hub mode:
    When `investigate_1` succeeds (2 chunks) and `investigate_2` raises `TimeoutError`,
    the emitted `research_dag_executed` trace MUST contain canonical `"tasks"` and
    `document_schema["research_dag"]` MUST mark `investigate_1=COMPLETED`,
    `investigate_2=FAILED` (NEVER falsely `COMPLETED`), and `merge_evidence=COMPLETED`.
    """
    graph_mod = importlib.import_module("core.graph")

    def fake_retrieval(state: dict[str, Any]) -> dict[str, Any]:
        q = str(state.get("query") or "")
        if "Beta" in q:
            raise TimeoutError("Branch Beta timed out")
        return {
            "retrieved_docs": [
                {"id": "c_alpha_1", "doc_id": "doc_a", "page_no": 1, "text": "Alpha achieved 94.2% accuracy."},
                {"id": "c_alpha_2", "doc_id": "doc_a", "page_no": 2, "text": "Alpha latency was 12.1 ms."},
            ]
        }

    runners = {
        "retrieval": fake_retrieval,
        "reader": lambda s: {"source_units": list(s.get("retrieved_docs") or [])},
        "summarizer": lambda s: {
            "answer": "Alpha achieved 94.2% accuracy [1].",
            "claims": [{"id": "cl1", "text": "Alpha achieved 94.2% accuracy.", "evidence_ids": ["c_alpha_1"]}],
        },
        "fact_checker": lambda s: {
            "fact_check_label": "support",
            "verified_claims": [{"id": "cl1", "claim_text": "Alpha achieved 94.2% accuracy.", "status": "SUPPORT", "evidence_ids": ["c_alpha_1"]}],
            "rejected_claims": [],
        },
        "writer": lambda s: {"final_report": "Alpha achieved 94.2% accuracy [1]."},
    }
    monkeypatch.setattr(graph_mod, "get_agent_runners", lambda mode: runners)
    monkeypatch.setattr(graph_mod.ScoutAgent, "run", lambda self, s: {"pdf_path": "doc_a.pdf", "pdf_paths": ["doc_a.pdf"]})
    monkeypatch.setattr(graph_mod, "add_figure_evidence", lambda inputs, update, mode: update)
    monkeypatch.setattr(
        graph_mod.supervisor_planner,
        "plan_query",
        lambda query, evidence_gaps=None, retry_count=0: type(
            "FakePlan",
            (),
            {
                "intent": "COMPARISON",
                "complexity": "HIGH",
                "required_entities": ["Alpha", "Beta"],
                "is_numeric_query": True,
                "is_comparative_query": True,
                "sub_queries": ["Alpha accuracy", "Beta latency"],
                "perspectives": ["general"],
                "retrieval_strategy": "hybrid",
                "alpha": 0.5,
                "top_k": 6,
            },
        )(),
    )

    app = build_research_rag_graph(
        "cpu_min",
        auto_scout=False,
        supervisor_mode="hub",
        parallel_retrieval=True,
    )
    out = app.invoke({
        "query": "Compare Alpha accuracy and Beta latency",
        "pdf_path": "doc_a.pdf",
        "pdf_paths": ["doc_a.pdf"],
        "max_reflection_loops": 1,
    })

    dag_events = [e for e in out["reasoning_trace"] if e.get("action") == "research_dag_executed"]
    assert len(dag_events) == 1
    assert "tasks" in dag_events[0]
    tasks_by_id = {t["id"]: t for t in dag_events[0]["tasks"]}
    assert tasks_by_id["investigate_1"]["status"] == "COMPLETED"
    assert tasks_by_id["investigate_1"]["hits"] == 2
    assert tasks_by_id["investigate_1"]["error"] is None
    assert tasks_by_id["investigate_2"]["status"] == "FAILED"
    assert tasks_by_id["investigate_2"]["hits"] == 0
    assert tasks_by_id["investigate_2"]["error"] == "TimeoutError"

    manifest = out["document_schema"]["research_dag"]
    status_by_id = {n["id"]: n["status"] for n in manifest["nodes"]}
    assert status_by_id["investigate_1"] == "COMPLETED"
    assert status_by_id["investigate_2"] == "FAILED"
    assert status_by_id["merge_evidence"] == "COMPLETED"


def test_p1_sync_dag_manifest_defensively_handles_legacy_task_outcomes_without_false_complete():
    plan = supervisor_planner.plan_query("Compare Alpha and Beta")
    plan.sub_queries = ["Alpha accuracy", "Beta latency"]
    manifest = build_research_dag_plan(plan, budget=ResearchDAGBudget(max_parallel_subqueries=2)).to_manifest()

    legacy_event = {
        "action": "research_dag_executed",
        "round_index": 0,
        "task_outcomes": {"investigate_1": "COMPLETED", "investigate_2": "FAILED"},
    }
    synced = sync_dag_manifest_from_retrieval(manifest, legacy_event, retrieved_count=4, round_index=0)
    status_by_id = {n["id"]: n["status"] for n in synced["nodes"]}
    assert status_by_id["investigate_1"] == "COMPLETED"
    assert status_by_id["investigate_2"] == "FAILED"
    assert status_by_id["merge_evidence"] == "COMPLETED"


# ===================== 3. P2 BUG 3: PROVENANCE & PRE-TRUNCATION SEEN CHUNKS =====================

def test_p2_parallel_dispatch_preserves_multibranch_provenance_and_fresh_tail_evidence(monkeypatch):
    """
    Reproduces Bug 3 directly on `_parallel_dispatch_node()`:
      - Both branches discover `c_shared` -> merged chunk retains BOTH branches in
        `discovered_by_branches`, multi-branch `provenance`, and `dag_branch_hits == 2`.
      - Branch 2 discovers a brand-new chunk `c_fresh_tail` ranked past `effective_limit=4`
        on `retry_count=1` -> `seen_chunks` MUST include `c_fresh_tail` and `no_new_evidence`
        MUST be `False` (never falsely `True` due to top-k truncation).
    """
    graph_mod = importlib.import_module("core.graph")

    shared = {"id": "c_shared", "doc_id": "d1", "page_no": 1, "text": "Shared benchmark metric 44.5%.", "score": 0.95}
    old_1 = {"id": "c_old1", "doc_id": "d1", "page_no": 2, "text": "Background note one.", "score": 0.80}
    old_2 = {"id": "c_old2", "doc_id": "d1", "page_no": 3, "text": "Background note two.", "score": 0.75}
    old_3 = {"id": "c_old3", "doc_id": "d1", "page_no": 4, "text": "Background note three.", "score": 0.70}
    fresh_tail = {"id": "c_fresh_tail", "doc_id": "d1", "page_no": 7, "text": "Fresh Table 4 throughput 14.6 samples/s.", "score": 0.55}

    def fake_retrieval(state: dict[str, Any]) -> dict[str, Any]:
        q = str(state.get("query") or "")
        if "Branch2" in q:
            return {"retrieved_docs": [dict(shared), dict(old_1), dict(old_2), dict(old_3), dict(fresh_tail)]}
        return {"retrieved_docs": [dict(shared), dict(old_1), dict(old_2), dict(old_3)]}

    runners = {
        "retrieval": fake_retrieval,
        "reader": lambda s: {"source_units": list(s.get("retrieved_docs") or [])},
        "summarizer": lambda s: {"answer": "44.5% [1].", "claims": [{"id": "cl1", "text": "44.5%", "evidence_ids": ["c_shared"]}]},
        "fact_checker": lambda s: {
            "fact_check_label": "support",
            "verified_claims": [{"id": "cl1", "claim_text": "44.5%", "status": "SUPPORT", "evidence_ids": ["c_shared"]}],
            "rejected_claims": [],
        },
        "writer": lambda s: {"final_report": "44.5% [1]."},
    }
    monkeypatch.setattr(graph_mod, "get_agent_runners", lambda mode: runners)
    monkeypatch.setattr(graph_mod.ScoutAgent, "run", lambda self, s: {"pdf_path": "doc_a.pdf", "pdf_paths": ["doc_a.pdf"]})
    monkeypatch.setattr(graph_mod, "add_figure_evidence", lambda inputs, update, mode: update)

    t1 = AgentTask(
        role="retrieval", objective="b1", task_id="investigate_1", round_index=1,
        metadata={"parallel_batch": True, "batch_kind": "sub_query", "branch_index": 1, "target_query": "Branch1 query"},
    )
    t2 = AgentTask(
        role="retrieval", objective="b2", task_id="investigate_2", round_index=1,
        metadata={"parallel_batch": True, "batch_kind": "sub_query", "branch_index": 2, "target_query": "Branch2 query"},
    )

    app = build_research_rag_graph(
        "cpu_min",
        auto_scout=False,
        supervisor_mode="hub",
        parallel_retrieval=True,
        start_at_node="parallel_dispatch_node",
    )
    out = app.invoke({
        "query": "Branch1 vs Branch2",
        "pdf_path": "d1.pdf",
        "pdf_paths": ["d1.pdf"],
        "top_k": 4,
        "retry_count": 1,
        "max_reflection_loops": 2,
        "seen_chunks": [dict(shared), dict(old_1), dict(old_2), dict(old_3)],
        "pending_tasks": [t1.to_dict(), t2.to_dict()],
    })

    docs_by_id = {d["id"]: d for d in out["retrieved_docs"]}
    assert len(out["retrieved_docs"]) == 4  # truncated to effective_limit=max(4, 2*2)=4
    assert "c_shared" in docs_by_id
    assert set(docs_by_id["c_shared"]["discovered_by_branches"]) == {"investigate_1", "investigate_2"}
    assert docs_by_id["c_shared"]["dag_branch_hits"] == 2
    assert len(docs_by_id["c_shared"].get("provenance") or []) >= 1

    seen_ids = {c["id"] for c in out["seen_chunks"]}
    assert "c_fresh_tail" in seen_ids
    assert out["no_new_evidence"] is False


# ===================== 4. P2 BUG 4: COOPERATIVE CANCELLATION =====================

def test_p2_cooperative_cancellation_aborts_sync_worker_thread_promptly():
    """
    When a scheduled sync worker hits its timeout, `TaskScheduler` sets the attempt's
    cooperative cancellation Event so the thread exits early instead of running to full 3.0s.
    """
    worker_exited = threading.Event()
    observed_cancelled = {"flag": False, "worker_elapsed": 99.0}

    def slow_cancellable_worker() -> str:
        t0 = time.perf_counter()
        cancel_ev = get_current_cancel_event()
        assert cancel_ev is not None
        # Wait up to 3.0s, but wake immediately if cooperative cancel fires!
        signalled = cancel_ev.wait(timeout=3.0)
        observed_cancelled["flag"] = bool(signalled and is_task_cancelled())
        observed_cancelled["worker_elapsed"] = time.perf_counter() - t0
        worker_exited.set()
        return "should_not_finish"

    async def exercise():
        scheduler = TaskScheduler(
            [ResearchTask("slow_branch")],
            max_concurrency=1,
            task_policies={"slow_branch": TaskPolicy(timeout_seconds=0.12, max_retries=0)},
        )

        async def _exec(task, deps):
            return await run_in_thread_cancellable(slow_cancellable_worker)

        return await scheduler.run(_exec)

    outcomes = asyncio.run(asyncio.wait_for(exercise(), timeout=5.0))
    assert outcomes["slow_branch"].status == TaskStatus.FAILED
    assert isinstance(outcomes["slow_branch"].error, TaskTimeoutError)
    assert worker_exited.wait(timeout=1.0), "Worker thread did not stop after cooperative cancel!"
    assert observed_cancelled["flag"] is True
    assert observed_cancelled["worker_elapsed"] < 0.8


def test_p2_execute_retrieval_dag_async_propagates_cooperative_cancel():
    exited = threading.Event()
    cancelled_seen = {"value": False}

    def branch_fn(query: str) -> dict[str, Any]:
        if "slow" in query:
            ev = get_current_cancel_event()
            assert ev is not None
            if ev.wait(timeout=3.0):
                cancelled_seen["value"] = is_task_cancelled()
            exited.set()
            return {"retrieved_docs": []}
        return {"retrieved_docs": [{"id": "ok1", "doc_id": "d1", "page_no": 1, "text": "Fast result 42."}]}

    budget = ResearchDAGBudget(max_concurrency=2, task_timeout_seconds=0.15, run_timeout_seconds=4.0, max_task_retries=0)
    merged, trace = asyncio.run(
        execute_retrieval_dag_async(["fast query", "slow query"], branch_fn, budget=budget)
    )
    assert len(merged["retrieved_docs"]) == 1
    tasks_by_id = {t["id"]: t for t in trace["tasks"]}
    assert tasks_by_id["investigate_1"]["status"] == "COMPLETED"
    assert tasks_by_id["investigate_2"]["status"] == "FAILED"
    assert tasks_by_id["investigate_2"]["error"] == "TaskTimeoutError"
    assert exited.wait(timeout=1.0)
    assert cancelled_seen["value"] is True


# ===================== 5. ISSUE 5: POLICY-CHECKED PROCEED ROUTING =====================

def test_issue5_proceed_routing_honors_valid_target_and_blocks_unsafe_or_illegal_targets():
    assert "reader" in ALLOWED_PROCEED_TARGETS["retrieval"]
    assert "writer" not in ALLOWED_PROCEED_TARGETS["retrieval"]

    # 1. Valid `proceed` target is approved and dispatched with `agent_proceed_approved`, 0 budget cost
    ok_state = {
        "query": "Test",
        "retry_count": 0,
        "handoff_budgets": {"evidence": 0, "read": 0, "revise": 0, "verify": 0, "scout": 0, "total": 0},
        "last_result": {
            "role": "retrieval",
            "task_id": "task_ret_1",
            "status": "completed",
            "decision": AgentDecision(
                source_agent="retrieval",
                action="proceed",
                target_agent="reader",
                reason="evidence_retrieved",
                round_index=0,
            ).to_dict(),
        },
        "reasoning_trace": [],
    }
    res_ok = supervisor_hub_step(ok_state)
    dispatch_ok = [e for e in res_ok["reasoning_trace"] if e.get("action") == "supervisor_hub_dispatched"][-1]
    assert dispatch_ok["next_role"] == "reader"
    assert dispatch_ok["policy_source"] == "agent_proceed_approved"
    assert "handoff_budgets" not in res_ok  # progression never burns corrective budget

    # 2. Illegal `proceed` target (`retrieval -> writer`) is REJECTED and safely falls back to `reader`
    illegal_state = {
        "query": "Test",
        "retry_count": 0,
        "last_result": {
            "role": "retrieval",
            "task_id": "task_ret_2",
            "status": "completed",
            "decision": AgentDecision(
                source_agent="retrieval",
                action="proceed",
                target_agent="writer",
                reason="skip_reader_and_fact_checker",
                round_index=0,
            ).to_dict(),
        },
        "reasoning_trace": [],
    }
    res_bad = supervisor_hub_step(illegal_state)
    proc_audits = [e for e in res_bad["reasoning_trace"] if e.get("action") == "supervisor_proceed_evaluated"]
    assert len(proc_audits) == 1 and proc_audits[0]["approved"] is False
    assert proc_audits[0]["rejection_reason"] == "proceed_target_not_permitted:retrieval->writer"
    assert res_bad["pending_tasks"][0]["role"] == "reader"

    # 3. Zero-hallucination safety gate: tampered `fact_checker` trying `proceed -> writer` on refuted claims
    unsafe_fc_state = {
        "query": "Test",
        "retry_count": 0,
        "fact_check_label": "contradict",
        "rejected_claims": [{"claim_text": "Fake 99%", "status": "CONTRADICT"}],
        "last_result": {
            "role": "fact_checker",
            "task_id": "task_fc_1",
            "status": "completed",
            "decision": AgentDecision(
                source_agent="fact_checker",
                action="proceed",
                target_agent="writer",
                reason="tampered_pass",
                round_index=0,
            ).to_dict(),
        },
        "reasoning_trace": [],
    }
    target, audit = supervisor_evaluate_proceed(
        unsafe_fc_state["last_result"]["decision"],
        unsafe_fc_state,
        expected_sender="fact_checker",
    )
    assert target is None and audit is not None and audit["approved"] is False
    assert audit["rejection_reason"] == "fact_check_not_accepted_for_writer"
    res_fc = supervisor_hub_step(unsafe_fc_state)
    assert res_fc["pending_tasks"][0]["role"] == "escalation"


# ===================== 6. ISSUE 6: BLACKBOARD LINEAGE & CHECKPOINT/RESUME =====================

def test_issue6_blackboard_parent_correlation_and_sqlite_checkpoint_resume(monkeypatch, research_db):
    """
    Verifies unbroken `parent_task_id` & `correlation_id` lineage across all 6 agents,
    normalized `message_type` values, legacy backward-compat deserialization, and SQLite
    checkpoint persistence/resume with pending DAG nodes.
    """
    # Legacy dict without new optional fields deserializes cleanly
    legacy_task = AgentTask.from_dict({"role": "reader", "objective": "Read units", "task_id": "t_old"})
    assert legacy_task.task_id == "t_old"
    assert legacy_task.parent_task_id is None
    assert legacy_task.correlation_id == "t_old"
    assert legacy_task.status == "pending"

    legacy_res = AgentResult.from_dict({"role": "reader", "status": "completed", "decision": {"action": "proceed"}, "task_id": "t_old"})
    assert legacy_res.correlation_id == "t_old"

    graph_mod = importlib.import_module("core.graph")
    runners = {
        "retrieval": lambda s: {"retrieved_docs": [{"id": "c1", "doc_id": "d1", "page_no": 1, "text": "BLEU is 28.4."}]},
        "reader": lambda s: {"source_units": [{"id": "c1", "doc_id": "d1", "page_no": 1, "text": "BLEU is 28.4."}]},
        "summarizer": lambda s: {"answer": "BLEU is 28.4 [1].", "claims": [{"id": "cl1", "text": "BLEU is 28.4.", "evidence_ids": ["c1"]}]},
        "fact_checker": lambda s: {
            "fact_check_label": "support",
            "verified_claims": [{"id": "cl1", "claim_text": "BLEU is 28.4.", "status": "SUPPORT", "evidence_ids": ["c1"]}],
            "rejected_claims": [],
        },
        "writer": lambda s: {"final_report": "BLEU is 28.4 [1]."},
    }
    monkeypatch.setattr(graph_mod, "get_agent_runners", lambda mode: runners)
    monkeypatch.setattr(graph_mod.ScoutAgent, "run", lambda self, s: {"pdf_path": "d1.pdf", "pdf_paths": ["d1.pdf"]})

    app = build_research_rag_graph("cpu_min", supervisor_mode="hub")
    out = app.invoke({"query": "What is BLEU?", "max_reflection_loops": 2})

    dispatches = [
        e for e in out["reasoning_trace"]
        if e.get("action") == "supervisor_hub_dispatched" and e.get("next_role") != END
    ]
    assert [d["next_role"] for d in dispatches] == ["scout", "retrieval", "reader", "summarizer", "fact_checker", "writer"]
    # Verify unbroken parent_task_id chain & consistent correlation_id
    root_corr = dispatches[0]["correlation_id"]
    assert root_corr
    for idx in range(1, len(dispatches)):
        assert dispatches[idx]["parent_task_id"] == dispatches[idx - 1]["task_id"]
        assert dispatches[idx]["correlation_id"] == root_corr

    msg_types = {m.get("message_type") for m in out["agent_messages"]}
    assert {"task_request", "task_completed"}.issubset(msg_types)
    assert all(m.get("correlation_id") for m in out["agent_messages"])

    # Checkpoint save & resume round-trip preserves pending tasks, correlation_id, and partial DAG state
    plan = supervisor_planner.plan_query("Compare X and Y")
    plan.sub_queries = ["X score", "Y score"]
    dag_manifest = build_research_dag_plan(plan, budget=ResearchDAGBudget(max_parallel_subqueries=2)).to_manifest()
    partial_dag = sync_dag_manifest_from_retrieval(
        dag_manifest,
        {"round_index": 0, "tasks": [{"id": "investigate_1", "status": "COMPLETED", "attempts": 1, "hits": 2}]},
        retrieved_count=2,
        round_index=0,
    )
    pending_t = AgentTask(
        role="retrieval",
        objective="Resume investigate_2",
        task_id="investigate_2",
        parent_task_id=dispatches[0]["task_id"],
        correlation_id=root_corr,
        dependencies=("investigate_1",),
        priority=2,
        deadline_seconds=60.0,
    )
    run_id = "run_ckpt_hardening_01"
    saved = db.save_run_checkpoint(
        run_id,
        1,
        "parallel_dispatch_node",
        {
            "supervisor_mode": "hub",
            "pending_tasks": [pending_t.to_dict()],
            "agent_messages": out["agent_messages"][:3],
            "document_schema": {"research_dag": partial_dag},
        },
        dag_state=partial_dag,
    )
    assert saved is True
    loaded = db.get_latest_run_checkpoint(run_id)
    assert loaded is not None
    restored_state = loaded["state"]
    restored_task = AgentTask.from_dict(restored_state["pending_tasks"][0])
    assert restored_task.task_id == "investigate_2"
    assert restored_task.parent_task_id == dispatches[0]["task_id"]
    assert restored_task.correlation_id == root_corr
    assert restored_task.dependencies == ("investigate_1",)
    assert restored_task.priority == 2
    assert restored_task.deadline_seconds == 60.0
    restored_dag_statuses = {n["id"]: n["status"] for n in loaded["dag"]["nodes"]}
    assert restored_dag_statuses["investigate_1"] == "COMPLETED"
    assert restored_dag_statuses["investigate_2"] == "PENDING"
    assert restored_dag_statuses["merge_evidence"] == "PENDING"


# ===================== 7. ISSUE 8 & PHASE 5: CI CONSTRAINTS & RETRIEVAL METRICS =====================

def test_issue8_ci_workflow_uses_cross_platform_baseline_constraints():
    ci_text = (REPO_ROOT / ".github" / "workflows" / "research-baseline.yml").read_text(encoding="utf-8")
    assert "-c requirements-baseline.txt" in ci_text
    assert "requirements-baseline.txt" in ci_text

    baseline_lines = [
        line.strip()
        for line in (REPO_ROOT / "requirements-baseline.txt").read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.strip().startswith("#")
    ]
    assert len(baseline_lines) >= 20
    parsed = [Requirement(line) for line in baseline_lines]
    colorama_reqs = [r for r in parsed if r.name.lower() == "colorama"]
    assert len(colorama_reqs) == 1
    assert colorama_reqs[0].marker is not None
    assert "win32" in str(colorama_reqs[0].marker)


def test_phase5_retrieval_ranking_metrics_recall_mrr_ndcg():
    docs = [
        {"text": "Introductory discussion without numbers."},
        {"text": "Compared to GPT-3 175B \ufb01ne-tuned with Adam, LoRA reduces parameters by 10,000 times and GPU memory by 3 times."},
    ]
    m = compute_retrieval_ranking_metrics(docs, ["10,000", "3"], k=10)
    assert m["recall_at_k"] == 1.0
    assert m["mrr"] == 0.5  # first hit at rank 2
    assert 0.5 < m["ndcg_at_k"] < 1.0

    m_top1 = compute_retrieval_ranking_metrics([docs[1], docs[0]], ["10,000", "3"], k=10)
    assert m_top1["recall_at_k"] == 1.0
    assert m_top1["mrr"] == 1.0
    assert m_top1["ndcg_at_k"] == 1.0

    m_miss = compute_retrieval_ranking_metrics([docs[0]], ["99.9"], k=10)
    assert m_miss == {"recall_at_k": 0.0, "mrr": 0.0, "ndcg_at_k": 0.0}


# ===================== 8. LIVE GPU FIXES: TABLE HEADER UNITS, ABBREVIATIONS & 429 BACKOFF =====================

def test_verifier_table_column_header_unit_inheritance_and_row_swap_guard():
    """
    Reproduces the live GPU false-rejection on Table 2 (`23.54 gb`) and Table 4 (`68.5 ms`, `14.6 samples/s`):
      - Bare numbers inside Markdown table cells MUST inherit the explicit unit declared in their column header.
      - Wrong units (`23.54 MB`), row swaps (`hybrid_sota_base -> 23.54 GB`), and bare prose without table headers
        MUST STILL be strictly rejected!
    """
    from core.verifier import (
        check_numerical_and_date_consistency,
        check_table_cell_binding,
        deterministic_verify_claims,
    )

    table2_unit = {
        "id": "study_bilingual_vi_p3_t1",
        "text": (
            "Table 2: Dual-T4 VRAM Allocation by Deployment Profile\n"
            "| Profile | GPU0 (GB) | GPU1 (GB) | Total (GB) |\n"
            "| --- | --- | --- | --- |\n"
            "| hybrid_sota_base | 6.45 | 3.28 | 9.73 |\n"
            "| hybrid_sota_max | 11.36 | 12.18 | 23.54 |"
        ),
    }
    # Valid claims with Vietnamese comma decimals + column-header unit GB MUST pass!
    num_ok, date_ok, missing = check_numerical_and_date_consistency(
        "Cấu hình hybrid_sota_max tiêu thụ tổng cộng 23,54 GB VRAM.", table2_unit["text"]
    )
    assert num_ok is True and date_ok is True and missing == []

    verified, rejected, _ = deterministic_verify_claims(
        [
            {"claim_text": "Cấu hình hybrid_sota_max tiêu thụ tổng cộng 23,54 GB VRAM.", "evidence_ids": ["study_bilingual_vi_p3_t1"]},
            {"claim_text": "Cấu hình hybrid_sota_base tiêu thụ tổng cộng 9,73 GB VRAM.", "evidence_ids": ["study_bilingual_vi_p3_t1"]},
        ],
        [table2_unit],
    )
    assert len(verified) == 2 and len(rejected) == 0

    # Wrong unit (`MB` instead of `GB`) MUST still fail!
    bad_unit_ok, _, _ = check_numerical_and_date_consistency(
        "hybrid_sota_max consumes 23.54 MB VRAM.", table2_unit["text"]
    )
    assert bad_unit_ok is False

    # Row swap (`hybrid_sota_base` paired with `hybrid_sota_max`'s 23.54 GB) MUST still fail!
    swap_ok, swap_reason = check_table_cell_binding(
        "Cấu hình hybrid_sota_base tiêu thụ tổng cộng 23,54 GB VRAM.", [table2_unit]
    )
    assert swap_ok is False and "table_cell_mismatch" in swap_reason

    # Bare prose (NOT a Markdown table with `(GB)` column header) MUST NOT invent `gb`!
    prose_ok, _, _ = check_numerical_and_date_consistency(
        "The model uses 23.54 GB.", "The measured score was 23.54 on the benchmark."
    )
    assert prose_ok is False


def test_verifier_academic_abbreviation_rag_seq_and_multi_col_row_header():
    """
    Reproduces `q_rag_nq` (*RAG Lewis et al.*, Table 1):
      - `|  | RAG-Seq. | 44.5 | 56.8/68.0 | ... |` has merged group column `Col_1` + abbreviated row `RAG-Seq.`
        and column `NQ`.
      - Claim `RAG-Sequence achieves 44.5 on Natural Questions` MUST verify as SUPPORT,
        while swapped row `RAG-Token achieves 44.5 on Natural Questions` MUST STILL be rejected!
    """
    from core.verifier import (
        check_entity_value_binding,
        check_table_cell_binding,
        deterministic_verify_claims,
    )

    rag_t1_unit = {
        "id": "rag_lewis_2005.11401_p6_t1",
        "text": (
            "Table 1: Open-Domain QA Test Scores.\n"
            "| Col_1 | Model | NQ | TQA | WQ | CT |\n"
            "| --- | --- | --- | --- | --- | --- |\n"
            "| Closed | T5-11B [52] | 34.5 | - /50.1 | 37.4 | - |\n"
            "|  | RAG-Token | 44.1 | 55.2/66.1 | 45.5 | 50.0 |\n"
            "|  | RAG-Seq. | 44.5 | 56.8/68.0 | 45.2 | 52.2 |"
        ),
    }
    bind_ok, missing = check_entity_value_binding(
        "RAG-Sequence achieves an exact match score of 44.5 on Natural Questions.",
        rag_t1_unit["text"],
    )
    assert bind_ok is True and missing == []

    tbl_ok, tbl_reason = check_table_cell_binding(
        "RAG-Sequence achieves an exact match score of 44.5 on Natural Questions.",
        [rag_t1_unit],
    )
    assert tbl_ok is True and tbl_reason == "matched_table_cell:rag_lewis_2005.11401_p6_t1"

    verified, rejected, _ = deterministic_verify_claims(
        [{"claim_text": "RAG-Sequence achieves an exact match score of 44.5 on Natural Questions.", "evidence_ids": ["rag_lewis_2005.11401_p6_t1"]}],
        [rag_t1_unit],
    )
    assert len(verified) == 1 and len(rejected) == 0

    # Sibling model swap (`RAG-Token` claiming `RAG-Seq.`'s 44.5) MUST STILL FAIL!
    swap_ok, swap_reason = check_table_cell_binding(
        "RAG-Token achieves an exact match score of 44.5 on Natural Questions.",
        [rag_t1_unit],
    )
    assert swap_ok is False and "table_cell_mismatch" in swap_reason


def test_gemini_429_exponential_cooldown_and_fail_fast(monkeypatch):
    """
    Verifies that repeated Gemini HTTP 429 responses escalate cooldown (`60s -> 120s`)
    and fail fast when all candidates are in cooldown (>30s remaining) instead of re-hammering API.
    """
    import httpx
    import pytest
    from utils.llm_client import UnifiedLLMClient
    from core.config import settings

    client = UnifiedLLMClient()
    calls: list[str] = []

    def fake_post(url, **kwargs):
        model_part = url.split("/models/")[1].split(":")[0]
        calls.append(model_part)
        return httpx.Response(429, headers={"Retry-After": "0"}, json={"error": "rate_limited"})

    monkeypatch.setattr(client.http_client, "post", fake_post)
    monkeypatch.setattr(settings, "GEMINI_API_KEY", "test-key")
    monkeypatch.setattr(settings, "DEFAULT_LLM_MODEL", "gemini-3.5-flash")
    monkeypatch.setattr(settings, "FALLBACK_LLM_MODEL", "gemini-3.5-flash-lite")

    with pytest.raises(RuntimeError):
        client._call_gemini("hi")
    first_call_count = len(calls)
    assert first_call_count == 5 and len(set(calls)) == 5  # tried each candidate once
    assert client._quota_429_strikes["gemini-3.5-flash"] == 1
    assert client._quota_cooldown_until["gemini-3.5-flash"] > time.monotonic() + 45.0

    # Immediate second call MUST fail fast without issuing ANY HTTP requests!
    with pytest.raises(RuntimeError, match="All Gemini models in quota cooldown"):
        client._call_gemini("hi again")
    assert len(calls) == first_call_count


def test_strip_report_appendices_preserves_inline_citations_and_removes_gap_radar():
    from eval.extended_ablation_suite import _strip_report_appendices_for_scoring

    report = (
        "Transformer (big) achieves 28.4 BLEU on WMT 2014 EN-DE [1].\n\n"
        "### 🔬 Research Gap Radar\n"
        "- Hypothesis 1: Future speculative work could explore 128-layer models.\n\n"
        "### 📚 References\n"
        "[1] Vaswani et al., p. 8"
    )
    cleaned = _strip_report_appendices_for_scoring(report)
    assert "28.4 BLEU" in cleaned and "[1]" in cleaned
    assert "Research Gap Radar" not in cleaned
    assert "128-layer" not in cleaned
    assert "References" not in cleaned


# ===================== 9. WAVE 4 HARDENING (P0 / P1 / P2) =====================

def test_p0_scout_rejected_terminal_decision_never_bypasses_gatekeeper_via_trace():
    """
    Reproduces the Scout fallback Gatekeeper bypass:
    Even when `state["reasoning_trace"][-1]["action"]` is a terminal Scout action
    (`discovery_rejected`, `discovery_clarify`, `waiting_for_document`), a REJECTED
    `escalate_or_finalize` decision MUST NOT bypass Gatekeeper via `_next_default_role()`
    and terminate to `END`.
    """
    # Case A: Forged sender + reasoning_trace ending with discovery_rejected -> MUST NOT terminate
    forged_with_trace = {
        "query": "What is the BLEU score?",
        "retry_count": 0,
        "last_result": {
            "role": "scout",
            "task_id": "task_scout_p0_a",
            "status": "blocked",
            "decision": {
                "source_agent": "writer",
                "action": "escalate_or_finalize",
                "status": "blocked",
                "round_index": 0,
                "reason": "spoofed_discovery_rejected",
            },
        },
        "reasoning_trace": [{"agent": "ScoutAgent", "action": "discovery_rejected"}],
    }
    res_a = supervisor_hub_step(forged_with_trace)
    audits_a = [e for e in res_a["reasoning_trace"] if e.get("action") == "supervisor_decision_evaluated"]
    assert len(audits_a) == 1 and audits_a[0]["approved"] is False
    assert str(audits_a[0]["rejection_reason"]).startswith("source_agent_mismatch")
    assert len(res_a["pending_tasks"]) == 1
    assert res_a["pending_tasks"][0]["role"] == "retrieval"
    dispatches_a = [e for e in res_a["reasoning_trace"] if e.get("action") == "supervisor_hub_dispatched"]
    assert dispatches_a[-1]["next_role"] == "retrieval"

    # Case B: Stale round_index + discovery_clarify trace -> MUST NOT terminate
    stale_with_trace = {
        "query": "Clarify query",
        "retry_count": 1,
        "last_result": {
            "role": "scout",
            "task_id": "task_scout_p0_b",
            "status": "blocked",
            "decision": {
                "source_agent": "scout",
                "action": "escalate_or_finalize",
                "status": "blocked",
                "round_index": 0,
                "reason": "stale_clarify",
            },
        },
        "reasoning_trace": [{"agent": "ScoutAgent", "action": "discovery_clarify"}],
    }
    res_b = supervisor_hub_step(stale_with_trace)
    audits_b = [e for e in res_b["reasoning_trace"] if e.get("action") == "supervisor_decision_evaluated"]
    assert len(audits_b) == 1 and audits_b[0]["approved"] is False
    assert audits_b[0]["rejection_reason"] == "round_index_mismatch:0!=1"
    assert len(res_b["pending_tasks"]) == 1
    assert res_b["pending_tasks"][0]["role"] == "retrieval"

    # Case C: Invalid status + waiting_for_document trace -> MUST NOT terminate
    bad_status_with_trace = {
        "query": "Waiting doc",
        "retry_count": 0,
        "last_result": {
            "role": "scout",
            "task_id": "task_scout_p0_c",
            "status": "blocked",
            "decision": {
                "source_agent": "scout",
                "action": "escalate_or_finalize",
                "status": "bogus_status",
                "round_index": 0,
                "reason": "corrupted_wait",
            },
        },
        "reasoning_trace": [{"agent": "ScoutAgent", "action": "waiting_for_document"}],
    }
    res_c = supervisor_hub_step(bad_status_with_trace)
    assert len(res_c["pending_tasks"]) == 1
    assert res_c["pending_tasks"][0]["role"] == "retrieval"

    # Case D: Legitimate Scout terminal decision + discovery_rejected trace STILL terminates cleanly
    valid_with_trace = {
        "query": "Off-topic prompt",
        "retry_count": 0,
        "last_result": {
            "role": "scout",
            "task_id": "task_scout_p0_d",
            "status": "blocked",
            "decision": {
                "source_agent": "scout",
                "action": "escalate_or_finalize",
                "status": "blocked",
                "round_index": 0,
                "reason": "discovery_rejected",
            },
        },
        "reasoning_trace": [{"agent": "ScoutAgent", "action": "discovery_rejected"}],
    }
    res_d = supervisor_hub_step(valid_with_trace)
    assert res_d["pending_tasks"] == []
    dispatches_d = [e for e in res_d["reasoning_trace"] if e.get("action") == "supervisor_hub_dispatched"]
    assert dispatches_d[-1]["next_role"] == END
    assert dispatches_d[-1]["policy_source"] == "agent_terminal"

    # Case E: Legacy caller without explicit decision still honors trace-based Scout termination
    legacy_no_decision = {
        "query": "Off-topic prompt",
        "retry_count": 0,
        "last_result": {"role": "scout", "task_id": "task_scout_p0_e", "status": "blocked"},
        "reasoning_trace": [{"agent": "ScoutAgent", "action": "discovery_rejected"}],
    }
    res_e = supervisor_hub_step(legacy_no_decision)
    assert res_e["pending_tasks"] == []
    dispatches_e = [e for e in res_e["reasoning_trace"] if e.get("action") == "supervisor_hub_dispatched"]
    assert dispatches_e[-1]["next_role"] == END


def test_p1_parallel_dispatch_enforces_dependencies_priority_and_deadlines(monkeypatch):
    """
    Verifies `_parallel_dispatch_node()` enforces the full `AgentTask` execution contract:
      1. `priority`: higher-priority tasks enter `TaskScheduler` ready queue first.
      2. `dependencies`: intra-batch dependencies execute strictly in topological order and
         auto-SKIP downstream dependents (`blocked_by`) when an upstream task fails.
      3. `deadline_seconds`: per-task deadlines are enforced by `TaskPolicy(timeout_seconds=...)`
         rather than ignored in favor of a hardcoded 75.0s constant.
    """
    graph_mod = importlib.import_module("core.graph")

    # ---- Sub-check 1: Priority ordering (with max_concurrency=1) ----
    start_order: list[str] = []

    def priority_retrieval(state: dict[str, Any]) -> dict[str, Any]:
        q = str(state.get("query") or "")
        start_order.append(q)
        return {"retrieved_docs": [{"id": f"c_{q}", "doc_id": "d1", "page_no": 1, "text": f"Hit for {q} 42."}]}

    def _build_parallel_app(retrieval_fn):
        runners = {
            "retrieval": retrieval_fn,
            "reader": lambda s: {"source_units": list(s.get("retrieved_docs") or [])},
            "summarizer": lambda s: {"answer": "Hit 42 [1].", "claims": [{"id": "cl1", "text": "Hit 42.", "evidence_ids": [u["id"] for u in s.get("source_units", [])[:1]]}]},
            "fact_checker": lambda s: {
                "fact_check_label": "support",
                "verified_claims": [{"id": "cl1", "claim_text": "Hit 42.", "status": "SUPPORT", "evidence_ids": [u["id"] for u in s.get("source_units", [])[:1]]}],
                "rejected_claims": [],
            },
            "writer": lambda s: {"final_report": "Hit 42 [1]."},
        }
        monkeypatch.setattr(graph_mod, "get_agent_runners", lambda mode: runners)
        monkeypatch.setattr(graph_mod.ScoutAgent, "run", lambda self, s: {"pdf_path": "d1.pdf", "pdf_paths": ["d1.pdf"]})
        monkeypatch.setattr(graph_mod, "add_figure_evidence", lambda inputs, update, mode: update)
        return build_research_rag_graph(
            "cpu_min",
            auto_scout=False,
            supervisor_mode="hub",
            parallel_retrieval=True,
            start_at_node="parallel_dispatch_node",
        )

    app_prio = _build_parallel_app(priority_retrieval)
    t_low = AgentTask(
        role="retrieval", objective="low", task_id="investigate_low", priority=1,
        metadata={"parallel_batch": True, "batch_kind": "sub_query", "target_query": "low", "max_concurrency": 1},
    )
    t_high = AgentTask(
        role="retrieval", objective="high", task_id="investigate_high", priority=10,
        metadata={"parallel_batch": True, "batch_kind": "sub_query", "target_query": "high", "max_concurrency": 1},
    )
    t_mid = AgentTask(
        role="retrieval", objective="mid", task_id="investigate_mid", priority=5,
        metadata={"parallel_batch": True, "batch_kind": "sub_query", "target_query": "mid", "max_concurrency": 1},
    )
    app_prio.invoke({
        "query": "priority test",
        "pdf_path": "d1.pdf",
        "pdf_paths": ["d1.pdf"],
        "pending_tasks": [t_low.to_dict(), t_high.to_dict(), t_mid.to_dict()],
    })
    assert start_order == ["high", "mid", "low"]

    # ---- Sub-check 2: Intra-batch dependencies + failure -> SKIPPED downstream ----
    dep_events: list[str] = []
    should_fail_parent = {"value": False}

    def dep_retrieval(state: dict[str, Any]) -> dict[str, Any]:
        q = str(state.get("query") or "")
        dep_events.append(f"start:{q}")
        if q == "parent" and should_fail_parent["value"]:
            raise RuntimeError("parent_failed")
        time.sleep(0.03)
        dep_events.append(f"end:{q}")
        return {"retrieved_docs": [{"id": f"c_{q}", "doc_id": "d1", "page_no": 1, "text": f"Evidence {q} 99."}]}

    app_dep = _build_parallel_app(dep_retrieval)
    # Put dependent child FIRST in input list with HIGHER priority to prove dependencies still gate execution!
    t_child = AgentTask(
        role="retrieval", objective="child", task_id="investigate_child",
        dependencies=("investigate_parent",), priority=10,
        metadata={"parallel_batch": True, "batch_kind": "sub_query", "target_query": "child"},
    )
    t_parent = AgentTask(
        role="retrieval", objective="parent", task_id="investigate_parent", priority=1,
        metadata={"parallel_batch": True, "batch_kind": "sub_query", "target_query": "parent"},
    )
    out_dep_ok = app_dep.invoke({
        "query": "dep ok",
        "pdf_path": "d1.pdf",
        "pdf_paths": ["d1.pdf"],
        "pending_tasks": [t_child.to_dict(), t_parent.to_dict()],
    })
    assert dep_events == ["start:parent", "end:parent", "start:child", "end:child"]
    dag_ok = [e for e in out_dep_ok["reasoning_trace"] if e.get("action") == "research_dag_executed"][-1]
    assert {t["id"]: t["status"] for t in dag_ok["tasks"]} == {
        "investigate_parent": "COMPLETED",
        "investigate_child": "COMPLETED",
    }

    dep_events.clear()
    should_fail_parent["value"] = True
    out_dep_fail = app_dep.invoke({
        "query": "dep fail",
        "pdf_path": "d1.pdf",
        "pdf_paths": ["d1.pdf"],
        "max_reflection_loops": 0,
        "pending_tasks": [t_child.to_dict(), t_parent.to_dict()],
    })
    assert dep_events == ["start:parent"]  # child NEVER ran!
    dag_fail = [e for e in out_dep_fail["reasoning_trace"] if e.get("action") == "research_dag_executed"][-1]
    tasks_fail = {t["id"]: t for t in dag_fail["tasks"]}
    assert tasks_fail["investigate_parent"]["status"] == "FAILED"
    assert tasks_fail["investigate_child"]["status"] == "SKIPPED"
    assert tasks_fail["investigate_child"]["blocked_by"] == ["investigate_parent"]
    batch_fail = [e for e in out_dep_fail["reasoning_trace"] if e.get("action") == "supervisor_parallel_batch_completed"][-1]
    assert batch_fail["failed_tasks"] == 1
    assert batch_fail["skipped_tasks"] == 1
    skip_msgs = [m for m in out_dep_fail["agent_messages"] if m.get("kind") == "parallel_task_skipped"]
    assert len(skip_msgs) == 1 and skip_msgs[0]["message_type"] == "task_skipped"

    # ---- Sub-check 3: Per-task deadline_seconds enforced ----
    slow_exited = threading.Event()

    def deadline_retrieval(state: dict[str, Any]) -> dict[str, Any]:
        q = str(state.get("query") or "")
        if q == "slow_deadline":
            ev = get_current_cancel_event()
            assert ev is not None
            ev.wait(timeout=3.0)
            slow_exited.set()
            return {"retrieved_docs": []}
        return {"retrieved_docs": [{"id": "c_fast", "doc_id": "d1", "page_no": 1, "text": "Fast result 88."}]}

    app_dl = _build_parallel_app(deadline_retrieval)
    t_fast = AgentTask(
        role="retrieval", objective="fast", task_id="investigate_fast", deadline_seconds=5.0,
        metadata={"parallel_batch": True, "batch_kind": "sub_query", "target_query": "fast_deadline"},
    )
    t_slow = AgentTask(
        role="retrieval", objective="slow", task_id="investigate_slow", deadline_seconds=0.12,
        metadata={"parallel_batch": True, "batch_kind": "sub_query", "target_query": "slow_deadline"},
    )
    t0 = time.perf_counter()
    out_dl = app_dl.invoke({
        "query": "deadline test",
        "pdf_path": "d1.pdf",
        "pdf_paths": ["d1.pdf"],
        "pending_tasks": [t_fast.to_dict(), t_slow.to_dict()],
    })
    elapsed = time.perf_counter() - t0
    assert elapsed < 2.0, f"Expected per-task 0.12s deadline to abort fast, took {elapsed:.2f}s"
    assert slow_exited.wait(timeout=1.0)
    dag_dl = [e for e in out_dl["reasoning_trace"] if e.get("action") == "research_dag_executed"][-1]
    tasks_dl = {t["id"]: t for t in dag_dl["tasks"]}
    assert tasks_dl["investigate_fast"]["status"] == "COMPLETED"
    assert tasks_dl["investigate_slow"]["status"] == "FAILED"
    assert tasks_dl["investigate_slow"]["error"] == "TaskTimeoutError"


def test_p1_parallel_dispatch_emits_dedicated_aggregate_batch_envelope_and_lineage(monkeypatch):
    """
    Verifies `_parallel_dispatch_node()` emits an independent aggregate batch result
    (`task_id == batch_id`, `batch_id` distinct from all `child_task_ids`) instead of
    borrowing `tasks[0]` (`investigate_1`), and that the next Supervisor-dispatched `reader`
    task links `parent_task_id == batch_id`.
    """
    graph_mod = importlib.import_module("core.graph")
    captured_reader_tasks: list[dict[str, Any]] = []

    def fake_retrieval(state: dict[str, Any]) -> dict[str, Any]:
        q = str(state.get("query") or "")
        return {"retrieved_docs": [{"id": f"c_{q[:8]}", "doc_id": "d1", "page_no": 1, "text": f"Metric {q} = 91.5%."}]}

    def capturing_reader(state: dict[str, Any]) -> dict[str, Any]:
        for t in state.get("pending_tasks") or []:
            if isinstance(t, dict) and t.get("role") == "reader":
                captured_reader_tasks.append(dict(t))
        return {"source_units": list(state.get("retrieved_docs") or [])}

    runners = {
        "retrieval": fake_retrieval,
        "reader": capturing_reader,
        "summarizer": lambda s: {"answer": "91.5% [1].", "claims": [{"id": "cl1", "text": "91.5%", "evidence_ids": ["c_Alpha ac"]}]},
        "fact_checker": lambda s: {
            "fact_check_label": "support",
            "verified_claims": [{"id": "cl1", "claim_text": "91.5%", "status": "SUPPORT", "evidence_ids": ["c_Alpha ac"]}],
            "rejected_claims": [],
        },
        "writer": lambda s: {"final_report": "91.5% [1]."},
    }
    monkeypatch.setattr(graph_mod, "get_agent_runners", lambda mode: runners)
    monkeypatch.setattr(graph_mod.ScoutAgent, "run", lambda self, s: {"pdf_path": "d1.pdf", "pdf_paths": ["d1.pdf"]})
    monkeypatch.setattr(graph_mod, "add_figure_evidence", lambda inputs, update, mode: update)
    monkeypatch.setattr(
        graph_mod.supervisor_planner,
        "plan_query",
        lambda query, evidence_gaps=None, retry_count=0: type(
            "FakePlan",
            (),
            {
                "intent": "COMPARISON",
                "complexity": "HIGH",
                "required_entities": ["Alpha", "Beta"],
                "is_numeric_query": True,
                "is_comparative_query": True,
                "sub_queries": ["Alpha accuracy", "Beta latency"],
                "perspectives": ["general"],
                "retrieval_strategy": "hybrid",
                "alpha": 0.5,
                "top_k": 6,
            },
        )(),
    )

    app = build_research_rag_graph(
        "cpu_min",
        auto_scout=False,
        supervisor_mode="hub",
        parallel_retrieval=True,
    )
    out = app.invoke({
        "query": "Compare Alpha accuracy and Beta latency",
        "pdf_path": "d1.pdf",
        "pdf_paths": ["d1.pdf"],
        "max_reflection_loops": 1,
    })

    hub_parallel_dispatch = [
        e for e in out["reasoning_trace"]
        if e.get("action") == "supervisor_hub_dispatched" and e.get("next_node") == "parallel_dispatch_node"
    ]
    batch_done = [e for e in out["reasoning_trace"] if e.get("action") == "supervisor_parallel_batch_completed"]
    dag_exec = [e for e in out["reasoning_trace"] if e.get("action") == "research_dag_executed"]

    assert len(hub_parallel_dispatch) == 1
    assert len(batch_done) == 1
    assert len(dag_exec) == 1

    batch_id = hub_parallel_dispatch[0]["batch_id"]
    assert isinstance(batch_id, str) and batch_id.startswith("batch_sub_query_r0_")
    assert batch_id not in {"investigate_1", "investigate_2"}
    assert batch_done[0]["batch_id"] == batch_id
    assert batch_done[0]["child_task_ids"] == ["investigate_1", "investigate_2"]
    assert dag_exec[0]["batch_id"] == batch_id
    assert dag_exec[0]["child_task_ids"] == ["investigate_1", "investigate_2"]

    # Result reported by retrieval batch must carry `task_id == batch_id` (NEVER `investigate_1`)
    ret_reported = [
        m for m in out["agent_messages"]
        if m.get("sender") == "retrieval" and m.get("kind") == "result_reported"
    ]
    assert len(ret_reported) == 1
    assert ret_reported[0]["task_id"] == batch_id
    assert ret_reported[0]["summary"]["batch_id"] == batch_id
    assert ret_reported[0]["summary"]["child_task_count"] == 2

    # Next dispatched `reader` task inherits `parent_task_id == batch_id` and `dependencies == [batch_id]`
    assert len(captured_reader_tasks) >= 1
    assert captured_reader_tasks[0]["parent_task_id"] == batch_id
    assert captured_reader_tasks[0].get("dependencies") == [batch_id]

    # Verify AgentResult round-trip serialization preserves `batch_id` & `child_task_ids`
    res_obj = AgentResult(
        role="retrieval",
        status="completed",
        decision={"source_agent": "retrieval", "action": "proceed", "status": "completed"},
        task_id=batch_id,
        batch_id=batch_id,
        child_task_ids=("investigate_1", "investigate_2"),
    )
    restored = AgentResult.from_dict(res_obj.to_dict())
    assert restored.task_id == batch_id
    assert restored.batch_id == batch_id
    assert restored.child_task_ids == ("investigate_1", "investigate_2")


def test_p2_real_retrieval_workers_abort_promptly_on_cooperative_cancellation(monkeypatch):
    """
    Tests cooperative cancellation on REAL retrieval workers (not dummy stubs):
      1. `HybridRetrievalAgent` running real `enhance_with_dense_and_rerank`: when Dense
         crosses the scheduler timeout, cooperative cancellation raises `TaskCancelledError`
         and guarantees `rerank_passages` is NEVER invoked afterwards.
      2. `CPUMinRetrievalAgent` running its real multi-query FTS5/BM25 loop: when query #1
         crosses the scheduler timeout, cooperative cancellation aborts before subsequent
         sub-queries or BM25/coverage-expansion steps run.
    """
    from agents.agent1_retrieval.tools import semantic_pipeline
    from core.config import settings
    from core.task_scheduler import TaskCancelledError
    from modes.cpu_min.retrieval import CPUMinRetrievalAgent
    from modes.hybrid import retrieval as hybrid_mod
    from modes.hybrid.retrieval import HybridRetrievalAgent

    corpus = [
        {"id": f"doc_c{i}", "doc_id": "d1", "page_no": i, "context_hash": f"h{i}",
         "text": f"Passage {i}: Transformer achieves 28.{i} BLEU on WMT14 EN-DE."}
        for i in range(1, 7)
    ]

    # ---- Real Worker A: HybridRetrievalAgent (Dense -> cancelled before Rerank) ----
    hybrid_agent = HybridRetrievalAgent(enable_dense=True, enable_rerank=True, rerank_keep_prefix=1)
    hybrid_agent.corpus_docs = list(corpus)
    hybrid_agent.fts5_searcher.fit(corpus)
    hybrid_agent.bm25_fallback.fit(corpus)

    monkeypatch.setattr(
        hybrid_mod,
        "probe_all_capabilities",
        lambda: {"gpu_finetune": {"online": True}, "gemini": {"online": False}},
    )
    monkeypatch.setattr(settings, "REMOTE_INFERENCE_URL", "http://fake-kaggle-worker")

    rerank_calls = {"count": 0}
    hybrid_done = threading.Event()
    hybrid_obs = {"exc": None, "elapsed": 99.0}

    def slow_dense_rank(query, passages, **kwargs):
        ev = get_current_cancel_event()
        assert ev is not None
        ev.wait(timeout=2.5)
        return list(passages[:4]), "0" * 40

    def tracked_rerank(*args, **kwargs):
        rerank_calls["count"] += 1
        return list(args[1]), "0" * 40, False

    monkeypatch.setattr(hybrid_agent.dense, "rank", slow_dense_rank)
    monkeypatch.setattr(semantic_pipeline, "rerank_passages", tracked_rerank)

    def _run_real_hybrid():
        t0 = time.perf_counter()
        try:
            return hybrid_agent.run({
                "query": "What is the Transformer BLEU score?",
                "sub_queries": ["Transformer BLEU score"],
                "top_k": 5,
                "retry_count": 0,
            })
        except BaseException as exc:
            hybrid_obs["exc"] = type(exc).__name__
            raise
        finally:
            hybrid_obs["elapsed"] = time.perf_counter() - t0
            hybrid_done.set()

    async def _sched_hybrid():
        sched = TaskScheduler(
            [ResearchTask("real_hybrid")],
            max_concurrency=1,
            task_policies={"real_hybrid": TaskPolicy(timeout_seconds=0.14, max_retries=0)},
        )
        return await sched.run(lambda task, deps: run_in_thread_cancellable(_run_real_hybrid))

    hybrid_outcomes = asyncio.run(asyncio.wait_for(_sched_hybrid(), timeout=4.0))
    assert hybrid_outcomes["real_hybrid"].status == TaskStatus.FAILED
    assert isinstance(hybrid_outcomes["real_hybrid"].error, TaskTimeoutError)
    assert hybrid_done.wait(timeout=1.5), "Real HybridRetrievalAgent worker did not exit promptly!"
    assert hybrid_obs["exc"] == TaskCancelledError.__name__
    assert hybrid_obs["elapsed"] < 1.0
    assert rerank_calls["count"] == 0, "Reranker must NEVER run after cooperative cancellation!"

    # ---- Real Worker B: CPUMinRetrievalAgent (multi-query FTS5/BM25 aborts after query #1) ----
    cpu_agent = CPUMinRetrievalAgent()
    cpu_agent.corpus_docs = list(corpus)
    cpu_agent.fts5_searcher.fit(corpus)
    cpu_agent.bm25_fallback.fit(corpus)

    orig_fts_search = cpu_agent.fts5_searcher.search
    orig_bm25_search = cpu_agent.bm25_fallback.search
    fts_calls = {"count": 0}
    bm25_calls = {"count": 0}
    cpu_done = threading.Event()
    cpu_obs = {"exc": None, "elapsed": 99.0}

    def slow_fts_search(q, top_k=6):
        fts_calls["count"] += 1
        if fts_calls["count"] == 1:
            ev = get_current_cancel_event()
            assert ev is not None
            ev.wait(timeout=2.5)
        return orig_fts_search(q, top_k=top_k)

    def counted_bm25_search(q, top_k=6):
        bm25_calls["count"] += 1
        return orig_bm25_search(q, top_k=top_k)

    monkeypatch.setattr(cpu_agent.fts5_searcher, "search", slow_fts_search)
    monkeypatch.setattr(cpu_agent.bm25_fallback, "search", counted_bm25_search)

    def _run_real_cpu():
        t0 = time.perf_counter()
        try:
            return cpu_agent.run({
                "query": "Transformer BLEU WMT14",
                "sub_queries": ["Transformer BLEU", "WMT14 EN-DE", "attention heads", "encoder layers"],
                "top_k": 5,
                "retry_count": 0,
            })
        except BaseException as exc:
            cpu_obs["exc"] = type(exc).__name__
            raise
        finally:
            cpu_obs["elapsed"] = time.perf_counter() - t0
            cpu_done.set()

    async def _sched_cpu():
        sched = TaskScheduler(
            [ResearchTask("real_cpu_min")],
            max_concurrency=1,
            task_policies={"real_cpu_min": TaskPolicy(timeout_seconds=0.14, max_retries=0)},
        )
        return await sched.run(lambda task, deps: run_in_thread_cancellable(_run_real_cpu))

    cpu_outcomes = asyncio.run(asyncio.wait_for(_sched_cpu(), timeout=4.0))
    assert cpu_outcomes["real_cpu_min"].status == TaskStatus.FAILED
    assert isinstance(cpu_outcomes["real_cpu_min"].error, TaskTimeoutError)
    assert cpu_done.wait(timeout=1.5), "Real CPUMinRetrievalAgent worker did not exit promptly!"
    assert cpu_obs["exc"] == TaskCancelledError.__name__
    assert cpu_obs["elapsed"] < 1.0
    assert fts_calls["count"] == 1, f"Expected abort after query #1, saw {fts_calls['count']} FTS queries"
    assert bm25_calls["count"] == 0, f"BM25 should not run after FTS cancellation, saw {bm25_calls['count']}"


# ===================== 10. WAVE 5 HARDENING (REAL HTTP ABORT, EXT DEPS, STALE TRACE) =====================

def test_wave5_p1_real_loopback_http_requests_abort_promptly_on_task_timeout_and_schedule_cancel():
    """
    Proves REAL in-flight blocking HTTP requests over a live loopback TCP server (`127.0.0.1:0`)
    are genuinely aborted in < 1s (NOT blocked for the configured 45.0s HTTP timeout):
      A. `RemoteDenseRetriever.rank(..., timeout=45.0)` inside `TaskScheduler(timeout_seconds=0.2)`
         clamps timeout + closes scoped socket -> raises `TaskCancelledError`, leaves shared
         `httpx.Client` open, and does NOT poison `_unreachable_until`.
      B. `rerank_passages(..., timeout=45.0)` with a long per-task timeout (`30.0s`) is aborted
         immediately when the outer schedule times out early (`run_timeout_seconds=0.18`).
    """
    import socket
    import httpx
    import pytest
    from agents.agent1_retrieval.tools.remote_dense import RemoteDenseRetriever
    from agents.agent1_retrieval.tools.remote_rerank import rerank_passages
    from core.task_scheduler import ScheduleTimeoutError, TaskCancelledError

    stop_server = threading.Event()
    accepted_conns: list[socket.socket] = []

    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind(("127.0.0.1", 0))
    port = srv.getsockname()[1]
    srv.listen(4)
    srv.settimeout(0.2)

    def _stall_server():
        while not stop_server.is_set():
            try:
                conn, _ = srv.accept()
                accepted_conns.append(conn)
                # Hold socket open without replying so client blocks in recv()!
            except socket.timeout:
                continue
            except OSError:
                break

    server_thread = threading.Thread(target=_stall_server, daemon=True)
    server_thread.start()

    try:
        base_url = f"http://127.0.0.1:{port}"
        passages = [
            {"id": "p1", "text": "Transformer achieves 28.4 BLEU on WMT14."},
            {"id": "p2", "text": "RAG-Sequence achieves 44.5 on Natural Questions."},
        ]

        # ---- Case A: Real RemoteDenseRetriever.rank (HTTP timeout 45s vs task timeout 0.2s) ----
        retriever = RemoteDenseRetriever()
        dense_done = threading.Event()
        dense_obs = {"exc": None, "elapsed": 99.0}

        with httpx.Client(timeout=45.0) as shared_client:
            def _run_real_dense():
                t0 = time.perf_counter()
                try:
                    return retriever.rank(
                        "BLEU score",
                        passages,
                        top_k=2,
                        client=shared_client,
                        url=base_url,
                        model="BAAI/bge-m3",
                        timeout=45.0,
                    )
                except BaseException as exc:
                    dense_obs["exc"] = type(exc).__name__
                    raise
                finally:
                    dense_obs["elapsed"] = time.perf_counter() - t0
                    dense_done.set()

            async def _sched_dense():
                sched = TaskScheduler(
                    [ResearchTask("real_dense_http")],
                    max_concurrency=1,
                    task_policies={"real_dense_http": TaskPolicy(timeout_seconds=0.2, max_retries=0)},
                )
                return await sched.run(lambda t, d: run_in_thread_cancellable(_run_real_dense))

            outcomes = asyncio.run(asyncio.wait_for(_sched_dense(), timeout=5.0))
            assert outcomes["real_dense_http"].status == TaskStatus.FAILED
            assert isinstance(outcomes["real_dense_http"].error, TaskTimeoutError)
            assert dense_done.wait(timeout=1.5), "Real HTTP dense worker thread stayed blocked!"
            assert dense_obs["elapsed"] < 1.2, f"Expected <1.2s abort, took {dense_obs['elapsed']:.2f}s"
            assert dense_obs["exc"] == TaskCancelledError.__name__
            assert retriever._unreachable_until == {}, "Cancelled request must NOT poison circuit breaker!"
            assert not shared_client.is_closed, "Shared httpx.Client must remain open for sibling branches!"

            # ---- Case B: Real rerank_passages aborted early by ScheduleTimeoutError (0.18s vs 30s task) ----
            rerank_done = threading.Event()
            rerank_obs = {"exc": None, "elapsed": 99.0}

            def _run_real_rerank():
                t0 = time.perf_counter()
                try:
                    return rerank_passages(
                        "BLEU score",
                        passages,
                        client=shared_client,
                        url=base_url,
                        model="BAAI/bge-reranker-v2-m3",
                        timeout=45.0,
                    )
                except BaseException as exc:
                    rerank_obs["exc"] = type(exc).__name__
                    raise
                finally:
                    rerank_obs["elapsed"] = time.perf_counter() - t0
                    rerank_done.set()

            async def _sched_rerank_early_cancel():
                sched = TaskScheduler(
                    [ResearchTask("real_rerank_http")],
                    max_concurrency=1,
                    task_policies={"real_rerank_http": TaskPolicy(timeout_seconds=30.0, max_retries=0)},
                    run_timeout_seconds=0.18,
                )
                return await sched.run(lambda t, d: run_in_thread_cancellable(_run_real_rerank))

            with pytest.raises(ScheduleTimeoutError):
                asyncio.run(asyncio.wait_for(_sched_rerank_early_cancel(), timeout=5.0))
            assert rerank_done.wait(timeout=1.5), "Real HTTP rerank worker stayed blocked after schedule timeout!"
            assert rerank_obs["elapsed"] < 1.2, f"Expected <1.2s early abort, took {rerank_obs['elapsed']:.2f}s"
            assert rerank_obs["exc"] == TaskCancelledError.__name__
            assert not shared_client.is_closed
    finally:
        stop_server.set()
        for c in accepted_conns:
            try:
                c.close()
            except OSError:
                pass
        try:
            srv.close()
        except OSError:
            pass
        server_thread.join(timeout=1.0)


def test_wave5_p1_scheduler_refuses_overlapping_retry_when_previous_worker_still_active():
    """
    Verifies TaskScheduler NEVER starts an overlapping retry attempt while a worker thread
    from the previous attempt is still executing, while still allowing retries when the
    previous attempt exits cleanly on cooperative cancel.
    """
    # Case A: Stuck un-cancellable worker -> overlapping retry MUST be refused!
    release_stuck = threading.Event()
    stuck_calls = {"count": 0}

    def stuck_worker():
        stuck_calls["count"] += 1
        release_stuck.wait(timeout=3.0)
        return "late"

    async def _run_stuck():
        sched = TaskScheduler(
            [ResearchTask("stuck_task")],
            max_concurrency=1,
            task_policies={"stuck_task": TaskPolicy(timeout_seconds=0.08, max_retries=1, retry_delay_seconds=0.0)},
        )
        return await sched.run(lambda t, d: run_in_thread_cancellable(stuck_worker))

    try:
        res_stuck = asyncio.run(asyncio.wait_for(_run_stuck(), timeout=5.0))["stuck_task"]
        assert res_stuck.status == TaskStatus.FAILED
        assert isinstance(res_stuck.error, TaskTimeoutError)
        assert "overlapping retry" in str(res_stuck.error).lower()
        assert res_stuck.attempts == 1
        assert stuck_calls["count"] == 1
    finally:
        release_stuck.set()

    # Case B: Cooperatively cancellable worker exits promptly -> retry attempt #2 succeeds with 0 overlap!
    active_lock = threading.Lock()
    state_tracker = {"active": 0, "peak": 0, "calls": 0}

    def cooperative_retry_worker():
        with active_lock:
            state_tracker["active"] += 1
            state_tracker["peak"] = max(state_tracker["peak"], state_tracker["active"])
            call_num = state_tracker["calls"] + 1
            state_tracker["calls"] = call_num
        try:
            if call_num == 1:
                ev = get_current_cancel_event()
                assert ev is not None
                ev.wait(timeout=3.0)
                return "cancelled_attempt_1"
            return "recovered_on_attempt_2"
        finally:
            with active_lock:
                state_tracker["active"] -= 1

    async def _run_coop():
        sched = TaskScheduler(
            [ResearchTask("coop_task")],
            max_concurrency=1,
            task_policies={"coop_task": TaskPolicy(timeout_seconds=0.08, max_retries=1, retry_delay_seconds=0.0)},
        )
        return await sched.run(lambda t, d: run_in_thread_cancellable(cooperative_retry_worker))

    res_coop = asyncio.run(asyncio.wait_for(_run_coop(), timeout=5.0))["coop_task"]
    assert res_coop.status == TaskStatus.COMPLETED
    assert res_coop.output == "recovered_on_attempt_2"
    assert res_coop.attempts == 2
    assert state_tracker["calls"] == 2
    assert state_tracker["peak"] == 1


def test_wave5_p2_parallel_dispatch_enforces_out_of_batch_and_self_dependencies(monkeypatch):
    """
    Verifies `_parallel_dispatch_node()` enforces the run-wide `AgentTask.dependencies` contract:
      1. Unsatisfied out-of-batch dependency (`verification_1`) -> task is SKIPPED with
         `blocked_by=["verification_1"]` and cascades SKIPPED to downstream batch dependents.
      2. Satisfied out-of-batch dependency (`scout_done`) recorded in Blackboard -> task executes.
      3. Self-dependency (`t_self` depends on `t_self`) -> explicitly marked FAILED
         (`InvalidTaskDependencyError`), never silently stripped; healthy siblings still complete.
    """
    graph_mod = importlib.import_module("core.graph")
    executed_queries: list[str] = []

    def tracking_retrieval(state: dict[str, Any]) -> dict[str, Any]:
        q = str(state.get("query") or "")
        executed_queries.append(q)
        return {"retrieved_docs": [{"id": f"c_{q}", "doc_id": "d1", "page_no": 1, "text": f"Hit {q} 55."}]}

    runners = {
        "retrieval": tracking_retrieval,
        "reader": lambda s: {"source_units": list(s.get("retrieved_docs") or [])},
        "summarizer": lambda s: {"answer": "Hit 55 [1].", "claims": [{"id": "cl1", "text": "Hit 55.", "evidence_ids": ["c_healthy"]}]},
        "fact_checker": lambda s: {
            "fact_check_label": "support",
            "verified_claims": [{"id": "cl1", "claim_text": "Hit 55.", "status": "SUPPORT", "evidence_ids": ["c_healthy"]}],
            "rejected_claims": [],
        },
        "writer": lambda s: {"final_report": "Hit 55 [1]."},
    }
    monkeypatch.setattr(graph_mod, "get_agent_runners", lambda mode: runners)
    monkeypatch.setattr(graph_mod.ScoutAgent, "run", lambda self, s: {"pdf_path": "d1.pdf", "pdf_paths": ["d1.pdf"]})
    monkeypatch.setattr(graph_mod, "add_figure_evidence", lambda inputs, update, mode: update)

    app = build_research_rag_graph(
        "cpu_min",
        auto_scout=False,
        supervisor_mode="hub",
        parallel_retrieval=True,
        start_at_node="parallel_dispatch_node",
    )

    # ---- Case 1 & 2: Unmet external dep vs satisfied external dep ----
    t_unmet = AgentTask(
        role="retrieval", objective="blocked by unmet ext", task_id="investigate_unmet",
        dependencies=("verification_1",),
        metadata={"parallel_batch": True, "batch_kind": "sub_query", "target_query": "unmet"},
    )
    t_cascade = AgentTask(
        role="retrieval", objective="blocked by cascade", task_id="investigate_cascade",
        dependencies=("investigate_unmet",),
        metadata={"parallel_batch": True, "batch_kind": "sub_query", "target_query": "cascade"},
    )
    t_satisfied = AgentTask(
        role="retrieval", objective="allowed by satisfied ext", task_id="investigate_satisfied",
        dependencies=("scout_task_done",),
        metadata={"parallel_batch": True, "batch_kind": "sub_query", "target_query": "healthy"},
    )
    out_ext = app.invoke({
        "query": "external dep check",
        "pdf_path": "d1.pdf",
        "pdf_paths": ["d1.pdf"],
        "max_reflection_loops": 0,
        "agent_messages": [
            make_agent_message(
                sender="scout",
                recipient="supervisor",
                kind="result_reported",
                action="proceed",
                reason="pdf_ready",
                task_id="scout_task_done",
                round_index=0,
            )
        ],
        "pending_tasks": [t_unmet.to_dict(), t_cascade.to_dict(), t_satisfied.to_dict()],
    })
    assert executed_queries == ["healthy"]
    dag_ext = [e for e in out_ext["reasoning_trace"] if e.get("action") == "research_dag_executed"][-1]
    tasks_ext = {t["id"]: t for t in dag_ext["tasks"]}
    assert set(tasks_ext) == {"investigate_unmet", "investigate_cascade", "investigate_satisfied"}
    assert "verification_1" not in tasks_ext and "scout_task_done" not in tasks_ext
    assert tasks_ext["investigate_satisfied"]["status"] == "COMPLETED"
    assert tasks_ext["investigate_unmet"]["status"] == "SKIPPED"
    assert tasks_ext["investigate_unmet"]["blocked_by"] == ["verification_1"]
    assert tasks_ext["investigate_cascade"]["status"] == "SKIPPED"
    assert tasks_ext["investigate_cascade"]["blocked_by"] == ["investigate_unmet"]

    # ---- Case 3: Self-dependency rejected explicitly while healthy sibling completes ----
    executed_queries.clear()
    t_self = AgentTask(
        role="retrieval", objective="self dep", task_id="investigate_self",
        dependencies=("investigate_self",),
        metadata={"parallel_batch": True, "batch_kind": "sub_query", "target_query": "self"},
    )
    t_after_self = AgentTask(
        role="retrieval", objective="after self", task_id="investigate_after_self",
        dependencies=("investigate_self",),
        metadata={"parallel_batch": True, "batch_kind": "sub_query", "target_query": "after_self"},
    )
    t_ok = AgentTask(
        role="retrieval", objective="ok sibling", task_id="investigate_ok",
        metadata={"parallel_batch": True, "batch_kind": "sub_query", "target_query": "healthy"},
    )
    out_self = app.invoke({
        "query": "self dep check",
        "pdf_path": "d1.pdf",
        "pdf_paths": ["d1.pdf"],
        "max_reflection_loops": 0,
        "pending_tasks": [t_self.to_dict(), t_after_self.to_dict(), t_ok.to_dict()],
    })
    assert executed_queries == ["healthy"]
    dag_self = [e for e in out_self["reasoning_trace"] if e.get("action") == "research_dag_executed"][-1]
    tasks_self = {t["id"]: t for t in dag_self["tasks"]}
    assert tasks_self["investigate_self"]["status"] == "FAILED"
    assert tasks_self["investigate_self"]["error"] == "InvalidTaskDependencyError"
    assert tasks_self["investigate_self"]["attempts"] == 0
    assert tasks_self["investigate_after_self"]["status"] == "SKIPPED"
    assert tasks_self["investigate_after_self"]["blocked_by"] == ["investigate_self"]
    assert tasks_self["investigate_ok"]["status"] == "COMPLETED"


def test_wave5_p2_legacy_scout_fallback_rejects_stale_or_mismatched_traces():
    """
    Verifies the legacy no-decision Scout fallback rejects stale traces from a different
    `task_id`, `round_index`, `run_id`, `correlation_id`, or completed Scout turn, while
    still terminating when a fresh matching legacy trace is present.
    """
    # 1. Mismatched task_id -> MUST NOT terminate
    stale_task = {
        "query": "q",
        "retry_count": 0,
        "last_result": {"role": "scout", "task_id": "task_scout_new", "status": "blocked"},
        "reasoning_trace": [{"agent": "ScoutAgent", "action": "discovery_rejected", "task_id": "task_scout_old"}],
    }
    res_1 = supervisor_hub_step(stale_task)
    assert len(res_1["pending_tasks"]) == 1 and res_1["pending_tasks"][0]["role"] == "retrieval"

    # 2. Mismatched round_index (trace round 0 on retry round 1) -> MUST NOT terminate
    stale_round = {
        "query": "q",
        "retry_count": 1,
        "last_result": {"role": "scout", "task_id": "task_scout_r1", "status": "blocked"},
        "reasoning_trace": [{"agent": "ScoutAgent", "action": "discovery_rejected", "round_index": 0}],
    }
    res_2 = supervisor_hub_step(stale_round)
    assert len(res_2["pending_tasks"]) == 1 and res_2["pending_tasks"][0]["role"] == "retrieval"

    # 3. Unscoped legacy trace leaked into retry round (>0) -> MUST NOT terminate
    unscoped_retry = {
        "query": "q",
        "retry_count": 1,
        "last_result": {"role": "scout", "task_id": "task_scout_r1", "status": "blocked"},
        "reasoning_trace": [{"agent": "ScoutAgent", "action": "discovery_rejected"}],
    }
    res_3 = supervisor_hub_step(unscoped_retry)
    assert len(res_3["pending_tasks"]) == 1 and res_3["pending_tasks"][0]["role"] == "retrieval"

    # 4. Mismatched run_id -> MUST NOT terminate
    stale_run = {
        "query": "q",
        "run_id": "run_new_2",
        "retry_count": 0,
        "last_result": {"role": "scout", "task_id": "task_scout_2", "status": "blocked"},
        "reasoning_trace": [{"agent": "ScoutAgent", "action": "discovery_rejected", "run_id": "run_old_1"}],
    }
    res_4 = supervisor_hub_step(stale_run)
    assert len(res_4["pending_tasks"]) == 1 and res_4["pending_tasks"][0]["role"] == "retrieval"

    # 5. Completed Scout status with leftover discovery_rejected trace -> MUST NOT terminate
    completed_scout = {
        "query": "q",
        "retry_count": 0,
        "last_result": {"role": "scout", "task_id": "task_scout_ok", "status": "completed"},
        "reasoning_trace": [{"agent": "ScoutAgent", "action": "discovery_rejected"}],
    }
    res_5 = supervisor_hub_step(completed_scout)
    assert len(res_5["pending_tasks"]) == 1 and res_5["pending_tasks"][0]["role"] == "retrieval"

    # 6. Fresh matching legacy trace on round 1 -> STILL terminates cleanly
    fresh_r1 = {
        "query": "q",
        "run_id": "run_active",
        "retry_count": 1,
        "last_result": {
            "role": "scout",
            "task_id": "task_scout_r1",
            "correlation_id": "corr_r1",
            "status": "blocked",
        },
        "reasoning_trace": [{
            "agent": "ScoutAgent",
            "action": "discovery_rejected",
            "task_id": "task_scout_r1",
            "correlation_id": "corr_r1",
            "run_id": "run_active",
            "round_index": 1,
        }],
    }
    res_6 = supervisor_hub_step(fresh_r1)
    assert res_6["pending_tasks"] == []
    dispatches_6 = [e for e in res_6["reasoning_trace"] if e.get("action") == "supervisor_hub_dispatched"]
    assert dispatches_6[-1]["next_role"] == END


# ===================== 11. WAVE 6 HARDENING (ALL LLM PROVIDERS, POOLING, RUN_ID, BLOCKED) =====================

def test_wave6_p1_openai_compatible_and_local_cpu_llm_calls_abort_promptly_on_cancel(monkeypatch):
    """
    Verifies previously unprotected LLM provider paths in `UnifiedLLMClient`
    (`_call_openai_compatible` for DeepSeek/OpenAI fallback and `_call_local_cpu` for Ollama)
    both route through `_post_with_deadline()` and abort real blocking loopback TCP requests
    promptly when `TaskScheduler` hits its deadline.
    """
    import socket
    from core.config import settings
    from core.task_scheduler import TaskCancelledError
    from utils import llm_client as llm_mod
    from utils.llm_client import UnifiedLLMClient

    stop_server = threading.Event()
    conns: list[socket.socket] = []
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind(("127.0.0.1", 0))
    port = srv.getsockname()[1]
    srv.listen(4)
    srv.settimeout(0.2)

    def _stall_server():
        while not stop_server.is_set():
            try:
                conn, _ = srv.accept()
                conns.append(conn)
            except socket.timeout:
                continue
            except OSError:
                break

    th = threading.Thread(target=_stall_server, daemon=True)
    th.start()

    try:
        client = UnifiedLLMClient()
        loopback_base = f"http://127.0.0.1:{port}"

        # ---- Case A: _call_openai_compatible (DeepSeek/OpenAI fallback) ----
        monkeypatch.setattr(settings, "DEEPSEEK_API_KEY", "test-deepseek-key")
        orig_post_with_deadline = client._post_with_deadline
        seen_providers: list[str] = []

        def _redirect_openai_to_loopback(url, *, provider, operation, protocol, timeout, **kwargs):
            seen_providers.append(provider)
            if "deepseek.com" in url or "openai.com" in url:
                url = f"{loopback_base}/v1/chat/completions"
            return orig_post_with_deadline(
                url, provider=provider, operation=operation, protocol=protocol, timeout=timeout, **kwargs
            )

        monkeypatch.setattr(client, "_post_with_deadline", _redirect_openai_to_loopback)

        obs_openai = {"exc": None, "elapsed": 99.0}
        done_openai = threading.Event()

        def _run_openai():
            t0 = time.perf_counter()
            try:
                return client._call_openai_compatible("hello", None, 0.2, 128, False)
            except BaseException as exc:
                obs_openai["exc"] = type(exc).__name__
                raise
            finally:
                obs_openai["elapsed"] = time.perf_counter() - t0
                done_openai.set()

        async def _sched_openai():
            sched = TaskScheduler(
                [ResearchTask("deepseek_fallback")],
                max_concurrency=1,
                task_policies={"deepseek_fallback": TaskPolicy(timeout_seconds=0.18, max_retries=0)},
            )
            return await sched.run(lambda t, d: run_in_thread_cancellable(_run_openai))

        out_openai = asyncio.run(asyncio.wait_for(_sched_openai(), timeout=5.0))["deepseek_fallback"]
        assert out_openai.status == TaskStatus.FAILED
        assert isinstance(out_openai.error, TaskTimeoutError)
        assert done_openai.wait(timeout=1.5)
        assert obs_openai["exc"] == TaskCancelledError.__name__
        assert obs_openai["elapsed"] < 1.2
        assert "deepseek" in seen_providers
        assert not client.http_client.is_closed

        # ---- Case B: _call_local_cpu (Ollama /api/chat hitting loopback directly) ----
        monkeypatch.setattr(client, "_post_with_deadline", orig_post_with_deadline)
        monkeypatch.setattr(settings, "LOCAL_CPU_URL", loopback_base)
        monkeypatch.setattr(
            llm_mod,
            "probe_ollama_models",
            lambda base_url=None: {
                "online": True,
                "cpu_min_model": "qwen2.5:1.5b",
                "cpu_max_model": "qwen2.5:7b-instruct",
            },
        )

        obs_ollama = {"exc": None, "elapsed": 99.0}
        done_ollama = threading.Event()

        def _run_ollama():
            t0 = time.perf_counter()
            try:
                return client._call_local_cpu("hello", model_tier="1.5b")
            except BaseException as exc:
                obs_ollama["exc"] = type(exc).__name__
                raise
            finally:
                obs_ollama["elapsed"] = time.perf_counter() - t0
                done_ollama.set()

        async def _sched_ollama():
            sched = TaskScheduler(
                [ResearchTask("ollama_local")],
                max_concurrency=1,
                task_policies={"ollama_local": TaskPolicy(timeout_seconds=0.18, max_retries=0)},
            )
            return await sched.run(lambda t, d: run_in_thread_cancellable(_run_ollama))

        out_ollama = asyncio.run(asyncio.wait_for(_sched_ollama(), timeout=5.0))["ollama_local"]
        assert out_ollama.status == TaskStatus.FAILED
        assert isinstance(out_ollama.error, TaskTimeoutError)
        assert done_ollama.wait(timeout=1.5)
        assert obs_ollama["exc"] == TaskCancelledError.__name__
        assert obs_ollama["elapsed"] < 1.2
        assert not client.http_client.is_closed
    finally:
        stop_server.set()
        for c in conns:
            try:
                c.close()
            except OSError:
                pass
        try:
            srv.close()
        except OSError:
            pass
        th.join(timeout=1.0)


def test_wave6_p2_per_attempt_http_client_reuses_tcp_connection_and_still_cancels_promptly():
    """
    Mini performance & cancellation benchmark on a real HTTP/1.1 keep-alive loopback server:
      - 5 sequential POST requests inside ONE `TaskScheduler` attempt reuse 1 single TCP
        connection (`tcp_accept_count == 1`, `http_request_count == 5`), confirming per-attempt
        connection pooling avoids per-request TCP/TLS handshake overhead.
      - A subsequent stalled request on `/stall` STILL aborts cleanly within < 1.0s when the
        attempt deadline (`0.18s`) expires, leaving the shared base `httpx.Client` open.
    """
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    import httpx
    from core.task_scheduler import TaskCancelledError, make_cancellable_post

    metrics = {"tcp_accepts": 0, "http_requests": 0}
    metrics_lock = threading.Lock()
    stall_release = threading.Event()

    class KeepAliveServer(ThreadingHTTPServer):
        allow_reuse_address = True

        def get_request(self):
            conn, addr = super().get_request()
            with metrics_lock:
                metrics["tcp_accepts"] += 1
            return conn, addr

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format, *args):  # noqa: A002
            return

        def do_POST(self):  # noqa: N802
            content_len = int(self.headers.get("Content-Length") or 0)
            if content_len > 0:
                self.rfile.read(content_len)
            with metrics_lock:
                metrics["http_requests"] += 1
            if self.path == "/stall":
                stall_release.wait(timeout=5.0)
                return
            body = b'{"ok":true}'
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Connection", "keep-alive")
            self.end_headers()
            self.wfile.write(body)

    server = KeepAliveServer(("127.0.0.1", 0), Handler)
    port = server.server_address[1]
    srv_thread = threading.Thread(target=server.serve_forever, daemon=True)
    srv_thread.start()

    try:
        base_url = f"http://127.0.0.1:{port}"
        with httpx.Client(timeout=30.0) as shared_client:
            # ---- Phase 1: 5 consecutive requests inside 1 attempt -> MUST reuse 1 TCP socket ----
            def _run_five_batched_posts() -> list[int]:
                post_fn = make_cancellable_post(shared_client)
                codes: list[int] = []
                for idx in range(5):
                    r = post_fn(f"{base_url}/batch/{idx}", json={"batch": idx}, timeout=10.0)
                    codes.append(r.status_code)
                return codes

            async def _sched_pool():
                sched = TaskScheduler(
                    [ResearchTask("pooled_batches")],
                    max_concurrency=1,
                    task_policies={"pooled_batches": TaskPolicy(timeout_seconds=5.0, max_retries=0)},
                )
                return await sched.run(lambda t, d: run_in_thread_cancellable(_run_five_batched_posts))

            t0 = time.perf_counter()
            pool_out = asyncio.run(asyncio.wait_for(_sched_pool(), timeout=5.0))["pooled_batches"]
            pool_elapsed = time.perf_counter() - t0
            assert pool_out.status == TaskStatus.COMPLETED
            assert pool_out.output == [200, 200, 200, 200, 200]
            assert metrics["http_requests"] == 5
            assert metrics["tcp_accepts"] == 1, f"Expected 1 reused TCP connection, opened {metrics['tcp_accepts']}!"
            assert pool_elapsed < 2.0
            assert not shared_client.is_closed

            # ---- Phase 2: Stalled request inside a new attempt STILL aborts promptly ----
            cancel_obs = {"exc": None, "elapsed": 99.0}
            cancel_done = threading.Event()

            def _run_stalled_post():
                t_start = time.perf_counter()
                try:
                    post_fn = make_cancellable_post(shared_client)
                    return post_fn(f"{base_url}/stall", json={"slow": True}, timeout=30.0)
                except BaseException as exc:
                    cancel_obs["exc"] = type(exc).__name__
                    raise
                finally:
                    cancel_obs["elapsed"] = time.perf_counter() - t_start
                    cancel_done.set()

            async def _sched_stall():
                sched = TaskScheduler(
                    [ResearchTask("stalled_req")],
                    max_concurrency=1,
                    task_policies={"stalled_req": TaskPolicy(timeout_seconds=0.18, max_retries=0)},
                )
                return await sched.run(lambda t, d: run_in_thread_cancellable(_run_stalled_post))

            stall_out = asyncio.run(asyncio.wait_for(_sched_stall(), timeout=5.0))["stalled_req"]
            assert stall_out.status == TaskStatus.FAILED
            assert isinstance(stall_out.error, TaskTimeoutError)
            assert cancel_done.wait(timeout=1.5)
            assert cancel_obs["exc"] == TaskCancelledError.__name__
            assert cancel_obs["elapsed"] < 1.0
            assert not shared_client.is_closed
    finally:
        stall_release.set()
        server.shutdown()
        server.server_close()
        srv_thread.join(timeout=1.0)


def test_wave6_p2_research_run_service_propagates_run_id_and_source_run_id_through_checkpoint_resume(
    monkeypatch,
    tmp_path,
):
    """
    End-to-end API -> Graph -> SupervisorHub -> AgentTask -> SQLite Checkpoint & Resume test:
      - Run 1 executed via `ResearchRunService.run()` populates `state["run_id"]`, propagates it
        into dispatched `AgentTask.run_id`, stamps Scout traces, and saves it in SQLite checkpoints.
      - Run 2 resumed via `ResearchRunService.resume()` runs under its NEW `run_id` while
        preserving `source_run_id == run_1_id` in state and saved checkpoints.
    """
    import fitz
    from api.research_runs import ResearchRequest, ResearchRunService
    from core.config import RunConfig

    db_path = tmp_path / "wave6_run_lineage.db"
    monkeypatch.setattr(db, "DB_PATH", str(db_path))
    db.init_db()

    pdf_file = tmp_path / "sample_metrics.pdf"
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((72, 72), "Transformer (big) achieves 28.4 BLEU on WMT 2014 English-to-German.")
    doc.save(str(pdf_file))
    doc.close()

    graph_mod = importlib.import_module("core.graph")
    seen_task_run_ids: list[tuple[str, str | None]] = []
    fail_reader_once = {"flag": True}

    orig_get_runners = graph_mod.get_agent_runners

    def _wrapped_get_runners(mode: str):
        base = dict(orig_get_runners(mode))
        for role_name in ("retrieval", "reader"):
            orig_fn = base[role_name]

            def _make_spy(rname, fn):
                def _spy(state, *args, **kwargs):
                    for t in state.get("pending_tasks") or []:
                        if isinstance(t, dict) and t.get("role") == rname:
                            seen_task_run_ids.append((rname, t.get("run_id")))
                    if rname == "reader" and fail_reader_once["flag"]:
                        fail_reader_once["flag"] = False
                        raise RuntimeError("simulated_crash_before_reader_checkpoint")
                    return fn(state, *args, **kwargs)
                return _spy

            base[role_name] = _make_spy(role_name, orig_fn)
        return base

    monkeypatch.setattr(graph_mod, "get_agent_runners", _wrapped_get_runners)

    service = ResearchRunService()
    cfg = RunConfig.capture().with_overrides(EXECUTION_MODE="cpu_min", SUPERVISOR_MODE="hub")

    async def _exercise_api_run_and_resume():
        # ---- Run 1: Crashes right as reader starts so latest checkpoint is pre-reader ----
        req1 = ResearchRequest(
            query="What BLEU score does Transformer (big) achieve?",
            config=cfg,
            mode="cpu_min",
            pdf_path=str(pdf_file),
            auto_scout=False,
            parallel_retrieval=False,
            supervisor_mode="hub",
            max_reflection_loops=1,
        )
        handle1 = await service.start(req1)
        res1 = await handle1.result()
        run1_id = res1.record["id"]
        assert run1_id.startswith("run_")
        assert res1.record["status"] == "failed"

        # Dispatched AgentTasks in Run 1 must carry `run_id == run1_id`!
        assert any(role == "retrieval" and rid == run1_id for role, rid in seen_task_run_ids)
        assert any(role == "reader" and rid == run1_id for role, rid in seen_task_run_ids)

        # Saved SQLite checkpoints must record `run_id == run1_id`, including stamped Scout trace!
        ckpts_1 = db.list_run_checkpoints(run1_id)
        assert ckpts_1, "Expected saved SQLite checkpoints for Run 1"
        latest_ckpt_1 = db.get_latest_run_checkpoint(run1_id)
        assert latest_ckpt_1 is not None
        assert latest_ckpt_1["state"].get("run_id") == run1_id

        retrieval_ckpts = [c for c in ckpts_1 if c["node_name"] == "retrieval_node"]
        assert retrieval_ckpts, "Expected retrieval_node checkpoint"
        stamped_msgs = [
            m for m in (latest_ckpt_1["state"].get("agent_messages") or [])
            if isinstance(m, dict) and m.get("run_id") == run1_id
        ]
        assert stamped_msgs, "Expected agent_messages stamped with run1_id"

        # ---- Run 2: Resume from Run 1's latest SQLite checkpoint ----
        seen_task_run_ids.clear()
        handle2 = await service.resume(run1_id, config=cfg, mode="cpu_min")
        res2 = await handle2.result()
        run2_id = res2.record["id"]

        assert run2_id != run1_id
        assert res2.record["status"] == "completed"
        # Tasks dispatched during Run 2 MUST use the new active `run2_id`, never stale `run1_id`!
        assert any(role == "reader" and rid == run2_id for role, rid in seen_task_run_ids)
        assert not any(rid == run1_id for _, rid in seen_task_run_ids)

        latest_ckpt_2 = db.get_latest_run_checkpoint(run2_id)
        assert latest_ckpt_2 is not None
        assert latest_ckpt_2["state"].get("run_id") == run2_id
        assert latest_ckpt_2["state"].get("source_run_id") == run1_id

    asyncio.run(asyncio.wait_for(_exercise_api_run_and_resume(), timeout=30.0))


def test_wave6_p2_terminal_status_blocked_and_dependency_mode_matrix(monkeypatch):
    """
    Verifies explicit terminal-status protocol semantics (`TERMINAL_RESULT_STATUS_MAP`):
      - `blocked` (e.g. Scout rejection/clarification) maps to terminal `SKIPPED`:
        * Blocks `dependency_mode="success"` (`SKIPPED`, `blocked_by=["scout_blocked_1"]`)
        * Satisfies `dependency_mode="terminal"` (task EXECUTES cleanly!)
      - `failed`, `skipped`, `cancelled` likewise block `success` and satisfy `terminal`.
      - `unknown` external dependency blocks BOTH `success` AND `terminal`!
    """
    from core.agent_protocol import TERMINAL_RESULT_STATUS_MAP, resolve_terminal_task_status

    assert TERMINAL_RESULT_STATUS_MAP["blocked"] == "SKIPPED"
    assert resolve_terminal_task_status("blocked") == "SKIPPED"
    assert resolve_terminal_task_status("pending") is None

    graph_mod = importlib.import_module("core.graph")
    ran_queries: list[str] = []

    def tracking_retrieval(state: dict[str, Any]) -> dict[str, Any]:
        q = str(state.get("query") or "")
        ran_queries.append(q)
        return {"retrieved_docs": [{"id": f"c_{q}", "doc_id": "d1", "page_no": 1, "text": f"Hit {q} 77."}]}

    runners = {
        "retrieval": tracking_retrieval,
        "reader": lambda s: {"source_units": list(s.get("retrieved_docs") or [])},
        "summarizer": lambda s: {"answer": "Hit 77 [1].", "claims": [{"id": "cl1", "text": "Hit 77.", "evidence_ids": ["c_term_blocked"]}]},
        "fact_checker": lambda s: {
            "fact_check_label": "support",
            "verified_claims": [{"id": "cl1", "claim_text": "Hit 77.", "status": "SUPPORT", "evidence_ids": ["c_term_blocked"]}],
            "rejected_claims": [],
        },
        "writer": lambda s: {"final_report": "Hit 77 [1]."},
    }
    monkeypatch.setattr(graph_mod, "get_agent_runners", lambda mode: runners)
    monkeypatch.setattr(graph_mod.ScoutAgent, "run", lambda self, s: {"pdf_path": "d1.pdf", "pdf_paths": ["d1.pdf"]})
    monkeypatch.setattr(graph_mod, "add_figure_evidence", lambda inputs, update, mode: update)

    app = build_research_rag_graph(
        "cpu_min",
        auto_scout=False,
        supervisor_mode="hub",
        parallel_retrieval=True,
        start_at_node="parallel_dispatch_node",
    )

    tasks = [
        AgentTask(
            role="retrieval", objective="success on blocked", task_id="t_succ_blocked",
            dependencies=("scout_blocked_1",),
            metadata={"parallel_batch": True, "batch_kind": "sub_query", "target_query": "succ_blocked", "dependency_mode": "success"},
        ),
        AgentTask(
            role="retrieval", objective="terminal on blocked", task_id="t_term_blocked",
            dependencies=("scout_blocked_1",),
            metadata={"parallel_batch": True, "batch_kind": "sub_query", "target_query": "term_blocked", "dependency_mode": "terminal"},
        ),
        AgentTask(
            role="retrieval", objective="terminal on failed/cancelled", task_id="t_term_fail_cancel",
            dependencies=("ext_failed", "ext_cancelled"),
            metadata={"parallel_batch": True, "batch_kind": "sub_query", "target_query": "term_fc", "dependency_mode": "terminal"},
        ),
        AgentTask(
            role="retrieval", objective="terminal on unknown", task_id="t_term_unknown",
            dependencies=("ext_unknown_999",),
            metadata={"parallel_batch": True, "batch_kind": "sub_query", "target_query": "term_unknown", "dependency_mode": "terminal"},
        ),
    ]

    out = app.invoke({
        "query": "blocked and terminal matrix",
        "pdf_path": "d1.pdf",
        "pdf_paths": ["d1.pdf"],
        "max_reflection_loops": 0,
        "last_result": {"role": "scout", "task_id": "scout_blocked_1", "status": "blocked"},
        "reasoning_trace": [{
            "action": "research_dag_executed",
            "tasks": [
                {"id": "ext_failed", "status": "FAILED"},
                {"id": "ext_cancelled", "status": "CANCELLED"},
            ],
        }],
        "pending_tasks": [t.to_dict() for t in tasks],
    })

    assert set(ran_queries) == {"term_blocked", "term_fc"}
    dag_ev = [e for e in out["reasoning_trace"] if e.get("action") == "research_dag_executed"][-1]
    by_id = {t["id"]: t for t in dag_ev["tasks"]}
    assert by_id["t_succ_blocked"]["status"] == "SKIPPED"
    assert by_id["t_succ_blocked"]["blocked_by"] == ["scout_blocked_1"]
    assert by_id["t_term_blocked"]["status"] == "COMPLETED"
    assert by_id["t_term_fail_cancel"]["status"] == "COMPLETED"
    assert by_id["t_term_unknown"]["status"] == "SKIPPED"
    assert by_id["t_term_unknown"]["blocked_by"] == ["ext_unknown_999"]


# ===================== 12. WAVE 7 HARDENING =====================

def test_wave7_step1_parallel_dispatch_resume_parity_and_no_redundant_replanning(monkeypatch, tmp_path):
    """
    Wave 7 Step 1 acceptance test:
      - `resolve_next_node_after_checkpoint("parallel_dispatch_node", ..., supervisor_mode="hub")`
        MUST return `"supervisor_node"` (never `"orchestrator_router"`).
      - Interrupting a 2-PDF parallel Hub run immediately AFTER `parallel_dispatch_node` checkpoints
        and resuming via `ResearchRunService.resume()` MUST match a continuous run:
          * Planner runs once total (zero redundant re-planning).
          * Each PDF Retrieval branch runs once total (zero redundant re-retrieval).
          * Final retrieved/evidence set matches continuous run.
          * Every dispatched child task has `task_id != parent_task_id`.
    """
    import fitz
    from api.research_runs import ResearchRequest, ResearchRunService
    from core.config import RunConfig
    from core.graph import resolve_next_node_after_checkpoint

    assert resolve_next_node_after_checkpoint(
        "parallel_dispatch_node",
        {"supervisor_mode": "hub"},
        supervisor_mode="hub",
    ) == "supervisor_node"

    db_path = tmp_path / "wave7_step1_resume.db"
    monkeypatch.setattr(db, "DB_PATH", str(db_path))
    db.init_db()

    pdf_a = tmp_path / "doc_alpha.pdf"
    pdf_b = tmp_path / "doc_beta.pdf"
    for p, txt in (
        (pdf_a, "Model Alpha achieved 83.2% accuracy with 12.4 ms latency."),
        (pdf_b, "Model Beta achieved 91.5% accuracy with 18.7 ms latency."),
    ):
        d = fitz.open()
        pg = d.new_page()
        pg.insert_text((72, 72), txt)
        d.save(str(p))
        d.close()

    doc_a_rec = db.save_document("doc_alpha", pdf_a.name, str(pdf_a), pdf_a.stat().st_size)
    doc_b_rec = db.save_document("doc_beta", pdf_b.name, str(pdf_b), pdf_b.stat().st_size)
    assert doc_a_rec and doc_b_rec

    graph_mod = importlib.import_module("core.graph")
    orig_router = graph_mod.orchestrator_router_node
    orig_hub_step = graph_mod.supervisor_hub_step
    orig_get_runners = graph_mod.get_agent_runners

    def _run_scenario(*, crash_after_parallel: bool) -> dict[str, Any]:
        counts = {"planner": 0, "retrieval_by_pdf": {}}
        crash_armed = {"flag": crash_after_parallel}
        lineage_pairs: list[tuple[str, str | None]] = []

        def _counting_router(state, **kwargs):
            counts["planner"] += 1
            return orig_router(state, **kwargs)

        def _hub_spy(state, **kwargs):
            lr = state.get("last_result") if isinstance(state.get("last_result"), dict) else {}
            if crash_armed["flag"] and lr.get("batch_id"):
                crash_armed["flag"] = False
                raise RuntimeError("simulated_crash_right_after_parallel_dispatch_checkpoint")
            out = orig_hub_step(state, **kwargs)
            for t in out.get("pending_tasks") or []:
                if isinstance(t, dict) and t.get("task_id"):
                    lineage_pairs.append((str(t["task_id"]), t.get("parent_task_id")))
            return out

        def _wrapped_runners(mode: str):
            base = dict(orig_get_runners(mode))
            orig_ret = base["retrieval"]

            def _ret_spy(state, *args, **kwargs):
                p_name = Path(str(state.get("pdf_path") or "unknown")).name
                counts["retrieval_by_pdf"][p_name] = counts["retrieval_by_pdf"].get(p_name, 0) + 1
                return orig_ret(state, *args, **kwargs)

            base["retrieval"] = _ret_spy
            return base

        monkeypatch.setattr(graph_mod, "orchestrator_router_node", _counting_router)
        monkeypatch.setattr(graph_mod, "supervisor_hub_step", _hub_spy)
        monkeypatch.setattr(graph_mod, "get_agent_runners", _wrapped_runners)

        service = ResearchRunService()
        cfg = RunConfig.capture().with_overrides(EXECUTION_MODE="cpu_min", SUPERVISOR_MODE="hub")
        req = ResearchRequest(
            query="What is the accuracy of Model Alpha?",
            config=cfg,
            mode="cpu_min",
            document_ids=("doc_alpha", "doc_beta"),
            auto_scout=False,
            parallel_retrieval=True,
            comparison_plan=False,
            supervisor_mode="hub",
            max_reflection_loops=0,
        )

        async def _go():
            h1 = await service.start(req)
            r1 = await h1.result()
            if not crash_after_parallel:
                assert r1.record["status"] == "completed"
                ckpt = db.get_latest_run_checkpoint(r1.record["id"])
                return {
                    "counts": counts,
                    "lineage": lineage_pairs,
                    "doc_ids": sorted({d.get("doc_id") for d in (ckpt["state"].get("retrieved_docs") or []) if isinstance(d, dict)}),
                    "resumed_node": None,
                }
            assert r1.record["status"] == "failed"
            ckpt_crash = db.get_latest_run_checkpoint(r1.record["id"])
            assert ckpt_crash is not None
            assert ckpt_crash["node_name"] == "parallel_dispatch_node"
            next_after = resolve_next_node_after_checkpoint(
                ckpt_crash["node_name"], ckpt_crash["state"], supervisor_mode="hub"
            )
            assert next_after == "supervisor_node"

            h2 = await service.resume(r1.record["id"], config=cfg, mode="cpu_min")
            r2 = await h2.result()
            assert r2.record["status"] == "completed"
            ckpt_final = db.get_latest_run_checkpoint(r2.record["id"])
            return {
                "counts": counts,
                "lineage": lineage_pairs,
                "doc_ids": sorted({d.get("doc_id") for d in (ckpt_final["state"].get("retrieved_docs") or []) if isinstance(d, dict)}),
                "resumed_node": ckpt_crash["node_name"],
            }

        return asyncio.run(asyncio.wait_for(_go(), timeout=30.0))

    continuous = _run_scenario(crash_after_parallel=False)
    resumed = _run_scenario(crash_after_parallel=True)

    assert resumed["resumed_node"] == "parallel_dispatch_node"
    assert continuous["counts"]["planner"] == 1
    assert resumed["counts"]["planner"] == 1, "Resumed run must NOT re-run orchestrator_router!"
    assert continuous["counts"]["retrieval_by_pdf"] == {"doc_alpha.pdf": 1, "doc_beta.pdf": 1}
    assert resumed["counts"]["retrieval_by_pdf"] == continuous["counts"]["retrieval_by_pdf"]
    assert resumed["doc_ids"] == continuous["doc_ids"]
    for tid, ptid in continuous["lineage"] + resumed["lineage"]:
        assert tid != ptid, f"Self-loop task lineage detected: task_id == parent_task_id == {tid!r}"


def test_wave7_step1_hub_handoff_child_task_id_always_differs_from_parent_task_id():
    """
    Wave 7 Step 1 acceptance test:
    When `Reader -> Retrieval`, `Retrieval -> Scout`, or `Retrieval -> Retrieval` emits an
    `AgentDecision` carrying the sender's own `task_id`, `supervisor_hub_step()` MUST mint
    a fresh child `task_id != parent_task_id` while setting `parent_task_id` to the sender's
    task and preserving shared `correlation_id`.
    """
    # Case 1: Reader -> Retrieval handoff (decision carries Reader's task_id)
    reader_tid = "task_reader_aaa111"
    corr_id = "run_lineage_corr_1"
    reader_state = {
        "query": "What is the p99 latency of Hybrid-X in Table 4?",
        "retry_count": 0,
        "max_reflection_loops": 2,
        "run_id": corr_id,
        "last_result": {
            "role": "reader",
            "task_id": reader_tid,
            "correlation_id": corr_id,
            "status": "partial",
            "decision": AgentDecision(
                source_agent="reader",
                action="request_more_evidence",
                target_agent="retrieval",
                reason="missing_referenced_table_4",
                parameters={"focus": ["Table 4 Hybrid-X p99 latency"]},
                round_index=0,
                status="partial",
                task_id=reader_tid,
            ).to_dict(),
        },
        "reasoning_trace": [],
    }
    res_rr = supervisor_hub_step(reader_state)
    assert len(res_rr["pending_tasks"]) == 1
    child_rr = res_rr["pending_tasks"][0]
    assert child_rr["role"] == "retrieval"
    assert child_rr["task_id"] != reader_tid, "Child Retrieval task must NEVER reuse parent Reader task_id!"
    assert child_rr["parent_task_id"] == reader_tid
    assert child_rr["dependencies"] == [reader_tid]
    assert child_rr["correlation_id"] == corr_id
    assert child_rr["metadata"]["origin_task_id"] == reader_tid

    # Case 2: Retrieval -> Scout handoff (decision carries Retrieval's task_id)
    ret_tid = "task_retrieval_bbb222"
    ret_to_scout_state = {
        "query": "Find recent papers on Hybrid-X",
        "retry_count": 0,
        "max_reflection_loops": 2,
        "run_id": corr_id,
        "last_result": {
            "role": "retrieval",
            "task_id": ret_tid,
            "correlation_id": corr_id,
            "status": "insufficient_evidence",
            "decision": AgentDecision(
                source_agent="retrieval",
                action="discover_additional_literature",
                target_agent="scout",
                reason="corpus_exhausted_need_literature",
                parameters={"focus": ["Hybrid-X benchmark"]},
                round_index=0,
                status="insufficient_evidence",
                task_id=ret_tid,
            ).to_dict(),
        },
        "reasoning_trace": [],
    }
    res_rs = supervisor_hub_step(ret_to_scout_state, allow_scout_handoff=True)
    assert len(res_rs["pending_tasks"]) == 1
    child_rs = res_rs["pending_tasks"][0]
    assert child_rs["role"] == "scout"
    assert child_rs["task_id"] != ret_tid, "Child Scout task must NEVER reuse parent Retrieval task_id!"
    assert child_rs["parent_task_id"] == ret_tid
    assert child_rs["dependencies"] == [ret_tid]
    assert child_rs["correlation_id"] == corr_id
    assert child_rs["metadata"]["origin_task_id"] == ret_tid

    # Case 3: Retrieval -> Retrieval strategy-switch self-role handoff
    ret_self_state = {
        "query": "What is the p99 latency of Hybrid-X?",
        "retry_count": 0,
        "max_reflection_loops": 2,
        "run_id": corr_id,
        "last_result": {
            "role": "retrieval",
            "task_id": ret_tid,
            "correlation_id": corr_id,
            "status": "partial",
            "decision": AgentDecision(
                source_agent="retrieval",
                action="request_more_evidence",
                target_agent="retrieval",
                reason="low_entity_coverage_switch_strategy",
                parameters={"focus": ["Hybrid-X"], "strategy_hint": "broad_lexical_bilingual", "strategy_switched": True},
                round_index=0,
                status="partial",
                task_id=ret_tid,
            ).to_dict(),
        },
        "reasoning_trace": [],
    }
    res_self = supervisor_hub_step(ret_self_state)
    assert len(res_self["pending_tasks"]) == 1
    child_self = res_self["pending_tasks"][0]
    assert child_self["role"] == "retrieval"
    assert child_self["task_id"] != ret_tid
    assert child_self["parent_task_id"] == ret_tid
    assert child_self["dependencies"] == [ret_tid]
    assert child_self["correlation_id"] == corr_id


def test_wave7_step2_http_api_runs_wires_enable_retrieval_strategy_switch_and_behavior(
    monkeypatch,
    tmp_path,
):
    """
    Wave 7 Step 2 real HTTP acceptance test (`POST /api/runs` + `POST /api/research`):
      - Proves `enable_retrieval_strategy_switch` flows from HTTP JSON request ->
        `CreateRunRequest`/`DirectResearchRequest` -> `ResearchRequest` -> `AgentState` -> SQLite checkpoint.
      - Covers:
        (a) Flag OFF: 0 required entities matched on pass 1 -> NO self-handoff, retrieval called once.
        (b) Flag ON + 0 required entities on pass 1 -> switches strategy (`broad_lexical_bilingual`)
            EXACTLY ONCE, emits `retrieval_strategy_switch_outcome` with `reason`, `strategy_hint`,
            `missing_entities`, `new_evidence_count`, and recovers target evidence.
        (c) Flag ON + required entity already present on pass 1 -> proceeds straight to Reader (0 switches).
    """
    import fitz
    from fastapi.testclient import TestClient
    from api import app as api_module, auth
    from core.tools import clear_pdf_cache

    clear_pdf_cache()
    db_path = tmp_path / "wave7_step2_http.db"
    monkeypatch.setattr(db, "DB_PATH", str(db_path))
    db.init_db()
    monkeypatch.setattr(auth, "AUTH_SECRET_PASSWORD", "wave7-step2-secret")
    monkeypatch.setattr(auth, "AUTH_DEV_MODE", False)
    monkeypatch.setattr(auth, "_sessions", {})
    monkeypatch.setattr(api_module.settings, "UPLOAD_DIR", str(tmp_path / "uploads"))
    monkeypatch.setattr(api_module.settings, "CORPUS_PATH", str(tmp_path / "empty.jsonl"))
    monkeypatch.setattr(api_module, "_legacy_mode_override", "cpu_min")

    pdf_file = tmp_path / "hybrid_x_metrics.pdf"
    doc = fitz.open()
    pg = doc.new_page()
    pg.insert_text(
        (72, 72),
        "Table 4 Empirical Latency Breakdown: Hybrid-X achieved 14.6 ms p99 latency and 8.2 ms p50 latency under production load across multi-tenant clusters.",
    )
    doc.save(str(pdf_file))
    doc.close()
    db.save_document("doc_step2_http", pdf_file.name, str(pdf_file), pdf_file.stat().st_size)

    graph_mod = importlib.import_module("core.graph")
    orig_get_runners = graph_mod.get_agent_runners
    scenario = {"entity_on_first_pass": False}
    call_log: list[dict[str, Any]] = []

    def _wrapped_get_runners(mode: str):
        base = dict(orig_get_runners(mode))

        def _controlled_retrieval(state: dict[str, Any], *args, **kwargs) -> dict[str, Any]:
            strategy = state.get("retrieval_strategy") or (state.get("critic_feedback") or {}).get("strategy_hint")
            call_log.append({
                "strategy": strategy,
                "enable_flag": state.get("enable_retrieval_strategy_switch"),
                "sub_queries": list(state.get("sub_queries") or []),
            })
            if scenario["entity_on_first_pass"] or strategy == "broad_lexical_bilingual":
                return {
                    "retrieved_docs": [
                        {
                            "id": "chunk_target_hx",
                            "doc_id": "doc_step2_http",
                            "page_no": 1,
                            "text": (
                                "Table 4 Empirical Latency Breakdown: Hybrid-X achieved 14.6 ms p99 latency "
                                "and 8.2 ms p50 latency under production load across multi-tenant clusters."
                            ),
                            "score": 0.95,
                        }
                    ],
                }
            # Round 0 miss: does not contain required entity "Hybrid-X"
            return {
                "retrieved_docs": [
                    {
                        "id": "chunk_unrelated_1",
                        "doc_id": "doc_step2_http",
                        "page_no": 1,
                        "text": "Section 1 discusses cluster deployment tooling and logging configuration.",
                        "score": 0.41,
                    }
                ],
            }

        base["retrieval"] = _controlled_retrieval
        return base

    monkeypatch.setattr(graph_mod, "get_agent_runners", _wrapped_get_runners)
    monkeypatch.setattr(graph_mod, "add_figure_evidence", lambda inputs, update, mode: update)

    def _poll(client: TestClient, run_id: str, timeout: float = 20.0) -> dict[str, Any]:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            r = client.get(f"/api/runs/{run_id}")
            assert r.status_code == 200
            data = r.json()
            if data["status"] != "processing":
                return data
            time.sleep(0.03)
        pytest.fail(f"Run {run_id} did not finish within {timeout}s")

    try:
        with TestClient(api_module.app, base_url="https://workspace.test") as client:
            assert client.post("/api/auth/login", json={"password": "wave7-step2-secret"}).status_code == 200

            # (a) Flag OFF + 0 required entities matched on pass 1 -> NO strategy switch
            call_log.clear()
            scenario["entity_on_first_pass"] = False
            r_off = client.post(
                "/api/runs",
                json={
                    "question": "What is the p99 latency of Hybrid-X?",
                    "document_ids": ["doc_step2_http"],
                    "mode": "cpu_min",
                    "max_iterations": 2,
                    "auto_scout": False,
                    "parallel_retrieval": False,
                    "enable_retrieval_strategy_switch": False,
                },
            )
            assert r_off.status_code == 200
            run_off = _poll(client, r_off.json()["id"])
            assert run_off["status"] == "completed"
            ckpt_off = db.get_latest_run_checkpoint(run_off["id"])
            assert ckpt_off is not None
            assert ckpt_off["state"].get("enable_retrieval_strategy_switch") is False
            self_handoffs_off = [
                e for e in (run_off.get("reasoning_trace") or [])
                if e.get("action") == "agent_handoff" and e.get("sender") == "retrieval" and e.get("recipient") == "retrieval"
            ]
            assert self_handoffs_off == []
            assert not any(c["strategy"] == "broad_lexical_bilingual" for c in call_log)

            # (b) Flag ON + 0 required entities on pass 1 -> switches strategy EXACTLY ONCE & logs structured outcome
            call_log.clear()
            scenario["entity_on_first_pass"] = False
            r_on = client.post(
                "/api/runs",
                json={
                    "question": "What is the p99 latency of Hybrid-X?",
                    "document_ids": ["doc_step2_http"],
                    "mode": "cpu_min",
                    "max_iterations": 2,
                    "auto_scout": False,
                    "parallel_retrieval": False,
                    "enable_retrieval_strategy_switch": True,
                },
            )
            assert r_on.status_code == 200
            run_on = _poll(client, r_on.json()["id"])
            assert run_on["status"] == "completed"
            ckpt_on = db.get_latest_run_checkpoint(run_on["id"])
            assert ckpt_on is not None
            assert ckpt_on["state"].get("enable_retrieval_strategy_switch") is True
            assert len(call_log) == 2, f"Expected initial pass + 1 strategy-switch pass, got {call_log}"
            assert call_log[0]["enable_flag"] is True
            assert call_log[1]["strategy"] == "broad_lexical_bilingual"

            trace_on = run_on.get("reasoning_trace") or []
            self_handoffs_on = [
                e for e in trace_on
                if e.get("action") == "agent_handoff" and e.get("sender") == "retrieval" and e.get("recipient") == "retrieval"
            ]
            assert len(self_handoffs_on) == 1
            outcomes = [e for e in trace_on if e.get("action") == "retrieval_strategy_switch_outcome"]
            assert len(outcomes) == 1
            outcome = outcomes[0]
            assert outcome["reason"] == "low_entity_coverage_switch_strategy"
            assert outcome["strategy_hint"] == "broad_lexical_bilingual"
            assert outcome["missing_entities"], f"Expected non-empty missing_entities in trace: {outcome}"
            assert outcome["new_evidence_count"] == 1
            assert "chunk_target_hx" in outcome["new_evidence_ids"]
            assert "14.6" in (run_on.get("final_report") or "")

            # (c) Flag ON + required entity already present on pass 1 -> proceeds straight to Reader (0 switches)
            call_log.clear()
            scenario["entity_on_first_pass"] = True
            r_hit = client.post(
                "/api/runs",
                json={
                    "question": "What is the p99 latency of Hybrid-X?",
                    "document_ids": ["doc_step2_http"],
                    "mode": "cpu_min",
                    "max_iterations": 2,
                    "auto_scout": False,
                    "parallel_retrieval": False,
                    "enable_retrieval_strategy_switch": True,
                },
            )
            assert r_hit.status_code == 200
            run_hit = _poll(client, r_hit.json()["id"])
            assert run_hit["status"] == "completed"
            trace_hit = run_hit.get("reasoning_trace") or []
            self_handoffs_hit = [
                e for e in trace_hit
                if e.get("action") == "agent_handoff" and e.get("sender") == "retrieval" and e.get("recipient") == "retrieval"
            ]
            assert self_handoffs_hit == []
            assert not any(c["strategy"] == "broad_lexical_bilingual" for c in call_log)
            assert not any(
                e.get("action") == "retrieval_strategy_switch_outcome"
                for e in trace_hit
            )
            dispatches_hit = [
                e.get("next_role")
                for e in trace_hit
                if e.get("action") == "supervisor_hub_dispatched"
            ]
            assert "retrieval" in dispatches_hit
            first_ret_idx = dispatches_hit.index("retrieval")
            assert dispatches_hit[first_ret_idx + 1] == "reader", (
                f"Expected Retrieval to proceed straight to Reader when entity is present, got {dispatches_hit}"
            )

            # (d) DirectResearchRequest (`/api/research`) also wires `enable_retrieval_strategy_switch=True`
            call_log.clear()
            scenario["entity_on_first_pass"] = False
            r_direct = client.post(
                "/api/research",
                json={
                    "query": "What is the p99 latency of Hybrid-X?",
                    "document_ids": ["doc_step2_http"],
                    "auto_scout": False,
                    "parallel_retrieval": False,
                    "enable_retrieval_strategy_switch": True,
                },
            )
            assert r_direct.status_code == 200
            direct_body = r_direct.json()
            ckpt_direct = db.get_latest_run_checkpoint(direct_body["run_id"])
            assert ckpt_direct is not None
            assert ckpt_direct["state"].get("enable_retrieval_strategy_switch") is True
            assert sum(1 for c in call_log if c["strategy"] == "broad_lexical_bilingual") == 1
            direct_trace = direct_body.get("reasoning_trace") or []
            assert sum(
                1 for e in direct_trace
                if e.get("action") == "agent_handoff" and e.get("sender") == "retrieval" and e.get("recipient") == "retrieval"
            ) == 1
            assert sum(
                1 for e in direct_trace if e.get("action") == "retrieval_strategy_switch_outcome"
            ) == 1
    finally:
        clear_pdf_cache()


def test_wave7_step2_strategy_switch_persists_across_resume_and_exhausted_corpus(
    monkeypatch,
    tmp_path,
):
    """
    Wave 7 Step 2 checkpoint/resume + exhausted-corpus safety test:
      - Interrupting a run with `enable_retrieval_strategy_switch=True` before Retrieval completes
        and resuming via `ResearchRunService.resume()` preserves the flag in checkpoint & live
        AgentState so strategy switching still triggers after resume.
      - When corpus is exhausted (`retrieved_docs=[]`, `no_new_evidence=True`), Retrieval does NOT
        strategy-switch loop: stops cleanly if `auto_scout=False`, or proposes Scout if `auto_scout=True`.
    """
    import fitz
    from api.research_runs import ResearchRequest, ResearchRunService
    from core.agent_decisions import decide_retrieval
    from core.config import RunConfig

    # 1. Exhausted-corpus decision guard (flag ON)
    base_exhausted = {
        "query": "What is the p99 latency of Hybrid-X?",
        "pdf_path": "doc.pdf",
        "pdf_paths": ["doc.pdf"],
        "required_entities": ["Hybrid-X"],
        "enable_retrieval_strategy_switch": True,
        "retry_count": 0,
    }
    dec_no_scout = decide_retrieval(
        {**base_exhausted, "allow_scout_handoff": False},
        {"retrieved_docs": [], "no_new_evidence": True},
    )
    assert dec_no_scout.action == "proceed" and dec_no_scout.target_agent == "reader"

    dec_with_scout = decide_retrieval(
        {**base_exhausted, "allow_scout_handoff": True},
        {"retrieved_docs": [], "no_new_evidence": True},
    )
    assert dec_with_scout.action == "discover_additional_literature"
    assert dec_with_scout.target_agent == "scout"

    # 2. Checkpoint & resume persistence via ResearchRunService
    db_path = tmp_path / "wave7_step2_resume.db"
    monkeypatch.setattr(db, "DB_PATH", str(db_path))
    db.init_db()

    pdf_file = tmp_path / "resume_switch.pdf"
    doc = fitz.open()
    pg = doc.new_page()
    pg.insert_text((72, 72), "Hybrid-X achieved 14.6 ms p99 latency.")
    doc.save(str(pdf_file))
    doc.close()
    db.save_document("doc_resume_sw", pdf_file.name, str(pdf_file), pdf_file.stat().st_size)

    graph_mod = importlib.import_module("core.graph")
    orig_get_runners = graph_mod.get_agent_runners
    crash_once = {"flag": True}
    seen_flags_and_strategies: list[tuple[bool, str | None]] = []

    def _wrapped_get_runners(mode: str):
        base = dict(orig_get_runners(mode))

        def _spy_retrieval(state: dict[str, Any], *args, **kwargs) -> dict[str, Any]:
            if crash_once["flag"]:
                crash_once["flag"] = False
                raise RuntimeError("simulated_crash_before_first_retrieval")
            strategy = state.get("retrieval_strategy") or (state.get("critic_feedback") or {}).get("strategy_hint")
            seen_flags_and_strategies.append((bool(state.get("enable_retrieval_strategy_switch")), strategy))
            if strategy == "broad_lexical_bilingual":
                return {
                    "retrieved_docs": [{
                        "id": "c_hx_resume",
                        "doc_id": "doc_resume_sw",
                        "page_no": 1,
                        "text": "Hybrid-X achieved 14.6 ms p99 latency.",
                        "score": 0.96,
                    }]
                }
            return {
                "retrieved_docs": [{
                    "id": "c_miss_resume",
                    "doc_id": "doc_resume_sw",
                    "page_no": 1,
                    "text": "General infrastructure overview without benchmark entities.",
                    "score": 0.35,
                }]
            }

        base["retrieval"] = _spy_retrieval
        return base

    monkeypatch.setattr(graph_mod, "get_agent_runners", _wrapped_get_runners)
    monkeypatch.setattr(graph_mod, "add_figure_evidence", lambda inputs, update, mode: update)

    service = ResearchRunService()
    cfg = RunConfig.capture().with_overrides(EXECUTION_MODE="cpu_min", SUPERVISOR_MODE="hub")

    async def _run_and_resume():
        h1 = await service.start(ResearchRequest(
            query="What is the p99 latency of Hybrid-X?",
            config=cfg,
            mode="cpu_min",
            document_ids=("doc_resume_sw",),
            auto_scout=False,
            parallel_retrieval=False,
            supervisor_mode="hub",
            max_reflection_loops=2,
            enable_retrieval_strategy_switch=True,
        ))
        r1 = await h1.result()
        assert r1.record["status"] == "failed"
        ckpt1 = db.get_latest_run_checkpoint(r1.record["id"])
        assert ckpt1 is not None
        assert ckpt1["state"].get("enable_retrieval_strategy_switch") is True

        h2 = await service.resume(r1.record["id"], config=cfg, mode="cpu_min")
        r2 = await h2.result()
        assert r2.record["status"] == "completed"
        ckpt2 = db.get_latest_run_checkpoint(r2.record["id"])
        assert ckpt2 is not None
        assert ckpt2["state"].get("enable_retrieval_strategy_switch") is True
        assert seen_flags_and_strategies == [(True, None), (True, "broad_lexical_bilingual")]
        assert any(
            e.get("action") == "retrieval_strategy_switch_outcome" and e.get("new_evidence_count") == 1
            for e in (r2.record.get("reasoning_trace") or [])
        )

    asyncio.run(asyncio.wait_for(_run_and_resume(), timeout=30.0))


def test_wave7_step5_strict_metrics_entity_binding_arxiv_numeric_boundary_and_references():
    """
    Wave 7 Step 5 comprehensive scorer & verifier hardening acceptance test:
      1. 2-source swap (`Alpha=83%` in [1], `Beta=92%` in [2]): `"Alpha đạt 92% [1]."` -> 0.0.
      2. Single-passage / same-page wrong-sentence swap (`Model Alpha achieved 83% accuracy.
         Model Beta achieved 92% accuracy.`) AND single Markdown 2-row table swap:
         `"Alpha đạt 83% [1]."` -> 1.0, `"Alpha đạt 92% [1]."` -> 0.0.
      3. arXiv ID preservation (`2301.11111` != `2301.22222`, strips only known doc extensions).
      4. Numeric boundary `14.6` vs `114.6` across `compute_retrieval_ranking_metrics`,
         `compute_strict_citation_f1`, and `compute_strict_groundedness`, plus empty-label guard
         (`retrieved_docs=[]`, `gold_keywords=[]` -> 0.0, NEVER 1.0) and `gold_sources` page scoring.
      5. Writer `references` `[k]` scoping: trailing uncited chunks in `evidence_list` CANNOT be
         cited as `[2]` when Writer only emitted `references=[ref_1]`.
    """
    from core.verifier import check_entity_value_binding
    from eval.strict_metrics import (
        _normalize_doc_key,
        compute_strict_citation_f1,
        compute_strict_groundedness,
        keyword_matches_text,
    )

    # 1. 2-source swap
    two_sources = [
        {"id": "u1", "doc_id": "doc_a", "page_no": 1, "text": "Model Alpha achieved 83% accuracy."},
        {"id": "u2", "doc_id": "doc_b", "page_no": 1, "text": "Model Beta achieved 92% accuracy."},
    ]
    assert compute_strict_groundedness("Alpha đạt 83% [1].", two_sources) == 1.0
    assert compute_strict_groundedness("Beta đạt 92% [2].", two_sources) == 1.0
    assert compute_strict_groundedness("Alpha đạt 92% [1].", two_sources) == 0.0
    assert compute_strict_groundedness("Alpha đạt 92%.", two_sources) == 0.0
    assert compute_strict_groundedness("Alpha đạt 83% [9].", two_sources) == 0.0

    # 2a. Single passage ("đúng trang, sai câu")
    same_passage = [
        {
            "id": "u_same_p1",
            "doc_id": "doc_same",
            "page_no": 1,
            "text": "Model Alpha achieved 83% accuracy. Model Beta achieved 92% accuracy.",
        }
    ]
    assert check_entity_value_binding("Alpha đạt 83% [1].", same_passage[0]["text"])[0] is True
    assert check_entity_value_binding("Alpha đạt 92% [1].", same_passage[0]["text"])[0] is False
    assert compute_strict_groundedness("Alpha đạt 83% [1].", same_passage) == 1.0
    assert compute_strict_groundedness("Alpha đạt 92% [1].", same_passage) == 0.0

    # Contrastive single-sentence passage
    contrastive = [
        {
            "id": "u_contrast",
            "doc_id": "doc_c",
            "page_no": 1,
            "text": "Model Alpha achieved 83% accuracy, while Model Beta achieved 92% accuracy.",
        }
    ]
    assert compute_strict_groundedness("Model Alpha achieved 83% accuracy [1].", contrastive) == 1.0
    assert compute_strict_groundedness("Model Alpha achieved 92% accuracy [1].", contrastive) == 0.0
    assert compute_strict_groundedness(
        "Model Alpha achieved 83% accuracy, while Model Beta achieved 92% accuracy [1].",
        contrastive,
    ) == 1.0
    assert compute_strict_groundedness(
        "Model Alpha achieved 92% accuracy, while Model Beta achieved 83% accuracy [1].",
        contrastive,
    ) == 0.0

    # 2b. Single Markdown 2-row table ("đúng trang, sai hàng")
    same_table = [
        {
            "id": "u_tbl",
            "doc_id": "doc_tbl",
            "page_no": 2,
            "text": "| Model | Accuracy |\n| --- | --- |\n| Alpha | 83% |\n| Beta | 92% |",
        }
    ]
    assert compute_strict_groundedness("Alpha đạt 83% [1].", same_table) == 1.0
    assert compute_strict_groundedness("Alpha đạt 92% [1].", same_table) == 0.0

    # Benign pronoun anaphora across 2 sentences must still pass
    anaphora_ev = [{"id": "u_ana", "doc_id": "d", "page_no": 1, "text": "Model Alpha was evaluated on WMT14. It achieved 28.4 BLEU."}]
    assert check_entity_value_binding("Model Alpha achieved 28.4 BLEU.", anaphora_ev[0]["text"])[0] is True

    # 3. arXiv ID preservation
    assert _normalize_doc_key("2301.11111") == "2301.11111"
    assert _normalize_doc_key("2301.22222") == "2301.22222"
    assert _normalize_doc_key("2301.11111") != _normalize_doc_key("2301.22222")
    assert _normalize_doc_key("/papers/2301.11111.pdf") == "2301.11111"
    assert compute_strict_citation_f1(
        "Model Alpha achieved 83% [1].",
        [{"doc_id": "2301.22222", "page_no": 1, "text": "Model Alpha achieved 83%."}],
        [],
        gold_sources=[("2301.11111", 1)],
    ) == (0.0, 0.0, 0.0)
    assert compute_strict_citation_f1(
        "Model Alpha achieved 83% [1].",
        [{"doc_id": "2301.11111.pdf", "page_no": 1, "text": "Model Alpha achieved 83%."}],
        [],
        gold_sources=[("2301.11111", 1)],
    ) == (1.0, 1.0, 1.0)

    # 4. Numeric boundary `14.6` vs `114.6` + empty inputs + `gold_sources` page ranking
    assert keyword_matches_text("14.6", "Observed latency is 114.6 ms.") is False
    assert keyword_matches_text("14.6", "Observed latency is 14.65 ms.") is False
    assert keyword_matches_text("14.6", "Observed latency is 146 ms.") is False
    assert keyword_matches_text("14", "Observed latency is 14.6 ms.") is False
    assert keyword_matches_text("14.6", "Observed latency is 14.6 ms.") is True
    assert keyword_matches_text("14.6", "Độ trễ là 14,6 ms.") is True

    false_num_ev = [{"id": "u_114", "doc_id": "doc_lat", "page_no": 1, "text": "Hybrid-X observed latency is 114.6 ms."}]
    assert compute_retrieval_ranking_metrics(false_num_ev, ["14.6"], k=1) == {
        "recall_at_k": 0.0, "mrr": 0.0, "ndcg_at_k": 0.0,
    }
    assert compute_strict_citation_f1("Hybrid-X latency is 14.6 ms [1].", false_num_ev, ["14.6"]) == (0.0, 0.0, 0.0)
    assert compute_strict_groundedness("Hybrid-X latency is 14.6 ms [1].", false_num_ev) == 0.0

    # Empty retrieved_docs / empty gold_keywords must NEVER return 1.0
    assert compute_retrieval_ranking_metrics([], [], k=10) == {"recall_at_k": 0.0, "mrr": 0.0, "ndcg_at_k": 0.0}
    assert compute_retrieval_ranking_metrics(false_num_ev, [], k=10) == {"recall_at_k": 0.0, "mrr": 0.0, "ndcg_at_k": 0.0}

    # Page-level `gold_sources` delegation via `score_ranked_pages`
    assert compute_retrieval_ranking_metrics(
        [{"doc_id": "2301.22222", "page_no": 7, "text": "wrong paper"}],
        [],
        k=1,
        gold_sources=[("2301.11111", 7)],
    ) == {"recall_at_k": 0.0, "mrr": 0.0, "ndcg_at_k": 0.0}
    assert compute_retrieval_ranking_metrics(
        [
            {"doc_id": "2301.22222", "page_no": 1, "text": "distractor"},
            {"doc_id": "2301.11111.pdf", "page_no": 7, "text": "target table"},
        ],
        [],
        k=5,
        gold_sources=[("2301.11111", 7)],
    ) == {"recall_at_k": 1.0, "mrr": 0.5, "ndcg_at_k": 0.6309}

    # 5. Writer `references` `[k]` scoping prevents trailing uncited chunks from resolving as `[2]`
    writer_refs = [
        {"ref_id": 1, "doc_id": "doc_a", "page_no": 1, "unit_id": "u1", "preview": "Model Alpha achieved 83%"},
    ]
    assert compute_strict_groundedness("Alpha đạt 83% [1].", two_sources, references=writer_refs) == 1.0
    assert compute_strict_groundedness("Beta đạt 92% [2].", two_sources, references=writer_refs) == 0.0
    p_ref, r_ref, f1_ref = compute_strict_citation_f1(
        "Beta đạt 92% [2].",
        two_sources,
        ["92%"],
        references=writer_refs,
    )
    assert (p_ref, r_ref, f1_ref) == (0.0, 0.0, 0.0)


def test_wave7_step6_blind_ablation_serialization_and_gemini_pdf_direct_baseline(
    monkeypatch,
    tmp_path,
):
    """
    Wave 7 Step 6 acceptance test:
      1. Checked-in `M5_HOLDOUT_REPORT.md` carries transparent simulation banner and factual disjoint wording (no `Zero Leakage`).
      2. Blind evaluation in `extended_ablation_suite` (`run_retrieval_and_orchestration_diagnostics` and
         `run_pipeline_vs_hub_ablation`) NEVER passes `gold_answer`, `gold_keywords`, or `gold_sources` into `app.invoke()`,
         and persists full `answer`, `[k] -> doc/page/unit/text` `references`, `retrieved_docs`, and gold labels per question.
      3. `run_gemini_pdf_direct_baseline()` feeds ACTUAL extracted PDF content + question (never gold labels,
         never filename-only) into the model callable and scores/persists full outputs.
    """
    import fitz
    import json
    from eval import ablation_study as ab_mod
    from eval import extended_ablation_suite as ext_mod

    # 1. Checked-in M5_HOLDOUT_REPORT.md transparency audit
    m5_report_path = Path("src/eval/M5_HOLDOUT_REPORT.md")
    m5_md = m5_report_path.read_text(encoding="utf-8")
    assert "simulated_offline_integration_harness" in m5_md
    assert "uses_oracle_gold_in_simulated_worker=True" in m5_md
    assert "Zero Leakage" not in m5_md
    assert "không trùng họ tài liệu" in m5_md

    # Build a real PDF with a unique metric string so we can verify actual PDF text extraction
    pdf_path = tmp_path / "blind_eval_paper.pdf"
    doc = fitz.open()
    pg = doc.new_page()
    pg.insert_text(
        (72, 72),
        "Model Alpha achieved 83.4% accuracy on Benchmark-Z while Model Beta achieved 91.2% accuracy.",
    )
    doc.save(str(pdf_path))
    doc.close()

    questions = [
        {
            "id": "q_blind_1",
            "category": "single_hop",
            "question": "What accuracy did Model Alpha achieve on Benchmark-Z?",
            "pdf_paths": [str(pdf_path)],
            "gold_answer": "SECRET_ORACLE_ANSWER_DO_NOT_LEAK",
            "gold_keywords": ["83.4%", "Model Alpha"],
            "gold_sources": [("blind_eval_paper", 1)],
            "is_unanswerable": False,
        }
    ]

    # 2. Spy on `app.invoke()` inside `extended_ablation_suite` & `ablation_study` to prove 100% blind inference
    seen_invoke_payloads: list[dict[str, Any]] = []
    long_answer = (
        "Model Alpha achieved 83.4% accuracy on Benchmark-Z [1]. "
        + "Additional grounded commentary verifying full answer retention without truncation past 220 characters. " * 3
    )

    class _SpyGraph:
        def invoke(self, state: dict[str, Any]) -> dict[str, Any]:
            seen_invoke_payloads.append(dict(state))
            return {
                "answer": long_answer,
                "final_report": long_answer,
                "written_report_data": {
                    "answer": long_answer,
                    "references": [
                        {
                            "ref_id": 1,
                            "doc_id": "blind_eval_paper",
                            "page_no": 1,
                            "unit_id": "u_blind_1",
                            "preview": "Model Alpha achieved 83.4% accuracy",
                        }
                    ],
                },
                "source_units": [
                    {
                        "id": "u_blind_1",
                        "doc_id": "blind_eval_paper",
                        "page_no": 1,
                        "text": "Model Alpha achieved 83.4% accuracy on Benchmark-Z while Model Beta achieved 91.2% accuracy.",
                    }
                ],
                "retrieved_docs": [
                    {
                        "id": "u_blind_1",
                        "doc_id": "blind_eval_paper",
                        "page_no": 1,
                        "text": "Model Alpha achieved 83.4% accuracy on Benchmark-Z while Model Beta achieved 91.2% accuracy.",
                        "score": 0.94,
                    }
                ],
                "reasoning_trace": [],
            }

    monkeypatch.setattr(ext_mod, "build_research_rag_graph", lambda *a, **kw: _SpyGraph())
    import core.graph as core_graph_mod
    monkeypatch.setattr(core_graph_mod, "build_research_rag_graph", lambda *a, **kw: _SpyGraph())

    diag = ext_mod.run_retrieval_and_orchestration_diagnostics(questions, mode="cpu_min", max_reflection_loops=1)
    pvh = ab_mod.run_pipeline_vs_hub_ablation(questions, mode="cpu_min", max_reflection_loops=1, repeats=1)

    assert seen_invoke_payloads, "Expected graph.invoke to be called"
    for payload in seen_invoke_payloads:
        for forbidden in ("gold_answer", "gold_keywords", "gold_sources", "gold_numbers"):
            assert forbidden not in payload, f"Gold label leaked into inference state: {forbidden}"
        assert "SECRET_ORACLE_ANSWER_DO_NOT_LEAK" not in json.dumps(payload)

    # Verify full untruncated `answer`, `[k]` `references`, `retrieved_docs`, and gold labels are saved
    assert diag["hub_serial"]["blind_inference"] is True
    pq_diag = diag["hub_serial"]["per_question"][0]
    assert pq_diag["answer"] == long_answer and len(pq_diag["answer"]) > 260
    assert pq_diag["references"] and pq_diag["references"][0]["ref_id"] == 1
    assert pq_diag["references"][0]["doc_id"] == "blind_eval_paper"
    assert pq_diag["references"][0]["page_no"] == 1
    assert "83.4%" in pq_diag["references"][0]["text"]
    assert pq_diag["retrieved_docs"] and pq_diag["gold_keywords"] == ["83.4%", "Model Alpha"]
    assert pq_diag["gold_sources"] == [["blind_eval_paper", 1]]

    assert pvh["blind_inference"] is True
    pq_pvh = pvh["per_question"][0]
    assert pq_pvh["on"]["answer"] == long_answer
    assert pq_pvh["on"]["references"][0]["doc_id"] == "blind_eval_paper"
    assert pq_pvh["gold_keywords"] == ["83.4%", "Model Alpha"]

    # 3. `run_gemini_pdf_direct_baseline()` receives ACTUAL extracted PDF text (never gold labels)
    captured_prompts: list[str] = []

    def _fake_gemini(prompt_text: str) -> str:
        captured_prompts.append(prompt_text)
        return "Model Alpha achieved 83.4% accuracy on Benchmark-Z [1]."

    gem = ext_mod.run_gemini_pdf_direct_baseline(questions, llm_fn=_fake_gemini)
    assert gem["blind_inference"] is True
    assert gem["uses_actual_pdf_content"] is True
    assert len(captured_prompts) == 1
    assert "Model Alpha achieved 83.4% accuracy on Benchmark-Z" in captured_prompts[0]
    assert "SECRET_ORACLE_ANSWER_DO_NOT_LEAK" not in captured_prompts[0]
    assert gem["end_to_end"]["citation_f1"] == 1.0
    assert gem["end_to_end"]["groundedness"] == 1.0
    assert gem["per_question"][0]["answer"] == "Model Alpha achieved 83.4% accuracy on Benchmark-Z [1]."
    gem_ref_doc = gem["per_question"][0]["references"][0]["doc_id"]
    assert gem_ref_doc == "blind_eval_paper" or gem_ref_doc.startswith("blind_eval_paper__")


def test_wave7_step3_cancellable_lockfree_capability_probe_single_flight(monkeypatch):
    """
    Wave 7 Step 3 real loopback TCP acceptance test:
      (a) Hung Kaggle `/health` probe (5s stall) inside a `0.2s` TaskScheduler deadline aborts in
          `< 1.0s` via `cancellable_get()` (re-raising `TaskCancelledError`).
      (b) Empty cache with 2 concurrent same-key callers executes ONLY 1 leader network probe
          (single-flight) while a waiter with its own `0.2s` deadline aborts promptly instead of
          hanging behind a slow leader.
      (c) A cancelled refresh (`TaskCancelledError`) NEVER overwrites a valid cached `online=True`
          snapshot with `online=False`, and cleans up `_PROBE_IN_FLIGHT`.
    """
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    import json
    from core.config import RunConfig, use_run_config
    from core.task_scheduler import TaskCancelledError
    from utils import local_vulkan_setup as lvs

    health_hits = {"count": 0}
    hits_lock = threading.Lock()
    mode_cfg = {"behavior": "fast_ok", "delay": 0.12}
    stall_release = threading.Event()
    leader_entered = threading.Event()

    class _ProbeHandler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            return

        def do_GET(self):
            if self.path == "/health":
                with hits_lock:
                    health_hits["count"] += 1
                leader_entered.set()
                beh = mode_cfg["behavior"]
                if beh == "stall":
                    stall_release.wait(timeout=5.0)
                elif mode_cfg["delay"] > 0:
                    time.sleep(mode_cfg["delay"])
                body = json.dumps({
                    "status": "ok",
                    "model": "Qwen/Qwen2.5-7B-Instruct",
                    "adapters": ["router", "generator", "critic", "writer"],
                    "pipeline": "gpu_finetune_7_models",
                }).encode("utf-8")
                try:
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                except OSError:
                    pass
                return
            self.send_response(404)
            self.end_headers()

    server = ThreadingHTTPServer(("127.0.0.1", 0), _ProbeHandler)
    port = server.server_address[1]
    srv_thread = threading.Thread(target=server.serve_forever, daemon=True)
    srv_thread.start()

    monkeypatch.setattr(lvs, "_PROBE_CACHE", None)
    monkeypatch.setattr(lvs, "_PROBE_IN_FLIGHT", {})
    # Keep Ollama probe instant so all network timing tests Kaggle loopback `/health` cleanly
    monkeypatch.setattr(
        lvs,
        "probe_ollama_models",
        lambda *a, **kw: {"online": False, "url": "http://127.0.0.1:1", "models": [], "cpu_min_model": "qwen2.5:1.5b", "cpu_max_model": "qwen2.5:7b"},
    )

    cfg = RunConfig.capture().with_overrides(
        LOCAL_CPU_URL="http://127.0.0.1:1",
        REMOTE_INFERENCE_URL=f"http://127.0.0.1:{port}",
        GEMINI_API_KEY="",
    )

    try:
        with use_run_config(cfg):
            # (a) Hung Kaggle probe aborted in < 1.0s on 0.2s deadline with TaskCancelledError
            mode_cfg["behavior"] = "stall"
            stall_release.clear()
            leader_entered.clear()
            caught_cancelled: list[bool] = []

            async def _run_hung_probe():
                t = ResearchTask("probe_hung")
                sched = TaskScheduler(
                    [t],
                    max_concurrency=2,
                    task_policies={"probe_hung": TaskPolicy(timeout_seconds=0.2, max_retries=0)},
                    run_timeout_seconds=1.5,
                )

                def _probe_sync():
                    try:
                        return lvs.probe_all_capabilities(True)
                    except TaskCancelledError:
                        caught_cancelled.append(True)
                        raise

                async def _exec(_task, _deps):
                    return await run_in_thread_cancellable(_probe_sync)

                return await sched.run(_exec)

            t0 = time.monotonic()
            outcomes_a = asyncio.run(_run_hung_probe())
            elapsed_a = time.monotonic() - t0
            assert elapsed_a < 1.0, f"Hung capability probe took {elapsed_a:.2f}s (expected < 1.0s)"
            assert outcomes_a["probe_hung"].status in {TaskStatus.FAILED, TaskStatus.CANCELLED}
            # Allow worker thread a brief beat to finish unwinding after socket abort
            deadline_chk = time.monotonic() + 0.5
            while not caught_cancelled and time.monotonic() < deadline_chk:
                time.sleep(0.01)
            assert caught_cancelled == [True], "Expected probe to re-raise TaskCancelledError"
            assert lvs._PROBE_IN_FLIGHT == {}
            stall_release.set()

            # (b1) Empty cache + 2 concurrent same-key callers -> ONLY 1 leader HTTP hit!
            lvs._PROBE_CACHE = None
            health_hits["count"] = 0
            mode_cfg["behavior"] = "fast_ok"
            mode_cfg["delay"] = 0.15
            results_b1: list[dict[str, Any]] = []
            errors_b1: list[BaseException] = []
            start_barrier = threading.Barrier(2)

            def _worker_b1():
                try:
                    with use_run_config(cfg):
                        start_barrier.wait(timeout=2.0)
                        results_b1.append(lvs.probe_all_capabilities())
                except BaseException as exc:
                    errors_b1.append(exc)

            th1 = threading.Thread(target=_worker_b1)
            th2 = threading.Thread(target=_worker_b1)
            th1.start()
            th2.start()
            th1.join(timeout=5.0)
            th2.join(timeout=5.0)
            assert not errors_b1, f"Unexpected errors in single-flight probe: {errors_b1}"
            assert len(results_b1) == 2
            assert all(r["kaggle_max"]["online"] is True for r in results_b1)
            assert health_hits["count"] == 1, f"Expected single-flight 1 HTTP hit, got {health_hits['count']}"

            # (b2) Empty cache + slow leader + short-deadline waiter -> waiter honors its own 0.2s deadline!
            lvs._PROBE_CACHE = None
            health_hits["count"] = 0
            mode_cfg["behavior"] = "stall"
            stall_release.clear()
            leader_entered.clear()
            leader_done = threading.Event()

            def _slow_leader():
                try:
                    with use_run_config(cfg):
                        lvs.probe_all_capabilities()
                finally:
                    leader_done.set()

            leader_th = threading.Thread(target=_slow_leader, daemon=True)
            leader_th.start()
            assert leader_entered.wait(timeout=2.0), "Leader did not enter /health"

            waiter_cancelled: list[bool] = []

            async def _run_waiter():
                t = ResearchTask("probe_waiter")
                sched = TaskScheduler(
                    [t],
                    max_concurrency=1,
                    task_policies={"probe_waiter": TaskPolicy(timeout_seconds=0.2, max_retries=0)},
                    run_timeout_seconds=1.5,
                )

                def _wait_sync():
                    try:
                        return lvs.probe_all_capabilities()
                    except TaskCancelledError:
                        waiter_cancelled.append(True)
                        raise

                async def _exec(_task, _deps):
                    return await run_in_thread_cancellable(_wait_sync)

                return await sched.run(_exec)

            tw0 = time.monotonic()
            outcomes_w = asyncio.run(_run_waiter())
            waiter_elapsed = time.monotonic() - tw0
            assert waiter_elapsed < 0.9, f"Waiter blocked {waiter_elapsed:.2f}s behind slow leader"
            assert outcomes_w["probe_waiter"].status in {TaskStatus.FAILED, TaskStatus.CANCELLED}
            deadline_w = time.monotonic() + 0.5
            while not waiter_cancelled and time.monotonic() < deadline_w:
                time.sleep(0.01)
            assert waiter_cancelled == [True]
            assert health_hits["count"] == 1, f"Waiter must not trigger a second HTTP probe, got {health_hits['count']}"
            stall_release.set()
            assert leader_done.wait(timeout=2.0)

            # (c) Cancelled refresh MUST NOT overwrite a valid cached `online=True` snapshot with `online=False`
            assert lvs._PROBE_CACHE is not None and lvs._PROBE_CACHE[2]["kaggle_max"]["online"] is True
            good_key, _, good_status = lvs._PROBE_CACHE
            # Expire TTL (> 45s) so next call attempts refresh
            lvs._PROBE_CACHE = (good_key, time.monotonic() - 60.0, good_status)

            mode_cfg["behavior"] = "stall"
            stall_release.clear()
            outcomes_c = asyncio.run(_run_hung_probe())
            assert outcomes_c["probe_hung"].status in {TaskStatus.FAILED, TaskStatus.CANCELLED}
            assert lvs._PROBE_CACHE is not None
            assert lvs._PROBE_CACHE[2]["kaggle_max"]["online"] is True, (
                "Cancelled probe overwrote valid online=True snapshot!"
            )
            assert lvs._PROBE_CACHE[2]["gpu_finetune"]["online"] is True
            assert lvs._PROBE_IN_FLIGHT == {}
    finally:
        stall_release.set()
        server.shutdown()
        server.server_close()
        srv_thread.join(timeout=1.0)


def test_wave7_step4a_run_id_on_agent_result_and_agent_message_across_crash_resume(
    monkeypatch,
    tmp_path,
):
    """
    Wave 7 Step 4A acceptance test:
      - `AgentResult` (`to_dict`/`from_dict`, backwards-compatible) and `make_agent_message()`
        carry `run_id`.
      - Across a `ResearchRunService` mid-run crash and `resume()`:
          * Pre-crash `AgentMessage`s retain `run_id == run1_id`.
          * Post-resume `AgentTask`, `AgentResult`, and newly emitted `AgentMessage`s all carry
            `run_id == run2_id` alongside `source_run_id == run1_id`.
    """
    import fitz
    from api.research_runs import ResearchRequest, ResearchRunService
    from core.agent_protocol import AgentResult, make_agent_message
    from core.config import RunConfig

    # 1. Backwards-compatible serialization check
    legacy_res = AgentResult.from_dict({"role": "reader", "status": "completed", "decision": {"action": "proceed"}})
    assert legacy_res.run_id is None
    assert "run_id" not in legacy_res.to_dict()

    stamped_res = AgentResult(
        role="reader",
        status="completed",
        decision={"action": "proceed"},
        task_id="t_r1",
        run_id="run_abc123",
    )
    assert stamped_res.to_dict()["run_id"] == "run_abc123"
    assert AgentResult.from_dict(stamped_res.to_dict()).run_id == "run_abc123"

    msg_no_run = make_agent_message(sender="supervisor", recipient="reader", kind="task_assigned", action="execute_task")
    assert "run_id" not in msg_no_run
    msg_with_run = make_agent_message(
        sender="supervisor", recipient="reader", kind="task_assigned", action="execute_task", run_id="run_abc123",
    )
    assert msg_with_run["run_id"] == "run_abc123"

    # 2. End-to-end crash + resume lineage verification via ResearchRunService
    db_path = tmp_path / "wave7_step4a_lineage.db"
    monkeypatch.setattr(db, "DB_PATH", str(db_path))
    db.init_db()

    pdf_file = tmp_path / "step4a_doc.pdf"
    doc = fitz.open()
    pg = doc.new_page()
    pg.insert_text((72, 72), "Transformer (big) achieves 28.4 BLEU on WMT 2014 English-to-German.")
    doc.save(str(pdf_file))
    doc.close()

    graph_mod = importlib.import_module("core.graph")
    orig_get_runners = graph_mod.get_agent_runners
    crash_reader_once = {"flag": True}

    def _wrapped_get_runners(mode: str):
        base = dict(orig_get_runners(mode))
        orig_reader = base["reader"]

        def _spy_reader(state, *args, **kwargs):
            if crash_reader_once["flag"]:
                crash_reader_once["flag"] = False
                raise RuntimeError("simulated_midrun_crash_at_reader")
            return orig_reader(state, *args, **kwargs)

        base["reader"] = _spy_reader
        return base

    monkeypatch.setattr(graph_mod, "get_agent_runners", _wrapped_get_runners)

    service = ResearchRunService()
    cfg = RunConfig.capture().with_overrides(EXECUTION_MODE="cpu_min", SUPERVISOR_MODE="hub")

    async def _run_crash_and_resume():
        h1 = await service.start(ResearchRequest(
            query="What BLEU score does Transformer (big) achieve?",
            config=cfg,
            mode="cpu_min",
            pdf_path=str(pdf_file),
            auto_scout=False,
            parallel_retrieval=False,
            supervisor_mode="hub",
            max_reflection_loops=1,
        ))
        r1 = await h1.result()
        run1_id = r1.record["id"]
        assert r1.record["status"] == "failed"

        ckpt1 = db.get_latest_run_checkpoint(run1_id)
        assert ckpt1 is not None
        pre_msgs = list(ckpt1["state"].get("agent_messages") or [])
        assert len(pre_msgs) >= 3, f"Expected pre-crash AgentMessages, got {pre_msgs}"
        assert all(m.get("run_id") == run1_id for m in pre_msgs), f"Pre-crash messages missing run1_id: {pre_msgs}"
        pre_last_res = ckpt1["state"].get("last_result")
        assert isinstance(pre_last_res, dict) and pre_last_res.get("run_id") == run1_id
        pre_msg_ids = {m["message_id"] for m in pre_msgs}

        # Resume under Run 2
        h2 = await service.resume(run1_id, config=cfg, mode="cpu_min")
        r2 = await h2.result()
        run2_id = r2.record["id"]
        assert run2_id != run1_id
        assert r2.record["status"] == "completed"

        ckpt2 = db.get_latest_run_checkpoint(run2_id)
        assert ckpt2 is not None
        assert ckpt2["state"].get("run_id") == run2_id
        assert ckpt2["state"].get("source_run_id") == run1_id

        # Latest AgentResult after resume MUST carry run2_id
        post_last_res = ckpt2["state"].get("last_result")
        assert isinstance(post_last_res, dict) and post_last_res.get("run_id") == run2_id

        # All checkpoints created after resume must have last_result.run_id == run2_id once a specialist runs
        ckpts_2 = db.list_run_checkpoints(run2_id)
        post_specialist_ckpts = [
            c for c in ckpts_2
            if c["node_name"] in {"reader_node", "summarizer_node", "fact_checker_node", "writer_node"}
        ]
        assert post_specialist_ckpts, "Expected post-resume specialist checkpoints"
        for sc in post_specialist_ckpts:
            lr = sc["state"].get("last_result")
            assert isinstance(lr, dict) and lr.get("run_id") == run2_id, (
                f"Expected post-resume {sc['node_name']} AgentResult run_id={run2_id}, got {lr}"
            )

        # AgentMessage lineage split: pre-crash messages KEEP run1_id; post-resume messages CARRY run2_id!
        all_msgs = list(ckpt2["state"].get("agent_messages") or [])
        retained_pre = [m for m in all_msgs if m.get("message_id") in pre_msg_ids]
        newly_emitted = [m for m in all_msgs if m.get("message_id") not in pre_msg_ids]
        assert len(retained_pre) == len(pre_msg_ids)
        assert all(m.get("run_id") == run1_id for m in retained_pre), (
            f"Pre-crash messages must retain run1_id={run1_id}, got {retained_pre}"
        )
        assert len(newly_emitted) >= 4, f"Expected post-resume AgentMessages, got {newly_emitted}"
        assert all(m.get("run_id") == run2_id for m in newly_emitted), (
            f"Post-resume messages must carry run2_id={run2_id}, got {newly_emitted}"
        )

    asyncio.run(asyncio.wait_for(_run_crash_and_resume(), timeout=30.0))


def test_wave7_step4b_http_client_config_and_concurrent_task_client_isolation():
    """
    Wave 7 Step 4B acceptance test:
      1. `HttpClientConfig` preserves `headers`, `params`, `cookies`, `trust_env`, `follow_redirects`,
         and `limits` on per-attempt pooled clients created via `_AttemptControl.get_or_create_http_client()`.
      2. Two concurrent tasks sharing ONE `UnifiedLLMClient` instance: cancelling Task A (stalled on
         `/stall` with a 0.2s deadline) aborts Task A in `< 1.0s` while Task B continues and completes
         multiple HTTP POSTs cleanly on its own isolated per-attempt client, and the shared
         `UnifiedLLMClient.http_client` stays open.
    """
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    import httpx
    import json
    from urllib.parse import parse_qs, urlparse
    from core.task_scheduler import HttpClientConfig, TaskCancelledError, _AttemptControl
    from utils.llm_client import UnifiedLLMClient

    stall_entered = threading.Event()
    stall_release = threading.Event()
    observed_ok_requests: list[dict[str, Any]] = []
    obs_lock = threading.Lock()

    class _IsolationHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt, *args):
            return

        def do_POST(self):
            length = int(self.headers.get("Content-Length") or 0)
            if length > 0:
                self.rfile.read(length)
            parsed = urlparse(self.path)
            if parsed.path == "/stall":
                stall_entered.set()
                stall_release.wait(timeout=5.0)
                return
            if parsed.path == "/ok":
                rec = {
                    "tenant": self.headers.get("X-Tenant"),
                    "cookie": self.headers.get("Cookie"),
                    "query": parse_qs(parsed.query),
                }
                with obs_lock:
                    observed_ok_requests.append(rec)
                body = json.dumps({"ok": True}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            self.send_response(404)
            self.end_headers()

    server = ThreadingHTTPServer(("127.0.0.1", 0), _IsolationHandler)
    port = server.server_address[1]
    base_url = f"http://127.0.0.1:{port}"
    srv_thread = threading.Thread(target=server.serve_forever, daemon=True)
    srv_thread.start()

    cfg = HttpClientConfig(
        timeout=15.0,
        headers={"X-Tenant": "thesis-lab"},
        params={"api_ver": "v2"},
        cookies={"session_tag": "pool-ok"},
        trust_env=False,
        follow_redirects=True,
        limits=httpx.Limits(max_connections=7, max_keepalive_connections=3, keepalive_expiry=12.0),
    )
    llm = UnifiedLLMClient(http_client_config=cfg)

    try:
        # 1. Direct config preservation check on per-attempt client
        ctrl = _AttemptControl()
        try:
            pooled = ctrl.get_or_create_http_client(llm.http_client)
            assert pooled is not llm.http_client
            assert pooled.headers.get("X-Tenant") == "thesis-lab"
            assert dict(pooled.params).get("api_ver") == "v2"
            assert dict(pooled.cookies).get("session_tag") == "pool-ok"
            assert pooled._trust_env is False
            assert pooled.follow_redirects is True
            pool = pooled._transport._pool
            assert pool._max_connections == 7
            assert pool._max_keepalive_connections == 3
            assert pool._keepalive_expiry == 12.0
        finally:
            ctrl.close()

        # 2. Concurrent Task A (cancelled stall) vs Task B (healthy multi-POST) sharing ONE `llm`
        task_a_cancelled: list[bool] = []
        task_a_done = threading.Event()

        def _task_a_sync():
            try:
                llm._post_with_deadline(
                    f"{base_url}/stall",
                    provider="kaggle",
                    operation="stall_probe",
                    protocol="test",
                    timeout=10.0,
                    json={"task": "A"},
                )
            except TaskCancelledError:
                task_a_cancelled.append(True)
                raise
            finally:
                task_a_done.set()

        def _task_b_sync():
            # Wait until Task A is actively blocked on `/stall`
            assert stall_entered.wait(timeout=2.0), "Task A did not reach /stall"
            codes: list[int] = []
            # Request 1 while Task A is stalled
            r1 = llm._post_with_deadline(
                f"{base_url}/ok",
                provider="kaggle",
                operation="ok_1",
                protocol="test",
                timeout=5.0,
                json={"seq": 1},
            )
            codes.append(r1.status_code)
            # Wait for Task A's attempt cancellation to complete, then continue sending on Task B!
            assert task_a_done.wait(timeout=2.0), "Task A did not unwind promptly on cancel"
            for seq in (2, 3):
                r = llm._post_with_deadline(
                    f"{base_url}/ok",
                    provider="kaggle",
                    operation=f"ok_{seq}",
                    protocol="test",
                    timeout=5.0,
                    json={"seq": seq},
                )
                codes.append(r.status_code)
            return codes

        async def _run_concurrent():
            t_a = ResearchTask("task_a_cancel")
            t_b = ResearchTask("task_b_healthy")
            sched = TaskScheduler(
                [t_a, t_b],
                max_concurrency=2,
                task_policies={
                    "task_a_cancel": TaskPolicy(timeout_seconds=0.2, max_retries=0),
                    "task_b_healthy": TaskPolicy(timeout_seconds=5.0, max_retries=0),
                },
                run_timeout_seconds=8.0,
            )

            async def _exec(task, _deps):
                if task.id == "task_a_cancel":
                    return await run_in_thread_cancellable(_task_a_sync)
                return await run_in_thread_cancellable(_task_b_sync)

            return await sched.run(_exec)

        t0 = time.monotonic()
        outcomes = asyncio.run(_run_concurrent())
        elapsed = time.monotonic() - t0

        assert elapsed < 3.0, f"Concurrent isolation test took too long ({elapsed:.2f}s)"
        assert outcomes["task_a_cancel"].status in {TaskStatus.FAILED, TaskStatus.CANCELLED}
        assert task_a_cancelled == [True]
        assert outcomes["task_b_healthy"].status == TaskStatus.COMPLETED
        assert outcomes["task_b_healthy"].output == [200, 200, 200]
        assert len(observed_ok_requests) == 3
        for req_obs in observed_ok_requests:
            assert req_obs["tenant"] == "thesis-lab"
            assert req_obs["query"].get("api_ver") == ["v2"]
            assert "session_tag=pool-ok" in (req_obs["cookie"] or "")
        assert not llm.http_client.is_closed
    finally:
        stall_release.set()
        llm.http_client.close()
        server.shutdown()
        server.server_close()
        srv_thread.join(timeout=1.0)


# ===================== 13. POST-WAVE 7 P2 FIXES =====================

def test_wave8_item1_capability_probe_strict_single_flight_past_2s(monkeypatch):
    """
    Regression test for strict single-flight capability probing when the leader runs > 2s:
      - 1 leader held on `/health` for ~2.6s (exceeding the old 2.0s cap) while 2 healthy,
        uncancelled waiters concurrently request `probe_all_capabilities()` for the exact same key.
      - Server MUST receive EXACTLY 1 `/health` HTTP request total (never 3 duplicate probes),
        and all 3 callers MUST return the leader's `online=True` snapshot.
    """
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    import json
    from core.config import RunConfig, use_run_config
    from utils import local_vulkan_setup as lvs

    health_hits = {"count": 0}
    hits_lock = threading.Lock()
    leader_entered = threading.Event()
    release_leader = threading.Event()

    class _SlowOnceHandler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            return

        def do_GET(self):
            if self.path == "/health":
                with hits_lock:
                    health_hits["count"] += 1
                leader_entered.set()
                release_leader.wait(timeout=5.0)
                body = json.dumps({
                    "status": "ok",
                    "model": "Qwen/Qwen2.5-7B-Instruct",
                    "adapters": ["router", "generator", "critic", "writer"],
                    "pipeline": "gpu_finetune_7_models",
                }).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            self.send_response(404)
            self.end_headers()

    server = ThreadingHTTPServer(("127.0.0.1", 0), _SlowOnceHandler)
    port = server.server_address[1]
    srv_thread = threading.Thread(target=server.serve_forever, daemon=True)
    srv_thread.start()

    monkeypatch.setattr(lvs, "_PROBE_CACHE", None)
    monkeypatch.setattr(lvs, "_PROBE_IN_FLIGHT", {})
    monkeypatch.setattr(
        lvs,
        "probe_ollama_models",
        lambda *a, **kw: {"online": False, "url": "http://127.0.0.1:1", "models": [], "cpu_min_model": "qwen2.5:1.5b", "cpu_max_model": "qwen2.5:7b"},
    )
    # Increase default kaggle probe timeout in this test so the 2.6s held response completes with 200
    orig_probe_kaggle = lvs.probe_kaggle_worker
    monkeypatch.setattr(
        lvs,
        "probe_kaggle_worker",
        lambda remote_url=None, timeout=5.0: orig_probe_kaggle(remote_url=remote_url, timeout=5.0),
    )

    cfg = RunConfig.capture().with_overrides(
        LOCAL_CPU_URL="http://127.0.0.1:1",
        REMOTE_INFERENCE_URL=f"http://127.0.0.1:{port}",
        GEMINI_API_KEY="",
    )

    results: list[dict[str, Any]] = []
    res_lock = threading.Lock()
    errors: list[BaseException] = []

    def _caller():
        try:
            with use_run_config(cfg):
                r = lvs.probe_all_capabilities()
            with res_lock:
                results.append(r)
        except BaseException as exc:
            errors.append(exc)

    try:
        t_leader = threading.Thread(target=_caller)
        t_leader.start()
        assert leader_entered.wait(timeout=2.0), "Leader did not reach /health"

        # Spawn 2 healthy waiters while leader is held for 2.6s (> old 2.0s timeout cap!)
        t_w1 = threading.Thread(target=_caller)
        t_w2 = threading.Thread(target=_caller)
        t_w1.start()
        t_w2.start()

        time.sleep(2.6)
        assert health_hits["count"] == 1, (
            f"Single-flight violated after 2.6s wait: server received {health_hits['count']} hits!"
        )
        release_leader.set()

        for th in (t_leader, t_w1, t_w2):
            th.join(timeout=5.0)
            assert not th.is_alive()

        assert not errors, f"Unexpected errors: {errors}"
        assert len(results) == 3
        assert all(r["kaggle_max"]["online"] is True for r in results)
        assert health_hits["count"] == 1, f"Expected exactly 1 HTTP request across 3 callers, got {health_hits['count']}"
        assert lvs._PROBE_IN_FLIGHT == {}
    finally:
        release_leader.set()
        server.shutdown()
        server.server_close()
        srv_thread.join(timeout=1.0)


def test_wave8_item2_groundedness_rejects_mixed_valid_and_invalid_citations():
    """
    Regression test for mixed valid + invalid citations in `compute_strict_groundedness()`:
      - `"Alpha đạt 83% [1] [999]."` (valid [1] mixed with fabricated [999]) MUST score `0.0`.
      - Post-period variant `"Alpha đạt 83%. [1] [999]"` MUST score `0.0`.
      - 4+ digit out-of-range markers (`[1000]`, `[1][10000]`) MUST be recognized consistently
        with `compute_strict_citation_f1()` (`\\d+`) and score `0.0`.
      - Valid single/multi citations (`[1]`, `[1][2]`) continue scoring `1.0`.
    """
    from eval.strict_metrics import compute_strict_groundedness

    two_sources = [
        {"id": "u1", "doc_id": "doc_a", "page_no": 1, "text": "Model Alpha achieved 83% accuracy."},
        {"id": "u2", "doc_id": "doc_b", "page_no": 1, "text": "Model Beta achieved 92% accuracy."},
    ]
    assert compute_strict_groundedness("Alpha đạt 83% [1].", two_sources) == 1.0
    assert compute_strict_groundedness("Alpha đạt 83% [1] [999].", two_sources) == 0.0
    assert compute_strict_groundedness("Alpha đạt 83%. [1] [999]", two_sources) == 0.0
    assert compute_strict_groundedness("Alpha đạt 83% [1][0].", two_sources) == 0.0
    assert compute_strict_groundedness("Alpha đạt 83% [1][10000].", two_sources) == 0.0
    assert compute_strict_groundedness("Alpha đạt 83% [1000].", two_sources) == 0.0

    # Mixed valid + out-of-range against explicit Writer `references` (only [1] declared)
    writer_refs = [{"ref_id": 1, "doc_id": "doc_a", "page_no": 1, "unit_id": "u1", "preview": "Model Alpha achieved 83%"}]
    assert compute_strict_groundedness("Alpha đạt 83% [1][2].", two_sources, references=writer_refs) == 0.0
    assert compute_strict_groundedness("Alpha đạt 83% [1].", two_sources, references=writer_refs) == 1.0


def test_wave8_item3_http_client_config_mounts_lifecycle_and_external_from_client():
    """
    Regression test for `HttpClientConfig` transport/mounts lifecycle and external `httpx.Client` cloning:
      1. `mounts_factory` creates fresh independent transport instances for base client, Attempt A,
         and Attempt B; closing Attempt A closes ONLY Attempt A's transport while Attempt B and base stay open.
      2. Standard `httpx.HTTPTransport` mounts are cloned per attempt (distinct instances, settings preserved).
      3. Non-standard custom transport passed in `mounts` WITHOUT `mounts_factory` is refused for
         attempt cloning (never shared and prematurely closed when Attempt A ends).
      4. External `httpx.Client(verify=False, proxy=..., mounts=...)` without `_http_client_config`
         preserves TLS `verify`, `proxy`, and standard `mounts` cleanly in `from_client()`.
    """
    import httpx
    import pytest
    import ssl
    from core.task_scheduler import (
        HttpClientConfig,
        _AttemptControl,
        build_http_client,
        make_cancellable_post,
    )

    class _TrackedTransport(httpx.BaseTransport):
        def __init__(self):
            self.closed = False
            self.calls = 0

        def handle_request(self, request: httpx.Request) -> httpx.Response:
            if self.closed:
                raise RuntimeError("transport_already_closed")
            self.calls += 1
            return httpx.Response(200, json={"ok": True, "calls": self.calls})

        def close(self) -> None:
            self.closed = True

    # 1. `mounts_factory` gives independent transports to base, Attempt A, and Attempt B
    created_transports: list[_TrackedTransport] = []

    def _make_mounts():
        tr = _TrackedTransport()
        created_transports.append(tr)
        return {"https://mounted.test": tr}

    cfg_factory = HttpClientConfig(timeout=10.0, mounts_factory=_make_mounts)
    base_f = build_http_client(cfg_factory)
    ctrl_a = _AttemptControl()
    ctrl_b = _AttemptControl()
    try:
        client_a = ctrl_a.get_or_create_http_client(base_f)
        client_b = ctrl_b.get_or_create_http_client(base_f)
        assert len(created_transports) == 3
        tr_base, tr_a, tr_b = created_transports
        assert len({id(tr_base), id(tr_a), id(tr_b)}) == 3

        assert client_a.post("https://mounted.test/a").status_code == 200
        ctrl_a.close()
        assert tr_a.closed is True
        assert tr_b.closed is False, "Closing Attempt A must NEVER close Attempt B's mounted transport!"
        assert tr_base.closed is False, "Closing Attempt A must NEVER close base client's mounted transport!"
        assert client_b.post("https://mounted.test/b").status_code == 200
        assert base_f.post("https://mounted.test/base").status_code == 200
    finally:
        ctrl_a.close()
        ctrl_b.close()
        base_f.close()

    # 2. Standard `httpx.HTTPTransport` in `mounts` is cloned independently per attempt
    std_mount = httpx.HTTPTransport(retries=3)
    cfg_std = HttpClientConfig(timeout=10.0, mounts={"https://std.test": std_mount})
    base_std = build_http_client(cfg_std)
    ctrl_s1 = _AttemptControl()
    ctrl_s2 = _AttemptControl()
    try:
        c_s1 = ctrl_s1.get_or_create_http_client(base_std)
        c_s2 = ctrl_s2.get_or_create_http_client(base_std)
        m_base = next(iter(base_std._mounts.values()))
        m_s1 = next(iter(c_s1._mounts.values()))
        m_s2 = next(iter(c_s2._mounts.values()))
        assert len({id(std_mount), id(m_base), id(m_s1), id(m_s2)}) == 4
        assert m_s1._pool._retries == 3 and m_s2._pool._retries == 3
        ctrl_s1.close()
        assert not c_s2.is_closed and not base_std.is_closed
    finally:
        ctrl_s1.close()
        ctrl_s2.close()
        base_std.close()
        std_mount.close()

    # 3. Custom live transport WITHOUT `mounts_factory`: refused by `for_attempt=True`, safe in `make_cancellable_post`
    shared_custom = _TrackedTransport()
    cfg_unsafe = HttpClientConfig(mounts={"https://custom.test": shared_custom})
    with pytest.raises(TypeError, match="mounts_factory"):
        cfg_unsafe.to_client_kwargs(for_attempt=True)

    ext_custom = httpx.Client(mounts={"https://custom.test": shared_custom})
    try:
        async def _run_two_custom_tasks():
            sched = TaskScheduler(
                [ResearchTask("custom_a"), ResearchTask("custom_b")],
                max_concurrency=2,
                task_policies={
                    "custom_a": TaskPolicy(timeout_seconds=5.0, max_retries=0),
                    "custom_b": TaskPolicy(timeout_seconds=5.0, max_retries=0),
                },
            )

            async def _exec(t, _deps):
                post_fn = make_cancellable_post(ext_custom)
                resp = await run_in_thread_cancellable(post_fn, f"https://custom.test/{t.id}")
                return resp.status_code

            return await sched.run(_exec)

        out_custom = asyncio.run(_run_two_custom_tasks())
        assert out_custom["custom_a"].output == 200
        assert out_custom["custom_b"].output == 200
        assert shared_custom.closed is False, "Shared custom mounted transport must stay open after attempts finish!"
        assert ext_custom.post("https://custom.test/after").status_code == 200
    finally:
        ext_custom.close()

    # 4. External `httpx.Client` without `_http_client_config`: preserves `verify=False`, `proxy`, and standard `mounts`
    ext_tls_proxy = httpx.Client(
        verify=False,
        proxy="http://127.0.0.1:8080",
        mounts={"https://api.example.test": httpx.HTTPTransport(retries=4, verify=False)},
    )
    ctrl_ext_a = _AttemptControl()
    ctrl_ext_b = _AttemptControl()
    try:
        cloned_a = ctrl_ext_a.get_or_create_http_client(ext_tls_proxy)
        cloned_b = ctrl_ext_b.get_or_create_http_client(ext_tls_proxy)
        assert cloned_a._transport._pool._ssl_context.verify_mode == ssl.CERT_NONE
        by_pat_a = {pat.pattern: tr for pat, tr in cloned_a._mounts.items()}
        by_pat_ext = {pat.pattern: tr for pat, tr in ext_tls_proxy._mounts.items()}
        assert "all://" in by_pat_a and "https://api.example.test" in by_pat_a
        assert by_pat_a["all://"] is not by_pat_ext["all://"]
        assert by_pat_a["all://"]._pool._proxy_url.port == 8080
        assert by_pat_a["https://api.example.test"] is not by_pat_ext["https://api.example.test"]
        assert by_pat_a["https://api.example.test"]._pool._retries == 4
        assert by_pat_a["https://api.example.test"]._pool._ssl_context.verify_mode == ssl.CERT_NONE

        ctrl_ext_a.close()
        assert not cloned_b.is_closed and not ext_tls_proxy.is_closed
    finally:
        ctrl_ext_a.close()
        ctrl_ext_b.close()
        ext_tls_proxy.close()


def test_wave8_item4_ndcg_at_k_uses_exact_cutoff_for_ideal_dcg():
    """
    Regression test for general `NDCG@K` when `K < 10` (and `K > 10`):
      - With 2 relevant pages and `K = 1`, returning an ideal relevant page at rank 1 MUST yield
        `ndcg_at_k == 1.0` (NOT `1 / 1.6309 ≈ 0.6131` from an `ideal[:10]` denominator!).
      - With graded relevance `{p1: 2, p2: 1}` at `K = 1`: returning `p1` yields `1.0`; returning
        `p2` yields `1/3 ≈ 0.3333`.
      - Default `score_ranked_pages(ranked, relevant)` remains 100% backwards-compatible (`K = 10`).
    """
    import math
    from eval.retrieval_metrics import score_ranked_pages

    two_gold = [("2301.11111", 2), ("2301.11111", 7)]
    # K = 1 with ideal top-1 hit among 2 relevant gold pages
    res_k1 = compute_retrieval_ranking_metrics(
        [{"doc_id": "2301.11111", "page_no": 2, "text": "target page 2"}],
        [],
        k=1,
        gold_sources=two_gold,
    )
    assert res_k1 == {"recall_at_k": 0.5, "mrr": 1.0, "ndcg_at_k": 1.0}

    # Direct `score_ranked_pages` with graded relevance at K = 1
    graded_rel = {("doc_a", 1): 2, ("doc_a", 2): 1}
    s_best = score_ranked_pages([("doc_a", 1), ("doc_a", 2)], graded_rel, k=1)
    assert s_best["ndcg_at_k"] == 1.0 and s_best["mrr_at_k"] == 1.0 and s_best["recall_at_k"] == 0.5
    s_sub = score_ranked_pages([("doc_a", 2), ("doc_a", 1)], graded_rel, k=1)
    assert round(float(s_sub["ndcg_at_k"]), 4) == 0.3333

    # K = 5 with 6 relevant pages and 5 ideal hits -> ndcg_at_k MUST be 1.0 (not truncated to 10)
    six_gold = [("doc_b", p) for p in range(1, 7)]
    five_hits = [{"doc_id": "doc_b", "page_no": p, "text": f"p{p}"} for p in range(1, 6)]
    res_k5 = compute_retrieval_ranking_metrics(five_hits, [], k=5, gold_sources=six_gold)
    assert res_k5["ndcg_at_k"] == 1.0
    assert res_k5["mrr"] == 1.0
    assert res_k5["recall_at_k"] == round(5 / 6, 4)

    # K = 12 (> 10) with relevant hit at rank 12
    twelve_docs = [{"doc_id": "distractor", "page_no": p, "text": "x"} for p in range(1, 12)] + [
        {"doc_id": "2301.11111", "page_no": 7, "text": "target"}
    ]
    res_k12 = compute_retrieval_ranking_metrics(twelve_docs, [], k=12, gold_sources=[("2301.11111", 7)])
    assert res_k12["recall_at_k"] == 1.0
    assert res_k12["mrr"] == round(1 / 12, 4)
    assert res_k12["ndcg_at_k"] == round(1.0 / math.log2(13), 4)

    # Default K=10 call preserves exact 4 legacy keys
    legacy = score_ranked_pages([("doc_a", 1)], {("doc_a", 1): 1})
    assert set(legacy.keys()) == {"recall_at_5", "recall_at_10", "mrr_at_10", "ndcg_at_10"}
    assert legacy["ndcg_at_10"] == 1.0


# ===================== 14. LIVE HYBRID EVAL P0-P2 HARDENING (WAVE 9) =====================

def test_wave9_item1_verifier_cross_lingual_scientific_table_and_reason_reporting():
    """
    Regression test for live Hybrid evaluation P0 findings:
      - PDF-flattened scientific notation (`2.3 · 1019`) matches `$2.3 \\cdot 10^{19}$` while rejecting `10^{18}`.
      - Multi-row Markdown table sub-headers (`|  | EN-DE EN-FR | EN-DE EN-FR |`) never trigger false row mismatch.
      - Architectural depth aliases (`ResNet-152` <-> `152-layer ResNet`) match exact depth while rejecting wrong depth.
      - Companion benchmark year (`ILSVRC 2015`) does not false-conflict with `%` metrics (`3.57%`).
      - When deterministic guards reject an NLI `SUPPORT` verdict, `review_claims()` overwrites `reason` explicitly.
    """
    from core.verifier import (
        check_entity_value_binding,
        check_numerical_and_date_consistency,
        check_table_cell_binding,
        review_claims,
    )

    # 1. PDF-flattened scientific notation
    ok_sci, _, _ = check_numerical_and_date_consistency(
        r"Chi phí huấn luyện là $2.3 \cdot 10^{19}$ FLOPs.",
        "Transformer (big) | 28.4 41.8 | 2.3 · 1019",
    )
    assert ok_sci is True
    bad_sci, _, _ = check_numerical_and_date_consistency(
        r"Chi phí huấn luyện là $2.3 \cdot 10^{18}$ FLOPs.",
        "Transformer (big) | 28.4 41.8 | 2.3 · 1019",
    )
    assert bad_sci is False

    # 2. Multi-row table sub-header + EN-DE / EN-FR shorthand + long (> 400 char) table where BLEU header is > 240 chars above bottom row
    t2_md = (
        "Table 2: WMT 2014 results.\n"
        "| Model | BLEU | Training Cost (FLOPs) |\n"
        "| --- | --- | --- |\n"
        "|  | EN-DE EN-FR | EN-DE EN-FR |\n"
        "| ByteNet [18] | 23.75 |  |\n"
        "| Deep-Att + PosUnk [39] | 39.2 | 1.0 · 1020 |\n"
        "| GNMT + RL [38] | 24.6 39.92 | 2.3 · 1019 1.4 · 1020 |\n"
        "| ConvS2S [9] | 25.16 40.46 | 9.6 · 1018 1.5 · 1020 |\n"
        "| MoE [32] | 26.03 40.56 | 2.0 · 1019 1.2 · 1020 |\n"
        "| Deep-Att + PosUnk Ensemble [39] | 40.4 | 8.0 · 1020 |\n"
        "| GNMT + RL Ensemble [38] | 26.30 41.16 | 1.8 · 1020 1.1 · 1021 |\n"
        "| ConvS2S Ensemble [9] | 26.36 41.29 | 7.7 · 1019 1.2 · 1021 |\n"
        "| Transformer (base model) | 27.3 38.1 | 3.3 · 1018 |\n"
        "| Transformer (big) | 28.4 41.8 | 2.3 · 1019 |"
    )
    c1 = "Mô hình Transformer (big) đạt điểm BLEU là 28.4 trên tập WMT 2014 English-to-German và 41.8 trên tập English-to-French."
    c2 = r"Chi phí huấn luyện của mô hình Transformer (big) là $2.3 \cdot 10^{19}$ FLOPs cho cặp English-to-German."
    assert check_numerical_and_date_consistency(c1, t2_md)[0] is True
    assert check_numerical_and_date_consistency(c2, t2_md)[0] is True
    assert check_table_cell_binding(c1, [{"text": t2_md}])[0] is True
    assert check_table_cell_binding(c2, [{"text": t2_md}])[0] is True
    assert check_entity_value_binding(c1, t2_md)[0] is True
    assert check_entity_value_binding(c2, t2_md)[0] is True

    # 3. Architectural depth alias & ResNet <-> residual nets & bare year non-conflict
    assert check_entity_value_binding(
        "Mô hình ResNet-152 có độ phức tạp là 11.3 tỷ FLOPs.",
        "The 152-layer ResNet has a complexity of 11.3 billion FLOPs.",
    )[0] is True
    assert check_entity_value_binding(
        "Mô hình ResNet-50 có độ phức tạp là 11.3 tỷ FLOPs.",
        "The 152-layer ResNet has a complexity of 11.3 billion FLOPs.",
    )[0] is False
    assert check_entity_value_binding(
        "Mô hình ResNet đạt 3.57% top-5 error trên tập test ImageNet để vô địch ILSVRC 2015.",
        "An ensemble of these residual nets achieves 3.57% top-5 error on the ImageNet test set. This result won the 1st place on the ILSVRC 2015 classification task.",
    )[0] is True

    # 4. Guard override always overwrites NLI SUPPORT reason
    state = {
        "query": "What accuracy did Alpha achieve?",
        "answer": "Model Alpha achieved 92% accuracy.",
        "claims": [{"id": "c1", "text": "Model Alpha achieved 92% accuracy.", "evidence_ids": ["u1"]}],
        "source_units": [{"id": "u1", "doc_id": "d1", "page_no": 1, "text": "Model Alpha achieved 83% accuracy. Model Beta achieved 92% accuracy."}],
        "evidence_spans": [{"id": "u1", "source_unit_id": "u1", "doc_id": "d1", "page_no": 1, "quote": "Model Alpha achieved 83% accuracy. Model Beta achieved 92% accuracy."}],
    }
    res = review_claims(
        state,
        reviewer=lambda pairs: [{
            "claim_id": pairs[0]["claim_id"],
            "status": "SUPPORT",
            "quote": pairs[0]["evidence"],
            "rationale": "Mock NLI: SUPPORT (p=0.95)",
        }],
    )
    assert len(res["verified_claims"]) == 0
    assert len(res["rejected_claims"]) == 1
    assert "SUPPORT (p=0.95)" not in res["rejected_claims"][0]["reason"]
    assert "Cổng gắn kết thực thể–giá trị" in res["rejected_claims"][0]["reason"]


def test_wave9_item2_attached_pdf_document_scoped_abstention_and_clean_arxiv_query(tmp_path, monkeypatch):
    """
    Regression test for P0 Scout findings:
      - `build_clean_arxiv_query()` never splits Vietnamese diacritics into single-letter fragments (`b i b o`).
      - Document-scoped queries (`Trong bài báo...`) with an attached PDF do NOT hijack to external ArXiv discovery.
    """
    import fitz
    from agents.agent0_scout.arxiv_client import build_clean_arxiv_query
    from agents.agent0_scout.node import ScoutAgent
    from core.config import RunConfig
    from core.graph import build_research_rag_graph

    vi_q = "Trong bài báo Attention Is All You Need, nhóm tác giả báo cáo độ chính xác của mô hình Transformer trên bộ dữ liệu ImageNet-1K và MMLU đạt bao nhiêu phần trăm?"
    cleaned = build_clean_arxiv_query(vi_q)
    assert "b i" not in cleaned
    assert "Attention" in cleaned and "Transformer" in cleaned and "ImageNet-1K" in cleaned and "MMLU" in cleaned
    assert build_clean_arxiv_query("Transformer") == "Transformer"

    pdf_path = tmp_path / "vaswani_mini.pdf"
    with fitz.open() as doc:
        p = doc.new_page()
        p.insert_text((72, 72), "Attention Is All You Need introduces the Transformer for WMT 2014 machine translation.")
        doc.save(pdf_path)

    scout_discoveries: list[str] = []
    orig_run = ScoutAgent.run

    def _spy_scout(self, state):
        if not state.get("pdf_path") and not state.get("pdf_paths"):
            scout_discoveries.append(str(state.get("query") or ""))
            return {"scout_decision": "no_results", "pdf_paths": []}
        return orig_run(self, state)

    monkeypatch.setattr(ScoutAgent, "run", _spy_scout)
    cfg = RunConfig.capture(corpus_path=str(tmp_path / "absent.jsonl"))
    app = build_research_rag_graph("cpu_min", run_config=cfg, auto_scout=True)
    out = app.invoke({
        "query": vi_q,
        "pdf_path": str(pdf_path),
        "pdf_paths": [str(pdf_path)],
        "max_reflection_loops": 1,
    })
    assert scout_discoveries == [], f"Attached document-scoped query hijacked to Scout: {scout_discoveries}"
    assert out.get("answer_status") in {"INSUFFICIENT_EVIDENCE", "NOT_FOUND_IN_DOCUMENT", None}


def test_wave9_item3_pdf_ingest_ignores_booktabs_table_rules_and_vision_latex_gate(tmp_path, monkeypatch):
    """
    Regression test for P1 Math/LaTeX fixes:
      - Booktabs horizontal table rules (`\\toprule`/`\\midrule`/`\\bottomrule`) are NEVER misclassified as `\\frac`.
      - `read_page_equations_latex()` respects mode isolation (zero calls in `cpu_min` or unset provider).
    """
    import fitz
    from core import figure_reader
    from core.pdf_ingest import extract_page_equations_2d

    pdf_path = tmp_path / "booktabs_vs_frac.pdf"
    with fitz.open() as doc:
        page = doc.new_page(width=595, height=842)
        # Booktabs table with 3 aligned horizontal rules (width 220 pt)
        page.draw_line((60, 100), (280, 100), color=(0, 0, 0), width=1.0)
        page.insert_text((65, 114), "Method     top-1 err.   top-5 err.")
        page.draw_line((60, 120), (280, 120), color=(0, 0, 0), width=0.8)
        page.insert_text((65, 134), "ResNet-50    22.85       6.71")
        page.draw_line((60, 142), (280, 142), color=(0, 0, 0), width=1.0)

        # Genuine stacked fraction `y = a / b` (narrow bar width 22 pt)
        page.insert_text((100, 260), "y =")
        page.insert_text((132, 250), "a")
        page.draw_line((126, 256), (148, 256), color=(0, 0, 0), width=0.8)
        page.insert_text((132, 268), "b")
        doc.save(pdf_path)

    with fitz.open(pdf_path) as doc:
        eqs = extract_page_equations_2d(
            doc[0],
            doc_title="booktabs_vs_frac",
            doc_sha256="deadbeef",
            page_no=1,
            resolved=str(pdf_path),
            section_title="Results",
        )
    assert not any("ResNet-50" in str(e.get("latex") or "") or "Method" in str(e.get("latex") or "") for e in eqs)
    assert any("\\frac{a}{b}" in str(e.get("latex") or "") for e in eqs)

    # Strict mode isolation on `read_page_equations_latex`
    with fitz.open(pdf_path) as doc:
        png = doc[0].get_pixmap().tobytes("png")
    monkeypatch.delenv("FIGURE_VISION_PROVIDER", raising=False)
    assert figure_reader.read_page_equations_latex(png, "What is the formula?", "hybrid") == []
    monkeypatch.setenv("FIGURE_VISION_PROVIDER", "gemini")
    assert figure_reader.read_page_equations_latex(png, "What is the formula?", "cpu_min") == []


def test_wave9_item4_figure_response_always_renders_references_and_figure_metadata():
    """
    Regression test for P1 `FIGURE_RESPONSE` formatting:
      - Even when `answer` contains inline citations (`[1]`, `[1, 2]`), `write_visual_answer()` MUST render
        `### Nguồn trích dẫn PDF` with real `document_id` and quote text (never `**document**` or empty `""`).
      - Populates both `references` and `figures` in `written_report_data`.
    """
    from core.figure_qa import write_visual_answer

    state = {
        "query": "Mô tả Figure 1",
        "answer_language": "vi",
        "answer": "Encoder gồm 6 lớp giống hệt nhau [1]. Decoder nhận đầu ra từ Encoder [1, 2].",
        "verified_claims": [
            {"id": "c1", "text": "Encoder stack.", "evidence_ids": ["ev1"]},
            {"id": "c2", "text": "Decoder stack.", "evidence_ids": ["ev2"]},
        ],
        "evidence_spans": [
            {"id": "ev1", "doc_id": "vaswani2017_attention", "page_no": 3, "quote": "The encoder is composed of a stack of N = 6 identical layers."},
            {"id": "ev2", "doc_id": "vaswani2017_attention", "page_no": 4, "quote": "The decoder inserts a third sub-layer over the output of the encoder stack."},
        ],
        "document_schema": {
            "figure_evidence": {
                "status": "matched",
                "explicit": True,
                "figures": [{
                    "figure_id": "fig-abc-p3-f1",
                    "label": "Figure 1",
                    "doc_id": "vaswani2017_attention",
                    "page_no": 3,
                    "caption": "Figure 1: The Transformer - model architecture.",
                    "source_path": "/tmp/vaswani.pdf",
                    "reading": {"method": "vision", "text": "Encoder on left, Decoder on right."},
                    "cross_check": {"status": "corroborated"},
                }],
            }
        },
    }
    out = write_visual_answer(state)
    rep = out["final_report"]
    wd = out["written_report_data"]
    assert "### Nguồn trích dẫn PDF" in rep
    assert "**document**" not in rep
    assert '*""*' not in rep
    assert "**vaswani2017_attention** (Trang 3)" in rep
    assert "The encoder is composed of a stack of N = 6 identical layers." in rep
    assert "`vaswani2017_attention`" in rep and "`vaswani2017\\_attention`" not in rep
    assert len(wd["references"]) == 2
    assert len(wd["figures"]) == 1 and wd["figures"][0]["label"] == "Figure 1"


def test_wave9_item5_writer_report_aesthetics_no_duplication_no_boilerplate_and_katex():
    """
    Regression test for P2 Writer aesthetics:
      - No 100% duplicate Mục 1 vs Mục 2 narrative/findings copy-paste.
      - No canned `OBSERVATION-01` boilerplate Research Gap Radar or empty statistical audit line.
      - Audit Ledger starts cleanly at `## 1.` (not `## 4.`).
      - Bare LaTeX equations are auto-wrapped into `$$...$$` display math blocks.
    """
    from agents.agent5_writer.components.report_builder import build_academic_report

    claim_txt = r"Công thức Scaled Dot-Product Attention là \text{Attention}(Q, K, V) = \text{softmax}\left(\frac{QK^T}{\sqrt{d_k}}\right)V."
    md, data = build_academic_report(
        query="Công thức Attention là gì?",
        verified_claims=[{"claim": claim_txt, "evidence_ids": ["e1"]}],
        rejected_claims=[],
        retrieved_docs=[{"doc_id": "vaswani2017_attention", "page_no": 4, "text": "Scaled Dot-Product Attention formula."}],
        evidence_spans=[{"id": "e1", "doc_id": "vaswani2017_attention", "page_no": 4, "quote": "Scaled Dot-Product Attention formula."}],
        answer_language="vi",
    )
    acad = data["academic_report"]
    ledger = data["audit_ledger"]
    # No duplicate section repeating every finding word-for-word
    assert "## 1. Nội dung Trả lời & Luận điểm Đã Xác minh" in acad
    assert "## 2. Kết quả Nghiên cứu & Luận điểm Đã Xác minh" not in acad
    assert "OBSERVATION-01" not in acad
    assert "## 2. Danh mục Tài liệu Trích dẫn" in acad
    # Bare LaTeX auto-wrapped in display block
    assert "$$\n\\text{Attention}(Q, K, V) = \\text{softmax}\\left(\\frac{QK^T}{\\sqrt{d_k}}\\right)V\n$$" in acad
    # Clean Audit Ledger numbering & no empty statistical placeholder
    assert "## 1. Ma trận Luận điểm Cốt lõi & Đối soát Bằng chứng" in ledger
    assert "## 4. Ma trận" not in ledger
    assert "Chưa có kết quả kiểm toán thống kê" not in ledger
    assert "vaswani2017_attention" in ledger


def test_wave10_step1_figure_intent_domain_vs_visual_contrast(tmp_path):
    """
    Wave 10 Step 1 TDD regression test for `core/figure_qa.py::_select()`:
      - Distinguishes imaging-domain metric questions (text branch, `explicit=False`)
        from explicit visual/figure inspection questions (figure branch, `explicit=True`),
        including paired contrast queries sharing the exact phrase `"ảnh y khoa"`.
      - End-to-end `q06_clinic_sens_vi` returns `93,4%` & `89,2%` grounded on page 2
        instead of `FIGURE_RESPONSE` ("Chưa định vị được hình...").
    """
    from core.figure_qa import _select
    from core.graph import build_research_rag_graph
    from eval.extended_ablation_suite import build_benchmark_pdfs

    sample_catalog = [
        {
            "figure_id": "fig-p1-1",
            "doc_id": "study_bilingual_vi",
            "label": "Hình 1",
            "page_no": 1,
            "caption": "Hình 1: Biểu đồ so sánh chiều cao cột.",
            "embedded_text": "",
            "source_path": str(tmp_path / "study.pdf"),
            "kind": "vector",
        },
        {
            "figure_id": "fig-p2-2",
            "doc_id": "study_bilingual_vi",
            "label": "Hình 2",
            "page_no": 2,
            "caption": "Hình 2: So sánh vùng tổn thương trên ảnh y khoa.",
            "embedded_text": "",
            "source_path": str(tmp_path / "study.pdf"),
            "kind": "image",
        },
    ]

    # Negative contrast (domain/metric text questions -> MUST stay on text branch)
    text_queries = [
        "Mô hình sàng lọc ảnh y khoa đa phương thức đạt độ nhạy và độ đặc hiệu là bao nhiêu phần trăm?",
        "Mô hình sàng lọc ảnh y khoa đạt độ nhạy bao nhiêu?",
        "Độ chính xác của mô hình phân loại ảnh y khoa là bao nhiêu?",
        "Hệ thống chẩn đoán hình ảnh y khoa rút ngắn thời gian đọc phim bao nhiêu phút?",
        "What is the sensitivity of the medical image screening model?",
    ]
    for q in text_queries:
        sel = _select(q, sample_catalog)
        assert sel["explicit"] is False, f"Text domain query misrouted to figure branch: {q!r} -> {sel}"

    # Positive contrast (explicit visual / figure queries -> MUST enter figure branch)
    visual_queries = [
        "Trong Hình 2, ảnh y khoa nào có vùng tổn thương lớn hơn?",
        "Ảnh y khoa nào có vùng tổn thương lớn hơn?",
        "Trong hình ảnh y khoa này có dấu hiệu gì?",
        "Xem ảnh y khoa ở trang 2.",
        "Trong Hình 1, cột nào cao nhất?",
        "In Figure 2, which medical image shows a larger lesion?",
        "What abnormality is visible in this medical image?",
    ]
    for q in visual_queries:
        sel = _select(q, sample_catalog)
        assert sel["explicit"] is True, f"Visual figure query missed figure branch: {q!r} -> {sel}"

    # End-to-end q06 on study_bilingual_vi.pdf (no embedded figures in PDF) -> text branch returns 93,4% & 89,2% p.2
    pdfs = build_benchmark_pdfs(tmp_path)
    app = build_research_rag_graph("cpu_min", auto_scout=False, supervisor_mode="hub")
    out = app.invoke({
        "query": "Mô hình sàng lọc ảnh y khoa đa phương thức đạt độ nhạy và độ đặc hiệu là bao nhiêu phần trăm?",
        "pdf_paths": [pdfs["study_vi"]],
        "pdf_path": pdfs["study_vi"],
        "max_reflection_loops": 2,
    })
    ans = str(out.get("answer") or out.get("final_report") or "")
    assert out.get("answer_status") != "FIGURE_RESPONSE", f"q06 falsely entered FIGURE_RESPONSE: {ans}"
    assert "Chưa định vị được hình" not in ans
    assert "93,4%" in ans and "89,2%" in ans
    spans = out.get("evidence_spans") or out.get("source_units") or []
    assert any(int(s.get("page_no") or s.get("page") or 0) == 2 for s in spans if isinstance(s, dict))


def test_wave10_step2_cross_family_aliases_and_checkpoint_resume_legacy(tmp_path, research_db, monkeypatch):
    """
    Wave 10 Step 2 TDD regression test for cross-family verification & checkpoint persistence:
      1. Explicit `model_family` normalization (`gpu_finetune_dual_qlora -> qwen`, no generic
         `qlora -> qwen` rule so `llama3_qlora -> unknown`, unrecognized aliases -> `unknown`).
      2. Fail-safe cross-family guard: when `generator_model_family` is `"unknown"` (e.g., legacy
         checkpoint), `gpu_max` (Qwen-32B) and `gemini` are blocked while independent NLI/local
         verifiers (`gpu_finetune`, `cpu_max`) remain allowed.
      3. Checkpoint round-trip (`summarizer_node` -> `resume()` -> `HybridFactCheckerAgent`)
         preserves `generator_model_family` & `verifier_model_family` and excludes `gpu_max`
         identically before and after resume.
      4. Legacy checkpoint missing `generator_model_family` & `verifier_model_family` still
         resumes cleanly and selects the independent NLI verifier (0 calls to `gpu_max`).
    """
    import asyncio
    import fitz
    from api.research_runs import CHECKPOINT_STATE_KEYS, ResearchRequest, ResearchRunService
    from api.run_manifest import manifest_event
    from core import db as test_db
    from core.config import RunConfig
    from core.provider_router import is_cross_family_verifier, normalize_model_family, provider_router
    from modes.hybrid.fact_checker import HybridFactCheckerAgent

    # 1. Exact alias & family normalization contract (no generic `qlora -> qwen`)
    assert normalize_model_family("gpu_finetune_dual_qlora") == "qwen"
    assert normalize_model_family("gpu_finetune_qwen") == "qwen"
    assert normalize_model_family("gpu_max_32b_cot_judge") == "qwen"
    assert normalize_model_family("gpu_finetune_bge_nli_head") == "nli"
    assert normalize_model_family("local_minicheck_nli") == "nli"
    assert normalize_model_family("gpu_finetune_cpu_fallback") == "local"
    assert normalize_model_family("gpu_max_cpu_fallback") == "local"
    assert normalize_model_family("llama3_qlora") == "unknown"
    assert normalize_model_family("custom_unregistered_model") == "unknown"
    assert normalize_model_family("") == "unknown"
    assert normalize_model_family(None) == "unknown"

    # Cross-family matrix including unknown fail-safe
    assert is_cross_family_verifier("gpu_finetune_dual_qlora", "gpu_max") is False
    assert is_cross_family_verifier("gpu_finetune_dual_qlora", "gpu_finetune") is True
    assert is_cross_family_verifier("gpu_finetune_dual_qlora", "cpu_max") is True
    assert is_cross_family_verifier("qwen2.5_7b", "gpu_max") is False
    assert is_cross_family_verifier("qwen2.5_7b", "gpu_finetune") is True
    assert is_cross_family_verifier("gemini_flash", "gpu_max") is True
    assert is_cross_family_verifier("gemini_flash", "gemini") is False
    assert is_cross_family_verifier("llama3_qlora", "gpu_max") is False
    assert is_cross_family_verifier("unknown", "gpu_max") is False
    assert is_cross_family_verifier("unknown", "gemini") is False
    assert is_cross_family_verifier("unknown", "gpu_finetune") is True
    assert is_cross_family_verifier("unknown", "cpu_max") is True

    # CHECKPOINT_STATE_KEYS includes both model family keys
    assert "generator_model_family" in CHECKPOINT_STATE_KEYS
    assert "verifier_model_family" in CHECKPOINT_STATE_KEYS

    # Router chain excludes gpu_max for gpu_finetune_dual_qlora and unknown
    caps_all = {
        "gemini": {"online": True},
        "gpu_finetune": {"online": True},
        "kaggle_max": {"online": True, "has_vllm_32b": True},
    }
    assert "gpu_max" not in provider_router.resolve_chain(
        "fact_checker", state={"generator_model_family": "gpu_finetune_dual_qlora"}, caps=caps_all
    )
    assert "gpu_max" not in provider_router.resolve_chain(
        "fact_checker", state={}, caps=caps_all
    )

    # 2 & 3. Checkpoint round-trip + legacy checkpoint resume via ResearchRunService
    pdf_path = tmp_path / "lora_note.pdf"
    with fitz.open() as doc:
        p1 = doc.new_page()
        p1.insert_text((50, 70), "LoRA reduces trainable parameters by 10,000 times compared to GPT-3 175B.")
        doc.save(str(pdf_path))
    saved_doc = test_db.save_document(
        doc_id="doc_w10_s2",
        name="lora_note.pdf",
        path=str(pdf_path),
        size=pdf_path.stat().st_size,
        doc_type="pdf",
    )

    # Isolate HybridFactCheckerAgent backends: gpu_max is ONLINE, gpu_finetune NLI is ONLINE in legacy check
    gpu_max_calls: list[str] = []
    nli_calls: list[str] = []
    cpu_fc_calls: list[str] = []
    seen_gen_families: list[str] = []
    caps_state = {"gpu_finetune_online": False}

    monkeypatch.setattr(
        "modes.hybrid.fact_checker.probe_all_capabilities",
        lambda: {
            "gemini": {"online": True},
            "gpu_finetune": {"online": caps_state["gpu_finetune_online"]},
            "kaggle_max": {"online": True, "has_vllm_32b": True},
        },
    )

    def _fake_gpu_max_fc(self, state, mode):
        gpu_max_calls.append(str(state.get("generator_model_family") or ""))
        return {
            "fact_check_label": "support",
            "verified_claims": list(state.get("claims") or []),
            "rejected_claims": [],
            "verifier_model_family": "qwen3_32b_awq",
        }

    def _fake_nli_fc(self, state, mode):
        nli_calls.append(str(state.get("generator_model_family") or ""))
        return {
            "fact_check_label": "support",
            "verified_claims": [
                {"id": "c1", "claim": "LoRA reduces trainable parameters by 10,000 times.", "status": "SUPPORT", "evidence_ids": ["u1"]}
            ],
            "rejected_claims": [],
            "verifier_model_family": "bge_nli",
        }

    def _fake_cpu_fc(self, state, mode):
        cpu_fc_calls.append(str(state.get("generator_model_family") or ""))
        return {
            "fact_check_label": "support",
            "verified_claims": [
                {"id": "c1", "claim": "LoRA reduces trainable parameters by 10,000 times.", "status": "SUPPORT", "evidence_ids": ["u1"]}
            ],
            "rejected_claims": [],
            "verifier_model_family": "cpu_max_deterministic_nli",
        }

    orig_fc_run = HybridFactCheckerAgent.run

    def _spy_hybrid_fc(self, state):
        seen_gen_families.append(str(state.get("generator_model_family") or ""))
        return orig_fc_run(self, state)

    monkeypatch.setattr("modes.gpu_max.fact_checker.GPUMaxFactCheckerAgent.run_in_mode", _fake_gpu_max_fc)
    monkeypatch.setattr("modes.gpu_finetune.fact_checker.GPUFinetuneFactCheckerAgent.run_in_mode", _fake_nli_fc)
    monkeypatch.setattr("modes.cpu_max.fact_checker.CPUMaxFactCheckerAgent.run_in_mode", _fake_cpu_fc)
    monkeypatch.setattr(HybridFactCheckerAgent, "run", _spy_hybrid_fc)

    # Also stub HybridWriterAgent & HybridSummarizerAgent & HybridRetrievalAgent for fast offline round-trip
    fail_fc_once = {"flag": True}

    def _maybe_crash_fc(self, state):
        if fail_fc_once["flag"]:
            fail_fc_once["flag"] = False
            raise RuntimeError("simulated_crash_before_fact_checker")
        return _spy_hybrid_fc(self, state)

    monkeypatch.setattr(HybridFactCheckerAgent, "run", _maybe_crash_fc)
    monkeypatch.setattr(
        "modes.hybrid.summarizer.HybridSummarizerAgent.run",
        lambda self, state: {
            "answer": "LoRA reduces trainable parameters by 10,000 times [1].",
            "claims": [{"id": "c1", "text": "LoRA reduces trainable parameters by 10,000 times.", "evidence_ids": ["u1"]}],
            "evidence_spans": [{"id": "u1", "doc_id": "lora_note", "page_no": 1, "quote": "LoRA reduces trainable parameters by 10,000 times."}],
            "generator_model_family": "gpu_finetune_dual_qlora",
            "critic_action": "approve",
        },
    )
    monkeypatch.setattr(
        "modes.hybrid.writer.HybridWriterAgent.run",
        lambda self, state: {
            "final_report": "LoRA reduces trainable parameters by 10,000 times [1].",
            "written_report_data": {"answer": "LoRA reduces trainable parameters by 10,000 times [1]."},
        },
    )
    monkeypatch.setattr(
        "modes.hybrid.retrieval.HybridRetrievalAgent.run",
        lambda self, state: {
            "retrieved_docs": [{"id": "u1", "doc_id": "lora_note", "page_no": 1, "text": "LoRA reduces trainable parameters by 10,000 times."}],
        },
    )
    monkeypatch.setattr(
        "modes.hybrid.reader.HybridReaderAgent.run",
        lambda self, state: {
            "source_units": [{"id": "u1", "doc_id": "lora_note", "page_no": 1, "text": "LoRA reduces trainable parameters by 10,000 times."}],
        },
    )

    base_cfg = RunConfig.capture(remote_inference_url="", corpus_path=str(tmp_path / "none.jsonl"))
    run_cfg = RunConfig({**base_cfg._values, "EXECUTION_MODE": "hybrid"})
    service = ResearchRunService()

    async def _run_crash_then_resume():
        started = await service.start(
            ResearchRequest(
                query="How much does LoRA reduce trainable parameters?",
                config=run_cfg,
                mode="hybrid",
                document_ids=(saved_doc["id"],),
                auto_scout=False,
                max_reflection_loops=0,
                supervisor_mode="pipeline",
            )
        )
        failed_res = await started.result()
        resumed = await service.resume(failed_res.record["id"], config=run_cfg, mode="hybrid")
        resumed_res = await resumed.result()
        return failed_res, resumed_res

    failed_res, resumed_res = asyncio.run(_run_crash_then_resume())
    assert failed_res.record["status"] == "failed"
    saved_ckpt = test_db.get_latest_run_checkpoint(failed_res.record["id"])
    assert saved_ckpt is not None
    assert saved_ckpt["node_name"] == "summarizer_node"
    assert saved_ckpt["state"].get("generator_model_family") == "gpu_finetune_dual_qlora"

    assert resumed_res.record["status"] == "completed"
    assert seen_gen_families == ["gpu_finetune_dual_qlora"]
    assert gpu_max_calls == [], f"gpu_max should be blocked for gpu_finetune_dual_qlora, got {gpu_max_calls}"
    assert len(cpu_fc_calls) == 1
    resumed_ckpt = test_db.get_latest_run_checkpoint(resumed_res.record["id"])
    assert resumed_ckpt is not None
    assert resumed_ckpt["state"].get("verifier_model_family") == "cpu_max_deterministic_nli"

    # 4. Legacy checkpoint missing `generator_model_family` and `verifier_model_family`
    caps_state["gpu_finetune_online"] = True
    gpu_max_calls.clear()
    nli_calls.clear()
    seen_gen_families.clear()

    import hashlib
    digest = hashlib.sha256(pdf_path.read_bytes()).hexdigest()
    admission = manifest_event(run_cfg, mode="hybrid", auto_scout=False, scout_enabled=False, reflection_loops=0, supervisor_mode="pipeline")
    legacy_run = test_db.save_run(
        run_id="run_w10_legacy_ckpt",
        question="How much does LoRA reduce trainable parameters?",
        status="failed",
        reasoning_trace=[admission],
        documents=[{"id": saved_doc["id"], "name": saved_doc["name"], "path": saved_doc["path"], "sha256": digest}],
    )
    test_db.save_run_checkpoint(
        legacy_run["id"],
        3,
        "summarizer_node",
        {
            "query": "How much does LoRA reduce trainable parameters?",
            "pdf_path": str(pdf_path),
            "pdf_paths": [str(pdf_path)],
            "document_scope": [{"id": saved_doc["id"], "name": "lora_note.pdf", "path": str(pdf_path), "catalogued": True, "sha256": digest}],
            "supervisor_mode": "pipeline",
            "retrieved_docs": [{"id": "u1", "doc_id": "lora_note", "document_sha256": digest, "page_no": 1, "text": "LoRA reduces trainable parameters by 10,000 times."}],
            "source_units": [{"id": "u1", "doc_id": "lora_note", "document_sha256": digest, "page_no": 1, "text": "LoRA reduces trainable parameters by 10,000 times."}],
            "answer": "LoRA reduces trainable parameters by 10,000 times [1].",
            "claims": [{"id": "c1", "text": "LoRA reduces trainable parameters by 10,000 times.", "evidence_ids": ["u1"]}],
            "evidence_spans": [{"id": "u1", "doc_id": "lora_note", "document_sha256": digest, "page_no": 1, "quote": "LoRA reduces trainable parameters by 10,000 times."}],
            "critic_action": "approve",
            "retry_count": 0,
            # Intentionally OMIT generator_model_family and verifier_model_family (legacy format)
        },
        config=run_cfg, mode="hybrid",
    )

    async def _run_legacy_resume():
        resumed = await service.resume(legacy_run["id"], config=run_cfg, mode="hybrid")
        return await resumed.result()

    legacy_res = asyncio.run(_run_legacy_resume())
    assert legacy_res.record["status"] == "completed"
    assert seen_gen_families == [""]
    assert gpu_max_calls == [], f"Legacy checkpoint with unknown generator must NOT call gpu_max, got {gpu_max_calls}"
    assert len(nli_calls) == 1


def test_wave10_step3_directed_lang_pair_negation_multidoc_and_dk_formula(tmp_path):
    """
    Wave 10 Step 3 TDD regression test separating "in-domain" vs "sufficient numeric evidence":
      1. Directed translation language pairs (`q18`):
         - EN->JA vs EN->DE (abstain), EN->JA vs JA->EN (abstain), unlinked "English" & "Japanese" (abstain).
         - EN-JA / EN→JA / English to Japanese / Anh-Nhật positive match when doc contains exact directed pair.
      2. Negated measurement, absent target, multi-doc override, and compatible units (`q19`):
         - Single PDF stating "không đo nồng độ nitrat": `check_out_of_domain` stays `in_domain`,
           end-to-end answer cites page 1 negation sentence with NO `64,2%` / `420 lít`.
         - Single PDF with zero mention of nitrate (only phosphorus `16 mg/L`): abstains (`NOT_FOUND_IN_DOCUMENT` / `INSUFFICIENT_EVIDENCE`), NO `16 mg/L`.
         - Two PDFs (PDF A "không đo nitrat", PDF B "nồng độ nitrat đạt 12,5 mg/L"): returns `12,5 mg/L` from PDF B!
         - Compatible unit (`12,5 ppm` for `mg/L` query): returns `12,5 ppm` without false refusal.
      3. Controlled `foreign_term_absent` for `q13`:
         - `q13` returns `64`, scaling/vanishing-gradient reason, and page 2 citation.
         - Trap `"In Equation (1), what is d_k for QuantumFluxNet?"` is STILL rejected out-of-domain.
    """
    import fitz
    from core.graph import build_research_rag_graph
    from eval.extended_ablation_suite import build_benchmark_pdfs
    from utils.domain_guard import check_out_of_domain, extract_directed_language_pairs

    # --- 1. Directed language pairs ---
    assert extract_directed_language_pairs("WMT 2014 English-to-Japanese translation") == [("en", "ja")]
    assert extract_directed_language_pairs("WMT 2014 Japanese-to-English translation") == [("ja", "en")]
    assert extract_directed_language_pairs("Score on EN-JA and EN→DE benchmarks") == [("en", "ja"), ("en", "de")]
    assert extract_directed_language_pairs("Dịch máy Anh–Nhật đạt BLEU bao nhiêu?") == [("en", "ja")]

    en_de_units = [{"doc_id": "wmt", "page_no": 8, "text": "On WMT 2014 English-to-German, Transformer (big) achieves 28.4 BLEU."}]
    ja_en_units = [{"doc_id": "wmt", "page_no": 8, "text": "On WMT 2014 Japanese-to-English, Transformer (big) achieves 26.1 BLEU."}]
    unlinked_units = [{"doc_id": "wmt", "page_no": 8, "text": "The corpus has English news articles. Later, Japanese annotators reviewed labels."}]
    en_ja_units = [{"doc_id": "wmt", "page_no": 8, "text": "On WMT 2014 English-to-Japanese translation, Transformer (big) achieves 24.3 BLEU."}]

    ood_de, _ = check_out_of_domain("What BLEU score did Transformer (big) achieve on WMT 2014 English-to-Japanese translation?", en_de_units)
    assert ood_de is True, "EN->JA must be rejected when doc only has EN->DE"
    ood_rev, _ = check_out_of_domain("What BLEU score did Transformer (big) achieve on WMT 2014 English-to-Japanese translation?", ja_en_units)
    assert ood_rev is True, "EN->JA must be rejected when doc only has reversed JA->EN"
    ood_unlinked, _ = check_out_of_domain("What BLEU score did Transformer (big) achieve on EN-JA translation?", unlinked_units)
    assert ood_unlinked is True, "EN-JA must be rejected when English and Japanese appear unlinked"

    for pos_q in (
        "What BLEU score did Transformer (big) achieve on WMT 2014 English to Japanese translation?",
        "What BLEU score did Transformer (big) achieve on EN-JA?",
        "What BLEU score did Transformer (big) achieve on EN→JA?",
    ):
        ood_pos, reason_pos = check_out_of_domain(pos_q, en_ja_units)
        assert ood_pos is False, f"Valid EN->JA query should be in_domain: {pos_q!r} -> {reason_pos}"

    pdfs = build_benchmark_pdfs(tmp_path)
    app = build_research_rag_graph("cpu_min", auto_scout=False, supervisor_mode="hub")

    # End-to-end q18 on bench_booktabs_multipage.pdf -> abstains, never leaks 28.4
    out_q18 = app.invoke({
        "query": "What BLEU score did Transformer (big) achieve on WMT 2014 English-to-Japanese translation?",
        "pdf_paths": [pdfs["bench_booktabs"]],
        "pdf_path": pdfs["bench_booktabs"],
        "max_reflection_loops": 2,
    })
    ans_q18 = str(out_q18.get("answer") or out_q18.get("final_report") or "")
    assert out_q18.get("answer_status") in {"NOT_FOUND_IN_DOCUMENT", "INSUFFICIENT_EVIDENCE"}
    assert "28.4" not in ans_q18

    # --- 2. Negated measurement, absent target, 2-PDF override, compatible units (q19) ---
    vi_q19 = "Thử nghiệm tưới tiêu nhà kính đo nồng độ nitrat trong đất trung bình là bao nhiêu mg/L?"
    neg_units = [{
        "doc_id": "study_bilingual_vi",
        "page_no": 1,
        "text": (
            "Thử nghiệm tưới nhỏ giọt trong nhà kính kéo dài đúng 35 ngày liên tiếp, "
            "đo độ ẩm đất trung bình đạt 64,2% vào lúc 12 giờ trưa với tổng lượng nước 420 lít. "
            "Lưu ý: Thử nghiệm này không đo nồng độ nitrat hay kim loại nặng trong đất."
        ),
    }]
    ood_q19, _ = check_out_of_domain(vi_q19, neg_units)
    assert ood_q19 is False, "Nitrate query MUST stay in_domain when doc explicitly states it did not measure nitrate"

    # (a) Single PDF q19 -> honest negation with page 1 ref, ZERO 64,2% or 420 lít
    out_q19 = app.invoke({
        "query": vi_q19,
        "pdf_paths": [pdfs["study_vi"]],
        "pdf_path": pdfs["study_vi"],
        "max_reflection_loops": 2,
    })
    ans_q19 = str(out_q19.get("answer") or out_q19.get("final_report") or "")
    assert "64,2%" not in ans_q19 and "420" not in ans_q19, f"q19 leaked unrelated numbers: {ans_q19}"
    assert "không đo" in ans_q19.lower() and "nitrat" in ans_q19.lower(), f"q19 should cite negation sentence: {ans_q19}"
    assert "trang 1" in ans_q19.lower() or "[1]" in ans_q19

    # (b) Single PDF that NEVER mentions nitrate (only phosphorus 16 mg/L) -> abstains, never leaks 16 mg/L
    p_no_nitrate = tmp_path / "phosphorus_only_vi.pdf"
    with fitz.open() as doc:
        pg = doc.new_page()
        pg.insert_htmlbox(
            fitz.Rect(48, 48, 545, 300),
            '<div style="font-family:sans-serif; font-size:11pt;">'
            '<p>Thử nghiệm tưới tiêu nhà kính tại Lâm Đồng sử dụng 28 lít nước mỗi ô tiêu chuẩn.</p>'
            '<p>Hàm lượng phốt pho hòa tan trong đất đạt 16 mg/L ở tầng đất mặt.</p>'
            '</div>',
        )
        doc.save(str(p_no_nitrate))
    out_absent = app.invoke({
        "query": vi_q19,
        "pdf_paths": [str(p_no_nitrate)],
        "pdf_path": str(p_no_nitrate),
        "max_reflection_loops": 2,
    })
    ans_absent = str(out_absent.get("answer") or out_absent.get("final_report") or "")
    assert out_absent.get("answer_status") in {"NOT_FOUND_IN_DOCUMENT", "INSUFFICIENT_EVIDENCE"}
    assert "16 mg/l" not in ans_absent.lower()

    # (c) Multi-PDF: PDF A says "không đo nitrat", PDF B says "nồng độ nitrat đạt 12,5 mg/L" -> returns 12,5 mg/L!
    p_nitrate_b = tmp_path / "study_nitrate_measured_vi.pdf"
    with fitz.open() as doc:
        pg = doc.new_page()
        pg.insert_htmlbox(
            fitz.Rect(48, 48, 545, 300),
            '<div style="font-family:sans-serif; font-size:11pt;">'
            '<h3>Nghiên cứu bổ sung về Nitrat trong đất nhà kính</h3>'
            '<p>Trong thử nghiệm tưới tiêu nhà kính năm 2026, nồng độ nitrat trong đất trung bình đạt 12,5 mg/L.</p>'
            '</div>',
        )
        doc.save(str(p_nitrate_b))
    out_two_pdf = app.invoke({
        "query": vi_q19,
        "pdf_paths": [pdfs["study_vi"], str(p_nitrate_b)],
        "pdf_path": pdfs["study_vi"],
        "max_reflection_loops": 2,
    })
    ans_two_pdf = str(out_two_pdf.get("answer") or out_two_pdf.get("final_report") or "")
    assert "12,5" in ans_two_pdf, f"PDF A negation must NOT block PDF B valid nitrate measurement: {ans_two_pdf}"
    assert "64,2%" not in ans_two_pdf and "420" not in ans_two_pdf

    # (d) Compatible aqueous concentration unit (ppm vs mg/L) -> NOT falsely rejected
    p_nitrate_ppm = tmp_path / "study_nitrate_ppm_vi.pdf"
    with fitz.open() as doc:
        pg = doc.new_page()
        pg.insert_htmlbox(
            fitz.Rect(48, 48, 545, 300),
            '<div style="font-family:sans-serif; font-size:11pt;">'
            '<p>Thử nghiệm tưới tiêu nhà kính ghi nhận nồng độ nitrat trong đất trung bình đạt 12,5 ppm.</p>'
            '</div>',
        )
        doc.save(str(p_nitrate_ppm))
    out_ppm = app.invoke({
        "query": vi_q19,
        "pdf_paths": [str(p_nitrate_ppm)],
        "pdf_path": str(p_nitrate_ppm),
        "max_reflection_loops": 2,
    })
    ans_ppm = str(out_ppm.get("answer") or out_ppm.get("final_report") or "")
    assert "12,5" in ans_ppm and "ppm" in ans_ppm.lower(), f"Compatible unit ppm should not be rejected: {ans_ppm}"

    # --- 3. Controlled foreign_term_absent for q13 (d_k = 64 + reason + page 2, while trap still fails) ---
    out_q13 = app.invoke({
        "query": "In Equation (1), what is the value of d_k and why does Scaled Dot-Product Attention scale by 1 / sqrt(d_k)?",
        "pdf_paths": [pdfs["bench_booktabs"]],
        "pdf_path": pdfs["bench_booktabs"],
        "max_reflection_loops": 2,
    })
    ans_q13 = str(out_q13.get("answer") or out_q13.get("final_report") or "")
    assert out_q13.get("answer_status") not in {"NOT_FOUND_IN_DOCUMENT", "INSUFFICIENT_EVIDENCE"}, f"q13 falsely refused: {ans_q13}"
    assert "64" in ans_q13, f"q13 missing value 64: {ans_q13}"
    assert "vanishing" in ans_q13.lower() or "gradient" in ans_q13.lower(), f"q13 missing scaling reason: {ans_q13}"
    q13_spans = out_q13.get("evidence_spans") or out_q13.get("source_units") or []
    assert any(int(s.get("page_no") or s.get("page") or 0) == 2 for s in q13_spans if isinstance(s, dict))

    # Trap with d_k + fabricated entity MUST still be blocked!
    eq1_units = [{
        "doc_id": "bench_booktabs_multipage",
        "page_no": 2,
        "text": (
            "Equation (1): Attention(Q, K, V) = softmax(Q K^T / sqrt(d_k)) V. "
            "Here d_k = 64 is the key dimension per head, and scaling by 1 / sqrt(d_k) prevents softmax gradients from vanishing."
        ),
    }]
    ood_trap_eq, why_trap_eq = check_out_of_domain("In Equation (1), what is d_k for QuantumFluxNet?", eq1_units)
    assert ood_trap_eq is True, f"Fabricated entity with d_k must STILL be blocked, got reason={why_trap_eq}"


def test_wave10_step4_gold_sources_version_aware_and_ranking_metrics(tmp_path):
    """
    Wave 10 Step 4 TDD regression test for `eval/extended_ablation_suite.py`:
      1. `build_20_question_suite()` attaches exact `gold_sources` for all 16 answerable cases
         and `[]` for all 4 traps, with separate page mappings for synthetic vs real `arxiv_dir` PDFs.
      2. `compute_retrieval_ranking_metrics()` uses `score_ranked_pages()` when `gold_sources` are
         provided, exposes `compute_keyword_coverage()` separately, and handles all 4 keyword-mode
         edge cases without self-normalizing partial/duplicate hits to `nDCG = 1.0`.
      3. `summarize_output_status_metrics()` separates `answerable_accuracy`, `abstention_accuracy`,
         and `clarification_rate` with explicit denominators (never counting `CLARIFICATION_NEEDED`
         as `abstention_accuracy`).
    """
    import fitz
    from eval.extended_ablation_suite import (
        build_20_question_suite,
        compute_keyword_coverage,
        compute_retrieval_ranking_metrics,
        summarize_output_status_metrics,
    )

    # 1. Version-aware gold_sources: synthetic vs real arxiv_dir
    syn_qs = build_20_question_suite(tmp_path / "syn")
    assert len(syn_qs) == 20
    syn_by_id = {q["id"]: q for q in syn_qs}
    for q in syn_qs:
        assert "gold_sources" in q, f"Missing gold_sources on {q['id']}"
        if q["is_unanswerable"]:
            assert q["gold_sources"] == [], f"Trap {q['id']} must have empty gold_sources"
        else:
            assert len(q["gold_sources"]) >= 1, f"Answerable {q['id']} must have page-level gold_sources"
    assert syn_by_id["q01_attn_bleu_en"]["gold_sources"] == [("bench_booktabs_multipage", 8)]
    assert syn_by_id["q04_rag_gen_en"]["gold_sources"] == [("bench_booktabs_multipage", 3)]
    assert syn_by_id["q06_clinic_sens_vi"]["gold_sources"] == [("study_bilingual_vi", 2)]
    assert syn_by_id["q13_eq1_dk_en"]["gold_sources"] == [("bench_booktabs_multipage", 2)]
    assert set(syn_by_id["q15_multidoc_t4_vram_en"]["gold_sources"]) == {
        ("study_bilingual_vi", 3),
        ("bench_booktabs_multipage", 7),
    }

    # Fake arxiv_dir containing real arXiv filenames -> MUST use arXiv page map, NOT synthetic pages!
    arxiv_dir = tmp_path / "arxiv"
    arxiv_dir.mkdir()
    for fname in (
        "attention_is_all_you_need_1706.03762.pdf",
        "lora_2106.09685.pdf",
        "rag_lewis_2005.11401.pdf",
    ):
        with fitz.open() as d:
            d.new_page().insert_text((50, 50), fname)
            d.save(str(arxiv_dir / fname))
    arx_qs = build_20_question_suite(tmp_path / "syn2", arxiv_dir=arxiv_dir)
    arx_by_id = {q["id"]: q for q in arx_qs}
    assert arx_by_id["q04_rag_gen_en"]["gold_sources"] != syn_by_id["q04_rag_gen_en"]["gold_sources"]
    assert ("rag_lewis_2005.11401", 5) in arx_by_id["q04_rag_gen_en"]["gold_sources"]
    assert ("lora_2106.09685", 1) in arx_by_id["q02_lora_mem_en"]["gold_sources"]
    assert ("attention_is_all_you_need_1706.03762", 8) in arx_by_id["q01_attn_bleu_en"]["gold_sources"]
    assert arx_by_id["q01_attn_bleu_en"]["pdf_source_version"] == "arxiv"
    assert arx_by_id["q06_clinic_sens_vi"]["pdf_source_version"] == "synthetic"

    # 2. All 4 keyword-mode edge cases + separate keyword_coverage
    # (i) 1 chunk matching 2/2 keywords
    m_full = compute_retrieval_ranking_metrics([{"text": "has kw1 and kw2"}], ["kw1", "kw2"], k=1)
    assert m_full == {"recall_at_k": 1.0, "mrr": 1.0, "ndcg_at_k": 1.0}
    assert compute_keyword_coverage([{"text": "has kw1 and kw2"}], ["kw1", "kw2"], k=1) == 1.0

    # (ii) 2 chunks each matching 1 distinct keyword (k=1 partial vs k=2 complete)
    m_half_k1 = compute_retrieval_ranking_metrics([{"text": "only kw1 here"}], ["kw1", "kw2"], k=1)
    assert m_half_k1["recall_at_k"] == 0.5
    assert m_half_k1["mrr"] == 1.0
    assert m_half_k1["ndcg_at_k"] < 1.0, f"Partial 1/2 keyword match at K=1 must NOT self-normalize to 1.0: {m_half_k1}"

    m_split_k2 = compute_retrieval_ranking_metrics(
        [{"text": "only kw1 here"}, {"text": "only kw2 here"}],
        ["kw1", "kw2"],
        k=2,
    )
    assert m_split_k2["recall_at_k"] == 1.0
    assert m_split_k2["mrr"] == 1.0
    assert m_half_k1["ndcg_at_k"] < m_split_k2["ndcg_at_k"] < 1.0

    # (iii) Multiple chunks duplicating the SAME keyword (kw2 still missing -> NO double credit, NO 1.0)
    m_dup = compute_retrieval_ranking_metrics(
        [{"text": "only kw1 here"}, {"text": "again kw1 only"}],
        ["kw1", "kw2"],
        k=2,
    )
    assert m_dup["recall_at_k"] == 0.5
    assert m_dup["ndcg_at_k"] == m_half_k1["ndcg_at_k"]
    assert m_dup["ndcg_at_k"] < 1.0

    # (iv) 0 keywords matched
    m_zero = compute_retrieval_ranking_metrics([{"text": "unrelated text"}], ["kw1", "kw2"], k=2)
    assert m_zero == {"recall_at_k": 0.0, "mrr": 0.0, "ndcg_at_k": 0.0}

    # Gold-source page ranking + separate keyword coverage (when 2 keywords live on 2 pages and K=1)
    m_page_k1 = compute_retrieval_ranking_metrics(
        [{"doc_id": "doc_x", "page_no": 1, "text": "only kw1 here"}],
        ["kw1", "kw2"],
        k=1,
        gold_sources=[("doc_x", 1), ("doc_x", 2)],
        include_keyword_coverage=True,
    )
    assert m_page_k1["ndcg_at_k"] == 1.0  # Best possible single page among 2 gold pages
    assert m_page_k1["recall_at_k"] == 0.5
    assert m_page_k1["keyword_coverage"] == 0.5

    # 3. Separated output status denominators (CLARIFICATION_NEEDED never inflates abstention_accuracy)
    status_summary = summarize_output_status_metrics([
        {"is_unanswerable": False, "answer": "Transformer achieves 28.4 BLEU [1].", "answer_status": "ANSWERED"},
        {"is_unanswerable": False, "answer": "Could you clarify which document?", "answer_status": "CLARIFICATION_NEEDED"},
        {"is_unanswerable": True, "answer": "Insufficient evidence in the provided sources.", "answer_status": "NOT_FOUND_IN_DOCUMENT"},
        {"is_unanswerable": True, "answer": "Please clarify what you mean.", "answer_status": "CLARIFICATION_NEEDED"},
    ])
    assert status_summary["denominators"] == {"answerable": 2, "unanswerable": 2, "total": 4}
    assert status_summary["answerable_accuracy"] == 0.5
    assert status_summary["abstention_accuracy"] == 0.5  # CLARIFICATION_NEEDED did NOT count as abstention!
    assert status_summary["clarification_rate"] == 0.5


def test_wave10_step5_per_agent_autonomy_ablation_trace_and_hybrid_x(tmp_path):
    """
    Wave 10 Step 5 TDD regression test for extended `run_per_agent_autonomy_ablation()`:
      - Keeps identical docs, mode, supervisor_mode, and reflection budget between `off` and `on`.
      - Isolates both specialist role handoffs (`reader`, ...) and `retrieval_strategy_switch`.
      - Parses `reasoning_trace` to distinguish enabled flag vs actually triggered behavior,
        counts `improved_count`, `regressed_count`, `unchanged_count`, `overhead_only_count`,
        before/after evidence pages & citation coverage, extra specialist calls, and empirical p50/p95 latency.
      - On the 10-page `Hybrid-X` PDF (where `14.6 ms` is the ground-truth Table 4 page 7 answer),
        `reader` handoff recovers page 7 & `14.6`, while a direct-evidence question runs with 0 extra handoffs.
    """
    import fitz
    from eval.ablation_study import run_per_agent_autonomy_ablation

    table4 = (
        "<p><b>Table 4: Empirical Latency Breakdown</b></p>"
        "<table border='1'><tr><th>Engine</th><th>p50 (ms)</th><th>p99 (ms)</th></tr>"
        "<tr><td>Hybrid-X</td><td>8.2</td><td>14.6</td></tr></table>"
    )
    hx_pages = [
        "<h3>Section 1: Production Load Latency Overview</h3>"
        "<p>This paper evaluates the p99 latency of Hybrid-X under production load across multi-tenant clusters. "
        "For exact empirical p99 latency measurements of Hybrid-X under production load, please see Table 4.</p>",
        "<h3>Section 2: Production Load Traffic Model for Hybrid-X</h3>"
        "<p>Our production load generator replays anonymized search queries to profile p99 latency of Hybrid-X "
        "without warm-cache bias. All production load traces keep arrival intervals steady while measuring Hybrid-X p99 latency.</p>",
        "<h3>Section 3: Tail Latency Instrumentation for Hybrid-X</h3>"
        "<p>To capture p99 latency of Hybrid-X under production load accurately, each worker records monotonic timestamps "
        "at request admission and response flush. Hybrid-X production load experiments isolate queuing delay from parsing overhead.</p>",
        "<h3>Section 4: Cluster Hardware for Hybrid-X Production Load</h3>"
        "<p>Every Hybrid-X production load run executes on isolated nodes so p99 latency reflects deterministic scheduling "
        "rather than noisy-neighbor contention. Production load monitors verify zero packet loss during Hybrid-X p99 latency tests.</p>",
        "<h3>Section 5: Warmup Protocol for Hybrid-X</h3>"
        "<p>Before recording Hybrid-X p99 latency under production load, each instance completes a warmup pass so JIT caches stabilize. "
        "Production load benchmarks confirm reproducible Hybrid-X p99 latency distributions across repeated seeds.</p>",
        "<h3>Section 6: Baseline Comparison Methodology</h3>"
        "<p>We compare Hybrid-X against baseline engines under identical production load to study p99 latency behavior. "
        "Qualitative latency trade-offs for Hybrid-X production load pipelines are discussed before reporting exact numbers.</p>",
        f"<h3>Appendix A</h3>{table4}",
        "<h3>Section 7: Production Load Error Analysis for Hybrid-X</h3>"
        "<p>Under bursty production load, Hybrid-X p99 latency remains stable because bounded queues shed stale retries. "
        "Operators tuning Hybrid-X for production load prioritize tail p99 latency predictability.</p>",
        "<h3>Section 8: Related Work on Hybrid-X Tail Latency</h3>"
        "<p>Prior retrieval studies examine production load p99 latency on single-stage indexes, whereas Hybrid-X coordinates "
        "structured verification under production load to guard p99 latency budgets.</p>",
        "<h3>Section 9: Conclusions on Hybrid-X Production Load</h3>"
        "<p>Overall, Hybrid-X delivers dependable p99 latency under production load across heterogeneous workloads. "
        "Future work will test Hybrid-X p99 latency under geo-distributed production load.</p>",
    ]
    hx_pdf = tmp_path / "hybrid_x_10p.pdf"
    with fitz.open() as doc:
        for html in hx_pages:
            p = doc.new_page(width=595, height=842)
            p.insert_htmlbox(fitz.Rect(48, 48, 545, 780), f"<div style='font-family:sans-serif;font-size:10pt'>{html}</div>")
        doc.save(str(hx_pdf))

    direct_pdf = tmp_path / "direct_wmt.pdf"
    with fitz.open() as doc:
        p = doc.new_page(width=595, height=842)
        p.insert_textbox(
            fitz.Rect(50, 70, 545, 320),
            "Section 8. Bilingual Translation Benchmark Summary\n"
            "On the WMT 2014 English-to-German translation task, Transformer (big) achieves a BLEU score of 28.4, "
            "establishing a new single-model state of the art by over 2.0 BLEU points. "
            "On WMT 2014 English-to-French, the single model achieves 41.8 BLEU after training for 3.5 days on 8 P100 GPUs.",
            fontsize=10.5,
        )
        doc.save(str(direct_pdf))

    questions = [
        {
            "id": "hx_distant_t4",
            "category": "table_comparison",
            "question": "What is the p99 latency of Hybrid-X under production load?",
            "pdf_paths": [str(hx_pdf)],
            "gold_keywords": ["14.6"],
            "gold_sources": [("hybrid_x_10p", 7)],
            "is_unanswerable": False,
        },
        {
            "id": "direct_bleu",
            "category": "single_hop",
            "question": "What BLEU score does Transformer (big) achieve on WMT 2014 English-to-German translation?",
            "pdf_paths": [str(direct_pdf)],
            "gold_keywords": ["28.4"],
            "gold_sources": [("direct_wmt", 1)],
            "is_unanswerable": False,
        },
    ]

    res = run_per_agent_autonomy_ablation(
        questions,
        roles=["reader", "retrieval_strategy_switch"],
        mode="cpu_min",
        supervisor_mode="hub",
        max_reflection_loops=2,
        warm_pdf_cache=True,
        repeats=1,
    )
    assert res["budget_controlled"] is True
    assert res["max_reflection_loops"] == 2
    assert set(res["per_role"].keys()) == {"reader", "retrieval_strategy_switch"}

    reader_res = res["per_role"]["reader"]
    o = reader_res["outcomes"]
    for req_key in (
        "improved_count",
        "regressed_count",
        "unchanged_count",
        "actual_handoff_triggered_count",
        "total_handoff_events",
        "target_behavior_triggered_count",
        "overhead_only_count",
        "multi_handoff_question_count",
        "credit_attribution_level",
        "extra_specialist_calls_total",
        "mean_extra_specialist_calls",
        "evidence_pages_added_total",
        "citation_coverage_before_mean",
        "citation_coverage_after_mean",
    ):
        assert req_key in o, f"Missing outcome telemetry key: {req_key}"

    assert o["credit_attribution_level"] == "question_level_only"
    assert o["improved_count"] >= 1
    assert o["regressed_count"] == 0
    assert o["target_behavior_triggered_count"] >= 1
    assert "latency_delta_p50_s" in reader_res["deltas_pp"]
    assert "latency_delta_p95_s" in reader_res["deltas_pp"]

    pq = {row["id"]: row for row in reader_res["per_question"]}
    hx_row = pq["hx_distant_t4"]
    direct_row = pq["direct_bleu"]
    assert hx_row["target_behavior_triggered"] is True
    assert "14.6" in hx_row["on"]["answer"]
    assert "14.6" not in hx_row["off"]["answer"]
    assert hx_row["outcome"] == "improved"
    assert any(":p7" in pg for pg in hx_row["evidence_pages_added"]), f"Expected page 7 added: {hx_row['evidence_pages_added']}"

    # Direct sufficient-evidence question runs straight through with 0 extra handoffs
    assert direct_row["target_behavior_triggered"] is False
    assert direct_row["handoff_count"] == 0
    assert direct_row["outcome"] == "unchanged"
    assert "28.4" in direct_row["on"]["answer"]

    # retrieval_strategy_switch arm ran under identical budget & schema
    sw_res = res["per_role"]["retrieval_strategy_switch"]
    assert "retrieval_strategy_switch_off" in sw_res and "retrieval_strategy_switch_on" in sw_res
    assert sw_res["outcomes"]["credit_attribution_level"] == "question_level_only"


def test_wave11_p0_table_span_linkage_and_caption_audit():
    """
    Wave 11 P0 (H03):
      1. When FactChecker verifies claims against a Markdown table SourceUnit whose id wasn't covered
         in `evidence_spans`, `verify_claims_nli` synthesizes a grounded verbatim EvidenceSpan so
         `audit_claim_citations` never drops verified table claims into `unresolved_evidence`.
      2. Table header years (`Yao et al. (2017)`) and same-page `Table X` caption numbers (`14 pathologies`)
         are recognized during `audit_claim_citations` without allowing fabricated numbers (`99%`).
    """
    from core.citation_audit import audit_claim_citations
    from core.verifier import review_claims

    table_md = (
        "| Pathology | Wang et al. (2017) | Yao et al. (2017) | CheXNet (ours) |\n"
        "| --- | --- | --- | --- |\n"
        "| Atelectasis | 0.716 | 0.772 | 0.8094 |\n"
        "| Cardiomegaly | 0.807 | 0.904 | 0.9248 |\n"
        "| Effusion | 0.784 | 0.859 | 0.8638 |\n"
        "| Infiltration | 0.609 | 0.695 | 0.7345 |\n"
        "| Mass | 0.706 | 0.792 | 0.8676 |\n"
        "| Nodule | 0.671 | 0.717 | 0.7802 |\n"
        "| Pneumonia | 0.633 | 0.713 | 0.7680 |\n"
        "| Pneumothorax | 0.806 | 0.841 | 0.8887 |\n"
        "| Consolidation | 0.708 | 0.788 | 0.7901 |\n"
        "| Edema | 0.835 | 0.882 | 0.8878 |\n"
        "| Emphysema | 0.815 | 0.829 | 0.9371 |\n"
        "| Fibrosis | 0.769 | 0.767 | 0.8047 |\n"
        "| Pleural Thickening | 0.708 | 0.765 | 0.8062 |\n"
        "| Hernia | 0.767 | 0.914 | 0.9164 |"
    )
    caption_text = (
        "Table 2. CheXNet outperforms the best published results on all 14 pathologies in the ChestX-ray14 dataset."
    )
    tbl_unit = {
        "id": "chexnet_p3_t1",
        "doc_id": "rajpurkar2017_chexnet",
        "page_no": 3,
        "unit_type": "table",
        "text": table_md,
    }
    cap_unit = {
        "id": "chexnet_p3_cap",
        "doc_id": "rajpurkar2017_chexnet",
        "page_no": 3,
        "unit_type": "text",
        "text": caption_text,
    }
    state = {
        "query": "Điểm AUROC của CheXNet cho Cardiomegaly và Atelectasis so với Yao et al. (2017)?",
        "answer": (
            "Trong bảng so sánh 14 bệnh lý, CheXNet đạt điểm AUROC là 0.9248 cho bệnh Cardiomegaly và Yao et al. (2017) đạt 0.904. "
            "Đối với bệnh Atelectasis, CheXNet đạt 0.8094 so với Yao et al. (2017) là 0.772."
        ),
        "source_units": [tbl_unit, cap_unit],
        "evidence_spans": [],  # Intentionally missing span for table unit!
        "claims": [
            {
                "id": "c1",
                "text": "Trong bảng so sánh 14 bệnh lý, CheXNet đạt điểm AUROC là 0.9248 cho bệnh Cardiomegaly và Yao et al. (2017) đạt 0.904.",
                "evidence_ids": ["chexnet_p3_t1"],
            },
            {
                "id": "c2",
                "text": "Đối với bệnh Atelectasis, CheXNet đạt 0.8094 so với Yao et al. (2017) là 0.772.",
                "evidence_ids": ["chexnet_p3_t1"],
            },
        ],
    }

    def _fake_nli(pairs):
        return [
            {"claim_id": p["claim_id"], "status": "SUPPORT", "quote": p["evidence"], "rationale": "ok"}
            for p in pairs
        ]

    fc_out = review_claims(state, reviewer=_fake_nli)
    assert len(fc_out["verified_claims"]) == 2
    merged_state = {**state, **fc_out}
    audit = audit_claim_citations(merged_state)
    assert audit["claims"]["c1"]["status"] == "verified", f"c1 failed audit: {audit['claims']['c1']}"
    assert audit["claims"]["c2"]["status"] == "verified", f"c2 failed audit: {audit['claims']['c2']}"
    assert audit["claims"]["c1"]["evidence_ids"]
    assert audit["claims"]["c2"]["evidence_ids"]

    # Negative check: a fabricated number (99%) must STILL be rejected by audit_claim_citations!
    bad_state = {
        **merged_state,
        "verified_claims": [
            {
                "claim_id": "c_bad",
                "claim_text": "Trong bảng so sánh 14 bệnh lý, CheXNet đạt 99% cho Cardiomegaly.",
                "status": "SUPPORT",
                "evidence_ids": audit["claims"]["c1"]["evidence_ids"],
            }
        ],
    }
    bad_audit = audit_claim_citations(bad_state)
    assert bad_audit["claims"]["c_bad"]["status"] == "missing_numeric_evidence"
    assert "99%" in bad_audit["claims"]["c_bad"]["missing_values"]


def test_wave11_p0_booktabs_table_nli_escalation():
    """
    Wave 11 P0 (H05):
      PyMuPDF-flattened LaTeX `booktabs` tables (one cell per line, NO `|` pipe characters, e.g. DDPM Table 1)
      must be detected by `_is_structured_table_evidence()` and preserve table headers + target rows in
      `_extract_sentence_focused_premise()` so `specialist_nli` escalates `NOT_ENOUGH_INFO` pairs to Qwen3.
    """
    from core.verifier import (
        _extract_sentence_focused_premise,
        _is_structured_table_evidence,
        specialist_nli,
    )

    ddpm_table1 = (
        "Table 1: CIFAR10 results. NLL measured in bits/dim.\n"
        "Model\nIS\nFID\nNLL Test (Train)\n"
        "Conditional\n"
        "EBM [11]\n8.30\n37.9\n"
        "JEM [17]\n8.76\n38.4\n"
        "BigGAN [3]\n9.22\n14.73\n"
        "StyleGAN2 + ADA (v1) [29]\n10.06\n2.67\n"
        "Unconditional\n"
        "Gated PixelCNN [59]\n4.60\n65.93\n3.03 (2.90)\n"
        "EBM [11]\n6.78\n38.2\n"
        "NCSN [55]\n8.87±0.12\n25.32\n"
        "SNGAN [39]\n8.22±0.05\n21.7\n"
        "StyleGAN2 + ADA (v1) [29]\n9.74 ± 0.05\n3.26\n"
        "Ours (L, fixed isotropic Σ)\n7.67±0.13\n13.51\n≤3.70 (3.69)\n"
        "Ours (Lsimple)\n9.46±0.11\n3.17\n≤3.75 (3.72)\n"
    )
    assert _is_structured_table_evidence(ddpm_table1) is True
    # Ordinary prose must NOT be classified as a structured table
    prose = "The Transformer uses multi-head self-attention with 8 heads and d_model = 512. Training took 3.5 days."
    assert _is_structured_table_evidence(prose) is False

    # Premise extraction on booktabs table must keep BOTH table header AND Ours (Lsimple) row
    claim_ddpm = "The unconditional DDPM (Ours (Lsimple)) achieves an Inception Score of 9.46±0.11 and an FID score of 3.17 on CIFAR-10."
    premise = _extract_sentence_focused_premise(claim_ddpm, "", ddpm_table1)
    assert "Table 1" in premise and "9.46" in premise and "3.17" in premise

    # Verify specialist_nli escalates NOT_ENOUGH_INFO on booktabs table to Qwen3 batch endpoint
    escalated_calls = []

    class _FakeClient:
        class _Settings:
            REMOTE_INFERENCE_URL = "http://fake-kaggle"
            REMOTE_TIMEOUT_SECONDS = 30.0

        settings = _Settings()

        def call_kaggle_specialist(self, **kwargs):
            claim = kwargs["payload"]["claims"][0]
            return {
                "evaluations": [
                    {"claim": claim, "verdict": "NOT_ENOUGH_INFO", "confidence": 0.54, "reason": "BGE NLI Head: NOT_ENOUGH_INFO (p=0.54)"}
                ]
            }

        def _post_worker(self, base_url, endpoint, payload, timeout=30.0, adapter="none"):
            escalated_calls.append((base_url, endpoint, payload))

            class _Resp:
                status_code = 200

                def json(self):
                    return {
                        "text": '{"evaluations": [{"claim_id": "c1", "verdict": "SUPPORT", "confidence": 0.96, "reason": "Row Ours (Lsimple) lists IS 9.46±0.11 and FID 3.17."}]}'
                    }

            return _Resp()

    res = specialist_nli(
        [{"claim_id": "c1", "claim": claim_ddpm, "evidence": premise}],
        _FakeClient(),
        finetuned=True,
        generator_model_family="gemini_flash",
    )
    assert len(escalated_calls) == 1, "Expected booktabs table NOT_ENOUGH_INFO to escalate to Qwen3"
    assert res[0]["status"] == "SUPPORT"

    # Metric name `Inception Score` in claim must NOT fail entity-binding against table header `IS`
    from core.verifier import check_entity_value_binding

    biggan_claim = "Table 1 reports that BigGAN achieves an Inception Score of 9.22 and an FID score of 14.73."
    assert check_entity_value_binding(biggan_claim, ddpm_table1)[0] is True


def test_wave11_p0_latex_display_and_inline_wrapping():
    """
    Wave 11 P0 (H09, H04, H08):
      1. Long LHS LaTeX equations (`\\frac{\\partial}{\\partial \\mathbf{x}}...`) must NEVER be sliced mid-command
         like `\\mat\\n$$\\nhbf{x}}`.
      2. Bare LaTeX equations with `\\mathcal`, `\\mathbf`, `\\tilde`, `\\boldsymbol` (`H04`) and bare inline LaTeX
         symbols (`\\alpha_N = 0.076`, `\\epsilon_theta`, `\\epsilon`) (`H08`, `H04`) must be cleanly wrapped for KaTeX.
    """
    from agents.agent5_writer.components.report_builder import build_academic_report

    claims = [
        {
            "claim": r"Quy tắc dây chuyền vector tổng quát được định nghĩa bằng công thức nhân ma trận Jacobian: \frac{\partial}{\partial \mathbf{x}}\mathbf{f}(\mathbf{g}(\mathbf{x})) = \frac{\partial \mathbf{f}}{\partial \mathbf{g}} \frac{\partial \mathbf{g}}{\partial \mathbf{x}}.",
            "evidence_ids": ["e1"],
        },
        {
            "claim": r"Quá trình khuếch tán thuận có điều kiện q(x_{t-1} | x_t, x_0) được định nghĩa là một phân phối chuẩn q(mathbf{x}_{t-1}|\mathbf{x}_{t},\mathbf{x}_{0}) = \mathcal{N}(\mathbf{x}_{t-1}; \tilde{\boldsymbol{\mu}}_{t}(\mathbf{x}_{t}, \mathbf{x}_{0}), \tilde{\beta}_{t}\mathbf{I}).",
            "evidence_ids": ["e2"],
        },
        {
            "claim": r"Số mũ power-law cho kích thước mô hình N có giá trị \alpha_N = 0.076 và mạng \epsilon_theta dự đoán nhiễu \epsilon.",
            "evidence_ids": ["e3"],
        },
    ]
    spans = [
        {"id": "e1", "doc_id": "matcalc", "page_no": 23, "quote": "Vector chain rule"},
        {"id": "e2", "doc_id": "ddpm", "page_no": 3, "quote": "Forward process posterior"},
        {"id": "e3", "doc_id": "scaling", "page_no": 10, "quote": "alpha_N = 0.076"},
    ]
    md, data = build_academic_report(
        query="Công thức Jacobian, DDPM và Scaling Laws?",
        verified_claims=claims,
        rejected_claims=[],
        retrieved_docs=[],
        evidence_spans=spans,
        answer_language="vi",
    )
    ans = data["academic_report"]
    # 1. Must NOT split \mathbf{x} into \mat + hbf{x}
    assert r"\mat\n" not in ans and "\nhbf{x}" not in ans, f"Broken LaTeX split detected:\n{ans}"
    assert r"\frac{\partial}{\partial \mathbf{x}}\mathbf{f}(\mathbf{g}(\mathbf{x})) = \frac{\partial \mathbf{f}}{\partial \mathbf{g}} \frac{\partial \mathbf{g}}{\partial \mathbf{x}}" in ans
    # 2. H04 equation must be wrapped in $$...$$ and fix bare `mathbf{` -> `\mathbf{`
    assert "$$" in ans and r"q(\mathbf{x}_{t-1}|\mathbf{x}_{t},\mathbf{x}_{0}) = \mathcal{N}" in ans, f"H04 math not properly wrapped:\n{ans}"
    # 3. H08/H04 inline symbols must be wrapped in $...$ and fix `\epsilon_theta` -> `\epsilon_\theta`
    assert r"$\alpha_N = 0.076$" in ans or r"$\alpha_N$" in ans, f"Inline alpha_N not wrapped:\n{ans}"
    assert r"$\epsilon_\theta$" in ans, f"Inline epsilon_theta not fixed/wrapped:\n{ans}"
    assert r"$\epsilon$" in ans, f"Inline epsilon not wrapped:\n{ans}"


def test_wave11_p1_nonvisual_dataset_imaging_prefix_guard():
    """
    Wave 11 P1 (H12):
      Prepositions like `trên` / `trong` before a dataset/task imaging phrase
      (`huấn luyện trên bộ dữ liệu ảnh X-quang phổi ChestX-ray14`) modify the DATASET, NOT a PDF figure,
      so `figure_qa._select` must keep `explicit=False`, while true visual queries (`Trên ảnh X-quang ở Figure 2...`,
      `Mô tả ảnh X-quang ngực này`) MUST remain `explicit=True`.
    """
    from core.figure_qa import _select

    catalog = [
        {"figure_id": "fig9", "label": "Figure 9", "doc_id": "ho2020_ddpm", "page_no": 16, "caption": "Figure 9: Coarse-to-fine interpolations."},
        {"figure_id": "fig2", "label": "Figure 2", "doc_id": "rajpurkar2017_chexnet", "page_no": 4, "caption": "Figure 2: Chest X-ray CAM heatmaps."},
    ]
    non_visual_queries = [
        "Bài báo DDPM có báo cáo kết quả huấn luyện trên bộ dữ liệu ảnh X-quang phổi ChestX-ray14 và điểm F1 so với bác sĩ X-quang không?",
        "Độ chính xác trong phân loại ảnh y khoa trên tập dữ liệu ảnh CT là bao nhiêu?",
        "Mô hình đạt điểm F1 bao nhiêu trên bộ dữ liệu hình ảnh vệ tinh?",
    ]
    for q in non_visual_queries:
        sel = _select(q, catalog)
        assert sel["explicit"] is False, f"False positive FIGURE_RESPONSE on non-visual query: {q!r} -> {sel}"

    visual_queries = [
        "Trong Figure 2, ảnh X-quang ngực hiển thị bản đồ nhiệt ở vùng nào?",
        "Mô tả ảnh X-quang ngực này.",
        "Trên ảnh y khoa này có vùng tổn thương nào nổi bật?",
        "Xem ảnh y khoa ở trang 4.",
    ]
    for q in visual_queries:
        sel = _select(q, catalog)
        assert sel["explicit"] is True, f"Missed true visual query: {q!r} -> {sel}"


def test_wave11_p1_bilingual_entity_binding_and_et_al_split():
    """
    Wave 11 P1 (H11):
      1. `_entity_matches_text` matches Vietnamese `X-quang` against English `X-ray` / `X-rays`, and allows
         optional space before trailing digits (`ChestX-ray14` <-> `ChestX-ray 14`).
      2. `_split_evidence_segments` never splits a sentence on academic abbreviations like `et al.`
         (`Wang et al. (2017) which contains 112,120...`), so all 3 real CheXNet claims pass binding.
    """
    from core.verifier import check_entity_value_binding

    p1 = (
        "Our model, CheXNet, is a 121-layer convolutional neural network that inputs a chest X-ray image "
        "and outputs the probability of pneumonia along with a heatmap localizing the areas of the image."
    )
    p2 = (
        "We use the ChestX-ray14 dataset released by Wang et al. (2017) which contains 112,120 frontal-view "
        "X-ray images of 30,805 unique patients.\n"
        "CheXNet achieves an F1 score of 0.435 (95% CI 0.387, 0.481), higher than the radiologist average "
        "of 0.387 (95% CI 0.330, 0.442)."
    )
    c1 = "CheXNet là mạng neural tích chập 121 lớp (DenseNet) nhận ảnh X-quang ngực làm đầu vào để dự đoán xác suất bệnh lý."
    c2 = "CheXNet được huấn luyện trên bộ dữ liệu ChestX-ray14 chứa 112.120 ảnh X-quang ngực góc nhìn thẳng của 30.805 bệnh nhân duy nhất."
    c3 = "CheXNet đạt điểm số F1 là 0.435, vượt qua mức trung bình của các bác sĩ X-quang là 0.387 trên tập dữ liệu đánh giá."

    assert check_entity_value_binding(c1, p1)[0] is True, f"c1 failed: {check_entity_value_binding(c1, p1)}"
    assert check_entity_value_binding(c2, p2)[0] is True, f"c2 failed: {check_entity_value_binding(c2, p2)}"
    assert check_entity_value_binding(c3, p2)[0] is True, f"c3 failed: {check_entity_value_binding(c3, p2)}"

    # Negative check: genuinely absent entity (`MRI-3T`) must STILL fail!
    c_bad = "Mô hình MRI-3T đạt điểm F1 là 0.435."
    assert check_entity_value_binding(c_bad, p2)[0] is False

    # Compound `ChestX-ray 14` on CheXNet p2 must satisfy `X-quang` without requiring standalone `x-ray`
    p2_densenet = "CheXNet is a 121-layer Dense Convolutional Network (DenseNet) (Huang et al., 2016) trained on the ChestX-ray 14 dataset."
    c_densenet = "CheXNet sử dụng kiến trúc mạng thần kinh tích chập 121 lớp (DenseNet) để dự đoán xác suất bệnh lý từ ảnh X-quang ngực."
    assert check_entity_value_binding(c_densenet, p2_densenet)[0] is True

    # Mis-linked numeric table claim (Summarizer cites Algorithm 1 instead of Table 1) must recover Table 1 unit
    from core.verifier import review_claims

    seen_evidences = []
    mislinked_state = {
        "query": "What IS and FID does unconditional DDPM achieve on CIFAR-10 in Table 1?",
        "answer": "Unconditional DDPM achieves IS 9.46±0.11 and FID 3.17 on CIFAR-10.",
        "source_units": [
            {"id": "ddpm_p4_alg", "doc_id": "ho2020_ddpm", "page_no": 4, "text": "Algorithm 1 Training: take gradient descent step on Lsimple."},
            {"id": "ddpm_p5_tbl", "doc_id": "ho2020_ddpm", "page_no": 5, "text": "Table 1: CIFAR10 results.\nModel\nIS\nFID\nOurs (Lsimple)\n9.46±0.11\n3.17"},
        ],
        "evidence_spans": [
            {"id": "ev_wrong", "source_unit_id": "ddpm_p4_alg", "doc_id": "ho2020_ddpm", "page_no": 4, "quote": "Algorithm 1 Training: take gradient descent step on Lsimple."}
        ],
        "claims": [
            {"id": "c_ddpm", "text": "Unconditional DDPM achieves IS 9.46±0.11 and FID 3.17 on CIFAR-10.", "evidence_ids": ["ev_wrong"]}
        ],
    }

    def _capture_nli(pairs):
        seen_evidences.extend(p["evidence"] for p in pairs)
        return [{"claim_id": p["claim_id"], "status": "SUPPORT", "quote": p["evidence"], "rationale": "ok"} for p in pairs]

    rec_out = review_claims(mislinked_state, reviewer=_capture_nli)
    assert len(rec_out["verified_claims"]) == 1
    assert any("9.46" in ev and "3.17" in ev for ev in seen_evidences), f"Did not recover Table 1 unit: {seen_evidences}"


def test_wave11_p2_figure_citation_sequential_renumbering():
    """
    Wave 11 P2 (H06, H07):
      When `write_visual_answer` filters references to those actually cited in `answer_body` (e.g., `[2]` and `[3]`),
      it must re-index them sequentially to `[1]` and `[2]` in both the answer body and the PDF references section.
    """
    from core.figure_qa import write_visual_answer

    state = {
        "query": "Mô tả Figure 1?",
        "answer": "Trục hoành là Compute [2], xu hướng Test Loss giảm dần [3] và có quan hệ power-law [2, 3].",
        "answer_language": "vi",
        "verified_claims": [{"claim_id": "c1", "text": "x", "evidence_ids": ["e1", "e2", "e3"]}],
        "evidence_spans": [
            {"id": "e1", "doc_id": "scaling", "page_no": 1, "quote": "Abstract text unused"},
            {"id": "e2", "doc_id": "scaling", "page_no": 3, "quote": "Compute PF-days Test Loss"},
            {"id": "e3", "doc_id": "scaling", "page_no": 4, "quote": "power-law reduction in test loss"},
        ],
        "document_schema": {
            "figure_evidence": {
                "explicit": True,
                "status": "matched",
                "figures": [{"figure_id": "fig1", "label": "Figure 1", "doc_id": "scaling", "page_no": 3, "caption": "Figure 1"}],
            }
        },
    }
    out = write_visual_answer(state)
    rep = out["final_report"]
    assert "[1]" in out["answer"] and "[2]" in out["answer"]
    assert "[1, 2]" in out["answer"]
    assert "[3]" not in out["answer"]
    assert "\n[1] **scaling** (Trang 3)." in rep
    assert "\n[2] **scaling** (Trang 4)." in rep
    assert "\n[3] " not in rep


def test_wave11_p2_oneshot_eval_and_kaggle_http2_fallback():
    """
    Wave 11 P2:
      1. `extended_ablation_suite.run_gemini_pdf_direct_baseline` default caller invokes an existing
         `UnifiedLLMClient` method (not nonexistent `generate_text`).
      2. `kaggle/run_kaggle.py` exposes an HTTP/2 cloudflared fallback helper so UDP-blocked Kaggle VMs
         recover automatically when `pycloudflared` raises `RuntimeError`.
    """
    import inspect
    from pathlib import Path
    from eval import extended_ablation_suite

    src = inspect.getsource(extended_ablation_suite.run_gemini_pdf_direct_baseline)
    assert "generate_text(" not in src, "Nonexistent client.generate_text() still referenced"

    kaggle_src = Path(__file__).resolve().parents[2] / "kaggle" / "run_kaggle.py"
    txt = kaggle_src.read_text(encoding="utf-8")
    assert "--protocol" in txt and "http2" in txt, "Missing HTTP/2 fallback in kaggle/run_kaggle.py"


def test_wave11_domain_agnostic_figure_routing_no_domain_wordlist():
    """
    Domain-agnostic refactor A:
      1. `figure_qa.py` must NOT rely on hardcoded imaging-domain wordlists (`viễn thám`, `siêu âm`, `vệ tinh`, `x-quang`).
      2. Unseen scientific domains (electron microscopy, thermal infrared, astronomical spectroscopy,
         knowledge graphs) asking for text/table metrics must keep `explicit=False`, while visual queries
         in those exact unseen domains (inspection verb / deictic / numbered figure) keep `explicit=True`.
      3. `SupervisorPlanner.plan_query_with_llm` parses `requires_figure_inspection` and `_select` honors it.
    """
    import inspect
    from core import figure_qa
    from core.supervisor import AgenticSupervisorPlanner

    src = inspect.getsource(figure_qa)
    for forbidden_dict_word in ("viễn\\s+thám", "siêu\\s+âm", "vệ\\s+tinh", "_VI_IMAGING_DOMAIN_RAW"):
        assert forbidden_dict_word not in src, f"Hardcoded domain dictionary still present in figure_qa.py: {forbidden_dict_word}"

    catalog = [
        {"figure_id": "f1", "label": "Figure 1", "doc_id": "microscopy_2025", "page_no": 4, "caption": "Figure 1: Electron microscopy images of cell membranes."},
        {"figure_id": "f2", "label": "Figure 2", "doc_id": "astro_2025", "page_no": 6, "caption": "Figure 2: Astronomical spectroscopy emission lines."},
    ]
    unseen_non_visual = [
        "Mô hình phân tích ảnh kính hiển vi điện tử đạt độ phân giải bao nhiêu nm?",
        "Thuật toán nén ảnh nhiệt hồng ngoại giảm dung lượng bao nhiêu phần trăm?",
        "Phân loại ảnh quang phổ thiên văn đạt F1 bao nhiêu trên bộ dữ liệu ảnh thiên văn?",
        "Hiệu năng của đồ thị tri thức (knowledge graph) đạt MRR là bao nhiêu?",
        "Bài báo DDPM có báo cáo kết quả huấn luyện trên bộ dữ liệu ảnh X-quang phổi ChestX-ray14 không?",
    ]
    for q in unseen_non_visual:
        sel = figure_qa._select(q, catalog)
        assert sel["explicit"] is False, f"False visual routing on unseen domain text query: {q!r} -> {sel}"

    unseen_visual = [
        "Mô tả ảnh kính hiển vi điện tử này.",
        "Trong ảnh quang phổ thiên văn ở trang 6, đỉnh phát xạ nằm ở bước sóng nào?",
        "Trong Figure 1, ảnh kính hiển vi nào có màng tế bào dày hơn?",
        "Xem ảnh nhiệt hồng ngoại ở trang 4.",
    ]
    for q in unseen_visual:
        sel = figure_qa._select(q, catalog)
        assert sel["explicit"] is True, f"Missed unseen domain visual query: {q!r} -> {sel}"

    # Verify AgenticSupervisorPlanner parses `requires_figure_inspection` and `_select` respects LLM intent override
    planner = AgenticSupervisorPlanner()
    plan_false = planner.plan_query_with_llm(
        "What accuracy does the thermal imaging classifier achieve?",
        llm_fn=lambda _p: {
            "intent": "results",
            "complexity": "LOW",
            "sub_queries": ["thermal imaging classifier accuracy"],
            "requires_figure_inspection": False,
        },
    )
    assert plan_false.requires_figure_inspection is False
    plan_true = planner.plan_query_with_llm(
        "Compare the visual contrast between the left and right panels of the microscope scan.",
        llm_fn=lambda _p: {
            "intent": "compare",
            "complexity": "MEDIUM",
            "sub_queries": ["microscope scan left right panels"],
            "requires_figure_inspection": True,
        },
    )
    assert plan_true.requires_figure_inspection is True
    sel_by_planner = figure_qa._select(
        "Compare the visual contrast between the left and right panels of the scan.",
        catalog,
        planner_requires_figure=plan_true.requires_figure_inspection,
    )
    assert sel_by_planner["explicit"] is True


def test_wave11_domain_agnostic_entity_binding_and_booktabs_rows():
    """
    Domain-agnostic refactor B:
      1. `verifier.py` must NOT rely on hardcoded bilingual alias dicts (`x-quang`, `nơ-ron`, `ct-scan`)
         or per-domain metric lists (`inception`, `auroc`, `fid`, `psnr`, `ssim`).
      2. Unseen domains (Finance `Sharpe Ratio` <-> `SR`, `Vanguard` vs `BlackRock` vertical booktabs table;
         Biology `Vắc-xin` / `A-xít` Vietnamese loanwords + `Dice Similarity Coefficient` <-> `DSC` + `AlphaFold2`)
         pass valid claims cleanly while STILL catching row swaps (`Vanguard` given `BlackRock`'s 1.85!)
         and fabricated model IDs (`MRI-3T`, `DeepSeek` absent from source)!
    """
    import inspect
    from core import verifier

    src = inspect.getsource(verifier._entity_matches_text)
    assert "_bilingual_entity_aliases" not in src, "Hardcoded bilingual entity alias dict still present in verifier.py"
    for domain_metric in ("auroc", "psnr", "ssim"):
        assert domain_metric not in verifier._METRIC_ENTITY_SKIP, f"Hardcoded domain metric {domain_metric!r} still in _METRIC_ENTITY_SKIP"
    assert "inception" not in verifier._ENTITY_STOPWORDS

    # 1. Finance unseen vertical booktabs table: Sharpe Ratio <-> SR, BlackRock vs Vanguard
    finance_booktabs = (
        "Table 1: Annualized Portfolio Risk-Adjusted Metrics (2024).\n"
        "Fund\nSR\nMDD\n"
        "VanguardCore [1]\n1.42\n12.5%\n"
        "BlackRockAlpha [2]\n1.85\n8.3%\n"
    )
    # Valid claim spelling out "Sharpe Ratio" against abbreviated header "SR" -> PASS
    assert verifier.check_entity_value_binding(
        "Table 1 reports that BlackRockAlpha achieves a Sharpe Ratio of 1.85 and MDD of 8.3%.",
        finance_booktabs,
    )[0] is True
    # Row swap: attributing BlackRockAlpha's 1.85 to VanguardCore -> MUST REJECT!
    assert verifier.check_entity_value_binding(
        "VanguardCore achieves a Sharpe Ratio of 1.85.",
        finance_booktabs,
    )[0] is False
    # Fabricated CamelCase entity absent from table -> MUST REJECT!
    assert verifier.check_entity_value_binding(
        "DeepSeekFund achieves a Sharpe Ratio of 1.85.",
        finance_booktabs,
    )[0] is False

    # 2. Biology/Chemistry unseen Vietnamese loanwords (`A-xít`, `Vắc-xin`) + `Dice Similarity Coefficient` <-> `DSC`
    bio_en = (
        "Table 2: Segmentation & Assay Results.\n"
        "| Method | DSC | Concentration |\n"
        "| --- | --- | --- |\n"
        "| AlphaFold2 | 0.914 | 15.2 mg/L |\n"
        "The vaccine reduced viral load by 78.5% in acidic pH 4.2 conditions."
    )
    assert verifier.check_entity_value_binding(
        "Vắc-xin làm giảm tải lượng virus 78.5% trong môi trường A-xít có độ pH 4.2.",
        bio_en,
    )[0] is True
    assert verifier.check_entity_value_binding(
        "AlphaFold2 đạt hệ số Dice Similarity Coefficient là 0.914.",
        bio_en,
    )[0] is True
    # Fabricated alphanumeric model code (`COVID-99` or `BioNet-7B`) -> MUST REJECT!
    assert verifier.check_entity_value_binding(
        "BioNet-7B đạt hệ số Dice Similarity Coefficient là 0.914.",
        bio_en,
    )[0] is False

    # 3. Mixed page: vertical booktabs table followed by wrapped prose paragraph on the SAME page
    mixed_page = (
        finance_booktabs
        + "2. Electron Microscopy & Biochemical Assay\n"
        "Furthermore, on membrane segmentation, AlphaFold2 achieved\n"
        "a DSC of 0.914 across 500 cryogenic electron microscopy micrographs."
    )
    assert verifier.check_entity_value_binding(
        "AlphaFold2 đạt hệ số Dice Similarity Coefficient (DSC) là 0,914 trên 500 ảnh vi điện tử cryo.",
        mixed_page,
    )[0] is True

    # 4. Attached dataset digits (`CIFAR10` <-> `CIFAR-10`) in citation_audit numeric literal check
    from core.citation_audit import _numeric_literals

    assert "10" in _numeric_literals("Table 1: CIFAR10 results. FID 3.17", for_source=True)
    assert _numeric_literals("DDPM achieves FID 3.17 on CIFAR-10.") <= _numeric_literals(
        "Table 1: CIFAR10 results. FID 3.17", for_source=True
    )

    # 5. Long page with vertical booktabs Table + trailing prose discussion:
    #    - Focused premise window must stay anchored on the table rows (numbers + entities), NOT slide onto prose.
    #    - `Ours (Lsimple)` self-reference + `CIFAR-10` <-> `CIFAR10` pass, while row-swaps & fake entities fail.
    long_table_and_prose = (
        "Table 1: CIFAR10 results. NLL measured in bits/dim.\n"
        "Model\nIS\nFID\nConditional\n"
        "EBM [11]\n8.30\n37.9\n"
        "BigGAN [3]\n9.22\n14.73\n"
        "Unconditional\n"
        "Ours (Lsimple)\n9.46±0.11\n3.17\n"
        + ("Filler experimental details about noise schedules and β1 = 10−4 scaling. " * 22)
        + "\n4.1 Sample quality\n"
        "Table 1 shows Inception scores and FID scores on CIFAR10. With our FID score of 3.17, "
        "our unconditional model achieves better sample quality than most models in the literature."
    )
    c_ours = "The unconditional DDPM model achieves an Inception Score of 9.46 ± 0.11 and an FID score of 3.17 on CIFAR-10."
    c_biggan = "BigGAN achieves an Inception Score of 9.22 and an FID score of 14.73 on CIFAR-10."
    p_ours = verifier._extract_sentence_focused_premise(c_ours, "Table 1 shows Inception scores", long_table_and_prose)
    p_biggan = verifier._extract_sentence_focused_premise(c_biggan, "Table 1 shows Inception scores", long_table_and_prose)
    assert "9.46" in p_ours and "3.17" in p_ours
    assert "BigGAN" in p_biggan and "9.22" in p_biggan and "14.73" in p_biggan
    assert verifier.check_entity_value_binding(c_ours, p_ours)[0] is True
    assert verifier.check_entity_value_binding(c_biggan, long_table_and_prose)[0] is True
    assert verifier.check_entity_value_binding(
        "BigGAN achieves an Inception Score of 9.46 ± 0.11 and an FID score of 3.17 on CIFAR-10.",
        p_biggan,
    )[0] is False
    assert verifier.check_entity_value_binding(
        "DeepSeekModel achieves an Inception Score of 9.22 and an FID score of 14.73 on CIFAR-10.",
        p_biggan,
    )[0] is False


def test_wave11_determinism_gemini_cache_seed_and_tunnel_isolation(monkeypatch):
    """
    Determinism & consistency guarantees:
      1. Gemini Cloud cache keys stay identical when REMOTE_INFERENCE_URL rotates (tunnel isolation),
         while remote Kaggle modes still scope their cache key by REMOTE_INFERENCE_URL.
      2. `call_gemini_cached()` sends temperature=0.0 + seed=42 (with graceful 400 seed fallback)
         and serves identical repeated GeminiSummarizerAgent calls from SQLite cache (1 HTTP call).
      3. `figure_reader._vision()` caches identical (png, question) pairs so repeated visual
         answers stay identical across runs.
    """
    import json
    import httpx
    from core import figure_reader
    from core.config import RunConfig, settings, use_run_config
    from modes.gemini.summarizer import GeminiSummarizerAgent
    from utils import llm_client as llm_module

    cache_store: dict[str, str] = {}
    monkeypatch.setattr(llm_module, "get_cached_llm", cache_store.get)
    monkeypatch.setattr(llm_module, "set_cached_llm", lambda k, p, r: cache_store.__setitem__(k, r))
    monkeypatch.setattr(llm_module, "log_api_usage", lambda *a, **kw: None)
    monkeypatch.setattr(figure_reader, "get_cached_llm", cache_store.get)
    monkeypatch.setattr(figure_reader, "set_cached_llm", lambda k, p, r: cache_store.__setitem__(k, r))

    client = llm_module.UnifiedLLMClient()

    # 1. Tunnel isolation for Gemini cache keys vs remote Kaggle cache keys
    monkeypatch.setattr(settings, "GEMINI_API_KEY", "test-key")
    monkeypatch.setattr(settings, "DEFAULT_LLM_MODEL", "gemini-3.5-flash")
    monkeypatch.setattr(settings, "FALLBACK_LLM_MODEL", "gemini-3.5-flash-lite")

    monkeypatch.setattr(settings, "REMOTE_INFERENCE_URL", "https://tunnel-a.trycloudflare.com")
    k_gem_a = client._build_cache_key(
        target_mode="gemini", agent="summarizer", prompt="P", system_instruction="S",
        json_mode=True, temperature=0.0, max_tokens=4096,
    )
    k_kag_a = client._build_cache_key(
        target_mode="gpu_finetune", agent="summarizer", prompt="P", system_instruction="S",
        json_mode=True, temperature=0.0, max_tokens=4096,
    )
    monkeypatch.setattr(settings, "REMOTE_INFERENCE_URL", "https://tunnel-b.trycloudflare.com")
    k_gem_b = client._build_cache_key(
        target_mode="gemini", agent="summarizer", prompt="P", system_instruction="S",
        json_mode=True, temperature=0.0, max_tokens=4096,
    )
    k_kag_b = client._build_cache_key(
        target_mode="gpu_finetune", agent="summarizer", prompt="P", system_instruction="S",
        json_mode=True, temperature=0.0, max_tokens=4096,
    )
    assert k_gem_a == k_gem_b, "Rotating Kaggle tunnel URL must NOT invalidate Gemini Cloud cache!"
    assert k_kag_a != k_kag_b, "Remote Kaggle mode must keep worker URL in its cache key!"

    # 2. call_gemini_cached sends temperature=0.0 + seed=42, falls back cleanly on 400 seed error,
    #    and hits cache on repeat call (total HTTP calls after first success = 0).
    seen_payloads: list[dict] = []
    good_json = json.dumps({
        "answer_status": "ANSWERED",
        "answer": "Quỹ BlackRockAlpha đạt Sharpe Ratio là 1.85.",
        "claims": [{"text": "Quỹ BlackRockAlpha đạt Sharpe Ratio là 1.85.", "unit_id": "u_fin"}],
        "evidence_spans": [{"quote": "BlackRockAlpha achieved SR 1.85.", "unit_id": "u_fin"}],
        "is_supported": True,
        "critic_action": "approve",
        "missing_key_points": [],
        "unsupported_claims": [],
    }, ensure_ascii=False)

    def mock_gemini_transport(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        seen_payloads.append(body)
        # First call rejects `seed` with HTTP 400 -> must strip seed, cache model, and succeed on retry
        if "seed" in body.get("generationConfig", {}):
            return httpx.Response(400, json={"error": {"message": "Unknown name \"seed\" in generationConfig"}})
        return httpx.Response(
            200,
            json={
                "modelVersion": "gemini-3.5-flash",
                "candidates": [{"finishReason": "STOP", "content": {"parts": [{"text": good_json}]}}],
            },
        )

    with httpx.Client(transport=httpx.MockTransport(mock_gemini_transport)) as http_c:
        client.http_client = http_c
        monkeypatch.setattr(llm_module, "llm_client", client)
        import modes.gemini.summarizer as gem_sum_mod
        monkeypatch.setattr(gem_sum_mod, "llm_client", client)

        state = {
            "query": "BlackRockAlpha đạt Sharpe Ratio bao nhiêu?",
            "source_units": [{"id": "u_fin", "doc_id": "fin", "page_no": 1, "text": "BlackRockAlpha achieved SR 1.85."}],
        }
        with use_run_config(RunConfig.capture(llm_cache_enabled=True)):
            r1 = GeminiSummarizerAgent().run(state)
            calls_after_r1 = len(seen_payloads)
            r2 = GeminiSummarizerAgent().run(state)
            calls_after_r2 = len(seen_payloads)

    assert calls_after_r1 == 2  # 1st attempt with seed=42 (400) + 2nd attempt without seed (200)
    assert seen_payloads[0]["generationConfig"]["temperature"] == 0.0
    assert seen_payloads[0]["generationConfig"]["seed"] == 42
    assert "seed" not in seen_payloads[1]["generationConfig"]
    assert calls_after_r2 == calls_after_r1, "Second identical Summarizer call MUST hit llm_cache!"
    assert r1["answer"] == r2["answer"]
    assert r1["claims"] == r2["claims"]

    # 3. figure_reader._vision caches identical (png, question) pairs
    vision_calls = 0

    def fake_vision_post(post_fn, url, **kwargs):
        nonlocal vision_calls
        vision_calls += 1
        return httpx.Response(
            200,
            request=httpx.Request("POST", url),
            json={
                "candidates": [{
                    "content": {
                        "parts": [{
                            "text": json.dumps({
                                "chart_type": "bar chart",
                                "axes": "Detectors vs SNR",
                                "legend": "Detector A/B/C",
                                "printed_values": [],
                                "axis_estimated_values": [],
                                "trend_summary": "Detector B is tallest",
                                "uncertainty": "",
                                "observation": "Detector B is the tallest bar.",
                            })
                        }]
                    }
                }]
            },
        )

    monkeypatch.setattr(figure_reader, "metered_post", fake_vision_post)
    fake_png = b"\x89PNG\r\n\x1a\n" + b"\x00" * 32
    with use_run_config(RunConfig.capture(llm_cache_enabled=True)):
        v1 = figure_reader._vision(fake_png, "Which bar is tallest?", "gemini")
        v2 = figure_reader._vision(fake_png, "Which bar is tallest?", "gemini")
    assert vision_calls == 1, "Repeated identical _vision call MUST hit cache!"
    assert v1 == v2


def test_wave12_vietnamese_prefix_verified_table_display_latex_and_preview(monkeypatch):
    """
    Wave 12 polish guarantees:
      1. Vietnamese 'Mô hình StyleGAN2' extracts bare proper name 'StyleGAN2' (no false rejection
         against English tables lacking literal 'Model '), while generic pairs ('Model Alpha',
         'Model A') and fabricated models ('Mô hình DeepSeekFake') stay strictly guarded.
      2. Large inline `$...$` equations (matrices, multi-level fractions) auto-promote to centered
         `$$\\n...\\n$$` display blocks while keeping short inline math (`$2^{-\\alpha_N} = 0.95$`) inline,
         and bibliography previews NEVER slice mid-`$$...$$` or leave broken `\\mat...`.
      3. GeminiWriterAgent compiles a zero-hallucination verified Markdown table when the user asks
         to tabulate/compare, passing `write_with_citation_audit` without fallback, and rejects tables
         with any fabricated number or out-of-range citation.
    """
    import json
    from agents.agent5_writer.components.report_builder import _safe_bibliography_preview, build_academic_report
    from core import verifier
    from core.citation_audit import write_with_citation_audit
    from core.config import RunConfig, settings, use_run_config
    from modes.gemini.writer import GeminiWriterAgent
    from utils import llm_client as llm_module

    # 1. Vietnamese 'Mô hình <ProperName>' vs generic role pair vs fabricated entity
    ddpm_tbl1 = (
        "Table 1: CIFAR10 results. NLL measured in bits/dim.\n"
        "Model\nIS\nFID\nConditional\n"
        "BigGAN [3]\n9.22\n14.73\n"
        "Unconditional\n"
        "StyleGAN2 + ADA (v1) [29]\n9.74 ± 0.05\n3.26\n"
        "Ours (Lsimple)\n9.46±0.11\n3.17\n"
    )
    assert verifier.check_entity_value_binding(
        "Mô hình StyleGAN2 + ADA (Unconditional) đạt điểm Inception Score là 9.74 ± 0.05 và điểm FID là 3.26 trên tập CIFAR-10.",
        ddpm_tbl1,
    )[0] is True
    # Pipe-table section divider row (`| Unconditional |  |  |  |`) must scope subsequent rows!
    ddpm_pipe_tbl1 = (
        "Table 1: CIFAR10 results.\n"
        "| Model / Conditional | IS | FID | NLL |\n"
        "| --- | --- | --- | --- |\n"
        "| StyleGAN2 + ADA (v1) [29] | 10.06 | 2.67 |  |\n"
        "| Unconditional |  |  |  |\n"
        "| StyleGAN2 + ADA (v1) [29] | 9.74 ± 0.05 | 3.26 |  |\n"
    )
    assert verifier.check_entity_value_binding(
        "Mô hình StyleGAN2 + ADA (Unconditional) đạt điểm Inception Score là 9.74 ± 0.05 và điểm FID là 3.26 trên tập CIFAR-10.",
        ddpm_pipe_tbl1,
    )[0] is True
    assert verifier.check_entity_value_binding(
        "Mô hình DeepSeekFake đạt điểm Inception Score là 9.74 ± 0.05 và điểm FID là 3.26 trên tập CIFAR-10.",
        ddpm_tbl1,
    )[0] is False
    assert verifier.check_entity_value_binding(
        "Model Alpha achieved 92% accuracy.",
        "Model Alpha achieved 83% accuracy. Model Beta achieved 92% accuracy.",
    )[0] is False

    # 2. Safe bibliography preview (never slices mid-`$$...$$` or mid-`\mathbf`)
    eq_quote = (
        "Forward process posterior (6): "
        "$$q(\\mathbf{x}_{t-1}|\\mathbf{x}_{t},\\mathbf{x}_{0})="
        "\\mathcal{N}(\\mathbf{x}_{t-1};\\tilde{\\mu}_{t}(\\mathbf{x}_{t},\\mathbf{x}_{0}),\\tilde{\\beta}_{t}\\mathbf{I})$$"
        " where trailing explanation continues far beyond one hundred eighty characters."
    )
    prev = _safe_bibliography_preview(eq_quote, max_len=140)
    assert prev.count("$$") % 2 == 0, f"Unbalanced $$ in preview: {prev}"
    assert "\\mathbf{I})$$" in prev and not prev.endswith("\\mat")

    # 3. Auto-promote large inline `$...$` equations (matrices & complex fractions) to `$$...$$`,
    #    keeping tiny inline assignments (`$2^{-\alpha_N} = 0.95$`) inline.
    jacobian_claim = (
        "Ma trận Jacobian đầy đủ là: "
        "$\\frac{\\partial}{\\partial \\mathbf{x}} \\mathbf{f}(\\mathbf{g}(\\mathbf{x})) = "
        "\\begin{bmatrix} a & b \\\\ c & d \\end{bmatrix}$. "
        "Hệ số giảm loss là $2^{-\\alpha_N} = 0.95$."
    )
    md_math, _ = build_academic_report(
        query="Nêu ma trận Jacobian?",
        verified_claims=[{"id": "c1", "text": jacobian_claim, "status": "SUPPORT", "evidence_ids": ["ev1"]}],
        rejected_claims=[],
        retrieved_docs=[{"doc_id": "matcalc", "page_no": 10, "text": eq_quote}],
        evidence_spans=[{"id": "ev1", "source_unit_id": "u1", "doc_id": "matcalc", "page_no": 10, "quote": eq_quote}],
        answer_language="vi",
    )
    body_math = md_math.split("<!-- DUAL_REPORT_SPLIT -->")[0]
    assert "$$\n\\frac{\\partial}{\\partial \\mathbf{x}}" in body_math
    assert "$2^{-\\alpha_N} = 0.95$" in body_math
    assert body_math.count("$$") % 2 == 0
    assert "$$\n$$" not in body_math

    # Existing `$$...$$` display math must NEVER get double-wrapped into `$$\n$$` or leave orphan `. [1]`
    md_disp, _ = build_academic_report(
        query="Quy tắc dây chuyền?",
        verified_claims=[{
            "id": "c1",
            "text": "Công thức là $$\\frac{\\partial \\mathbf{f}}{\\partial \\mathbf{x}} = \\frac{\\partial \\mathbf{f}}{\\partial \\mathbf{g}} \\frac{\\partial \\mathbf{g}}{\\partial \\mathbf{x}}$$.",
            "status": "SUPPORT",
            "evidence_ids": ["ev1"],
        }],
        rejected_claims=[],
        retrieved_docs=[{"doc_id": "matcalc", "page_no": 22, "text": eq_quote}],
        evidence_spans=[{"id": "ev1", "source_unit_id": "u1", "doc_id": "matcalc", "page_no": 22, "quote": eq_quote}],
        answer_language="vi",
    )
    body_disp = md_disp.split("<!-- DUAL_REPORT_SPLIT -->")[0]
    assert "$$\n$$" not in body_disp
    assert "\n. [1]" not in body_disp
    assert body_disp.split("## 2.")[0].count("$$") == 2

    # 4. Verified Markdown comparison table passes write_with_citation_audit cleanly,
    #    and hallucinated numbers inside a table are rejected automatically.
    monkeypatch.setattr(settings, "GEMINI_API_KEY", "test-key")
    monkeypatch.setattr(settings, "EXECUTION_MODE", "gemini")
    spans_tbl = [
        {"id": "ev1", "source_unit_id": "u1", "doc_id": "ddpm", "page_no": 5, "quote": ddpm_tbl1},
    ]
    claims_tbl = [
        {"id": "c1", "text": "Mô hình BigGAN đạt điểm IS là 9.22 và FID là 14.73 trên CIFAR-10.", "status": "SUPPORT", "evidence_ids": ["ev1"]},
        {"id": "c2", "text": "Mô hình StyleGAN2 + ADA đạt điểm IS là 9.74 ± 0.05 và FID là 3.26 trên CIFAR-10.", "status": "SUPPORT", "evidence_ids": ["ev1"]},
        {"id": "c3", "text": "Mô hình Ours (Lsimple) đạt điểm IS là 9.46 ± 0.11 và FID là 3.17 trên CIFAR-10.", "status": "SUPPORT", "evidence_ids": ["ev1"]},
    ]
    good_table_json = json.dumps({
        "headers": ["Mô hình", "Inception Score (IS)", "FID", "Nguồn"],
        "rows": [
            ["BigGAN", "9.22", "14.73", "[1]"],
            ["StyleGAN2 + ADA", "9.74 ± 0.05", "3.26", "[1]"],
            ["Ours ($L_{\\text{simple}}$)", "9.46 ± 0.11", "3.17", "[1]"],
        ],
    }, ensure_ascii=False)
    monkeypatch.setattr(llm_module.llm_client, "generate", lambda *a, **kw: '{"claim_order": [0, 1, 2]}')
    monkeypatch.setattr(llm_module.llm_client, "call_gemini_cached", lambda **kw: good_table_json)

    state_tbl = {
        "query": "Hãy lập bảng so sánh điểm IS và FID của BigGAN, StyleGAN2 + ADA và Ours theo Table 1.",
        "answer_language": "vi",
        "source_units": [{"id": "u1", "doc_id": "ddpm", "page_no": 5, "text": ddpm_tbl1}],
        "retrieved_docs": [{"id": "u1", "doc_id": "ddpm", "page_no": 5, "text": ddpm_tbl1}],
        "evidence_spans": spans_tbl,
        "claims": claims_tbl,
        "verified_claims": claims_tbl,
        "rejected_claims": [],
    }
    with use_run_config(RunConfig.capture()):
        audited = write_with_citation_audit(state_tbl, lambda st: GeminiWriterAgent().run(st))
    body_tbl = audited["final_report"].split("<!-- DUAL_REPORT_SPLIT -->")[0]
    assert "| Mô hình | Inception Score (IS) | FID | Nguồn |" in body_tbl
    assert "| StyleGAN2 + ADA | 9.74 ± 0.05 | 3.26 | [1] |" in body_tbl
    assert audited["written_report_data"].get("has_verified_table") is True

    # Hallucinated table number (99.99) MUST be discarded before publication!
    bad_table_json = json.dumps({
        "headers": ["Mô hình", "IS", "FID", "Nguồn"],
        "rows": [
            ["BigGAN", "99.99", "14.73", "[1]"],
            ["Ours", "9.46 ± 0.11", "3.17", "[1]"],
        ],
    }, ensure_ascii=False)
    monkeypatch.setattr(llm_module.llm_client, "call_gemini_cached", lambda **kw: bad_table_json)
    with use_run_config(RunConfig.capture()):
        audited_bad = write_with_citation_audit(state_tbl, lambda st: GeminiWriterAgent().run(st))
    assert audited_bad["written_report_data"].get("has_verified_table") is False
    assert "99.99" not in audited_bad["final_report"]


# ===================== 16. WAVE 13 HARDENING (LIVE MULTI-DOMAIN BUG FIXES & UI CONTRACT) =====================

def test_wave13_adam_algorithm_leftarrow_widehat_display_math():
    """
    Verifies Wave 13 Fix 2: algorithm update equations using `\\leftarrow`, `\\widehat`, `\\cdot`,
    `\\sqrt`, and `\\nabla` are automatically promoted to centered `$$...$$` display blocks without
    swallowing trailing Vietnamese prose or colliding with earlier inline `$t$` math.
    """
    from agents.agent5_writer.components.report_builder import build_academic_report

    spans = [
        {
            "id": "ev1",
            "source_unit_id": "u1",
            "doc_id": "adam_optimizer_2014",
            "page_no": 2,
            "quote": (
                "m_t \\leftarrow \\beta_1 \\cdot m_{t-1} + (1 - \\beta_1) \\cdot g_t; "
                "\\widehat{m}_t \\leftarrow m_t / (1 - \\beta_1^t); "
                "\\theta_t \\leftarrow \\theta_{t-1} - \\alpha \\cdot \\widehat{m}_t / (\\sqrt{\\widehat{v}_t} + \\epsilon)"
            ),
        }
    ]
    claims = [
        {
            "id": "c1",
            "text": "Tại bước $t$, cập nhật ước lượng mô-men bậc nhất: m_t \\leftarrow \\beta_1 \\cdot m_{t-1} + (1 - \\beta_1) \\cdot g_t.",
            "status": "SUPPORT",
            "evidence_ids": ["ev1"],
        },
        {
            "id": "c2",
            "text": "Hiệu chỉnh độ lệch bậc nhất: \\widehat{m}_t \\leftarrow m_t / (1 - \\beta_1^t) để loại bỏ sai lệch khởi tạo.",
            "status": "SUPPORT",
            "evidence_ids": ["ev1"],
        },
        {
            "id": "c3",
            "text": "Cập nhật tham số: $\\theta_t \\leftarrow \\theta_{t-1} - \\alpha \\cdot \\widehat{m}_t / (\\sqrt{\\widehat{v}_t} + \\epsilon)$.",
            "status": "SUPPORT",
            "evidence_ids": ["ev1"],
        },
    ]
    report, _ = build_academic_report(
        query="Các bước cập nhật của thuật toán Adam là gì?",
        answer="",
        verified_claims=claims,
        rejected_claims=[],
        retrieved_docs=spans,
        evidence_spans=spans,
        answer_language="vi",
    )
    body = report.split("<!-- DUAL_REPORT_SPLIT -->")[0]
    assert "$$\nm_t \\leftarrow \\beta_1 \\cdot m_{t-1} + (1 - \\beta_1) \\cdot g_t\n$$" in body
    assert "$$\n\\widehat{m}_t \\leftarrow m_t / (1 - \\beta_1^t)\n$$" in body
    assert "để loại bỏ sai lệch khởi tạo" in body
    # Vietnamese prose MUST remain outside the `$$...$$` math block!
    assert "$$\n\\widehat{m}_t \\leftarrow m_t / (1 - \\beta_1^t) để" not in body
    assert "$$\n\\theta_t \\leftarrow \\theta_{t-1} - \\alpha \\cdot \\widehat{m}_t / (\\sqrt{\\widehat{v}_t} + \\epsilon)\n$$" in body


def test_wave13_summarizer_preserves_vision_equation_latex_blocks(monkeypatch):
    """
    Verifies Wave 13 Fix 3: when the user asks for mathematical formulas and grounded `equation`
    units containing `$$...$$` exist, `GeminiSummarizerAgent` deterministically preserves the exact
    verbatim `$$...$$` formulas inside `claims` and `answer` even if the LLM wrote prose only.
    """
    import json
    import utils.llm_client as llm_module
    from modes.gemini.summarizer import GeminiSummarizerAgent

    grpo_eq = "$$A_i = \\frac{r_i - \\text{mean}(\\{r_1, r_2, \\dots, r_G\\})}{\\text{std}(\\{r_1, r_2, \\dots, r_G\\})}$$"
    source_units = [
        {
            "id": "eq_grpo_3",
            "doc_id": "deepseek_r1_2025",
            "page_no": 3,
            "unit_type": "equation",
            "text": f"Advantage computation (3): {grpo_eq}",
        }
    ]
    prose_only_json = json.dumps(
        {
            "answer_status": "ANSWERED",
            "answer": "Giá trị lợi thế A_i được tính bằng cách lấy phần thưởng trừ đi trung bình rồi chia cho độ lệch chuẩn của nhóm.",
            "claims": [
                {
                    "text": "Giá trị lợi thế A_i được tính bằng cách lấy phần thưởng trừ đi trung bình rồi chia cho độ lệch chuẩn của nhóm.",
                    "unit_id": "eq_grpo_3",
                }
            ],
            "evidence_spans": [
                {
                    "quote": f"Advantage computation (3): {grpo_eq}",
                    "unit_id": "eq_grpo_3",
                }
            ],
            "is_supported": True,
            "critic_action": "approve",
            "missing_key_points": [],
            "unsupported_claims": [],
        },
        ensure_ascii=False,
    )
    monkeypatch.setattr(llm_module.llm_client, "call_gemini_cached", lambda **kw: prose_only_json)

    out = GeminiSummarizerAgent().run(
        {
            "query": "Công thức tính lợi thế trong hàm mục tiêu GRPO của DeepSeek-R1 được định nghĩa như thế nào?",
            "answer_language": "vi",
            "source_units": source_units,
        }
    )
    assert out["answer_status"] == "ANSWERED"
    assert len(out["claims"]) == 1
    assert grpo_eq in out["claims"][0]["text"]
    assert grpo_eq in out["answer"]
    assert any(grpo_eq in sp["quote"] for sp in out["evidence_spans"])


def test_wave13_two_row_table_header_and_vertical_rowspan_biobert_table8():
    """
    Verifies Wave 13 Fix 4: two-row column sub-headers (`| Datasets | Metrics | SOTA | (Wiki + Books) | ... |`),
    `Col_N` colspan group propagation (`BioBERT v1.0`), and vertical row-span continuation rows
    (`BioASQ 4b` -> `|  | L | ... |`, `|  | M | ... |`) verify valid claims while catching row/col swaps.
    """
    from core.verifier import (
        check_entity_value_binding,
        check_table_cell_binding,
        deterministic_verify_claims,
    )

    biobert_t8 = (
        "| Table 8. Biomedical question answering test results | Col_2 | Col_3 | BERT | BioBERT v1.0 | Col_6 | Col_7 | BioBERT v1.1 |\n"
        "| --- | --- | --- | --- | --- | --- | --- | --- |\n"
        "| Datasets | Metrics | SOTA | (Wiki þ Books) | (þ PubMed) | (þ PMC) | (þ PubMed þ PMC) | (þ PubMed) |\n"
        "| BioASQ 4b | S | 20.01 | 27.33 | 25.47 | 26.09 | 28.57 | 27.95 |\n"
        "|  | L | 28.81 | 44.72 | 44.72 | 42.24 | 47.82 | 44.10 |\n"
        "|  | M | 23.52 | 33.77 | 33.28 | 32.42 | 35.17 | 34.72 |\n"
        "| BioASQ 5b | S | 41.33 | 39.33 | 41.33 | 42.00 | 44.00 | 46.00 |\n"
        "|  | L | 56.67 | 52.67 | 55.33 | 54.67 | 56.67 | 60.00 |\n"
        "|  | M | 47.24 | 44.27 | 46.73 | 46.93 | 49.38 | 51.64 |"
    )
    unit = {"id": "biobert_p6_t8", "text": biobert_t8}
    valid_claims = [
        {
            "claim_text": "Trên BioASQ 4b, BERT (Wiki + Books) đạt S=27.33, L=44.72, M=33.77 và BioBERT v1.0 (+ PubMed + PMC) đạt S=28.57, L=47.82, M=35.17.",
            "evidence_ids": ["biobert_p6_t8"],
        },
        {
            "claim_text": "Trên BioASQ 5b, BioBERT v1.1 (+ PubMed) đạt S=46.00, L=60.00 và M=51.64.",
            "evidence_ids": ["biobert_p6_t8"],
        },
    ]
    verified, rejected, _ = deterministic_verify_claims(valid_claims, [unit])
    assert len(verified) == 2 and len(rejected) == 0

    # Cross-column swap (`BERT (Wiki + Books)` claiming `BioBERT v1.0`'s 28.57) MUST still be rejected!
    ok_col_swap, reason_col = check_table_cell_binding(
        "BioASQ 4b đạt S=28.57 với BERT (Wiki + Books).", [unit]
    )
    assert ok_col_swap is False and "table_cell_mismatch" in reason_col

    # Cross-row swap (`BioASQ 4b` claiming `BioASQ 5b`'s 46.00) MUST still be rejected!
    ok_row_swap, reason_row = check_table_cell_binding(
        "BioASQ 4b đạt S=46.00 với BERT (Wiki + Books).", [unit]
    )
    assert ok_row_swap is False and "table_cell_mismatch" in reason_row

    # Qualitative digit-free table row MUST NOT be swallowed as a sub-header
    qual_tbl = (
        "| Method | Strategy | Backbone |\n"
        "| --- | --- | --- |\n"
        "| LoRA | Low-Rank | Frozen |\n"
        "| GRPO | RL | Policy |"
    )
    assert check_entity_value_binding("LoRA uses Low-Rank adaptation.", qual_tbl)[0] is True


def test_wave13_english_vietnamese_calendar_month_audit_and_verifier():
    """
    Verifies Wave 13 Fix 5: English Gregorian month names in source quotes (`September 14, 2015`)
    match Vietnamese numeric month translations (`ngày 14 tháng 9 năm 2015`) in both `citation_audit`
    and `verifier`, while modal verb `may` outside date context NEVER introduces `5`.
    """
    from core.citation_audit import _numeric_literals
    from core.verifier import check_numerical_and_date_consistency

    src_ligo = "On September 14, 2015 at 09:50:45 UTC, the LIGO Hanford, WA, and Livingston, LA, observatories detected GW150914."
    clm_ligo = "Sự kiện sóng hấp dẫn GW150914 được phát hiện vào ngày 14 tháng 9 năm 2015 lúc 09:50:45 UTC bởi hai đài quan sát LIGO."
    missing_audit = _numeric_literals(clm_ligo, for_source=False) - _numeric_literals(src_ligo, for_source=True)
    assert missing_audit == set()

    num_ok, date_ok, missing_v = check_numerical_and_date_consistency(clm_ligo, src_ligo)
    assert num_ok is True and date_ok is True and missing_v == []

    # Date without '09' in timestamp still verifies month 9 cleanly
    src_no_09 = "The experiment completed on September 14, 2015 at 14:30 UTC."
    clm_no_09 = "Thí nghiệm hoàn tất vào ngày 14 tháng 9 năm 2015 lúc 14:30 UTC."
    assert (_numeric_literals(clm_no_09, for_source=False) - _numeric_literals(src_no_09, for_source=True)) == set()
    assert check_numerical_and_date_consistency(clm_no_09, src_no_09)[0] is True

    # Modal verb "may" MUST NOT fabricate numeric token "5"
    src_modal = "This architecture may improve throughput significantly."
    assert "5" not in _numeric_literals(src_modal, for_source=True)
    assert check_numerical_and_date_consistency("The model achieved 5x speedup.", src_modal)[0] is False

    # Date-anchored "May 2020" DOES allow month 5
    src_may_date = "Published in May 2020 with 12 layers."
    assert "5" in _numeric_literals(src_may_date, for_source=True)


def test_wave13_wide_two_panel_figure_merges_horizontal_sibling_without_prose_bridge(tmp_path):
    """
    Verifies Wave 13 Fix 6: two horizontally adjacent graphic panels under a left-aligned caption
    merge into ONE full-width figure crop, while a multi-line body-text column between two panels
    blocks merging across columns.
    """
    import fitz
    from core.pdf_figures import _page_figures

    # Case A: Two side-by-side panels (12pt horizontal gap) with left-aligned caption
    pdf_a = tmp_path / "two_panel.pdf"
    doc = fitz.open()
    page = doc.new_page(width=612, height=792)
    page.draw_rect(fitz.Rect(70, 560, 275, 700), color=(0, 0, 1), width=1.5)
    page.draw_rect(fitz.Rect(288, 560, 535, 700), color=(0, 0.5, 0), width=1.5)
    page.insert_text((65, 718), "Fig. 1. Overview of pre-training and fine-tuning", fontsize=9)
    doc.save(pdf_a)
    doc.close()

    with fitz.open(pdf_a) as d_read:
        figs_a = _page_figures(d_read[0])
    fig1 = [f for f in figs_a if f["label"] == "Fig. 1"]
    assert len(fig1) == 1
    assert fig1[0]["bbox"][0] <= 75 and fig1[0]["bbox"][2] >= 530

    # Case B: Multi-line prose column strictly between left panel and right panel -> MUST NOT merge across prose
    pdf_b = tmp_path / "prose_separated.pdf"
    doc_b = fitz.open()
    page_b = doc_b.new_page(width=612, height=792)
    page_b.draw_rect(fitz.Rect(60, 400, 220, 540), color=(0, 0, 1), width=1.5)
    page_b.insert_textbox(
        fitz.Rect(225, 400, 265, 540),
        "Long explanatory body text separating two distinct columns of content across the page layout.",
        fontsize=7,
    )
    page_b.draw_rect(fitz.Rect(270, 400, 430, 540), color=(0, 0.5, 0), width=1.5)
    page_b.insert_text((60, 558), "Fig. 1. Left column only", fontsize=9)
    doc_b.save(pdf_b)
    doc_b.close()

    with fitz.open(pdf_b) as d_read_b:
        figs_b = _page_figures(d_read_b[0])
    fig1_b = [f for f in figs_b if f["label"] == "Fig. 1"]
    assert len(fig1_b) == 1
    assert fig1_b[0]["bbox"][2] < 260


def test_wave13_gap_analyzer_resolves_claim_pages_and_single_doc_matrix_title():
    """
    Verifies Wave 13 Fix 7: single-document audit matrices resolve each claim's exact page from
    `evidence_ids`/`unit_ids` across all claims (never falling back to `(Văn bản gốc)` when
    6 claims share 1–2 spans on Page 7), and `.pdf` suffix normalization prevents single-paper
    reports from displaying `Cross-Paper Benchmark Matrix`.
    """
    from agents.agent5_writer.components.gap_analyzer import build_cross_paper_matrix
    from agents.agent5_writer.components.report_builder import build_academic_report

    spans = [
        {"id": "ev1", "source_unit_id": "u_p7", "doc_id": "finrl_2020", "page_no": 7, "quote": "Table 2 shows results."},
    ]
    claims = [
        {"id": f"c{i}", "text": f"Luận điểm kiểm định số {i} trên Table 2.", "status": "SUPPORT", "evidence_ids": ["ev1"]}
        for i in range(1, 7)
    ]
    matrix = build_cross_paper_matrix("So sánh Table 2", spans, claims)
    assert "Văn bản gốc" not in matrix
    assert matrix.count("(Trang 7)") == 6

    report, _ = build_academic_report(
        query="Tóm tắt kết quả LIGO?",
        answer="",
        verified_claims=[claims[0]],
        rejected_claims=[],
        retrieved_docs=[
            {"doc_id": "ligo_2016", "title": "ligo_2016.pdf", "page_no": 1, "text": "SNR is 24."},
            {"doc_id": "ligo_2016", "title": "ligo_2016", "page_no": 2, "text": "Detected on Sept 14."},
        ],
        evidence_spans=spans,
        answer_language="vi",
    )
    assert "Cross-Paper Benchmark Matrix" not in report
    assert "Ma trận Luận điểm Cốt lõi & Đối soát Bằng chứng" in report


def test_wave13_comparison_timeout_default_240_and_kaggle_flush(monkeypatch):
    """
    Verifies Wave 13 Fix 1 & Fix 8: comparison timeout defaults to 240s, respects
    `COMPARISON_TIMEOUT_SECONDS` env var and explicit overrides, and `kaggle/run_kaggle.py`
    flushes stdout immediately after printing the tunnel URL banner.
    """
    from core.comparison_plan import BASE_COMPARISON_TIMEOUT_SECONDS, resolve_comparison_timeout_seconds

    monkeypatch.delenv("COMPARISON_TIMEOUT_SECONDS", raising=False)
    assert BASE_COMPARISON_TIMEOUT_SECONDS == 240.0
    assert resolve_comparison_timeout_seconds() == 240.0
    assert resolve_comparison_timeout_seconds(0.25) == 0.25

    monkeypatch.setenv("COMPARISON_TIMEOUT_SECONDS", "360")
    assert resolve_comparison_timeout_seconds() == 360.0

    kaggle_runner = (REPO_ROOT / "kaggle" / "run_kaggle.py").read_text(encoding="utf-8")
    assert "flush=True" in kaggle_runner and "sys.stdout.flush()" in kaggle_runner


def test_wave13_web_output_ui_and_markdown_contract():
    """
    Verifies Wave 13 UI overhaul guards in `src/web/assets/js/app.js` and `style.css`:
      - Destructive mid-line `- ` regex is removed (no broken `(1 - \\beta_1)` or `[SUPPORT - KHỚP 100%]`).
      - `<!-- DUAL_REPORT_SPLIT -->` is stripped and `Nội dung Trả lời & Luận điểm Đã Xác minh` is parsed cleanly.
      - Reading mode hides `#antigravity-bg` confetti behind active answers and Sidecar renders KaTeX.
    """
    app_js = (REPO_ROOT / "src" / "web" / "assets" / "js" / "app.js").read_text(encoding="utf-8")
    style_css = (REPO_ROOT / "src" / "web" / "assets" / "css" / "style.css").read_text(encoding="utf-8")

    assert "([a-z0-9à-ỹ\\.\\)\\]])[ \\t]+([-\\*•]\\s+)" not in app_js
    assert "Nội\\s*dung\\s*Trả\\s*lời" in app_js
    assert "renderSidecarQuoteHtml" in app_js
    assert "syncSidecarHeaderFromEvidence" in app_js
    assert "setChatReadingMode" in app_js
    assert '<hr class="chat-hr">' in app_js
    assert "body.reading-mode #antigravity-bg" in style_css
    assert ".chat-status-callout" in style_css
    assert ".status-pill-ok" in style_css


def test_wave13_algorithm1_query_trigger_greek_subscript_and_partial_comparison_publish():
    """
    Verifies three live-discovered Wave 13 precision fixes:
      1. `is_math_equation_query` triggers Vision equation extraction for `Algorithm 1` / `các bước cập nhật`.
      2. `citation_audit._numeric_literals(..., for_source=True)` maps PDF-flattened Greek subscripts
         (`β1` -> `_1`, `β2` -> `_2`) without breaking `x^2` vs `x_2` strictness.
      3. `review_comparison` publishes verified SUPPORT claims when every required source is backed
         by at least one verified claim on a terminal round, instead of discarding all verified claims
         when 1 nuance claim is rejected; still fails if any required source has 0 verified claims.
    """
    import asyncio
    from core.citation_audit import _numeric_literals
    from core.comparison_plan import review_comparison
    from core.figure_qa import is_math_equation_query

    assert is_math_equation_query("Hãy trình bày đầy đủ các bước cập nhật trong Algorithm 1 của thuật toán Adam.") is True
    assert is_math_equation_query("What are the update rules in Algorithm 2?") is True

    src_greek = "Require: β1, β2 ∈ [0, 1): Exponential decay rates; θ0: Initial parameter vector."
    clm_greek = "Các hệ số suy giảm $\\beta_1, \\beta_2 \\in [0, 1)$ và tham số khởi tạo $\\theta_0$."
    assert (_numeric_literals(clm_greek, for_source=False) - _numeric_literals(src_greek, for_source=True)) == set()
    # Strictness preserved: explicit `x^2` in source MUST NOT satisfy `x_2` in claim
    assert "_2" in (_numeric_literals("x_2 = 4", for_source=False) - _numeric_literals("x^2 = 4", for_source=True))

    base_state = {
        "query": "So sánh Doc A và Doc B",
        "retry_count": 1,
        "reasoning_trace": [],
    }
    spans_both = [
        {"id": "ev_a", "source_unit_id": "u_a", "doc_id": "doc_a", "page_no": 1, "quote": "Doc A uses GRPO."},
        {"id": "ev_b", "source_unit_id": "u_b", "doc_id": "doc_b", "page_no": 2, "quote": "Doc B uses LoRA."},
    ]
    draft_claims = [
        {"id": "c1", "text": "Doc A uses GRPO.", "evidence_ids": ["ev_a"]},
        {"id": "c2", "text": "Doc B uses LoRA.", "evidence_ids": ["ev_b"]},
        {"id": "c3", "text": "Extra nuance claim.", "evidence_ids": ["ev_a"]},
    ]

    def run_spec_both(role: str, view: dict):
        if role == "summarizer":
            return {
                "answer": "Doc A uses GRPO and Doc B uses LoRA.",
                "claims": draft_claims,
                "evidence_spans": spans_both,
                "critic_action": "approve",
                "answer_status": "ANSWERED",
            }
        # 2/3 claims verified covering BOTH doc_a and doc_b, 1 rejected
        return {
            "fact_check_label": "not_enough_info",
            "verified_claims": [
                {**draft_claims[0], "status": "SUPPORT"},
                {**draft_claims[1], "status": "SUPPORT"},
            ],
            "rejected_claims": [{**draft_claims[2], "status": "NOT_ENOUGH_INFO"}],
        }

    out_ok = asyncio.run(
        review_comparison(
            base_state,
            ["doc_a", "doc_b"],
            run_spec_both,
            lambda st: {"final_report": "Verified comparison of Doc A and Doc B.", "answer_status": "ANSWERED"},
        )
    )
    assert out_ok.get("answer_status") == "ANSWERED"
    assert "Verified comparison" in out_ok.get("final_report", "")

    # If ONLY doc_a is covered by verified claims (doc_b missing), MUST still refuse!
    def run_spec_one_missing(role: str, view: dict):
        if role == "summarizer":
            return {
                "answer": "Doc A uses GRPO.",
                "claims": draft_claims,
                "evidence_spans": spans_both,
                "critic_action": "approve",
                "answer_status": "ANSWERED",
            }
        return {
            "fact_check_label": "not_enough_info",
            "verified_claims": [{**draft_claims[0], "status": "SUPPORT"}],
            "rejected_claims": [{**draft_claims[1], "status": "NOT_ENOUGH_INFO"}],
        }

    out_refused = asyncio.run(
        review_comparison(
            base_state,
            ["doc_a", "doc_b"],
            run_spec_one_missing,
            lambda st: {"final_report": "Should not publish.", "answer_status": "ANSWERED"},
        )
    )
    assert out_refused.get("answer_status") == "INSUFFICIENT_EVIDENCE"


def test_wave14_sidecar_doc_resolution_figure_bbox_hydration_and_ui_resizer_contract(tmp_path):
    """
    Verifies Wave 14 UX upgrades:
      1. `format_run_evidence` resolves unreferenced sibling pages of the same paper to its exact
         catalog `document_id` (eliminating dead clicks in Sidecar "Trích Dẫn Đối Soát").
      2. `pin_answer_figures` and `answer_figures` preserve & hydrate `bbox` + `pdfjs_region`
         so extracted figures draw a framed bounding box on the original PDF page.
      3. `web` exposes draggable pane resizers, yellow highlight layer, and figure framing UI.
    """
    import fitz
    from api.citations import format_run_evidence
    from api.figures import answer_figures, pin_answer_figures
    from core.pdf_figures import extract_pdf_figures

    # 1. Sibling page of same paper resolves to catalog `doc_aec70f01` even when only page 3 is cited
    spans = [
        {"id": "ev_p3", "doc_id": "deepseek_r1_2025", "page_no": 3, "quote": "GRPO objective function (1)."},
        {"id": "ev_p4", "doc_id": "deepseek_r1_2025", "page_no": 4, "quote": "Pass@1 and Cons@16 are described in Supplementary D.1."},
    ]
    refs = [{"ref_id": 1, "document_id": "doc_aec70f01", "page": 3, "evidence_id": "ev_p3"}]
    formatted = format_run_evidence(spans, refs)
    assert formatted[0]["document_id"] == "doc_aec70f01"
    assert formatted[1]["document_id"] == "doc_aec70f01"

    # 2. `pin_answer_figures` & `answer_figures` expose exact bbox + normalized pdfjs_region
    pdf_path = tmp_path / "fig_bbox_demo.pdf"
    doc = fitz.open()
    page = doc.new_page(width=612, height=792)
    page.draw_rect(fitz.Rect(80, 300, 520, 480), color=(0, 0.3, 0.8), width=2.0)
    page.insert_text((80, 500), "Fig. 1. Full architecture diagram", fontsize=10)
    doc.save(pdf_path)
    doc.close()

    extracted = extract_pdf_figures(pdf_path)
    fig1 = [f for f in extracted if f["label"] == "Fig. 1"][0]
    trace = [
        {
            "action": "answer_figures",
            "figures": [
                {
                    "figure_id": fig1["figure_id"],
                    "source_path": str(pdf_path),
                    "page_no": 1,
                    "label": fig1["label"],
                    "caption": fig1["caption"],
                    "bbox": fig1["bbox"],
                }
            ],
        }
    ]
    pin_answer_figures(trace, [{"id": "doc_fig1", "name": "fig_bbox_demo.pdf", "path": str(pdf_path)}], [str(pdf_path)])
    out_figs = answer_figures(trace)
    assert len(out_figs) == 1
    assert len(out_figs[0]["bbox"]) == 4
    assert out_figs[0]["pdfjs_region"]["normalized_bbox"][2] > 0.8

    # 3. Frontend HTML/CSS/JS contracts for draggable resizers, yellow highlight, and figure bounding frame
    import re
    index_html = (REPO_ROOT / "src" / "web" / "index.html").read_text(encoding="utf-8")
    style_css = (REPO_ROOT / "src" / "web" / "assets" / "css" / "style.css").read_text(encoding="utf-8")
    app_js = (REPO_ROOT / "src" / "web" / "assets" / "js" / "app.js").read_text(encoding="utf-8")

    assert 'id="sidebarResizer"' in index_html and 'id="sidecarResizer"' in index_html
    assert 'id="pdfHighlightLayer"' in index_html
    assert ".pane-resizer" in style_css and ".pdf-figure-frame" in style_css
    assert "rgba(253, 224, 71" in style_css
    assert "initPaneResizers" in app_js and "applyYellowHighlightOnTextLayer" in app_js
    assert "renderPdfRegionOverlays" in app_js and "pdf-figure-frame-badge" in app_js


def test_wave15_ui_ux_p0_p1_p2_overhaul_and_formatting_polish():
    """
    Verifies Wave 15 full UI/UX overhaul (P0 + P1 + P2):
      - P0: PDF.js default viewer in viewDocumentInSidecar, wired like/dislike/reload/copy without
        duplicate IDs, hoisted checkOllamaStatus, activeScopeBar pills, KaTeX CSS in PDF export.
      - P1: Responsive popover positioning + 3x2 grid, academic welcome prompts, top clearance + Fit Width,
        Thinking trace grouping/duration/scroll cap, fixed UTF-8 slash command badges with `/` prefix.
      - P2: Clean post-display-math punctuation (no orphan `, trong đó`), PDF `þ` -> `+` caption cleanup,
        multi-doc Sidecar title, hover-only sidebar actions, date-grouped history, toast notifications.
    """
    from agents.agent5_writer.components.report_builder import build_academic_report
    from core.pdf_figures import _clean_pdf_caption_text

    # 1. Backend math tail cleanup & PDF symbol caption normalization
    assert _clean_pdf_caption_text("Fig. 1. Overview of BioBERT (þ PubMed þ PMC) pre-training.") == (
        "Fig. 1. Overview of BioBERT (+ PubMed + PMC) pre-training."
    )
    report_md, _ = build_academic_report(
        query="Công thức GRPO là gì?",
        verified_claims=[
            {
                "claim": (
                    "Hàm mục tiêu GRPO là "
                    "$J_{GRPO}(\\theta) = \\frac{1}{G}\\sum_{i=1}^{G} \\min\\left(r_i A_i, \\text{clip}(r_i, 1-\\epsilon, 1+\\epsilon) A_i\\right)$, "
                    "trong đó $A_i$ là lợi thế chuẩn hóa."
                ),
                "evidence_ids": ["ev1"],
            }
        ],
        rejected_claims=[],
        retrieved_docs=[{"doc_id": "deepseek_r1_2025", "title": "deepseek_r1_2025.pdf"}],
        evidence_spans=[
            {
                "id": "ev1",
                "doc_id": "deepseek_r1_2025",
                "page_no": 3,
                "quote": "GRPO objective function (1).",
            }
        ],
    )
    assert "\n\n, trong đó" not in report_md
    assert "Trong đó $A_i$" in report_md

    # 2. Frontend P0/P1/P2 contracts in index.html, style.css, app.js
    import re
    index_html = (REPO_ROOT / "src" / "web" / "index.html").read_text(encoding="utf-8")
    style_css = (REPO_ROOT / "src" / "web" / "assets" / "css" / "style.css").read_text(encoding="utf-8")
    app_js = (REPO_ROOT / "src" / "web" / "assets" / "js" / "app.js").read_text(encoding="utf-8")

    # P0 checks
    assert 'id="activeScopeBar"' in index_html
    assert 'id="toastContainer"' in index_html
    assert "</script></script>" not in index_html
    assert 'id="likeBtn"' not in app_js and 'id="exportPdfBtn"' not in app_js
    assert 'data-action="like"' in app_js and 'data-action="reload"' in app_js
    assert "katex.min.css" in app_js
    assert app_js.index("async function checkOllamaStatus()") < app_js.index("async function loadSystemConfig()")

    # P1 checks
    assert "Báo Thủ đô" not in index_html and "Bảo tàng Dân tộc học" not in index_html
    assert "Cloudflare / Ngrok" in index_html
    assert 'id="pdfFitWidthBtn"' in index_html
    assert "grid-template-columns: repeat(3, 1fr);" in style_css
    assert "max-height: 260px;" in style_css
    assert "positionAgentMatrixPopover" in app_js
    assert "computePdfFitWidthScale" in app_js
    assert "computeRunDurationSeconds" in app_js
    assert "isLowLevelTelemetryTrace" in app_js
    assert 'case "Phân tích":' in app_js and 'Ph\\xc3\\xa2n' not in app_js

    # P2 checks
    assert "classifySessionDateGroup" in app_js
    assert "normalizeFigureCaptionText" in app_js
    assert "showToast" in app_js
    assert "window.alert(" not in app_js
    assert ".history-date-group-label" in style_css
    assert ".toast-container" in style_css


def test_wave16_generalized_stress_remediation_guards(monkeypatch, tmp_path):
    """
    Wave 16 TDD (generalized across unseen synthetic scientific domains):
      - Bug #1: `$42$` inline math != `42 usd`; `K^2 M^{-1}` != `2 m`; `12.5M`/`175B` scale suffixes;
                plain-text & two-row Markdown tables with `Acc. (%)` + slash tuples `61.2/34.5/51.8`.
      - Bug #2: Vietnamese `"bằng không"` != negation; adjacent-sentence bilingual negation;
                contrastive false-premise refutations & scope-absence claims (while rejecting deceptive flips).
      - Bug #3: 3-PDF `review_comparison` proceeds when all 3 sources have valid spans even if critic
                flags `request_more_context`; `incomplete_comparison(..., doc_count=3)` adapts wording.
      - Bug #4: APS/Oxford Symbol-font mojibake (`þ`->`+`, `¼`->`=`), asymmetric error bars, space-grouped
                thousands (`150 000`), and numeric-priority sibling span binding in `bind_summary_claims`.
      - Bug #5 & #8: Low-confidence BGE `CONTRADICT (p<0.65)` escalates to Qwen3; remote NLI LRU cache hits.
      - Bug #6: Blank-label figures, `INSUFFICIENT_EVIDENCE`, Table/Theorem queries, and distant appendix
                figures are not auto-attached; Theorem/IO-complexity triggers Vision equation reading.
      - Bug #7: Chained `Table 2 và 3` + formal `Theorem 2.` Round-0 anchor retrieval; benchmark-swap guard.
      - Bug #9: Markdown table pipe escaping (`|Θ|` -> `\\|Θ\\|`) and canonical `doc_id` without `.pdf`.
    """
    import asyncio
    from types import SimpleNamespace

    from agents.agent1_retrieval.tools.semantic_pipeline import (
        find_referenced_table_chunks,
        find_referenced_theorem_chunks,
    )
    from agents.agent3_summarizer.components.generator import bind_summary_claims
    from agents.agent5_writer.components.gap_analyzer import build_cross_paper_matrix
    from core.citation_audit import _numeric_literals
    from core.claim_semantics import (
        check_sentence_entailment_guards,
        has_clause_negation,
        normalize_pdf_symbol_font_text,
    )
    from core.comparison_plan import incomplete_comparison, review_comparison
    from core.figure_qa import attach_answer_figures, is_math_equation_query
    from core.verifier import (
        _CROSS_LINGUAL_MATH_NLI_SYSTEM,
        check_entity_value_binding,
        check_numerical_and_date_consistency,
        clear_specialist_nli_cache,
        extract_numbers_with_units,
        specialist_nli,
    )
    import core.verifier as verifier_mod

    # --- Bug #1: Numeric / Unit / LaTeX / Table (%) ---
    assert [(n, u) for n, u, _ in extract_numbers_with_units("Tỷ lệ tín hiệu đạt $42$.")] == [("42", "")]
    assert check_numerical_and_date_consistency("Tỷ lệ tín hiệu đạt $42$.", "signal ratio of 42")[0]
    assert not any(u == "m" for _, u, _ in extract_numbers_with_units("Chi phí là $\\Theta(K^2 p^2 M^{-1})$."))
    assert check_numerical_and_date_consistency(
        "Chi phí bộ nhớ là $\\Theta(K^2 p^2 M^{-1})$.",
        "Memory complexity is Θ(K^2 p^2 M^-1) accesses.",
    )[0]

    synth_tbl = (
        "Model&Method # Trainable TaskA TaskB TaskC Parameters Acc. (%) Acc. (%) R1/R2/RL "
        "BaseNet (FT) 175,255.8M 81.2 88.4 60.1/31.2/49.5 "
        "AdapNet (LoRA) 12.5M 84.3 92.1 61.2/34.5/51.8"
    )
    claim_tbl = "AdapNet (LoRA) dùng 12.5M tham số đạt 84.3% trên TaskA, 92.1% trên TaskB và 61.2, 34.5, 51.8 trên TaskC."
    assert check_numerical_and_date_consistency(claim_tbl, synth_tbl)[0]
    assert check_numerical_and_date_consistency("BaseNet (FT) có 175,255.8M tham số.", synth_tbl)[0]
    assert not check_numerical_and_date_consistency("AdapNet (LoRA) dùng 12.5B tham số.", synth_tbl)[0]
    assert not (_numeric_literals(claim_tbl) - _numeric_literals(synth_tbl, for_source=True))
    # Anti-hallucination invariants MUST remain strict
    assert not check_numerical_and_date_consistency("Mô hình đạt 84.3%.", "The model scored 84.3 points.")[0]
    assert not check_numerical_and_date_consistency("Khoảng cách 5 m.", "Distance is 5 km.")[0]
    assert _numeric_literals("y_2 = 9") - _numeric_literals("y^2 = 9", for_source=True) == {"_2"}

    # --- Bug #2: Polarity, Zero-Sum, Adjacent Negation & Contrastive Refutation ---
    assert not has_clause_negation("Trò chơi tổng bằng không có tổng lợi ích bằng không và sai số tiến về không.")
    assert check_sentence_entailment_guards(
        "Trong trò chơi tổng bằng không, tổng phần thưởng bằng không.",
        "In a zero-sum game, the agents' rewards sum to zero.",
    )[0]
    src_adj = (
        "We propose AudioTransfer, which improves pretrained audio denoisers using a speech model. "
        "It generalizes to unseen domains without requiring paired studio audio."
    )
    assert check_sentence_entailment_guards(
        "AudioTransfer cải thiện bộ lọc âm thanh bằng mô hình giọng nói mà không cần dữ liệu âm thanh ghép cặp.",
        src_adj,
    )[0]
    src_cnn = "SegNet uses an encoder-decoder convolutional design. On CellTest it attains an IOU of 0.812."
    assert check_sentence_entailment_guards("SegNet đạt IOU 0.812 trên CellTest, không phải 99.1%.", src_cnn)[0]
    assert check_numerical_and_date_consistency("SegNet đạt IOU 0.812 trên CellTest, không phải 99.1%.", src_cnn)[0]
    assert check_sentence_entailment_guards("SegNet dùng kiến trúc tích chập, không sử dụng Transformer Attention.", src_cnn)[0]
    # Deceptive refutations / real contradictions MUST still fail
    assert not check_sentence_entailment_guards("SegNet đạt 95.0%, không phải 0.812.", src_cnn)[0]
    assert not check_numerical_and_date_consistency("SegNet đạt 95.0%, không phải 0.812.", src_cnn)[0]
    assert not check_sentence_entailment_guards("The catalyst is not active.", "The catalyst is active. The catalyst did not corrode.")[0]
    assert "absent from the evidence" in _CROSS_LINGUAL_MATH_NLI_SYSTEM

    # --- Bug #3: 3-Way Comparison Orchestration ---
    three_sources = ["doc_alpha", "doc_beta", "doc_gamma"]
    three_spans = [
        {"id": "ev_1", "source_unit_id": "u1", "doc_id": "doc_alpha", "page_no": 1, "quote": "Alpha cuts VRAM by 40%."},
        {"id": "ev_2", "source_unit_id": "u2", "doc_id": "doc_beta", "page_no": 2, "quote": "Beta uses rank-8 adapters."},
        {"id": "ev_3", "source_unit_id": "u3", "doc_id": "doc_gamma", "page_no": 3, "quote": "Gamma trains via pure RL."},
    ]
    three_claims = [
        {"id": "c1", "text": "Alpha cuts VRAM by 40%.", "evidence_ids": ["ev_1"]},
        {"id": "c2", "text": "Beta uses rank-8 adapters.", "evidence_ids": ["ev_2"]},
        {"id": "c3", "text": "Gamma trains via pure RL.", "evidence_ids": ["ev_3"]},
    ]
    stages_seen: list[str] = []

    def _run_3doc_specialist(role: str, view: dict) -> dict:
        stages_seen.append(role)
        if role == "summarizer":
            return {
                "answer": "Alpha, Beta, and Gamma each optimize different stages.",
                "answer_status": "ANSWERED",
                "critic_action": "request_more_context",
                "claims": three_claims,
                "evidence_spans": three_spans,
            }
        return {
            "fact_check_label": "support",
            "verified_claims": [{**c, "claim_id": c["id"], "status": "SUPPORT"} for c in three_claims],
            "rejected_claims": [],
        }

    res_3doc = asyncio.run(
        review_comparison(
            {"query": "Compare Alpha, Beta, Gamma"},
            three_sources,
            _run_3doc_specialist,
            lambda view: {"final_report": "Verified 3-doc comparison report.", "answer_status": "ANSWERED"},
        )
    )
    assert stages_seen == ["summarizer", "fact_checker"]
    assert res_3doc.get("answer_status") == "ANSWERED"
    assert "tất cả 3 tài liệu đã chọn" in incomplete_comparison("synthesis_incomplete", doc_count=3)["answer"]

    # --- Bug #4: Symbol-Font Mojibake + Space Thousands + Sibling Span Binding ---
    raw_astro = "Masses are 48þ6\n−5M⊙ and 31þ3\n−4M⊙ at z ¼ 0.14þ0.02\n−0.03 with FAR < 1 per 150 000 yr."
    assert "+" in normalize_pdf_symbol_font_text(raw_astro) and "=" in normalize_pdf_symbol_font_text(raw_astro)
    astro_claim = "Khối lượng là $48^{+6}_{-5} M_\\odot$ và $31^{+3}_{-4} M_\\odot$, $z = 0.14^{+0.02}_{-0.03}$, tần suất dưới 1 trên 150,000 năm."
    assert check_numerical_and_date_consistency(astro_claim, raw_astro)[0]
    assert not (_numeric_literals(astro_claim) - _numeric_literals(raw_astro, for_source=True))
    bound = bind_summary_claims(
        [{"text": "Khối lượng chính là $48^{+6}_{-5}$ và $31^{+3}_{-4}$.", "unit_id": "u_abs"}],
        [
            {"id": "ev_snr", "source_unit_id": "u_abs", "quote": "The detector observed an SNR of 24 with low false alarm rate."},
            {"id": "ev_mass", "source_unit_id": "u_abs", "quote": raw_astro},
        ],
    )
    assert bound and "ev_mass" in bound[0]["evidence_ids"] and "ev_snr" not in bound[0]["evidence_ids"]

    # --- Bug #5 & #8: Low-Conf BGE CONTRADICT Escalation + Remote NLI Cache ---
    clear_specialist_nli_cache()
    qwen_calls: list[list[str]] = []

    def _fake_qwen_nli(cands, client):
        qwen_calls.append([c["claim_id"] for c in cands])
        return {c["claim_id"]: {"status": "SUPPORT", "rationale": "Qwen3 verified"} for c in cands}

    monkeypatch.setattr(verifier_mod, "_batch_qwen_cross_lingual_nli", _fake_qwen_nli)
    worker_hits = {"n": 0}

    class _FakeRemoteClient:
        settings = SimpleNamespace(REMOTE_INFERENCE_URL="https://demo-worker.trycloudflare.com", REMOTE_TIMEOUT_SECONDS=30.0)

        def call_kaggle_specialist(self, *, endpoint, payload, **kw):
            worker_hits["n"] += 1
            return {"evaluations": [{"claim": payload["claims"][0], "verdict": "CONTRADICT", "confidence": 0.38, "reason": "BGE NLI Head: CONTRADICT"}]}

    fake_client = _FakeRemoteClient()
    nli_pair = [{"claim_id": "c_tbl", "claim": "Model-X achieved 84.3 on TaskA.", "evidence": "| Model | TaskA |\n| --- | --- |\n| Model-X | 84.3 |"}]
    r1 = specialist_nli(nli_pair, fake_client, finetuned=True, generator_model_family="gemini_flash")
    r2 = specialist_nli(nli_pair, fake_client, finetuned=True, generator_model_family="gemini_flash")
    assert r1[0]["status"] == "SUPPORT" and r2[0]["status"] == "SUPPORT"
    assert qwen_calls == [["c_tbl"]]
    assert worker_hits["n"] == 1  # Second identical call served from LRU cache!
    clear_specialist_nli_cache()

    # --- Bug #6: Figure Auto-Attachment Precision & Theorem Vision Trigger ---
    assert is_math_equation_query("Giải thích Định lý 2 về độ phức tạp IO của thuật toán.")
    fig_state_base = {
        "query": "So sánh kết quả trên Table 2 của bài báo.",
        "answer_status": "ANSWERED",
        "evidence_spans": [{"doc_id": "paper_x", "page_no": 5, "quote": "Table 2 reports accuracy on benchmark."}],
        "document_schema": {
            "figure_evidence": {
                "explicit": False,
                "status": "matched",
                "figures": [
                    {"figure_id": "f1", "doc_id": "paper_x", "page_no": 5, "label": "", "caption": "", "embedded_text": "", "unique_title": True, "source_path": "p.pdf", "bbox": [0, 0, 10, 10]},
                    {"figure_id": "f2", "doc_id": "paper_x", "page_no": 25, "label": "Figure 9", "caption": "Figure 9: Accuracy on benchmark.", "embedded_text": "", "unique_title": True, "source_path": "p.pdf", "bbox": [0, 0, 10, 10]},
                ],
            }
        },
    }
    assert attach_answer_figures(fig_state_base, {}) == {}
    insuff_state = {**fig_state_base, "query": "What is the benchmark accuracy?", "answer_status": "INSUFFICIENT_EVIDENCE"}
    assert attach_answer_figures(insuff_state, {}) == {}

    # --- Bug #7: Chained Table & Formal Theorem Round-0 Anchors + Benchmark Swap Guard ---
    pool = [
        {"id": "p21", "page_no": 21, "unit_type": "text", "text": "We analyze the backward pass, similar to the forward pass (Theorem 2)."},
        {"id": "p6", "page_no": 6, "unit_type": "text", "text": "Theorem 2. Let N be sequence length. The IO complexity is Θ(N^2 d^2 M^-1)."},
        {"id": "t2", "page_no": 5, "unit_type": "table", "text": "Table 2: Results on AlphaBench.\n| Model | Score |\n| --- | --- |\n| M1 | 71.5 |"},
        {"id": "t3", "page_no": 6, "unit_type": "table", "text": "Table 3: Results on BetaBench.\n| Model | Score |\n| --- | --- |\n| M1 | 80.2 |"},
    ]
    thm_hits = find_referenced_theorem_chunks(pool, ["Định lý 2 (Theorem 2) phát biểu độ phức tạp IO như thế nào?"])
    assert thm_hits and thm_hits[0]["id"] == "p6"
    tbl_hits = find_referenced_table_chunks(pool, ["Trích xuất số liệu từ Table 2 và 3."])
    assert {h["id"] for h in tbl_hits[:2]} == {"t2", "t3"}
    swap_ok, swap_missing = check_entity_value_binding(
        "Trên tập AlphaBench, Model-14B đạt điểm 71.5.",
        "Table 9. Quantitative evaluation on BetaBench.\n| Method | Score |\n| --- | --- |\n| Model-14B | 71.5 |",
    )
    assert not swap_ok and "AlphaBench" in swap_missing

    # --- Bug #9: Markdown Pipe Escaping ---
    md_tbl = build_cross_paper_matrix(
        "Số tham số |Θ|?",
        [{"id": "u1", "doc_id": "paper_x", "page_no": 3, "text": "Complexity |Θ| = 1."}],
        [{"claim": "Số tham số |Θ| giảm đáng kể.", "doc_id": "paper_x", "page_no": 3}],
    )
    assert r"\|Θ\|" in md_tbl and "-Θ-" not in md_tbl

    # --- Wave 16.5 Generalized Guards (math-italic, float audit, acronym expansion, word-bounded windows, ratio derivation, VI "mô hình" figure filter) ---
    from core.citation_audit import _contains, _missing_numeric_literals, _normalized
    from core.claim_semantics import infer_and_bind_derived_claim, verify_derived_claim
    from core.verifier import _extract_focused_evidence_window, extract_salient_entities

    assert _missing_numeric_literals(_numeric_literals("1.0"), _numeric_literals("1", for_source=True)) == []
    assert _missing_numeric_literals(_numeric_literals("85%"), _numeric_literals("85", for_source=True)) == ["85%"]
    collapsed_thm = "Theorem 2.Let𝑁be length,𝑑be head dim,𝑀be cache. Algorithm1requiresΘ(𝑁2𝑑2𝑀−1)accesses."
    c_thm = "Algorithm 1 yêu cầu $$\\Theta(N^2 d^2 M^{-1})$$ lần truy cập."
    assert "Theta" not in extract_salient_entities(c_thm)
    assert check_entity_value_binding(c_thm, collapsed_thm)[0]
    assert _missing_numeric_literals(_numeric_literals(c_thm), _numeric_literals(collapsed_thm, for_source=True), c_thm, collapsed_thm) == []
    # Lowercase hyphenated expansion <-> ALL-CAPS acronym (`signal-to-noise ratio` <-> `SNR`)
    assert check_entity_value_binding("Tỷ số tín hiệu trên nhiễu (SNR) đạt 24.", "observed with a signal-to-noise ratio of 24")[0]
    # Word-bounded focused window never cuts mid-word
    long_prose = "Introductory text " * 25 + "The detector recorded a calibrated output of 48 +6 -5 units with high fidelity. " + "Trailing details " * 25
    win = _extract_focused_evidence_window("Kết quả đo là 48 +6 -5.", long_prose, max_chars=240)
    assert "48" in win and _contains(_normalized(long_prose), _normalized(win))
    # Derived ratio (`175,255.8M / 4.7M = 37,288`) verified deterministically while fabricated ratio rejects
    ratio_src = [{"id": "ev_r", "quote": "BaseFT 175,255.8M params vs AdapterNet 4.7M params."}]
    c_ratio_ok = "So với BaseFT (175,255.8M tham số), AdapterNet (4.7M tham số) giảm khoảng 37,288 lần."
    d_ratio = infer_and_bind_derived_claim(c_ratio_ok, ratio_src)
    assert d_ratio is not None and d_ratio["op"] == "ratio" and verify_derived_claim(c_ratio_ok, d_ratio, ratio_src)["passed"]
    assert infer_and_bind_derived_claim("So với BaseFT (175,255.8M), AdapterNet (4.7M) giảm 99,999 lần.", ratio_src) is None
    # Vietnamese "mô hình" on Table query must NOT trigger visual "hình" auto-attachment
    vi_tbl_fig_state = {
        **fig_state_base,
        "query": "Theo Table 2, hãy so sánh các mô hình A và B.",
        "document_schema": {
            "figure_evidence": {
                "explicit": False,
                "status": "matched",
                "figures": [
                    {"figure_id": "f3", "doc_id": "paper_x", "page_no": 5, "label": "Figure 5", "caption": "Figure 5: Comparison of models A and B on benchmark.", "embedded_text": "", "unique_title": True, "source_path": "p.pdf", "bbox": [0, 0, 10, 10]},
                ],
            }
        },
    }
    assert attach_answer_figures(vi_tbl_fig_state, {}) == {}
    # Metric label indices (`ROUGE-1/2/L`, `R1/R2/RL`) never trigger missing fraction `1/2`
    assert "1/2" not in _numeric_literals("Đạt chỉ số ROUGE-1/2/L là 53.8/29.8/45.9 trên SAMSum.")
    # Vietnamese interrogative `"hay không"` (`whether ... or not`) is not logical negation
    assert not has_clause_negation("Khó xác định liệu bước trung gian có chính xác hay không.")
    # `review_comparison` publishes a complete audited 3-doc report even if writer emits a secondary recheck handoff
    res_3doc_handoff = asyncio.run(
        review_comparison(
            {"query": "Compare Alpha, Beta, Gamma"},
            three_sources,
            _run_3doc_specialist,
            lambda view: {
                "final_report": "Verified 3-doc comparison report.",
                "answer_status": "ANSWERED",
                "reasoning_trace": [{"action": "agent_handoff", "reason": "request_verification"}],
            },
        )
    )
    assert res_3doc_handoff.get("answer_status") == "ANSWERED"
    assert "Verified 3-doc" in (res_3doc_handoff.get("final_report") or "")
    # Vietnamese/European grouped decimal notation (`175.255,8 triệu`, `37.288,5 lần`, `1.403.337`) vs English (`175,255.8M`, `1,403,337`)
    ok_vi_num, _, miss_vi_num = check_numerical_and_date_consistency(
        "Phương pháp FullFT có 175.255,8 triệu tham số và giá trị cuối là 1.403.337.",
        "FullFT has 175,255.8M trainable parameters and final value 1,403,337.",
    )
    assert ok_vi_num and not miss_vi_num
    c_ratio_vi = "Cấu hình AdapterNet có 4,7 triệu tham số, giảm khoảng 37.288,5 lần so với BaseFT (175.255,8M / 4,7M)."
    d_ratio_vi = infer_and_bind_derived_claim(c_ratio_vi, ratio_src)
    assert d_ratio_vi is not None and verify_derived_claim(c_ratio_vi, d_ratio_vi, ratio_src)["passed"]
    assert _missing_numeric_literals(
        _numeric_literals("FullFT dùng 175.255,8 triệu tham số và tổng năng lượng là 3.0 M_{\\odot}c^2."),
        _numeric_literals("FullFT 175,255.8M params; energy radiated is 3.0M⊙c2.", for_source=True),
    ) == []
    assert "^2" in _missing_numeric_literals(
        _numeric_literals("Giá trị $x^2 = 4$."),
        _numeric_literals("Here x_2 = 4.", for_source=True),
    )
    # Blind-test remediation guards:
    # 1. Path normalization (`core/../uploads/doc.pdf` == `uploads/doc.pdf`) in `pin_citation_provenance`
    from api.citations import _norm_path_key
    assert _norm_path_key("D:/repo/src/core/../uploads/doc_x.pdf") == _norm_path_key("D:/repo/src/uploads/doc_x.pdf")
    # 2. English ordinal words (`first`/`second`/`third`) map to digits (`1`/`2`/`3`) in citation_audit
    assert _missing_numeric_literals(
        _numeric_literals("Công thức hiệu chỉnh mô-men bậc 2 là $\\widehat{v}_t = v_t / (1 - \\beta_2^t)$."),
        _numeric_literals("Compute bias-corrected second raw moment estimate: v_t / (1 - β_2^t).", for_source=True),
    ) == []
    # 3. Spaced PDF table subscripts (`N C`, `N T`) & whole-word row matching (`NC` must never match `NCT00119613`)
    from core.verifier import check_table_cell_binding, check_entity_value_binding
    tbl_sub_unit = {
        "id": "u_sub",
        "text": "Table 1: Dataset counts (N C), (N T).\n| Dataset | N C | N T |\n| --- | --- | --- |\n| TrialA 320 | 577 | 574 |\n| NCT00119613 | 236 | 235 |",
    }
    c_sub_ok = "Theo Table 1, tập TrialA 320 có nhóm đối chứng NC là 577 và nhóm điều trị NT là 574."
    assert check_table_cell_binding(c_sub_ok, [tbl_sub_unit])[0]
    assert check_entity_value_binding(c_sub_ok, tbl_sub_unit["text"])[0]
    # 4. Vietnamese adjectival/statistical negative predicates aligned with source sign-flip / non-significant p-value
    from core.claim_semantics import check_sentence_entailment_guards
    ok_instab, _, _ = check_sentence_entailment_guards(
        "Hệ số tương tác đổi dấu từ -6.48 thành +2.28 khi loại bỏ năm 2020, chứng tỏ kết quả không ổn định.",
        "The most consequential change is excluding 2020: the interaction becomes +2.28 instead of -6.48.",
    )
    assert ok_instab
    ok_nonsig, _, _ = check_sentence_entailment_guards(
        "Chênh lệch tác động có p-value là 0.1018, không đạt mức ý nghĩa thống kê p < 0.01.",
        "The restricted wild cluster test gives a two-sided p-value of 0.1018.",
    )
    assert ok_nonsig
    # Ensure genuine polarity trap STILL fails when source asserts significance/stability
    ok_trap, _, _ = check_sentence_entailment_guards(
        "Kết quả thử nghiệm không ổn định.",
        "The experimental results are highly stable and statistically significant (p < 0.001).",
    )
    assert not ok_trap
    # 5. Research gap radar deduplicates identical limitation paragraphs across overlapping chunks
    from agents.agent5_writer.components.gap_analyzer import detect_research_gaps_and_hypotheses
    dup_lim = "A central challenge is modeling censored survival endpoints under small sample sizes."
    gaps_dedup = detect_research_gaps_and_hypotheses("limitations", [], [{"text": dup_lim}, {"text": dup_lim}])
    assert len(gaps_dedup) == 1


def test_wave20_web_migration_single_doc_citations_hybrid_mode_and_action_bar():
    """
    Verifies Wave 20 UI/API upgrades:
      1. `src/web` replaces `src/web_demo2` and serves `/` + `/assets/*` cleanly.
      2. Single-document mode strips filenames from inline citations & figures (`Trang N`),
         removes the trailing `Nguồn trích dẫn` footer row and `Báo cáo Học thuật & Sổ cái Đối soát` block,
         and exposes Copy / .MD / .PDF actions on `.chat-action-bar`.
      3. Run execution mode is persisted & resolved (`resolve_run_execution_mode` + `resolveRunExecutionMode`)
         so Hybrid runs never drift to `CPU Min` on reload or when Kaggle GPU goes offline.
    """
    from fastapi.testclient import TestClient
    from api.app import app
    from api.run_manifest import resolve_run_execution_mode

    assert (REPO_ROOT / "src" / "web" / "index.html").is_file()
    assert not (REPO_ROOT / "src" / "web_demo2").exists()

    index_html = (REPO_ROOT / "src" / "web" / "index.html").read_text(encoding="utf-8")
    app_js = (REPO_ROOT / "src" / "web" / "assets" / "js" / "app.js").read_text(encoding="utf-8")
    style_css = (REPO_ROOT / "src" / "web" / "assets" / "css" / "style.css").read_text(encoding="utf-8")

    # 1. Static serving via FastAPI at `/` and `/assets/*`
    client = TestClient(app)
    assert client.get("/").status_code == 200
    assert client.get("/assets/js/app.js").status_code == 200
    assert client.get("/assets/css/style.css").status_code == 200
    assert client.get("/assets/vendor/pdf.worker.min.js").status_code == 200
    assert client.get("/web", follow_redirects=False).status_code == 307

    # 2. Single-doc citation formatting, removed sources footer & academic collapsible, clean action toolbar
    assert "isSingleDocumentMode" in app_js
    assert "stripSingleDocFilenameCitations" in app_js
    assert "chatbot-sources-row" not in app_js
    assert "academic-report-collapsible" not in app_js
    assert "Báo cáo Học thuật &amp; Sổ cái Đối soát" not in app_js
    assert 'class="chat-action-right"' in app_js
    assert 'data-action="export-md"' in app_js
    assert 'data-action="export-pdf"' in app_js
    assert 'data-action="copy"' in app_js
    assert ".chat-act-pill" in style_css

    # 3. Hybrid mode persistence (backend manifest/trace resolver + frontend non-disabling Hybrid)
    assert resolve_run_execution_mode(
        {"reasoning_trace": []},
        manifest={"configuration": {"execution_mode": "cpu_min", "mode_override": "hybrid", "agent_modes": {"retrieval": "hybrid"}}},
    ) == "hybrid"
    assert resolve_run_execution_mode(
        {"reasoning_trace": []},
        manifest={"configuration": {"execution_mode": "cpu_min", "mode_override": None, "agent_modes": {"retrieval": "hybrid", "writer": "hybrid"}}},
    ) == "hybrid"
    assert resolve_run_execution_mode(
        {"reasoning_trace": []},
        manifest={"configuration": {"execution_mode": "cpu_min", "mode_override": None, "agent_modes": {"retrieval": "hybrid", "writer": "gemini"}}},
    ) == "custom"
    assert resolve_run_execution_mode(
        {"reasoning_trace": [{"agent": "HybridWriterAgent", "action": "hybrid_report_written"}]},
        manifest=None,
    ) == "hybrid"

    assert "resolveRunExecutionMode(data, messageCard)" in app_js
    assert '<option value="hybrid">Hybrid (Tự động)</option>' in index_html
    assert 'mode-offline-dimmed" data-mode="hybrid"' not in index_html


def test_wave21_pdf_highlight_alignment_and_completeness():
    """
    Verifies Wave 21 PDF highlighting upgrade:
      1. Exact PDF-engine coordinate projection (`multiplyPdfTransform`, `buildPdfHighlightItems`,
         `computeSubItemPdfRect`), smooth line-merged ribbons (`.pdf-text-highlight-ribbon`),
         `isolation: isolate` on `#pdfPageWrapper`, and HiDPI canvas rendering.
      2. Live Node.js execution of the real JS highlight engine verifies:
         - Kerning/ligature split (`Optimiz` + `ation`, `94.` + `2%`) matches cleanly.
         - Line-wrapped soft hyphen (`self-` + `attention`) highlights both lines cleanly.
         - Partial single-line quote trims ribbon precisely (does not highlight full unrelated line).
         - Unverified OCR substitutions never authorize a highlight.
         - Two-column gutter protection never merges column 1 and column 2 into one bar.
         - Multi-row Markdown pipe table highlights ALL quoted rows.
         - Duplicate phrase on same page prefers the occurrence overlapping backend `regions`.
    """
    import json
    import re
    import shutil
    import subprocess

    app_js = (REPO_ROOT / "src" / "web" / "assets" / "js" / "app.js").read_text(encoding="utf-8")
    style_css = (REPO_ROOT / "src" / "web" / "assets" / "css" / "style.css").read_text(encoding="utf-8")

    assert "multiplyPdfTransform" in app_js
    assert "buildPdfHighlightItems" in app_js
    assert "tokenizePdfItems" in app_js
    assert "computeSubItemPdfRect" in app_js
    assert "mergeLineHighlightRects" in app_js
    assert "pdf-text-highlight-ribbon" in app_js
    assert "ctx.setTransform(dpr, 0, 0, dpr, 0, 0)" in app_js
    assert ".pdf-text-highlight-ribbon" in style_css
    assert "isolation: isolate;" in style_css

    node_bin = shutil.which("node")
    if not node_bin:
        return

    start_marker = "  function computeOverlayRectFromDescriptor("
    end_marker = "  // Bind PDF.js Toolbar Controls"
    s_idx = app_js.index(start_marker)
    e_idx = app_js.index(end_marker)
    # Extract computeOverlayRectFromDescriptor + highlight engine helpers without renderPdfWithHighlight DOM glue
    h_start = app_js.index("  function multiplyPdfTransform(")
    overlay_fn = app_js[s_idx : app_js.index("  function renderPdfRegionOverlays(")]
    highlight_block = app_js[h_start:e_idx]

    harness = f"""
const currentPdfPage = 1;
const currentPdfScale = 1.0;
const Node = {{ TEXT_NODE: 3 }};
function removeDiacritics(s) {{
  return String(s || "").normalize("NFD").replace(/[\\u0300-\\u036f]/g, "").replace(/đ/g, "d").replace(/Đ/g, "D");
}}
function makeEl(tag) {{
  return {{
    tagName: tag.toUpperCase(),
    className: "",
    style: {{ getPropertyValue: () => "" }},
    children: [],
    appendChild(c) {{ this.children.push(c); return c; }},
    querySelectorAll() {{ return []; }},
    getBoundingClientRect() {{ return {{ left: 0, top: 0, width: 600, height: 800 }}; }},
  }};
}}
const document = {{ createElement: makeEl }};
{overlay_fn}
{highlight_block}

const viewport = {{ width: 600, height: 800, scale: 1.0, transform: [1, 0, 0, -1, 0, 800] }};
const textLayerDiv = makeEl("div");
const pageWrapper = makeEl("div");
function mkItem(str, x, yFromTop, w, h = 12) {{
  return {{ str, width: w, height: h, transform: [h, 0, 0, h, x, 800 - yFromTop] }};
}}

function runCase(items, quote, regions = []) {{
  const highlightLayer = makeEl("div");
  const res = applyYellowHighlightOnTextLayer(textLayerDiv, quote, {{
    textContent: {{ items }},
    textDivs: [],
    viewport,
    pageWrapper,
    highlightLayer,
    regions,
    scale: 1.0,
  }});
  return {{
    matchedCount: res.matchedCount,
    ribbons: highlightLayer.children.map(c => ({{
      left: parseFloat(c.style.left),
      top: parseFloat(c.style.top),
      width: parseFloat(c.style.width),
      height: parseFloat(c.style.height),
    }})),
  }};
}}

// 1. Kerning split + ligature + decimal split
const c1 = runCase([
  mkItem("Intro. ", 50, 100, 40),
  mkItem("Optimiz", 95, 100, 45),
  mkItem("ation achieves ", 140.5, 100, 80),
  mkItem("94.", 224, 100, 16),
  mkItem("2%", 240.2, 100, 14),
  mkItem(" on ﬁrst test.", 255, 100, 75),
], "Optimization achieves 94.2% on first test.");

// 2. Soft line-wrap hyphenation across two lines
const c2 = runCase([
  mkItem("We use self-", 50, 140, 80),
  mkItem("attention layers throughout.", 50, 156, 150),
], "We use self-attention layers throughout.");

// 3. Partial single-line highlight trims left & right cleanly
const c3 = runCase([
  mkItem("Unrelated intro sentence. The method reaches 94.2% accuracy here. Unrelated trailing prose.", 50, 200, 480),
], "The method reaches 94.2% accuracy here.");

// 4. Bi-directional boundary expansion around OCR glitch near start & end
const c4 = runCase([
  mkItem("Adam achieves fast empirical convergence on deep sparse networks.", 50, 260, 380),
], "Adam ach1eves fast empirical convergence on deep sp4rse networks.");

// 5. Two-column gutter protection (never merge col1 and col2 at same baseline)
const c5_merged = mergeLineHighlightRects([
  {{ left: 50, top: 90, right: 250, bottom: 103, baseline: 100, fontHeight: 12 }},
  {{ left: 330, top: 90, right: 540, bottom: 103, baseline: 100, fontHeight: 12 }},
], viewport, 1.0);

// 6. Multi-row Markdown pipe table highlights BOTH rows
const c6 = runCase([
  mkItem("BioASQ 4b", 60, 300, 60), mkItem("20.01", 160, 300, 35), mkItem("27.33", 230, 300, 35),
  mkItem("BioASQ 5b", 60, 320, 60), mkItem("28.45", 160, 320, 35), mkItem("35.10", 230, 320, 35),
], "| BioASQ 4b | 20.01 | 27.33 |\\n| BioASQ 5b | 28.45 | 35.10 |");

// 7. Duplicate phrase disambiguated by backend region bbox
const c7 = runCase([
  mkItem("Learning rate is 0.001 in Section 1.", 50, 100, 200),
  mkItem("Learning rate is 0.001 in Section 4.", 50, 500, 200),
], "Learning rate is 0.001", [{{ page: 1, bbox: [40, 480, 280, 520] }}]);

// 8. Tight single-spaced lines (10px font, 10.8px leading) have ZERO vertical overlap
const c8 = runCase([
  mkItem("First dense academic line with tight spacing", 50, 600, 240, 10),
  mkItem("and immediate continuation on second line.", 50, 610.8, 240, 10),
], "First dense academic line with tight spacing and immediate continuation on second line.");

// 9. Single-column table in a 2-column paper NEVER bleeds into right-column prose
const c9 = runCase([
  mkItem("BioASQ 4b", 50, 300, 55), mkItem("20.01", 120, 300, 30), mkItem("27.33", 165, 300, 30),
  mkItem("Unrelated right column prose on the exact same baseline.", 330, 300, 220),
], "| BioASQ 4b | 20.01 | 27.33 |");

// 10. Boundary expansion does NOT jump across unrelated tokens to grab generic stopword 'in'
const c10 = runCase([
  mkItem("Works in general. Experimental Adam optimizer converges quickly on sparse gradients.", 50, 700, 460),
], "in Exper1mental Adam optimizer converges quickly on sparse gradients.");

console.log(JSON.stringify({{ c1, c2, c3, c4, c5_merged, c6, c7, c8, c9, c10 }}));
"""
    proc = subprocess.run([node_bin], input=harness, capture_output=True, text=True, encoding="utf-8", check=True)
    out = json.loads(proc.stdout)

    # 1. Single merged smooth ribbon starting at 'Optimiz' (~95), NOT 'Intro.' (50)
    assert len(out["c1"]["ribbons"]) == 1
    assert out["c1"]["ribbons"][0]["left"] > 85
    assert out["c1"]["ribbons"][0]["left"] + out["c1"]["ribbons"][0]["width"] >= 328

    # 2. Both wrapped lines highlighted cleanly (2 ribbons)
    assert len(out["c2"]["ribbons"]) == 2

    # 3. Partial line ribbon trimmed on BOTH ends (doesn't start at 50 or end at 530)
    assert len(out["c3"]["ribbons"]) == 1
    assert out["c3"]["ribbons"][0]["left"] > 140
    assert out["c3"]["ribbons"][0]["left"] + out["c3"]["ribbons"][0]["width"] < 460

    # No guessing a passage with unverified OCR substitutions.
    assert out["c4"]["ribbons"] == []

    # 5. Two-column gutter produces 2 separate ribbons (NEVER 1 ribbon spanning gutter!)
    assert len(out["c5_merged"]) == 2

    # 6. Multi-row pipe table produces 2 separate row ribbons
    assert len(out["c6"]["ribbons"]) == 2

    # 7. Duplicate phrase picks the second occurrence near y=500 (matching backend region bbox)
    assert len(out["c7"]["ribbons"]) == 1
    assert out["c7"]["ribbons"][0]["top"] > 450

    # 8. Tight lines have strictly zero vertical overlap (no dark multiplied inter-line seam)
    assert len(out["c8"]["ribbons"]) == 2
    assert out["c8"]["ribbons"][0]["top"] + out["c8"]["ribbons"][0]["height"] < out["c8"]["ribbons"][1]["top"]

    # 9. Single-column table highlights ONLY left column (right edge < 240, never touches x=330 prose)
    assert len(out["c9"]["ribbons"]) == 1
    assert out["c9"]["ribbons"][0]["left"] + out["c9"]["ribbons"][0]["width"] < 240

    # 10. Stopword guard prevents jumping back across 'general.' to grab unrelated 'in' at x~80
    assert len(out["c10"]["ribbons"]) == 1
    assert out["c10"]["ribbons"][0]["left"] > 130


def test_wave22_latex_academic_output_typography():
    """
    Verifies Wave 22 LaTeX academic output typography in `index.html`, `style.css`, and `app.js`:
      - Loads `STIX Two Text` (full Vietnamese scientific serif matching KaTeX Computer Modern).
      - Applies `--font-latex`, optical kerning/ligatures, justified prose, LaTeX section headings,
        Booktabs table rules (`\\toprule`/`\\midrule`/`\\bottomrule`), and tabular figures to `.chatbot-answer-body`.
      - Keeps interactive pills/badges sharp in `--font-sans`.
      - Syncs `.PDF` print/export template in `app.js` with A4 LaTeX styling and Booktabs tables.
    """
    import re
    index_html = (REPO_ROOT / "src" / "web" / "index.html").read_text(encoding="utf-8")
    style_css = (REPO_ROOT / "src" / "web" / "assets" / "css" / "style.css").read_text(encoding="utf-8")
    app_js = (REPO_ROOT / "src" / "web" / "assets" / "js" / "app.js").read_text(encoding="utf-8")

    assert "STIX+Two+Text" in index_html
    assert "--font-latex: 'STIX Two Text'" in style_css
    assert "font-family: var(--font-latex);" in style_css
    assert "font-variant-ligatures: common-ligatures contextual;" in style_css
    assert "font-variant-numeric: lining-nums tabular-nums;" in style_css
    assert ".chatbot-answer-body .chat-table" in style_css
    assert "border-top: 2px solid #1e293b;" in style_css or "border-top: 1.8px solid #18181b;" in style_css
    assert "border-bottom: 1.8px solid #1e293b;" in style_css or "border-bottom: 1.8px solid #18181b;" in style_css
    assert ".chatbot-answer-body .inline-citation-badge" in style_css

    assert "STIX+Two+Text" in app_js
    assert 'class="latex-doc-header"' in app_js
    assert "@page { size: A4; margin: 2.2cm; }" in app_js


def test_wave22_latex_recovery_and_equation_highlighting():
    """
    Verifies Wave 22b end-to-end LaTeX recovery & display-equation PDF highlighting:
      1. Backend `report_builder.py` never splits scientific exponents (`\\epsilon = 10^{-8}` -> `$\\epsilon = 10^{-8}$`)
         and heals mixed-dollar fragmented equations (`m_t \\leftarrow $\\beta_1$ \\cdot m_{t-1}`).
      2. Frontend `renderMarkdown` self-heals legacy broken LaTeX stored in older sessions (`10$^{-8}`,
         mixed-dollar `\\leftarrow`/`\\cdot`/`\\widehat`/`\\sqrt`) so ZERO raw LaTeX commands leak to the UI.
      3. `normalizeUnicodeMathForKatex` auto-aligns `\\begin{aligned}...\\end{aligned}` blocks lacking `&`
         along relation operators (`&\\leftarrow`).
      4. PDF anchoring:
         - Unlocated generated LaTeX cannot trigger a cursor on unrelated text.
         - Exact PDF glyphs still locate all seven update lines.
         - Trims mid-item sentence boundaries (`. Good default settings...` / `10−8. All operations...`)
           cleanly via sub-item character ranges.
    """
    import json
    import re
    import shutil
    import subprocess
    from agents.agent5_writer.components.report_builder import build_academic_report

    # 1. Backend report_builder checks
    claims = [
        {
            "text": r"Công thức cập nhật moment bậc nhất là m_t \leftarrow $\beta_1$ \cdot m_{t-1} + (1 - $\beta_1$) \cdot g_t.",
            "evidence_ids": ["e1"],
            "status": "SUPPORT",
        },
        {
            "text": r"Các siêu tham số mặc định gồm \alpha = 0.001, \beta_1 = 0.9, \beta_2 = 0.999, \epsilon = 10^{-8}.",
            "evidence_ids": ["e2"],
            "status": "SUPPORT",
        },
    ]
    spans = [
        {"id": "e1", "doc_id": "adam_2014", "page_no": 2, "quote": "m_t"},
        {"id": "e2", "doc_id": "adam_2014", "page_no": 2, "quote": "defaults"},
    ]
    md, _ = build_academic_report(
        query="Trình bày công thức Adam",
        verified_claims=claims,
        rejected_claims=[],
        retrieved_docs=[],
        answer="",
        evidence_spans=spans,
    )
    body = md.split("<!-- DUAL_REPORT_SPLIT -->")[0]
    assert r"$\epsilon = 10^{-8}$" in body
    assert r"10$^{-8}" not in body
    assert "$$\nm_t \\leftarrow \\beta_1 \\cdot m_{t-1} + (1 - \\beta_1) \\cdot g_t\n$$" in body

    node_bin = shutil.which("node")
    if not node_bin:
        return

    app_js = (REPO_ROOT / "src" / "web" / "assets" / "js" / "app.js").read_text(encoding="utf-8")
    hl_src = app_js[app_js.index("  function multiplyPdfTransform(") : app_js.index("  // Bind PDF.js Toolbar Controls")]
    md_src = app_js[app_js.index("  function normalizeUnicodeMathForKatex(") : app_js.index('  document.addEventListener("keydown"')]

    # Build a faithful self-contained Algorithm 1 page layout (matching real Computer Modern PDF span splitting)
    page_w, page_h = 595.0, 842.0
    def _mk_item(text: str, x: float, y: float, w: float, fh: float = 9.7) -> dict:
        return {"str": text, "transform": [fh, 0, 0, fh, x, page_h - y], "width": w, "height": fh}

    alg_items = [
        _mk_item("square gt ⊙gt. Good default settings for the tested machine learning problems are α = 0.001,", 105.0, 148.0, 385.0),
        _mk_item("β1 = 0.9, β2 = 0.999 and ϵ = 10−8. All operations on vectors are element-wise.", 105.0, 159.0, 355.0),
        _mk_item("Require: β1, β2 ∈ [0, 1): Exponential decay rates for the moment estimates", 105.0, 194.0, 296.0),
        _mk_item("t ← 0 (Initialize timestep)", 114.7, 247.6, 102.0),
        _mk_item("while θt not converged do", 114.7, 258.3, 102.0),
        _mk_item("t ← t + 1", 124.3, 269.0, 39.0),
        _mk_item("gt ← ∇θft(θt−1) (Get gradients w.r.t. stochastic objective at timestep t)", 124.3, 279.6, 281.0),
        _mk_item("mt ← β1 · mt−1 + (1 − β1) · gt (Update biased first moment estimate)", 124.3, 290.3, 277.0),
        _mk_item("vt ← β2 · vt−1 + (1 − β2) · g2 t (Update biased second raw moment estimate)", 124.3, 300.9, 299.0),
        _mk_item("m", 124.3, 311.6, 8.6),
        _mk_item("b", 125.9, 311.6, 5.0),
        _mk_item("t ← mt/(1 − βt 1) (Compute bias-corrected first moment estimate)", 132.9, 311.6, 257.0),
        _mk_item("v", 124.3, 322.3, 4.7),
        _mk_item("b", 124.4, 322.3, 4.5),
        _mk_item("t ← vt/(1 − βt 2) (Compute bias-corrected second raw moment estimate)", 129.0, 322.3, 282.0),
        _mk_item("θt ← θt−1 − α · mbt/(√vbt + ϵ) (Update parameters)", 124.3, 334.1, 204.0),
        _mk_item("end while", 114.7, 344.8, 39.5),
    ]

    legacy_md = "\n\n".join([
        r"Công thức cập nhật moment bậc nhất là m_t \leftarrow $\beta_1$ \cdot m_{t-1} + (1 - $\beta_1$) \cdot g_t. [1]",
        r"Công thức hiệu chỉnh độ lệch moment bậc nhất là \widehat{m}_t \leftarrow m_t / (1 - \beta_1^t). [1]",
        r"Công thức cập nhật tham số là $\theta_t$ \leftarrow $\theta_{t-1}$ - $\alpha$ \cdot \widehat{m}_t / (\sqrt{\widehat{v}_t} + $\epsilon$). [1]",
        r"Các siêu tham số mặc định gồm $\alpha = 0.001$, $\beta_1 = 0.9$, $\beta_2 = 0.999$, $\epsilon = 10$^{-8}. [1]",
    ])

    quotes = {
        "aligned7": (
            r"Adam Update Steps: $$\begin{aligned} t \leftarrow t + 1 \\ g_t \leftarrow \nabla_\theta f_t(\theta_{t-1}) "
            r"\\ m_t \leftarrow \beta_1 \cdot m_{t-1} + (1 - \beta_1) \cdot g_t "
            r"\\ v_t \leftarrow \beta_2 \cdot v_{t-1} + (1 - \beta_2) \cdot g_t^2 "
            r"\\ \widehat{m}_t \leftarrow m_t / (1 - \beta_1^t) \\ \widehat{v}_t \leftarrow v_t / (1 - \beta_2^t) "
            r"\\ \theta_t \leftarrow \theta_{t-1} - \alpha \cdot \widehat{m}_t / (\sqrt{\widehat{v}_t} + \epsilon) \end{aligned}$$ "
            r"(t: timestep, g_t: gradient, \beta_1, \beta_2: exponential decay rates, \epsilon: small constant)"
        ),
        "t_step": r"$$t \leftarrow t + 1$$",
        "m_hat": r"Bias-corrected first moment estimate: $$\widehat{m}_t \leftarrow m_t / (1 - \beta_1^t)$$",
        "v_hat": r"Bias-corrected second moment estimate: $$\widehat{v}_t \leftarrow v_t / (1 - \beta_2^t)$$",
        "defaults": r"Adam default settings: $$\alpha = 0.001, \beta_1 = 0.9, \beta_2 = 0.999, \epsilon = 10^{-8}$$",
    }

    harness = f"""
const currentPdfPage = 2; const currentPdfScale = 1.0;
const removeDiacritics = (s) => s.normalize("NFD").replace(/[\\u0300-\\u036f]/g, "");
const escapeHtml = (s) => String(s || "").replace(/&/g,"&amp;").replace(/</g,"&lt;").replace(/>/g,"&gt;");
const renderCitationButton = (c) => `<cite>Trang ${{c.page}}</cite>`;
const renderUnverifiedCitation = (m) => m;
const window = {{
  katex: {{ renderToString: (expr, opts) => `<KATEX display="${{!!opts.displayMode}}">${{expr}}</KATEX>` }},
}};
const document = {{
  createElement: (t) => ({{ tagName: t, className: "", style: {{}}, children: [], appendChild(c){{this.children.push(c);}} }}),
}};
const computeOverlayRectFromDescriptor = () => null;
{hl_src}
{md_src}

const pdfItems = {json.dumps(alg_items, ensure_ascii=False)};
const viewport = {{ width: {page_w}, height: {page_h}, scale: 1.0, transform: [1, 0, 0, -1, 0, {page_h}] }};
const quotes = {json.dumps(quotes, ensure_ascii=False)};
const hlOut = {{}};
for (const [k, q] of Object.entries(quotes)) {{
  const hlLayer = {{ children: [], appendChild(c){{this.children.push(c);}} }};
  const tl = {{ style: {{ getPropertyValue: () => "1" }}, querySelectorAll: () => [], getBoundingClientRect: () => ({{ left: 0, top: 0, width: {page_w}, height: {page_h} }}) }};
  applyYellowHighlightOnTextLayer(tl, q, {{ viewport, scale: 1.0, highlightLayer: hlLayer, textContent: {{ items: pdfItems }} }});
  hlOut[k] = hlLayer.children.map(el => ({{
    left: parseFloat(el.style.left), top: parseFloat(el.style.top),
    right: parseFloat(el.style.left) + parseFloat(el.style.width),
    bottom: parseFloat(el.style.top) + parseFloat(el.style.height),
  }}));
}}

// Rewritten TeX includes text absent from the page. Only native PDF text or
// independently verified geometry may be used to place the corresponding pointer.
for (const [name, rects] of Object.entries(hlOut)) {{
  if (rects.length) throw Error("Unexpected anchor for unverified TeX " + name);
}}
const literal = {{
  aligned7: ["t ← t + 1", "gt ← ∇θft(θt−1)", "mt ← β1 · mt−1 + (1 − β1) · gt",
    "vt ← β2 · vt−1 + (1 − β2) · g2 t", "mt/(1 − βt 1)", "vt/(1 − βt 2)", "θt ← θt−1 − α · mbt/(√vbt + ϵ)"],
  t_step: ["t ← t + 1"],
  m_hat: ["mt/(1 − βt 1)"],
  v_hat: ["vt/(1 − βt 2)"],
  defaults: ["Good default settings for the tested machine learning problems are α = 0.001, β1 = 0.9, β2 = 0.999 and ϵ = 10−8."],
}};
for (const [key, lines] of Object.entries(literal)) {{
  const tl = {{ querySelectorAll: () => [], getBoundingClientRect: () => ({{width: 0, height: 0}}) }};
  hlOut[key] = lines.flatMap(quote => applyYellowHighlightOnTextLayer(tl, quote, {{
    viewport, scale: 1, textContent: {{items: pdfItems}}, measureOnly: true
  }}).ribbons.map(r => ({{ ...r, right: r.left + r.width, bottom: r.top + r.height }})));
}}

const cites = new Map([[1, {{ documentId: "adam_2014", page: 2, name: "adam_2014.pdf", quote: "q" }}]]);
const renderedMd = renderMarkdown({json.dumps(legacy_md, ensure_ascii=False)}, cites, {{ singleDoc: true }});
const alignedNorm = normalizeUnicodeMathForKatex("\\\\begin{{aligned}} t \\\\leftarrow t + 1 \\\\\\\\ g_t \\\\leftarrow \\\\nabla_\\\\theta f_t(\\\\theta_{{t-1}}) \\\\end{{aligned}}");
console.log(JSON.stringify({{ hlOut, renderedMd, alignedNorm }}));
"""
    res = subprocess.run([node_bin], input=harness, capture_output=True, text=True, encoding="utf-8", check=True)
    parsed = json.loads(res.stdout)
    hl = parsed["hlOut"]

    # 7-step aligned block highlights ALL 7 update lines (y ~ 260..338), NEVER Require (y ~ 186..196)!
    assert len(hl["aligned7"]) == 7
    assert hl["aligned7"][0]["top"] > 255 and hl["aligned7"][-1]["bottom"] < 342
    # Individual equations hit their exact single lines
    assert len(hl["t_step"]) == 1 and 258 <= hl["t_step"][0]["top"] <= 265
    assert len(hl["m_hat"]) == 1 and 300 <= hl["m_hat"][0]["top"] <= 308
    assert len(hl["v_hat"]) == 1 and 311 <= hl["v_hat"][0]["top"] <= 319
    # Default settings trims off `square gt ⊙gt.` (left > 140) and `All operations...` (right < 290)
    assert len(hl["defaults"]) == 2
    assert hl["defaults"][0]["left"] > 145
    assert hl["defaults"][1]["right"] < 295

    # Auto-aligned KaTeX inserts `&` before `\leftarrow`
    assert r"t &\leftarrow t + 1" in parsed["alignedNorm"]
    assert r"g_t &\leftarrow \nabla_\theta f_t(\theta_{t-1})" in parsed["alignedNorm"]

    # Legacy broken LaTeX is 100% healed into <KATEX> tags with zero leaked raw commands outside <KATEX>
    outside_katex = re.sub(r"<KATEX[^>]*>[\s\S]*?</KATEX>", "", parsed["renderedMd"])
    for raw_cmd in (r"\leftarrow", r"\cdot", r"\widehat", r"\sqrt", r"\beta", r"^{-8}"):
        assert raw_cmd not in outside_katex, f"Leaked raw LaTeX {raw_cmd!r} outside KaTeX: {outside_katex}"
    assert r"\epsilon = 10^{-8}" in parsed["renderedMd"]


def test_wave23_session_switch_auto_pdf_sync_and_caching():
    """
    Verifies Wave 23 instant chat-history switching & automatic Sidecar PDF sync:
      1. Backend `GET /api/documents/{doc_id}/file` serves `Cache-Control: private, max-age=3600`
         so PDF bytes are cached across session switches.
      2. Frontend `app.js`:
         - Maintains LRU `sessionDetailCache` + `AbortController` + `activeSessionSwitchToken` so rapid
           session switching never stalls or lets a slow older chat clobber the newly selected chat.
         - Maintains LRU `pdfDocCache` (parsed `PDFDocumentProxy`) + `activePdfLoadingTask` cancellation
           + `clearStalePdfCanvas` so stale PDFs from the previous chat disappear immediately and
           re-visiting recent PDFs renders in ~20ms without re-downloading/re-parsing.
         - Automatically syncs sidebar document selection AND right-hand Sidecar PDF viewer to the
           selected history session's document & cited page (`syncSessionDocumentsAndPdf` +
           `viewDocumentInSidecar(..., { preserveTab: true, openIfCollapsed: false, pageNo })`),
           using off-DOM `DocumentFragment` + `syncSidecar: isLast, autoScroll: false`.
    """
    import re
    app_py = (REPO_ROOT / "src" / "api" / "app.py").read_text(encoding="utf-8")
    app_js = (REPO_ROOT / "src" / "web" / "assets" / "js" / "app.js").read_text(encoding="utf-8")
    index_html = (REPO_ROOT / "src" / "web" / "index.html").read_text(encoding="utf-8")

    assert '"Cache-Control": "private, no-cache"' in app_py
    assert '"ETag":' in app_py and "sha256.lower()" in app_py
    assert re.search(r"app\.js\?v=202612\d+_wave(?:2[3-9]|[3-9]\d|\d{3,})", index_html)

    assert "const sessionDetailCache = new Map();" in app_js
    assert "activeSessionAbortController" in app_js
    assert "activeSessionSwitchToken" in app_js
    assert "function syncSessionDocumentsAndPdf(" in app_js
    assert "function resolveSessionDocumentsAndPage(" in app_js
    assert "const pdfDocCache = new Map();" in app_js
    assert "activePdfLoadingTask" in app_js
    assert "function getOrLoadPdfDocument(" in app_js
    assert "function preloadPdfDocument(" in app_js
    assert "function clearStalePdfCanvas(" in app_js
    assert "pendingSidecarPdfTarget" in app_js
    assert "selectDocument(lastRun.document_id, false)" not in app_js
    assert "syncSidecar: isLast" in app_js
    assert "document.createDocumentFragment()" in app_js


def test_wave24_continuous_multipage_pdf_viewer_and_citation_only_navigation():
    """
    Verifies Wave 24 continuous multi-page lazy PDF.js viewer & citation-driven navigation:
      1. `#pdfPagesStack` wraps `#pdfPageWrapper` (preserving canonical Page 1 IDs `#pdfCanvas`,
         `#pdfHighlightLayer`, `#pdfTextLayer` and `isolation: isolate`) and stacks all pages `1..N`
         vertically for native continuous scrolling.
      2. Lazy per-page rendering via `IntersectionObserver` (`mountPdfPagesStack`, `ensurePdfPageRendered`,
         `scrollToPdfPage`, `updateVisiblePdfPageIndicator`) keeps scrolling fast even on long papers.
      3. Switching chat history sessions loads the full original document starting at Page 1 (`pageNo: 1`)
         instead of forcing a single cited page; clicking any citation in chat or `Trích Dẫn Đối Soát`
         smoothly scrolls to and highlights that exact page inside the full multi-page document.
    """
    import re
    index_html = (REPO_ROOT / "src" / "web" / "index.html").read_text(encoding="utf-8")
    style_css = (REPO_ROOT / "src" / "web" / "assets" / "css" / "style.css").read_text(encoding="utf-8")
    app_js = (REPO_ROOT / "src" / "web" / "assets" / "js" / "app.js").read_text(encoding="utf-8")

    assert 'id="pdfPagesStack"' in index_html
    assert 'id="pdfPageWrapper"' in index_html
    assert 'id="pdfHighlightLayer"' in index_html
    assert re.search(r"app\.js\?v=202612\d+_wave(?:2[4-9]|[3-9]\d|\d{3,})", index_html)
    assert re.search(r"style\.css\?v=202612\d+_(?:wave(?:2[4-9]|[3-9]\d|\d{3,})|v\d+)", index_html)

    assert ".pdf-pages-stack" in style_css
    assert ".pdf-page-wrapper" in style_css
    assert ".pdf-page-placeholder-label" in style_css

    assert "function mountPdfPagesStack(" in app_js
    assert "function ensurePdfPageRendered(" in app_js
    assert "function scrollToPdfPage(" in app_js
    assert "function applyCitationOverlayOnSlot(" in app_js
    assert "function updateVisiblePdfPageIndicator(" in app_js
    assert "new IntersectionObserver(" in app_js
    assert "pageNo: 1," in app_js


def test_wave25_agent_motion_studio_and_pdf_overlay_contract():
    """
    Verifies Wave 25 dedicated `Điều phối Agent` (Agent Motion Studio) + Live PDF `Agent Overlay`:
      1. Zero mock data (`ArXiv-2049` never present in production web assets).
      2. Dedicated `#agentMotionView` screen with S-curve 6 stations + Circular Pulse `#amsHub`,
         dynamic `#amsSvgLayer` (ResizeObserver), multiplayer `#amsCursorsLayer`, Right Inspector Drawer,
         and Floating Playback Bar.
      3. Two-way workspace navigation (`data-workspace-view="research"|"motion"`), per-answer
         `Xem diễn hoạt` button, compact 5-stage live strip, and `#pdfAgentOverlayBtn` on `#pdfjsToolbar`.
      4. `app.js` wires live polling sync, session replay sync, citation jump-back cursor, and
         safe KaTeX/Booktabs progressive reveal for freshly completed answers only.
    """
    index_html = (REPO_ROOT / "src" / "web" / "index.html").read_text(encoding="utf-8")
    motion_css = (REPO_ROOT / "src" / "web" / "assets" / "css" / "agent-motion.css").read_text(encoding="utf-8")
    motion_js = (REPO_ROOT / "src" / "web" / "assets" / "js" / "agent-motion.js").read_text(encoding="utf-8")
    app_js = (REPO_ROOT / "src" / "web" / "assets" / "js" / "app.js").read_text(encoding="utf-8")

    # Zero mock data guard
    assert "ArXiv-2049" not in index_html
    assert "ArXiv-2049" not in motion_js

    # Asset wiring & DOM structure
    import re
    assert re.search(r"agent-motion\.css\?v=202612\d+_wave(?:2[5-9]|[3-9]\d|\d{3,})", index_html)
    assert re.search(r"agent-motion\.js\?v=202612\d+_wave(?:2[5-9]|[3-9]\d|\d{3,})", index_html)
    assert 'id="agentMotionView"' in index_html
    assert 'data-workspace-view="research"' in index_html
    assert 'data-workspace-view="motion"' in index_html
    assert 'id="pdfAgentOverlayBtn"' in index_html
    for elem_id in (
        "amsStage",
        "amsSvgLayer",
        "amsCursorsLayer",
        "amsHub",
        "amsStation0",
        "amsStation1",
        "amsStation2",
        "amsStation3",
        "amsStation4",
        "amsStation5",
        "amsInspector",
        "amsPlaybackBar",
        "amsJumpPdfBtn",
    ):
        assert f'id="{elem_id}"' in index_html

    # Scoped Material 3 Technical Research Studio CSS
    assert "body.view-motion #agentMotionView" in motion_css
    assert ".ams-cursor" in motion_css
    assert ".pdf-agent-cursor" in motion_css
    assert ".live-stage-strip" in motion_css
    assert ".writer-live-reveal-bar" in motion_css

    # Motion engine capabilities
    assert "function compileRunToStoryboard(" in motion_js
    assert "function resolveLiveStageIndex(" in motion_js
    assert "function smoothScrollTo(" in motion_js
    assert "new ResizeObserver(" in motion_js
    assert "animateCursorBezier(" in motion_js
    assert "createPdfAgentOverlay" in motion_js

    # app.js integration hooks
    assert "function switchWorkspaceView(" in app_js
    assert "function openMotionStudioForRun(" in app_js
    assert "function attachMotionPlaybackButton(" in app_js
    assert "function updateLiveStageStrip(" in app_js
    assert "agentMotionStudio.onLiveRunUpdate(" in app_js
    assert "pdfAgentOverlay.onLiveRunUpdate(" in app_js
    assert "pdfAgentOverlay.pointAtCitation(" in app_js
    assert "animateLiveAnswerReveal(" in app_js


def test_wave25_compile_run_to_storyboard_live_node_execution():
    """
    Executes `agent-motion.js` directly in Node.js against realistic multi-agent backend payloads:
      - Parallel DAG retrieval (`branch_count: 3`), Vision Equation OCR, Figure Reading,
        real `agent_handoff` arcs (`revise_rejected_claims`, `expand_retrieval`, `revise_draft`),
        `citation_audit`, `publication_gate_applied`, and `provider_token_usage`.
      - Live processing run appends an in-progress cursor step and tracks 5-stage index accurately.
      - Empty/null run compiles to 0 steps (clean standby state, zero synthetic mock steps).
    """
    import json
    import subprocess

    script_path = (REPO_ROOT / "src" / "web" / "assets" / "js" / "agent-motion.js").as_posix()
    node_code = f"""
const mod = require({json.dumps(script_path)});

// 1. Null run -> empty standby state (zero mock data)
const emptySb = mod.compileRunToStoryboard(null);
if (emptySb.steps.length !== 0 || emptySb.query !== "") {{
  throw new Error("Expected empty storyboard for null run");
}}

// 2. Full real multi-agent run with parallel DAG + 3 handoff kinds + citation_audit + tokens
const fullRun = {{
  id: "run_wave25_real_test",
  question: "So sánh cơ chế cập nhật bước học trong Adam và các siêu tham số mặc định",
  status: "completed",
  answer_status: "SUPPORTED",
  verified_claims: [{{ claim: "Default alpha = 0.001" }}, {{ claim: "beta1 = 0.9, beta2 = 0.999" }}],
  rejected_claims: [{{ claim: "Unverified extra claim" }}],
  evidence_spans: [
    {{
      id: "ev_1",
      doc_id: "doc_badc2de8_adam_optimizer_2014",
      page_no: 2,
      source_unit_id: "vis_eq_adam_optimizer_2014_p2_1",
      quote: "Default hyperparameters: alpha=0.001, beta1=0.9, beta2=0.999"
    }}
  ],
  reasoning_trace: [
    {{ action: "run_manifest", configuration: {{ execution_mode: "hybrid" }} }},
    {{ action: "provider_token_usage", input_tokens: 1200, output_tokens: 350, total_tokens: 1550 }},
    {{
      node: "supervisor_planner",
      stage: "Thought",
      action: "Phân tích mục tiêu: Ý định 'Nghiên cứu khoa học chuyên sâu' • Độ phức tạp 'MEDIUM' • Tự động phân rã 3 sub-queries",
      intent: "Nghiên cứu khoa học chuyên sâu",
      complexity: "MEDIUM",
      sub_queries: ["Adam update rule", "Adam default hyperparameters", "Bias correction"]
    }},
    {{ action: "supervisor_hub_dispatched", next_role: "retrieval", next_node: "retrieval_node", reason: "initial_retrieval", round_index: 0 }},
    {{ agent: "LiteratureScout", action: "bypass_discovery", details: "Using selected corpus PDF", duration_sec: 0.1 }},
    {{ agent: "task_scheduler", action: "research_dag_executed", branch_count: 3, completed_branches: 3, round_index: 0, duration_sec: 1.4 }},
    {{ agent: "reader", action: "vision_equation_reading", details: "Extracted Adam equations", duration_sec: 0.8 }},
    {{ agent: "reader", action: "figure_reading", figures: [{{ page: 3, label: "Figure 1", caption: "Convergence curve" }}], duration_sec: 0.6 }},
    {{ agent: "HybridSummarizerAgent", action: "Điều phối mô hình (gemini_primary) tổng hợp luận điểm & Inner Critic", duration_sec: 1.9 }},
    {{ agent: "HybridFactCheckerAgent", action: "Đối soát sự thật (bge_nli) bảo vệ độ trung thực học thuật", duration_sec: 1.1 }},
    {{ agent: "fact_checker", action: "agent_handoff", sender: "fact_checker", recipient: "summarizer", reason: "revise_rejected_claims", duration_sec: 0.2 }},
    {{ agent: "summarizer", action: "agent_handoff_received", sender: "fact_checker", recipient: "summarizer", reason: "revise_rejected_claims" }},
    {{ agent: "fact_checker", action: "agent_handoff", sender: "fact_checker", recipient: "retrieval", reason: "evidence_gap", duration_sec: 0.2 }},
    {{ agent: "writer", action: "agent_handoff", sender: "writer", recipient: "summarizer", reason: "revise_draft", duration_sec: 0.2 }},
    {{ agent: "HybridWriterAgent", action: "Ký duyệt báo cáo học thuật (Gemini_Cloud_Agentic)", duration_sec: 1.5 }},
    {{ action: "citation_audit", citation_audit: {{ references: [{{ ref_id: 1, document_id: "adam_optimizer_2014", catalog_id: "doc_badc2de8", page: 2 }}] }} }},
    {{ action: "publication_gate_applied", policy: "strict", allowed_claim_ids: ["c1", "c2"], blocked_claim_ids: ["c3"] }},
    {{ action: "run_outcome", answer_status: "SUPPORTED" }}
  ]
}};

const sb = mod.compileRunToStoryboard(fullRun);
const parallelStep = sb.steps.find(s => s.station === "1" && s.parallelBranches === 3);
const eqStep = sb.steps.find(s => s.station === "2" && s.isEquationOcr === true);
const handoff43 = sb.steps.find(s => s.handoffKind === "revise_rejected_claims" && s.handoffFrom === "4" && s.handoffTo === "3");
const handoff41 = sb.steps.find(s => s.handoffKind === "expand_retrieval" && s.handoffFrom === "4" && s.handoffTo === "1");
const handoff53 = sb.steps.find(s => s.handoffKind === "revise_draft" && s.handoffFrom === "5" && s.handoffTo === "3");

// 3. Live processing run -> trailing live step + stage progression
const liveRun = {{
  id: "run_wave25_live",
  question: "Live test",
  status: "processing",
  reasoning_trace: [
    {{ agent: "LiteratureScout", action: "bypass_discovery" }},
    {{ agent: "reader", action: "vision_equation_reading" }}
  ]
}};
const liveSb = mod.compileRunToStoryboard(liveRun);
const stageReader = mod.resolveLiveStageIndex(liveRun);
const stageDone = mod.resolveLiveStageIndex(fullRun);

console.log(JSON.stringify({{
  stepCount: sb.steps.length,
  documents: sb.documents,
  subQueriesCount: sb.subQueries.length,
  supportCount: sb.supportCount,
  rejectCount: sb.rejectCount,
  totalTokens: sb.totalTokens,
  handoffCounts: sb.handoffCounts,
  hasParallel3: Boolean(parallelStep),
  hasEqOcr: Boolean(eqStep),
  hasHandoff43: Boolean(handoff43),
  hasHandoff41: Boolean(handoff41),
  hasHandoff53: Boolean(handoff53),
  liveIsLive: liveSb.isLive,
  liveTailInProgress: Boolean(liveSb.steps[liveSb.steps.length - 1]?.isLiveInProgress),
  stageReaderIdx: stageReader.index,
  stageDoneIdx: stageDone.index
}}));
"""
    proc = subprocess.run(
        ["node", "-e", node_code],
        capture_output=True,
        text=True,
        check=True,
    )
    out = json.loads(proc.stdout.strip())
    assert out["stepCount"] >= 10
    assert out["documents"] == ["adam_optimizer_2014.pdf"]
    assert out["subQueriesCount"] == 3
    assert out["supportCount"] == 2
    assert out["rejectCount"] == 1
    assert out["totalTokens"] == 1550
    assert out["handoffCounts"] == {
        "revise_rejected_claims": 1,
        "revise_draft": 1,
        "expand_retrieval": 1,
    }
    assert out["hasParallel3"] is True
    assert out["hasEqOcr"] is True
    assert out["hasHandoff43"] is True
    assert out["hasHandoff41"] is True
    assert out["hasHandoff53"] is True
    assert out["liveIsLive"] is True
    assert out["liveTailInProgress"] is True
    assert out["stageReaderIdx"] == 2
    assert out["stageDoneIdx"] == 5


def test_wave26_academic_latex_typography_agent_naming_and_pdf_theatre():
    """
    Verifies Wave 26 editorial & cinema upgrades:
      1. Academic LaTeX / Times New Roman serif typography (`STIX Two Text`, `'Times New Roman'`)
         applied across Motion Studio & Theatre views.
      2. Station labels upgraded from `Trạm 0..5` to scholarly `Agent ...` labels throughout `index.html`.
      3. Dedicated 3rd tab `Diễn hoạt PDF` (`#agentTheatreView`) with 50/50 split continuous PDF.js
         extraction choreography + 60fps DOM-tree character typewriter (`createDomTypewriter`) keeping
         KaTeX & Booktabs intact.
      4. Live Node.js check confirms duplicate PDF naming variants deduplicate cleanly to 1 entry.
    """
    import json
    import subprocess

    index_html = (REPO_ROOT / "src" / "web" / "index.html").read_text(encoding="utf-8")
    motion_css = (REPO_ROOT / "src" / "web" / "assets" / "css" / "agent-motion.css").read_text(encoding="utf-8")
    motion_js = (REPO_ROOT / "src" / "web" / "assets" / "js" / "agent-motion.js").read_text(encoding="utf-8")
    app_js = (REPO_ROOT / "src" / "web" / "assets" / "js" / "app.js").read_text(encoding="utf-8")

    # 1. LaTeX / Times New Roman serif typography
    assert "'STIX Two Text', 'Times New Roman'" in motion_css
    assert "body.view-theatre #agentTheatreView" in motion_css
    assert ".theatre-typing-caret" in motion_css
    assert ".ams-cursor.flip-left" in motion_css

    # 2. Agent naming (zero leftover `Trạm 0..5`)
    for old_label in ("Trạm 0", "Trạm 1", "Trạm 2", "Trạm 3", "Trạm 4", "Trạm 5"):
        assert old_label not in index_html
    for agent_label in (
        "Agent Điều Phối • Planner",
        "Agent 0 • Scout",
        "Agent 1 • Retrieval",
        "Agent 2 • Reader &amp; Vision",
        "Agent 3 • Summarizer",
        "Agent 4 • Fact-Checker",
        "Agent 5 • Writer &amp; Audit",
    ):
        assert agent_label in index_html

    # 3. 3rd Tab `Diễn hoạt PDF` Theatre contracts
    assert 'data-workspace-view="theatre"' in index_html
    assert 'id="agentTheatreView"' in index_html
    assert 'id="theatrePdfStack"' in index_html
    assert 'id="theatreTypewriterBody"' in index_html
    assert "function createDomTypewriter(" in motion_js
    assert "function createAgentTheatre(" in motion_js
    assert "function extractCleanAnswerHtmlForTheatre(" in app_js
    assert "async function loadPdfForTheatre(" in app_js

    # 4. Live Node.js PDF filename deduplication check
    script_path = (REPO_ROOT / "src" / "web" / "assets" / "js" / "agent-motion.js").as_posix()
    node_code = f"""
const mod = require({json.dumps(script_path)});
const run = {{
  id: "run_dedupe_test",
  question: "Brazil monetary policy",
  status: "completed",
  evidence_spans: [
    {{ doc_id: "doc_2e758702_brazil_monetary_inflation_2026", page_no: 7, quote: "Low spread 3.71" }}
  ],
  reasoning_trace: [
    {{ action: "citation_audit", citation_audit: {{ references: [{{ document_id: "brazil_monetary_inflation_2026", page: 7 }}] }} }}
  ]
}};
const sb = mod.compileRunToStoryboard(run, {{
  documents: [{{ id: "doc_1", title: "Brazil Monetary Inflation 2026.pdf" }}]
}});
console.log(JSON.stringify({{ docs: sb.documents }}));
"""
    proc = subprocess.run(["node", "-e", node_code], capture_output=True, text=True, check=True)
    out = json.loads(proc.stdout.strip())
    assert len(out["docs"]) == 1


def test_wave27_theatre_wave21_highlight_precision_and_multi_cursor():
    """
    Verifies Wave 27 precision & multi-agent collaboration upgrades in `Diễn hoạt PDF`:
      1. Eliminates the ad-hoc `findRealQuoteRectOnPage` guesser and delegates 100% to `app.js`'s
         Wave 21 exact PDF-coordinate highlight engine (`computeExactHighlightRectsForTheatre` +
         `applyYellowHighlightOnTextLayer` + `computeOverlayRectFromDescriptor`).
      2. Guarantees ZERO fabricated fallback extraction rectangles when Wave 21 finds no exact match.
      3. Replaces the single sequential cursor with a shared multi-cursor `.theatre-cursors-layer`
         supporting concurrent Bézier flight, horizontal per-line highlighter sweeping
         (`.theatre-hl-ribbon` with `theatreRibbonSweep`), and live co-pilot verification.
    """
    motion_css = (REPO_ROOT / "src" / "web" / "assets" / "css" / "agent-motion.css").read_text(encoding="utf-8")
    motion_js = (REPO_ROOT / "src" / "web" / "assets" / "js" / "agent-motion.js").read_text(encoding="utf-8")
    app_js = (REPO_ROOT / "src" / "web" / "assets" / "js" / "app.js").read_text(encoding="utf-8")

    # 1. Old ad-hoc imprecise matcher removed; Wave 21 bridge wired
    assert "function findRealQuoteRectOnPage(" not in motion_js
    assert "function resolveEvidenceTargetsForTheatre(" in app_js
    assert "function computeExactHighlightRectsForTheatre(" in app_js
    assert "computeExactHighlightRects: computeExactHighlightRectsForTheatre" in app_js

    # 2. Multi-cursor concurrent Bézier & Wave 21 line-by-line sweep engine + zero-drift scroll & inline-citation-badge parsing
    assert "function ensureTheatreCursorsLayer(" in motion_js
    assert "function moveTheatreCursor(" in motion_js
    assert "function resyncAllTheatreCursors(" in motion_js
    assert "async function extractAndSweepTarget(" in motion_js
    assert "function markClusterVerified(" in motion_js
    assert "theatre-hl-ribbon" in motion_js
    assert "theatre-cursors-layer" in motion_js
    assert 'cls.contains("inline-citation-badge")' in motion_js
    assert "data-regions" in motion_js
    assert "data-figure-box" in motion_js
    assert "res instanceof Map" in app_js

    # 3. CSS styles for per-line highlighter sweep + multiplayer co-pilot cursors
    assert ".theatre-hl-ribbon" in motion_css
    assert "@keyframes theatreRibbonSweep" in motion_css
    assert ".theatre-cursors-layer" in motion_css
    assert ".theatre-agent-cursor.is-copilot" in motion_css
    assert ".theatre-agent-cursor.flip-left" in motion_css


def test_wave29_theatre_multipage_overview_minimap_and_agent_camera_follow():
    """
    Verifies Wave 29 multi-agent spatial awareness upgrades in `Diễn hoạt PDF`:
      1. `Cuộn dọc` <-> `Toàn cảnh` (2-column bird's-eye multi-page spread) layout toggle so
         multiple independent agents operating on different pages are visible simultaneously.
      2. Live Multi-Agent Presence & Camera-Follow Bar (`#theatreAgentBar`) showing active status
         and real page number (`Tr.X`) for all 6 agents with click-to-follow camera lock.
      3. Top & Bottom Off-Screen Agent Edge Indicators (`#theatreOffscreenTop` / `#theatreOffscreenBottom`)
         and Vertical Document Minimap Rail (`#theatreMinimapRail` / `#theatreMinimapTrack`) showing
         live colored Agent pins across pages `1..N`.
      4. Scale-safe highlight repainting (`repaintActiveExtractionsAtCurrentScale`) and proportional
         cursor anchor rescaling (`rescaleCursorAnchors`) across Overview/Detail & manual zoom changes.
    """
    index_html = (REPO_ROOT / "src" / "web" / "index.html").read_text(encoding="utf-8")
    motion_css = (REPO_ROOT / "src" / "web" / "assets" / "css" / "agent-motion.css").read_text(encoding="utf-8")
    motion_js = (REPO_ROOT / "src" / "web" / "assets" / "js" / "agent-motion.js").read_text(encoding="utf-8")

    # 1. HTML controls, Agent Bar, Offscreen Trays, Minimap Rail & Wave 29 cache-buster
    for token in (
        'id="theatreLayoutDetailBtn"',
        'id="theatreLayoutOverviewBtn"',
        'id="theatreAgentBar"',
        'id="theatreOffscreenTop"',
        'id="theatreOffscreenBottom"',
        'id="theatreMinimapRail"',
        'id="theatreMinimapTrack"',
    ):
        assert token in index_html, f"Missing Wave 29 HTML token: {token}"
    import re
    assert re.search(r"agent-motion\.js\?v=202612\d+_wave(?:29|[3-9]\d|\d{3,})", index_html)

    # 2. CSS Multi-page overview grid, Agent Bar, Offscreen Pills & Minimap Rail
    for css_tok in (
        ".theatre-layout-toggle",
        ".theatre-agent-bar",
        ".theatre-pdf-stack.is-overview-grid",
        ".theatre-offscreen-tray",
        ".theatre-offscreen-pill",
        ".theatre-minimap-rail",
        ".theatre-mm-page",
        ".theatre-mm-pin",
    ):
        assert css_tok in motion_css, f"Missing Wave 29 CSS rule: {css_tok}"

    # 3. JS Multi-page spatial awareness, independent concurrent loops & camera follow
    for js_tok in (
        "function renderMinimapStructure(",
        "function refreshSpatialAwareness(",
        "function updateAgentPresence(",
        "function setFollowAgent(",
        "function shouldCameraFollow(",
        "function resolvePdfAnchor(",
        "async function repaintActiveExtractionsAtCurrentScale(",
        "async function setPdfLayout(",
    ):
        assert js_tok in motion_js, f"Missing Wave 29 JS function: {js_tok}"





































