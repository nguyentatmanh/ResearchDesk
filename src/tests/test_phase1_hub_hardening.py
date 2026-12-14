"""
Phase 1 Multi-Agent Hub Hardening & Optimization Tests (Research V2):
  1. Reader false-positive table handoff suppression (multi-doc & paper-title context)
     while strictly preserving missing-column and missing-row recovery.
  2. Supervisor comparative sub-query normalization + Hub semantic deduplication,
     multi-PDF document fan-out preference, and optional `hub_token_budget` gate.
  3. Zero-Progress Revision Guard (Fact-Checker & Supervisor Gatekeeper) + explicit
     `evidence_refs` across specialist AgentDecisions.
  4. `ResearchPlan` & `TaskScheduler` Checkpoint / Resume + READY/WAITING/BLOCKED states.
"""

from __future__ import annotations

import asyncio
import json
from typing import Any

import pytest

from agents.agent2_reader.tools.reader_pipeline import (
    evaluate_reader_table_completeness,
    inspect_table_completeness,
)
from core.agent_decisions import (
    decide_fact_checker,
    decide_retrieval,
    decide_summarizer,
    decide_writer,
)
from core.config import RunConfig, use_run_config
from core.coordination import (
    AgentDecision,
    estimate_state_tokens,
    supervisor_evaluate_decision,
)
from core.research_tasks import DependencyStatus, ResearchPlan, ResearchTask, TaskStatus
from core.supervisor import AgenticSupervisorPlanner
from core.supervisor_hub import _deduplicate_subqueries_semantic, supervisor_hub_step
from core.task_scheduler import ParallelPolicy, TaskOutcome, TaskPolicy, TaskScheduler


# ==============================================================================
# 1. Reader Table Completeness — Anti-False-Positive & Strict True-Positive
# ==============================================================================

def test_reader_table_completeness_no_false_positive_on_multidoc_t06():
    units = [
        {
            "id": "u_aurora_1",
            "doc_id": "aurora_llm.pdf",
            "source_path": "/tmp/aurora_llm.pdf",
            "page_no": 1,
            "text": (
                "Aurora-7B: Efficient Sparse Attention for Long-Context Reasoning\n"
                "Latency numbers are detailed in Table 2 on page 2."
            ),
        },
        {
            "id": "u_aurora_2",
            "doc_id": "aurora_llm.pdf",
            "source_path": "/tmp/aurora_llm.pdf",
            "page_no": 2,
            "unit_type": "table",
            "text": (
                "Table 2: Inference Latency and Energy Comparison (batch=1, seq=32K)\n"
                "| Model | Latency (ms/tok) | Peak VRAM (GB) | Energy (J/tok) |\n"
                "| Aurora-7B | 14.6 | 11.4 | 0.82 |\n"
                "| Dense-7B | 29.8 | 19.4 | 1.71 |"
            ),
        },
        {
            "id": "u_echo_1",
            "doc_id": "echo_weather.pdf",
            "source_path": "/tmp/echo_weather.pdf",
            "page_no": 1,
            "text": (
                "EchoCast: Graph Neural Forecasting for Tropical Cyclone Trajectories\n"
                "Inference for a 10-day global forecast completes in 46.0 seconds."
            ),
        },
        {
            "id": "u_forge_1",
            "doc_id": "forge_robotics.pdf",
            "source_path": "/tmp/forge_robotics.pdf",
            "page_no": 1,
            "text": (
                "Forge-VLA: Tactile Vision-Language-Action Policies\n"
                "Control loop frequency runs at 50 Hz with p99 action latency 18.3 ms."
            ),
        },
    ]
    query = "Compare inference/forecast latency reported in Aurora-7B, EchoCast, and Forge-VLA."
    ok, missing = inspect_table_completeness(units, "2", query=query)
    assert ok is True
    assert missing == []

    dec, unresolved = evaluate_reader_table_completeness(
        {"query": query, "retry_count": 0, "no_new_evidence": False},
        units,
    )
    assert dec is None
    assert unresolved == []


def test_reader_table_completeness_no_false_positive_when_paper_title_outside_table_t12():
    units = [
        {
            "id": "u_bor_1",
            "doc_id": "borealis_rag.pdf",
            "source_path": "/tmp/a1b2c3d4_borealis_rag.pdf",
            "page_no": 1,
            "text": (
                "Borealis-RAG: Verifiable Multi-Document Retrieval with Cross-Encoder Calibration\n"
                "Ablation on reranker prefix retention k_keep is presented on page 2."
            ),
        },
        {
            "id": "u_bor_2",
            "doc_id": "borealis_rag.pdf",
            "source_path": "/tmp/a1b2c3d4_borealis_rag.pdf",
            "page_no": 2,
            "unit_type": "table",
            "text": (
                "Table 1: Reranker Prefix Retention Ablation\n"
                "| Setting | Recall@10 | Citation Precision | Hallucination Rate |\n"
                "| k_keep=0 | 84.1% | 89.2% | 6.4% |\n"
                "| k_keep=3 | 87.3% | 94.1% | 1.8% |"
            ),
        },
        {
            "id": "u_delta_1",
            "doc_id": "delta_econ.pdf",
            "source_path": "/tmp/delta_econ.pdf",
            "page_no": 1,
            "text": "Delta-Macro: High-Frequency Inflation Nowcasting in Emerging Markets.",
        },
    ]
    query = "In Borealis-RAG Table 1, how does Hallucination Rate change from k_keep=0 to k_keep=3?"
    ok, missing = inspect_table_completeness(units, "1", query=query)
    assert ok is True
    assert missing == []

    dec, unresolved = evaluate_reader_table_completeness(
        {"query": query, "retry_count": 0, "no_new_evidence": False},
        units,
    )
    assert dec is None
    assert unresolved == []


def test_reader_table_completeness_still_triggers_for_missing_column_or_missing_row_entity():
    # 1. Partial Table 4 missing p99 column (has p50) -> MUST trigger handoff with evidence_refs
    p50_units = [
        {
            "id": "u_p50_only",
            "doc_id": "partial_latency.pdf",
            "page_no": 2,
            "text": "Table 4: Median Latency\n| Engine | p50 (ms) |\n| Hybrid-X | 8.2 |",
        }
    ]
    dec_col, _ = evaluate_reader_table_completeness(
        {"query": "What is the p99 latency of Hybrid-X in Table 4?", "retry_count": 0},
        p50_units,
    )
    assert dec_col is not None
    assert dec_col.target_agent == "retrieval"
    assert "p99" in dec_col.reason.lower()
    assert "u_p50_only" in dec_col.evidence_refs

    # 2. Single-doc table missing requested row entity (body sentence mentions Hybrid-X, Table 4 does not)
    missing_row_units = [
        {
            "id": "u_intro",
            "doc_id": "cluster_eval.pdf",
            "page_no": 1,
            "text": "Section 1: Overview\nHybrid-X latency numbers are detailed in Table 4.",
        },
        {
            "id": "u_tbl4",
            "doc_id": "cluster_eval.pdf",
            "page_no": 3,
            "text": "Table 4: Baseline Latency\n| Engine | p99 (ms) |\n| Baseline-V1 | 22.4 |",
        },
    ]
    ok_row, missing_row = inspect_table_completeness(
        missing_row_units,
        "4",
        query="What is the p99 latency of Hybrid-X in Table 4?",
    )
    assert ok_row is False
    assert "hybrid-x" in missing_row

    # 3. Multi-doc where one queried entity (Forge-VLA) is genuinely absent from ALL units
    incomplete_multidoc = [
        {
            "id": "u_aurora_2",
            "doc_id": "aurora_llm.pdf",
            "page_no": 2,
            "text": "Table 2: Latency\n| Model | Latency (ms/tok) |\n| Aurora-7B | 14.6 |",
        },
        {
            "id": "u_echo_1",
            "doc_id": "echo_weather.pdf",
            "page_no": 1,
            "text": "EchoCast forecast latency is 46.0 seconds.",
        },
    ]
    ok_md, missing_md = inspect_table_completeness(
        incomplete_multidoc,
        "2",
        query="Compare inference/forecast latency reported in Aurora-7B, EchoCast, and Forge-VLA.",
    )
    assert ok_md is False
    assert "forge-vla" in missing_md


# ==============================================================================
# 2. Supervisor Sub-Query Normalization, Hub Deduplication & Token Budget Gate
# ==============================================================================

def test_supervisor_comparative_subqueries_never_repeat_compare_and_stay_focused():
    planner = AgenticSupervisorPlanner()
    plan = planner.plan_query(
        "Compare inference/forecast latency reported in Aurora-7B, EchoCast, and Forge-VLA."
    )
    assert "Compare" not in plan.required_entities
    assert {"Aurora-7B", "EchoCast", "Forge-VLA"}.issubset(set(plan.required_entities))
    for sq in plan.sub_queries:
        assert "compare compare" not in sq.lower()
    assert len(plan.sub_queries) <= 4
    assert any("Aurora-7B" in sq and "latency" in sq.lower() for sq in plan.sub_queries)

    # Summary with named entities should not append Vietnamese boilerplate to English query
    sum_plan = planner.plan_query("Summarize error reductions reported by Delta-Macro and EchoCast.")
    assert "Summarize" not in sum_plan.required_entities
    assert all("mục tiêu phương pháp chính" not in sq for sq in sum_plan.sub_queries)


def test_hub_deduplicates_near_duplicate_subqueries_and_prefers_document_fanout():
    deduped = _deduplicate_subqueries_semantic(
        [
            "Compare Aurora-7B latency and VRAM",
            "Aurora-7B latency and VRAM compare",
            "Forge-VLA assembly uptime and slip rate",
        ],
        threshold=0.72,
    )
    assert len(deduped) == 2
    assert deduped[0] == "Compare Aurora-7B latency and VRAM"
    assert deduped[1] == "Forge-VLA assembly uptime and slip rate"

    # Multi-PDF with multiple sub-queries -> Hub prefers `document` fan-out (1 branch per PDF)
    multi_pdf_state: dict[str, Any] = {
        "query": "Compare Aurora-7B, EchoCast, and Forge-VLA latency",
        "pdf_paths": ["/docs/aurora.pdf", "/docs/echo.pdf", "/docs/forge.pdf"],
        "sub_queries": [
            "Compare Aurora-7B, EchoCast, and Forge-VLA latency",
            "Aurora-7B latency",
            "EchoCast latency",
        ],
        "retry_count": 0,
        "last_result": {"role": "scout", "status": "completed", "decision": {"source_agent": "scout", "action": "proceed"}},
    }
    hub_multi = supervisor_hub_step(multi_pdf_state, parallel_retrieval=None, parallel_policy=ParallelPolicy.AUTO)
    assert len(hub_multi["pending_tasks"]) == 3
    assert all(t["metadata"]["batch_kind"] == "document" for t in hub_multi["pending_tasks"])
    assert hub_multi["reasoning_trace"][-1]["reason"] == "parallel_document_batch"

    # Single-PDF with ONLY near-duplicate sub-queries -> collapses to 1 -> sequential retrieval
    single_dup_state: dict[str, Any] = {
        "query": "What is Aurora-7B latency and VRAM?",
        "pdf_paths": ["/docs/aurora.pdf"],
        "sub_queries": [
            "What is Aurora-7B latency and VRAM?",
            "Aurora-7B latency VRAM",
        ],
        "retry_count": 0,
        "last_result": {"role": "scout", "status": "completed", "decision": {"source_agent": "scout", "action": "proceed"}},
    }
    hub_single_dup = supervisor_hub_step(single_dup_state, parallel_retrieval=None, parallel_policy=ParallelPolicy.AUTO)
    assert len(hub_single_dup["pending_tasks"]) == 1
    assert hub_single_dup["reasoning_trace"][-1]["next_node"] == "retrieval_node"

    # Single-PDF with >=2 genuinely distinct sub-queries -> `sub_query` fan-out
    single_distinct_state: dict[str, Any] = {
        "query": "Compare Transformer parallelization and RNN memory complexity",
        "pdf_paths": ["/docs/arch.pdf"],
        "sub_queries": [
            "Transformer self-attention parallelization throughput",
            "RNN recurrent hidden state memory bottleneck",
        ],
        "retry_count": 0,
        "last_result": {"role": "scout", "status": "completed", "decision": {"source_agent": "scout", "action": "proceed"}},
    }
    hub_single_distinct = supervisor_hub_step(
        single_distinct_state, parallel_retrieval=None, parallel_policy=ParallelPolicy.AUTO
    )
    assert len(hub_single_distinct["pending_tasks"]) == 2
    assert all(t["metadata"]["batch_kind"] == "sub_query" for t in hub_single_distinct["pending_tasks"])


def test_hub_token_budget_gate_blocks_corrective_handoff_and_allows_escalation():
    decision = AgentDecision(
        source_agent="fact_checker",
        action="request_more_evidence",
        target_agent="retrieval",
        reason="missing_evidence",
        focus=("Table 3 latency",),
        round_index=0,
        status="needs_followup",
    )

    # 1. Under budget -> approved
    under_state: dict[str, Any] = {
        "query": "What is Table 3 latency?",
        "retry_count": 0,
        "max_reflection_loops": 2,
        "hub_token_budget": 2000,
        "token_usage": {"retrieval": 400, "reader": 350},
    }
    assert estimate_state_tokens(under_state) == 750
    ho_ok, audit_ok = supervisor_evaluate_decision(decision, under_state, expected_sender="fact_checker")
    assert ho_ok is not None
    assert audit_ok is not None and audit_ok["approved"] is True
    assert audit_ok["hub_token_budget"] == 2000
    assert audit_ok["estimated_tokens_so_far"] == 750

    # 2. Exceeds budget (via handoff_budget_limits["max_tokens"]) -> rejected
    over_state: dict[str, Any] = {
        "query": "What is Table 3 latency?",
        "retry_count": 0,
        "max_reflection_loops": 2,
        "handoff_budget_limits": {"max_tokens": 600},
        "token_usage": {"total": 900},
    }
    ho_rej, audit_rej = supervisor_evaluate_decision(decision, over_state, expected_sender="fact_checker")
    assert ho_rej is None
    assert audit_rej is not None and audit_rej["approved"] is False
    assert audit_rej["rejection_reason"] == "hub_token_budget_exhausted"

    # 3. Exceeds budget via RunConfig.HUB_TOKEN_BUDGET + supervisor_hub_step sets budget_exhausted
    cfg = RunConfig.capture().with_overrides(HUB_TOKEN_BUDGET=100)
    hub_over_state: dict[str, Any] = {
        "query": "What is Table 3 latency?",
        "retry_count": 0,
        "max_reflection_loops": 2,
        "source_units": [{"id": "u1", "text": "x" * 800}],  # ~200 est tokens > 100 budget
        "fact_check_label": "not_enough_info",
        "last_result": {
            "role": "fact_checker",
            "status": "needs_followup",
            "decision": decision.to_dict(),
        },
    }
    with use_run_config(cfg):
        hub_out = supervisor_hub_step(hub_over_state)
    assert hub_out.get("budget_exhausted") is True
    eval_ev = next(e for e in hub_out["reasoning_trace"] if e.get("action") == "supervisor_decision_evaluated")
    assert eval_ev["rejection_reason"] == "hub_token_budget_exhausted"
    assert hub_out["pending_tasks"][0]["role"] == "escalation"

    # 4. Terminal `escalate_or_finalize` is NEVER blocked by token budget
    term_dec = AgentDecision(
        source_agent="fact_checker",
        action="escalate_or_finalize",
        target_agent=None,
        reason="insufficient_evidence",
        round_index=0,
        status="insufficient_evidence",
    )
    _, audit_term = supervisor_evaluate_decision(term_dec, over_state, expected_sender="fact_checker")
    assert audit_term is not None and audit_term["approved"] is True


# ==============================================================================
# 3. Zero-Progress Revision Guard & Standardized `evidence_refs`
# ==============================================================================

def test_zero_progress_revision_guard_stops_futile_unanswerable_loop():
    base_units = [{"id": "u1", "text": "Aurora-7B achieves 68.4% on MMLU-Pro."}]
    rejected = [
        {
            "claim_id": "c_bad_1",
            "claim_text": "Aurora-7B achieved BLEU on Swahili.",
            "status": "CONTRADICT",
            "reason": "Off-topic claim",
            "evidence_ids": ["sp1"],
        }
    ]

    # Round 0: first contradiction -> Fact-Checker requests revision with explicit evidence_refs
    dec_r0 = decide_fact_checker(
        {
            "query": "What BLEU score on Swahili?",
            "retry_count": 0,
            "source_units": base_units,
            "verified_claims": [],
            "rejected_claims": rejected,
            "fact_check_label": "contradict",
            "evidence_gaps": [],
            "reasoning_trace": [],
        },
        {},
    )
    assert dec_r0.action == "revise_rejected_claims"
    assert dec_r0.target_agent == "summarizer"
    assert "c_bad_1" in dec_r0.evidence_refs
    assert "sp1" in dec_r0.evidence_refs

    # Round 1: prior revision ran, STILL 0 verified claims and source_units unchanged -> escalate!
    prior_rev_trace = [
        {
            "action": "agent_handoff",
            "sender": "fact_checker",
            "recipient": "summarizer",
            "reason": "revise_rejected_claims",
            "source_units_count": 1,
            "signature": "sig_round_0",
        }
    ]
    dec_r1 = decide_fact_checker(
        {
            "query": "What BLEU score on Swahili?",
            "retry_count": 1,
            "source_units": base_units,
            "verified_claims": [],
            "rejected_claims": rejected,
            "fact_check_label": "contradict",
            "evidence_gaps": [],
            "reasoning_trace": prior_rev_trace,
        },
        {},
    )
    assert dec_r1.action == "escalate_or_finalize"
    assert dec_r1.reason == "zero_progress_contradiction_escalation"
    assert "c_bad_1" in dec_r1.evidence_refs

    # Supervisor Gatekeeper ALSO rejects an explicit mutated-focus 2nd revision loop!
    mutated_rev = AgentDecision(
        source_agent="fact_checker",
        action="revise_rejected_claims",
        target_agent="summarizer",
        reason="revise_rejected_claims",
        focus=("Slightly reworded rejected claim",),
        round_index=1,
        status="needs_followup",
    )
    ho_blocked, audit_blocked = supervisor_evaluate_decision(
        mutated_rev,
        {
            "query": "What BLEU score on Swahili?",
            "retry_count": 1,
            "max_reflection_loops": 3,
            "source_units": base_units,
            "verified_claims": [],
            "rejected_claims": rejected,
            "reasoning_trace": prior_rev_trace,
        },
        expected_sender="fact_checker",
    )
    assert ho_blocked is None
    assert audit_blocked is not None
    assert audit_blocked["rejection_reason"] == "zero_progress_revision_loop"

    # If NEW evidence arrived (`source_units` grew from 1 -> 2), revision IS permitted!
    ho_allowed, audit_allowed = supervisor_evaluate_decision(
        mutated_rev,
        {
            "query": "What BLEU score on Swahili?",
            "retry_count": 1,
            "max_reflection_loops": 3,
            "source_units": [*base_units, {"id": "u2", "text": "New appendix evidence."}],
            "verified_claims": [],
            "rejected_claims": rejected,
            "reasoning_trace": prior_rev_trace,
        },
        expected_sender="fact_checker",
    )
    assert ho_allowed is not None
    assert audit_allowed is not None and audit_allowed["approved"] is True


def test_all_specialist_decisions_include_concrete_evidence_refs():
    # Summarizer rewrite carries source_unit refs
    sum_dec = decide_summarizer(
        {
            "query": "Summarize results",
            "critic_action": "rewrite",
            "critic_feedback": {"unsupported_claims": ["Unsupported number"]},
            "source_units": [{"id": "u_s1", "text": "Accuracy is 91.2%."}],
        },
        {},
    )
    assert sum_dec.action == "revise_draft"
    assert "u_s1" in sum_dec.evidence_refs

    # Writer citation audit failure carries failed claim IDs
    writer_dec = decide_writer(
        {
            "query": "What is accuracy?",
            "source_units": [{"id": "u_w1", "text": "Accuracy is 91.2%."}],
            "verified_claims": [{"claim_id": "c_fail_99", "text": "Accuracy is 99.9%."}],
            "fact_check_label": "support",
        },
        {
            "reasoning_trace": [
                {
                    "action": "citation_audit",
                    "citation_audit": {
                        "claims": {"c_fail_99": {"status": "missing_numeric_evidence", "evidence_ids": []}},
                    },
                }
            ]
        },
    )
    assert writer_dec.action == "revise_draft"
    assert writer_dec.target_agent == "summarizer"
    assert "c_fail_99" in writer_dec.evidence_refs

    # Retrieval strategy switch carries initial doc IDs
    ret_dec = decide_retrieval(
        {
            "query": "What is Zephyr-9X score?",
            "pdf_paths": ["doc.pdf"],
            "required_entities": ["Zephyr-9X"],
            "enable_retrieval_strategy_switch": True,
        },
        {"retrieved_docs": [{"id": "chunk_01", "text": "Unrelated introduction."}]},
    )
    assert ret_dec.action == "request_more_evidence"
    assert "chunk_01" in ret_dec.evidence_refs


# ==============================================================================
# 4. ResearchPlan & TaskScheduler Checkpoint / Resume
# ==============================================================================

def test_research_plan_checkpoint_resume_and_effective_states():
    plan = ResearchPlan([
        ResearchTask("fetch_a"),
        ResearchTask("fetch_b"),
        ResearchTask("merge_strict", depends_on_success=("fetch_a", "fetch_b")),
        ResearchTask("merge_tolerant", depends_on_terminal=("fetch_a", "fetch_b")),
    ])
    assert plan.ready_task_ids() == ("fetch_a", "fetch_b")
    assert plan.effective_status("fetch_a") == DependencyStatus.READY.value
    assert plan.effective_status("merge_strict") == DependencyStatus.WAITING.value

    plan.transition("fetch_a", TaskStatus.RUNNING)
    plan.transition("fetch_a", TaskStatus.COMPLETED)
    plan.transition("fetch_b", TaskStatus.RUNNING)

    raw_ckpt = plan.to_checkpoint()
    # Must be 100% JSON round-trippable
    loaded = json.loads(json.dumps(raw_ckpt))
    by_id = {t["id"]: t for t in loaded["tasks"]}
    assert by_id["fetch_a"]["status"] == "COMPLETED"
    assert by_id["fetch_b"]["status"] == "RUNNING"
    assert by_id["merge_strict"]["effective_state"] == "WAITING"

    # Resume resets interrupted RUNNING -> PENDING while preserving COMPLETED
    resumed = ResearchPlan.from_checkpoint(loaded, reset_running_to_pending=True)
    assert resumed.tasks["fetch_a"].status == TaskStatus.COMPLETED
    assert resumed.tasks["fetch_b"].status == TaskStatus.PENDING
    assert resumed.ready_task_ids() == ("fetch_b",)

    # Explicit reset_running_to_pending=False keeps RUNNING
    strict_resumed = ResearchPlan.from_checkpoint(loaded, reset_running_to_pending=False)
    assert strict_resumed.tasks["fetch_b"].status == TaskStatus.RUNNING


def test_task_scheduler_checkpoint_resume_skips_completed_and_honors_dependency_modes():
    class _OpaqueObj:
        def __init__(self, tag: str):
            self.tag = tag

    async def exercise():
        # Simulate an interrupted plan where:
        #   - `branch_ok` already COMPLETED with JSON output
        #   - `branch_opaque` already COMPLETED with a non-JSON Python object
        #   - `branch_fail` was RUNNING when interrupted (will be reset to PENDING and fail on resume)
        #   - `strict_child` depends_on_success=("branch_ok", "branch_fail") -> MUST be SKIPPED
        #   - `tolerant_agg` depends_on_terminal=("branch_ok", "branch_opaque", "branch_fail") -> MUST COMPLETE
        plan = ResearchPlan([
            ResearchTask("branch_ok", status=TaskStatus.COMPLETED),
            ResearchTask("branch_opaque", status=TaskStatus.COMPLETED),
            ResearchTask("branch_fail"),
            ResearchTask("strict_child", depends_on_success=("branch_ok", "branch_fail")),
            ResearchTask("tolerant_agg", depends_on_terminal=("branch_ok", "branch_opaque", "branch_fail")),
        ])
        scheduler = TaskScheduler(plan.tasks.values(), max_concurrency=2)
        scheduler._outcomes["branch_ok"] = TaskOutcome(
            TaskStatus.COMPLETED, output={"score": 94.1}, attempts=1
        )
        scheduler._outcomes["branch_opaque"] = TaskOutcome(
            TaskStatus.COMPLETED, output=_OpaqueObj("hydrated"), attempts=1
        )
        # Simulate crash while `branch_fail` is RUNNING
        scheduler._plan.transition("branch_fail", TaskStatus.RUNNING)

        ckpt = scheduler.snapshot_checkpoint()
        assert ckpt["outcomes"]["branch_ok"]["output_serializable"] is True
        assert ckpt["outcomes"]["branch_opaque"]["output_serializable"] is False
        serialized = json.loads(json.dumps(ckpt))

        # Resume from JSON checkpoint, rehydrating non-JSON output via `restored_outputs`
        resumed = TaskScheduler.from_checkpoint(
            serialized,
            max_concurrency=2,
            task_policies={"branch_fail": TaskPolicy(max_retries=1, retry_on=(ConnectionError,))},
            restored_outputs={"branch_opaque": _OpaqueObj("rehydrated")},
        )
        executed: list[str] = []

        async def executor(task: ResearchTask, deps: dict[str, TaskOutcome]) -> Any:
            executed.append(task.id)
            if task.id == "branch_fail":
                raise ConnectionError("remote node unreachable")
            if task.id == "tolerant_agg":
                return {
                    "ok_score": deps["branch_ok"].output["score"],
                    "opaque_tag": deps["branch_opaque"].output.tag,
                    "fail_status": deps["branch_fail"].status.value,
                    "fail_attempts": deps["branch_fail"].attempts,
                }
            raise AssertionError(f"Unexpected task executed: {task.id}")

        results = await resumed.run(executor)
        # Already-completed tasks MUST NEVER be re-executed; `branch_fail` ran 2 attempts (1 + 1 retry)
        assert executed == ["branch_fail", "branch_fail", "tolerant_agg"]
        assert results["branch_ok"].status == TaskStatus.COMPLETED
        assert results["branch_ok"].output == {"score": 94.1}
        assert results["branch_fail"].status == TaskStatus.FAILED
        assert results["branch_fail"].attempts == 2
        assert results["strict_child"].status == TaskStatus.SKIPPED
        assert results["strict_child"].blocked_by == ("branch_fail",)
        assert results["tolerant_agg"].status == TaskStatus.COMPLETED
        assert results["tolerant_agg"].output == {
            "ok_score": 94.1,
            "opaque_tag": "rehydrated",
            "fail_status": "FAILED",
            "fail_attempts": 2,
        }

    asyncio.run(asyncio.wait_for(exercise(), timeout=10))
