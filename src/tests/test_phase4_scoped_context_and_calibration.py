# -*- coding: utf-8 -*-
"""
Phase 4a & 4b Verification Suite:
  - Phase 4a: Role-scoped task context isolation & payload reduction telemetry in
    `AgentTaskExecutor._build_task_state()` and real LangGraph Hub `parallel_dispatch_node`.
  - Phase 4b: EvidenceUnit confidence calibration (`EvidenceConfidenceCalibrator`),
    exact Brier Score / ECE / MCE math, quality-signal penalties, idempotent `calibrate_evidence_unit()`,
    Hard-PDF extraction calibration benchmark, and Group 2 live ECE/Brier reporting.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Any

import pytest

MAIN_DIR = Path(__file__).resolve().parents[1]
if str(MAIN_DIR) not in sys.path:
    sys.path.insert(0, str(MAIN_DIR))

from core.agent_executor import (
    ORCHESTRATION_STRIP_KEYS,
    AgentTaskExecutor,
)
from core.agent_protocol import AgentTask
from core.confidence_calibration import (
    DEFAULT_CONFIDENCE_CALIBRATOR,
    EvidenceConfidenceCalibrator,
    compute_brier_score,
    compute_calibration_summary,
    compute_ece,
)
from core.state import calibrate_evidence_unit
from eval.benchmark_document_intelligence import run_document_intelligence_benchmark
from eval.run_real_llm_benchmark import render_markdown_report
from eval.six_group_metrics import aggregate_six_group_records, score_extraction_group


def _make_heavy_base_state() -> dict[str, Any]:
    big_units = [
        {
            "id": f"u_{i}",
            "doc_id": "doc_a.pdf" if i % 2 == 0 else "doc_b.pdf",
            "source_path": "/tmp/doc_a.pdf" if i % 2 == 0 else "/tmp/doc_b.pdf",
            "page_no": (i % 5) + 1,
            "text": f"Long academic passage {i} " + ("experimental result 92.4% " * 18),
            "extraction_method": "native_text",
            "confidence": 0.98,
        }
        for i in range(40)
    ]
    return {
        "run_id": "run_phase4a",
        "query": "Compare Doc A and Doc B accuracy",
        "answer_language": "en",
        "pdf_path": "/tmp/doc_a.pdf",
        "pdf_paths": ["/tmp/doc_a.pdf", "/tmp/doc_b.pdf"],
        "sub_queries": ["Doc A accuracy", "Doc B accuracy"],
        "retrieved_docs": big_units[:20],
        "seen_chunks": big_units[:20],
        "source_units": big_units,
        "answer": "Doc A achieves 92.4% accuracy [1].",
        "claims": [{"id": "c1", "text": "Doc A achieves 92.4% accuracy.", "evidence_ids": ["s1"]}],
        "evidence_spans": [{"id": "s1", "source_unit_id": "u_0", "doc_id": "doc_a.pdf", "page_no": 1, "quote": "92.4%"}],
        "verified_claims": [{"id": "c1", "text": "Doc A achieves 92.4% accuracy.", "status": "SUPPORT", "evidence_ids": ["s1"]}],
        "rejected_claims": [],
        "unverified_claims": [],
        "evidence_gaps": [{"missing_aspect": "Doc B Table 2"}],
        "fact_check_label": "support",
        "document_schema": {
            "ocr_required_docs": [],
            "figure_context": {"explicit": False},
            "publication_gate": {"research_completed": True},
            "verification_result": {"status": "SUPPORTED"},
            "research_dag": {"nodes": ["a", "b"] * 25},
            "evidence_store": {
                "sources": {f"u_{i}": {"text": "X" * 600} for i in range(40)},
                "spans": {},
                "claims": [],
            },
        },
        # Heavyweight orchestration history that MUST be stripped from every specialist
        "committed_task_commits": {
            f"old_task_{i}": {"commit_id": f"cmt_{i}", "output": {"blob": "Z" * 1200}}
            for i in range(10)
        },
        "agent_messages": [{"sender": "supervisor", "body": "M" * 400} for _ in range(15)],
        "reasoning_trace": [{"agent": "supervisor", "detail": "T" * 400} for _ in range(20)],
        "task_proposals": [{"proposal_id": "prop_1", "raw": "P" * 500}],
        "last_result": {"blob": "L" * 1000},
        "final_report": "# Huge prior report\n" + ("paragraph " * 400),
        "written_report_data": {"sections": ["S" * 500 for _ in range(8)]},
        "thinking_trace": "Thought " * 300,
        "handoff_budgets": {"retrieval": 1},
        "token_usage": {"total": 12000},
    }


# ---------------------------------------------------------------------------
# Phase 4a: Scoped Task Context in AgentTaskExecutor
# ---------------------------------------------------------------------------

def test_scoped_task_state_strips_orchestration_and_cross_role_payloads_for_every_role():
    base = _make_heavy_base_state()
    roles = ("scout", "retrieval", "reader", "summarizer", "fact_checker", "writer")

    for role in roles:
        meta: dict[str, Any] = {}
        if role == "reader":
            meta["target_doc_id"] = "/tmp/doc_b.pdf"
        task = AgentTask(task_id=f"t_{role}", role=role, objective=f"Run {role}", metadata=meta)
        scoped = AgentTaskExecutor._build_task_state(task, base)

        # 1. Orchestration ledgers NEVER leak into any role
        leaked_orch = set(scoped.keys()) & ORCHESTRATION_STRIP_KEYS
        assert leaked_orch == set(), f"Role {role} leaked orchestration keys: {leaked_orch}"
        assert scoped["pending_tasks"] == [task.to_dict()]

        # 2. Heavy serialized evidence_store never enters specialist task inputs
        if "document_schema" in scoped:
            assert "evidence_store" not in scoped["document_schema"]
            assert "research_dag" not in scoped["document_schema"]

    # Role-specific strict isolation checks
    s_scout = AgentTaskExecutor._build_task_state(AgentTask(task_id="t_s", role="scout", objective="Scout"), base)
    assert "source_units" not in s_scout and "retrieved_docs" not in s_scout and "document_schema" not in s_scout

    s_ret = AgentTaskExecutor._build_task_state(AgentTask(task_id="t_r", role="retrieval", objective="Ret"), base)
    assert "source_units" not in s_ret and "claims" not in s_ret and "verified_claims" not in s_ret
    assert "figure_context" in s_ret["document_schema"]
    assert "publication_gate" not in s_ret["document_schema"]

    s_reader = AgentTaskExecutor._build_task_state(
        AgentTask(task_id="t_rd", role="reader", objective="Read B", metadata={"target_doc_id": "/tmp/doc_b.pdf"}),
        base,
    )
    assert "claims" not in s_reader and "verified_claims" not in s_reader and "answer" not in s_reader
    assert s_reader["pdf_paths"] == ["/tmp/doc_b.pdf"]
    assert len(s_reader["retrieved_docs"]) == 10
    assert all(d["doc_id"] == "doc_b.pdf" for d in s_reader["retrieved_docs"])

    s_sum = AgentTaskExecutor._build_task_state(AgentTask(task_id="t_sm", role="summarizer", objective="Sum"), base)
    assert "source_units" in s_sum
    assert "retrieved_docs" not in s_sum and "seen_chunks" not in s_sum and "verified_claims" not in s_sum

    s_fc = AgentTaskExecutor._build_task_state(AgentTask(task_id="t_fc", role="fact_checker", objective="FC"), base)
    assert "claims" in s_fc and "evidence_spans" in s_fc and "source_units" in s_fc
    assert "publication_gate" not in s_fc["document_schema"]

    s_wr = AgentTaskExecutor._build_task_state(AgentTask(task_id="t_wr", role="writer", objective="Write"), base)
    assert "verified_claims" in s_wr and "rejected_claims" in s_wr
    assert "seen_chunks" not in s_wr
    assert s_wr["document_schema"]["publication_gate"] == {"research_completed": True}
    assert s_wr["document_schema"]["verification_result"] == {"status": "SUPPORTED"}

    # Explicit extra_state_keys opt-in works cleanly
    base_with_custom = {**base, "custom_hint": "focus_table_2"}
    s_opt = AgentTaskExecutor._build_task_state(
        AgentTask(task_id="t_opt", role="retrieval", objective="Ret", metadata={"extra_state_keys": ["custom_hint"]}),
        base_with_custom,
    )
    assert s_opt.get("custom_hint") == "focus_table_2"


def test_agent_task_executor_records_substantial_payload_reduction_telemetry():
    base = _make_heavy_base_state()
    observed_keys: dict[str, set[str]] = {}

    def ret_runner(st: dict[str, Any]) -> dict[str, Any]:
        tid = st["pending_tasks"][0]["task_id"]
        observed_keys[tid] = set(st.keys())
        return {"retrieved_docs": [{"id": f"c_{tid}", "doc_id": "doc_a.pdf", "page_no": 1, "text": "Alpha 92.4%"}]}

    def rd_runner(st: dict[str, Any]) -> dict[str, Any]:
        tid = st["pending_tasks"][0]["task_id"]
        observed_keys[tid] = set(st.keys())
        return {"source_units": list(st.get("retrieved_docs") or [])}

    executor = AgentTaskExecutor({"retrieval": ret_runner, "reader": rd_runner}, max_concurrency=2)
    tasks = [
        AgentTask(task_id="ret_1", role="retrieval", objective="Search A", metadata={"target_doc_id": "/tmp/doc_a.pdf"}),
        AgentTask(task_id="rd_1", role="reader", objective="Read A", depends_on_success=("ret_1",)),
    ]
    res = executor.execute_tasks(tasks, base)

    assert set(res.executed_task_ids) == {"ret_1", "rd_1"}
    stats = res.scoped_context_stats
    assert stats["tasks_scoped"] == 2
    assert stats["avg_scoped_keys"] < stats["avg_base_keys"]
    assert stats["avg_scoped_bytes"] < stats["avg_base_bytes"]
    assert stats["avg_byte_reduction_ratio"] >= 0.45
    assert "committed_task_commits" not in observed_keys["ret_1"]
    assert "source_units" not in observed_keys["ret_1"]
    assert "final_report" not in observed_keys["rd_1"]
    # Parent merged state still preserves committed_task_commits and rebuilt evidence_store
    assert {"ret_1", "rd_1"}.issubset(res.committed_commits.keys())
    assert "evidence_store" in res.merged_state_update["document_schema"]
    # Trace event includes compact scoped_context_stats
    batch_ev = [e for e in res.merged_state_update["reasoning_trace"] if e.get("action") == "agent_task_batch_executed"]
    assert len(batch_ev) == 1
    assert batch_ev[0]["scoped_context_stats"]["tasks_scoped"] == 2
    assert batch_ev[0]["scoped_context_stats"]["avg_byte_reduction_ratio"] >= 0.45


def test_langgraph_hub_parallel_dispatch_enforces_scoped_context(monkeypatch):
    from core import graph as graph_mod
    from core.graph import build_research_rag_graph

    seen_by_runner: dict[str, set[str]] = {}
    seen_schema_keys: dict[str, set[str]] = {}

    def fake_ret(st: dict[str, Any]) -> dict[str, Any]:
        tid = st["pending_tasks"][0]["task_id"]
        seen_by_runner[tid] = set(st.keys())
        seen_schema_keys[tid] = set((st.get("document_schema") or {}).keys())
        return {"retrieved_docs": [{"id": f"c_{tid}", "doc_id": f"{tid}.pdf", "page_no": 1, "text": f"Metric from {tid}: 91.5%"}]}

    def fake_reader(st: dict[str, Any]) -> dict[str, Any]:
        tid = st["pending_tasks"][0]["task_id"]
        seen_by_runner[tid] = set(st.keys())
        seen_schema_keys[tid] = set((st.get("document_schema") or {}).keys())
        return {"source_units": list(st.get("retrieved_docs") or [])}

    monkeypatch.setattr(
        graph_mod,
        "get_agent_runners",
        lambda _mode: {
            "retrieval": fake_ret,
            "reader": fake_reader,
            "summarizer": lambda st: {"answer": "91.5%", "claims": [], "evidence_spans": []},
            "fact_checker": lambda st: {"fact_check_label": "support", "verified_claims": [], "rejected_claims": []},
            "writer": lambda st: {"final_report": "Done"},
        },
    )

    g = build_research_rag_graph("cpu_min", supervisor_mode="hub", start_at_node="parallel_dispatch_node", auto_scout=False)
    base = _make_heavy_base_state()
    tasks = [
        AgentTask(task_id="hub_ret_a", role="retrieval", objective="A", metadata={"parallel_batch": True, "batch_kind": "multi_role_proposal", "target_doc_id": "/tmp/doc_a.pdf"}),
        AgentTask(task_id="hub_ret_b", role="retrieval", objective="B", metadata={"parallel_batch": True, "batch_kind": "multi_role_proposal", "target_doc_id": "/tmp/doc_b.pdf"}),
        AgentTask(task_id="hub_rd_c", role="reader", objective="C", depends_on_success=("hub_ret_a", "hub_ret_b"), metadata={"parallel_batch": True, "batch_kind": "multi_role_proposal"}),
    ]
    out = g.invoke({**base, "pending_tasks": [t.to_dict() for t in tasks], "max_reflection_loops": 0})

    for tid in ("hub_ret_a", "hub_ret_b", "hub_rd_c"):
        assert (seen_by_runner[tid] & ORCHESTRATION_STRIP_KEYS) == set()
        assert "evidence_store" not in seen_schema_keys[tid]
    assert "source_units" not in seen_by_runner["hub_ret_a"]
    assert "final_report" not in seen_by_runner["hub_rd_c"]

    batch_evs = [
        e for e in (out.get("reasoning_trace") or [])
        if e.get("action") == "supervisor_parallel_batch_completed"
    ]
    assert len(batch_evs) == 1
    scs = batch_evs[0]["scoped_context_stats"]
    assert scs["tasks_scoped"] == 3
    assert scs["avg_byte_reduction_ratio"] >= 0.45
    assert "evidence_store" in (out.get("document_schema") or {})


# ---------------------------------------------------------------------------
# Phase 4b: EvidenceUnit Confidence Calibration (ECE / MCE / Brier Score)
# ---------------------------------------------------------------------------

def test_brier_score_and_ece_exact_mathematical_invariants():
    # Perfect calibration & accuracy -> 0.0
    assert compute_brier_score([1.0, 0.0, 1.0], [True, False, True]) == 0.0
    ece_perf = compute_ece([1.0, 0.0, 1.0], [True, False, True], num_bins=10)
    assert ece_perf["ece"] == 0.0 and ece_perf["mce"] == 0.0

    # Maximally wrong -> 1.0
    assert compute_brier_score([1.0, 0.0], [False, True]) == 1.0
    ece_bad = compute_ece([1.0, 0.0], [False, True], num_bins=10)
    assert ece_bad["ece"] == 1.0 and ece_bad["mce"] == 1.0

    # Perfectly calibrated 0.5 uncertainty -> Brier = 0.25, ECE = 0.0
    assert compute_brier_score([0.5, 0.5], [1, 0]) == 0.25
    ece_half = compute_ece([0.5, 0.5], [1, 0], num_bins=10)
    assert ece_half["ece"] == 0.0 and ece_half["overconfidence_gap"] == 0.0

    # Exact hand-calculated 2-bin example:
    # Bin 1 [0.0, 0.5): p=[0.2, 0.4], y=[0, 0] -> avg_p=0.3, acc=0.0, gap=0.3 (weight 2/5)
    # Bin 2 [0.5, 1.0]: p=[0.8, 0.8, 0.8], y=[1, 1, 0] -> avg_p=0.8, acc=2/3, gap=0.133333 (weight 3/5)
    # ECE = 0.4 * 0.3 + 0.6 * (0.8 - 2/3) = 0.12 + 0.08 = 0.20
    ece_two = compute_ece([0.2, 0.4, 0.8, 0.8, 0.8], [0, 0, 1, 1, 0], num_bins=2)
    assert math.isclose(ece_two["ece"], 0.2, abs_tol=1e-5)
    expected_brier = (0.04 + 0.16 + 0.04 + 0.04 + 0.64) / 5.0
    assert math.isclose(compute_brier_score([0.2, 0.4, 0.8, 0.8, 0.8], [0, 0, 1, 1, 0]), expected_brier, abs_tol=1e-5)


def test_platt_calibrator_fit_strictly_improves_ece_and_brier_on_overconfident_extractions():
    samples: list[dict[str, Any]] = []
    # Native text: raw 0.98, 95% accurate (19/20)
    for i in range(20):
        samples.append({
            "confidence": 0.98,
            "correct": i < 19,
            "extraction_method": "native_text",
            "text": "Model Alpha achieves 92.4% accuracy on ImageNet validation set.",
            "bbox": [40.0, 100.0, 520.0, 140.0],
        })
    # Overconfident chart axis estimates: raw 0.82, only 50% accurate (5/10)
    for i in range(10):
        samples.append({
            "confidence": 0.82,
            "correct": i < 5,
            "extraction_method": "chart_vector_axis_est",
            "text": "Chart axis estimate: bar height 74.2 ms.",
            "bbox": [60.0, 120.0, 420.0, 320.0],
            "unit_type": "chart",
        })
    # Severely overconfident noisy OCR: raw 0.85, only 30% accurate (3/10)
    for i in range(10):
        samples.append({
            "confidence": 0.85,
            "correct": i < 3,
            "extraction_method": "ocr_tesseract",
            "text": "Clean OCR table row 84.1%." if i < 3 else "T\ufffdble \ufffd\ufffd §§§ 8?.1%",
            "bbox": [30.0, 80.0, 500.0, 120.0] if i < 3 else None,
            "unit_type": "ocr_scan",
        })

    fitted = EvidenceConfidenceCalibrator.fit(samples, per_family=True, min_family_samples=5)
    report = fitted.evaluate_before_after(samples, num_bins=10)

    assert report["n_samples"] == 40
    assert report["calibrated_ece"] < report["raw_ece"]
    assert report["calibrated_brier_score"] < report["raw_brier_score"]
    assert abs(report["overconfidence_gap_calibrated"]) < abs(report["overconfidence_gap_raw"])
    assert report["ece_reduction"] > 0.05
    assert report["brier_reduction"] > 0.02


def test_calibrate_evidence_unit_preserves_clean_native_and_penalizes_degraded_ocr_idempotently():
    clean_native = {
        "id": "u_clean",
        "doc_id": "paper.pdf",
        "page_no": 2,
        "text": "Adam achieves 91.4% top-1 accuracy with default hyperparameters β1 = 0.9 and β2 = 0.999.",
        "bbox": [50.0, 100.0, 540.0, 145.0],
        "unit_type": "text",
        "extraction_method": "native_text",
        "confidence": 0.98,
    }
    cal1 = calibrate_evidence_unit(clean_native)
    cal2 = calibrate_evidence_unit(cal1)

    # Clean native PDF units stay high (>= 0.90, well above 0.75 caveat threshold)
    assert cal1["confidence"] >= 0.90
    assert cal1["metadata"]["raw_confidence"] == 0.98
    # Strict idempotency: calibrating twice never double-shrinks
    assert cal2["confidence"] == cal1["confidence"]
    assert cal2["metadata"]["raw_confidence"] == 0.98

    corrupted_ocr = {
        "id": "u_bad_ocr",
        "doc_id": "scan.pdf",
        "page_no": 4,
        "text": "\ufffd\ufffd\ufffd §§§ ??? ###",
        "bbox": None,
        "unit_type": "ocr_scan",
        "extraction_method": "ocr_tesseract",
        "confidence": 0.82,
    }
    cal_bad = calibrate_evidence_unit(corrupted_ocr)
    # Corrupted OCR with missing bbox drops into severe degradation band (< 0.50)
    assert cal_bad["confidence"] < 0.50
    assert cal_bad["metadata"]["raw_confidence"] == 0.82


def test_hard_pdf_benchmark_and_six_group_extraction_report_ece_and_brier():
    hard = run_document_intelligence_benchmark()
    assert hard["two_col_order_accuracy"] == 1.0
    assert hard["multilevel_table_cell_recall"] == 1.0
    assert hard["cross_page_stitch_accuracy"] == 1.0
    assert hard["equation_recovery_rate"] == 1.0
    assert hard["chart_and_diagram_accuracy"] == 1.0
    assert hard["evidence_unit_schema_completeness"] == 1.0

    cal_info = hard["confidence_calibration"]
    assert cal_info["n_samples"] >= 25
    assert cal_info["calibrated_ece"] < cal_info["raw_ece"]
    assert cal_info["calibrated_brier_score"] < cal_info["raw_brier_score"]

    # Score live extraction group on mixed clean + corrupted units
    ext = score_extraction_group({
        "source_units": [
            {
                "id": "u1",
                "doc_id": "paper.pdf",
                "page_no": 1,
                "text": "Model Alpha achieves 92.4% accuracy on Benchmark X.",
                "bbox": [40.0, 80.0, 500.0, 120.0],
                "extraction_method": "native_text",
                "confidence": 0.98,
            },
            {
                "id": "u2",
                "doc_id": "scan.pdf",
                "page_no": 3,
                "text": "\ufffd\ufffd\ufffd §§§ 8?.1%",
                "bbox": None,
                "unit_type": "ocr_scan",
                "extraction_method": "ocr_tesseract",
                "confidence": 0.84,
            },
        ]
    })
    assert ext["unit_count"] == 2
    assert ext["calibrated_extraction_ece"] < ext["extraction_ece"]
    assert ext["calibrated_extraction_brier_score"] < ext["extraction_brier_score"]
    assert len(ext["calibration_pairs"]) == 2

    # Ensure Markdown report renders new calibration fields cleanly without TypeError
    fake_rec = {
        "case_id": "c1",
        "category": "single_hop_fact",
        "language": "en",
        "doc_family": "demo",
        "question": "Q",
        "answer_preview": "A",
        "retrieval": {"recall_at_5": 1.0, "recall_at_10": 1.0, "mrr_at_10": 1.0, "ndcg_at_10": 1.0, "document_coverage": 1.0, "entity_numeric_coverage": 1.0},
        "extraction": ext,
        "grounding": {"strict_groundedness": 1.0, "strict_citation_f1": 1.0, "citation_precision": 1.0, "numeric_date_exactness": 1.0, "hallucination_rate": 0.0, "hallucination": False, "expected_verification_status": "SUPPORTED", "predicted_verification_status": "SUPPORTED", "verification_status_exact_match": 1.0},
        "reasoning": {"multihop_fact_recall": 1.0, "comparative_direction_accuracy": None, "cross_doc_attribution_accuracy": None, "derived_math_accuracy": None, "task_success_rate": 1.0, "task_success": True},
        "abstention": {"is_unanswerable": False, "abstention_accuracy": 1.0, "unanswerable_refusal_rate": None, "answerable_over_refusal_rate": 0.0, "non_leaky_refusal": None, "justified_abstention_status_accuracy": None},
        "latency_token": {"latency_s": 0.5, "token_accounting_source": "estimated_offline", "input_tokens": 100, "output_tokens": 20, "total_tokens": 120, "tokens_by_agent": {"offline_pipeline": 120}, "estimated_cost_usd": 0.0, "cost_per_valid_answer_usd": 0.0, "tokens_per_valid_answer": 120, "handoffs_total": 1, "handoffs_productive": 1, "handoff_efficiency": 1.0, "used_fallback": False, "served_models": []},
    }
    summary = aggregate_six_group_records([fake_rec], hard_extraction_suite=hard)
    g2 = summary["groups"]["2_extraction"]
    assert g2["live_calibration_unit_count"] == 2
    assert g2["live_calibrated_ece"] < g2["live_extraction_ece"]
    assert g2["live_calibrated_brier_score"] < g2["live_extraction_brier_score"]

    md = render_markdown_report({
        "manifest": {
            "evaluation_mode": "offline_deterministic_ci",
            "uses_oracle_gold": False,
            "dataset_name": "demo",
            "dataset_cases_sha256": "abc123",
            "evaluated_case_count": 1,
            "document_count": 1,
            "disjointness_audit": {"disjoint": True, "prior_documents_checked": 0, "prior_questions_checked": 0},
            "cache_regime": "warm_no_cache",
            "cache_prewarmed": True,
            "latency_measurement_scope": "warm_cache_post_parse",
            "comparison_plan_enabled_for_multidoc": True,
            "global_estimated_cost_usd_total": 0.0,
            "max_cost_usd": 1.0,
            "global_budget_stopped": False,
            "git": {"commit_sha": "deadbeef0000", "branch": "animotion-agent"},
            "timestamp_utc": "2026-12-04T00:00:00+00:00",
        },
        "hard_extraction_suite": hard,
        "configurations": {"cpu_min__pipeline": {"summary": summary, "records": [fake_rec]}},
        "blind_pairwise": {},
    })
    assert "calibration_raw_ece -> calibrated_ece" in md
    assert "Raw ECE → Calibrated ECE" in md
    assert "100.0% / 100.0%" in md
