"""Phase 4 (P2) tests: real API metrics (llm_calls, rounds, elapsed_ms), state scoping, output contracts, and calibration hygiene."""

from __future__ import annotations

import os
import sys
import time

import pytest
from fastapi.testclient import TestClient

MAIN_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if MAIN_DIR not in sys.path:
    sys.path.insert(0, MAIN_DIR)

from api import app as app_mod
from core.agent_executor import AgentTaskExecutor, ORCHESTRATION_STRIP_KEYS, TaskExecutionValidationError
from core.agent_protocol import AgentTask, ProposedSubTask, TaskProposal, validate_task_proposal
from core.confidence_calibration import DEFAULT_CONFIDENCE_CALIBRATOR, EvidenceConfidenceCalibrator
from core.state import normalize_evidence_unit
from core.token_usage import TOKEN_USAGE_ACTION
from core.worker_observations import PROVIDER_INFERENCE_ACTION


def test_api_run_status_returns_null_for_legacy_empty_record_and_real_counts_for_recorded_calls(monkeypatch):
    # 1. Legacy run with NO events and NO run_outcome -> must return None (NEVER fabricated 3 / 1 / live wallclock)
    legacy_record = {
        "id": "run_legacy_empty",
        "question": "Test legacy question",
        "status": "completed",
        "created_at": "2026-01-01T00:00:00",
        "final_report": "Legacy answer.",
        "verified_claims": [],
        "rejected_claims": [],
        "evidence_spans": [],
        "reasoning_trace": [],
    }
    monkeypatch.setattr(app_mod.db, "get_run", lambda rid: legacy_record if rid == "run_legacy_empty" else None)
    res = app_mod.get_run_status("run_legacy_empty")["result"]
    assert res["llm_calls"] is None
    assert res["rounds"] is None
    assert res["elapsed_ms"] is None

    # 2. Modern CPU-Min run with 5 non-LLM events + finalized run_outcome -> llm_calls=0, fixed elapsed_ms
    cpu_record = {
        "id": "run_cpu_zero_llm",
        "question": "Test CPU min run",
        "status": "completed",
        "created_at": "2026-12-05T08:00:00",
        "final_report": "Verified CPU answer.",
        "verified_claims": [],
        "rejected_claims": [],
        "evidence_spans": [],
        "reasoning_trace": [
            {"agent": "retrieval", "action": "sqlite_fts5_search", "retry_count": 0},
            {"agent": "reader", "action": "pdf_parse", "retry_count": 0},
            {"agent": "summarizer", "action": "extractive", "retry_count": 0},
            {"agent": "fact_checker", "action": "local_check", "retry_count": 0},
            {"agent": "writer", "action": "report", "retry_count": 0},
            {"action": "run_outcome", "llm_calls": 0, "rounds": 1, "elapsed_ms": 432, "verification_status": "SUPPORTED"},
        ],
    }
    monkeypatch.setattr(app_mod.db, "get_run", lambda rid: cpu_record if rid == "run_cpu_zero_llm" else None)
    r1 = app_mod.get_run_status("run_cpu_zero_llm")["result"]
    time.sleep(0.05)
    r2 = app_mod.get_run_status("run_cpu_zero_llm")["result"]
    assert r1["llm_calls"] == 0
    assert r1["rounds"] == 1
    assert r1["elapsed_ms"] == 432
    assert r2["elapsed_ms"] == 432  # Must NOT grow across repeated GET requests

    # 3. Run with 2 actual provider/token calls amidst 6 non-LLM events -> llm_calls == 2
    llm_record = {
        "id": "run_two_llm",
        "question": "Test real LLM calls",
        "status": "completed",
        "created_at": "2026-12-05T08:00:00",
        "final_report": "Verified LLM answer.",
        "verified_claims": [],
        "rejected_claims": [],
        "evidence_spans": [],
        "reasoning_trace": [
            {"agent": "retrieval", "action": "sqlite_fts5_search", "retry_count": 0},
            {"action": TOKEN_USAGE_ACTION, "provider": "gemini", "operation": "summarize", "status": "reported", "total_tokens": 300},
            {"agent": "reader", "action": "pdf_parse", "retry_count": 1},
            {"action": TOKEN_USAGE_ACTION, "provider": "gemini", "operation": "verify", "status": "reported", "total_tokens": 200},
            {"action": PROVIDER_INFERENCE_ACTION, "provider": "gemini", "status": "ok"},
        ],
    }
    monkeypatch.setattr(app_mod.db, "get_run", lambda rid: llm_record if rid == "run_two_llm" else None)
    r3 = app_mod.get_run_status("run_two_llm")["result"]
    assert r3["llm_calls"] == 2
    assert r3["rounds"] == 2


def test_validate_task_proposal_and_executor_block_unauthorized_extra_state_keys():
    # Forbidden orchestration ledger key
    bad_ledger = TaskProposal(
        agent="fact_checker",
        objective="Try to read orchestration ledger",
        proposed_tasks=(
            ProposedSubTask(
                objective="Fetch extra context",
                target_role="retrieval",
                metadata={"extra_state_keys": ["reasoning_trace"]},
            ),
        ),
    )
    verdict_ledger = validate_task_proposal(bad_ledger, remaining_budget=3)
    assert verdict_ledger.decision == "rejected"
    assert any("forbidden_extra_state_keys" in r for r in verdict_ledger.reasons)

    # Cross-role unauthorized key (retrieval trying to request verified_claims)
    bad_cross = TaskProposal(
        agent="fact_checker",
        objective="Try to read cross-role state",
        proposed_tasks=(
            ProposedSubTask(
                objective="Fetch claims in retrieval",
                target_role="retrieval",
                metadata={"extra_state_keys": ["verified_claims"]},
            ),
        ),
    )
    verdict_cross = validate_task_proposal(bad_cross, remaining_budget=3)
    assert verdict_cross.decision == "rejected"
    assert any("unauthorized_extra_state_keys" in r for r in verdict_cross.reasons)

    # Custom/unknown role in AgentTaskExecutor MUST NOT bypass ORCHESTRATION_STRIP_KEYS via extra_state_keys
    custom_task = AgentTask(
        role="custom_analyzer",
        objective="Analyze",
        metadata={"extra_state_keys": ["reasoning_trace", "agent_messages", "token_usage"]},
    )
    base_state = {
        "query": "test",
        "reasoning_trace": [{"secret": 1}],
        "agent_messages": [{"secret": 2}],
        "token_usage": {"total": 999},
    }
    scoped = AgentTaskExecutor._build_task_state(custom_task, base_state)
    for stripped in ORCHESTRATION_STRIP_KEYS:
        assert stripped not in scoped


def test_executor_enforces_role_output_contracts():
    ret_task = AgentTask(role="retrieval", objective="Search")
    with pytest.raises(TaskExecutionValidationError):
        AgentTaskExecutor._validate_runner_output(ret_task, {"retrieved_docs": "not_a_list"})

    fc_task = AgentTask(role="fact_checker", objective="Verify")
    with pytest.raises(TaskExecutionValidationError):
        AgentTaskExecutor._validate_runner_output(fc_task, {"fact_check_label": "bogus_verdict"})

    valid = AgentTaskExecutor._validate_runner_output(fc_task, {"fact_check_label": "support", "verified_claims": []})
    assert valid["fact_check_label"] == "support"


def test_calibration_mode_and_runtime_evidence_unit_attachment():
    assert DEFAULT_CONFIDENCE_CALIBRATOR.calibration_mode == "prior_heuristic"
    unit = normalize_evidence_unit({
        "id": "u_cal_1",
        "text": "Transformer achieves 28.4 BLEU on WMT14 EN-DE.",
        "doc_id": "transformer",
        "page_no": 8,
        "extraction_method": "native_text",
        "confidence": 0.98,
    })
    assert "calibrated_confidence" in unit["metadata"]
    assert 0.05 <= unit["metadata"]["calibrated_confidence"] <= 0.99
    assert unit["metadata"]["calibration_mode"] == "prior_heuristic"

    fitted = EvidenceConfidenceCalibrator.fit([
        {"confidence": 0.95, "correct": True, "extraction_method": "native_text"},
        {"confidence": 0.90, "correct": False, "extraction_method": "ocr_fallback"},
        {"confidence": 0.85, "correct": True, "extraction_method": "native_text"},
        {"confidence": 0.60, "correct": False, "extraction_method": "ocr_fallback"},
    ])
    assert fitted.calibration_mode == "fitted_ground_truth"
