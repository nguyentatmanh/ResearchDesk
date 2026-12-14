"""Comprehensive verification suite for the canonical 5-state VerificationStatus model:
  1. SUPPORTED
  2. CONTRADICTED
  3. PARTIAL_EVIDENCE
  4. INSUFFICIENT_EVIDENCE
  5. VERIFICATION_FAILED
Covers schemas/resolver, Verifier, Publication Gate, Citation Audit, Report Builder,
Escalation, EvidenceStore, Figure QA, all 6 execution modes, Graph, and API helpers.
"""

from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import patch

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agents.agent5_writer.components.report_builder import build_academic_report
from agents.agent5_writer.node import WriterAgent
from api.research_runs import run_verification_status, run_verification_summary
from api.run_manifest import get_run_manifest
from core.citation_audit import write_with_citation_audit
from core.evidence_store import EvidenceStore
from core.figure_qa import check_visual_answer, write_visual_answer
from core.graph import (
    _write_escalated_report,
    _write_with_citation_audit_fail_closed,
    apply_publication_gate,
    writer_node,
)
from core.schemas import (
    VerificationResult,
    VerificationStatus,
    collect_extraction_caveats,
    is_pre_research_control_status,
    legacy_confidence_from_status,
    normalize_verification_status,
    resolve_verification_status,
    verification_status_label,
)
from core.verifier import review_abstention, review_claims
from modes.cpu_max.fact_checker import CPUMaxFactCheckerAgent
from modes.cpu_max.writer import CPUMaxWriterAgent
from modes.cpu_min.fact_checker import CPUMinFactCheckerAgent
from modes.cpu_min.writer import CPUMinWriterAgent
from modes.gemini.fact_checker import GeminiFactCheckerAgent
from modes.gemini.writer import GeminiWriterAgent
from modes.gpu_finetune.fact_checker import GPUFinetuneFactCheckerAgent
from modes.gpu_finetune.writer import GPUFinetuneWriterAgent
from modes.gpu_max.fact_checker import GPUMaxFactCheckerAgent
from modes.gpu_max.writer import GPUMaxWriterAgent
from modes.hybrid.fact_checker import HybridFactCheckerAgent
from modes.hybrid.writer import HybridWriterAgent
from utils.language import localized_status_message


def _unit(uid: str, text: str, *, doc_id: str = "paper.pdf", page_no: int = 2, confidence: float = 1.0, method: str = "native_text"):
    return {
        "id": uid,
        "text": text,
        "doc_id": doc_id,
        "page_no": page_no,
        "unit_type": "text",
        "extraction_method": method,
        "confidence": confidence,
    }


def _span(sid: str, uid: str, quote: str, *, doc_id: str = "paper.pdf", page_no: int = 2):
    return {
        "id": sid,
        "source_unit_id": uid,
        "doc_id": doc_id,
        "page_no": page_no,
        "quote": quote,
    }


# ---------------------------------------------------------------------------
# 1. Canonical 5-state Resolver Truth Table & Precedence
# ---------------------------------------------------------------------------

def test_resolver_five_states_and_strict_precedence():
    # 1) SUPPORTED -> high legacy confidence
    st, sm = resolve_verification_status(supported_count=2, fact_check_label="support", verification_complete=True)
    assert st == VerificationStatus.SUPPORTED
    assert sm["legacy_confidence"] == "high"
    assert sm["label"] == "Supported"
    assert legacy_confidence_from_status(st) == "high"

    # 2) PARTIAL_EVIDENCE -> low legacy confidence
    st, sm = resolve_verification_status(supported_count=1, insufficient_count=1, verification_complete=True)
    assert st == VerificationStatus.PARTIAL_EVIDENCE
    assert sm["legacy_confidence"] == "low"
    assert sm["label"] == "Partial Evidence"

    # 3) INSUFFICIENT_EVIDENCE -> low legacy confidence
    st, sm = resolve_verification_status(supported_count=0, insufficient_count=2, verification_complete=True)
    assert st == VerificationStatus.INSUFFICIENT_EVIDENCE
    assert sm["legacy_confidence"] == "low"
    assert sm["label"] == "Insufficient Evidence"

    # 4) CONTRADICTED beats SUPPORTED and PARTIAL_EVIDENCE
    st, sm = resolve_verification_status(
        supported_count=3,
        contradicted_count=1,
        insufficient_count=1,
        fact_check_label="contradict",
        verification_complete=True,
    )
    assert st == VerificationStatus.CONTRADICTED
    assert sm["legacy_confidence"] == "low"
    assert sm["label"] == "Contradicted"

    # 5) VERIFICATION_FAILED beats CONTRADICTED and SUPPORTED
    st, sm = resolve_verification_status(
        supported_count=2,
        contradicted_count=1,
        audit_failed=True,
        verification_error="citation audit crashed",
        verification_complete=False,
    )
    assert st == VerificationStatus.VERIFICATION_FAILED
    assert sm["legacy_confidence"] == "low"
    assert sm["label"] == "Verification Failed"
    assert sm["error"] == "citation audit crashed"

    # 6) Unexecuted verification (claims present, 0 evaluated, verification_complete=False) -> VERIFICATION_FAILED
    st, sm = resolve_verification_status(
        supported_count=0,
        contradicted_count=0,
        insufficient_count=0,
        unverified_count=2,
        verification_complete=False,
    )
    assert st == VerificationStatus.VERIFICATION_FAILED

    # Normalization & bilingual labels & pre-research control helper
    assert normalize_verification_status("Partial Evidence") == VerificationStatus.PARTIAL_EVIDENCE
    assert normalize_verification_status("verification_failed") == VerificationStatus.VERIFICATION_FAILED
    assert "Mâu thuẫn" in verification_status_label(VerificationStatus.CONTRADICTED, lang="vi")
    assert is_pre_research_control_status("WAITING_FOR_DOCUMENT") is True
    assert is_pre_research_control_status("CLARIFICATION_NEEDED") is True
    assert is_pre_research_control_status("INSUFFICIENT_EVIDENCE") is False


# ---------------------------------------------------------------------------
# 2. Verifier (`review_claims` & `review_abstention`) 5-state outputs + OCR caveats
# ---------------------------------------------------------------------------

def test_verifier_distinguishes_supported_partial_contradicted_insufficient_and_failed():
    u1 = _unit("u1", "Our ResNet-50 model achieves 91.4% top-1 accuracy on ImageNet in 2024.")
    u2 = _unit("u2", "Training used AdamW optimizer with learning rate 0.001 for 90 epochs.")
    sp1 = _span("s1", "u1", u1["text"])
    sp2 = _span("s2", "u2", u2["text"])

    # SUPPORTED: all claims verified
    res_sup = review_claims(
        {
            "query": "What accuracy does ResNet-50 achieve?",
            "answer": "ResNet-50 achieves 91.4% top-1 accuracy on ImageNet in 2024.",
            "claims": [{"id": "c1", "text": "ResNet-50 achieves 91.4% top-1 accuracy on ImageNet in 2024.", "evidence_ids": ["s1"]}],
            "source_units": [u1],
            "evidence_spans": [sp1],
        },
        reviewer=lambda pairs: [{"claim_id": "c1", "status": "SUPPORT", "quote": u1["text"], "rationale": "Exact match"}],
    )
    assert res_sup["fact_check_label"] == "support"
    assert res_sup["verification_status"] == VerificationStatus.SUPPORTED.value
    assert res_sup["verification_summary"]["supported_count"] == 1
    assert res_sup["verification_summary"]["legacy_confidence"] == "high"

    # PARTIAL_EVIDENCE: 1 SUPPORT + 1 NOT_ENOUGH_INFO
    res_partial = review_claims(
        {
            "query": "Report accuracy and memory usage.",
            "answer": "ResNet-50 achieves 91.4% accuracy. Peak GPU memory is 48 GB.",
            "claims": [
                {"id": "c1", "text": "ResNet-50 achieves 91.4% top-1 accuracy on ImageNet in 2024.", "evidence_ids": ["s1"]},
                {"id": "c2", "text": "Peak GPU memory usage is 48 GB during training.", "evidence_ids": ["s2"]},
            ],
            "source_units": [u1, u2],
            "evidence_spans": [sp1, sp2],
        },
        reviewer=lambda pairs: [
            {"claim_id": "c1", "status": "SUPPORT", "quote": u1["text"], "rationale": "Matched"},
            {"claim_id": "c2", "status": "NOT_ENOUGH_INFO", "quote": "", "rationale": "Not mentioned"},
        ],
    )
    assert res_partial["fact_check_label"] == "not_enough_info"
    assert res_partial["verification_status"] == VerificationStatus.PARTIAL_EVIDENCE.value
    assert res_partial["verification_summary"]["supported_count"] == 1
    assert res_partial["verification_summary"]["insufficient_count"] == 1
    assert res_partial["verification_summary"]["contradicted_count"] == 0

    # CONTRADICTED: 1 SUPPORT + 1 CONTRADICT -> CONTRADICTED takes priority
    res_contra = review_claims(
        {
            "query": "Report accuracy and epochs.",
            "answer": "ResNet-50 achieves 91.4% accuracy. Training ran for 120 epochs.",
            "claims": [
                {"id": "c1", "text": "ResNet-50 achieves 91.4% top-1 accuracy on ImageNet in 2024.", "evidence_ids": ["s1"]},
                {"id": "c2", "text": "Training ran for 120 epochs instead of 90 epochs.", "evidence_ids": ["s2"]},
            ],
            "source_units": [u1, u2],
            "evidence_spans": [sp1, sp2],
        },
        reviewer=lambda pairs: [
            {"claim_id": "c1", "status": "SUPPORT", "quote": u1["text"], "rationale": "Matched"},
            {"claim_id": "c2", "status": "CONTRADICT", "quote": u2["text"], "rationale": "Source says 90 epochs"},
        ],
    )
    assert res_contra["fact_check_label"] == "contradict"
    assert res_contra["verification_status"] == VerificationStatus.CONTRADICTED.value
    assert res_contra["verification_summary"]["contradicted_count"] == 1

    # INSUFFICIENT_EVIDENCE: all NOT_ENOUGH_INFO
    res_insuff = review_claims(
        {
            "query": "What is the CO2 footprint?",
            "answer": "The CO2 footprint is 12 kg.",
            "claims": [{"id": "c1", "text": "The CO2 footprint is 12 kg.", "evidence_ids": ["s1"]}],
            "source_units": [u1],
            "evidence_spans": [sp1],
        },
        reviewer=lambda pairs: [{"claim_id": "c1", "status": "NOT_ENOUGH_INFO", "quote": "", "rationale": "Absent"}],
    )
    assert res_insuff["fact_check_label"] == "not_enough_info"
    assert res_insuff["verification_status"] == VerificationStatus.INSUFFICIENT_EVIDENCE.value

    # VERIFICATION_FAILED: unexpected internal crash inside verifier fails closed
    with patch("core.verifier._review_claims_impl", side_effect=RuntimeError("verifier backend crash")):
        res_fail = review_claims(
            {
                "query": "Test crash",
                "answer": "Some answer",
                "claims": [{"id": "c1", "text": "Some claim"}],
                "source_units": [u1],
            }
        )
    assert res_fail["verification_status"] == VerificationStatus.VERIFICATION_FAILED.value
    assert "verifier backend crash" in (res_fail.get("verification_error") or "")
    assert res_fail["verified_claims"] == []


def test_justified_abstention_keeps_support_label_but_sets_insufficient_verification_status():
    u1 = _unit("u1", "Our transformer achieves 28.4 BLEU on WMT14 English-German translation.")
    state = {
        "query": "What is the CO2 carbon footprint reported in this paper?",
        "answer": 'Based on the selected documents, information about "CO2 carbon footprint" is not mentioned in the provided sources.',
        "answer_status": "NOT_FOUND_IN_DOCUMENT",
        "source_units": [u1],
    }
    res = review_abstention(state)
    assert res is not None
    # Backwards-compatible reflection-loop stop signal preserved
    assert res["fact_check_label"] == "support"
    # Canonical 5-state status accurately reflects INSUFFICIENT_EVIDENCE (never falsely SUPPORTED!)
    assert res["verification_status"] == VerificationStatus.INSUFFICIENT_EVIDENCE.value
    assert res["verification_summary"]["abstention_justified"] is True
    assert res["verification_summary"]["legacy_confidence"] == "low"


def test_extraction_caveats_surface_low_confidence_ocr_units():
    ocr_unit = _unit(
        "u_ocr",
        "Scanned Table 2 reports F1 score 87.2% on MedQA.",
        confidence=0.68,
        method="ocr_tesseract",
    )
    sp = _span("s_ocr", "u_ocr", ocr_unit["text"])
    res = review_claims(
        {
            "query": "What F1 score is in Table 2?",
            "answer": "Scanned Table 2 reports F1 score 87.2% on MedQA.",
            "claims": [{"id": "c1", "text": "Scanned Table 2 reports F1 score 87.2% on MedQA.", "evidence_ids": ["s_ocr"]}],
            "source_units": [ocr_unit],
            "evidence_spans": [sp],
        },
        reviewer=lambda pairs: [{"claim_id": "c1", "status": "SUPPORT", "quote": ocr_unit["text"], "rationale": "Match"}],
    )
    # Confidence 0.68 (< 0.75, >= 0.50) stays SUPPORTED while surfacing explicit extraction_caveats
    assert res["verification_status"] == VerificationStatus.SUPPORTED.value
    caveats = res["verification_summary"]["extraction_caveats"]
    assert len(caveats) == 1
    assert caveats[0]["extraction_method"] == "ocr_tesseract"
    assert caveats[0]["confidence"] == 0.68

    # Extremely low extraction confidence (< 0.50) downgrades SUPPORTED -> PARTIAL_EVIDENCE
    severe_unit = _unit("u_bad", "F1 score is 87.2%.", confidence=0.40, method="ocr_tesseract")
    severe_caveats = collect_extraction_caveats(
        [{"id": "c1", "evidence_ids": ["u_bad"]}],
        [severe_unit],
    )
    st_sev, _ = resolve_verification_status(supported_count=1, extraction_caveats=severe_caveats)
    assert st_sev == VerificationStatus.PARTIAL_EVIDENCE


# ---------------------------------------------------------------------------
# 3. Publication Gate, Citation Audit & Fail-Closed Handling
# ---------------------------------------------------------------------------

def test_citation_audit_partial_and_full_drop_downgrades_status():
    u1 = _unit("u1", "Model Alpha achieves 88.5% accuracy on CIFAR-10.")
    u2 = _unit("u2", "Model Beta was trained with batch size 64.")
    sp1 = _span("s1", "u1", u1["text"])
    sp2 = _span("s2", "u2", u2["text"])

    # 1 claim passes citation audit, 1 claim fails missing_numeric_evidence -> PARTIAL_EVIDENCE
    state_partial = {
        "query": "Compare Alpha and Beta.",
        "answer": "Alpha gets 88.5% accuracy. Beta gets 99.9% accuracy.",
        "fact_check_label": "support",
        "source_units": [u1, u2],
        "retrieved_docs": [u1, u2],
        "evidence_spans": [sp1, sp2],
        "verified_claims": [
            {"id": "c1", "text": "Model Alpha achieves 88.5% accuracy on CIFAR-10.", "status": "SUPPORT", "evidence_ids": ["s1"]},
            {"id": "c2", "text": "Model Beta achieves 99.9% accuracy on CIFAR-10.", "status": "SUPPORT", "evidence_ids": ["s2"]},
        ],
        "rejected_claims": [],
        "evidence_gaps": [],
        "answer_language": "en",
    }
    out_partial = write_with_citation_audit(state_partial, CPUMinWriterAgent().run)
    assert out_partial["verification_status"] == VerificationStatus.PARTIAL_EVIDENCE.value
    assert out_partial["confidence"] == "low"
    assert out_partial["verification_summary"]["supported_count"] == 1
    assert out_partial["verification_summary"]["audit_dropped_count"] == 1
    assert "[`PARTIAL_EVIDENCE`]" in out_partial["final_report"]
    assert "Unverified or Missing Aspects" in out_partial["final_report"]

    # 0 claims survive citation audit -> INSUFFICIENT_EVIDENCE
    state_zero = {
        **state_partial,
        "verified_claims": [
            {"id": "c2", "text": "Model Beta achieves 99.9% accuracy on CIFAR-10.", "status": "SUPPORT", "evidence_ids": ["s2"]},
        ],
    }
    out_zero = write_with_citation_audit(state_zero, CPUMinWriterAgent().run)
    assert out_zero["verification_status"] == VerificationStatus.INSUFFICIENT_EVIDENCE.value
    assert out_zero["confidence"] == "low"


def test_publication_gate_and_fail_closed_verification_failed():
    # Unverified draft (claims exist, verifier never ran) -> Publication Gate emits VERIFICATION_FAILED
    unverified_state = {
        "query": "What is the F1 score?",
        "answer": "The F1 score is 92.1%.",
        "claims": [{"id": "c1", "text": "The F1 score is 92.1%."}],
        "verified_claims": [],
        "rejected_claims": [],
        "fact_check_label": "not_enough_info",
    }
    gated, gate_audit = apply_publication_gate(unverified_state, is_escalation=False)
    assert gated["verification_status"] == VerificationStatus.VERIFICATION_FAILED.value
    assert gated["confidence"] == "low"
    assert gate_audit["verification_status"] == VerificationStatus.VERIFICATION_FAILED.value

    # Fail-closed audit exception -> VERIFICATION_FAILED + localized banner
    def _broken_writer(_state):
        raise RuntimeError("citation audit boom")

    res, audit_failed = _write_with_citation_audit_fail_closed(
        {"query": "Test", "answer_language": "en", "verified_claims": [], "claims": [{"id": "c1", "text": "x"}]},
        _broken_writer,
    )
    assert audit_failed is True
    assert res["verification_status"] == VerificationStatus.VERIFICATION_FAILED.value
    assert res["confidence"] == "low"
    assert "Verification Failed" in res["final_report"]
    assert res["verification_summary"]["audit_failed"] is True


# ---------------------------------------------------------------------------
# 4. Report Builder & Status-Specific Escalation Banners (VI & EN)
# ---------------------------------------------------------------------------

def test_escalated_report_uses_distinct_status_banners():
    u1 = _unit("u1", "Latency is 14.2 ms on T4 GPU.")
    sp1 = _span("s1", "u1", u1["text"])

    # Contradicted escalation -> CONTRADICTED_BANNER + Contradiction Notice section
    contra_state = {
        "query": "What is the latency?",
        "answer_language": "vi",
        "source_units": [u1],
        "retrieved_docs": [u1],
        "evidence_spans": [sp1],
        "verified_claims": [],
        "rejected_claims": [
            {"id": "c1", "text": "Latency is 99.9 ms on T4 GPU.", "status": "CONTRADICT", "reason": "Nguồn ghi 14.2 ms"}
        ],
        "fact_check_label": "contradict",
        "retry_count": 2,
    }
    esc_contra = _write_escalated_report(contra_state, CPUMinWriterAgent().run)
    assert esc_contra["verification_status"] == VerificationStatus.CONTRADICTED.value
    assert "Mâu thuẫn với nguồn" in esc_contra["final_report"]
    assert "Nhận định Mâu thuẫn với Nguồn" in esc_contra["final_report"]

    # Partial evidence escalation -> PARTIAL_EVIDENCE_BANNER + Missing Aspects section
    partial_state = {
        "query": "What are latency and throughput?",
        "answer_language": "en",
        "source_units": [u1],
        "retrieved_docs": [u1],
        "evidence_spans": [sp1],
        "verified_claims": [{"id": "c1", "text": "Latency is 14.2 ms on T4 GPU.", "status": "SUPPORT", "evidence_ids": ["s1"]}],
        "rejected_claims": [{"id": "c2", "text": "Throughput is 500 req/s.", "status": "NOT_ENOUGH_INFO", "reason": "Not in paper"}],
        "fact_check_label": "not_enough_info",
        "retry_count": 2,
    }
    esc_partial = _write_escalated_report(partial_state, CPUMinWriterAgent().run)
    assert esc_partial["verification_status"] == VerificationStatus.PARTIAL_EVIDENCE.value
    assert "Partial Evidence" in esc_partial["final_report"]
    assert "Unverified or Missing Aspects" in esc_partial["final_report"]
    # Legacy writer_node never produces "medium" confidence
    w_out = WriterAgent().run({"query": "Empty", "verified_claims": [], "rejected_claims": [], "retrieved_docs": []})
    assert w_out["confidence"] == "low"
    assert w_out["verification_status"] == VerificationStatus.INSUFFICIENT_EVIDENCE.value

    # All 4 status-specific banners are distinct in both VI and EN
    for lang in ("vi", "en"):
        banners = {
            localized_status_message(key, language=lang)
            for key in ("CONTRADICTED_BANNER", "PARTIAL_EVIDENCE_BANNER", "INSUFFICIENT_EVIDENCE_BANNER", "VERIFICATION_FAILED_BANNER")
        }
        assert len(banners) == 4


def test_report_builder_renders_extraction_caveats_in_audit_ledger():
    u1 = _unit("u1", "Accuracy is 93.0% on benchmark X.", confidence=0.65, method="chart_vector_axis_est")
    sp1 = _span("s1", "u1", u1["text"])
    md, data = build_academic_report(
        query="What is accuracy on benchmark X?",
        verified_claims=[{"id": "c1", "text": "Accuracy is 93.0% on benchmark X.", "status": "SUPPORT", "evidence_ids": ["s1"]}],
        rejected_claims=[],
        retrieved_docs=[u1],
        evidence_spans=[sp1],
        answer_language="en",
        verification_status=VerificationStatus.SUPPORTED.value,
        verification_summary={
            "status": "SUPPORTED",
            "supported_count": 1,
            "extraction_caveats": [
                {"unit_id": "u1", "doc_id": "paper.pdf", "page_no": 2, "extraction_method": "chart_vector_axis_est", "confidence": 0.65}
            ],
        },
    )
    assert data["verification_status"] == VerificationStatus.SUPPORTED.value
    assert data["status"] == "ANSWERED_DIRECT_QUOTE"
    assert data["confidence"] == "high"
    assert "chart_vector_axis_est" in md
    assert "[`SUPPORTED`]" in md


# ---------------------------------------------------------------------------
# 5. Parity Across All 6 Modes, EvidenceStore, Figure QA & API Persistence
# ---------------------------------------------------------------------------

def test_all_six_modes_fact_checkers_and_writers_emit_verification_status():
    u1 = _unit("u1", "The proposed LoRA rank is 16 with alpha 32.")
    sp1 = _span("s1", "u1", u1["text"])
    base_state = {
        "query": "What is the LoRA rank?",
        "answer": "The proposed LoRA rank is 16 with alpha 32.",
        "claims": [{"id": "c1", "text": "The proposed LoRA rank is 16 with alpha 32.", "evidence_ids": ["s1"]}],
        "source_units": [u1],
        "retrieved_docs": [u1],
        "evidence_spans": [sp1],
        "answer_language": "en",
    }

    # Fact-checkers across all 6 modes (offline deterministic path where remote/API isn't called)
    fc_agents = [
        CPUMinFactCheckerAgent(),
        CPUMaxFactCheckerAgent(),
        GPUFinetuneFactCheckerAgent(),
        GPUMaxFactCheckerAgent(),
        HybridFactCheckerAgent(),
    ]
    for agent in fc_agents:
        if hasattr(agent, "settings"):
            agent.settings.REMOTE_INFERENCE_URL = ""
        res = agent.run(dict(base_state))
        assert res.get("verification_status") in {s.value for s in VerificationStatus}
        assert isinstance(res.get("verification_summary"), dict)

    # Gemini fact checker with mocked _review
    gem_fc = GeminiFactCheckerAgent()
    with patch.object(gem_fc, "_review", return_value=[{"claim_id": "c1", "status": "SUPPORT", "quote": u1["text"], "rationale": "ok"}]):
        gem_res = gem_fc.run(dict(base_state))
    assert gem_res["verification_status"] == VerificationStatus.SUPPORTED.value

    # Writers across all 6 modes
    writer_state = {
        **base_state,
        "verified_claims": [{"id": "c1", "text": "The proposed LoRA rank is 16 with alpha 32.", "status": "SUPPORT", "evidence_ids": ["s1"]}],
        "rejected_claims": [],
        "verification_status": VerificationStatus.SUPPORTED.value,
        "verification_summary": {"status": "SUPPORTED", "supported_count": 1},
    }
    for w_agent in (
        CPUMinWriterAgent(),
        CPUMaxWriterAgent(),
        GPUMaxWriterAgent(),
        GPUFinetuneWriterAgent(),
        HybridWriterAgent(),
        GeminiWriterAgent(),
    ):
        if hasattr(w_agent, "settings"):
            w_agent.settings.REMOTE_INFERENCE_URL = ""
        with patch.object(GeminiWriterAgent, "_order_verified_claims", return_value=(writer_state["verified_claims"], False)), \
             patch.object(GeminiWriterAgent, "_compile_verified_table_if_requested", return_value=""):
            w_res = w_agent.run(dict(writer_state))
        assert w_res.get("verification_status") == VerificationStatus.SUPPORTED.value
        assert w_res["written_report_data"]["verification_status"] == VerificationStatus.SUPPORTED.value


def test_evidence_store_figure_qa_and_api_helpers():
    u1 = _unit("u1", "Figure 1 shows an encoder-decoder diagram.")
    sp1 = _span("s1", "u1", u1["text"])

    # EvidenceStore summary exposes 5-state verification_status + granular counts
    store = EvidenceStore.from_state({
        "source_units": [u1],
        "evidence_spans": [sp1],
        "verified_claims": [{"id": "c1", "text": u1["text"], "status": "SUPPORT", "evidence_ids": ["s1"]}],
        "rejected_claims": [{"id": "c2", "text": "Missing claim", "status": "NOT_ENOUGH_INFO"}],
        "evidence_gaps": [{"missing_aspect": "Missing claim", "suggested_query": "q"}],
    })
    s = store.summary()
    assert s["verification_status"] == VerificationStatus.PARTIAL_EVIDENCE.value
    assert s["supported_claim_count"] == 1
    assert s["insufficient_claim_count"] == 1
    assert s["contradicted_claim_count"] == 0

    # Figure QA emits PARTIAL_EVIDENCE (visual pixel interpretation safety invariant)
    vis_fc = check_visual_answer({
        "claims": [{"id": "c1", "text": u1["text"], "evidence_ids": ["s1"]}],
        "evidence_spans": [sp1],
        "source_units": [u1],
        "answer_status": "FIGURE_RESPONSE",
    })
    assert vis_fc["verification_status"] == VerificationStatus.PARTIAL_EVIDENCE.value
    vis_w = write_visual_answer({
        "answer": "Figure 1 shows an encoder-decoder diagram [1].",
        "answer_language": "en",
        "verified_claims": vis_fc["verified_claims"],
        "rejected_claims": [],
        "evidence_spans": [sp1],
        "answer_status": "FIGURE_RESPONSE",
    })
    assert vis_w["verification_status"] == VerificationStatus.PARTIAL_EVIDENCE.value
    assert vis_w["confidence"] == "low"

    # API persistence helpers (`run_verification_status`, `run_verification_summary`, `get_run_manifest`)
    completed_record = {
        "id": "run_1",
        "status": "completed",
        "created_at": "2026-12-04T00:00:00",
        "verified_claims": [{"id": "c1", "text": u1["text"], "status": "SUPPORT"}],
        "rejected_claims": [],
        "reasoning_trace": [
            {"action": "run_manifest", "schema_version": 1, "configuration": {}},
            {
                "action": "run_outcome",
                "verification_status": "SUPPORTED",
                "verification_summary": {"status": "SUPPORTED", "supported_count": 1, "legacy_confidence": "high"},
            },
        ],
    }
    assert run_verification_status(completed_record) == "SUPPORTED"
    assert run_verification_summary(completed_record)["supported_count"] == 1
    manifest = get_run_manifest(completed_record)
    assert manifest is not None and manifest["observed"]["verification_status"] == "SUPPORTED"

    # Legacy SQLite record without `run_outcome.verification_status` falls back cleanly
    legacy_failed_record = {
        "id": "run_legacy_fail",
        "status": "failed",
        "error": "worker crashed",
        "verified_claims": [],
        "rejected_claims": [],
        "reasoning_trace": [],
    }
    assert run_verification_status(legacy_failed_record) == "VERIFICATION_FAILED"

    # Pre-research waiting record returns None for verification_status
    waiting_record = {
        "id": "run_wait",
        "status": "completed",
        "reasoning_trace": [{"action": "waiting_for_document"}],
    }
    assert run_verification_status(waiting_record) is None


# ---------------------------------------------------------------------------
# 6. End-to-End LangGraph Execution (`pipeline` & `hub`) Across 5 States
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("supervisor_mode", ["pipeline", "hub"])
def test_end_to_end_graph_emits_canonical_verification_status(monkeypatch, supervisor_mode):
    import core.graph as graph_mod
    from core.graph import build_research_rag_graph

    u1 = _unit("u1", "Our Transformer achieves 28.4 BLEU on WMT14 En-De.")
    sp1 = _span("s1", "u1", u1["text"])

    monkeypatch.setattr(graph_mod.ScoutAgent, "run", lambda self, s: {"pdf_path": "paper.pdf", "pdf_paths": ["paper.pdf"]})

    def _base_runners(fc_fn, writer_fn=None):
        return {
            "retrieval": lambda s: {"retrieved_docs": [u1]},
            "reader": lambda s: {"source_units": [u1]},
            "summarizer": lambda s: {
                "answer": "Our Transformer achieves 28.4 BLEU on WMT14 En-De [1].",
                "claims": [{"id": "c1", "text": "Our Transformer achieves 28.4 BLEU on WMT14 En-De.", "evidence_ids": ["s1"]}],
                "evidence_spans": [sp1],
                "critic_action": "approve",
            },
            "fact_checker": fc_fn,
            "writer": writer_fn or CPUMinWriterAgent().run,
        }

    # Case A: Clean SUPPORTED end-to-end
    monkeypatch.setattr(
        graph_mod,
        "get_agent_runners",
        lambda mode: _base_runners(
            lambda s: review_claims(
                s,
                reviewer=lambda ps: [{"claim_id": ps[0]["claim_id"], "status": "SUPPORT", "quote": u1["text"], "rationale": "ok"}],
            )
        ),
    )
    g_sup = build_research_rag_graph("cpu_min", supervisor_mode=supervisor_mode)
    out_sup = g_sup.invoke({"query": "What BLEU score does Transformer achieve?", "pdf_paths": ["paper.pdf"], "max_reflection_loops": 0, "answer_language": "en"})
    assert out_sup["verification_status"] == VerificationStatus.SUPPORTED.value
    assert out_sup["confidence"] == "high"
    assert "[`SUPPORTED`]" in out_sup["final_report"]

    # Case B: Persistent CONTRADICTED -> escalated with CONTRADICTED status & banner
    monkeypatch.setattr(
        graph_mod,
        "get_agent_runners",
        lambda mode: _base_runners(
            lambda s: review_claims(
                s,
                reviewer=lambda ps: [{"claim_id": ps[0]["claim_id"], "status": "CONTRADICT", "quote": u1["text"], "rationale": "wrong number"}],
            )
        ),
    )
    g_contra = build_research_rag_graph("cpu_min", supervisor_mode=supervisor_mode)
    out_contra = g_contra.invoke({"query": "What BLEU score does Transformer achieve?", "pdf_paths": ["paper.pdf"], "max_reflection_loops": 0, "answer_language": "en"})
    assert out_contra["verification_status"] == VerificationStatus.CONTRADICTED.value
    assert out_contra["confidence"] == "low"
    assert "Contradicted" in out_contra["final_report"]

    # Case C: Writer / CitationAudit failure -> fail-closed VERIFICATION_FAILED
    def _exploding_writer(_state):
        raise RuntimeError("disk full during write")

    monkeypatch.setattr(
        graph_mod,
        "get_agent_runners",
        lambda mode: _base_runners(
            lambda s: review_claims(
                s,
                reviewer=lambda ps: [{"claim_id": ps[0]["claim_id"], "status": "SUPPORT", "quote": u1["text"], "rationale": "ok"}],
            ),
            writer_fn=_exploding_writer,
        ),
    )
    g_fail = build_research_rag_graph("cpu_min", supervisor_mode=supervisor_mode)
    out_fail = g_fail.invoke({"query": "What BLEU score does Transformer achieve?", "pdf_paths": ["paper.pdf"], "max_reflection_loops": 0, "answer_language": "en"})
    assert out_fail["verification_status"] == VerificationStatus.VERIFICATION_FAILED.value
    assert out_fail["confidence"] == "low"
    assert "Verification Failed" in out_fail["final_report"]

