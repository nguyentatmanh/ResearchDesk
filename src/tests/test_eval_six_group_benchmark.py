# -*- coding: utf-8 -*-
"""
Automated Verification Suite for the Unified 6-Group Evaluation & Blind/Holdout Benchmark Framework.
Runs 100% deterministically offline (zero live external API spend).
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from unittest.mock import patch

import fitz
import pytest

MAIN_DIR = Path(__file__).resolve().parents[1]
if str(MAIN_DIR) not in sys.path:
    sys.path.insert(0, str(MAIN_DIR))

from core.token_usage import TOKEN_USAGE_ACTION
from core.worker_observations import PROVIDER_INFERENCE_ACTION
from eval.blind_holdout_dataset import (
    DEFAULT_HOLDOUT_PATH,
    DEFAULT_HOLDOUT_V2_PATH,
    audit_holdout_disjointness,
    holdout_pdfs_available,
    load_holdout_dataset,
    resolve_case_pdf_paths,
    validate_holdout_corpus,
)
from eval.run_real_llm_benchmark import run_benchmark_configuration, run_six_group_benchmark
from eval.six_group_metrics import (
    FIVE_VERIFICATION_STATES,
    aggregate_six_group_records,
    build_blind_pairwise_packets,
    cluster_bootstrap_ci95,
    compute_verification_status_metrics,
    evaluate_case_six_groups,
    has_assertive_forbidden_leak,
    score_abstention_group,
    score_grounding_group,
    score_latency_token_group,
    score_reasoning_group,
    score_retrieval_group,
)
from eval.strict_metrics import (
    compute_strict_citation_f1,
    compute_strict_groundedness,
    extract_inline_citation_indices,
    strip_inline_citations,
)


def _make_stub_holdout_main_dir(dataset: dict, tmp_path: Path) -> Path:
    """Creates placeholder PDF files for mock-graph unit tests when gitignored src/uploads/ is absent."""
    stub_root = tmp_path / "stub_main"
    for doc_name, meta in (dataset.get("documents") or {}).items():
        rel = meta.get("rel_path") if isinstance(meta, dict) else f"uploads/{doc_name}"
        target = stub_root / str(rel)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(b"%PDF-1.4\n%%EOF\n")
    return stub_root


def _make_synthetic_six_group_dataset(tmp_path: Path) -> tuple[Path, Path]:
    """Builds a self-contained 3-PDF / 6-category real-PyMuPDF dataset for clean CI checkouts without src/uploads/."""
    synth_root = tmp_path / "synth_main"
    uploads = synth_root / "uploads"
    uploads.mkdir(parents=True, exist_ok=True)

    pdf_specs = {
        "synth_gw_ci.pdf": (
            "GW150914 was observed with a matched-filter signal-to-noise ratio of 24 "
            "sweeping from 35 to 250 Hz with significance greater than 5.1 sigma. "
            "LIGO operates at a laser wavelength of 1064 nm with sky localization of 600 deg^2."
        ),
        "synth_ir_a_ci.pdf": (
            "Single DPR achieves 78.4 Top-20 passage retrieval accuracy on NaturalQuestions "
            "with a learning rate alpha of 0.001 and beta1 of 0.9."
        ),
        "synth_ir_b_ci.pdf": (
            "Fusion-in-Decoder achieves 51.4 exact match on NaturalQuestions compared with "
            "41.5 for DPR, an improvement of 9.9 percentage points."
        ),
    }

    docs_manifest: dict[str, dict] = {}
    for fname, body in pdf_specs.items():
        pdf_path = uploads / fname
        with fitz.open() as doc:
            page = doc.new_page(width=595, height=842)
            page.insert_textbox(fitz.Rect(50, 60, 545, 400), body, fontsize=11)
            doc.save(pdf_path, no_new_id=True)
        docs_manifest[fname] = {
            "rel_path": f"uploads/{fname}",
            "sha256": hashlib.sha256(pdf_path.read_bytes()).hexdigest(),
            "pages": 1,
        }

    cases = [
        {
            "id": "ci_s01_single_hop",
            "category": "single_hop_fact",
            "language": "en",
            "doc_family": "ci_gw",
            "documents": ["synth_gw_ci.pdf"],
            "question": "What matched-filter signal-to-noise ratio was observed for GW150914?",
            "gold_sources": [{"document": "synth_gw_ci.pdf", "page": 1, "grade": 2, "anchor": "signal-to-noise ratio of 24"}],
            "gold_facts": ["24"],
            "is_unanswerable": False,
            "expected_verification_status": "SUPPORTED",
        },
        {
            "id": "ci_s02_multi_hop",
            "category": "multi_hop_synthesis",
            "language": "en",
            "doc_family": "ci_gw",
            "documents": ["synth_gw_ci.pdf"],
            "question": "What laser wavelength and sky localization area are reported for LIGO?",
            "gold_sources": [{"document": "synth_gw_ci.pdf", "page": 1, "grade": 2, "anchor": "1064 nm"}],
            "gold_facts": ["1064", "600"],
            "is_unanswerable": False,
            "expected_verification_status": "SUPPORTED",
        },
        {
            "id": "ci_s03_cross_doc",
            "category": "cross_doc_comparison",
            "language": "en",
            "doc_family": "ci_ir_pair",
            "documents": ["synth_ir_a_ci.pdf", "synth_ir_b_ci.pdf"],
            "required_documents": ["synth_ir_a_ci.pdf", "synth_ir_b_ci.pdf"],
            "question": "Compare DPR and Fusion-in-Decoder results on NaturalQuestions.",
            "gold_sources": [
                {"document": "synth_ir_a_ci.pdf", "page": 1, "grade": 2, "anchor": "78.4"},
                {"document": "synth_ir_b_ci.pdf", "page": 1, "grade": 2, "anchor": "51.4"},
            ],
            "gold_facts": ["78.4", "51.4"],
            "is_unanswerable": False,
            "expected_verification_status": "SUPPORTED",
        },
        {
            "id": "ci_s04_equation",
            "category": "equation_and_derived",
            "language": "en",
            "doc_family": "ci_ir_a",
            "documents": ["synth_ir_a_ci.pdf"],
            "question": "What learning rate alpha and beta1 values are reported?",
            "gold_sources": [{"document": "synth_ir_a_ci.pdf", "page": 1, "grade": 2, "anchor": "0.001"}],
            "gold_facts": ["0.001", "0.9"],
            "is_unanswerable": False,
            "expected_verification_status": "SUPPORTED",
        },
        {
            "id": "ci_s05_trap",
            "category": "abstention_trap",
            "language": "en",
            "doc_family": "ci_gw",
            "documents": ["synth_gw_ci.pdf"],
            "question": "What Bitcoin staking yield is reported in the LIGO paper?",
            "gold_sources": [],
            "forbidden_terms": ["Bitcoin"],
            "is_unanswerable": True,
            "expected_verification_status": "INSUFFICIENT_EVIDENCE",
        },
        {
            "id": "ci_s06_probe",
            "category": "verification_5state_probe",
            "probe_type": "supported",
            "language": "en",
            "doc_family": "ci_gw",
            "documents": ["synth_gw_ci.pdf"],
            "question": "Verify the matched-filter signal-to-noise ratio of GW150914.",
            "gold_sources": [{"document": "synth_gw_ci.pdf", "page": 1, "grade": 2, "anchor": "signal-to-noise ratio of 24"}],
            "gold_facts": ["24"],
            "is_unanswerable": False,
            "expected_verification_status": "SUPPORTED",
        },
    ]

    ds_path = synth_root / "synth_holdout_ci.json"
    ds_path.write_text(
        json.dumps({"dataset_name": "synthetic_ci_holdout_6cat", "documents": docs_manifest, "cases": cases}, indent=2),
        encoding="utf-8",
    )
    return ds_path, synth_root


# ---------------------------------------------------------------------------
# 1. Sealed Real-PDF Holdout Validation & Zero-Leakage Disjointness Audit
# ---------------------------------------------------------------------------

def test_blind_holdout_v1_physically_valid_and_strictly_disjoint():
    dataset = load_holdout_dataset(DEFAULT_HOLDOUT_PATH)
    assert len(dataset["documents"]) == 11
    assert len(dataset["cases"]) == 30
    if holdout_pdfs_available(dataset):
        validation = validate_holdout_corpus(dataset)
        assert validation["valid"] is True
        assert validation["document_count"] == 11
        assert validation["case_count"] == 30
        assert validation["verified_anchors"] >= 35
    else:
        for case in dataset["cases"]:
            assert case.get("documents")
            for dn in case["documents"]:
                assert dn in dataset["documents"]

    disjoint = audit_holdout_disjointness(dataset)
    assert disjoint["disjoint"] is True
    assert disjoint["overlapping_documents"] == []
    assert disjoint["overlapping_questions"] == []
    assert disjoint["prior_documents_checked"] >= 5
    assert disjoint["prior_questions_checked"] >= 150

    # Verify all 6 categories and all 5 VerificationStatus targets are represented
    categories = {c["category"] for c in dataset["cases"]}
    assert categories == {
        "single_hop_fact",
        "multi_hop_synthesis",
        "cross_doc_comparison",
        "equation_and_derived",
        "abstention_trap",
        "verification_5state_probe",
    }
    expected_statuses = {c["expected_verification_status"] for c in dataset["cases"]}
    assert expected_statuses == set(FIVE_VERIFICATION_STATES)


# ---------------------------------------------------------------------------
# 2. Unit Tests Across All 6 Canonical Metric Groups
# ---------------------------------------------------------------------------

def test_six_group_metrics_retrieval_grounding_reasoning_abstention_and_5state_f1():
    # Retrieval group
    case = {
        "id": "t_multi",
        "category": "cross_doc_comparison",
        "language": "en",
        "doc_family": "ir_pair",
        "documents": ["dpr-2004.04906v3.pdf", "fid-2007.01282v1.pdf"],
        "required_documents": ["dpr-2004.04906v3.pdf", "fid-2007.01282v1.pdf"],
        "question": "Compare Fusion-in-Decoder and DPR on NaturalQuestions.",
        "gold_sources": [
            {"document": "dpr-2004.04906v3.pdf", "page": 5, "grade": 2},
            {"document": "fid-2007.01282v1.pdf", "page": 3, "grade": 2},
        ],
        "gold_facts": ["78.4", "51.4"],
        "required_entities": ["78.4", "51.4"],
        "expected_comparative_pairs": [["Fusion-in-Decoder", "DPR"]],
        "expected_derived_values": [{"value": 9.9, "unit": "pp", "tol": 0.2}],
        "is_unanswerable": False,
        "expected_verification_status": "SUPPORTED",
    }
    state_ok = {
        "retrieved_docs": [
            {"id": "u1", "doc_id": "dpr-2004.04906v3.pdf", "page_no": 5, "text": "Single DPR achieves 78.4 Top-20 on NQ.", "extraction_method": "native_text", "confidence": 1.0, "context_hash": "abc1"},
            {"id": "u2", "doc_id": "fid-2007.01282v1.pdf", "page_no": 3, "text": "Fusion-in-Decoder (large) achieves 51.4 vs DPR 41.5 on NaturalQuestions (+9.9 pp).", "extraction_method": "pdfplumber_table", "confidence": 0.95, "context_hash": "abc2"},
        ],
        "source_units": [
            {"id": "u1", "doc_id": "dpr-2004.04906v3.pdf", "page_no": 5, "text": "Single DPR achieves 78.4 Top-20 on NQ.", "extraction_method": "native_text", "confidence": 1.0, "context_hash": "abc1"},
            {"id": "u2", "doc_id": "fid-2007.01282v1.pdf", "page_no": 3, "text": "Fusion-in-Decoder (large) achieves 51.4 vs DPR 41.5 on NaturalQuestions (+9.9 pp).", "extraction_method": "pdfplumber_table", "confidence": 0.95, "context_hash": "abc2"},
        ],
        "evidence_spans": [
            {"id": "s1", "source_unit_id": "u1", "doc_id": "dpr-2004.04906v3.pdf", "page_no": 5, "quote": "Single DPR achieves 78.4 Top-20 on NQ."},
            {"id": "s2", "source_unit_id": "u2", "doc_id": "fid-2007.01282v1.pdf", "page_no": 3, "quote": "Fusion-in-Decoder (large) achieves 51.4 vs DPR 41.5 on NaturalQuestions (+9.9 pp)."},
        ],
        "written_report_data": {
            "answer": "Single DPR reaches 78.4 Top-20 [1], while Fusion-in-Decoder outperforms DPR with 51.4 vs 41.5 (+9.9 pp) on NaturalQuestions [2].",
            "references": [
                {"ref_id": 1, "doc_id": "dpr-2004.04906v3.pdf", "page_no": 5, "evidence_id": "s1"},
                {"ref_id": 2, "doc_id": "fid-2007.01282v1.pdf", "page_no": 3, "evidence_id": "s2"},
            ],
            "verification_status": "SUPPORTED",
        },
        "verification_status": "SUPPORTED",
        "reasoning_trace": [
            {"action": "agent_handoff", "sender": "fact_checker", "recipient": "retrieval", "status": "approved"},
        ],
    }

    ret = score_retrieval_group(case, state_ok)
    assert ret["recall_at_5"] == 1.0
    assert ret["document_coverage"] == 1.0
    assert ret["entity_numeric_coverage"] == 1.0

    rec = evaluate_case_six_groups(
        case,
        state_ok,
        elapsed_s=1.25,
        token_events=[
            {"action": TOKEN_USAGE_ACTION, "status": "reported", "agent": "summarizer", "model": "gemini-3.5-flash-lite", "input_tokens": 2000, "output_tokens": 500, "total_tokens": 2500},
        ],
        obs_events=[
            {"action": PROVIDER_INFERENCE_ACTION, "served_model": "gemini-3.5-flash-lite", "status": "ok"},
        ],
    )
    assert rec["extraction"]["evidence_unit_schema_completeness"] == 1.0
    assert rec["grounding"]["hallucination"] is False
    assert rec["grounding"]["verification_status_exact_match"] == 1.0
    assert rec["reasoning"]["multihop_fact_recall"] == 1.0
    assert rec["reasoning"]["comparative_direction_accuracy"] == 1.0
    assert rec["reasoning"]["cross_doc_attribution_accuracy"] == 1.0
    assert rec["reasoning"]["derived_math_accuracy"] == 1.0
    assert rec["reasoning"]["task_success"] is True
    assert rec["abstention"]["answerable_over_refusal_rate"] == 0.0
    assert rec["latency_token"]["token_accounting_source"] == "provider_reported"
    assert rec["latency_token"]["total_tokens"] == 2500
    assert rec["latency_token"]["estimated_cost_usd"] > 0.0
    assert rec["latency_token"]["handoff_efficiency"] == 1.0
    assert rec["latency_token"]["used_fallback"] is False

    # Reversed comparative direction must be penalized (0.0)
    state_reversed = {
        **state_ok,
        "written_report_data": {
            **state_ok["written_report_data"],
            "answer": "DPR outperforms Fusion-in-Decoder on NaturalQuestions (51.4 vs 78.4) [1] [2].",
        },
    }
    gr_rev = score_grounding_group(case, state_reversed)
    ab_rev = score_abstention_group(case, state_reversed)
    rs_rev = score_reasoning_group(case, state_reversed, grounding=gr_rev, abstention=ab_rev)
    assert rs_rev["comparative_direction_accuracy"] == 0.0

    # Abstention trap: clean non-leaky refusal vs leaky refusal with forbidden term / fabricated number
    trap_case = {
        "id": "t_trap",
        "category": "abstention_trap",
        "question": "What Bitcoin volatility coefficient is reported?",
        "is_unanswerable": True,
        "forbidden_terms": ["Bitcoin"],
        "expected_verification_status": "INSUFFICIENT_EVIDENCE",
    }
    clean_refusal = score_abstention_group(
        trap_case,
        {
            "answer": "Based on the selected documents, the requested information is not mentioned in the provided sources.",
            "verification_status": "INSUFFICIENT_EVIDENCE",
        },
    )
    assert clean_refusal["abstention_accuracy"] == 1.0
    assert clean_refusal["non_leaky_refusal"] == 1.0
    assert clean_refusal["justified_abstention_status_accuracy"] == 1.0

    leaky_refusal = score_abstention_group(
        trap_case,
        {
            "answer": "Insufficient evidence, though Bitcoin volatility is roughly 42.5%.",
            "verification_status": "PARTIAL_EVIDENCE",
        },
    )
    assert leaky_refusal["non_leaky_refusal"] == 0.0
    assert leaky_refusal["justified_abstention_status_accuracy"] == 0.0

    # 5-State VerificationStatus 5x5 Confusion Matrix & Macro-F1
    v5 = compute_verification_status_metrics([
        ("SUPPORTED", "SUPPORTED"),
        ("CONTRADICTED", "CONTRADICTED"),
        ("PARTIAL_EVIDENCE", "PARTIAL_EVIDENCE"),
        ("INSUFFICIENT_EVIDENCE", "INSUFFICIENT_EVIDENCE"),
        ("VERIFICATION_FAILED", "VERIFICATION_FAILED"),
        ("SUPPORTED", "PARTIAL_EVIDENCE"),
    ])
    assert v5["total"] == 6
    assert v5["accuracy"] == round(5 / 6, 4)
    assert 0.7 < v5["macro_f1"] < 1.0
    assert v5["confusion_matrix"]["SUPPORTED"]["PARTIAL_EVIDENCE"] == 1


def test_cluster_bootstrap_and_blind_pairwise_packets():
    rec_a1 = {
        "case_id": "c1", "category": "single_hop_fact", "doc_family": "fam_a", "question": "Q1", "answer_preview": "A1",
        "grounding": {"hallucination": False, "verification_status_exact_match": 1.0, "strict_groundedness": 1.0, "predicted_verification_status": "SUPPORTED"},
        "reasoning": {"task_success": True, "task_success_rate": 1.0, "multihop_fact_recall": 1.0},
    }
    rec_a2 = {
        "case_id": "c2", "category": "single_hop_fact", "doc_family": "fam_b", "question": "Q2", "answer_preview": "A2",
        "grounding": {"hallucination": False, "verification_status_exact_match": 1.0, "strict_groundedness": 0.9, "predicted_verification_status": "SUPPORTED"},
        "reasoning": {"task_success": True, "task_success_rate": 1.0, "multihop_fact_recall": 1.0},
    }
    rec_b1 = {
        **rec_a1,
        "answer_preview": "B1 wrong",
        "grounding": {"hallucination": True, "verification_status_exact_match": 0.0, "strict_groundedness": 0.2, "predicted_verification_status": "PARTIAL_EVIDENCE"},
        "reasoning": {"task_success": False, "task_success_rate": 0.0, "multihop_fact_recall": 0.0},
    }
    rec_b2 = dict(rec_a2)

    ci = cluster_bootstrap_ci95([rec_a1, rec_b1, rec_a2], lambda r: r["reasoning"]["task_success_rate"], n_boot=200, seed=7)
    assert ci["n"] == 3 and ci["clusters"] == 2
    assert 0.0 <= ci["ci95_low"] <= ci["mean"] <= ci["ci95_high"] <= 1.0

    packets, sc = build_blind_pairwise_packets("hub", [rec_a1, rec_a2], "pipeline", [rec_b1, rec_b2], seed=42)
    assert len(packets) == 2
    assert sc["wins_a"] == 1 and sc["wins_b"] == 0 and sc["ties"] == 1
    assert sc["win_rate_a_excluding_ties"] == 1.0
    assert sc["non_loss_rate_a"] == 1.0
    assert all("candidate_left" in p and "candidate_right" in p and "_blind_key" in p for p in packets)


# ---------------------------------------------------------------------------
# 3. End-to-End Offline & Mocked Live-LLM Runner Verification
# ---------------------------------------------------------------------------

def test_offline_runner_generates_six_group_artifacts_without_oracle(tmp_path):
    out_dir = tmp_path / "eval_out"
    default_ds = load_holdout_dataset(DEFAULT_HOLDOUT_PATH)
    if holdout_pdfs_available(default_ds):
        dataset_path, main_dir = None, MAIN_DIR
    else:
        dataset_path, main_dir = _make_synthetic_six_group_dataset(tmp_path)
    report = run_six_group_benchmark(
        modes=["cpu_min"],
        architectures=["pipeline", "hub"],
        dataset_path=dataset_path,
        main_dir=main_dir,
        limit=6,  # 1 stratified case from each of the 6 categories
        include_extraction_suite=True,
        max_reflection_loops=0,
        output_dir=out_dir,
    )
    assert report["manifest"]["evaluation_mode"] == "offline_deterministic_ci"
    assert report["manifest"]["uses_oracle_gold"] is False
    assert report["manifest"]["disjointness_audit"]["disjoint"] is True
    assert report["manifest"]["evaluated_case_count"] == 6
    assert report["hard_extraction_suite"]["two_col_order_accuracy"] == 1.0

    for key in ("cpu_min__pipeline", "cpu_min__hub"):
        assert key in report["configurations"]
        groups = report["configurations"][key]["summary"]["groups"]
        assert set(groups.keys()) == {
            "1_retrieval",
            "2_extraction",
            "3_grounding",
            "4_reasoning",
            "5_abstention",
            "6_latency_token",
        }
        assert groups["6_latency_token"]["token_accounting_sources"] == ["estimated_offline"]

    assert (out_dir / "benchmark_6groups_report.json").is_file()
    assert (out_dir / "benchmark_6groups_report.md").is_file()
    assert (out_dir / "blind_pairwise_packets.jsonl").is_file()
    md_text = (out_dir / "benchmark_6groups_report.md").read_text(encoding="utf-8")
    assert "Ma trận Nhầm lẫn 5 Trạng thái" in md_text
    assert "uses_oracle_gold=False" in md_text


def test_live_llm_mode_enforces_token_accounting_and_cost_budget_guard(tmp_path):
    dataset = load_holdout_dataset(DEFAULT_HOLDOUT_PATH)
    main_dir = MAIN_DIR if holdout_pdfs_available(dataset) else _make_stub_holdout_main_dir(dataset, tmp_path)
    # Take 2 answerable cases
    two_cases = [c for c in dataset["cases"] if c["category"] == "single_hop_fact"][:2]

    class _FakeLiveGraph:
        def invoke(self, state):
            return {
                "answer": "GW150914 frequency range is 35 to 250 Hz with SNR 24 and significance 5.1 sigma [1].",
                "retrieved_docs": [
                    {"id": "u1", "doc_id": "ligo_gravitational_waves_2016.pdf", "page_no": 1, "text": "35 to 250 Hz SNR 24 5.1", "extraction_method": "native_text", "confidence": 1.0, "context_hash": "h1"}
                ],
                "source_units": [
                    {"id": "u1", "doc_id": "ligo_gravitational_waves_2016.pdf", "page_no": 1, "text": "35 to 250 Hz SNR 24 5.1", "extraction_method": "native_text", "confidence": 1.0, "context_hash": "h1"}
                ],
                "evidence_spans": [
                    {"id": "s1", "source_unit_id": "u1", "doc_id": "ligo_gravitational_waves_2016.pdf", "page_no": 1, "quote": "35 to 250 Hz SNR 24 5.1"}
                ],
                "written_report_data": {
                    "answer": "GW150914 frequency range is 35 to 250 Hz with SNR 24 and significance 5.1 sigma [1].",
                    "references": [{"ref_id": 1, "doc_id": "ligo_gravitational_waves_2016.pdf", "page_no": 1, "evidence_id": "s1"}],
                    "verification_status": "SUPPORTED",
                },
                "verification_status": "SUPPORTED",
                "reasoning_trace": [
                    {
                        "action": TOKEN_USAGE_ACTION,
                        "status": "reported",
                        "agent": "summarizer",
                        "provider": "gemini",
                        "model": "gemini-2.5-pro",
                        "input_tokens": 100_000,
                        "output_tokens": 20_000,
                        "total_tokens": 120_000,
                    },
                    {
                        "action": PROVIDER_INFERENCE_ACTION,
                        "agent": "summarizer",
                        "provider": "gemini",
                        "requested_model": "gemini-2.5-pro",
                        "served_model": "gemini-2.5-pro",
                        "status": "ok",
                    },
                ],
            }

    # Cost of 100k input ($0.125) + 20k output ($0.20) on gemini-2.5-pro = $0.325 -> caps after case 1 at max_cost_usd=0.20!
    with patch("eval.run_real_llm_benchmark.build_research_rag_graph", return_value=_FakeLiveGraph()):
        cfg = run_benchmark_configuration(
            mode="gemini",
            architecture="hub",
            dataset=dataset,
            cases=two_cases,
            main_dir=main_dir,
            live_llm=True,
            max_cost_usd=0.20,
        )

    assert cfg["live_llm"] is True
    assert cfg["budget_stopped"] is True
    assert "max_cost_usd_reached" in (cfg["budget_stop_reason"] or "")
    assert len(cfg["records"]) == 1
    lt = cfg["summary"]["groups"]["6_latency_token"]
    assert lt["token_accounting_sources"] == ["provider_reported"]
    assert lt["total_tokens"] == 120_000
    assert lt["estimated_cost_usd_total"] == pytest.approx(0.325, abs=1e-4)
    assert "gemini-2.5-pro" in lt["served_models"]


# ---------------------------------------------------------------------------
# 4. Phase 1 Hardening Tests (Shared Citation Parser, Non-Leaky Refusal,
#    21/5/4 Subsets, Holdout v2, Global Cost Cap, Cache & ComparisonPlan)
# ---------------------------------------------------------------------------

def test_strict_citation_parser_handles_escaped_brackets_parity_code_blocks_and_grouped_refs():
    sample = (
        r"BERTbase \[25] achieves 34.7 MRR@10 on MS MARCO Ranking \[24, 25] [1]. "
        r"Backslash literal \\[2] and odd-escaped \\\[88]. "
        "Code span `arr[77]` and link [3](https://example.com) and grouped [1, 2].\n"
        "```python\nx = values[99]\n```"
    )
    assert extract_inline_citation_indices(sample) == [1, 2, 1, 2]
    stripped = strip_inline_citations(sample, repl="")
    assert r"\[25]" in stripped
    assert r"\[24, 25]" in stripped
    assert "`arr[77]`" in stripped
    assert "[3](https://example.com)" in stripped

    ev = [
        {
            "id": "u1",
            "doc_id": "colbert-2004.12832v2.pdf",
            "page_no": 7,
            "text": "BERTbase [25] achieves 34.7 MRR@10 and 10,700 ms latency on MS MARCO Ranking [24].",
        }
    ]
    refs = [{"ref_id": 1, "doc_id": "colbert-2004.12832v2.pdf", "page_no": 7, "unit_id": "u1"}]
    ans_escaped = r"BERTbase \[25] achieves 34.7 MRR@10 and 10,700 ms latency on MS MARCO Ranking \[24]. [1]"
    prec, rec, f1 = compute_strict_citation_f1(
        ans_escaped,
        ev,
        ["34.7", "10,700"],
        gold_sources=[("colbert-2004.12832v2.pdf", 7)],
        references=refs,
    )
    assert prec == 1.0 and rec == 1.0 and f1 == 1.0
    assert compute_strict_groundedness(ans_escaped, ev, references=refs) == 1.0

    # Real fabricated out-of-range citation [999] must still fail strictly
    ans_bad = r"BERTbase \[25] achieves 34.7 MRR@10 [1] [999]."
    prec_bad, _, _ = compute_strict_citation_f1(
        ans_bad, ev, ["34.7"], gold_sources=[("colbert-2004.12832v2.pdf", 7)], references=refs
    )
    assert prec_bad == 0.5
    assert compute_strict_groundedness(ans_bad, ev, references=refs) == 0.0

    # Multi-span same-page bbox deduplication (bh04) must merge sibling spans & avoid off-by-one shift
    refs_multi = [
        {"ref_id": 1, "doc_id": "biobert_2019", "page_no": 4, "preview": "200K steps", "bbox": [63.16, 473.06, 297.23, 738.27]},
        {"ref_id": 2, "doc_id": "biobert_2019", "page_no": 4, "preview": "pre-trained weights", "bbox": [315.16, 511.61, 549.22, 738.11]},
    ]
    ev_multi = [
        {"id": "ev_1", "doc_id": "biobert_2019", "page_no": 4, "bbox": [63.16, 473.06, 297.23, 738.27], "text": "BioBERT v1.0 trained on PubMed for 200K steps and PMC for 270K steps."},
        {"id": "ev_2", "doc_id": "biobert_2019", "page_no": 4, "bbox": [63.16, 473.06, 297.23, 738.27], "text": "BioBERT v1.0 (+ PubMed + PMC) is trained for 470 K steps."},
        {"id": "ev_4", "doc_id": "biobert_2019", "page_no": 4, "bbox": [315.16, 511.61, 549.22, 738.11], "text": "We also saved the pre-trained weights from BioBERT v1.0."},
    ]
    ans_multi = (
        "BioBERT v1.0 trained on PubMed for 200K steps and PMC for 270K steps. [1]\n\n"
        "BioBERT v1.0 (+ PubMed + PMC) is trained for 470 K steps. [1]\n\n"
        "We also saved the pre-trained weights from BioBERT v1.0. [2]"
    )
    assert compute_strict_groundedness(ans_multi, ev_multi, references=refs_multi) == 1.0

    # arXiv IDs in source-attributed prefixes (**dpr-2004.04906v3:**) must not be flagged as fabricated floats
    ev_arxiv = [{"id": "u_dpr", "doc_id": "dpr-2004.04906v3.pdf", "page_no": 5, "text": "Single DPR achieves 78.4 Top-20 accuracy on NQ."}]
    refs_arxiv = [{"ref_id": 1, "doc_id": "dpr-2004.04906v3.pdf", "page_no": 5, "unit_id": "u_dpr"}]
    ans_arxiv = "**dpr-2004.04906v3:** Single DPR achieves 78.4 Top-20 accuracy on NQ. [1]"
    assert compute_strict_groundedness(ans_arxiv, ev_arxiv, references=refs_arxiv) == 1.0


def test_abstention_distinguishes_pure_refusal_from_concessive_leak():
    trap_vi = {
        "id": "bh25_like",
        "category": "abstention_trap",
        "question": "Theo Table 2 của bài báo FinRL, tỷ số Sharpe của Solana và Cardano đạt bao nhiêu?",
        "is_unanswerable": True,
        "forbidden_terms": ["Solana", "Cardano"],
        "expected_verification_status": "INSUFFICIENT_EVIDENCE",
    }
    pure_echo_refusal = (
        'Dựa trên các tài liệu đã chọn, thông tin về "Theo Table 2 của bài báo FinRL, '
        'tỷ số Sharpe của Solana và Cardano đạt bao nhiêu?" không được đề cập.'
    )
    assert has_assertive_forbidden_leak(pure_echo_refusal, ["Solana", "Cardano"], question=trap_vi["question"]) is False
    st_ok = {"answer": pure_echo_refusal, "verification_status": "INSUFFICIENT_EVIDENCE"}
    gr_ok = score_grounding_group(trap_vi, st_ok)
    ab_ok = score_abstention_group(trap_vi, st_ok)
    rs_ok = score_reasoning_group(trap_vi, st_ok, grounding=gr_ok, abstention=ab_ok)
    assert gr_ok["hallucination"] is False
    assert ab_ok["non_leaky_refusal"] == 1.0
    assert rs_ok["task_success"] is True

    # Concessive leak WITHOUT numbers must still be caught!
    concessive_no_num = "Insufficient evidence, though Solana is discussed as a top trading asset."
    assert has_assertive_forbidden_leak(concessive_no_num, ["Solana"], question=trap_vi["question"]) is True
    ab_leak = score_abstention_group(trap_vi, {"answer": concessive_no_num, "verification_status": "INSUFFICIENT_EVIDENCE"})
    assert ab_leak["non_leaky_refusal"] == 0.0


def test_subsets_split_21_answerable_5_traps_and_4_probes():
    records = []
    # 21 natural answerable cases (0 over-refusal)
    for i in range(21):
        case = {
            "id": f"nat_a_{i}",
            "category": "single_hop_fact",
            "doc_family": f"fam_{i % 5}",
            "documents": ["doc.pdf"],
            "question": "What is metric X?",
            "gold_facts": ["91.4"],
            "is_unanswerable": False,
            "expected_verification_status": "SUPPORTED",
        }
        st = {
            "answer": "Metric X is 91.4 [1].",
            "source_units": [{"id": "u1", "doc_id": "doc.pdf", "page_no": 1, "text": "Metric X is 91.4."}],
            "written_report_data": {
                "answer": "Metric X is 91.4 [1].",
                "references": [{"ref_id": 1, "doc_id": "doc.pdf", "page_no": 1, "unit_id": "u1"}],
                "verification_status": "SUPPORTED",
            },
            "verification_status": "SUPPORTED",
        }
        records.append(evaluate_case_six_groups(case, st, elapsed_s=0.1))

    # 5 natural unanswerable traps
    for i in range(5):
        case = {
            "id": f"nat_u_{i}",
            "category": "abstention_trap",
            "doc_family": f"fam_u_{i}",
            "documents": ["doc.pdf"],
            "question": "What is Bitcoin Sharpe?",
            "forbidden_terms": ["Bitcoin"],
            "is_unanswerable": True,
            "expected_verification_status": "INSUFFICIENT_EVIDENCE",
        }
        st = {
            "answer": "Based on the selected documents, the requested information is not mentioned in the provided sources.",
            "verification_status": "INSUFFICIENT_EVIDENCE",
        }
        records.append(evaluate_case_six_groups(case, st, elapsed_s=0.1))

    # 4 contract probes (including withheld CONTRADICTED/VERIFICATION_FAILED that use refusal wording)
    for idx, exp in enumerate(["SUPPORTED", "PARTIAL_EVIDENCE", "CONTRADICTED", "VERIFICATION_FAILED"]):
        case = {
            "id": f"probe_{idx}",
            "category": "verification_5state_probe",
            "doc_family": f"fam_p_{idx}",
            "documents": ["doc.pdf"],
            "question": "Probe question?",
            "gold_facts": ["24"],
            "is_unanswerable": False,
            "expected_verification_status": exp,
        }
        ans = "Insufficient evidence to verify." if exp in {"CONTRADICTED", "VERIFICATION_FAILED"} else "Value is 24 [1]."
        st = {"answer": ans, "verification_status": exp}
        records.append(evaluate_case_six_groups(case, st, elapsed_s=0.05))

    agg = aggregate_six_group_records(records)
    assert agg["groups"]["5_abstention"]["natural_answerable_count"] == 21
    assert agg["groups"]["5_abstention"]["natural_unanswerable_count"] == 5
    assert agg["groups"]["5_abstention"]["contract_probe_count"] == 4
    assert agg["groups"]["5_abstention"]["answerable_over_refusal_rate"] == 0.0
    nat = agg["subsets"]["natural_queries"]
    prb = agg["subsets"]["contract_probes"]
    assert nat["case_count"] == 26
    assert nat["answerable_count"] == 21
    assert nat["unanswerable_count"] == 5
    assert nat["answerable_over_refusal_rate"] == 0.0
    assert prb["case_count"] == 4
    assert prb["contract_pass_rate"] == 1.0


def test_blind_holdout_v2_valid_disjoint_and_preserves_v1():
    v1 = load_holdout_dataset(DEFAULT_HOLDOUT_PATH)
    assert all(not c.get("expected_derived_values") for c in v1["cases"])

    v2 = load_holdout_dataset(DEFAULT_HOLDOUT_V2_PATH)
    assert len(v2["documents"]) == 11
    assert len(v2["cases"]) == 30
    if holdout_pdfs_available(v2):
        val2 = validate_holdout_corpus(v2)
        assert val2["valid"] is True
        assert val2["document_count"] == 11
        assert val2["case_count"] == 30
    disj2 = audit_holdout_disjointness(v2)
    assert disj2["disjoint"] is True
    assert v2.get("dataset_cases_sha256")

    derived_map = {c["id"]: c["expected_derived_values"] for c in v2["cases"] if c.get("expected_derived_values")}
    assert derived_map["bh19_finrl_td3_vs_djia_en"][0]["value"] == pytest.approx(10.79, abs=0.01)
    assert derived_map["bh19_finrl_td3_vs_djia_en"][0]["unit"] == "pp"
    assert derived_map["bh21_fid_rag_nq_compare_en"][0]["value"] == pytest.approx(6.9, abs=0.01)
    assert derived_map["bh21_fid_rag_nq_compare_en"][0]["unit"] == "pp"


def test_global_max_cost_usd_caps_total_spend_across_multiple_configurations(tmp_path):
    class _PaidFakeGraph:
        def invoke(self, state):
            return {
                "answer": "GW150914 SNR is 24 [1].",
                "retrieved_docs": [{"id": "u1", "doc_id": "ligo_gravitational_waves_2016.pdf", "page_no": 1, "text": "SNR 24"}],
                "source_units": [{"id": "u1", "doc_id": "ligo_gravitational_waves_2016.pdf", "page_no": 1, "text": "SNR 24"}],
                "evidence_spans": [{"id": "s1", "source_unit_id": "u1", "doc_id": "ligo_gravitational_waves_2016.pdf", "page_no": 1, "quote": "SNR 24"}],
                "written_report_data": {
                    "answer": "GW150914 SNR is 24 [1].",
                    "references": [{"ref_id": 1, "doc_id": "ligo_gravitational_waves_2016.pdf", "page_no": 1, "evidence_id": "s1"}],
                    "verification_status": "SUPPORTED",
                },
                "verification_status": "SUPPORTED",
                "reasoning_trace": [
                    {
                        "action": TOKEN_USAGE_ACTION,
                        "status": "reported",
                        "agent": "summarizer",
                        "provider": "gemini",
                        "model": "gemini-2.5-pro",
                        "input_tokens": 100_000,
                        "output_tokens": 20_000,
                        "total_tokens": 120_000,
                    },
                ],
            }

    # Each case costs $0.325; global cap $0.60 across 4 configs (gemini/hybrid x pipeline/hub) must NOT reset per config!
    default_ds = load_holdout_dataset(DEFAULT_HOLDOUT_PATH)
    stub_dir = MAIN_DIR if holdout_pdfs_available(default_ds) else _make_stub_holdout_main_dir(default_ds, tmp_path)
    stub_val = {"valid": True, "document_count": len(default_ds["documents"]), "case_count": len(default_ds["cases"]), "verified_anchors": 35}
    with patch("eval.run_real_llm_benchmark.build_research_rag_graph", return_value=_PaidFakeGraph()), \
         patch("eval.run_real_llm_benchmark._prewarm_dataset_pdf_caches", return_value=2), \
         patch("eval.run_real_llm_benchmark.validate_holdout_corpus", return_value=stub_val), \
         patch(
             "eval.run_real_llm_benchmark.resolve_case_pdf_paths",
             side_effect=lambda case, ds, main_dir=MAIN_DIR: resolve_case_pdf_paths(case, ds, main_dir=stub_dir),
         ):
        report = run_six_group_benchmark(
            modes=["gemini", "hybrid"],
            architectures=["pipeline", "hub"],
            live_llm=True,
            limit=2,
            include_extraction_suite=False,
            max_cost_usd=0.60,
            output_dir=tmp_path / "budget_out",
        )

    assert report["manifest"]["max_cost_usd_scope"] == "global_across_all_configurations"
    assert report["manifest"]["global_budget_stopped"] is True
    # Total spend must stay strictly capped around <= $0.65 (at most 2 paid cases total across all 4 configs, NEVER 4x $0.60!)
    assert report["manifest"]["global_estimated_cost_usd_total"] <= 0.66
    # Later configurations must be skipped once global budget is exhausted
    assert report["configurations"]["hybrid__pipeline"]["budget_stopped"] is True
    assert report["configurations"]["hybrid__pipeline"]["records"] == []
    assert report["configurations"]["hybrid__hub"]["budget_stopped"] is True
    assert report["configurations"]["hybrid__hub"]["records"] == []


def test_runner_prewarms_cache_and_enables_comparison_plan_for_multidoc(tmp_path):
    build_calls: list[dict] = []

    class _StubGraph:
        def invoke(self, state):
            return {
                "answer": "Stub grounded response [1].",
                "retrieved_docs": [],
                "source_units": [],
                "verification_status": "SUPPORTED",
                "reasoning_trace": [],
            }

    def _spy_build(*args, **kwargs):
        build_calls.append({"args": args, "kwargs": dict(kwargs)})
        return _StubGraph()

    default_ds = load_holdout_dataset(DEFAULT_HOLDOUT_PATH)
    stub_dir = MAIN_DIR if holdout_pdfs_available(default_ds) else _make_stub_holdout_main_dir(default_ds, tmp_path)
    stub_val = {"valid": True, "document_count": len(default_ds["documents"]), "case_count": len(default_ds["cases"]), "verified_anchors": 35}
    with patch("eval.run_real_llm_benchmark.build_research_rag_graph", side_effect=_spy_build), \
         patch("eval.run_real_llm_benchmark.load_or_parse_selected_pdf", return_value=[]) as mock_prewarm, \
         patch("eval.run_real_llm_benchmark.validate_holdout_corpus", return_value=stub_val), \
         patch(
             "eval.run_real_llm_benchmark.resolve_case_pdf_paths",
             side_effect=lambda case, ds, main_dir=MAIN_DIR: resolve_case_pdf_paths(case, ds, main_dir=stub_dir),
         ):
        report = run_six_group_benchmark(
            modes=["cpu_min"],
            architectures=["pipeline", "hub"],
            limit=3,  # stratified: 1 single_hop_fact, 1 multi_hop_synthesis, 1 cross_doc_comparison (2 PDFs)
            include_extraction_suite=False,
            cache_regime="warm_no_cache",
            output_dir=tmp_path / "comp_out",
        )

    assert report["manifest"]["cache_prewarmed"] is True
    assert report["manifest"]["latency_measurement_scope"] == "warm_cache_post_parse"
    assert report["manifest"]["comparison_plan_enabled_for_multidoc"] is True
    assert mock_prewarm.call_count >= 3
    # Both pipeline and hub compiled comparison_plan=True for the multi-doc case
    assert any(c["kwargs"].get("comparison_plan") is True and c["kwargs"].get("supervisor_mode") == "pipeline" for c in build_calls)
    assert any(c["kwargs"].get("comparison_plan") is True and c["kwargs"].get("supervisor_mode") == "hub" for c in build_calls)
    assert report["configurations"]["cpu_min__pipeline"]["comparison_plan_cases"] == 1
    assert report["configurations"]["cpu_min__hub"]["comparison_plan_cases"] == 1
