"""End-to-end & unit regression tests for P0 Answerability / Slot-Attribute Relevance Gate."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import fitz  # PyMuPDF
import pytest

MAIN_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if MAIN_DIR not in sys.path:
    sys.path.insert(0, MAIN_DIR)

from core.answerability import assess_answerability, build_missing_attribute_gap, extract_query_slots
from core.graph import build_research_rag_graph
from core.tools import clear_pdf_cache
from core.verifier import review_claims


def _make_pdf(path: Path, pages: list[str]) -> str:
    doc = fitz.open()
    for text in pages:
        page = doc.new_page()
        page.insert_text((72, 72), text, fontsize=11)
    doc.save(str(path))
    doc.close()
    clear_pdf_cache()
    return str(path)


def test_same_pdf_accuracy_vs_euro_price_hub_zero_and_one_retry(tmp_path: Path):
    pdf = _make_pdf(
        tmp_path / "model_eval.pdf",
        [
            "Experimental Results.\n"
            "Our ResNet-50 model achieves an accuracy of 84.6% on the benchmark dataset.\n"
            "All runs were conducted under identical evaluation splits."
        ],
    )
    graph = build_research_rag_graph("cpu_min", supervisor_mode="hub", auto_scout=False)

    # 1. Asking accuracy MUST succeed with 84.6% and SUPPORTED + page 1 citation
    out_acc = graph.invoke({
        "query": "Độ chính xác của mô hình ResNet-50 là bao nhiêu?",
        "pdf_path": pdf,
        "pdf_paths": [pdf],
        "max_reflection_loops": 0,
    })
    assert "84.6%" in (out_acc.get("final_report") or "")
    assert out_acc.get("verification_status") == "SUPPORTED"
    assert any(sp.get("page_no") == 1 for sp in (out_acc.get("evidence_spans") or []))

    # 2. Asking purchase price in EUR with retry=0 MUST refuse & NEVER be SUPPORTED
    out_eur_0 = graph.invoke({
        "query": "Giá mua mô hình ResNet-50 bằng euro là bao nhiêu?",
        "pdf_path": pdf,
        "pdf_paths": [pdf],
        "max_reflection_loops": 0,
    })
    assert out_eur_0.get("verification_status") != "SUPPORTED"
    assert not (out_eur_0.get("verified_claims") or [])
    report_0 = (out_eur_0.get("final_report") or "").lower()
    assert "giá" in report_0 or "eur" in report_0 or "không" in report_0

    # 3. Same EUR query with retry=1 MUST still refuse & NEVER mark 84.6% SUPPORTED
    out_eur_1 = graph.invoke({
        "query": "Giá mua bằng euro là bao nhiêu?",
        "pdf_path": pdf,
        "pdf_paths": [pdf],
        "max_reflection_loops": 1,
    })
    assert out_eur_1.get("verification_status") != "SUPPORTED"
    assert not (out_eur_1.get("verified_claims") or [])
    assert out_eur_1.get("answer_status") in {"NOT_FOUND_IN_DOCUMENT", "INSUFFICIENT_EVIDENCE"}


def test_confusable_attribute_pairs_blocked_independently():
    # Pair 1: Revenue vs Profit
    rev_units = [{"id": "u1", "doc_id": "fin", "page_no": 1, "text": "Acme Corp reported annual revenue of $120 million in 2025."}]
    rev_claim = [{"id": "c1", "text": "Acme Corp reported annual revenue of $120 million in 2025.", "evidence_ids": ["u1"]}]

    res_rev_ok = review_claims({
        "query": "Doanh thu năm 2025 của Acme Corp là bao nhiêu?",
        "answer": rev_claim[0]["text"],
        "claims": rev_claim,
        "source_units": rev_units,
    })
    assert res_rev_ok["fact_check_label"] == "support"
    assert len(res_rev_ok["verified_claims"]) == 1

    res_profit_blocked = review_claims({
        "query": "Lợi nhuận năm 2025 của Acme Corp là bao nhiêu?",
        "answer": rev_claim[0]["text"],
        "claims": rev_claim,
        "source_units": rev_units,
    })
    assert res_profit_blocked["fact_check_label"] != "support"
    assert res_profit_blocked["verified_claims"] == []
    assert any(g.get("gap_type") == "missing_attribute" and "profit" in (g.get("missing_attributes") or []) for g in res_profit_blocked["evidence_gaps"])

    # Pair 2: Accuracy vs Sensitivity
    acc_units = [{"id": "u2", "doc_id": "med", "page_no": 1, "text": "The classifier achieves an accuracy of 91.2% on the test cohort."}]
    acc_claim = [{"id": "c2", "text": "The classifier achieves an accuracy of 91.2% on the test cohort.", "evidence_ids": ["u2"]}]
    res_sens_blocked = review_claims({
        "query": "Độ nhạy (sensitivity) của bộ phân loại là bao nhiêu?",
        "answer": acc_claim[0]["text"],
        "claims": acc_claim,
        "source_units": acc_units,
    })
    assert res_sens_blocked["fact_check_label"] != "support"
    assert res_sens_blocked["verified_claims"] == []
    assert any("sensitivity_recall" in (g.get("missing_attributes") or []) for g in res_sens_blocked["evidence_gaps"])

    # Pair 3: Percentage (%) vs Percentage Points (pp)
    pct_units = [{"id": "u3", "doc_id": "stat", "page_no": 1, "text": "The baseline error rate is 12% on the validation set."}]
    pct_claim = [{"id": "c3", "text": "The baseline error rate is 12% on the validation set.", "evidence_ids": ["u3"]}]
    res_pp_blocked = review_claims({
        "query": "Mức chênh lệch theo điểm phần trăm (pp) là bao nhiêu?",
        "answer": pct_claim[0]["text"],
        "claims": pct_claim,
        "source_units": pct_units,
    })
    assert res_pp_blocked["fact_check_label"] != "support"
    assert res_pp_blocked["verified_claims"] == []

    # Pair 3b: Two percentages in evidence for a pp difference question SHOULD remain answerable
    diff_units = [{"id": "u4", "doc_id": "finrl", "page_no": 2, "text": "TD3 achieves 21.40% annualized return while DJIA achieves 10.61%."}]
    diff_assess = assess_answerability(
        "Compute by how many percentage points (pp) TD3 annualized return exceeds DJIA.",
        [{"text": "TD3 achieves 21.40% and DJIA achieves 10.61%."}],
        diff_units,
    )
    assert diff_assess.is_answerable is True

    # Pair 4: Condition entity absent (KAGRA on LIGO GW150914)
    ligo_units = [{"id": "u5", "doc_id": "ligo", "page_no": 1, "text": "The GW150914 signal was observed by LIGO with matched-filter signal-to-noise ratio (SNR) of 24."}]
    ligo_claim = [{"id": "c5", "text": "The GW150914 signal was observed with matched-filter SNR of 24.", "evidence_ids": ["u5"]}]
    res_kagra_blocked = review_claims({
        "query": "What matched-filter signal-to-noise ratio (SNR) did the KAGRA underground interferometer measure for GW150914?",
        "answer": ligo_claim[0]["text"],
        "claims": ligo_claim,
        "source_units": ligo_units,
    })
    assert res_kagra_blocked["fact_check_label"] != "support"
    assert res_kagra_blocked["verified_claims"] == []
    assert any("KAGRA" in (g.get("missing_conditions") or []) for g in res_kagra_blocked["evidence_gaps"])


def test_fact_checker_independent_gate_emits_structured_gap_for_off_target_claim():
    units = [{"id": "u1", "doc_id": "paper", "page_no": 1, "text": "ResNet-50 achieves an accuracy of 84.6% on ImageNet."}]
    faithful_but_off_target = [{"id": "c1", "text": "ResNet-50 achieves an accuracy of 84.6% on ImageNet.", "evidence_ids": ["u1"]}]

    res = review_claims({
        "query": "What is the purchase price of ResNet-50 in euros?",
        "answer": faithful_but_off_target[0]["text"],
        "claims": faithful_but_off_target,
        "source_units": units,
    })
    assert res["fact_check_label"] == "not_enough_info"
    assert res["verified_claims"] == []
    assert len(res["rejected_claims"]) == 1
    assert res["rejected_claims"][0].get("answerability_mismatch") is True
    gap = res["evidence_gaps"][0]
    assert gap["gap_type"] == "missing_attribute"
    assert "price_cost" in gap["missing_attributes"]
    assert "EUR" in gap["missing_units"]
    assert "EUR" in gap["suggested_query"] or "euro" in gap["suggested_query"].lower()


def test_hub_recovers_missing_price_attribute_from_page_two(tmp_path: Path, monkeypatch):
    """Page 1 only has accuracy (84.6%); Page 2 has the purchase price (450 EUR).
    Simulate round-1 retrieval returning only page 1; Hub receives missing_attribute gap
    and re-retrieves page 2 to answer 450 EUR with SUPPORTED."""
    pdf = _make_pdf(
        tmp_path / "device_spec.pdf",
        [
            "Section 1: Sensor Performance.\n"
            "The AlphaSensor device achieves an accuracy of 84.6% on the standard lab benchmark.",
            "Section 2: Commercial Pricing.\n"
            "The AlphaSensor device purchase price is 450 EUR per unit in European markets.",
        ],
    )
    import modes.cpu_min.retrieval as ret_mod
    from core.tools import load_or_parse_selected_pdf

    all_chunks = load_or_parse_selected_pdf(pdf)
    p1_chunks = [c for c in all_chunks if c.get("page_no") == 1]
    p2_chunks = [c for c in all_chunks if c.get("page_no") == 2]
    assert p1_chunks and p2_chunks

    call_log: list[str] = []

    def _staged_retrieval(self, state):
        q = str(state.get("query") or "")
        subs = " ".join(str(s) for s in (state.get("sub_queries") or []))
        combined = f"{q} {subs}".lower()
        call_log.append(combined)
        if len(call_log) == 1:
            return {"retrieved_docs": p1_chunks, "reasoning_trace": [{"node": "retrieval", "action": "staged_p1"}]}
        return {"retrieved_docs": [*p1_chunks, *p2_chunks], "reasoning_trace": [{"node": "retrieval", "action": "staged_p2"}]}

    monkeypatch.setattr(ret_mod.CPUMinRetrievalAgent, "run", _staged_retrieval)

    graph = build_research_rag_graph("cpu_min", supervisor_mode="hub", auto_scout=False)
    out = graph.invoke({
        "query": "What is the purchase price of AlphaSensor in EUR?",
        "pdf_path": pdf,
        "pdf_paths": [pdf],
        "max_reflection_loops": 2,
    })
    assert len(call_log) >= 2, f"Expected Hub to re-retrieve after missing_attribute gap, got calls={call_log}"
    assert "450" in (out.get("final_report") or "")
    assert out.get("verification_status") == "SUPPORTED"
