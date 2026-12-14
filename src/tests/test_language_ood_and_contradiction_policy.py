# -*- coding: utf-8 -*-
"""
Phase 2 Regression Suite:
  1. Standalone Language Detection Matrix (EN, EN+Portuguese refs, Portuguese prose,
     French loanwords, Vietnamese accented incl. ẽ/ĩ/ũ/ỹ, unaccented VI, STEM/Greek/LaTeX).
  2. Individual Abstention Trap Repros (`bh22`, `bh23`, `bh25`, `bh26`), Non-Echoing Refusals,
     and 0/21 Natural Answerable Over-Refusal Invariant across Blind/Holdout v1 & v2.
  3. Full End-to-End `CONTRADICTED` Option A Policy (Citation Audit -> Writer -> Report Builder)
     verifying all 6 invariants + non-conflict drop separation into `unverified_claims`.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

MAIN_DIR = Path(__file__).resolve().parents[1]
if str(MAIN_DIR) not in sys.path:
    sys.path.insert(0, str(MAIN_DIR))

from core.citation_audit import write_with_citation_audit
from core.schemas import VerificationStatus
from core.tools import load_or_parse_selected_pdf
from eval.blind_holdout_dataset import (
    DEFAULT_HOLDOUT_PATH,
    DEFAULT_HOLDOUT_V2_PATH,
    holdout_pdfs_available,
    load_holdout_dataset,
    resolve_case_pdf_paths,
)
from modes.cpu_min.retrieval import CPUMinRetrievalAgent
from modes.cpu_min.writer import CPUMinWriterAgent
from utils.domain_guard import build_out_of_domain_response, check_out_of_domain
from utils.language import (
    detect_corpus_language,
    detect_language,
    has_vietnamese_diacritics,
    localized_status_message,
)


# ---------------------------------------------------------------------------
# 1. Standalone Language Matrix (`detect_language` & `detect_corpus_language`)
# ---------------------------------------------------------------------------

def test_language_matrix_separates_portuguese_romance_stem_and_vietnamese():
    # Plain English academic prose
    assert detect_language("The model achieves 91.4% accuracy on ImageNet with Adam optimizer.") == "en"

    # English prose citing Brazilian/Portuguese authors & institutions (ã, õ, â, ê, ô, ç, á, í)
    en_with_pt_refs = (
        "Official historical decision data from Banco Central do Brasil (Relatório de Inflação, "
        "Política Monetária, São Paulo, Câmbio e Preços Econômicos, 2026). "
        "The raw Treasury snapshot contains 177,434 bond-date rows across 68 observations."
    )
    assert detect_language(en_with_pt_refs) == "en"
    assert has_vietnamese_diacritics(en_with_pt_refs) is False

    # Full Portuguese prose with diacritics must NOT be classified as Vietnamese
    pt_prose = (
        "A política monetária e a inflação no Brasil são analisadas em relatório econômico "
        "do Banco Central com previsões de ações e operações de câmbio."
    )
    assert detect_language(pt_prose, default="en") == "en"

    # French loanwords / accented names in English academic text
    en_french = "We evaluate the naïve baseline's rôle and résumé under the same café regime."
    assert detect_language(en_french) == "en"

    # Vietnamese accented prose explicitly exercising ẽ, ĩ, ũ, ỹ (strictly Vietnamese, NOT Portuguese)
    assert detect_language("Vẽ biểu đồ kỹ thuật cũng cần nghĩ kỹ trước khi vẽ.") == "vi"
    assert detect_language("Sẽ có kỹ năng vẽ và nghĩ kỹ cũng như mỹ thuật.") == "vi"
    assert has_vietnamese_diacritics("kỹ") is True
    assert has_vietnamese_diacritics("vẽ") is True
    assert has_vietnamese_diacritics("nghĩ") is True
    assert has_vietnamese_diacritics("cũng") is True

    # Vietnamese unaccented queries
    assert detect_language("Ket qua o trang nao?") == "vi"
    assert detect_language("So sanh mo hinh A va B trong bang so lieu") == "vi"

    # STEM / Greek / LaTeX + a single stray Vietnamese author name inside long English prose
    en_stem_with_vi_author = (
        "Let α = 0.001, β1 = 0.9, θ̃ = θ - α∇L(θ) with complexity O(n²). "
        "Following Nguyen & Đặng (2024), the transformer architecture is trained for 100 epochs "
        "on the benchmark dataset and evaluated with exact match, F1 score, and latency metrics "
        "across all test splits reported in Table 2."
    )
    assert detect_language(en_stem_with_vi_author) == "en"

    # Corpus-level detection on English chunks containing Portuguese reference blocks
    mixed_en_pt_chunks = [
        {"text": "Monetary Policy Forecast Errors and Inflation Compensation under Sovereign Stress in Brazil."},
        {"text": "Banco Central do Brasil (2026). Relatório de Inflação e Política Monetária, São Paulo."},
        {"text": "Tesouro Nacional (2026). Operações de Câmbio e Títulos Públicos. Official field definitions."},
        {"text": "All reported estimates use official calendar dates and swap-window corrections in Section 6."},
    ]
    assert detect_corpus_language(mixed_en_pt_chunks, default="en") == "en"


# ---------------------------------------------------------------------------
# 2. Abstention Traps (`bh22`, `bh23`, `bh25`, `bh26`), Non-Echoing Refusals,
#    and 0/21 Natural Answerable Over-Refusal Invariant
# ---------------------------------------------------------------------------

def test_refusal_templates_never_echo_forbidden_trap_entities():
    vi_q = "Theo Table 2 của bài báo FinRL, tỷ số Sharpe của Solana và Cardano đạt bao nhiêu?"
    en_q = "What Bitcoin volatility elasticity and Ethereum staking yield are reported?"

    ood_vi = build_out_of_domain_response(vi_q, answer_language="vi")
    assert "hoàn toàn không được đề cập" in ood_vi["answer"].lower()
    assert "solana" not in ood_vi["answer"].lower()
    assert "cardano" not in ood_vi["answer"].lower()

    ood_en = build_out_of_domain_response(en_q, answer_language="en")
    assert "is not mentioned in the provided sources" in ood_en["answer"].lower()
    assert "bitcoin" not in ood_en["answer"].lower()
    assert "ethereum" not in ood_en["answer"].lower()

    loc_vi = localized_status_message("NOT_FOUND_IN_DOCUMENT", language="vi", query=vi_q)
    assert "không được đề cập" in loc_vi.lower()
    assert "solana" not in loc_vi.lower() and "cardano" not in loc_vi.lower()

    loc_en = localized_status_message("NOT_FOUND_IN_DOCUMENT", language="en", query=en_q)
    assert "not mentioned" in loc_en.lower()
    assert "bitcoin" not in loc_en.lower() and "ethereum" not in loc_en.lower()


def test_repro_bh22_bh23_bh25_bh26_traps_and_zero_over_refusal_on_21_natural_cases():
    ds_v1 = load_holdout_dataset(DEFAULT_HOLDOUT_PATH)
    ds_v2 = load_holdout_dataset(DEFAULT_HOLDOUT_V2_PATH)
    cases_by_id = {c["id"]: c for c in ds_v1["cases"]}

    if not holdout_pdfs_available(ds_v1):
        # Lightweight CI checkout has gitignored src/uploads/: still guard all 4 trap queries on in-memory corpus excerpts.
        in_mem_traps = {
            "bh22_trap_brazil2026_bitcoin_en": [
                {"text": "Monetary Policy Forecast Errors and Inflation Compensation under Sovereign Stress in Brazil. Banco Central do Brasil (Relatório de Inflação, São Paulo, 2026)."},
            ],
            "bh23_trap_clinical2025_mri_vi": [
                {"text": "Clinical Trial Survival Analysis using Cox proportional hazards models and Kaplan-Meier estimators across patient cohorts."},
            ],
            "bh25_trap_finrl_solana_vi": [
                {"text": "Table 2 reports FinRL portfolio performance across Dow 30 equities and SPY with Sharpe ratio 1.49."},
            ],
            "bh26_trap_adam_tpu_v5_en": [
                {"text": "Adam: A Method for Stochastic Optimization evaluated on MNIST, CIFAR-10, and IMDB benchmarks using stepsize alpha=0.001."},
            ],
        }
        for trap_id, mock_units in in_mem_traps.items():
            tc = cases_by_id[trap_id]
            is_ood, reason = check_out_of_domain(tc["question"], mock_units)
            assert is_ood is True, f"{trap_id} failed offline OOD guard (reason={reason})"
        pytest.skip("Real 11-PDF holdout corpus under src/uploads/ is gitignored in lightweight CI checkouts")

    # 1. Exact bh22 reproduction on BOTH full PDF and actual 7 retrieved chunks
    c22 = cases_by_id["bh22_trap_brazil2026_bitcoin_en"]
    p22 = resolve_case_pdf_paths(c22, ds_v1)
    ret22 = CPUMinRetrievalAgent().run({
        "query": c22["question"],
        "pdf_path": p22[0],
        "pdf_paths": p22,
        "sub_queries": [c22["question"]],
        "retry_count": 0,
    })
    docs22 = ret22["retrieved_docs"]
    assert detect_corpus_language(docs22, default="en") == "en"
    is_ood_22_ret, reason_22_ret = check_out_of_domain(c22["question"], docs22)
    assert is_ood_22_ret is True, f"bh22 retrieved chunks missed OOD: {reason_22_ret}"

    # 2. Exact bh23 (BraTS/Dice/MRI VI->EN), bh25 (Solana/Cardano VI->EN), bh26 (TPU v5e EN)
    for trap_id in (
        "bh22_trap_brazil2026_bitcoin_en",
        "bh23_trap_clinical2025_mri_vi",
        "bh25_trap_finrl_solana_vi",
        "bh26_trap_adam_tpu_v5_en",
    ):
        tc = cases_by_id[trap_id]
        t_paths = resolve_case_pdf_paths(tc, ds_v1)
        t_units = load_or_parse_selected_pdf(t_paths[0])
        is_ood, reason = check_out_of_domain(tc["question"], t_units)
        assert is_ood is True, f"{trap_id} failed to trigger OOD guard (reason={reason})"

    # 3. Zero over-refusal across ALL 21 natural answerable cases on BOTH v1 and v2
    #    (deduplicate identical (question, pdf_paths) pairs across v1/v2 while testing every unique case)
    pdf_units_cache: dict[str, list[dict]] = {}
    checked_pairs: set[tuple[str, tuple[str, ...]]] = set()
    for label, dataset in (("v1", ds_v1), ("v2", ds_v2)):
        nat_answerable = [
            c for c in dataset["cases"]
            if c.get("category") != "verification_5state_probe" and not c.get("is_unanswerable")
        ]
        assert len(nat_answerable) == 21
        for case in nat_answerable:
            paths = tuple(resolve_case_pdf_paths(case, dataset))
            key = (case["question"], paths)
            if key in checked_pairs:
                continue
            checked_pairs.add(key)
            units = []
            for p in paths:
                if p not in pdf_units_cache:
                    pdf_units_cache[p] = load_or_parse_selected_pdf(p)
                units.extend(pdf_units_cache[p])
            is_ood, reason = check_out_of_domain(case["question"], units)
            assert is_ood is False, f"[{label}] Over-refusal on {case['id']}: {reason}"


# ---------------------------------------------------------------------------
# 3. Full End-to-End `CONTRADICTED` Option A Policy (Citation Audit -> Writer -> Report Builder)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("lang", ["en", "vi"])
def test_contradicted_option_a_enforces_all_six_invariants_end_to_end(lang):
    u1 = {
        "id": "u1",
        "doc_id": "paper_eval.pdf",
        "page_no": 4,
        "text": "Model Alpha achieves 92.4% accuracy on Benchmark X. Model Alpha outperforms Model Beta (84.1%).",
        "unit_type": "text",
        "extraction_method": "native_text",
        "confidence": 0.98,
    }
    sp1 = {
        "id": "s1",
        "source_unit_id": "u1",
        "doc_id": "paper_eval.pdf",
        "page_no": 4,
        "quote": u1["text"],
    }
    good_claim = "Model Alpha achieves 92.4% accuracy on Benchmark X."
    bad_conflict_claim = "Model Beta outperforms Model Alpha on Benchmark X."

    state = {
        "query": "Compare Model Alpha and Model Beta on Benchmark X.",
        "answer": f"{good_claim} {bad_conflict_claim}",
        "fact_check_label": "support",
        "source_units": [u1],
        "retrieved_docs": [u1],
        "evidence_spans": [sp1],
        "verified_claims": [
            {"id": "c1", "text": good_claim, "status": "SUPPORT", "evidence_ids": ["s1"]},
            {"id": "c2", "text": bad_conflict_claim, "status": "SUPPORT", "evidence_ids": ["s1"]},
        ],
        "rejected_claims": [],
        "unverified_claims": [],
        "evidence_gaps": [],
        "answer_language": lang,
    }

    out = write_with_citation_audit(state, CPUMinWriterAgent().run)
    wrd = out["written_report_data"]
    report = out["final_report"]
    academic_part, _, ledger_part = report.partition("<!-- DUAL_REPORT_SPLIT -->")

    # 1. Status must be CONTRADICTED (low legacy confidence)
    assert out["verification_status"] == VerificationStatus.CONTRADICTED.value
    assert wrd["verification_status"] == VerificationStatus.CONTRADICTED.value
    assert out["confidence"] == "low"

    # 2. Conflicted claim c2 must NOT remain in verified_claims (either state or report_data)
    verified_texts_state = [c.get("text") or c.get("claim_text") for c in out["verified_claims"]]
    verified_texts_report = [c.get("text") or c.get("claim_text") for c in wrd["verified_claims"]]
    assert bad_conflict_claim not in verified_texts_state
    assert bad_conflict_claim not in verified_texts_report

    # 3. Conflicted claim c2 must NOT appear in the main answer / academic findings section
    assert bad_conflict_claim not in (wrd.get("answer") or "")
    assert bad_conflict_claim not in academic_part

    # 4. Conflicted claim c2 MUST be recorded in rejected_claims with status="CONTRADICT" and explicit reason
    contra_rej = [
        r for r in out["rejected_claims"]
        if (r.get("text") or r.get("claim_text")) == bad_conflict_claim
    ]
    assert len(contra_rej) == 1
    assert str(contra_rej[0].get("status") or "").upper() == "CONTRADICT"
    assert bool(str(contra_rej[0].get("reason") or "").strip())

    # 5. Contradiction Notice in report header + transparent Section 1 heading + Audit Ledger Withheld section
    if lang == "en":
        assert "Contradiction Notice:" in academic_part
        assert "Contradicted Draft Assertions Withheld" in academic_part
        assert "### Contradicted Draft Assertions (Withheld)" in ledger_part
    else:
        assert "Lưu ý Mâu thuẫn Nguồn:" in academic_part
        assert "Các nhận định mâu thuẫn đã bị loại trừ" in academic_part
        assert "### Nhận định Mâu thuẫn với Nguồn (Đã loại trừ)" in ledger_part
    assert bad_conflict_claim in ledger_part

    # 6. Surviving valid claim c1 MUST be preserved with citation
    assert good_claim in verified_texts_state
    assert good_claim in (wrd.get("answer") or "")
    assert "[1]" in (wrd.get("answer") or "")


def test_non_conflict_citation_audit_drop_moves_to_unverified_not_contradicted():
    u1 = {
        "id": "u1",
        "doc_id": "paper_eval.pdf",
        "page_no": 2,
        "text": "Model Alpha achieves 88.5% accuracy on CIFAR-10.",
        "unit_type": "text",
        "extraction_method": "native_text",
        "confidence": 0.98,
    }
    sp1 = {
        "id": "s1",
        "source_unit_id": "u1",
        "doc_id": "paper_eval.pdf",
        "page_no": 2,
        "quote": u1["text"],
    }
    state = {
        "query": "Report Alpha accuracy and memory.",
        "answer": "Model Alpha achieves 88.5% accuracy on CIFAR-10. Peak memory is 64 GB.",
        "fact_check_label": "support",
        "source_units": [u1],
        "retrieved_docs": [u1],
        "evidence_spans": [sp1],
        "verified_claims": [
            {"id": "c1", "text": "Model Alpha achieves 88.5% accuracy on CIFAR-10.", "status": "SUPPORT", "evidence_ids": ["s1"]},
            {"id": "c2", "text": "Peak memory is 64 GB.", "status": "SUPPORT", "evidence_ids": ["s1"]},
        ],
        "rejected_claims": [],
        "unverified_claims": [],
        "evidence_gaps": [],
        "answer_language": "en",
    }

    out = write_with_citation_audit(state, CPUMinWriterAgent().run)
    assert out["verification_status"] == VerificationStatus.PARTIAL_EVIDENCE.value
    assert len(out["verified_claims"]) == 1
    assert out["verified_claims"][0]["id"] == "c1"
    # Dropped for missing numeric evidence (no contradiction) -> must go to unverified_claims, NOT rejected_claims!
    assert out["rejected_claims"] == []
    assert any(u.get("id") == "c2" for u in out["unverified_claims"])
    assert "### Unverified or Missing Aspects" in out["final_report"]
    assert "Contradiction Notice:" not in out["final_report"]
