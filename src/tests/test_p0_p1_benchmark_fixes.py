"""Offline regression & adversarial counterexample tests for all P0/P1 benchmark fixes."""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import httpx

MAIN_DIR = Path(__file__).resolve().parents[1]
if str(MAIN_DIR) not in sys.path:
    sys.path.insert(0, str(MAIN_DIR))


def test_p1_1_caption_filtering_stacked_below_preference_figure_selection_and_missing_status():
    import fitz
    from core import figure_qa, pdf_figures

    # 1. Body-prose figure references must not be treated as real figure captions
    assert pdf_figures._CAPTION_BODY_PROSE_RE.match("Figure 8 shows the residual distribution across lags.")
    assert pdf_figures._CAPTION_BODY_PROSE_RE.match("Fig. 5 (c) implies higher forecast variance.")
    assert not pdf_figures._CAPTION_BODY_PROSE_RE.match("Figure 7: Out-of-sample residual density for Hybrid VAR-FNN.")

    # 2. Stacked vertical figures prefer below-caption over above-caption
    captions = [
        (fitz.Rect(50.0, 220.0, 500.0, 235.0), "Figure 5", "Figure 5: Top plot"),
        (fitz.Rect(50.0, 420.0, 500.0, 435.0), "Figure 6", "Figure 6: Middle plot"),
        (fitz.Rect(50.0, 620.0, 500.0, 635.0), "Figure 7", "Figure 7: Bottom plot"),
    ]
    matched_idx = pdf_figures._closest_caption(fitz.Rect(60.0, 450.0, 490.0, 610.0), captions)
    assert matched_idx == 2 and captions[matched_idx][1] == "Figure 7"

    # 3. IDF + unique visual-type selection beats generic workflow/title figures (K4, K5, H3)
    figs = [
        {
            "figure_id": "f2",
            "doc_id": "var_fnn.pdf",
            "page_no": 7,
            "label": "Figure 2",
            "caption": "Figure 2: Workflow of the Hybrid VAR-FNN Model for OFI Prediction.",
            "embedded_text": "Hybrid VAR-FNN OFI R2 heatmap residual plot legend axis training test",
            "references": [],
        },
        {
            "figure_id": "f3",
            "doc_id": "var_fnn.pdf",
            "page_no": 10,
            "label": "Figure 3",
            "caption": "Figure 3: Sensitivity Analysis Heatmaps: Evaluation Metrics Across Parameter Configurations.",
            "embedded_text": "R^2 0.85 0.91",
            "references": [],
        },
        {
            "figure_id": "f4",
            "doc_id": "var_fnn.pdf",
            "page_no": 11,
            "label": "Figure 4",
            "caption": "Figure 4: Predictions from the Hybrid VAR-FNN Model during Training.",
            "embedded_text": "Hybrid VAR-FNN",
            "references": [],
        },
        {
            "figure_id": "f7",
            "doc_id": "var_fnn.pdf",
            "page_no": 13,
            "label": "Figure 7",
            "caption": "Figure 7: Residual scatter plot of out-of-sample predictions.",
            "embedded_text": "residuals predicted",
            "references": [],
        },
    ]
    # K5-style query mentioning heatmap + Hybrid VAR-FNN selects ONLY unique heatmap Figure 3
    res_k5 = figure_qa._select(
        "What is the difference between the maximum R^2 in the bottom-right heatmap and the Hybrid VAR-FNN R^2 in Table 4?",
        figs,
    )
    assert res_k5["status"] == "matched"
    assert [f["figure_id"] for f in res_k5["figures"]] == ["f3"]

    res_f7 = figure_qa._select("In Figure 7, what trend do the residuals show?", figs)
    assert res_f7["status"] == "matched"
    assert res_f7["figures"][0]["figure_id"] == "f7"

    res_which = figure_qa._select("Which figure shows the residual scatter plot or heatmap?", figs)
    assert res_which["status"] == "matched"
    assert len(res_which["figures"]) >= 2

    # 4. draft_visual_answer MUST emit INSUFFICIENT_EVIDENCE (never FIGURE_RESPONSE) when figure_evidence.status == "missing"
    missing_out = figure_qa.draft_visual_answer({
        "query": "Show Figure 99.",
        "answer_language": "en",
        "source_units": [],
        "document_schema": {
            "figure_evidence": {
                "explicit": True,
                "status": "missing",
                "figures": [],
                "choices": [],
            }
        },
    })
    assert missing_out["answer_status"] == "INSUFFICIENT_EVIDENCE"


def test_p1_2_slash_tuple_strict_column_units_and_group_negation_counterexamples():
    from core.citation_audit import _numeric_literals
    from core.claim_semantics import check_sentence_entailment_guards
    from core.verifier import check_numerical_and_date_consistency

    # 1. Spaced slash tuples (`0.2 / 4` <-> `0.2/4`) in citation_audit (J1)
    src_lits = _numeric_literals("Band pass 0.5 center frequency 0.2 / 4 kHz Bandwidth fraction 0.5 / 2", for_source=True)
    assert "0.2/4" in src_lits
    assert "0.5/2" in src_lits

    # 2. Strict column-bound table unit inheritance: right column passes, swapped column FAILS!
    tbl_ctx = "| N | Median time (s) | Memory (MB) |\n| --- | --- | --- |\n| 20000 | 15.7 | 42.1 |"
    assert check_numerical_and_date_consistency("The median time for 20,000 observations is 15.7 s.", tbl_ctx)[0] is True
    assert check_numerical_and_date_consistency("Memory usage for 20,000 observations is 42.1 MB.", tbl_ctx)[0] is True
    # Adversarial cross-column unit swaps MUST BE REJECTED!
    assert check_numerical_and_date_consistency("The median time for 20,000 observations is 42.1 s.", tbl_ctx)[0] is False
    assert check_numerical_and_date_consistency("Memory usage for 20,000 observations is 15.7 MB.", tbl_ctx)[0] is False

    # 3. Binary Yes/No survey table (G5) passes, while affirmative-vs-negated subgroup prose MUST FAIL!
    g5_claim = "The average transport cost for farmers who do not adopt mechanization is 450."
    g5_src = "| Variable | Yes | No |\n| --- | --- | --- |\n| Transport cost | 320 | 450 |"
    assert check_sentence_entailment_guards(g5_claim, g5_src)[0] is True

    # Adversarial EN & VI opposite-group contradictions MUST BE REJECTED as CONTRADICT!
    en_contra_ok, en_contra_v, _ = check_sentence_entailment_guards(
        "Farmers who do not use tractors pay 450.",
        "Farmers who use tractors pay 450.",
    )
    assert en_contra_ok is False and en_contra_v == "CONTRADICT"

    vi_contra_ok, vi_contra_v, _ = check_sentence_entailment_guards(
        "Những nông dân không sử dụng máy kéo trả 450.",
        "Những nông dân sử dụng máy kéo trả 450.",
    )
    assert vi_contra_ok is False and vi_contra_v == "CONTRADICT"

    # Real matrix negation contradiction MUST STILL FAIL!
    bad_ok, bad_verdict, _ = check_sentence_entailment_guards(
        "Model A outperforms Model B on ImageNet.",
        "Model A does not outperform Model B on ImageNet.",
    )
    assert bad_ok is False and bad_verdict == "CONTRADICT"


def test_p1_3_domain_guard_underscores_subscripts_hyphens_and_trap_preservation():
    from utils.domain_guard import check_out_of_domain

    u_d4 = [{"id": "u1", "doc_id": "kendall.pdf", "page_no": 2, "text": 'Run kendall cor test(x, y, alternative = "less") with set.seed(200) to obtain p value.'}]
    assert check_out_of_domain('With set.seed(200), what p_value does kendall_cor_test(x, y, alternative = "less") return?', u_d4)[0] is False

    u_d5 = [{"id": "u2", "doc_id": "kendall.pdf", "page_no": 3, "text": "The symbol uses g4(xi, xj)g3(yj, yi) for 20,000 observations."}]
    assert check_out_of_domain("Which symbol uses g4(x_i,x_j)g3(y_j,y_i) for 20,000 observations?", u_d5)[0] is False

    u_h4 = [{"id": "u3", "doc_id": "synth.pdf", "page_no": 4, "text": "In the bootstrapping formula, eji follows a normal distribution for Team Engagement."}]
    assert check_out_of_domain("What distribution is specified for e_ji in the bootstrapping formula?", u_h4)[0] is False

    u_i6 = [{"id": "u4", "doc_id": "plcl.pdf", "page_no": 5, "text": "In Table II, the ablation yields LPE AUC below 99% before the Verifier."}]
    assert check_out_of_domain("In Table II, which ablation yields LP_E AUC below 99%?", u_i6)[0] is False

    u_d6 = [{"id": "u5", "doc_id": "kendall.pdf", "page_no": 3, "text": "The definitions show g3(yj, yi) and memory usage at 100,000 observations."}]
    assert check_out_of_domain("In the definitions shown, what is the y-argument order inside g3 for 100,000 observations?", u_d6)[0] is False

    u_e4 = [{"id": "u6", "doc_id": "tugemm.pdf", "page_no": 1, "text": "The architecture is unified rate and temporal encoded and performs stochastic GEMM."}]
    assert check_out_of_domain("Which architecture is unified rate-and-temporal encoded and performs stochastic GEMM?", u_e4)[0] is False

    u_fin = [{"id": "u7", "doc_id": "finrobot.pdf", "page_no": 6, "text": "Seven human reviewers evaluated equity research reports on Readability, Logicality, and Storytelling."}]
    assert check_out_of_domain("Bài FinRobot báo cáo giá trị hệ số Krippendorff's alpha nào giữa bảy chuyên gia?", u_fin)[0] is True
    assert check_out_of_domain("What accuracy does QuantumFluxNet achieve on NASDAQ?", u_d4)[0] is True


def test_p0_derived_math_counterexamples_j3_f5_b5_via_review_claims():
    from core.claim_semantics import infer_and_bind_derived_claim, validate_support, verify_derived_claim
    from core.verifier import _extract_sentence_focused_premise, review_claims

    def _rejecting_reviewer(pairs):
        return [
            {"claim_id": p["claim_id"], "status": "NOT_ENOUGH_INFO", "quote": p["evidence"], "confidence": 0.4, "rationale": "nei"}
            for p in pairs
        ]

    # --- 1. J3: ordered arithmetic (2 * 16 + 3 = 35 passes; 36 AND permuted 50 = 16*3+2 MUST BE REJECTED!) ---
    j3_units = [
        {"id": "u1", "doc_id": "loev.pdf", "page_no": 6, "text": "Augmentation probability parameter Min/Max unit TB Gain 0.7 Gain -15 / 5 dB Polarity inv. 0.8 - - - Colored Noise 0.8 Signal/noise ratio 3 / 30 dB Filtering (One of) Low pass 0.5 Cutoff 0.15 / 7 kHz High pass 0.5 Cutoff 0.2 / 2.4 kHz Band pass 0.5 center frequency 0.2 / 4 kHz Bandwidth fraction 0.5 / 2 - TABLE IV: Training augmentation chains - Variant (TV ) and Base (TB)."},
        {"id": "u2", "doc_id": "loev.pdf", "page_no": 6, "text": "| Block 2 | Fast : 100 × 16 |"},
        {"id": "u3", "doc_id": "loev.pdf", "page_no": 6, "text": "| Block 4 | 1 × 1, 768 3 1 × 1, 96 3 |"},
    ]
    j3_spans = [
        {"id": f"ev_{i}", "source_unit_id": u["id"], "doc_id": "loev.pdf", "page_no": 6, "quote": u["text"]}
        for i, u in enumerate(j3_units, 1)
    ]
    j3_tpl = "Multiplying the maximum bandwidth fraction 2 by the Fast Path F dimension 16 and adding the Block 4 repeat count 3 results in {val}."
    assert validate_support(j3_tpl.format(val=35), "\n".join(u["text"] for u in j3_units))[0] is True

    res_j3_ok = review_claims({
        "query": "Multiply 2 by 16 then add 3",
        "answer": j3_tpl.format(val=35),
        "source_units": j3_units,
        "evidence_spans": j3_spans,
        "claims": [{"id": "c35", "text": j3_tpl.format(val=35), "evidence_ids": ["ev_1", "ev_2", "ev_3"]}],
    }, _rejecting_reviewer)
    assert len(res_j3_ok["verified_claims"]) == 1

    # Adversarial J3 counterexamples: 36 and permuted 50 (= 16 * 3 + 2) MUST NEVER be SUPPORT!
    for wrong_val in (36, 50):
        res_j3_bad = review_claims({
            "query": "Multiply 2 by 16 then add 3",
            "answer": j3_tpl.format(val=wrong_val),
            "source_units": j3_units,
            "evidence_spans": j3_spans,
            "claims": [{"id": f"c{wrong_val}", "text": j3_tpl.format(val=wrong_val), "evidence_ids": ["ev_1", "ev_2", "ev_3"]}],
        }, _rejecting_reviewer)
        assert res_j3_bad["verified_claims"] == [], f"Wrong J3 result {wrong_val} was falsely verified!"
        assert len(res_j3_bad["rejected_claims"]) == 1

    # Explicit tampered derivation with swapped operand order MUST fail verify_derived_claim
    tampered_res = verify_derived_claim(
        j3_tpl.format(val=50),
        {"op": "mul_add", "operands": [{"value": 16, "unit": ""}, {"value": 3, "unit": ""}, {"value": 2, "unit": ""}]},
        j3_spans,
    )
    assert tampered_res["passed"] is False and tampered_res["reason"] == "operand_order_mismatch"

    # Real empirical causality remains guarded; flattened Table IV header preserved
    assert validate_support("Using dropout results in 20% higher accuracy.", "Dropout was applied and accuracy was 20%.") == (False, "NOT_ENOUGH_INFO", "causality_not_established")
    prem = _extract_sentence_focused_premise("The maximum Band pass bandwidth fraction is 2.", "", j3_units[0]["text"], max_chars=420)
    assert "Min/Max" in prem and "0.5 / 2" in prem

    # --- 2. F5: strict column/metric binding (50.18 & 3.75 pass; wrong-column 78.035 [Gesture] & 4.84 [Size] MUST FAIL!) ---
    f5_flat_spans = [
        {"id": "ev_1", "source_unit_id": "u1", "doc_id": "pepper.pdf", "page_no": 4, "quote": "3 MobileNetV2 2.23 8.74 0.351 0.007 45.63±6.22 71.90±5.56"},
        {"id": "ev_2", "source_unit_id": "u2", "doc_id": "pepper.pdf", "page_no": 4, "quote": "6 MTRCNN 0.24 0.94 0.708 0.007 54.73±3.29 84.17±3.89"},
        {"id": "ev_3", "source_unit_id": "u3", "doc_id": "pepper.pdf", "page_no": 3, "quote": "| Col_1 | Aro-Val | Gesture |\n| --- | --- | --- |\n| Acc. | 53.93 ± 3.41 | 82.14 ± 3.46 |"},
    ]
    f5_tbl_units = [
        {
            "id": "u_t3", "doc_id": "pepper.pdf", "page_no": 4,
            "text": (
                "| # | Model | Param (M) | Size (MB) | Aro-Val | Gesture |\n"
                "| --- | --- | --- | --- | --- | --- |\n"
                "| 3 | MobileNetV2 | 2.23 | 8.74 | 45.63±6.22 | 71.90±5.56 |\n"
                "| 6 | MTRCNN | 0.24 | 0.94 | 54.73±3.29 | 84.17±3.89 |"
            ),
        },
        {
            "id": "u_t1", "doc_id": "pepper.pdf", "page_no": 3,
            "text": "| Col_1 | Aro-Val | Gesture |\n| --- | --- | --- |\n| Acc. | 53.93 ± 3.41 | 82.14 ± 3.46 |",
        },
    ]
    f5_tbl_spans = [
        {"id": "ev_t3", "source_unit_id": "u_t3", "doc_id": "pepper.pdf", "page_no": 4, "quote": f5_tbl_units[0]["text"]},
        {"id": "ev_t1", "source_unit_id": "u_t1", "doc_id": "pepper.pdf", "page_no": 3, "quote": f5_tbl_units[1]["text"]},
    ]
    f5_prior = [
        {"id": "c1", "text": "The Table I Aro-Val accuracy is 53.93.", "status": "SUPPORT", "evidence_ids": ["ev_3"]},
        {"id": "c2", "text": "The MobileNetV2 Aro-Val accuracy in Table III is 45.63.", "status": "SUPPORT", "evidence_ids": ["ev_1"]},
        {"id": "c3", "text": "The MTRCNN Aro-Val accuracy in Table III is 54.73.", "status": "SUPPORT", "evidence_ids": ["ev_2"]},
    ]
    c_f5_mean = "The mean of the MobileNetV2 and MTRCNN Aro-Val accuracies from Table III is {val}."
    c_f5_diff = "The difference between the Table I Aro-Val accuracy and the mean of the MobileNetV2 and MTRCNN Table III Aro-Val accuracies is {val}."

    # True values pass via verified prior claims AND via header-bound Markdown pipe table
    s_ok_prior = infer_and_bind_derived_claim(c_f5_mean.format(val="50.18"), f5_flat_spans, prior_claims=f5_prior)
    assert s_ok_prior is not None and verify_derived_claim(c_f5_mean.format(val="50.18"), s_ok_prior, f5_flat_spans, prior_claims=f5_prior)["passed"] is True
    s_diff_prior = infer_and_bind_derived_claim(c_f5_diff.format(val="3.75"), f5_flat_spans, prior_claims=f5_prior)
    assert s_diff_prior is not None and verify_derived_claim(c_f5_diff.format(val="3.75"), s_diff_prior, f5_flat_spans, prior_claims=f5_prior)["passed"] is True

    res_f5_tbl_ok = review_claims({
        "query": "Compute F5",
        "answer": c_f5_mean.format(val="50.18") + " " + c_f5_diff.format(val="3.75"),
        "source_units": f5_tbl_units,
        "evidence_spans": f5_tbl_spans,
        "claims": [
            {"id": "c4", "text": c_f5_mean.format(val="50.18"), "evidence_ids": ["ev_t3"]},
            {"id": "c5", "text": c_f5_diff.format(val="3.75"), "evidence_ids": ["ev_t1", "ev_t3"]},
        ],
    }, _rejecting_reviewer)
    assert len(res_f5_tbl_ok["verified_claims"]) == 2

    # Adversarial F5 counterexamples: Gesture mean (78.035) and Size mean (4.84) MUST BE REJECTED in ALL modes!
    for wrong_mean in ("78.035", "4.84", "52.00"):
        assert infer_and_bind_derived_claim(c_f5_mean.format(val=wrong_mean), f5_flat_spans) is None
        assert infer_and_bind_derived_claim(c_f5_mean.format(val=wrong_mean), f5_flat_spans, prior_claims=f5_prior) is None
        res_bad_f5 = review_claims({
            "query": "Compute F5",
            "answer": c_f5_mean.format(val=wrong_mean),
            "source_units": f5_tbl_units,
            "evidence_spans": f5_tbl_spans,
            "claims": [{"id": "c_bad", "text": c_f5_mean.format(val=wrong_mean), "evidence_ids": ["ev_t3"]}],
        }, _rejecting_reviewer)
        assert res_bad_f5["verified_claims"] == [], f"Wrong-column F5 mean {wrong_mean} was falsely verified!"
        assert len(res_bad_f5["rejected_claims"]) == 1

    # --- 3. B5: require ALL 7 distinct reviewers (partial 2-reviewer avg 2.5 MUST FAIL!) ---
    b5_units = [
        {"id": f"u_{i}", "doc_id": "finrobot.pdf", "page_no": 6, "text": txt}
        for i, txt in enumerate([
            "| Reviewer | Readability | Logicality | Storytelling |\n| --- | --- | --- | --- |\n| Reviewer 1 | 10 | 10 | 10 |",
            "| Reviewer 2 | 10 | 9 | 8 |",
            "| Reviewer 3 | 10 | 9 | 8 |",
            "| Reviewer 4 | 9 | 9 | 7 |",
            "| Reviewer 5 | 9 | 10 | 7 |",
            "| Reviewer 6 | 9 | 9 | 10 |",
            "| Reviewer 7 | 10 | 9.5 | 8.5 |",
        ], 1)
    ]
    b5_spans = [
        {"id": f"ev_{i}", "source_unit_id": u["id"], "doc_id": "finrobot.pdf", "page_no": 6, "quote": u["text"]}
        for i, u in enumerate(b5_units, 1)
    ]
    b5_claims = [
        "For Reviewer 1, the Logicality score is 10 and the Storytelling score is 10, resulting in a difference of 0.",
        "For Reviewer 2, the Logicality score is 9 and the Storytelling score is 8, resulting in a difference of 1.",
        "For Reviewer 3, the Logicality score is 9 and the Storytelling score is 8, resulting in a difference of 1.",
        "For Reviewer 4, the Logicality score is 9 and the Storytelling score is 7, resulting in a difference of 2.",
        "For Reviewer 5, the Logicality score is 10 and the Storytelling score is 7, resulting in a difference of 3.",
        "For Reviewer 6, the Logicality score is 9 and the Storytelling score is 10, resulting in a difference of -1.",
        "For Reviewer 7, the Logicality score is 9.5 and the Storytelling score is 8.5, resulting in a difference of 1.",
    ]
    all_ev_ids = [s["id"] for s in b5_spans]

    # Adversarial B5 counterexample: ONLY Reviewer 4 (diff=2) & Reviewer 5 (diff=3) -> claiming all 7 reviewers average 2.5 MUST FAIL!
    res_b5_partial = review_claims({
        "query": "Across all seven reviewers, what is the average of (Logicality minus Storytelling) scores?",
        "answer": "Across all seven reviewers, the average of (Logicality minus Storytelling) scores is 2.5.",
        "source_units": b5_units,
        "evidence_spans": b5_spans,
        "claims": [
            {"id": "c4", "text": b5_claims[3], "evidence_ids": all_ev_ids},
            {"id": "c5", "text": b5_claims[4], "evidence_ids": all_ev_ids},
            {"id": "c_avg_bad", "text": "Across all seven reviewers, the average of (Logicality minus Storytelling) scores is 2.5.", "evidence_ids": all_ev_ids},
        ],
    }, _rejecting_reviewer)
    verified_ids_partial = {c["claim_id"] for c in res_b5_partial["verified_claims"]}
    assert "c_avg_bad" not in verified_ids_partial, "Partial 2-of-7 reviewer average 2.5 was falsely certified!"
    assert any(c["claim_id"] == "c_avg_bad" for c in res_b5_partial["rejected_claims"])

    # Explicit incomplete derivation with only 2 pairs for "all seven reviewers" MUST fail verify_derived_claim
    bad_md = verify_derived_claim(
        "Across all seven reviewers, the average of (Logicality minus Storytelling) scores is 2.5.",
        {"op": "mean_of_diffs", "pairs": [[{"value": 9, "unit": ""}, {"value": 7, "unit": ""}], [{"value": 10, "unit": ""}, {"value": 7, "unit": ""}]]},
        b5_spans,
    )
    assert bad_md["passed"] is False and "incomplete_operand_count" in bad_md["reason"]

    # Complete all-7 distinct reviewers -> average 1.0 passes end-to-end!
    res_b5_full = review_claims({
        "query": "Across all seven reviewers, what is the average of (Logicality minus Storytelling) scores?",
        "answer": "Across all seven reviewers, the average of (Logicality minus Storytelling) scores is 1.",
        "source_units": b5_units,
        "evidence_spans": b5_spans,
        "claims": [
            *[{"id": f"c{i}", "text": cl, "evidence_ids": all_ev_ids} for i, cl in enumerate(b5_claims, 1)],
            {"id": "c_avg_ok", "text": "Across all seven reviewers, the average of (Logicality minus Storytelling) scores is 1.", "evidence_ids": all_ev_ids},
        ],
    }, _rejecting_reviewer)
    assert len(res_b5_full["verified_claims"]) == 8

    # Exercise both implicit answers and untrusted producer-supplied derivations.
    def check_target(question, text, units, spans, *, spec=None, prior=(), expected=False):
        target = {"id": "target", "text": text, "evidence_ids": [e["id"] for e in spans]}
        if spec:
            target["derivation"] = spec
        result = review_claims({
            "query": question, "answer": text, "source_units": units, "evidence_spans": spans,
            "claims": [*prior, target],
        }, _rejecting_reviewer)
        assert any(c["claim_id"] == "target" for c in result["verified_claims"]) == expected, text
        assert any(c["claim_id"] == "target" for c in result["rejected_claims"]) != expected, text

    j_query = ("Multiply the maximum Band pass bandwidth fraction by the Fast Path F dimension "
               "after Block 2, then add the Block 4 repeat count.")
    check_target(j_query, j3_tpl.format(val=35), j3_units, j3_spans, expected=True)
    swapped = j3_tpl.replace("dimension 16", "dimension 3").replace("count 3", "count 16").format(val=22)
    check_target(j_query, swapped, j3_units, j3_spans)
    check_target(j_query, "2 × 3 + 16 = 22.", j3_units, j3_spans,
                 spec={"op": "mul_add", "operands": [{"value": n} for n in (2, 3, 16)]})
    # A split table may end at the Slow Path row, even though its F happens to equal Fast's.
    truncated = [dict(span) for span in j3_spans]
    truncated[1]["quote"] = "| Block 2 | Slow : 25 × 16 |"
    product = {"op": "mul_add", "operands": [{"value": n} for n in (2, 16, 3)]}
    assert verify_derived_claim(j3_tpl.format(val=35), product, truncated,
                                query=j_query)["reason"] == "operand_role_unresolved"

    for a, b, result, correct in [(71.90, 84.17, 78.035, False), (8.74, 0.94, 4.84, False),
                                  (45.63, 54.73, 50.18, True)]:
        inline = c_f5_mean.replace(" is ", f", {a} and {b}, is ").format(val=result)
        check_target("Compute the mean.", inline, f5_tbl_units, f5_tbl_spans[:1], expected=correct)
        spec = {"op": "mean", "operands": [{"value": a}, {"value": b}]}
        check_target("Compute the mean.", c_f5_mean.format(val=result), f5_tbl_units,
                     f5_tbl_spans[:1], spec=spec, expected=correct)
    assert not verify_derived_claim(c_f5_mean.format(val=50.18), s_ok_prior, f5_flat_spans)["passed"]
    wrong_inputs = c_f5_mean.replace(" is ", ", 71.90 and 84.17, is ").format(val=50.18)
    check_target("Compute the mean.", wrong_inputs, f5_tbl_units, f5_tbl_spans[:1])
    check_target(c_f5_mean.split(" is ")[0], "The mean of 71.90 and 84.17 is 78.035.",
                 f5_tbl_units, f5_tbl_spans[:1],
                 spec={"op": "mean", "operands": [{"value": 71.9}, {"value": 84.17}]})

    b_query = "Across all seven reviewers, what is the average of (Logicality minus Storytelling) scores?"
    short = "The average of (Logicality minus Storytelling) scores is {}."
    priors = [{"id": f"r{i}", "text": text, "evidence_ids": all_ev_ids} for i, text in enumerate(b5_claims)]
    check_target(b_query, short.format(2.5), b5_units, b5_spans, prior=priors[3:5])
    check_target(b_query, short.format(1), b5_units, b5_spans, prior=priors, expected=True)
    repeated = {"op": "mean_of_diffs", "pairs": [[{"value": 9}, {"value": 7}]] * 7}
    check_target(b_query, short.format(2), b5_units, b5_spans, spec=repeated)
    assert verify_derived_claim(short.format(2), repeated, b5_spans, query=b_query)["reason"] == "reviewer_row_mismatch"


def test_p1_3_entity_binding_c2_and_tightened_self_reference_counterexamples():
    from core.verifier import check_entity_value_binding

    c2_claim = "Nhóm SongEditor đã sử dụng 16 GPU NVIDIA A100 trong quá trình huấn luyện các mô hình."
    c2_focused = (
        "For SongEditor+, an additional cross-attention is inserted. "
        "16 NVIDIA A100 GPUs were used in the training process and the actual batch size is 128."
    )
    assert check_entity_value_binding(c2_claim, c2_focused, source_doc_id="doc_f20a761e_SongEditor-2412.13786")[0] is True
    assert check_entity_value_binding("SongEditor used 16 GPUs.", "We trained all models on 16 GPUs.", source_doc_id="doc_f20a761e_SongEditor-2412.13786")[0] is True

    # Adversarial swaps MUST BE REJECTED:
    # 1. Cross-paper entity (STEN-TTS on SongEditor's text)
    assert check_entity_value_binding("STEN-TTS used 16 GPUs.", "We trained all models on 16 GPUs.", source_doc_id="doc_f20a761e_SongEditor-2412.13786")[0] is False
    # 2. Competing baseline inside the same paper ("We compare against BaselineX, which uses 8 V100 GPUs")
    assert check_entity_value_binding(
        "SongEditor uses 8 GPUs.",
        "We compare against BaselineX, which uses 8 V100 GPUs.",
        source_doc_id="doc_f20a761e_SongEditor-2412.13786",
    )[0] is False
    # 3. Bare passive voice without authorial self-reference ("BaselineX was trained on 8 GPUs")
    assert check_entity_value_binding(
        "SongEditor was trained on 8 GPUs.",
        "BaselineX was trained on 8 GPUs.",
        source_doc_id="doc_f20a761e_SongEditor-2412.13786",
    )[0] is False


def test_p1_4_planner_routing_gemini_candidates_error_model_logging_and_qwen_telemetry(monkeypatch):
    from core import agent_decisions, figure_reader
    from core.token_usage import capture_token_usage, metered_post
    from core.worker_observations import capture_worker_observations, drain_worker_observations, record_worker_observation
    from utils.llm_client import llm_client

    # 1. fact_checker TaskProposal planner routes under agent="supervisor"
    seen_agents: list[str] = []

    def _fake_gen_json(*, prompt, system_instruction, agent, max_tokens, temperature):
        seen_agents.append(agent)
        return {"objective": "revise", "expected_output": "fixed", "confidence": 0.9, "reason": "ok", "proposed_tasks": []}

    monkeypatch.setattr(llm_client, "generate_json", _fake_gen_json)
    planner = agent_decisions.make_role_specialist_planner_fn("fact_checker", mode="hybrid")
    assert callable(planner)
    planner('{"allowed_target_roles": ["summarizer"]}')
    assert seen_agents == ["supervisor"]

    # 2. Gemini Vision candidates keep active gemini-3.5-flash-lite and exclude deprecated gemini-3.5-flash from hardcoded defaults
    figure_reader._VISION_404_UNTIL.clear()
    fake_cfg = SimpleNamespace(
        FIGURE_VISION_MODEL="",
        DEFAULT_LLM_MODEL="gemini-2.5-flash-lite",
        FALLBACK_LLM_MODEL="gemini-2.5-flash",
    )
    cands = figure_reader._gemini_vision_candidates(fake_cfg)
    assert "gemini-3.5-flash-lite" in cands
    assert "gemini-3.5-flash" not in cands
    assert "gemini-2.5-flash" in cands

    # 3. metered_post records exact `model` & `caller` even on HTTP 404/503 errors AND reads X-Research-Model for worker calls
    with capture_token_usage(None) as ledger:
        metered_post(
            lambda url, **kw: httpx.Response(404, json={"error": {"code": 404}}),
            "https://generativelanguage.googleapis.com/v1beta/models/gemini-bad:generateContent",
            provider="gemini",
            operation="figure_vision",
            protocol="gemini",
            model="gemini-bad",
        )
        metered_post(
            lambda url, **kw: httpx.Response(
                200,
                headers={
                    "X-Research-Model": "unsloth/Qwen3-32B-bnb-4bit",
                    "X-Research-Input-Tokens": "420",
                    "X-Research-Output-Tokens": "90",
                },
                json={"text": "ok"},
            ),
            "https://worker.invalid/generate",
            provider="kaggle",
            operation="generate",
            protocol="worker",
            caller="qwen_nli_escalation",
        )
        usage_events = ledger.drain()

    assert usage_events[0]["http_status"] == 404
    assert usage_events[0]["model"] == "gemini-bad"
    assert usage_events[1]["model"] == "unsloth/Qwen3-32B-bnb-4bit"
    assert usage_events[1]["caller"] == "qwen_nli_escalation"

    # 4. /generate base-model responses report Modal's default unsloth/Qwen3-32B-bnb-4bit in worker_inference
    resp_no_hdr = httpx.Response(
        200,
        headers={
            "X-Research-Model": "unsloth/Qwen3-32B-bnb-4bit",
            "X-Research-Revision": "a" * 40,
        },
        json={"text": "ok"},
    )
    resp_with_hdr = httpx.Response(
        200,
        headers={
            "X-Research-Model": "unsloth/Qwen3-32B-bnb-4bit",
            "X-Research-Revision": "b" * 40,
            "X-Research-Adapter": "none",
        },
        json={"text": "ok"},
    )
    with capture_worker_observations():
        record_worker_observation("generate", "none", resp_no_hdr)
        record_worker_observation("generate", "none", resp_with_hdr)
        events = drain_worker_observations()

    assert len(events) == 2
    assert events[0]["status"] == "reported" and events[0]["model"] == "unsloth/Qwen3-32B-bnb-4bit"
    assert events[1]["status"] == "reported" and events[1]["model"] == "unsloth/Qwen3-32B-bnb-4bit" and events[1]["adapter"] == "none"


def test_quoted_plot_prefers_local_title_over_individual_caption_decoys(monkeypatch):
    from core import figure_qa

    catalog = [
        {"page_no": i, "label": f"Figure {i}", "caption": caption, "bbox": [0, 0, 200, 100],
         "source_path": "test.pdf", "doc_id": "test"}
        for i, caption in enumerate(["Predictions during training", "Actual OFI", "Predicted OFI"], 1)
    ]
    query = "In the 'Actual vs Predicted OFI' plot, what is the x-axis label?"
    monkeypatch.setattr(figure_qa, "_render_bbox_crop_png", lambda path, page, box, dpi: bytes([page]))
    monkeypatch.setattr(figure_qa, "_recognize", lambda png: ("local", "Actual vs\nPredicted OFI" if png == b"\x01" else "OFI"))
    assert figure_qa._select(query, catalog)["figures"] == catalog[:1]
    assert figure_qa._select(query.replace("the ", "the paper's training "), catalog)["figures"] == catalog[:1]
    assert figure_qa._select(query.replace("the ", "the paper’s training "), catalog)["figures"] == catalog[:1]
    assert figure_qa._select("Figure 3 " + query, catalog)["figures"] == catalog[2:]
    monkeypatch.setattr(figure_qa, "_recognize", lambda png: ("local", "Actual vs Predicted OFI"))
    assert figure_qa._select(query, catalog)["status"] == "ambiguous"


def test_vision_error_retries_keep_model_for_every_reader(monkeypatch):
    from core import figure_reader as reader, task_scheduler
    from core.token_usage import capture_token_usage

    settings = SimpleNamespace(FIGURE_VISION_PROVIDER="gemini", LLM_CACHE_ENABLED=False)
    monkeypatch.setattr(reader, "get_run_settings", lambda: settings)
    monkeypatch.setattr(reader, "_active_gemini_vision_key", lambda cfg: "offline-test")
    monkeypatch.setattr(reader, "_gemini_vision_candidates", lambda *args, **kwargs: ["mock-model"])
    monkeypatch.setattr(reader, "_mark_vision_model_404", lambda model: None)

    def fake_post(url, **kwargs):
        status = 400 if "seed" in kwargs["json"]["generationConfig"] else 404
        return httpx.Response(status, request=httpx.Request("POST", url), json={"error": "fixture"})

    monkeypatch.setattr(reader.httpx, "post", fake_post)
    monkeypatch.setattr(task_scheduler, "make_cancellable_post", lambda client: fake_post)
    png = b"\x89PNG\r\n\x1a\n" + bytes(24)
    for read, op in [(reader.read_page_equations_latex, "equation_vision"),
                     (reader.read_scanned_page_vision, "scan_page_vision"),
                     (reader.read_table_vision, "table_vision")]:
        with capture_token_usage(None) as ledger:
            read(png, "test", mode="hybrid")
            events = ledger.drain()
        assert [(e["operation"], e["http_status"], e["model"]) for e in events] == [
            (op, 400, "mock-model"), (op, 404, "mock-model"),
        ]
