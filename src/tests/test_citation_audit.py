import hashlib

import pytest

from api.citations import citation_references, format_run_evidence, pin_citation_provenance
from core.citation_audit import audit_claim_citations, get_citation_audit, write_with_citation_audit
from core.state import EvidenceSpan, SourceUnit


@pytest.fixture
def source_state():
    text = "Accuracy was 17.5% as of 2026-11-18."
    return {
        "source_units": [SourceUnit("unit-a", text, "paper-a", 2).to_dict()],
        "evidence_spans": [EvidenceSpan("ev-a", text, "unit-a", "paper-a", 2).to_dict()],
        "claims": [{"id": "summary-id", "text": text, "evidence_ids": ["unit-a"]}],
        "verified_claims": [{"claim_id": "checker-id", "text": text, "status": "SUPPORT"}],
    }


def test_checked_claim_uses_exact_span_id(source_state):
    audit = audit_claim_citations(source_state)
    assert audit["claims"]["checker-id"]["evidence_ids"] == ["ev-a"]
    assert audit["unverified_evidence_count"] == 0


def test_split_reviewer_rows_keep_exact_citations_through_publication():
    from core.verifier import review_claims
    from modes.cpu_min.writer import CPUMinWriterAgent

    scores = [(10, 10), (9, 8), (9, 8), (9, 7), (10, 7), (9, 10), (9.5, 8.5)]
    rows = [f"| Reviewer {i} | 10 | {a} | {b} |" for i, (a, b) in enumerate(scores, 1)]
    header = "| Reviewer | Accuracy | Logicality | Storytelling |\n| --- | --- | --- | --- |"
    unit = SourceUnit("table", "\n".join([header, *rows]), "reviews.pdf", 6).to_dict()
    spans = [EvidenceSpan(f"ev_{i}", row, "table", "reviews.pdf", 6).to_dict()
             for i, row in enumerate(rows, 1)]
    ids = [sp["id"] for sp in spans]
    pairs = [[{"value": a}, {"value": b}] for a, b in scores]
    text = "Across all seven reviewers, the average of (Logicality minus Storytelling) scores is 1."
    claim = {"id": "avg", "text": text, "evidence_ids": ids,
             "derivation": {"op": "mean_of_diffs", "pairs": pairs}}
    state = {"query": "Across all seven reviewers, what is the average of (Logicality minus Storytelling) scores?",
             "answer": text, "answer_language": "en", "source_units": [unit],
             "evidence_spans": spans, "claims": [claim]}

    def rejecting_reviewer(batch):
        return [{"claim_id": p["claim_id"], "status": "NOT_ENOUGH_INFO", "quote": p["evidence"],
                 "confidence": 0.1, "rationale": "offline"} for p in batch]

    for reviewer in (None, rejecting_reviewer):
        merged = {**state, **review_claims(state, reviewer)}
        result = audit_claim_citations(merged)["claims"]["avg"]
        assert result["computed_value"] == 1 and result["evidence_ids"] == ids
        published = write_with_citation_audit(merged, CPUMinWriterAgent().run)
        assert text in published["answer"]
        assert published["verified_claims"][0]["evidence_ids"] == ids
        assert [sp["quote"] for sp in spans] == rows

    # Omitting rows must not be repaired from the full parent table.
    for changes in [
        {"evidence_ids": ids[3:5]},
        {"derivation": {"op": "mean_of_diffs", "pairs": [pairs[1]] * 7}},
        {"evidence_ids": ids[:-1] + [ids[0]]},
    ]:
        forced = {**claim, "status": "SUPPORT", **changes}
        result = audit_claim_citations({**state, "verified_claims": [forced]})["claims"]["avg"]
        assert result["status"] == "missing_numeric_evidence"
        assert result["evidence_ids"] == []


def test_aggregate_uses_only_audited_facts_independent_of_publication_order():
    texts = ["MobileNetV2 Aro-Val accuracy 45.63.", "MTRCNN Aro-Val accuracy 54.73.",
             "Table I Aro-Val accuracy 53.93."]
    state = {
        "source_units": [SourceUnit(f"u{i}", t, "model.pdf", 4).to_dict() for i, t in enumerate(texts)],
        "evidence_spans": [EvidenceSpan(f"e{i}", t, f"u{i}", "model.pdf", 4).to_dict()
                           for i, t in enumerate(texts)],
    }
    facts = [{"id": f"f{i}", "text": t, "status": "SUPPORT", "evidence_ids": [f"e{i}"]}
             for i, t in enumerate(texts)]
    mean = {"id": "mean", "text": "The mean of MobileNetV2 and MTRCNN Aro-Val accuracies is 50.18.",
            "status": "SUPPORT", "evidence_ids": ["e0", "e1"], "claim_type": "derived_claim"}
    diff = {"id": "diff", "text": "The difference between the Table I Aro-Val accuracy and the mean "
            "of MobileNetV2 and MTRCNN Aro-Val accuracies is 3.75.", "status": "SUPPORT",
            "evidence_ids": ["e0", "e1", "e2"], "derivation": {"op": "diff_from_mean",
            "operands": [{"value": v} for v in (53.93, 45.63, 54.73)]}}
    for order in [[diff, mean, *facts], [*facts, mean, diff]]:
        checks = audit_claim_citations({**state, "verified_claims": order})["claims"]
        assert list(checks) == [item["id"] for item in order]
        assert checks["mean"]["computed_value"] == 50.18
        assert checks["diff"]["computed_value"] == 3.75
    bad = {**facts[0], "evidence_ids": ["missing"]}
    checks = audit_claim_citations({**state, "verified_claims": [mean, diff, bad, *facts[1:]]})["claims"]
    assert checks["mean"]["status"] == checks["diff"]["status"] == "missing_numeric_evidence"


@pytest.mark.parametrize("mutation", [
    {"page_no": 1, "context_hash": ""},
    {"doc_id": "different-paper", "context_hash": ""},
    {"quote": "Accuracy was 70% as of 2026-11-18.", "context_hash": ""},
    {"context_hash": "mismatched-hash"},
])
def test_bad_source_locators_and_quotes_never_become_links(source_state, mutation):
    source_state["evidence_spans"][0].update(mutation)
    audit = audit_claim_citations(source_state)
    assert audit["unverified_evidence_count"] == 1
    assert audit["claims"]["checker-id"]["status"] == "unresolved_evidence"


def test_claim_numbers_and_dates_must_appear_in_its_own_quotes(source_state):
    unrelated = "Accuracy was 75% as of 2026-11-19."
    source_state["source_units"].append(SourceUnit("unit-b", unrelated, "paper-b", 2).to_dict())
    source_state["evidence_spans"].append(EvidenceSpan("ev-b", unrelated, "unit-b", "paper-b", 2).to_dict())
    source_state["claims"][0]["text"] = unrelated
    source_state["verified_claims"][0]["text"] = unrelated
    check = audit_claim_citations(source_state)["claims"]["checker-id"]
    assert check == {
        "status": "missing_numeric_evidence", "evidence_ids": [], "missing_values": ["2026-11-19", "75%"],
    }


def test_legacy_claim_without_links_requires_unique_verbatim_page(source_state):
    source_state["claims"] = []
    text = source_state["source_units"][0]["text"]
    source_state["verified_claims"] = [{"claim": text, "status": "support"}]
    assert audit_claim_citations(source_state)["claims"]["claim_1"]["evidence_ids"] == ["ev-a"]
    source_state["source_units"].append(SourceUnit("unit-b", text, "paper-b", 2).to_dict())
    source_state["evidence_spans"].append(EvidenceSpan("ev-b", text, "unit-b", "paper-b", 2).to_dict())
    assert audit_claim_citations(source_state)["claims"]["claim_1"]["evidence_ids"] == []


def test_raw_report_cannot_adopt_existing_span_numbering(source_state):
    result = write_with_citation_audit(source_state, lambda _: {
        "final_report": "An answer from a remote writer [1].",
        "written_report_data": {"citation_references": [{"ref_id": 43, "evidence_id": "forged"}]},
    })
    audit = get_citation_audit(result["reasoning_trace"])
    assert audit["post_writer_fallback"]["triggered"]
    assert "remote writer" not in result["final_report"]
    assert source_state["verified_claims"][0]["text"] in result["final_report"]
    assert [(r["ref_id"], r["evidence_id"]) for r in audit["references"]] == [(1, "ev-a")]


def _report_trace(source_state):
    audit = audit_claim_citations(source_state)
    audit["references"] = [{"ref_id": 1, "document_id": "paper-a", "page": 2, "evidence_id": "ev-a"}]
    return [{"action": "citation_audit", "citation_audit": audit}]


def _snapshot(path, identifier):
    version = b"Original paper"
    path.write_bytes(version)
    return {
        "id": identifier, "name": path.name, "path": str(path), "catalogued": True,
        "sha256": hashlib.sha256(version).hexdigest(),
    }


def test_document_link_is_never_reassigned_after_reupload(source_state, tmp_path):
    trace = _report_trace(source_state)
    spans = source_state["evidence_spans"]
    original = _snapshot(tmp_path / "paper-a.pdf", "old")
    replacement = {"id": "new", "name": "paper-a.pdf"}
    assert citation_references(trace, spans, [original, replacement]) == []
    pin_citation_provenance(trace, source_state, [original])
    references = citation_references(trace, spans, [original, replacement])
    assert references == [{"ref_id": 1, "document_id": "old", "page": 2, "evidence_id": "ev-a",
                           "document_sha256": original["sha256"], "quote": spans[0]["quote"],
                           "occurrence_id": spans[0]["occurrence_id"]}]
    assert format_run_evidence(spans, references)[0]["document_id"] == "old"
    assert citation_references(trace, spans, [replacement]) == []
    assert citation_references([], spans, [original]) == []


@pytest.mark.parametrize(("problem", "expected"), [
    ("changed", "source_changed"),
    ("unavailable", "source_unavailable"),
    ("duplicate name", "ambiguous_document"),
    ("duplicate unit", "unresolved_source_unit"),
    ("other title", "unresolved_document"),
])
def test_provenance_does_not_pin_uncertain_documents(source_state, tmp_path, problem, expected):
    trace = _report_trace(source_state)
    path = tmp_path / ("other.pdf" if problem == "other title" else "paper-a.pdf")
    original = _snapshot(path, "original")
    documents = [original]
    if problem == "changed":
        path.write_bytes(b"Updated paper")
    elif problem == "unavailable":
        path.unlink()
    elif problem == "duplicate name":
        nested = tmp_path / "other"
        nested.mkdir()
        documents.append(_snapshot(nested / path.name, "other"))
    elif problem == "duplicate unit":
        unit = source_state["source_units"][0]
        source_state["source_units"].append(SourceUnit(
            unit["id"], "Results. " + unit["text"], unit["doc_id"], unit["page_no"],
        ).to_dict())
    pin_citation_provenance(trace, source_state, documents)
    audit = get_citation_audit(trace)
    entry = audit["evidence_provenance"]["ev-a"]
    assert entry["status"] == expected
    assert "document" not in entry
    assert citation_references(trace, source_state["evidence_spans"], documents) == []


def test_exact_reader_path_disambiguates_same_named_sources(source_state, tmp_path):
    trace = _report_trace(source_state)
    original = _snapshot(tmp_path / "paper-a.pdf", "actual")
    nested = tmp_path / "other"
    nested.mkdir()
    other = _snapshot(nested / "paper-a.pdf", "other")
    source_state["source_units"][0]["source_path"] = original["path"]
    pin_citation_provenance(trace, source_state, [original, other])
    entry = get_citation_audit(trace)["evidence_provenance"]["ev-a"]
    assert entry["status"] == "linked"
    assert entry["document"]["id"] == "actual"
    assert "source_path" not in entry["source_unit"]


def test_adam_default_hyperparameters_flattened_unicode_minus_exponent_passes_audit():
    """Regression for live Adam run: PDF-flattened `ε = 10−8` must verify LaTeX `$\\epsilon = 10^{-8}$`."""
    quote = (
        "Good default settings for the tested machine learning problems are "
        "α = 0.001, β1 = 0.9, β2 = 0.999 and ε = 10−8."
    )
    claim = (
        "Các giá trị siêu tham số mặc định được thử nghiệm tốt cho các bài toán học máy là "
        r"tốc độ học $\alpha = 0.001$, hệ số suy giảm mô-men bậc nhất $\beta_1 = 0.9$, "
        r"hệ số suy giảm mô-men bậc hai $\beta_2 = 0.999$, và $\epsilon = 10^{-8}$."
    )
    state = {
        "query": "Giá trị siêu tham số mặc định của Adam là bao nhiêu?",
        "answer_language": "vi",
        "source_units": [SourceUnit("u_adam", quote, "adam_optimizer_2014", 2).to_dict()],
        "evidence_spans": [EvidenceSpan("ev_adam", quote, "u_adam", "adam_optimizer_2014", 2).to_dict()],
        "claims": [{"id": "claim_2", "text": claim, "evidence_ids": ["ev_adam"]}],
        "verified_claims": [{"claim_id": "claim_2", "text": claim, "status": "SUPPORT", "evidence_ids": ["ev_adam"]}],
        "rejected_claims": [],
        "retrieved_docs": [{"doc_id": "adam_optimizer_2014", "page_no": 2, "text": quote}],
    }
    audit = audit_claim_citations(state)
    assert audit["claims"]["claim_2"]["status"] == "verified"
    assert audit["claims"]["claim_2"]["evidence_ids"] == ["ev_adam"]
    assert audit["claims"]["claim_2"]["missing_values"] == []


@pytest.mark.parametrize(
    ("source_quote", "claim_text_val"),
    [
        # LIGO / DeepSeek / GraphCast / Adam real PDF extractions
        ("peak gravitational-wave strain of 1.0 × 10−21.", r"biên độ cực đại đạt $1.0 \times 10^{-21}$."),
        ("mg < 1.2 × 10−22 eV/c2.", r"khối lượng graviton $m_g < 1.2 \times 10^{-22}\text{ eV}/c^2$."),
        ("starting at 5 × 10−5 and decreasing to 5 × 10−6.", r"bắt đầu từ $5 \times 10^{-5}$ và giảm xuống $5 \times 10^{-6}$."),
        ("threshold < 10−9.", r"ngưỡng $< 10^{-9}$."),
        ("close to 1, e.g. 1 −10−8.", r"gần bằng 1, ví dụ $1 - 10^{-8}$."),
        ("step size grid 10-4 to 10-3.", r"lưới bước học từ $10^{-4}$ đến $10^{-3}$."),
        ("tolerance ε = 10-12 and p < 10–10 with lr = 10 -2.", r"dung sai $\epsilon = 10^{-12}$, $p < 10^{-10}$, và $lr = 10^{-2}$."),
        # Bidirectional e-notation <-> LaTeX powers of 10
        ("learning rate 1e-4 and weight decay 1e-08.", r"tốc độ học $10^{-4}$ và weight decay $10^{-8}$."),
        ("learning rate 2.5e-4.", r"tốc độ học $2.5 \times 10^{-4}$."),
        ("ε = 10−8 and lr = 5 × 10−5.", "Giá trị ε = 1e-8 và lr = 5e-5."),
        # LaTeX formatting variants (unicode minus, en-dash, spaced sign, explicit plus)
        (r"$\epsilon = 10^{−8}$ and $N = 10^4$.", r"$\epsilon = 10^{- 8}$ và $N = 10^{+4}$."),
        (r"$\epsilon = 10^{–8}$.", r"$\epsilon = 10^{-8}$."),
    ],
)
def test_scientific_exponent_normalization_accepts_equivalent_forms(source_quote, claim_text_val):
    from core.verifier import check_numerical_and_date_consistency

    state = {
        "source_units": [SourceUnit("u1", source_quote, "paper", 1).to_dict()],
        "evidence_spans": [EvidenceSpan("ev1", source_quote, "u1", "paper", 1).to_dict()],
        "claims": [{"id": "c1", "text": claim_text_val, "evidence_ids": ["ev1"]}],
        "verified_claims": [{"claim_id": "c1", "text": claim_text_val, "status": "SUPPORT", "evidence_ids": ["ev1"]}],
    }
    audit = audit_claim_citations(state)
    assert audit["claims"]["c1"]["status"] == "verified", f"Unexpected drop: {audit['claims']['c1']}"
    assert audit["claims"]["c1"]["missing_values"] == []

    num_ok, dates_ok, missing = check_numerical_and_date_consistency(claim_text_val, source_quote)
    assert num_ok and dates_ok and not missing


@pytest.mark.parametrize(
    ("source_quote", "bad_claim", "expected_missing_token"),
    [
        # Wrong exponent magnitude or sign
        ("Default ε = 10−8.", r"Default $\epsilon = 10^{-6}$.", "^-6"),
        ("Default ε = 10−8.", r"Default $\epsilon = 10^{8}$.", "^8"),
        ("Count is 10^8.", r"Count is $10^{-8}$.", "^-8"),
        # Subscript must never cross-match superscript
        ("Index 10_8 is fixed.", r"Power $10^{8}$ is fixed.", "^8"),
        # Wrong mantissa or sign in e-notation
        ("learning rate 2.5e-4.", "learning rate 9.9e-4.", "9.9"),
        ("learning rate 2.5e-4.", "learning rate 2.5e+4.", "^4"),
        # ISO dates, page/numeric ranges, and spaced subtraction must NEVER match powers of 10
        ("Accessed: 2025-10-09.", r"Value is $10^{-9}$.", "^-9"),
        ("Period 2021-10-11.", r"Value is $10^{-11}$.", "^-11"),
        ("See vol. 28, pp. 10–18, 2013.", r"Value is $10^{-18}$.", "^-18"),
        ("Error is around 10-20% lower.", r"Error is $10^{-20}$.", "^-20"),
        ("Trained for 10-15 epochs.", r"Rate is $10^{-15}$.", "^-15"),
        ("Difference 10 − 8 = 2.", r"Value is $10^{-8}$.", "^-8"),
        ("Difference 10 - 2 = 8.", r"Value is $10^{-2}$.", "^-2"),
        ("Interval 10-2.5 units.", r"Value is $10^{-2}$.", "^-2"),
    ],
)
def test_scientific_exponent_normalization_preserves_strict_rejection(
    source_quote, bad_claim, expected_missing_token
):
    state = {
        "source_units": [SourceUnit("u1", source_quote, "paper", 1).to_dict()],
        "evidence_spans": [EvidenceSpan("ev1", source_quote, "u1", "paper", 1).to_dict()],
        "claims": [{"id": "c1", "text": bad_claim, "evidence_ids": ["ev1"]}],
        "verified_claims": [{"claim_id": "c1", "text": bad_claim, "status": "SUPPORT", "evidence_ids": ["ev1"]}],
    }
    audit = audit_claim_citations(state)
    assert audit["claims"]["c1"]["status"] != "verified", f"Must reject {bad_claim!r} against {source_quote!r}"
    assert expected_missing_token in audit["claims"]["c1"]["missing_values"]


def test_vietnamese_zero_vector_not_misread_as_negation_while_real_negation_stays_blocked():
    from core.claim_semantics import check_sentence_entailment_guards, has_clause_negation

    adam_src = (
        "Values of β2 close to 1, required for robustness to sparse gradients, "
        "results in larger initialization bias when moment estimates are initialized as vectors of 0's."
    )
    adam_claim = (
        "Thuật toán Adam cần bước hiệu chỉnh độ lệch vì các ước lượng mô-men khởi tạo bằng "
        "vector không gây ra độ chệch (đặc biệt khi giá trị $\\beta_2$ gần bằng 1 để xử lý gradient thưa)."
    )
    assert has_clause_negation(adam_claim) is False
    ok, _, _ = check_sentence_entailment_guards(adam_claim, adam_src)
    assert ok is True

    # Real negation following "vector không" MUST still be detected as negation
    assert has_clause_negation("Các vector không có thành phần âm.") is True
    assert has_clause_negation("Ma trận không đổi qua các bước lặp.") is True


def test_negated_threshold_and_sign_flip_refutations_pass_when_grounded_and_reject_when_false():
    from core.claim_semantics import check_sentence_entailment_guards, strip_refuted_contrastive_clause
    from core.verifier import check_numerical_and_date_consistency

    src_3y = "Table 2 (3-year): High minus low: −4.14 [−8.55, 0.28], wild p = 0.1018, N = 68."
    claim_3y = (
        "Ở kỳ hạn 3 năm, hệ số tương tác high-minus-low là −4.14 điểm cơ bản "
        "với restricted wild cluster p-value là 0.1018, không đạt mức ý nghĩa thống kê p < 0.01."
    )
    assert "0.01" not in strip_refuted_contrastive_clause(claim_3y, src_3y)
    assert check_numerical_and_date_consistency(claim_3y, src_3y)[0] is True
    audit_3y = audit_claim_citations({
        "source_units": [SourceUnit("u3", src_3y, "brazil", 1).to_dict()],
        "evidence_spans": [EvidenceSpan("ev3", src_3y, "u3", "brazil", 1).to_dict()],
        "claims": [{"id": "c3", "text": claim_3y, "evidence_ids": ["ev3"]}],
        "verified_claims": [{"claim_id": "c3", "text": claim_3y, "status": "SUPPORT", "evidence_ids": ["ev3"]}],
    })
    assert audit_3y["claims"]["c3"]["status"] == "verified"

    # Adversarial: p = 0.002 IS < 0.01, so claiming "không đạt p < 0.01" must NOT strip 0.01 and must fail
    src_sig = "Table 2 (3-year): High minus low: −4.14, wild p = 0.002, N = 68."
    false_claim = "Hệ số tương tác là −4.14 với p-value là 0.002, không đạt mức ý nghĩa thống kê p < 0.01."
    assert "0.01" in strip_refuted_contrastive_clause(false_claim, src_sig)
    assert check_numerical_and_date_consistency(false_claim, src_sig)[0] is False

    # Sign-preservation negation aligned with source sign-flip ("+2.28 instead of -6.48")
    src_5y = (
        "Table 2: 5-year High minus low −6.48 [−13.38, 0.42], wild p = 0.2620, N = 60.\n"
        "The most consequential change is excluding 2020 from the five-year sample: "
        "the interaction becomes +2.28 instead of -6.48."
    )
    claim_5y = (
        "Tại kỳ hạn 5 năm, hệ số tương tác ban đầu là −6.48 (khoảng tin cậy 95% [−13.38, 0.42], "
        "wild p = 0.2620, N = 60) và không giữ nguyên dấu ổn định mà chuyển thành +2.28 khi loại bỏ năm 2020."
    )
    assert check_sentence_entailment_guards(claim_5y, src_5y)[0] is True


def test_entity_binding_metric_subclause_hyphen_initialism_and_flattened_pipe_table():
    from core.verifier import check_entity_value_binding

    # 1. BioBERT Table 8: metric-only sub-clause "MRR (M) là 51.64"
    bio_ev = (
        "| Table 8. Biomedical QA | Col_2 | Col_3 | BioBERT v1.1 |\n"
        "| --- | --- | --- | --- |\n"
        "| Datasets | Metrics | SOTA | (+ PubMed) |\n"
        "| BioASQ 5b | S | 41.33 | 46.00 |\n"
        "| | L | 56.67 | 60.00 |\n"
        "| | M | 47.24 | 51.64 |"
    )
    bio_claim = (
        "Trên tập BioASQ 5b, BioBERT v1.1 (+ PubMed) đạt kết quả "
        "Strict Accuracy (S) là 46.00, Lenient Accuracy (L) là 60.00 và MRR (M) là 51.64."
    )
    assert check_entity_value_binding(bio_claim, bio_ev)[0] is True

    # 2. LoRA Table 4: hyphenated initialism `Fine-Tuning` -> `FT`
    lora_ev = (
        "In fine-tuning experiments on GPT-3, Table 4 shows:\n"
        "Model&Method # Trainable Parameters WikiSQL\n"
        "GPT-3 (FT) 175,255.8M 73.8\n"
        "GPT-3 (LoRA) 4.7M 73.4"
    )
    lora_claim = "Theo Table 4, phương pháp Fine-Tuning toàn bộ (GPT-3 FT) yêu cầu 175,255.8M tham số huấn luyện."
    assert check_entity_value_binding(lora_claim, lora_ev)[0] is True

    # 3. Flattened single-line pipe table (FinRL Table 2) preserves paired subject "giữa TD3 và DJIA"
    fin_ev = (
        "Table 2: Portfolio performance. | 2019/01/01-2020/09/23 | TD3 | DDPG | DJIA | "
        "| --- | --- | --- | --- | "
        "| Annualized return Sharpe ratio | 21.40%; 17.61% 1.38; 1.03 | 20.34% 1.28 | 10.61% 0.48 |"
    )
    fin_claim = "Mức chênh lệch tỷ số Sharpe giữa TD3 và DJIA lần lượt là 0,90 (1,38 - 0,48) và 0,55 (1,03 - 0,48)."
    assert check_entity_value_binding(fin_claim, fin_ev)[0] is True

    # 4. Fabricated subject entity MUST still be rejected even if a metric matches
    assert check_entity_value_binding("DeepSeekFund đạt 175,255.8M tham số.", lora_ev)[0] is False


def test_multi_diff_and_row_metric_benchmark_tables_verify_accurately_and_block_errors():
    from core.claim_semantics import infer_and_bind_derived_claim, verify_derived_claim
    from core.verifier import review_claims

    # 1. FinRL multi-diff (2 percentage-point differences and 2 scalar Sharpe differences in 1 sentence)
    fin_text = (
        "Table 2: FinRL portfolio performance.\n"
        "| Metric | TD3 | DJIA |\n"
        "| --- | --- | --- |\n"
        "| Annualized return | 21.40%; 17.61% | 10.61% |\n"
        "| Sharpe ratio | 1.38; 1.03 | 0.48 |"
    )
    fin_unit = SourceUnit("u_fin", fin_text, "finrl.pdf", 8).to_dict()
    fin_span = EvidenceSpan("ev_fin", fin_text, "u_fin", "finrl.pdf", 8).to_dict()
    for good_c in (
        "Mức chênh lệch lợi nhuận hàng năm của TD3 so với DJIA là 10,79 điểm phần trăm (21,40% - 10,61%) và 7,00 điểm phần trăm (17,61% - 10,61%).",
        "Mức chênh lệch tỷ số Sharpe giữa TD3 và DJIA lần lượt là 0,90 (1,38 - 0,48) và 0,55 (1,03 - 0,48).",
    ):
        ver = review_claims({
            "query": "Chênh lệch TD3 và DJIA?",
            "answer": good_c,
            "claims": [{"id": "c1", "text": good_c, "evidence_ids": ["ev_fin"]}],
            "source_units": [fin_unit],
            "evidence_spans": [fin_span],
        })
        assert len(ver["verified_claims"]) == 1, f"Should verify: {good_c}"
        audit = audit_claim_citations({
            "source_units": [fin_unit],
            "evidence_spans": [fin_span],
            "claims": [{"id": "c1", "text": good_c, "evidence_ids": ["ev_fin"]}],
            "verified_claims": ver["verified_claims"],
        })
        assert audit["claims"]["c1"]["status"] == "verified"

    # 2. DeepSeek-R1 row-metric percentage table + multi-line header + scalar/rating/pp differences
    ds_text = (
        "Table 8 | Comparison.\n"
        "Benchmark (Metric)\nOpenAI DeepSeek\no1-1217 R1\n"
        "LiveCodeBench (Pass@1-COT) 63.4 65.9\n"
        "Codeforces (Percentile) 96.6 96.3\n"
        "Codeforces (Rating) 2061 2029\n"
        "AMC 12 2024: OpenAI o1-1217 141.0, DeepSeek R1 143.7"
    )
    ds_unit = SourceUnit("u_ds", ds_text, "deepseek.pdf", 41).to_dict()
    ds_span = EvidenceSpan("ev_ds", ds_text, "u_ds", "deepseek.pdf", 41).to_dict()
    for good_ds in (
        "Trên chuẩn AMC 12 2024, DeepSeek-R1 đạt điểm trung bình 143.7, vượt qua OpenAI-o1-1217 (đạt 141.0) với khoảng cách +2.7 điểm.",
        "Trên chuẩn LiveCodeBench (Pass@1-COT), DeepSeek-R1 đạt 65.9%, vượt hơn mức 63.4% của OpenAI-o1-1217 (+2.5 điểm phần trăm).",
        "Trên chuẩn Codeforces, DeepSeek-R1 đạt percentile 96.3% và rating 2029, thấp hơn OpenAI-o1-1217 với percentile 96.6% và rating 2061 (thấp hơn 0.3 điểm phần trăm và 32 điểm rating).",
    ):
        ver = review_claims({
            "query": "So sánh DeepSeek-R1 và OpenAI-o1-1217",
            "answer": good_ds,
            "claims": [{"id": "c1", "text": good_ds, "evidence_ids": ["ev_ds"]}],
            "source_units": [ds_unit],
            "evidence_spans": [ds_span],
        })
        assert len(ver["verified_claims"]) == 1, f"Should verify: {good_ds}"

    # 3. Strict soundness: wrong unit (% instead of pp), wrong arithmetic, reversed numeric direction, and cross-split MUST fail!
    for bad_c in (
        "Trên chuẩn LiveCodeBench (Pass@1-COT), DeepSeek-R1 đạt 65.9%, vượt hơn mức 63.4% của OpenAI-o1-1217 (+2.5%).",
        "Trên chuẩn AMC 12 2024, DeepSeek-R1 đạt 143.7, vượt qua OpenAI-o1-1217 (đạt 141.0) với khoảng cách +9.9 điểm.",
        "Trên chuẩn AMC 12 2024, DeepSeek-R1 đạt 143.7, thấp hơn OpenAI-o1-1217 (đạt 141.0) 2.7 điểm.",
    ):
        d = infer_and_bind_derived_claim(bad_c, [ds_span])
        assert d is None or not verify_derived_claim(bad_c, d, [ds_span]).get("passed"), f"Must reject: {bad_c}"

    cross_split_span = EvidenceSpan(
        "ev_cs",
        "Method A = 81% (Validation), Method B = 92% (Test).",
        "u_cs",
        "split.pdf",
        1,
    ).to_dict()
    bad_cs = "Chênh lệch giữa Method B (92%) và Method A (81%) là 11 điểm phần trăm."
    d_cs = infer_and_bind_derived_claim(bad_cs, [cross_split_span])
    assert d_cs is None or not verify_derived_claim(bad_cs, d_cs, [cross_split_span]).get("passed")


def test_wave58_equation_bbox_locator_and_oversized_chunk_region_filter(tmp_path):
    import fitz
    from core.pdf_ingest import compute_file_sha256, locate_equation_bbox_on_page
    from core.pdf_targets import pdf_target_fields

    pdf_path = tmp_path / "eq_demo.pdf"
    doc = fitz.open()
    page = doc.new_page(width=540, height=765)
    page.insert_text((290, 265), "Standard Scaler formula:", fontsize=10)
    page.insert_text((310, 290), "Z = (X - u) / s", fontsize=11)
    page.insert_text((465, 290), "(5)", fontsize=10)
    page.insert_text((290, 325), "X is original value, u is mean", fontsize=10)
    doc.save(pdf_path)
    doc.close()

    sha = compute_file_sha256(pdf_path)
    quote = "Standard Scaler Z (5): $$Z = \\frac{(X - \\mu)}{\\sigma}$$ (X is original value)"
    box = locate_equation_bbox_on_page(pdf_path, sha, 1, quote)
    assert box is not None
    assert 250 <= box[1] <= 295 and (box[3] - box[1]) <= 95

    doc_rec = {"id": "doc_eq", "name": "eq_demo.pdf", "path": str(pdf_path), "sha256": sha, "catalogued": True}
    fields = pdf_target_fields({"id": "vis_eq_doc_eq_p1_1", "quote": quote}, doc_rec, 1)
    assert fields.get("region_verified") is True
    assert fields.get("unit_type") == "equation"
    assert isinstance(fields.get("pdfjs_region"), dict)

    # Oversized chunk bbox (> 300pt tall) must NEVER be emitted as a raw region hint
    spans = [
        {"id": "ev_big", "doc_id": "doc_eq", "page_no": 1, "quote": "Standard Scaler formula:", "bbox": [50.0, 40.0, 490.0, 660.0]},
        {"id": "ev_eq", "source_unit_id": "vis_eq_doc_eq_p1_1", "doc_id": "doc_eq", "page_no": 1, "quote": quote},
    ]
    formatted = format_run_evidence(spans, [], documents=[doc_rec])
    assert formatted[0]["regions"] == []
    assert formatted[1].get("region_verified") is True
    assert formatted[1].get("unit_type") == "equation"
    assert len(formatted[1]["regions"]) == 1

    # Trace hydration: hydrates unverified equation target AND purges misaligned unverified prose chunk bbox
    from api.citations import hydrate_trace_pdf_targets
    traces = [
        {
            "agent": "reader",
            "action": "vision_equation_reading",
            "live_pdf_snapshot": {
                "targets": [
                    {
                        "page": 1,
                        "document_id": "doc_eq",
                        "source_unit_id": "vis_eq_doc_eq_p1_1",
                        "unit_type": "text",
                        "extraction_method": "equation_latex_ocr",
                        "quote": quote,
                        "bbox": None,
                    },
                    {
                        "page": 1,
                        "document_id": "doc_eq",
                        "unit_type": "text",
                        "quote": "Standard Scaler formula: Z = (X - u) / s",
                        "bbox": [40.0, 20.0, 480.0, 80.0],  # misaligned! actual text is at y~265..290
                    },
                    {
                        "page": 1,
                        "document_id": "doc_eq",
                        "unit_type": "text",
                        "quote": "Standard Scaler formula: Z = (X - u) / s",
                        "bbox": [280.0, 250.0, 490.0, 310.0],  # aligned! must be preserved
                    },
                ]
            },
        }
    ]
    hydrated = hydrate_trace_pdf_targets(traces, [doc_rec])
    ht = hydrated[0]["live_pdf_snapshot"]["targets"]
    assert ht[0].get("region_verified") is True
    assert ht[0].get("unit_type") == "equation"
    assert isinstance(ht[0].get("pdfjs_region"), dict)
    assert "bbox" not in ht[1]  # misaligned unverified bbox purged
    assert ht[2].get("bbox") == [280.0, 250.0, 490.0, 310.0]  # aligned bbox kept
