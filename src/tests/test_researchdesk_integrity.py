"""Regression checks for scope, evidence identity and benchmark attribution."""

import hashlib
import json

import fitz
import httpx
import pytest

from core.citation_audit import audit_claim_citations
from core.config import RunConfig, use_run_config
from core.retrieval_scope import RetrievalScope
from core.state import compute_context_hash


def _pdf(path, text):
    with fitz.open() as pdf:
        pdf.new_page().insert_text((50, 60), text)
        pdf.save(path)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_fts_only_hits_keep_provenance_across_updates():
    from agents.agent1_retrieval.tools.fts5_search import SQLiteFTS5Searcher

    search = SQLiteFTS5Searcher()
    row = dict(id="same", doc_id="paper", text="Graph metrics and measurements.", page_no=1)
    first = dict(row, document_sha256="a" * 64, bbox=[12, 13, 50, 52])
    second = dict(row, document_sha256="b" * 64, bbox=[20, 21, 41, 42])
    try:
        search.fit([first])
        search.add_documents([second])
        hits = search.search("metrics")
        assert {h["document_sha256"]: h["bbox"] for h in hits} == {"a" * 64: first["bbox"], "b" * 64: second["bbox"]}
        search.fit([second])
        assert [h["document_sha256"] for h in search.search("metrics")] == ["b" * 64]
    finally:
        search.close()


def test_pdf_parser_keeps_short_table_label(tmp_path):
    from core.tools import load_or_parse_selected_pdf

    path = tmp_path / "table.pdf"
    _pdf(path, "Table 12. Baseline measurements and validation metrics\nSolar yield 73.2%")
    chunks = load_or_parse_selected_pdf(str(path))
    assert any("Table 12. Baseline" in c["text"] for c in chunks)


def test_equation_lookup_requires_exact_unique_label_and_preserves_domain():
    from modes.cpu_min.summarizer import _numbered_equation_candidate

    statement = "Equation (12): Ratio y = a / b with b != 0."
    unit = dict(unit_type="equation", page_no=3, doc_id="d", text=statement + " Equation (1): z = 3.",
                metadata={"equation": statement})
    assert _numbered_equation_candidate("State Equation (1)", [unit]) is None
    assert _numbered_equation_candidate("Compare Equation (12) and Equation (1)", [unit]) is None
    assert _numbered_equation_candidate("In Equation (12), what is the value of b and why?", [unit]) is None
    assert _numbered_equation_candidate("State Equation (12)", [unit, dict(unit, doc_id="d2")]) is None
    result = _numbered_equation_candidate("Phương trình (12) có điều kiện xác định gì?", [unit])
    assert result["sentence"] == "Ratio y = a / b with b != 0."
    assert result["verbatim_quote"] == statement


@pytest.mark.parametrize(("query", "source"), [
    ("Mức tiêu thụ tính bằng watt là bao nhiêu?", "The device drew 16 W at peak load."),
    ("What was the survival rate?", "The two-year survival rate was 84%."),
    ("Tốc độ quét bao nhiêu trang mỗi phút?", "The scanner supports 35 pages per minute."),
    ("What was the dosage?", "The dosage was 16 mg/kg."),
])
def test_scientific_attribute_requires_evidence_even_when_draft_mentions_it(query, source):
    from core.answerability import assess_answerability

    claim = {"text": source}
    assert not assess_answerability(query, [claim], [{"text": "Latency was 35 ms."}]).is_answerable
    assert assess_answerability(query, [claim], [claim]).is_answerable


def test_figure_cannot_substitute_other_named_methods():
    from core.figure_qa import draft_visual_answer

    state = {
        "query": "What score did Method C achieve in Figure 1?",
        "document_schema": {"figure_evidence": {"status": "matched", "figures": [{"figure_id": "fig1"}]}},
        "source_units": [{"figure_id": "fig1", "text": "Method A achieved 54% and Method B achieved 71%."}],
    }
    result = draft_visual_answer(state, mode="cpu_min")
    assert result["answer_status"] == "INSUFFICIENT_EVIDENCE" and not result["claims"]


def test_figure_delta_requires_two_compatible_measurements():
    from core.claim_semantics import caption_percentage_point_difference

    query = "Trong Hình 5, mô hình Beta hơn mô hình Alpha bao nhiêu điểm phần trăm?"
    caption = "Figure 5: Validation accuracy shows Model Alpha achieves 71% and Model Beta achieves 87%."
    span = dict(id="ev1", source_unit_id="figure:caption", quote=caption)
    result = caption_percentage_point_difference(query, span, english=False)
    assert result and "Beta cao hơn Model Alpha 16 điểm phần trăm" in result
    for conflict in (
        caption.replace("and Model", "and test accuracy shows Model"),
        caption.replace("and Model", "and precision shows Model"),
        caption.replace("Beta", "Gamma"),
        caption.replace("71%", "87%"),
        caption.replace("achieves 71%", "did not achieve 71%"),
    ):
        assert caption_percentage_point_difference(query, dict(span, quote=conflict), english=False) is None


_SCORES = (
    "| Method | Validation Accuracy (%) | Test Accuracy (%) | Test Recall (%) |\n"
    "| --- | --- | --- | --- |\n"
    "| Method A | 91 | 80 | 70 |\n"
    "| Method B | 93 | 87 | 81 |"
)


@pytest.mark.parametrize(("label", "difference"), [
    ("Test accuracy", 7), ("Validation accuracy", 2), ("Test recall", 11),
    ("Test split", None), ("Train accuracy", None),
])
def test_delta_uses_requested_column_and_unit(label, difference):
    from core.claim_semantics import infer_and_bind_derived_claim, verify_derived_claim
    from modes.cpu_min.summarizer import CPUMinSummarizerAgent

    sources = [dict(id="u", text=_SCORES, doc_id="paper", page_no=1)]
    q = f"By how many percentage points does Method B exceed Method A on {label}?"
    out = CPUMinSummarizerAgent().run(dict(query=q, answer_language="en", source_units=sources))
    if difference is None:
        assert out.get("generator_model_family") != "cpu_min_derived_calc"
    else:
        assert f"by {difference} percentage points" in out["answer"]
    for value in (2, 7, 11):
        text = f"Method B exceeds Method A by {value} percentage points on {label}."
        spec = infer_and_bind_derived_claim(text, sources)
        passed = bool(spec and verify_derived_claim(text, spec, sources)["passed"])
        assert passed is (value == difference)


def test_derived_spec_cannot_swap_entities_splits_or_values():
    from core.claim_semantics import infer_and_bind_derived_claim, verify_derived_claim

    sources = [dict(id="u", text=_SCORES)]
    text = "Method B exceeds Method A by 7 percentage points on Test accuracy (87% vs 80%)."
    spec = infer_and_bind_derived_claim(text, sources)
    assert verify_derived_claim(text, spec, sources)["passed"]
    for actual in (text.replace("Test", "Validation"), text.replace("accuracy", "recall"),
                   text.replace("Method B", "Method X"), text.replace("87% vs 80%", "80% vs 87%")):
        assert not verify_derived_claim(actual, spec, sources)["passed"]
    assert not verify_derived_claim(text, dict(spec, tolerance="oops"), sources)["passed"]
    assert not verify_derived_claim(text, {"op": "mean", "operands": []}, sources)["passed"]
    spec["operands"][0]["entity"] = "Method A"
    spec["operands"][1]["entity"] = "Method B"
    assert not verify_derived_claim(text.replace("Method B exceeds Method A", "Method A exceeds Method B"),
                                    spec, sources)["passed"]


def test_pdf_columns_distinguish_relative_change_from_percentage_points():
    from modes.cpu_min.summarizer import CPUMinSummarizerAgent

    source = "Method Validation Accuracy Test Accuracy\nModel X 60% 50%\nModel Y 63% 65%"
    unit = dict(id="u", text=source, doc_id="paper", page_no=1)
    for q, expected in (
        ("What is the relative percentage improvement of Model Y over Model X on the Test split?", "30%"),
        ("By how many percentage points does Model Y exceed Model X on the Test split?", "15 percentage points"),
    ):
        out = CPUMinSummarizerAgent().run(dict(query=q, source_units=[unit], answer_language="en"))
        assert expected in out["answer"] and "Test" in out["answer"]
        assert out["evidence_spans"][0]["quote"] == source


def test_split_question_stays_a_question_and_cannot_hide_a_claim():
    from core.verifier import review_claims
    from modes.cpu_min.summarizer import CPUMinSummarizerAgent
    from modes.cpu_min.writer import CPUMinWriterAgent

    units = [dict(id="u", text=_SCORES, doc_id="paper", page_no=1)]
    state = dict(query="Độ chính xác của Phương pháp B là bao nhiêu?", source_units=units, answer_language="vi")
    state.update(CPUMinSummarizerAgent().run(state))
    assert state.get("answer_status") == "CLARIFICATION_NEEDED"
    state.update(review_claims(state))
    assert not state["verified_claims"] and not state["rejected_claims"]
    final = CPUMinWriterAgent().run(state)
    assert "Test" in final["final_report"] and "Validation" in final["final_report"]
    assert review_claims(dict(state, answer=state["answer"] + " Method B achieved 99%."))["rejected_claims"]


@pytest.mark.parametrize("subject,other,query", [
    ("Treatment Z", "Treatment X", "Liệu pháp Z có làm giảm nhịp tim không?"),
    ("Group P", "Group Q", "What was reported for group P?"),
])
def test_short_study_labels_never_substitute_a_neighboring_group(subject, other, query):
    from modes.cpu_min.summarizer import CPUMinSummarizerAgent

    wrong = f"{other} reduced heart rate."
    target = f"{subject} did not reduce heart rate."
    agent = CPUMinSummarizerAgent()
    for source in (f"{wrong} {target}", wrong):
        out = agent.run(dict(query=query, source_units=[dict(id="u1", text=source, doc_id="paper", page_no=1)]))
        claims = " ".join(c["text"] for c in out.get("claims", []))
        assert other not in claims and other not in out["answer"]
        if target in source:
            assert target in claims


def test_comparison_filters_each_document_before_reading(tmp_path):
    from core.comparison_plan import ComparisonPlan
    from modes.cpu_min.retrieval import CPUMinRetrievalAgent

    paths = [tmp_path / f"doc{i}.pdf" for i in range(2)]
    hashes = [_pdf(p, f"Validation accuracy of the model was {75+i}%.") for i, p in enumerate(paths)]
    plan = ComparisonPlan(tuple(map(str, paths)))
    calls = []

    def reader(path, ranking):
        calls.append(path)
        return {"source_units": ranking}

    state = {"query": "Compare the validation accuracy of both papers."}
    with use_run_config(RunConfig.capture(corpus_path=str(tmp_path / "empty.jsonl"))):
        agent = CPUMinRetrievalAgent()
        try:
            state["retrieval_scope"] = RetrievalScope(document_hashes={hashes[0]}).to_state_dict()
            result = agent.run_comparison(state, plan, reader)
            assert calls == [str(paths[0])]
            assert not result["retrieved_docs"] and not result["source_units"]
            calls.clear()
            state["retrieval_scope"] = RetrievalScope(document_hashes=set(hashes)).to_state_dict()
            result = agent.run_comparison(state, plan, reader)
            assert set(calls) == set(plan.paths)
            assert {u["document_sha256"] for u in result["source_units"]} == set(hashes)
        finally:
            agent.fts5_searcher.close()


def test_printed_page_offset_never_matches_total_pages_or_prose():
    from core.retrieval_scope import build_retrieval_scope

    pool = [
        dict(id="p1", doc_id="book", page_no=1, text="See page 3\nx = 3"),
        dict(id="p2", doc_id="book", page_no=2, text="Results\nPage 2 / 3"),
        dict(id="p3", doc_id="book", page_no=3, text="Page 3 of 3\nFinal results."),
    ]
    scope = build_retrieval_scope("Theo trang 3, kết quả là gì?", pool)
    assert [c["id"] for c in scope.filter_chunks(pool)] == ["p3"]
    pool.append(dict(id="p5", doc_id="book", page_no=5, text="Caption\nTrang 3 trên 10"))
    scope = build_retrieval_scope("What is on page 3?", pool)
    assert [c["id"] for c in scope.filter_chunks(pool)] == ["p3", "p5"]


def test_parallel_scopes_do_not_share_permissions():
    from core.research_dag import merge_parallel_branch_results
    from core.retrieval_scope import merge_parallel_retrieval_scopes

    first = RetrievalScope(document_ids={"A"}, allowed_pages={"doc:A": {1}}, strict_page_scope=True)
    second = RetrievalScope(document_ids={"B"}, allowed_pages={"doc:B": {2}}, strict_page_scope=True)
    invalid = RetrievalScope(scope_valid=False, scope_error_code="document_missing")
    merged = merge_parallel_retrieval_scopes(None, [first, invalid])
    assert merged.strict_page_scope and not merged.matches({"doc_id": "A", "page_no": 2})

    def branch(name, scope, doc, page):
        row = dict(id=name, doc_id=doc, page_no=page, text=f"Evidence from {name}.")
        return name, dict(retrieval_scope=scope.to_state_dict(), retrieved_docs=[row], seen_chunks=[row])

    docs, seen, _ = merge_parallel_branch_results([
        branch("wrong", first, "B", 2), branch("right", second, "B", 2), branch("invalid", invalid, "A", 1)
    ])
    assert [d["id"] for d in docs] == ["right"]
    assert [d["id"] for d in seen] == ["right"]


def test_hash_only_parent_and_legacy_seen_chunks():
    from agents.agent1_retrieval.tools.hybrid_pipeline import scoped_seen_chunks

    parent = RetrievalScope(document_hashes={"a" * 64})
    scope = parent.narrow(RetrievalScope(document_hashes={"a" * 64}, document_ids={"alias"}))
    row = dict(id="ok", doc_id="alias", document_sha256="a" * 64, text="Verified contents.")
    foreign = dict(row, id="old", document_sha256="b" * 64)
    assert not scope.matches({"doc_id": "alias"})
    assert scoped_seen_chunks(["ok", "old", foreign], scope, [row, foreign]) == [row]
    assert scoped_seen_chunks([{"id": "ok", "text": "Unscoped"}], scope, [row]) == []


def _claim_state(source, claim, **overrides):
    from core.schemas import VerificationStatus

    sha = "a" * 64
    common = dict(doc_id="A", page_no=1, document_sha256=sha, context_hash=compute_context_hash(source, "A", 1))
    state = dict(
        query="What was the validation accuracy?", owner_id="alice", workspace_id="one",
        document_scope=[dict(sha256=sha)], source_units=[dict(common, id="u1", text=source)],
        evidence_spans=[dict(common, id="e1", source_unit_id="u1", quote=source)],
    )
    check = dict(id="c1", claim=claim, status="support", confidence=0.99, evidence_ids=["e1"])
    check.update(overrides)
    return state, dict(verified_claims=[check], verification_status=VerificationStatus.SUPPORTED.value)


@pytest.mark.parametrize("alias", ["claim_text", "text"])
def test_memory_and_audit_require_the_same_claim(tmp_path, alias):
    from core.memory_retriever import record_verified_role_memories
    from core.memory_store import AgentMemoryStore

    source = "Validation accuracy was 91.2%."
    state, update = _claim_state(source, "Validation accuracy was 99.9%.", **{alias: source})
    store = AgentMemoryStore(db_path=str(tmp_path / "mem.db"))
    with use_run_config(RunConfig.capture().with_overrides(AGENT_MEMORY_ENABLED=True)):
        assert audit_claim_citations({**state, **update})["claims"]["c1"]["status"] == "ambiguous_claim_text"
        assert not record_verified_role_memories("fact_checker", state, update, store=store)
        check = update["verified_claims"][0]
        check["claim"] = "  Validation   accuracy was 91.2%. "
        for confidence in (float("nan"), float("inf"), 1.1, "invalid"):
            check["confidence"] = confidence
            assert not record_verified_role_memories("fact_checker", state, update, store=store)
        check["confidence"] = 0.95
        assert len(record_verified_role_memories("fact_checker", state, update, store=store)) == 1


@pytest.mark.parametrize(("source", "correct", "wrong"), [
    ("Validation accuracy was 0.912 and test accuracy was 0.823.",
     "Test accuracy was 0.823.", "Test accuracy was 0.912."),
    ("Precision was 0.713 and recall was 0.867.",
     "Recall was 0.867.", "Precision was 0.867 and recall was 0.713."),
    ("Model Alpha scored 0.91 and Model Beta scored 0.82.",
     "Model Alpha scored 0.91.", "Model Alpha scored 0.82 and Model Beta scored 0.91."),
    ("Split | Accuracy\nValidation | 91.2%\nTest | 82.3%",
     "Test accuracy was 82.3%.", "Test accuracy was 91.2%."),
    ("Validation\nAccuracy: 91.2%\nTest\nAccuracy: 82.3%",
     "Test accuracy was 82.3%.", "Validation accuracy was 82.3% and test accuracy was 91.2%."),
])
def test_claim_value_must_match_its_label(source, correct, wrong):
    for text, expected in ((correct, "verified"), (wrong, "semantic_or_math_conflict")):
        state, update = _claim_state(source, text)
        assert audit_claim_citations({**state, **update})["claims"]["c1"]["status"] == expected


def test_decimal_comma_is_not_a_thousands_separator_after_zero():
    from core.claim_semantics import extract_structured_quantities

    assert [q[0] for q in extract_structured_quantities("0,912 vs 12,345")] == [0.912, 12345.0]


@pytest.mark.parametrize(("source", "fact", "expected"), [
    ("77,4%", "4%", False), ("12,345.67", "345.67", False),
    ("− 0.494", "0.494", False), ("− 0.494", "-0.494", True),
    ("4.23e-5", "4.23", False), ("accuracy 95%", "95", False),
    ("Accuracy was 77.4%.", "77.4%", True), ("score 0", 0, True),
])
def test_benchmark_matches_complete_numeric_facts(source, fact, expected):
    from eval.ablation_benchmark import _contains_expected_fact

    assert _contains_expected_fact(source, fact) is expected


def test_external_benchmark_does_not_score_invalid_fixtures_or_missing_gold(tmp_path):
    from eval.ablation_benchmark import run_ablation_benchmark

    with pytest.raises(ValueError, match="queries_file"):
        run_ablation_benchmark(pdf_dir=str(tmp_path))
    _pdf(tmp_path / "valid.pdf", "The final number of detected failures was 0 in this trial.")
    queries = tmp_path / "queries.json"
    base = dict(query="What was the number of detected failures?", selected_docs=["valid.pdf"])
    queries.write_text(json.dumps([
        dict(base, expected_fact=0), dict(base, selected_docs=["missing.pdf"], answerable=False),
        dict(base, forbidden_doc_ids=["valid"], answerable=False), base,
    ]), encoding="utf-8")
    report = run_ablation_benchmark(pdf_dir=str(tmp_path), queries_file=str(queries), experiments=["bm25_only"])
    summary = report["experiments"]["bm25_only"]
    rows = report["per_query_results"]["bm25_only"]
    assert rows[0]["task_success"] and all(row["evaluation_error"] for row in rows[1:])
    assert summary["scored_query_count"] == 1 and summary["invalid_query_count"] == 3
    assert summary["retrieval_recall_at_10"] is None and summary["ndcg_at_5"] is None
    assert summary["end_to_end_task_success"] == 1.0


def test_reranker_requires_consistent_reported_token_budgets(monkeypatch):
    from eval import benchmark_reranker_matrix as bm

    original = httpx.Client
    requests = {512: 0, 1024: 0}
    embedding_hosts = set()

    def worker(request):
        if request.url.path == "/health":
            return httpx.Response(200, json={"worker_capabilities": {
                "max_rerank_candidates": 30, "max_rerank_tokens": 1024, "supports_max_tokens": True,
            }})
        body = json.loads(request.content)
        if request.url.path == "/api/embed":
            embedding_hosts.add(request.url.host)
            return httpx.Response(200, json={
                "model": "Qwen/Qwen3-Embedding-8B", "revision": "a" * 40, "dimension": 1024,
                "embeddings": [[1.] + [0.] * 1023 for _ in body["texts"]],
            })
        n = len(body["candidates"])
        budget = body["max_tokens"]
        requests[budget] += 1
        data = dict(model="Qwen/Qwen3-Reranker-4B", revision="b" * 40,
                    scores=[1.] * n, ranked_indices=list(range(n)))
        if budget == 1024:
            data["effective_max_tokens"] = 512 if requests[budget] % 2 else 1024
        return httpx.Response(200, json=data)

    monkeypatch.setattr(bm.httpx, "Client", lambda **kw: original(transport=httpx.MockTransport(worker), **kw))
    monkeypatch.setattr(bm, "RERANK_MATRIX_CONFIGS", bm.RERANK_MATRIX_CONFIGS[3:5])
    report = bm.run_reranker_benchmark_matrix(
        mode="live", remote_url="https://rank.invalid", embedding_url="https://embed.invalid",
    )
    missing, mixed = report["reranker_matrix"]
    assert embedding_hosts == {"embed.invalid"}
    assert missing["status"] == "ineligible_token_budget_unreported"
    assert mixed["observed_reranker_max_tokens"] == [512, 1024]
    assert mixed["actual_reranker_max_tokens"] is None and not mixed["valid_for_ranking"]
    assert report["recommended_config"] is None
    assert report["embedding_dimension_comparison"][0]["dimension"] == 1024
