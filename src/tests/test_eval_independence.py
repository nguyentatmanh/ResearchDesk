"""PR 00. These labels are provided by the evaluator, never by the graph."""
import json

import pytest

from eval.metrics import evaluate_single_prediction
from eval.run_benchmark import _summarize_records, load_benchmark, run_mode_evaluation
from eval.three_layer_evaluator import audit_citation_regions, compute_bbox_iou


TRAIN = "Mô hình đạt độ chính xác 92% trên tập huấn luyện."
TEST = TRAIN.replace("huấn luyện", "kiểm thử")
SHA = "a" * 64


@pytest.mark.parametrize("published,expected", [(TRAIN, 1), (TEST, 0), ("Khác.", None)])
def test_published_answer_with_external_labels(published, expected):
    labels = {"answer_labels": [{"text": TRAIN, "supported": True}, {"text": TEST, "supported": False}]}
    state = {
        "answer": TRAIN, "final_report": published + " [1]",
        "source_units": [{"id": "u1", "text": TRAIN, "doc_id": "a", "page_no": 1}],
        "claims": [{"id": "c1", "text": TRAIN}], "fact_check_label": "support",
    }
    scored = evaluate_single_prediction(labels, state, 0.1)
    assert scored["groundedness"] == expected
    assert scored["legacy"]["groundedness"] == 1.0
    assert scored["hallucination_rate"] == (None if expected is None else 1 - expected)
    assert evaluate_single_prediction({}, state, 0.1)["groundedness"] is None


def region(box, **kw):
    return {"sha256": SHA, "page": 2, "bbox": box, **kw}


def test_full_page_is_not_two_hits():
    boxes = [region([1, 1, 6, 6]), region([20, 20, 30, 30])]
    big = audit_citation_regions([region([0, 0, 100, 100])], boxes)
    assert (big["region_precision"], big["region_recall"], big["region_iou"]) == (0, 0, 0.005)
    assert big["legacy"]["region_precision"] == big["legacy"]["region_recall"] == 1
    assert not big["passed"]
    assert audit_citation_regions(boxes[::-1], boxes)["region_iou"] == 1
    assert audit_citation_regions(boxes[:1], boxes)["region_iou"] == 0.5
    assert audit_citation_regions(boxes, boxes[:1])["region_iou"] == 0.5
    assert audit_citation_regions(boxes[:1] * 2, boxes)["region_iou"] == 0.5


def test_global_assignment_beats_greedy():
    gold = [region([0, 0, 10, 10]), region([4, 0, 14, 10])]
    pred = [region([1, 0, 11, 10]), region([0, 0, 8, 10])]
    result = audit_citation_regions(pred, gold)
    assert result["region_iou"] == pytest.approx((7 / 13 + 0.8) / 2, abs=0.0001)
    assert result["hit_at_0_5"] == 1


@pytest.mark.parametrize("diff", [
    {"sha256": "b" * 64}, {"sha256": ""}, {"page": 1}, {"page": None},
    {"bbox": [1, 1, float("inf"), 5]}, {"bbox": ["bad", 1, 5, 5]}, {"bbox": []},
])
def test_invalid_regions_are_misses(diff):
    gold = region([1, 1, 5, 5])
    assert audit_citation_regions([{**gold, **diff}], [gold])["region_iou"] == 0
    assert compute_bbox_iou(None, None) == (0, 0)


def test_ranked_recall_and_wrong_version():
    target = {"document": "B/paper.pdf", "sha256": SHA, "page": 1, "passage": TRAIN}
    item = {"doc_id": "B/paper", "page_no": 1, "document_sha256": SHA, "text": TRAIN}
    distractor = {**item, "doc_id": "A/paper"}
    state = {"seen_chunks": [item], "retrieved_docs": [distractor] * 5 + [item]}
    score = evaluate_single_prediction({"gold_sources": [target]}, state, 1)
    assert score["recall_at_5"] == 0 and score["recall_at_10"] == 1
    state["retrieved_docs"] = [{**item, "document_sha256": "b" * 64}]
    assert evaluate_single_prediction({"gold_sources": [target]}, state, 1)["retrieval_recall"] == 0


def test_citation_must_support_its_own_sentence_and_version():
    spans = [{"id": k, "quote": q, "doc_id": k, "page_no": 1, "document_sha256": SHA}
             for k, q in (("A", TRAIN), ("B", TEST))]
    gold = [{"document": sp["doc_id"], "page": 1, "passage": sp["quote"],
             "sentence": sp["quote"], "sha256": SHA} for sp in spans]
    refs = [dict(sp, ref_id=i, evidence_id=sp["id"]) for i, sp in enumerate(spans, 1)]
    state = {"evidence_spans": spans, "written_report_data": {"citation_references": refs}}
    def score():
        return evaluate_single_prediction({"gold_sources": gold}, state, 0.1)["citation_f1"]
    state["answer"] = f"{TRAIN} [1] {TEST} [2]"
    assert score() == 1
    refs[0]["document_sha256"] = "b" * 64
    assert score() == 0.5
    refs[0]["document_sha256"] = SHA
    state["answer"] = f"{TRAIN} [2] {TEST} [1]"
    assert score() == 0


def test_refuse_everything_is_not_perfect():
    rows = [evaluate_single_prediction({"is_unanswerable": value},
            {"answer_status": "INSUFFICIENT_EVIDENCE", "answer": "Chưa đủ bằng chứng."}, 0.2)
            for value in (True, False)]
    report = _summarize_records(rows)
    assert report["answer_coverage"] == 0 and report["scorable"]["groundedness"] == 0
    assert report["false_refusal_rate"] == report["correct_refusal_rate"] == 1


def test_errors_count_and_inputs_are_blind(tmp_path, monkeypatch):
    from core import graph
    calls = []
    class FakeGraph:
        def invoke(self, inputs):
            assert set(inputs) == {"query", "pdf_paths", "pdf_path", "retry_count"}
            raise TimeoutError
    def build(mode, **options):
        calls.append(options)
        return FakeGraph()
    monkeypatch.setattr(graph, "build_research_rag_graph", build)
    questions = [{"id": 1, "question": "?", "documents": ["a.pdf"], "gold_answer": "secret"}]
    path = tmp_path / "predictions.jsonl"
    report = run_mode_evaluation("cpu_min", questions, tmp_path, cache_regime="cold",
                                 supervisor_mode="hybrid_p2p", parallel_policy="AUTO", predictions_path=path)
    assert all(not c["auto_scout"] and c["parallel_retrieval"] is None and
               c["supervisor_mode"] == "hybrid_p2p" for c in calls)
    assert report["num_questions"] == len(report["records"]) == 1
    assert report["scored_questions"] == 0 and report["answer_coverage"] == 0
    assert json.loads(path.read_text(encoding="utf-8"))["error"] == "TimeoutError"
    assert "secret" not in path.read_text(encoding="utf-8")


def test_legacy_dataset_is_not_blind():
    rows = load_benchmark()
    assert len(rows) == 120 and all(row["dataset_kind"] == "page_hinted" for row in rows)
