import pytest

from core.answerability import assess_answerability
from core.verifier import deterministic_verify_claims, review_claims

TRAIN = "Model Alpha achieved 92% accuracy on the training set."
TEST = "Model Alpha achieved 92% accuracy on the test set."


def check(claim, source, ids=("u1",)):
    verified, rejected, _ = deterministic_verify_claims(
        [{"id": "c", "text": claim, "evidence_ids": list(ids)}],
        [{"id": "u1", "doc_id": "A", "text": source}, {"id": "u2", "doc_id": "B", "text": TEST}],
    )
    return (verified or rejected)[0]["status"]


@pytest.mark.parametrize("claim,source,expected", [
    (TEST, TRAIN, "NOT_ENOUGH_INFO"),
    (TEST, TRAIN + " " + TEST.replace("92%", "81%"), "CONTRADICT"),
    (TEST, TEST, "SUPPORT"),
    ("Model Alpha reached 92% accuracy on the test set.", TEST, "SUPPORT"),
    ("Mô hình đạt độ chính xác 92% trên tập kiểm thử.",
     "Mô hình đạt độ chính xác 92% trên tập huấn luyện.", "NOT_ENOUGH_INFO"),
    ("Rainfall causes crop yields to increase.", "Rainfall correlates with increased crop yields.", "NOT_ENOUGH_INFO"),
    ("The algorithm increased average latency by 15%.", "The algorithm reduced average latency by 15%.", "CONTRADICT"),
    ("Thuật toán tăng thời gian chạy 15%.", "Thuật toán giảm thời gian chạy 15%.", "CONTRADICT"),
    ("Model Alpha achieved 92% recall.", "Model Alpha achieved 92% precision.", "NOT_ENOUGH_INFO"),
    ("Model Beta achieved 92% accuracy.", "Model Alpha achieved 92% accuracy. Model Beta achieved 81% accuracy.", "CONTRADICT"),
    ("The model improved by 11%.", "The model improved by 11 percentage points.", "CONTRADICT"),
])
def test_scientific_conditions(claim, source, expected):
    assert check(claim, source) == expected


@pytest.mark.parametrize("ids", [("fake",), ("u2", "fake")])
def test_bad_id_cannot_authorize_another_unit(ids):
    assert check(TEST, TRAIN, ids) == "NOT_ENOUGH_INFO"


def test_explicit_split_in_question():
    result = assess_answerability("What accuracy did Model Alpha achieve on the test set?",
                                  [{"claim_text": TRAIN}], [{"text": TRAIN}])
    assert not result.is_answerable and "test" in result.missing_conditions


@pytest.mark.parametrize("defect", ["wrong_split", "extra_id", "missing_id", "invalid_id"])
def test_external_nli_scoped(defect):
    seen = []
    source = TRAIN if defect == "wrong_split" else TEST

    def judge(pairs):
        seen.extend(pairs)
        row = dict(claim_id="c", status="SUPPORT", quote=source)
        return {"missing_id": [], "extra_id": [row, dict(row, claim_id="unknown")]}.get(defect, [row])

    result = review_claims(
        {"answer": TEST, "claims": [dict(id="c", text=TEST, evidence_ids=["bad" if defect == "invalid_id" else "u1"])],
         "source_units": [dict(id="u1", text=source, doc_id="A", page_no=1),
                          dict(id="u2", text=TEST, doc_id="B", page_no=2)]}, judge)
    assert not result["verified_claims"]
    if defect == "invalid_id":
        assert not seen
