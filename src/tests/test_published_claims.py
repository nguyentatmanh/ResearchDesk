import pytest

from core.citation_audit import _verify_post_writer_prose, write_with_citation_audit
from core.state import EvidenceSpan, SourceUnit
from modes.cpu_min.writer import CPUMinWriterAgent


@pytest.fixture
def state():
    texts = ["Model Alpha achieved 92% accuracy.", "Model Beta achieved 81% accuracy."]
    return dict(query="Which model?", answer_language="en",
                source_units=[SourceUnit(f"u{i}", t, "paper", 4).to_dict() for i, t in enumerate(texts)],
                evidence_spans=[EvidenceSpan(f"s{i}", t, f"u{i}", "paper", 4).to_dict() for i, t in enumerate(texts)],
                verified_claims=[dict(claim_id=f"c{i}", text=t, status="SUPPORT", evidence_ids=[f"s{i}"])
                                 for i, t in enumerate(texts)])


@pytest.mark.parametrize("text,ok", [
    ("Model Alpha achieved 92% accuracy [1]. Model Beta achieved 81% accuracy [2].", True),
    ("Model Alpha achieved 92% accuracy. [1]\n\nModel Beta achieved 81% accuracy. [2]", True),
    ("Model Beta achieved 92% accuracy [2].", False),
    ("Model Beta achieved 81% accuracy [1].", False),
    ("Model Alpha achieved 92% accuracy [1]. In Japan.", False),
    ("# Japan [1]", False),
    ("| Beta | 92% [1] |", False),
    ("Model Alpha achieved 92% accuracy. [1]\n```text\nBeta 92% [1]\n```", False),
    ("Model Alpha achieved 92% accuracy. [1] [2]", False),
])
def test_link_each_fact_to_refs(state, text, ok):
    verified, _ = _verify_post_writer_prose(text, approved_claims=state["verified_claims"],
                                            approved_spans=state["evidence_spans"], allowed_ref_ids={1, 2})
    assert verified is ok


@pytest.mark.parametrize("surface", ["answer", "short_answer", "final_report"])
def test_only_audited_surfaces_can_be_published(state, surface):
    def corrupt(data):
        result = CPUMinWriterAgent().run(data)
        if surface == "final_report":
            result[surface] += "\nThe study was conducted in Japan."
        else:
            result["written_report_data"][surface] = "The study was conducted in Japan."
        return result

    result = write_with_citation_audit(state, corrupt)
    for key in ("answer", "short_answer", "final_report", "written_report_data"):
        assert "Japan" not in str(result[key])
    assert set(result["written_report_data"]["answer"].splitlines()) >= {
        "Model Alpha achieved 92% accuracy. [1]", "Model Beta achieved 81% accuracy. [2]",
    }


def test_recheck_remaining_claim_after_replacement(state, tmp_path):
    from api.citations import file_sha256, pin_citation_provenance, republish_valid_claims
    docs = []
    for i in range(2):
        path = tmp_path / f"p{i}.txt"
        path.write_text(state["source_units"][i]["text"], encoding="utf-8")
        doc = dict(id=f"d{i}", path=str(path), name=path.name, sha256=file_sha256(path), catalogued=True)
        docs.append(doc)
        state["source_units"][i].update(source_path=doc["path"], document_sha256=doc["sha256"])
    result = write_with_citation_audit(state, CPUMinWriterAgent().run)
    path.write_text("Updated.", encoding="utf-8")
    pin_citation_provenance(result["reasoning_trace"], state, docs)
    revised = republish_valid_claims(result["reasoning_trace"], state, docs)
    assert revised["verification_status"] == "PARTIAL_EVIDENCE"
    assert "Alpha" in revised["answer"] and "Beta" not in revised["answer"]
    assert len(revised["verified_claims"]) == len(revised["evidence_spans"]) == 1
