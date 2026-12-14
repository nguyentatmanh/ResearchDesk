"""Port of the 27 Python probes supplied with the 4effe42 review."""
import pytest

from agents.agent2_reader.tools.reader_pipeline import build_source_units_from_docs
from api.citations import file_sha256, pin_citation_provenance
from api.research_runs import _extract_live_pdf_targets, _match_source_catalog_id
from core.agent_executor import AgentTaskExecutor, TaskExecutionValidationError
from core.agent_protocol import AgentTask
from core.citation_audit import _verify_post_writer_prose, get_citation_audit, write_with_citation_audit
from core.coordination import AgentDecision, supervisor_evaluate_decision
from core.evidence_store import EvidenceStore
from core.graph import apply_publication_gate
from core.peer_negotiation import negotiate_peer_handoff
from core.state import EvidenceSpan, SourceUnit
from modes.cpu_min.fact_checker import CPUMinFactCheckerAgent
from modes.cpu_min.writer import CPUMinWriterAgent


ALPHA = "Model Alpha achieved 92% accuracy."
BETA = "Model Beta achieved 81% accuracy."
SOURCES = [dict(id=k, name="results.pdf", path=f"/tmp/{k}/results.pdf") for k in "AB"]
TASK = AgentTask(role="reader", objective="Read B", task_id="r", metadata={"target_doc_id": "paper-b"})
DOC = {"doc_id": "paper-a", "text": "This passage belongs only to paper A."}


def verify(sources, claims, query="What are the experimental results?"):
    s = dict(query=query, answer=" ".join(claims),
             source_units=[SourceUnit(f"u{i}", t, "paper-a", 2).to_dict() for i, t in enumerate(sources)],
             evidence_spans=[EvidenceSpan(f"e{i}", t, f"u{i}", "paper-a", 2).to_dict() for i, t in enumerate(sources)],
             claims=[dict(id=f"c{i}", text=t, evidence_ids=[f"e{i}"]) for i, t in enumerate(claims)])
    s.update(CPUMinFactCheckerAgent().run(s))
    if s.get("verification_status") == "VERIFICATION_FAILED":
        raise RuntimeError(s.get("verification_error"))
    gated, _ = apply_publication_gate(s)
    return s, write_with_citation_audit(gated, CPUMinWriterAgent().run)


@pytest.mark.parametrize("source,before,after,valid", [
    pytest.param("The model was evaluated on the training set with an accuracy of 92%.",
                 "training", "test", False),
    pytest.param("Mô hình đạt độ chính xác 92% trên tập huấn luyện.",
                 "huấn luyện", "kiểm thử", False),
    pytest.param("The experiment found a correlation between rainfall and crop yield.",
                 "correlation", "causal relationship", False),
    pytest.param("The algorithm reduced the average processing time by 15% on the validation dataset.",
                 "reduced", "increased", False),
    ("Model Alpha achieved an accuracy of 92% on the validation set.", "Alpha", "Beta", False),
    ("The model uses 12 layers.", "12", "999", False),
    ("The model uses 12 layers.", "12", "12", True),
])
def test_publication(source, before, after, valid):
    claim = source.replace(before, after)
    query = "Mô hình đạt độ chính xác bao nhiêu trên tập kiểm thử?" if after == "kiểm thử" else "What are the experimental results?"
    _, result = verify([source], [claim], query)
    assert (bool(result["verified_claims"]) and claim in result["answer"]) == valid


def test_same_page():
    _, result = verify([ALPHA, BETA], [ALPHA, BETA])
    assert {r["evidence_id"] for r in result["written_report_data"]["citation_references"]} == {"e0", "e1"}


@pytest.mark.parametrize("answer", [
    "Model Beta achieved 92% accuracy [1].",
    "Model Alpha achieved 92% accuracy [2].",
    "This algorithm was developed in Japan.",
    "Model Alpha achieved 999% accuracy [1].",
])
def test_writer(answer):
    state, _ = verify([ALPHA, BETA], [ALPHA, BETA])
    ok, _ = _verify_post_writer_prose(answer, approved_claims=state["claims"],
                                      approved_spans=state["evidence_spans"], allowed_ref_ids={1, 2})
    assert not ok


@pytest.mark.parametrize("payload", [
    {},
    {"source_units": [{}]},
    {"source_units": None},
    {"source_units": "x"},
])
def test_reader_output(payload):
    try:
        AgentTaskExecutor._validate_runner_output(TASK, payload)
    except TaskExecutionValidationError:
        return
    raise AssertionError("Reader accepted invalid output")


def test_reader_scope():
    assert not AgentTaskExecutor._build_task_state(TASK, {"retrieved_docs": [DOC]}).get("retrieved_docs")


def test_missing_page():
    units = build_source_units_from_docs([DOC], required_pdf_paths=["paper-a"], deduplicate=False)[0]
    assert units and units[0].page_no is None


def test_exact_path():
    span = dict(id="e1", doc_id="B", source_path=SOURCES[1]["path"], page_no=4, quote=ALPHA)
    targets = _extract_live_pdf_targets({}, {"evidence_spans": [span]}, SOURCES, role="summarizer")
    assert targets and targets[0]["document_id"] == "B"


def test_ambiguous_name():
    assert _match_source_catalog_id("results.pdf", SOURCES) is None


@pytest.fixture
def similar():
    prefix = "The model reached the following level of accuracy on the validation set: "
    return [dict(id=f"e{i}", doc_id="A", page_no=4, quote=prefix + v, bbox=[10, 20+i*50, 310, 40+i*50])
            for i, v in enumerate(["92%", "81%"])]


def test_shared_prefix(similar):
    targets = _extract_live_pdf_targets({}, {"evidence_spans": similar}, SOURCES, role="fact_checker")
    assert len(targets) == 2


def test_empty_writer_evidence(similar):
    targets = _extract_live_pdf_targets({"evidence_spans": similar}, {"evidence_spans": []}, SOURCES, role="writer")
    assert not targets


def test_unit_collision():
    store = EvidenceStore()
    store.add_source_units([dict(id="collision", doc_id="A", text=ALPHA, page_no=2)])
    try:
        store.add_source_units([dict(id="collision", doc_id="B", text=BETA, page_no=2)])
    except ValueError:
        assert store.sources["collision"]["text"] == ALPHA
        return
    assert len(store.sources) == 2


def test_old_unit(tmp_path):
    path = tmp_path / "paper-a.txt"
    path.write_text(ALPHA, encoding="utf-8")
    state, result = verify([ALPHA], [ALPHA])
    state["source_units"][0].update(source_path=str(path), document_sha256=file_sha256(path))
    path.write_text("Completely different content.", encoding="utf-8")
    doc = dict(name=path.name, path=str(path), id="paper-a", sha256=file_sha256(path), catalogued=True)
    trace = result["reasoning_trace"]
    pin_citation_provenance(trace, state, [doc])
    assert get_citation_audit(trace)["evidence_provenance"]["e0"]["status"] != "linked"


@pytest.mark.parametrize("policy", [
    dict(disabled_agent_handoffs=["writer"]),
    dict(handoff_budget_limits={"total": 0}),
])
def test_peer_policy(policy):
    ctx = dict(query="Revise the missing claims", source_units=[{"text": "Evidence"}], max_reflection_loops=3, **policy)
    decision = AgentDecision(source_agent="writer", action="revise_draft", target_agent="summarizer", reason="audit_gap")
    _, audit = supervisor_evaluate_decision(decision, ctx, expected_sender="writer")
    reply = negotiate_peer_handoff("writer", "summarizer", ctx, {}, reason="audit_gap")
    assert not audit["approved"] and (not reply or reply.status != "accepted")


def test_peer_page_identity(tmp_path, monkeypatch):
    paths = [str(tmp_path / f"{k}.pdf") for k in "AB"]
    for key in "AB":
        (tmp_path / f"{key}.pdf").touch()
    monkeypatch.setattr("core.tools.load_or_parse_selected_pdf",
                        lambda path: [{"page_no": 1, "text": "accuracy" if path == paths[1] else "other"}])
    ctx = dict(query="accuracy", pdf_paths=paths, source_units=[dict(doc_id="A", page_no=1, source_path=paths[0])],
               max_reflection_loops=3)
    reply = negotiate_peer_handoff("reader", "retrieval", ctx, {}, focus=("accuracy",))
    assert reply and reply.status == "accepted"
