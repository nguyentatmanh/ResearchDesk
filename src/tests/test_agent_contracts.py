import pytest

from core.agent_executor import AgentTaskExecutor as Executor, TaskExecutionValidationError
from core.agent_protocol import AgentTask


def task(role="reader", **metadata):
    return AgentTask(role=role, objective="Check latency", task_id="task-1", run_id="run-1", metadata=metadata)


def unit(path="/a/paper.pdf"):
    return {"id": "unit-1", "doc_id": "paper.pdf", "source_path": path,
            "page_no": None, "text": "Latency is 25 ms."}


def test_reader_input_isolated_even_with_colliding_names():
    state = {"retrieved_docs": [unit()], "pdf_paths": ["/a/paper.pdf", "/b/paper.pdf"],
             "handoff_budgets": {"total": 5}, "final_report": "private"}
    scoped = Executor._build_task_state(task(target_doc_id="/b/paper.pdf",
        extra_state_keys=["handoff_budgets", "final_report"]), state)
    assert scoped["pdf_paths"] == ["/b/paper.pdf"]
    assert scoped["retrieved_docs"] == []
    assert not {"handoff_budgets", "final_report"} & scoped.keys()
    unknown = Executor._build_task_state(task(target_doc_id="paper.pdf"), state)
    assert unknown["retrieved_docs"] == [] and unknown["pdf_paths"] == []
    same = Executor._build_task_state(task(target_doc_id="/a/paper.pdf"), state)
    same["retrieved_docs"][0]["text"] = "mutated"
    assert state["retrieved_docs"] == [unit()]


@pytest.mark.parametrize("extra", [
    {"final_report": "spoof"}, {"verified_claims": []}, {"role": "writer"},
    {"run_id": "other"}, {"task_id": "other"}, {"handoff_budgets": {}},
    {"status": "insufficient", "reason": "but supplied a result"},
    {"source_units": [unit("/b/paper.pdf")]}, {"source_units": [dict(unit(), page_no=True)]},
    {"source_units": [dict(unit(), bbox=[0, 0, 100, -1])]},
])
def test_invalid_or_foreign_output_cannot_commit(extra):
    with pytest.raises(TaskExecutionValidationError):
        Executor.validate_specialist_result(task(target_doc_id="/a/paper.pdf"),
            {"source_units": [unit()], **extra}, {})


def test_empty_reader_needs_reason_and_unknown_page_is_preserved():
    with pytest.raises(TaskExecutionValidationError):
        Executor._validate_runner_output(task(), {"source_units": [], "status": "insufficient"})
    result = Executor.validate_specialist_result(task(), {"source_units": []}, {})
    assert result["status"] == "insufficient" and result["reason"]
    assert Executor._validate_runner_output(task(), {"source_units": [unit()]})["source_units"][0]["page_no"] is None


def test_summarizer_cannot_bind_missing_units_or_spans():
    for payload in [
        {"claims": [{"id": "c1", "evidence_ids": ["unknown"]}], "evidence_spans": []},
        {"claims": [], "evidence_spans": [dict(unit(), source_unit_id="unknown")]},
    ]:
        with pytest.raises(TaskExecutionValidationError):
            Executor.validate_specialist_result(task("summarizer"), payload, {"source_units": [unit()]})


@pytest.mark.parametrize("ids", [("c1", "c1"), ("c1", "c3"), ("c1",)])
def test_verifier_cannot_replace_duplicate_or_omit_claims(ids):
    with pytest.raises(TaskExecutionValidationError):
        Executor.validate_specialist_result(task("fact_checker"),
            {"verified_claims": [{"id": k} for k in ids]}, {"claims": [{"id": "c1"}, {"id": "c2"}]})
