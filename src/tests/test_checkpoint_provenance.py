import asyncio
import hashlib
import os

import pytest

from api.research_runs import ResearchRunService
from core.config import RunConfig
from core.pdf_ingest import compute_file_sha256
from core.tools import clear_pdf_cache, load_or_parse_selected_pdf


def overwrite(path):
    before = path.stat()
    path.write_bytes(b"Model Beta:  81%.")
    assert path.stat().st_size == before.st_size
    os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns))


def test_cache_cannot_reuse_same_size_and_mtime(tmp_path):
    path = tmp_path / "results.txt"
    path.write_bytes(b"Model Alpha: 92%.")
    clear_pdf_cache()
    old = compute_file_sha256(path)
    assert "92%" in load_or_parse_selected_pdf(str(path))[0]["text"]
    overwrite(path)
    assert old != compute_file_sha256(path)
    assert "81%" in load_or_parse_selected_pdf(str(path))[0]["text"]


@pytest.mark.parametrize("fault", ["source_changed", "source_unavailable", "checkpoint_unverified", "input_changed"])
def test_resume_blocks_before_admission(research_db, tmp_path, fault):
    path = tmp_path / "results.txt"
    path.write_bytes(b"Model Alpha: 92%.")
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    doc = dict(id="R", name=path.name, path=str(path), sha256=sha, catalogued=True)
    research_db.save_document("R", path.name, str(path), path.stat().st_size, doc_type="txt")
    research_db.save_run(run_id="source", question="Results?", status="failed", documents=[doc])
    state = dict(query="Results?", document_scope=[doc], pdf_paths=[str(path)],
                 source_units=[dict(id="u", doc_id="R", document_sha256=sha, page_no=1, text="Model Alpha: 92%.")])
    if fault == "checkpoint_unverified":
        doc.pop("sha256")
    cfg = RunConfig.capture()
    assert research_db.save_run_checkpoint("source", 1, "reader_node", state)
    if fault == "source_unavailable":
        path.unlink()
    if fault == "source_changed":
        overwrite(path)
    if fault == "input_changed":
        cfg = cfg.with_overrides(FIGURE_OCR_LANGUAGE="other")
    with pytest.raises(ValueError, match=fault):
        asyncio.run(ResearchRunService().resume("source", config=cfg))
    assert research_db.get_latest_run_checkpoint("source")["state"]["source_units"] == state["source_units"]


def test_cache_key_does_not_depend_on_name_only(tmp_path):
    folder = tmp_path / "uploads"
    folder.mkdir()
    (folder / "samples.txt").write_text("Wrong document.", encoding="utf-8")
    assert load_or_parse_selected_pdf(str(tmp_path / "other" / "samples.txt"), root_dir=str(tmp_path)) == []


def test_commit_matches_inputs_and_invalidates_dependents():
    from core.agent_executor import AgentTaskAdapter
    from core.agent_protocol import AgentTask
    from core.checkpoint_provenance import task_fingerprint

    tasks = [AgentTask(role="reader", objective="Read", task_id="reader"),
             AgentTask(role="summarizer", objective="Summarize", task_id="summary", dependencies=("reader",))]
    state = {"query": "Accuracy?", "retrieved_docs": [{"id": "chunk_a"}]}
    commits = {t.task_id: {"commit_id": "c_" + t.task_id, "input_fingerprint": task_fingerprint(t, state)}
               for t in tasks}

    def skipped():
        return AgentTaskAdapter.to_research_tasks(tasks, committed_commits=commits, state=state).skipped_committed_ids

    assert skipped() == skipped() == ["reader", "summary"]
    state["retrieved_docs"][0]["id"] = "other"
    assert not skipped()
    state["retrieved_docs"][0]["id"] = "chunk_a"
    commits["reader"].pop("input_fingerprint")
    assert not skipped()


def test_unsigned_snapshot_is_read_only(research_db):
    research_db.save_run(run_id="old", question="Q", status="failed")
    assert research_db.save_run_checkpoint("old", 1, "reader_node", {"query": "Q"})
    with research_db.db_session() as conn:
        conn.execute("UPDATE run_checkpoints SET state_json=? WHERE run_id=?", ('{"query":"Q"}', "old"))
        conn.commit()
    assert research_db.get_latest_run_checkpoint("old")["state"] == {"query": "Q"}
    with pytest.raises(ValueError, match="checkpoint_unverified"):
        asyncio.run(ResearchRunService().resume("old"))
