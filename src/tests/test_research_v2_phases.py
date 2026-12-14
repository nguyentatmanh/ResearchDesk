"""
Research V2 Hardening & Multi-Agent Autonomy Test Suite (Phases 1–5).
Covers strict scoped retrieval, scanned-vs-corrupt PDF classification, per-PDF reader coverage,
atomic DAG budget/verification lifecycle, hard Writer Publication Gate, TaskProposal + AgentTaskExecutor,
idempotent mid-replan interrupt/resume, and controlled concurrency.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import fitz
import pytest

from agents.agent1_retrieval.tools.semantic_pipeline import (
    DocExtractionStatus,
    resolve_scoped_retrieval_pool,
)
from core.agent_decisions import decide_retrieval
from modes.cpu_max.retrieval import CPUMaxRetrievalAgent
from modes.cpu_min.retrieval import CPUMinRetrievalAgent
from modes.gemini.retrieval import GeminiRetrievalAgent
from modes.gpu_finetune.retrieval import GPUFinetuneRetrievalAgent
from modes.gpu_max.retrieval import GPUMaxRetrievalAgent
from modes.hybrid.retrieval import HybridRetrievalAgent


def _make_text_pdf(path: Path, text: str) -> Path:
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((72, 72), text)
    doc.save(str(path))
    doc.close()
    return path


def _make_scanned_pdf(path: Path) -> Path:
    """Creates a valid PDF page with vector drawing/raster content and zero text layer."""
    doc = fitz.open()
    page = doc.new_page()
    page.draw_rect(fitz.Rect(50, 50, 200, 150), color=(0, 0, 0), fill=(0.8, 0.8, 0.8))
    doc.save(str(path))
    doc.close()
    return path


def _make_corrupt_pdf(path: Path) -> Path:
    path.write_bytes(b"NOT A VALID PDF FILE %%% CORRUPTED")
    return path


def _seed_global_corpus(agent: Any, marker_text: str) -> None:
    doc = {
        "id": "global_leak_chunk_1",
        "chunk_id": "global_leak_chunk_1",
        "doc_id": "GlobalCorpusSecret",
        "title": "GlobalCorpusSecret",
        "page_no": 1,
        "text": marker_text,
        "content": marker_text,
        "source_path": "/global/secret_corpus.pdf",
    }
    agent.corpus_docs = [doc]
    agent.fts5_searcher.fit([doc])
    agent.bm25_fallback.fit([doc])


# =============================================================================
# Phase 1: Strict Retrieval Scope Integrity & Scanned vs Corrupt Classification
# =============================================================================


@pytest.mark.parametrize(
    "mode_name,agent_factory",
    [
        ("cpu_min", lambda: CPUMinRetrievalAgent()),
        ("cpu_max", lambda: CPUMaxRetrievalAgent()),
        ("gemini", lambda: GeminiRetrievalAgent()),
        ("gpu_finetune", lambda: GPUFinetuneRetrievalAgent(enable_dense=False, enable_rerank=False)),
        ("gpu_max", lambda: GPUMaxRetrievalAgent()),
        ("hybrid", lambda: HybridRetrievalAgent(enable_dense=False, enable_rerank=False)),
    ],
)
def test_phase1_all_six_modes_never_leak_global_corpus_when_pdf_unextracted(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    mode_name: str,
    agent_factory: Any,
):
    corrupt_pdf = _make_corrupt_pdf(tmp_path / f"broken_{mode_name}.pdf")
    agent = agent_factory()
    sentinel = "UNIQUE_GLOBAL_SENTINEL_XZ991 Transformer BLEU 28.4"
    _seed_global_corpus(agent, sentinel)

    # Prevent external network calls during offline unit tests
    if mode_name == "hybrid":
        monkeypatch.setattr(
            "modes.hybrid.retrieval.probe_all_capabilities",
            lambda: {
                "gemini": {"online": False},
                "kaggle_gpu": {"online": False},
                "ollama": {"online": False},
            },
        )
    if mode_name in {"gpu_finetune", "gpu_max"}:
        monkeypatch.setattr(agent.settings, "REMOTE_INFERENCE_URL", "")
    if mode_name == "gemini":
        monkeypatch.setattr(agent.settings, "GEMINI_DENSE_ENABLED", False)

    state = {
        "query": "UNIQUE_GLOBAL_SENTINEL_XZ991 BLEU score",
        "pdf_path": str(corrupt_pdf),
        "pdf_paths": [str(corrupt_pdf)],
        "retry_count": 0,
        "top_k": 5,
    }
    out = agent.run(state)

    assert out["retrieved_docs"] == [], f"{mode_name} leaked global corpus docs!"
    scope = (out.get("document_schema") or {}).get("retrieval_scope") or {}
    assert scope.get("is_pdf_scoped") is True
    assert scope.get("scope_violation_blocked") is True
    assert scope.get("retrieval_status") == "DOCUMENT_PARSE_FAILED"
    assert len(scope.get("failed_pdfs") or []) == 1
    assert scope.get("doc_statuses")[0]["status"] == DocExtractionStatus.PARSE_ERROR.value


def test_phase1_scanned_pdf_classified_as_ocr_required_and_routes_to_reader(tmp_path: Path):
    scanned_pdf = _make_scanned_pdf(tmp_path / "scanned_report.pdf")
    scope = resolve_scoped_retrieval_pool(
        [str(scanned_pdf)],
        global_fts=None,
        global_bm25=None,
        global_pool=[{"id": "g1", "text": "Global text"}],
        loader=lambda _p: [],  # Simulate native text extraction yielding zero text chunks
        include_figures=False,
    )
    assert scope["scope_violation_blocked"] is True
    assert scope["active_pool"] == []
    assert scope["retrieval_status"] == "NO_TEXT_CHUNKS_NEED_READER_FALLBACK"
    assert scope["failed_pdfs"] == []
    assert len(scope["ocr_required_pdfs"]) == 1
    assert scope["doc_statuses"][0]["status"] == DocExtractionStatus.OCR_REQUIRED.value

    # Verify decide_retrieval routes scanned PDF to Reader/OCR rather than Scout or erroring
    decision = decide_retrieval(
        state={"query": "Read scanned table", "pdf_paths": [str(scanned_pdf)], "allow_scout_handoff": True},
        update={
            "retrieved_docs": [],
            "no_new_evidence": True,
            "document_schema": {"retrieval_scope": {
                "is_pdf_scoped": True,
                "scope_violation_blocked": True,
                "retrieval_status": scope["retrieval_status"],
                "ocr_required_pdfs": scope["ocr_required_pdfs"],
                "failed_pdfs": [],
            }},
        },
    )
    assert decision.action == "proceed"
    assert decision.target_agent == "reader"
    assert decision.reason == "ocr_fallback_required"


def test_phase1_mixed_batch_preserves_valid_docs_and_tracks_ocr_and_parse_errors(tmp_path: Path):
    good_pdf = _make_text_pdf(tmp_path / "good.pdf", "Deep learning achieves 94.2% accuracy on Dataset Alpha.")
    scanned_pdf = _make_scanned_pdf(tmp_path / "scan.pdf")
    corrupt_pdf = _make_corrupt_pdf(tmp_path / "corrupt.pdf")

    # 1. Valid + Scanned -> SCOPED_PARTIAL_OCR_PENDING, zero failed_pdfs
    scope_ocr = resolve_scoped_retrieval_pool(
        [str(good_pdf), str(scanned_pdf)],
        global_fts=None,
        global_bm25=None,
        global_pool=[{"id": "g1", "text": "Global fallback forbidden"}],
        loader=lambda p: (
            [{"id": "good_c1", "doc_id": "good", "page_no": 1, "text": "94.2% accuracy", "source_path": p}]
            if p == str(good_pdf)
            else []
        ),
        include_figures=False,
    )
    assert scope_ocr["scope_violation_blocked"] is False
    assert scope_ocr["retrieval_status"] == "SCOPED_PARTIAL_OCR_PENDING"
    assert scope_ocr["partial_failure"] is False
    assert scope_ocr["failed_pdfs"] == []
    assert len(scope_ocr["ocr_required_pdfs"]) == 1
    assert len(scope_ocr["active_pool"]) == 1
    assert scope_ocr["active_pool"][0]["id"] == "good_c1"

    # 2. Valid + Corrupt -> SCOPED_PARTIAL_FAILURE, valid chunks preserved
    scope_partial = resolve_scoped_retrieval_pool(
        [str(good_pdf), str(corrupt_pdf)],
        global_fts=None,
        global_bm25=None,
        global_pool=[{"id": "g1", "text": "Global fallback forbidden"}],
        loader=lambda p: (
            [{"id": "good_c1", "doc_id": "good", "page_no": 1, "text": "94.2% accuracy", "source_path": p}]
            if p == str(good_pdf)
            else []
        ),
        include_figures=False,
    )
    assert scope_partial["scope_violation_blocked"] is False
    assert scope_partial["retrieval_status"] == "SCOPED_PARTIAL_FAILURE"
    assert scope_partial["partial_failure"] is True
    assert len(scope_partial["failed_pdfs"]) == 1
    assert scope_partial["failed_pdfs"][0]["status"] == DocExtractionStatus.PARSE_ERROR.value
    assert len(scope_partial["active_pool"]) == 1


# =============================================================================
# Phase 2: Reader Per-PDF Coverage, Identity Priority & Coverage Separation
# =============================================================================


@pytest.mark.parametrize(
    "reader_cls",
    ["CPUMinReaderAgent", "CPUMaxReaderAgent", "GeminiReaderAgent", "GPUFinetuneReaderAgent", "GPUMaxReaderAgent"],
)
def test_phase2_all_five_readers_cover_uncovered_sibling_pdfs_when_only_one_retrieved(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    reader_cls: str,
):
    from modes.cpu_max.reader import CPUMaxReaderAgent
    from modes.cpu_min.reader import CPUMinReaderAgent
    from modes.gemini.reader import GeminiReaderAgent
    from modes.gpu_finetune.reader import GPUFinetuneReaderAgent
    from modes.gpu_max.reader import GPUMaxReaderAgent
    from core.tools import clear_pdf_cache

    clear_pdf_cache()
    cls_map = {
        "CPUMinReaderAgent": CPUMinReaderAgent,
        "CPUMaxReaderAgent": CPUMaxReaderAgent,
        "GeminiReaderAgent": GeminiReaderAgent,
        "GPUFinetuneReaderAgent": GPUFinetuneReaderAgent,
        "GPUMaxReaderAgent": GPUMaxReaderAgent,
    }
    reader = cls_map[reader_cls]()
    if reader_cls == "GPUFinetuneReaderAgent":
        monkeypatch.setattr(reader.settings, "REMOTE_INFERENCE_URL", "")

    p1 = _make_text_pdf(tmp_path / "study_1.pdf", "Study One achieved 91.1% F1 on Benchmark S1.")
    p2 = _make_text_pdf(tmp_path / "study_2.pdf", "Study Two achieved 88.2% F1 on Benchmark S2.")
    p3 = _make_text_pdf(tmp_path / "study_3.pdf", "Study Three achieved 93.3% F1 on Benchmark S3.")
    p4 = _make_text_pdf(tmp_path / "study_4.pdf", "Study Four achieved 85.4% F1 on Benchmark S4.")
    p5_bad = _make_corrupt_pdf(tmp_path / "study_5_corrupt.pdf")

    # Retrieval only returned a chunk from study_1!
    state = {
        "query": "Compare all studies S1 S2 S3 S4",
        "pdf_path": str(p1),
        "pdf_paths": [str(p1), str(p2), str(p3), str(p4), str(p5_bad)],
        "retrieved_docs": [
            {
                "id": "s1_c1",
                "doc_id": "study_1",
                "page_no": 1,
                "text": "Study One achieved 91.1% F1 on Benchmark S1.",
                "source_path": str(p1),
            }
        ],
    }
    out = reader.run(state)
    combined_text = "\n".join(u["text"] for u in out["source_units"])
    assert "91.1%" in combined_text
    assert "88.2%" in combined_text
    assert "93.3%" in combined_text
    assert "85.4%" in combined_text

    cov = (out.get("document_schema") or {}).get("coverage_report") or {}
    assert cov["required_pdf_count"] == 5
    assert cov["covered_pdf_count"] == 4
    assert cov["document_coverage"] == pytest.approx(0.8)
    assert len(cov["failed_pdfs"]) == 1
    assert cov["failed_pdfs"][0]["path"] == str(p5_bad)


def test_phase2_duplicate_filenames_disambiguated_by_canonical_path_not_stem(tmp_path: Path):
    from agents.agent2_reader.tools.reader_pipeline import find_uncovered_pdf_paths
    from core.tools import clear_pdf_cache
    from modes.cpu_min.reader import CPUMinReaderAgent

    clear_pdf_cache()
    dir_a = tmp_path / "groupA"
    dir_b = tmp_path / "groupB"
    dir_a.mkdir()
    dir_b.mkdir()
    pdf_a = _make_text_pdf(dir_a / "paper.pdf", "Group A unique finding: latency 12.5 ms.")
    pdf_b = _make_text_pdf(dir_b / "paper.pdf", "Group B unique finding: latency 47.8 ms.")

    retrieved_only_a = [
        {
            "id": "a_c1",
            "doc_id": "paper",
            "page_no": 1,
            "text": "Group A unique finding: latency 12.5 ms.",
            "source_path": str(pdf_a),
        }
    ]
    uncovered = find_uncovered_pdf_paths([str(pdf_a), str(pdf_b)], retrieved_only_a)
    assert uncovered == [str(pdf_b)]

    out = CPUMinReaderAgent().run({
        "query": "Compare latency across both papers",
        "pdf_paths": [str(pdf_a), str(pdf_b)],
        "retrieved_docs": retrieved_only_a,
    })
    joined = "\n".join(u["text"] for u in out["source_units"])
    assert "12.5 ms" in joined and "47.8 ms" in joined
    assert out["document_schema"]["document_coverage"] == 1.0


def test_phase2_round_robin_quota_and_document_vs_evidence_coverage(tmp_path: Path):
    from agents.agent2_reader.tools.reader_pipeline import build_coverage_report, build_source_units_from_docs

    docs = [
        {"id": f"a_{i}", "doc_id": "DocA", "page_no": i + 1, "text": f"DocA fact {i} about AlphaMetric.", "source_path": str(tmp_path / "a.pdf")}
        for i in range(12)
    ] + [
        {"id": "b_0", "doc_id": "DocB", "page_no": 1, "text": "DocB overview text without target metric.", "source_path": str(tmp_path / "b.pdf")},
    ]
    units, _, _, _, _ = build_source_units_from_docs(
        docs,
        limit=6,
        deduplicate=True,
        required_pdf_paths=[str(tmp_path / "a.pdf"), str(tmp_path / "b.pdf")],
    )
    doc_ids = {u.doc_id for u in units}
    assert doc_ids == {"DocA", "DocB"}

    report = build_coverage_report(
        [str(tmp_path / "a.pdf"), str(tmp_path / "b.pdf")],
        units,
        query="Compare AlphaMetric and MissingBenchmarkX",
        required_entities=["AlphaMetric", "MissingBenchmarkX"],
    )
    assert report["document_coverage"] == 1.0
    assert report["evidence_coverage"] == 0.5
    assert "AlphaMetric" in report["matched_targets"]
    assert "MissingBenchmarkX" in report["missing_targets"]


def test_phase2_reader_ocr_fallback_transitions_ocr_required_to_completed_or_failed(tmp_path: Path):
    from agents.agent2_reader.tools.reader_pipeline import ingest_pdf_fallbacks

    scan_ok = _make_scanned_pdf(tmp_path / "scan_ok.pdf")
    scan_fail = _make_scanned_pdf(tmp_path / "scan_fail.pdf")

    units: list[Any] = []
    by_hash: dict[str, Any] = {}
    pages: set[int] = set()
    statuses: list[dict[str, Any]] = []

    failed, _, _ = ingest_pdf_fallbacks(
        [str(scan_ok), str(scan_fail)],
        ordered_units=units,
        units_by_content_hash=by_hash,
        pages_covered=pages,
        curr_offset=0,
        chunk_loader=lambda _p: [],
        ocr_fallback_loader=lambda p: (
            [{"id": "ocr_1", "doc_id": "scan_ok", "page_no": 1, "text": "OCR recovered table value 42.7%", "unit_type": "ocr_scan"}]
            if p == str(scan_ok)
            else []
        ),
        doc_statuses=statuses,
    )
    assert len(units) == 1
    assert "42.7%" in units[0].text
    assert len(failed) == 1
    assert failed[0]["path"] == str(scan_fail)
    assert failed[0]["status"] == DocExtractionStatus.OCR_FAILED.value
    status_by_path = {s["path"]: s["status"] for s in statuses}
    assert status_by_path[str(scan_ok)] == DocExtractionStatus.OCR_COMPLETED.value
    assert status_by_path[str(scan_fail)] == DocExtractionStatus.OCR_FAILED.value


# =============================================================================
# Phase 3: Atomic DAG Replan, Budget Lifecycle & Hard Publication Gate
# =============================================================================


def test_phase3_atomic_dag_replan_blocks_half_rounds_and_tracks_orthogonal_flags():
    from core.research_dag import (
        MIN_FULL_REPLAN_SLOTS,
        ResearchDAGBudget,
        build_research_dag_plan,
        mark_dag_stage_status,
        replan_research_dag_for_gaps,
    )
    from core.schemas import RouterPlanOutput

    assert MIN_FULL_REPLAN_SLOTS == 4
    base_plan = RouterPlanOutput(intent="factoid", complexity="MEDIUM", sub_queries=["Initial query"])
    dag = build_research_dag_plan(base_plan, budget=ResearchDAGBudget(max_tasks=8))
    m0 = dag.to_manifest()
    assert m0["total_tasks"] == 5  # 1 investigate + merge + synthesize + verify + write

    # Only 3 slots remain (< 4) -> MUST NOT create a half-round lacking synthesize/verify!
    r_tight = replan_research_dag_for_gaps(
        m0,
        [{"missing_aspect": "Ablation", "suggested_query": "ablation study table"}],
        budget=ResearchDAGBudget(max_tasks=8),
    )
    assert r_tight["added_gap_tasks"] == 0
    assert r_tight["added_round_tasks"] == 0
    assert r_tight["total_tasks"] == 5
    assert r_tight["budget_exhausted"] is True
    assert r_tight["verification_incomplete"] is True
    assert r_tight["research_completed"] is False
    assert r_tight["replan_status"] == "BUDGET_EXHAUSTED_NO_REPLAN"

    # Token or time budget exhausted -> also blocks replanning cleanly
    r_tok = replan_research_dag_for_gaps(
        m0,
        [{"missing_aspect": "Ablation", "suggested_query": "ablation study table"}],
        budget=ResearchDAGBudget(max_tasks=16),
        token_budget_remaining=0,
    )
    assert r_tok["budget_exhausted"] is True
    assert "token_budget_exhausted" in r_tok["budget_exhaustion_reasons"]
    assert r_tok["added_round_tasks"] == 0

    # Exactly 4 remaining slots (max_tasks=9) -> atomic 4-node round (gap + merge + synthesize + verify)
    r_atomic = replan_research_dag_for_gaps(
        m0,
        [{"missing_aspect": "Ablation", "suggested_query": "ablation study table"}],
        budget=ResearchDAGBudget(max_tasks=9),
    )
    assert r_atomic["added_round_tasks"] == 4
    assert r_atomic["budget_exhausted"] is False
    assert r_atomic["replan_status"] == "REPLANNED_FULL_ROUND"
    assert r_atomic["verification_incomplete"] is True  # new round not verified yet!
    assert r_atomic["research_completed"] is False
    round1_kinds = {n["kind"] for n in r_atomic["nodes"] if n.get("round_index") == 1 and n.get("kind") != "write"}
    assert round1_kinds == {"gap_investigate", "merge", "synthesize", "verify"}

    # Untracked stage event is logged explicitly when marking a nonexistent round
    m_untracked = mark_dag_stage_status(r_atomic, "verify", "COMPLETED", round_index=99, review_outcome="PASSED")
    assert len(m_untracked["untracked_stage_events"]) == 1
    assert m_untracked["untracked_stage_events"][0]["round_index"] == 99


def test_phase3_hard_publication_gate_physically_filters_claims_across_writer_and_escalation():
    from core.graph import _write_escalated_report, apply_publication_gate

    raw_state: dict[str, Any] = {
        "query": "What accuracy did Model X achieve?",
        "answer": "UNVERIFIED DRAFT CLAIM: Model X achieved 99.9%.",
        "claims": [
            {"id": "c_ok", "text": "Model X achieved 92.1%."},
            {"id": "c_unverified", "text": "Model X achieved 99.9% on hidden split."},
        ],
        "verified_claims": [
            {"id": "c_ok", "text": "Model X achieved 92.1%.", "status": "supported"},
            {"id": "c_smuggled_rejected", "text": "Model X beat GPT-5.", "status": "rejected"},
            {"id": "c_smuggled_unverified", "text": "Model X uses 1B params.", "status": "unverified"},
        ],
        "rejected_claims": [
            {"id": "c_smuggled_rejected", "text": "Model X beat GPT-5.", "status": "rejected"},
        ],
        "budget_exhausted": True,
        "publication_policy": "strict",
    }

    # 1. Partial verified + smuggled unverified/rejected -> physically leaves ONLY `c_ok`
    gated, audit = apply_publication_gate(raw_state, is_escalation=False)
    assert [c["id"] for c in gated["verified_claims"]] == ["c_ok"]
    assert "c_smuggled_rejected" in audit["blocked_claim_ids"]
    assert "c_smuggled_unverified" in audit["blocked_claim_ids"]
    assert "c_unverified" in audit["blocked_claim_ids"]
    assert gated["verification_incomplete"] is True
    assert gated["budget_exhausted"] is True
    assert gated["research_completed"] is False
    assert gated["confidence"] == "low"

    # 2. Zero verified claims + unverified claims on `escalate_or_finalize` path -> physically strips draft & claims!
    observed_writer_inputs: list[dict[str, Any]] = []

    def spy_writer(w_state: dict[str, Any]) -> dict[str, Any]:
        observed_writer_inputs.append(dict(w_state))
        return {"final_report": "Escalated safe output.", "reasoning_trace": []}

    zero_verified_state: dict[str, Any] = {
        "query": "Summarize unverified claims",
        "answer": "HALLUCINATED UNVERIFIED DRAFT",
        "claims": [{"id": "c_u1", "text": "Unverified claim 1"}],
        "verified_claims": [{"id": "c_u1", "text": "Unverified claim 1", "status": "unverified"}],
        "rejected_claims": [],
        "budget_exhausted": True,
        "publication_policy": "strict",
        "answer_language": "en",
    }
    esc_out = _write_escalated_report(zero_verified_state, spy_writer)
    assert len(observed_writer_inputs) == 1
    assert observed_writer_inputs[0]["verified_claims"] == []
    assert observed_writer_inputs[0]["answer"] == ""
    assert observed_writer_inputs[0]["answer_status"] == "INSUFFICIENT_EVIDENCE"
    assert esc_out["confidence"] == "low"
    assert esc_out["research_completed"] is False
    assert esc_out["verification_incomplete"] is True
    assert esc_out["budget_exhausted"] is True


# =============================================================================
# Phase 5: Controlled Concurrency (Tri-State ParallelPolicy + 2-Tier Limiters)
# =============================================================================


def test_phase5_tri_state_parallel_policy_and_supervisor_auto_dispatch():
    from core.supervisor_hub import supervisor_hub_step
    from core.task_scheduler import (
        ParallelPolicy,
        resolve_parallel_policy,
        should_enable_parallel_dispatch,
    )

    # Backwards compatibility with legacy boolean flags + tri-state AUTO default
    assert resolve_parallel_policy(False, ParallelPolicy.AUTO) == ParallelPolicy.DISABLED
    assert resolve_parallel_policy(True, ParallelPolicy.AUTO) == ParallelPolicy.ENABLED
    assert resolve_parallel_policy(None, None) == ParallelPolicy.AUTO
    assert resolve_parallel_policy(None, "DISABLED") == ParallelPolicy.DISABLED

    assert should_enable_parallel_dispatch(ParallelPolicy.DISABLED, independent_task_count=4) is False
    assert should_enable_parallel_dispatch(ParallelPolicy.AUTO, independent_task_count=1) is False
    assert should_enable_parallel_dispatch(ParallelPolicy.AUTO, independent_task_count=3, budget_remaining=4) is True
    assert should_enable_parallel_dispatch(ParallelPolicy.AUTO, independent_task_count=3, budget_exhausted=True) is False
    assert should_enable_parallel_dispatch(ParallelPolicy.ENABLED, independent_task_count=2, budget_remaining=1) is True

    # Supervisor Hub AUTO dispatches parallel batch for >=2 independent PDFs, stays sequential for 1 PDF!
    multi_state: dict[str, Any] = {
        "query": "Compare doc A and doc B",
        "pdf_paths": ["/docs/a.pdf", "/docs/b.pdf"],
        "sub_queries": ["Single query"],
        "retry_count": 0,
        "last_result": {"role": "scout", "status": "completed", "decision": {"source_agent": "scout", "action": "proceed"}},
    }
    hub_auto_multi = supervisor_hub_step(multi_state, parallel_retrieval=None, parallel_policy=ParallelPolicy.AUTO)
    assert len(hub_auto_multi["pending_tasks"]) == 2
    assert hub_auto_multi["reasoning_trace"][-1]["next_node"] == "parallel_dispatch_node"

    # Explicit DISABLED (parallel_retrieval=False) forces single-task sequential dispatch even with 2 PDFs!
    hub_disabled = supervisor_hub_step(multi_state, parallel_retrieval=False, parallel_policy=ParallelPolicy.AUTO)
    assert len(hub_disabled["pending_tasks"]) == 1
    assert hub_disabled["reasoning_trace"][-1]["next_node"] == "retrieval_node"

    # AUTO with only 1 PDF and 1 query stays sequential!
    single_state = {**multi_state, "pdf_paths": ["/docs/a.pdf"], "pdf_path": "/docs/a.pdf"}
    hub_auto_single = supervisor_hub_step(single_state, parallel_retrieval=None, parallel_policy=ParallelPolicy.AUTO)
    assert len(hub_auto_single["pending_tasks"]) == 1
    assert hub_auto_single["reasoning_trace"][-1]["next_node"] == "retrieval_node"


def test_phase5_two_tier_concurrency_limiter_caps_global_active_and_never_leaks_slots():
    import asyncio
    from core.agent_executor import AgentTaskExecutor
    from core.research_tasks import ResearchTask
    from core.task_scheduler import (
        MAX_PER_RUN_CONCURRENT_TASKS,
        ProcessConcurrencyLimiter,
        TaskPolicy,
        TaskScheduler,
    )

    # Tier 1: AgentTaskExecutor enforces per-run cap <= MAX_PER_RUN_CONCURRENT_TASKS (3)
    exec_clamped = AgentTaskExecutor({"retrieval": lambda _s: {}}, max_concurrency=99)
    assert exec_clamped._max_concurrency == MAX_PER_RUN_CONCURRENT_TASKS

    # Tier 2: Process-wide limiter caps concurrent tasks across 3 simultaneous runs AND releases on error/timeout!
    limiter = ProcessConcurrencyLimiter(max_slots=4)

    async def _run_concurrent_schedulers():
        async def _worker(task: ResearchTask, _deps: Any) -> str:
            if task.id.endswith("fail"):
                await asyncio.sleep(0.02)
                raise RuntimeError("boom")
            if task.id.endswith("timeout"):
                await asyncio.sleep(1.0)
                return "never"
            await asyncio.sleep(0.05)
            return "ok"

        schedulers = []
        for run_idx in range(3):
            tasks = [
                ResearchTask(id=f"r{run_idx}_t1"),
                ResearchTask(id=f"r{run_idx}_t2"),
                ResearchTask(id=f"r{run_idx}_fail"),
                ResearchTask(id=f"r{run_idx}_timeout"),
            ]
            policies = {f"r{run_idx}_timeout": TaskPolicy(timeout_seconds=0.04)}
            schedulers.append(
                TaskScheduler(
                    tasks,
                    max_concurrency=3,
                    task_policies=policies,
                    concurrency_limiter=limiter,
                )
            )
        results = await asyncio.gather(*(s.run(_worker) for s in schedulers))
        return results

    all_outcomes = asyncio.run(_run_concurrent_schedulers())
    assert len(all_outcomes) == 3
    assert limiter.peak_active_count <= 4
    assert limiter.peak_active_count >= 2  # actually ran concurrently!
    assert limiter.active_count == 0  # ZERO leaked slots after errors + timeouts!


# =============================================================================
# Phase 4A–4C: TaskProposal, AgentTaskExecutor, Mid-Replan Resume & 2-Tier Planning
# =============================================================================


def test_phase4a_deterministic_subtask_id_and_gatekeeper_validation():
    from core.agent_protocol import (
        ProposedSubTask,
        TaskProposal,
        compute_deterministic_subtask_id,
        validate_task_proposal,
    )

    id1 = compute_deterministic_subtask_id(
        run_id="run_42", parent_task_id="task_fc_1", proposal_id="prop_1",
        target_role="retrieval", objective="Fetch Table 3 latency numbers",
        target_doc_id="/docs/paper_c.pdf", target_query="Table 3 latency ms",
    )
    id2 = compute_deterministic_subtask_id(
        run_id="run_42", parent_task_id="task_fc_1", proposal_id="prop_1",
        target_role="retrieval", objective="  fetch   table 3 latency numbers  ",
        target_doc_id="/docs/paper_c.pdf", target_query="table 3 latency ms",
    )
    assert id1 == id2 and id1.startswith("sub_retrieval_")
    assert id1 != compute_deterministic_subtask_id(
        run_id="run_99", parent_task_id="task_fc_1", proposal_id="prop_1",
        target_role="retrieval", objective="Fetch Table 3 latency numbers",
        target_doc_id="/docs/paper_c.pdf", target_query="Table 3 latency ms",
    )

    # Unauthorized role escalation + out-of-scope doc rejected
    bad_prop = TaskProposal(
        agent="writer",
        objective="Escape sandbox",
        run_id="run_1",
        proposed_tasks=(
            ProposedSubTask(objective="Search web", target_role="scout", budget_cost=1),
            ProposedSubTask(objective="Read outside pdf", target_role="fact_checker", target_doc_id="/outside/secret.pdf", budget_cost=1),
        ),
    )
    res_bad = validate_task_proposal(bad_prop, document_scope_ids=["/workspace/paper_a.pdf"], remaining_budget=5)
    assert res_bad.decision == "rejected"
    assert any("unauthorized_target_role:writer->scout" in r for r in res_bad.reasons)
    assert any("target_doc_out_of_scope" in r for r in res_bad.reasons)

    # Cycle detection via TopologicalSorter
    t_a = ProposedSubTask(subtask_id="sub_a", objective="Step A", target_role="retrieval", depends_on_success=("sub_b",))
    t_b = ProposedSubTask(subtask_id="sub_b", objective="Step B", target_role="retrieval", depends_on_success=("sub_a",))
    t_ok = ProposedSubTask(subtask_id="sub_ok", objective="Independent step", target_role="retrieval")
    res_cyc = validate_task_proposal(
        TaskProposal(agent="fact_checker", objective="Cyclic proposal", proposed_tasks=(t_a, t_b, t_ok)),
        remaining_budget=5,
    )
    assert res_cyc.decision == "partially_approved"
    assert [t.subtask_id for t in res_cyc.approved_tasks] == ["sub_ok"]
    assert any("dependency_cycle" in r for r in res_cyc.reasons)

    # Priority-ordered partial budget approval + dependency cascade rejection
    hi = ProposedSubTask(subtask_id="sub_hi", objective="High priority gap", target_role="retrieval", priority=10, budget_cost=2)
    lo = ProposedSubTask(subtask_id="sub_lo", objective="Low priority gap", target_role="retrieval", priority=1, budget_cost=2)
    dep_on_lo = ProposedSubTask(
        subtask_id="sub_dep", objective="Depends on low", target_role="reader",
        priority=5, budget_cost=1, depends_on_success=("sub_lo",),
    )
    res_bud = validate_task_proposal(
        TaskProposal(agent="fact_checker", objective="Budget split", proposed_tasks=(lo, hi, dep_on_lo)),
        remaining_budget=2,
    )
    assert res_bud.decision == "partially_approved"
    assert [t.subtask_id for t in res_bud.approved_tasks] == ["sub_hi"]
    rej_map = {r["subtask_id"]: r["reason"] for r in res_bud.rejected_tasks}
    assert "budget_exceeded" in rej_map["sub_lo"]
    assert "dependency_rejected:sub_lo" in rej_map["sub_dep"]


def test_phase4b_adapter_deadline_recomputation_and_mid_replan_interrupt_resume():
    import json
    from core.agent_executor import AgentTaskAdapter, AgentTaskExecutor
    from core.agent_protocol import AgentTask, ProposedSubTask, TaskProposal, validate_task_proposal
    from core.graph import apply_publication_gate
    from core.research_tasks import TaskStatus

    # 1. Adapter deadline recomputation & in-flight crash reconciliation
    base_now = 1000.0
    from core.checkpoint_provenance import task_fingerprint
    signature = task_fingerprint(AgentTask(task_id="task_done", role="retrieval", objective="Committed"), {})
    adapted = AgentTaskAdapter.to_research_tasks(
        [
            AgentTask(task_id="task_done", role="retrieval", objective="Committed", status="completed", deadline_seconds=30.0, deadline_at=base_now + 30.0),
            AgentTask(task_id="task_inflight", role="retrieval", objective="In-flight", status="running", deadline_seconds=30.0, deadline_at=base_now + 30.0),
            AgentTask(task_id="task_expired", role="retrieval", objective="Expired", status="pending", deadline_seconds=10.0, deadline_at=base_now + 10.0),
        ],
        committed_commits={"task_done": {"input_fingerprint": signature, "commit_id": "cmt_abc123", "task_id": "task_done", "status": "COMPLETED", "output": {"retrieved_docs": []}}},
        now_epoch=base_now + 20.0,
    )
    st_map = {rt.id: rt.status for rt in adapted.research_tasks}
    assert st_map["task_done"] == TaskStatus.COMPLETED and adapted.skipped_committed_ids == ["task_done"]
    assert st_map["task_inflight"] == TaskStatus.PENDING and adapted.policies["task_inflight"].timeout_seconds == pytest.approx(10.0)
    assert st_map["task_expired"] == TaskStatus.CANCELLED and adapted.expired_deadline_ids == ["task_expired"]

    # 2. Full mid-replan interrupt/resume: Retrieval A+B -> Partial Approve C (reject D) -> Interrupt -> Resume -> ONLY C runs
    call_counts = {"A": 0, "B": 0, "C": 0, "D": 0}
    run_id = "run_resume_e2e"
    doc_scope = ["/docs/doc_a.pdf", "/docs/doc_b.pdf", "/docs/doc_c.pdf", "/docs/doc_d.pdf"]

    def retrieval_runner(task_state: dict[str, Any]) -> dict[str, Any]:
        pdf = str(task_state.get("pdf_path") or "")
        for tag, fname, txt in [
            ("A", "doc_a.pdf", "Doc A accuracy is 91.0%."),
            ("B", "doc_b.pdf", "Doc B accuracy is 92.5%."),
            ("C", "doc_c.pdf", "Doc C latency is 14.2 ms."),
            ("D", "doc_d.pdf", "Doc D should not run."),
        ]:
            if pdf.endswith(fname):
                call_counts[tag] += 1
                return {"retrieved_docs": [{"id": f"chunk_{tag.lower()}1", "doc_id": f"doc_{tag.lower()}", "page_no": 1, "text": txt, "source_path": pdf}]}
        return {"retrieved_docs": []}

    executor = AgentTaskExecutor({"retrieval": retrieval_runner}, max_concurrency=2)
    task_a = AgentTask(task_id="sub_ret_a", role="retrieval", objective="Retrieve A", run_id=run_id, metadata={"target_doc_id": "/docs/doc_a.pdf", "target_query": "accuracy"}, priority=5)
    task_b = AgentTask(task_id="sub_ret_b", role="retrieval", objective="Retrieve B", run_id=run_id, metadata={"target_doc_id": "/docs/doc_b.pdf", "target_query": "accuracy"}, priority=5)
    state: dict[str, Any] = {
        "run_id": run_id, "query": "Compare A, B, C", "pdf_paths": doc_scope,
        "document_scope": [{"path": p} for p in doc_scope], "committed_task_commits": {},
        "agent_messages": [], "reasoning_trace": [],
    }
    batch0 = executor.execute_tasks([task_a, task_b], state)
    state["retrieved_docs"] = batch0.merged_state_update["retrieved_docs"]
    state["committed_task_commits"] = batch0.merged_state_update["committed_task_commits"]
    state["agent_messages"].extend(batch0.merged_state_update["agent_messages"])
    state["claims"] = [{"id": "clm_a", "text": "Doc A accuracy is 91.0%."}, {"id": "clm_c_pending", "text": "Doc C latency pending."}]
    state["verified_claims"] = [{"id": "clm_a", "text": "Doc A accuracy is 91.0%.", "status": "supported"}]
    state["verification_incomplete"] = True

    sub_c = ProposedSubTask(
        objective="Retrieve Doc C latency", target_role="retrieval", target_doc_id="/docs/doc_c.pdf",
        target_query="Doc C latency ms", priority=10, budget_cost=1, depends_on_success=("sub_ret_a", "sub_ret_b"),
        metadata={"run_id": run_id, "parent_task_id": "task_fc_r0", "proposal_id": "prop_fc_r0"},
    )
    sub_d = ProposedSubTask(
        objective="Retrieve Doc D extra", target_role="retrieval", target_doc_id="/docs/doc_d.pdf",
        target_query="Doc D extra", priority=1, budget_cost=2,
        metadata={"run_id": run_id, "parent_task_id": "task_fc_r0", "proposal_id": "prop_fc_r0"},
    )
    verdict = validate_task_proposal(
        TaskProposal(proposal_id="prop_fc_r0", agent="fact_checker", objective="Fill gap", proposed_tasks=(sub_c, sub_d), run_id=run_id, parent_task_id="task_fc_r0", round_index=1),
        document_scope_ids=doc_scope, existing_task_ids=list(state["committed_task_commits"].keys()), remaining_budget=1,
    )
    assert verdict.decision == "partially_approved" and [t.subtask_id for t in verdict.approved_tasks] == [sub_c.subtask_id]
    task_c = verdict.approved_tasks[0].to_agent_task(sender="fact_checker", reason="gap_latency", round_index=1, parent_task_id="task_fc_r0", run_id=run_id, proposal_id="prop_fc_r0")
    state["pending_tasks"] = [task_a.to_dict(), task_b.to_dict(), task_c.to_dict()]

    # Writer physically blocked from publishing `clm_c_pending` before resume & re-verify
    gated_mid, audit_mid = apply_publication_gate(state)
    assert [c["id"] for c in gated_mid["verified_claims"]] == ["clm_a"]
    assert "clm_c_pending" in audit_mid["blocked_claim_ids"] and gated_mid["research_completed"] is False

    # Interrupt -> JSON checkpoint round-trip -> Resume
    resumed_state = json.loads(json.dumps(state))
    batch_resume = executor.execute_tasks(resumed_state["pending_tasks"], resumed_state, committed_commits=resumed_state["committed_task_commits"])
    assert call_counts == {"A": 1, "B": 1, "C": 1, "D": 0}
    assert set(batch_resume.skipped_committed_ids) == {"sub_ret_a", "sub_ret_b"}
    assert batch_resume.executed_task_ids == [task_c.task_id]
    assert len(batch_resume.committed_commits) == 3

    resumed_state["claims"] = [{"id": "clm_a", "text": "Doc A 91.0%."}, {"id": "clm_c", "text": "Doc C 14.2 ms."}]
    resumed_state["verified_claims"] = [{**c, "status": "supported"} for c in resumed_state["claims"]]
    resumed_state["fact_check_label"] = "support"
    resumed_state["verification_incomplete"] = False
    gated_final, audit_final = apply_publication_gate(resumed_state)
    assert [c["id"] for c in gated_final["verified_claims"]] == ["clm_a", "clm_c"]
    assert audit_final["blocked_claim_ids"] == [] and gated_final["research_completed"] is True


def test_phase4c_two_tier_specialist_planning_and_anti_loop_guard():
    from core.agent_decisions import build_policy_driven_task_proposal, decide_for_role
    from core.coordination import AgentDecision
    from core.supervisor_hub import evaluate_task_proposal, supervisor_hub_step
    from core.task_scheduler import ParallelPolicy

    base_state: dict[str, Any] = {
        "run_id": "run_4c",
        "query": "Compare latency and VRAM of Model X and Model Y",
        "pdf_paths": ["/docs/model_x.pdf", "/docs/model_y.pdf"],
        "document_scope": [{"path": "/docs/model_x.pdf"}, {"path": "/docs/model_y.pdf"}],
        "fact_check_label": "not_enough_info",
        "verified_claims": [],
        "rejected_claims": [],
        "evidence_gaps": [
            {"missing_aspect": "Model X latency", "suggested_query": "Model X latency ms", "target_doc_id": "/docs/model_x.pdf"},
            {"missing_aspect": "Model Y VRAM", "suggested_query": "Model Y peak VRAM GB", "target_doc_id": "/docs/model_y.pdf"},
        ],
        "retry_count": 0,
        "max_reflection_loops": 3,
        "reasoning_trace": [],
    }
    dec_policy = decide_for_role("fact_checker", base_state, {}, {"task_id": "task_fc_0"})
    assert dec_policy.task_proposal is not None and dec_policy.task_proposal["planning_mode"] == "policy_driven"

    hub_out = supervisor_hub_step(
        {**base_state, "last_result": {"role": "fact_checker", "status": "needs_followup", "task_id": "task_fc_0", "decision": dec_policy.to_dict()}},
        parallel_retrieval=None,
        parallel_policy=ParallelPolicy.AUTO,
    )
    assert len(hub_out["pending_tasks"]) == 2
    assert [e for e in hub_out["reasoning_trace"] if e.get("action") == "supervisor_hub_dispatched"][-1]["next_node"] == "parallel_dispatch_node"

    # Tier 2 opt-in LLM-assisted hook still constrained by Gatekeeper
    dec_llm = decide_for_role(
        "fact_checker", base_state, {}, {"task_id": "task_fc_0"},
        specialist_planner_fn=lambda _p: {
            "objective": "LLM plan",
            "proposed_tasks": [
                {"objective": "Search X", "target_role": "retrieval", "target_doc_id": "/docs/model_x.pdf", "priority": 9, "budget_cost": 1},
                {"objective": "Hijack writer", "target_role": "writer", "priority": 10, "budget_cost": 1},
            ],
        },
    )
    assert dec_llm.task_proposal is not None and dec_llm.task_proposal["planning_mode"] == "llm_assisted"
    verdict, approved_tasks, audit = evaluate_task_proposal(dec_llm.task_proposal, base_state, remaining_budget=4)
    assert verdict.decision == "partially_approved" and len(approved_tasks) == 1
    assert any("unauthorized_target_role:fact_checker->writer" in r for r in audit["reasons"])

    # Anti-loop guard blocks 2nd Writer revision in the same round
    looped = {**base_state, "reasoning_trace": [{"action": "agent_handoff", "sender": "writer", "recipient": "summarizer", "round_index": 0}]}
    w_dec = AgentDecision(source_agent="writer", action="revise_draft", target_agent="summarizer", reason="citation_audit_failed", round_index=0)
    assert build_policy_driven_task_proposal("writer", looped, {}, w_dec) is None


# =============================================================================
# P1 & P2 Runtime Integration: Real LangGraph Hub + AgentTaskExecutor + FileLock
# =============================================================================


def test_p1_langgraph_hub_executes_single_approved_task_proposal_fields(monkeypatch, tmp_path):
    """Proves a single approved TaskProposal subtask preserves target_doc_id, target_query,
    objective, priority, deadline_seconds, and proposal_id all the way into the LangGraph runner."""
    from core import graph as graph_mod
    from core.agent_protocol import ProposedSubTask, TaskProposal
    from core.graph import build_research_rag_graph

    doc_a = str(_make_text_pdf(tmp_path / "doc_a.pdf", "Doc A intro overview."))
    doc_b = str(_make_text_pdf(tmp_path / "doc_b.pdf", "Doc B Table 2: Aurora-7B energy is 0.82 J/tok."))

    observed_ret_calls: list[dict[str, Any]] = []

    def fake_retrieval(st: dict[str, Any]) -> dict[str, Any]:
        observed_ret_calls.append({
            "retry_count": int(st.get("retry_count") or 0),
            "query": st.get("query"),
            "sub_queries": list(st.get("sub_queries") or []),
            "pdf_path": st.get("pdf_path"),
            "pdf_paths": list(st.get("pdf_paths") or []),
            "pending_tasks": list(st.get("pending_tasks") or []),
        })
        r = int(st.get("retry_count") or 0)
        if r == 0:
            return {"retrieved_docs": [{"id": "c_a1", "doc_id": "doc_a.pdf", "source_path": doc_a, "page_no": 1, "text": "Doc A intro overview."}]}
        return {"retrieved_docs": [{"id": "c_b1", "doc_id": "doc_b.pdf", "source_path": doc_b, "page_no": 1, "text": "Doc B Table 2: Aurora-7B energy is 0.82 J/tok."}]}

    def fake_reader(st: dict[str, Any]) -> dict[str, Any]:
        return {"source_units": list(st.get("retrieved_docs") or [])}

    def fake_summarizer(st: dict[str, Any]) -> dict[str, Any]:
        units = list(st.get("source_units") or [])
        has_b = any("0.82" in str(u.get("text") or "") for u in units)
        txt = "Aurora-7B energy is 0.82 J/tok [1]." if has_b else "Intro overview only [1]."
        u = units[0] if units else {"id": "c_a1", "doc_id": "doc_a.pdf", "page_no": 1, "text": "Intro"}
        return {
            "answer": txt,
            "claims": [{"id": "clm_energy", "text": txt, "evidence_ids": ["sp_1"]}],
            "evidence_spans": [{"id": "sp_1", "source_unit_id": u["id"], "doc_id": u["doc_id"], "page_no": 1, "quote": u["text"]}],
        }

    def fake_checker(st: dict[str, Any]) -> dict[str, Any]:
        r = int(st.get("retry_count") or 0)
        if r == 0:
            prop = TaskProposal(
                agent="fact_checker",
                objective="Retrieve missing energy metric from doc_b",
                proposed_tasks=(
                    ProposedSubTask(
                        objective="Fetch Aurora Table 2 energy from doc_b",
                        target_role="retrieval",
                        target_doc_id=doc_b,
                        target_query="Table 2 energy J/tok",
                        priority=9,
                        deadline_seconds=42.0,
                        budget_cost=1,
                    ),
                ),
                reason="missing_energy_table",
                run_id=str(st.get("run_id") or "run_single_prop"),
            )
            return {
                "fact_check_label": "not_enough_info",
                "verified_claims": [],
                "rejected_claims": [],
                "evidence_gaps": [{"missing_aspect": "Table 2 energy", "suggested_query": "Table 2 energy J/tok", "target_doc_id": doc_b}],
                "agent_decision": {
                    "source_agent": "fact_checker",
                    "action": "request_more_evidence",
                    "target_agent": "retrieval",
                    "reason": "missing_energy_table",
                    "parameters": {"focus": ["Table 2 energy J/tok"]},
                    "task_proposal": prop.to_dict(),
                },
            }
        return {
            "fact_check_label": "support",
            "verified_claims": [{**c, "status": "SUPPORT"} for c in (st.get("claims") or [])],
            "rejected_claims": [],
            "evidence_gaps": [],
        }

    def fake_writer(st: dict[str, Any]) -> dict[str, Any]:
        return {"final_report": f"Verified report: {st.get('answer', '')}"}

    monkeypatch.setattr(
        graph_mod,
        "get_agent_runners",
        lambda _mode: {
            "retrieval": fake_retrieval,
            "reader": fake_reader,
            "summarizer": fake_summarizer,
            "fact_checker": fake_checker,
            "writer": fake_writer,
        },
    )

    g = build_research_rag_graph("cpu_min", supervisor_mode="hub", auto_scout=False, parallel_retrieval=False)
    out = g.invoke({
        "run_id": "run_single_prop",
        "query": "What is Aurora-7B energy in Table 2?",
        "pdf_path": doc_a,
        "pdf_paths": [doc_a, doc_b],
        "document_scope": [{"path": doc_a}, {"path": doc_b}],
        "enable_retrieval_strategy_switch": False,
        "enable_reader_handoff": False,
        "max_reflection_loops": 2,
    })

    assert len(observed_ret_calls) == 2
    r1 = observed_ret_calls[1]
    assert r1["pdf_path"] == doc_b and r1["pdf_paths"] == [doc_b]
    assert r1["query"] == "Table 2 energy J/tok"
    assert "Table 2 energy J/tok" in r1["sub_queries"]
    assert len(r1["pending_tasks"]) == 1
    pt = r1["pending_tasks"][0]
    assert pt["task_id"].startswith("sub_retrieval_")
    assert pt["objective"] == "Fetch Aurora Table 2 energy from doc_b"
    assert pt["priority"] == 9
    assert pt["deadline_seconds"] == 42.0
    assert pt["metadata"].get("proposal_id")
    assert pt["metadata"].get("target_doc_id") == doc_b
    assert pt["task_id"] in (out.get("committed_task_commits") or {})
    assert "0.82" in out.get("final_report", "")


def test_p1_langgraph_hub_executes_mixed_role_proposal_via_agent_task_executor(monkeypatch, tmp_path):
    """Proves a multi-role TaskProposal (`Retrieval A + Retrieval B -> Reader C` via depends_on_success)
    AND `depends_on_terminal` execute end-to-end inside REAL LangGraph `parallel_dispatch_node` via `AgentTaskExecutor`."""
    from core import graph as graph_mod
    from core.agent_protocol import AgentTask, ProposedSubTask, TaskProposal
    from core.graph import build_research_rag_graph
    from core.task_scheduler import ParallelPolicy

    doc_a = str(_make_text_pdf(tmp_path / "alpha.pdf", "Alpha latency is 14.6 ms."))
    doc_b = str(_make_text_pdf(tmp_path / "beta.pdf", "Beta precision is 94.1%."))

    exec_log: list[tuple[str, str]] = []
    reader_seen_docs_on_proposal: list[list[str]] = []

    def fake_retrieval(st: dict[str, Any]) -> dict[str, Any]:
        pt = (st.get("pending_tasks") or [{}])[0]
        tid = str(pt.get("task_id") or "ret")
        exec_log.append(("retrieval", tid))
        if st.get("pdf_path") == doc_b:
            return {"retrieved_docs": [{"id": "chunk_b", "doc_id": "beta.pdf", "source_path": doc_b, "page_no": 1, "text": "Beta precision is 94.1%."}]}
        return {"retrieved_docs": [{"id": "chunk_a", "doc_id": "alpha.pdf", "source_path": doc_a, "page_no": 1, "text": "Alpha latency is 14.6 ms."}]}

    def fake_reader(st: dict[str, Any]) -> dict[str, Any]:
        pt = (st.get("pending_tasks") or [{}])[0]
        tid = str(pt.get("task_id") or "reader")
        exec_log.append(("reader", tid))
        docs = list(st.get("retrieved_docs") or [])
        if tid == "sub_reader_merge":
            reader_seen_docs_on_proposal.append(sorted(str(d.get("id")) for d in docs))
        return {"source_units": docs}

    def fake_summarizer(st: dict[str, Any]) -> dict[str, Any]:
        units = list(st.get("source_units") or [])
        spans = [{"id": f"sp_{u['id']}", "source_unit_id": u["id"], "doc_id": u["doc_id"],
                  "page_no": u["page_no"], "quote": u["text"]} for u in units]
        return {
            "answer": " ".join(f"{u['text']} [{i}]" for i, u in enumerate(units, 1)),
            "claims": [{"id": f"c{i}", "text": span["quote"], "evidence_ids": [span["id"]]}
                       for i, span in enumerate(spans, 1)],
            "evidence_spans": spans,
        }

    def fake_checker(st: dict[str, Any]) -> dict[str, Any]:
        r = int(st.get("retry_count") or 0)
        if r == 0:
            prop = TaskProposal(
                agent="fact_checker",
                objective="Fetch Alpha and Beta in parallel then run Reader C",
                proposed_tasks=(
                    ProposedSubTask(
                        subtask_id="sub_ret_a",
                        objective="Search Alpha",
                        target_role="retrieval",
                        target_doc_id=doc_a,
                        target_query="Alpha latency",
                        priority=8,
                    ),
                    ProposedSubTask(
                        subtask_id="sub_ret_b",
                        objective="Search Beta",
                        target_role="retrieval",
                        target_doc_id=doc_b,
                        target_query="Beta precision",
                        priority=7,
                    ),
                    ProposedSubTask(
                        subtask_id="sub_reader_merge",
                        objective="Read combined Alpha and Beta passages",
                        target_role="reader",
                        depends_on_success=("sub_ret_a", "sub_ret_b"),
                        priority=5,
                    ),
                ),
                reason="cross_doc_gap",
                run_id="run_mixed_hub",
            )
            return {
                "fact_check_label": "not_enough_info",
                "verified_claims": [],
                "rejected_claims": [],
                "evidence_gaps": [
                    {"missing_aspect": "Alpha latency", "suggested_query": "Alpha latency", "target_doc_id": doc_a},
                    {"missing_aspect": "Beta precision", "suggested_query": "Beta precision", "target_doc_id": doc_b},
                ],
                "agent_decision": {
                    "source_agent": "fact_checker",
                    "action": "request_more_evidence",
                    "target_agent": "retrieval",
                    "reason": "cross_doc_gap",
                    "parameters": {"focus": ["Alpha latency", "Beta precision"]},
                    "task_proposal": prop.to_dict(),
                },
            }
        return {
            "fact_check_label": "support",
            "verified_claims": [{**c, "status": "SUPPORT"} for c in (st.get("claims") or [])],
            "rejected_claims": [],
            "evidence_gaps": [],
        }

    def fake_writer(st: dict[str, Any]) -> dict[str, Any]:
        return {"final_report": f"Mixed-role verified: {st.get('answer', '')}"}

    monkeypatch.setattr(
        graph_mod,
        "get_agent_runners",
        lambda _mode: {
            "retrieval": fake_retrieval,
            "reader": fake_reader,
            "summarizer": fake_summarizer,
            "fact_checker": fake_checker,
            "writer": fake_writer,
        },
    )

    g = build_research_rag_graph(
        "cpu_min",
        supervisor_mode="hub",
        auto_scout=False,
        parallel_retrieval=None,
        parallel_policy=ParallelPolicy.AUTO,
    )
    out = g.invoke({
        "run_id": "run_mixed_hub",
        "query": "Compare Alpha latency and Beta precision",
        "pdf_path": doc_a,
        "pdf_paths": [doc_a, doc_b],
        "document_scope": [{"path": doc_a}, {"path": doc_b}],
        "enable_retrieval_strategy_switch": False,
        "enable_reader_handoff": False,
        "max_reflection_loops": 2,
    })

    # Verify AgentTaskExecutor executed the mixed-role batch inside parallel_dispatch_node!
    batch_events = [
        e for e in (out.get("reasoning_trace") or [])
        if e.get("action") == "supervisor_parallel_batch_completed" and e.get("batch_kind") == "multi_role_proposal"
    ]
    assert len(batch_events) == 1
    assert batch_events[0]["executor"] == "AgentTaskExecutor"
    assert batch_events[0]["executed_roles"] == ["retrieval", "reader"]
    assert batch_events[0]["terminal_role"] == "reader"
    assert batch_events[0]["completed_tasks"] == 3

    # Reader C ran strictly AFTER Retrieval A & B and received BOTH chunks!
    idx_a = exec_log.index(("retrieval", "sub_ret_a"))
    idx_b = exec_log.index(("retrieval", "sub_ret_b"))
    idx_c = exec_log.index(("reader", "sub_reader_merge"))
    assert idx_c > idx_a and idx_c > idx_b
    assert reader_seen_docs_on_proposal == [["chunk_a", "chunk_b"]]
    assert {"sub_ret_a", "sub_ret_b", "sub_reader_merge"}.issubset((out.get("committed_task_commits") or {}).keys())
    assert "14.6" in out.get("final_report", "") and "94.1%" in out.get("final_report", "")

    # Also verify depends_on_terminal vs depends_on_success inside real parallel_dispatch_node
    term_ran: list[str] = []

    def failing_ret(st: dict[str, Any]) -> dict[str, Any]:
        raise RuntimeError("upstream_source_unavailable")

    def reader_term(st: dict[str, Any]) -> dict[str, Any]:
        tid = str(((st.get("pending_tasks") or [{}])[0]).get("task_id") or "")
        term_ran.append(tid)
        return {"source_units": [{"id": f"u_{tid}", "doc_id": "alpha.pdf", "page_no": 1, "text": "Fallback cleanup"}]}

    monkeypatch.setattr(
        graph_mod,
        "get_agent_runners",
        lambda _mode: {
            "retrieval": failing_ret,
            "reader": reader_term,
            "summarizer": fake_summarizer,
            "fact_checker": lambda _s: {"fact_check_label": "support", "verified_claims": [{"id": "c1", "text": "ok"}], "rejected_claims": []},
            "writer": fake_writer,
        },
    )
    g_dep = build_research_rag_graph("cpu_min", supervisor_mode="hub", start_at_node="parallel_dispatch_node", auto_scout=False)
    t_fail = AgentTask(task_id="t_fail", role="retrieval", objective="Will fail", metadata={"parallel_batch": True, "batch_kind": "multi_role_proposal"})
    t_blocked = AgentTask(task_id="t_blocked", role="reader", objective="Needs success", depends_on_success=("t_fail",), metadata={"parallel_batch": True, "batch_kind": "multi_role_proposal"})
    t_cleanup = AgentTask(task_id="t_cleanup", role="reader", objective="Runs on terminal", depends_on_terminal=("t_fail",), metadata={"parallel_batch": True, "batch_kind": "multi_role_proposal"})
    dep_out = g_dep.invoke({
        "run_id": "run_dep_term",
        "query": "Check terminal dependency",
        "pdf_paths": [doc_a],
        "pending_tasks": [t_fail.to_dict(), t_blocked.to_dict(), t_cleanup.to_dict()],
    })
    assert term_ran == ["t_cleanup"]
    dag_evs = [e for e in (dep_out.get("reasoning_trace") or []) if e.get("action") == "research_dag_executed"]
    assert dag_evs and dag_evs[-1]["task_outcomes"] == {
        "t_fail": "FAILED",
        "t_blocked": "SKIPPED",
        "t_cleanup": "COMPLETED",
    }


def test_p1_langgraph_hub_checkpoint_resume_skips_committed_tasks_and_gates_writer(monkeypatch, tmp_path):
    """Simulates a crash mid-replan inside real LangGraph Hub, persists checkpoint JSON, resumes via
    LangGraph proving committed tasks NEVER re-run, and verifies Writer Publication Gate blocks unverified claims."""
    import json
    from core import graph as graph_mod
    from core.agent_protocol import AgentTask
    from core.graph import build_research_rag_graph

    doc_a = str(_make_text_pdf(tmp_path / "p_a.pdf", "Doc A value 11."))
    doc_b = str(_make_text_pdf(tmp_path / "p_b.pdf", "Doc B value 22."))
    doc_c = str(_make_text_pdf(tmp_path / "p_c.pdf", "Doc C value 33."))

    call_counts = {"ret_a": 0, "ret_b": 0, "ret_c": 0}
    crash_c = {"armed": True}
    writer_seen_claims: list[list[str]] = []

    def fake_retrieval(st: dict[str, Any]) -> dict[str, Any]:
        tid = str(((st.get("pending_tasks") or [{}])[0]).get("task_id") or "")
        call_counts[tid] = call_counts.get(tid, 0) + 1
        if tid == "ret_c" and crash_c["armed"]:
            crash_c["armed"] = False
            raise RuntimeError("transient_crash_on_ret_c")
        return {"retrieved_docs": [{"id": f"chunk_{tid}", "doc_id": f"{tid}.pdf", "page_no": 1, "text": f"Evidence from {tid}"}]}

    def fake_writer(st: dict[str, Any]) -> dict[str, Any]:
        writer_seen_claims.append([str(c.get("id")) for c in (st.get("verified_claims") or []) if isinstance(c, dict)])
        return {"final_report": f"Claims: {writer_seen_claims[-1]}"}

    monkeypatch.setattr(
        graph_mod,
        "get_agent_runners",
        lambda _mode: {
            "retrieval": fake_retrieval,
            "reader": lambda st: {"source_units": list(st.get("retrieved_docs") or [])},
            "summarizer": lambda st: {"answer": "Draft", "claims": [{"id": "c_all", "text": "Draft"}]},
            "fact_checker": lambda st: {"fact_check_label": "support", "verified_claims": [{"id": "c_all", "text": "Draft"}], "rejected_claims": []},
            "writer": fake_writer,
        },
    )

    batch_tasks = [
        AgentTask(task_id="ret_a", role="retrieval", objective="A", metadata={"parallel_batch": True, "batch_kind": "document", "target_doc_id": doc_a}),
        AgentTask(task_id="ret_b", role="retrieval", objective="B", metadata={"parallel_batch": True, "batch_kind": "document", "target_doc_id": doc_b}),
        AgentTask(task_id="ret_c", role="retrieval", objective="C", metadata={"parallel_batch": True, "batch_kind": "document", "target_doc_id": doc_c}),
    ]

    # Run 1: execute parallel_dispatch_node ONLY (stop after node via invoking compiled graph entry with mock terminal supervisor or direct resume)
    # Use a minimal checkpointed invocation through real `build_research_rag_graph(..., start_at_node="parallel_dispatch_node")`
    g_part = build_research_rag_graph("cpu_min", supervisor_mode="hub", start_at_node="parallel_dispatch_node", auto_scout=False)
    part_out = g_part.invoke({
        "run_id": "run_resume_ckpt",
        "query": "Combine A, B, C",
        "pdf_paths": [doc_a, doc_b, doc_c],
        "pending_tasks": [t.to_dict() for t in batch_tasks],
        "max_reflection_loops": 0,
    })
    assert call_counts == {"ret_a": 1, "ret_b": 1, "ret_c": 1}
    assert {"ret_a", "ret_b"}.issubset((part_out.get("committed_task_commits") or {}).keys())
    assert "ret_c" not in (part_out.get("committed_task_commits") or {})

    # Serialize checkpoint JSON and resume the EXACT same batch
    ckpt_json = json.dumps({"committed_task_commits": part_out["committed_task_commits"]})
    restored_commits = json.loads(ckpt_json)["committed_task_commits"]

    resumed_out = g_part.invoke({
        "run_id": "run_resume_ckpt",
        "query": "Combine A, B, C",
        "pdf_paths": [doc_a, doc_b, doc_c],
        "pending_tasks": [t.to_dict() for t in batch_tasks],
        "committed_task_commits": restored_commits,
        "max_reflection_loops": 0,
    })
    # Committed tasks ret_a & ret_b MUST NOT re-run; only ret_c runs!
    assert call_counts == {"ret_a": 1, "ret_b": 1, "ret_c": 2}
    resumed_batches = [
        e for e in (resumed_out.get("reasoning_trace") or [])
        if e.get("action") == "supervisor_parallel_batch_completed"
    ]
    assert resumed_batches and sorted(resumed_batches[-1]["skipped_committed_ids"]) == ["ret_a", "ret_b"]
    assert {"ret_a", "ret_b", "ret_c"}.issubset((resumed_out.get("committed_task_commits") or {}).keys())

    # Writer Publication Gate through real LangGraph writer_node: blocks unverified claims before re-verification!
    u_ok = {"id": "u_a", "doc_id": "p_a.pdf", "page_no": 1, "text": "A is 11."}
    u_c = {"id": "u_c", "doc_id": "p_c.pdf", "page_no": 1, "text": "C is 33."}
    sp_ok = {"id": "sp_a", "source_unit_id": "u_a", "doc_id": "p_a.pdf", "page_no": 1, "quote": "A is 11."}
    sp_c = {"id": "sp_c", "source_unit_id": "u_c", "doc_id": "p_c.pdf", "page_no": 1, "quote": "C is 33."}

    g_writer = build_research_rag_graph("cpu_min", supervisor_mode="hub", start_at_node="writer_node", auto_scout=False)
    blocked_out = g_writer.invoke({
        "run_id": "run_resume_ckpt",
        "query": "Combine A, B, C",
        "answer": "Unverified C claim",
        "source_units": [u_ok],
        "evidence_spans": [sp_ok],
        "claims": [
            {"id": "clm_ok", "text": "A is 11", "evidence_ids": ["sp_a"]},
            {"id": "clm_unver", "text": "C is 999"},
        ],
        "verified_claims": [{"id": "clm_ok", "text": "A is 11", "evidence_ids": ["sp_a"]}],
        "rejected_claims": [],
        "fact_check_label": "not_enough_info",
        "verification_incomplete": True,
        "publication_policy": "strict",
    })
    assert writer_seen_claims[-1] == ["clm_ok"]
    assert blocked_out["verification_incomplete"] is True and blocked_out["research_completed"] is False

    # After re-verification passes, Writer receives ALL verified claims and marks research_completed=True
    verified_out = g_writer.invoke({
        "run_id": "run_resume_ckpt",
        "query": "Combine A, B, C",
        "answer": "A is 11 and C is 33",
        "source_units": [u_ok, u_c],
        "evidence_spans": [sp_ok, sp_c],
        "claims": [
            {"id": "clm_ok", "text": "A is 11", "evidence_ids": ["sp_a"]},
            {"id": "clm_c", "text": "C is 33", "evidence_ids": ["sp_c"]},
        ],
        "verified_claims": [
            {"id": "clm_ok", "text": "A is 11", "evidence_ids": ["sp_a"]},
            {"id": "clm_c", "text": "C is 33", "evidence_ids": ["sp_c"]},
        ],
        "rejected_claims": [],
        "fact_check_label": "support",
        "verification_incomplete": False,
        "publication_policy": "strict",
    })
    assert writer_seen_claims[-1] == ["clm_ok", "clm_c"]
    assert verified_out["verification_incomplete"] is False and verified_out["research_completed"] is True


def test_p2_file_lock_concurrency_limiter_caps_slots_and_releases_on_error(monkeypatch, tmp_path):
    """Proves cross-process `FileLockConcurrencyLimiter` caps global active slots across multiple
    worker instances, recovers stale dead-PID lockfiles, and leaves zero leaked lockfiles on error/timeout."""
    import asyncio
    import json
    from core.research_tasks import ResearchTask
    from core.task_scheduler import (
        FileLockConcurrencyLimiter,
        TaskPolicy,
        TaskScheduler,
        get_default_concurrency_limiter,
    )

    lock_dir = tmp_path / "worker_slots"
    lock_dir.mkdir(parents=True, exist_ok=True)
    # Seed a stale dead-PID lockfile to verify automatic stale recovery
    stale_file = lock_dir / "slot_0.lock"
    stale_file.write_text(json.dumps({"pid": 99999999, "slot": 0, "created_at": 1.0}), encoding="utf-8")

    # Simulate 2 independent Uvicorn workers pointing to the same shared lock_dir
    worker_1 = FileLockConcurrencyLimiter(max_slots=3, lock_dir=lock_dir, stale_seconds=1.0)
    worker_2 = FileLockConcurrencyLimiter(max_slots=3, lock_dir=lock_dir, stale_seconds=1.0)

    async def _run_two_workers():
        async def _fn(task: ResearchTask, _deps: Any) -> str:
            if task.id.endswith("_fail"):
                await asyncio.sleep(0.02)
                raise RuntimeError("worker_boom")
            if task.id.endswith("_timeout"):
                await asyncio.sleep(1.0)
                return "never"
            await asyncio.sleep(0.04)
            return task.id

        s1 = TaskScheduler(
            [ResearchTask("w1_a"), ResearchTask("w1_b"), ResearchTask("w1_fail")],
            max_concurrency=3,
            concurrency_limiter=worker_1,
        )
        s2 = TaskScheduler(
            [ResearchTask("w2_a"), ResearchTask("w2_b"), ResearchTask("w2_timeout")],
            max_concurrency=3,
            task_policies={"w2_timeout": TaskPolicy(timeout_seconds=0.05)},
            concurrency_limiter=worker_2,
        )
        return await asyncio.gather(s1.run(_fn), s2.run(_fn))

    r1, r2 = asyncio.run(_run_two_workers())
    assert r1["w1_a"].status.value == "COMPLETED"
    assert r1["w1_fail"].status.value == "FAILED"
    assert r2["w2_a"].status.value == "COMPLETED"
    assert r2["w2_timeout"].status.value == "FAILED"
    assert max(worker_1.peak_active_count, worker_2.peak_active_count) <= 3
    assert worker_1.active_count == 0 and worker_2.active_count == 0
    assert list(lock_dir.glob("slot_*.lock")) == []

    # Verify env-var factory switches seamlessly to FileLockConcurrencyLimiter
    monkeypatch.setenv("CONCURRENCY_LOCK_DIR", str(tmp_path / "env_slots"))
    env_lim = get_default_concurrency_limiter()
    assert isinstance(env_lim, FileLockConcurrencyLimiter)
    monkeypatch.delenv("CONCURRENCY_LOCK_DIR", raising=False)





