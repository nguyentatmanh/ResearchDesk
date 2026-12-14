"""Phase 5 (Gói B) tests: Goal-Driven Dynamic Workflow Planning (5A), Role-Level LLM Specialist Planner (5B),
and Bounded Peer-to-Peer Negotiation `hybrid_p2p` (5C)."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import fitz  # PyMuPDF

MAIN_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if MAIN_DIR not in sys.path:
    sys.path.insert(0, MAIN_DIR)

from core.agent_decisions import make_role_specialist_planner_fn
from core.graph import build_research_rag_graph
from core.supervisor_hub import select_workflow_strategy, supervisor_hub_step
from core.tools import clear_pdf_cache, load_or_parse_selected_pdf


def _make_pdf(path: Path, pages: list[str]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    doc = fitz.open()
    for text in pages:
        page = doc.new_page()
        page.insert_textbox(fitz.Rect(54, 54, 540, 780), text, fontsize=11)
    doc.save(str(path))
    doc.close()
    clear_pdf_cache()
    return str(path)


def test_5a_goal_driven_dynamic_workflow_planning(tmp_path: Path):
    p1 = _make_pdf(tmp_path / "p1.pdf", ["Model A achieves 84.6% accuracy."])
    p2 = _make_pdf(tmp_path / "p2.pdf", ["Model B achieves 88.2% accuracy."])

    wf_open = select_workflow_strategy({"query": "Find recent papers on graph neural networks"})
    assert wf_open["strategy"] == "open_discovery"
    assert wf_open["stages"][0] == "scout"
    assert wf_open["skip_scout"] is False

    wf_single = select_workflow_strategy({"query": "What is Model A accuracy?", "pdf_paths": [p1]})
    assert wf_single["strategy"] == "single_fact_attached"
    assert wf_single["stages"][0] == "retrieval"
    assert wf_single["skip_scout"] is True

    wf_table = select_workflow_strategy({"query": "In Table 2, by how many pp does TD3 exceed DJIA?", "pdf_paths": [p1]})
    assert wf_table["strategy"] == "table_or_equation_focused"
    assert wf_table["task_hints"].get("focus_tables") is True
    assert wf_table["task_hints"].get("focus_equations") is True

    wf_cmp = select_workflow_strategy({"query": "Compare Model A and Model B", "pdf_paths": [p1, p2]}, comparison_plan=True)
    assert wf_cmp["strategy"] == "multi_doc_comparison"
    assert "comparison_review" in wf_cmp["stages"]

    # SupervisorHub records `workflow_plan_selected` and skips scout on attached PDF
    step_out = supervisor_hub_step({"query": "What is Model A accuracy?", "pdf_paths": [p1]})
    assert step_out.get("workflow_plan", {}).get("strategy") == "single_fact_attached"
    assert any(ev.get("action") == "workflow_plan_selected" for ev in step_out.get("reasoning_trace", []))
    assert step_out["pending_tasks"][0]["role"] == "retrieval"


def test_5b_role_level_llm_specialist_planner_wired_through_hub_gatekeeper(tmp_path: Path, monkeypatch):
    # Deterministic cpu_min MUST return None (0 LLM calls); LLM modes return a planner callable
    assert make_role_specialist_planner_fn("fact_checker", mode="cpu_min") is None
    assert callable(make_role_specialist_planner_fn("fact_checker", mode="local_api"))

    pdf = _make_pdf(
        tmp_path / "spec.pdf",
        [
            "Page 1: AlphaSensor achieves 84.6% accuracy on lab benchmarks.",
            "Page 2: AlphaSensor commercial purchase price is 450 EUR per unit.",
        ],
    )
    import modes.cpu_min.retrieval as ret_mod

    all_chunks = load_or_parse_selected_pdf(pdf)
    p1_chunks = [c for c in all_chunks if c.get("page_no") == 1]
    p2_chunks = [c for c in all_chunks if c.get("page_no") == 2]
    ret_calls = {"n": 0}

    def _staged_ret(self, st):
        ret_calls["n"] += 1
        if ret_calls["n"] == 1:
            return {"retrieved_docs": p1_chunks, "reasoning_trace": [{"node": "retrieval", "action": "r1"}]}
        return {"retrieved_docs": [*p1_chunks, *p2_chunks], "reasoning_trace": [{"node": "retrieval", "action": "r2"}]}

    monkeypatch.setattr(ret_mod.CPUMinRetrievalAgent, "run", _staged_ret)

    planner_invocations: list[tuple[str, dict]] = []

    def _mock_specialist_planner(role: str, prompt_json: str) -> str:
        payload = json.loads(prompt_json)
        planner_invocations.append((role, payload))
        return json.dumps({
            "objective": "Locate missing EUR pricing on remaining pages",
            "expected_output": "Pricing evidence in EUR",
            "confidence": 0.9,
            "reason": "llm_specialist_planned_price_recovery",
            "proposed_tasks": [
                {
                    "objective": "Retrieve EUR commercial price",
                    "target_role": "retrieval",
                    "target_query": "AlphaSensor commercial purchase price 450 EUR",
                    "target_doc_id": pdf,
                    "priority": 10,
                }
            ],
        })

    graph = build_research_rag_graph(
        "cpu_min",
        supervisor_mode="hub",
        auto_scout=False,
        specialist_planner_fn=_mock_specialist_planner,
    )
    out = graph.invoke({
        "query": "What is the purchase price of AlphaSensor in EUR?",
        "pdf_path": pdf,
        "pdf_paths": [pdf],
        "document_scope": [{"path": pdf}],
        "max_reflection_loops": 2,
    })

    assert planner_invocations, "Expected wired specialist_planner_fn to be called on corrective gap"
    assert "450" in (out.get("final_report") or "")
    assert out.get("verification_status") == "SUPPORTED"
    trace = out.get("reasoning_trace") or []
    assert any(
        ev.get("action") == "task_proposal_evaluated" and ev.get("planning_mode") == "llm_assisted"
        for ev in trace
        if isinstance(ev, dict)
    )


def test_5c_hybrid_p2p_direct_negotiation_accept_reject_and_zero_budget(tmp_path: Path, monkeypatch):
    # Case 1: ACCEPTED direct peer handoff (Fact-Checker <-> Retrieval) recovers page 2 without Hub hop
    pdf_2p = _make_pdf(
        tmp_path / "p2p_device.pdf",
        [
            "Page 1: ZetaDevice achieves 84.6% classification accuracy on standard tests.",
            "Page 2: ZetaDevice unit purchase price is 450 EUR in Europe.",
        ],
    )
    import modes.cpu_min.retrieval as ret_mod

    all_chunks = load_or_parse_selected_pdf(pdf_2p)
    p1_chunks = [c for c in all_chunks if c.get("page_no") == 1]
    p2_chunks = [c for c in all_chunks if c.get("page_no") == 2]
    calls_2p = {"n": 0}

    def _staged_ret_p2p(self, st):
        calls_2p["n"] += 1
        if calls_2p["n"] == 1:
            return {"retrieved_docs": p1_chunks, "reasoning_trace": [{"node": "retrieval", "action": "p2p_r1"}]}
        return {"retrieved_docs": [*p1_chunks, *p2_chunks], "reasoning_trace": [{"node": "retrieval", "action": "p2p_r2"}]}

    monkeypatch.setattr(ret_mod.CPUMinRetrievalAgent, "run", _staged_ret_p2p)

    g_p2p = build_research_rag_graph("cpu_min", supervisor_mode="hybrid_p2p", auto_scout=False)
    out_ok = g_p2p.invoke({
        "query": "What is the purchase price of ZetaDevice in EUR?",
        "pdf_path": pdf_2p,
        "pdf_paths": [pdf_2p],
        "max_reflection_loops": 2,
    })
    trace_ok = out_ok.get("reasoning_trace") or []
    actions_ok = [ev.get("action") for ev in trace_ok if isinstance(ev, dict)]
    assert "peer_offer_sent" in actions_ok
    assert "peer_offer_accepted" in actions_ok
    assert "peer_handoff_executed" in actions_ok
    assert "450" in (out_ok.get("final_report") or "")
    assert out_ok.get("verification_status") == "SUPPORTED"

    # Case 2: Zero budget (`max_reflection_loops=0`) MUST execute 0 P2P rounds and 0 retries
    calls_2p["n"] = 0
    out_zero = g_p2p.invoke({
        "query": "What is the purchase price of ZetaDevice in EUR?",
        "pdf_path": pdf_2p,
        "pdf_paths": [pdf_2p],
        "max_reflection_loops": 0,
    })
    assert int(out_zero.get("retry_count") or 0) == 0
    assert int(out_zero.get("peer_negotiation_rounds") or 0) == 0
    assert "peer_handoff_executed" not in [
        ev.get("action") for ev in (out_zero.get("reasoning_trace") or []) if isinstance(ev, dict)
    ]

    # Case 3: Single-page PDF lacking EUR price -> honest refusal & never SUPPORTED under hybrid_p2p
    pdf_1p = _make_pdf(
        tmp_path / "p2p_no_price.pdf",
        ["Page 1: ZetaDevice achieves 84.6% accuracy on benchmark tests."],
    )
    monkeypatch.undo()
    g_p2p_clean = build_research_rag_graph("cpu_min", supervisor_mode="hybrid_p2p", auto_scout=False)
    out_refuse = g_p2p_clean.invoke({
        "query": "What is the purchase price of ZetaDevice in EUR?",
        "pdf_path": pdf_1p,
        "pdf_paths": [pdf_1p],
        "max_reflection_loops": 1,
    })
    assert out_refuse.get("verification_status") != "SUPPORTED"
    assert not (out_refuse.get("verified_claims") or [])
