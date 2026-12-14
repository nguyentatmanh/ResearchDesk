# -*- coding: utf-8 -*-
"""
Ablation Study Matrix for Multi-Agent Research RAG.
Scientifically benchmarks 4 system configurations on identical benchmark inputs:

Config A: Naive RAG (Baseline)
          - Single query BM25 search
          - No Supervisor decomposition
          - Direct single-prompt answer (No Critic, No Fact-Checker)

Config B: Advanced RAG (Modular)
          - Supervisor Multi-Query + Weighted RRF Hybrid Retrieval + Reader SourceUnits
          - Single-pass Summarizer (No Critic self-refinement, No Fact-Checker loop)

Config C: Multi-Agent RAG (Tier-1 Inner Loop Only)
          - Supervisor + Hybrid Retrieval + Reader
          - Summarizer with Inner Generator-Critic Reflection Loop
          - No Outer Fact-Checker verification

Config D: Full Multi-Agent RAG (Tier-1 & Tier-2 Dual Loops - Flagship)
          - Full two-tier architecture:
            Tier-1: Generator-Critic Inner Loop
            Tier-2: Cross-Model Adversarial Fact-Checker with Negative Verification Guard
"""

import sys
import os
import json
import time
from pathlib import Path
from typing import Dict, Any, List

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from core.state import AgentState
from core.tools import load_or_parse_selected_pdf
from agents.agent1_retrieval.tools.bm25 import SimpleBM25
from modes.registry import get_mode_agents
from eval.strict_metrics import (
    compute_strict_citation_f1,
    compute_strict_groundedness,
    compute_strict_abstention_accuracy,
    keyword_matches_text,
)


def run_naive_rag(question: str, selected_doc: str, mode: str = "cpu_min") -> Dict[str, Any]:
    """Config A: Naive RAG - Single query BM25 + direct single-prompt answer."""
    t0 = time.perf_counter()
    pdf_path = str(ROOT_DIR / "uploads" / selected_doc) if selected_doc else None
    chunks = load_or_parse_selected_pdf(pdf_path) if pdf_path else []

    bm25 = SimpleBM25()
    if chunks:
        bm25.fit(chunks)
        hits = bm25.search(question, top_k=4)
    else:
        hits = []

    context_str = "\n".join(f"[{i+1}] {c.get('text', '')}" for i, c in enumerate(hits))

    # Basic prompt without multi-agent deliberation
    if not hits:
        answer = "Không tìm thấy thông tin liên quan trong tài liệu."
    else:
        # Simple extractive fallback from top hit
        answer = f"Dựa trên tài liệu:\n{hits[0].get('text', '')[:400]} [1]"

    latency = time.perf_counter() - t0
    return {
        "answer": answer,
        "retrieved_docs": hits,
        "latency_sec": latency,
        "critic_loops": 0,
        "outer_retries": 0,
    }


def run_advanced_rag(question: str, selected_doc: str, mode: str = "cpu_min") -> Dict[str, Any]:
    """Config B: Advanced RAG - Supervisor + Weighted Hybrid Retrieval + Reader + Single-pass Summarizer."""
    t0 = time.perf_counter()
    agents = get_mode_agents(mode)
    pdf_path = str(ROOT_DIR / "uploads" / selected_doc) if selected_doc else None

    state: AgentState = {
        "query": question,
        "question": question,
        "original_question": question,
        "mode": mode,
        "selected_doc": selected_doc,
        "pdf_path": pdf_path,
        "retry_count": 0,
        "critic_iterations": 0,
        "max_reflection_loops": 0,  # Zero loops
    }

    # 1. Retrieval
    ret_out = agents["retrieval"].run(state)
    state.update(ret_out)

    # 2. Reader
    read_out = agents["reader"].run(state)
    state.update(read_out)

    # 3. Summarizer (Single pass, no retry)
    sum_out = agents["summarizer"].run(state)
    state.update(sum_out)

    # 4. Writer
    write_out = agents["writer"].run(state)
    state.update(write_out)

    latency = time.perf_counter() - t0
    answer = state.get("final_report") or state.get("answer") or ""
    evidence = state.get("source_units") or state.get("retrieved_docs") or []

    return {
        "answer": answer,
        "retrieved_docs": evidence,
        "latency_sec": latency,
        "critic_loops": 0,
        "outer_retries": 0,
    }


def run_multi_agent_inner_only(question: str, selected_doc: str, mode: str = "cpu_min") -> Dict[str, Any]:
    """Config C: Multi-Agent Inner Loop Only - Supervisor + Retrieval + Reader + Summarizer Critic Reflection."""
    t0 = time.perf_counter()
    agents = get_mode_agents(mode)
    pdf_path = str(ROOT_DIR / "uploads" / selected_doc) if selected_doc else None

    state: AgentState = {
        "query": question,
        "question": question,
        "original_question": question,
        "mode": mode,
        "selected_doc": selected_doc,
        "pdf_path": pdf_path,
        "retry_count": 0,
        "critic_iterations": 0,
        "max_reflection_loops": 2,
    }

    ret_out = agents["retrieval"].run(state)
    state.update(ret_out)

    read_out = agents["reader"].run(state)
    state.update(read_out)

    sum_out = agents["summarizer"].run(state)
    state.update(sum_out)

    # Inner loop reflection if requested
    critic_loops = 0
    if state.get("critic_action") == "rewrite":
        critic_loops = 1
        sum_out = agents["summarizer"].run(state)
        state.update(sum_out)

    write_out = agents["writer"].run(state)
    state.update(write_out)

    latency = time.perf_counter() - t0
    answer = state.get("final_report") or state.get("answer") or ""
    evidence = state.get("source_units") or state.get("retrieved_docs") or []

    return {
        "answer": answer,
        "retrieved_docs": evidence,
        "latency_sec": latency,
        "critic_loops": critic_loops,
        "outer_retries": 0,
    }


def _percentile(values: List[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(float(v) for v in values)
    idx = min(len(ordered) - 1, max(0, int(round((pct / 100.0) * (len(ordered) - 1)))))
    return round(ordered[idx], 4)


def sample_stratified_questions(
    questions: List[Dict[str, Any]],
    num_samples: int,
    categories: List[str] | None = None,
) -> List[Dict[str, Any]]:
    """
    Round-robin stratified sampling across categories up to `min(num_samples, len(questions))`.
    Eliminates the legacy cap of 1 item per category (max 4).
    """
    target = max(0, int(num_samples))
    if target == 0 or not questions:
        return []
    by_cat: Dict[str, List[Dict[str, Any]]] = {}
    for q in questions:
        cat = str(q.get("category") or "single_hop")
        by_cat.setdefault(cat, []).append(q)

    preferred = categories or ["single_hop", "multi_hop", "table_comparison", "adversarial_trap"]
    ordered_cats = [c for c in preferred if c in by_cat] + [c for c in by_cat if c not in preferred]

    sampled: List[Dict[str, Any]] = []
    round_idx = 0
    while len(sampled) < target:
        added_any = False
        for cat in ordered_cats:
            bucket = by_cat[cat]
            if round_idx < len(bucket):
                sampled.append(bucket[round_idx])
                added_any = True
                if len(sampled) >= target:
                    break
        if not added_any:
            break
        round_idx += 1
    return sampled


def _resolve_doc_paths(item: Dict[str, Any], pdf_root: Path | None = None) -> List[str]:
    base = pdf_root or (ROOT_DIR / "uploads")
    raw_paths = item.get("pdf_paths") or []
    if isinstance(raw_paths, list) and raw_paths:
        resolved = []
        for p in raw_paths:
            if not isinstance(p, str) or not p.strip():
                continue
            cand = Path(p)
            resolved.append(str(cand if cand.is_absolute() or cand.exists() else (base / p)))
        return resolved
    selected_doc = str(item.get("selected_doc") or "").strip()
    if not selected_doc:
        return []
    cand = Path(selected_doc)
    return [str(cand if cand.is_absolute() or cand.exists() else (base / selected_doc))]


def _serialize_references_for_eval(refs: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for pos, r in enumerate(refs or [], 1):
        if not isinstance(r, dict):
            continue
        out.append({
            "ref_id": int(r.get("ref_id") or pos),
            "doc_id": str(r.get("doc_id") or ""),
            "page_no": r.get("page_no") if r.get("page_no") is not None else r.get("page"),
            "unit_id": str(r.get("unit_id") or r.get("id") or r.get("chunk_id") or ""),
            "text": str(r.get("text") or r.get("content") or r.get("preview") or "")[:2000],
        })
    return out


def _compact_retrieved_docs_for_eval(docs: List[Dict[str, Any]], *, limit: int = 12) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for d in (docs or [])[:limit]:
        if not isinstance(d, dict):
            continue
        out.append({
            "id": str(d.get("id") or d.get("unit_id") or d.get("chunk_id") or ""),
            "doc_id": str(d.get("doc_id") or d.get("title") or ""),
            "page_no": d.get("page_no") if d.get("page_no") is not None else d.get("page"),
            "unit_type": str(d.get("unit_type") or "text"),
            "score": d.get("score"),
            "text": str(d.get("text") or d.get("content") or "")[:2000],
        })
    return out


_SPECIALIST_COMPLETION_ACTIONS = frozenset({
    "cpu_min_agentic_retrieval_completed",
    "cpu_max_retrieval_completed",
    "gemini_retrieval_completed",
    "gpu_finetune_retrieval_completed",
    "gpu_max_retrieval_completed",
    "hybrid_retrieval_completed",
    "cpu_min_reading_completed",
    "cpu_max_reading_completed",
    "gemini_reading_completed",
    "gpu_finetune_reading_completed",
    "gpu_max_reading_completed",
    "hybrid_reading_completed",
    "cpu_min_summarization_completed",
    "cpu_min_page_summary_completed",
    "cpu_max_summarization_completed",
    "gemini_summarization_completed",
    "gpu_finetune_summarization_completed",
    "gpu_max_summarization_completed",
    "hybrid_summarization_completed",
    "cpu_min_fact_check_completed",
    "cpu_max_fact_check_completed",
    "gemini_fact_check_completed",
    "gpu_finetune_fact_check_completed",
    "gpu_max_fact_check_completed",
    "hybrid_fact_check_completed",
    "cpu_min_report_written",
    "cpu_max_report_written",
    "gemini_report_written",
    "gpu_finetune_report_written",
    "gpu_max_report_written",
    "hybrid_report_written",
})


def _extract_evidence_page_keys(docs: List[Dict[str, Any]]) -> List[str]:
    pages: List[str] = []
    seen: set[str] = set()
    for d in docs or []:
        if not isinstance(d, dict):
            continue
        doc_key = str(d.get("doc_id") or d.get("title") or d.get("source_path") or "doc").strip()
        pno = d.get("page_no") if d.get("page_no") is not None else d.get("page", 1)
        try:
            pno_int = int(pno)
        except (TypeError, ValueError):
            pno_int = 1
        tag = f"{doc_key}:p{pno_int}"
        if tag not in seen:
            seen.add(tag)
            pages.append(tag)
    return sorted(pages)


def _count_specialist_calls(trace: List[Dict[str, Any]]) -> int:
    hub_dispatches = [
        e for e in trace
        if e.get("action") == "supervisor_hub_dispatched"
        and str(e.get("next_role") or "").strip().lower() in {"retrieval", "reader", "summarizer", "fact_checker", "writer", "scout"}
    ]
    if hub_dispatches:
        return len(hub_dispatches)
    return sum(
        1 for e in trace
        if str(e.get("action") or "") in _SPECIALIST_COMPLETION_ACTIONS
        or (
            str(e.get("agent") or "").endswith("Agent")
            and str(e.get("action") or "").endswith(("_completed", "_written"))
        )
    )


def _invoke_compiled_graph(
    app: Any,
    question: str,
    pdf_paths: List[str],
    *,
    mode: str = "cpu_min",
    max_reflection_loops: int = 2,
    enable_reader_handoff: bool = True,
    disabled_agent_handoffs: List[str] | None = None,
    enable_retrieval_strategy_switch: bool = False,
) -> Dict[str, Any]:
    """Invokes an ALREADY-COMPILED Research RAG graph and times ONLY execution (not graph build)."""
    state: Dict[str, Any] = {
        "query": question,
        "question": question,
        "original_question": question,
        "mode": mode,
        "pdf_path": pdf_paths[0] if pdf_paths else None,
        "pdf_paths": list(pdf_paths),
        "retry_count": 0,
        "critic_iterations": 0,
        "max_reflection_loops": max(0, int(max_reflection_loops)),
        "enable_reader_handoff": bool(enable_reader_handoff),
        "disabled_agent_handoffs": list(disabled_agent_handoffs or []),
        "enable_retrieval_strategy_switch": bool(enable_retrieval_strategy_switch),
    }
    t0 = time.perf_counter()
    final_state = app.invoke(state)
    latency = time.perf_counter() - t0

    trace = [e for e in (final_state.get("reasoning_trace") or []) if isinstance(e, dict)]
    handoffs = [e for e in trace if e.get("action") == "agent_handoff"]
    reader_handoffs = [e for e in handoffs if str(e.get("sender") or "").strip().lower() == "reader"]
    handoff_counts_by_role: Dict[str, int] = {}
    for h in handoffs:
        sender = str(h.get("sender") or "unknown").strip().lower()
        handoff_counts_by_role[sender] = handoff_counts_by_role.get(sender, 0) + 1
    strategy_switch_events = [
        e for e in trace
        if e.get("action") == "retrieval_strategy_switch_outcome"
        or (
            e.get("action") == "agent_handoff"
            and str(e.get("sender") or "").strip().lower() == "retrieval"
            and "strategy" in str(e.get("reason") or e.get("message") or "").lower()
        )
    ]
    report_data = final_state.get("written_report_data") if isinstance(final_state.get("written_report_data"), dict) else {}
    # Score the audited Executive Summary narrative (matching eval/metrics.py) rather than
    # speculative Research Gap Radar hypotheses and Audit Ledger Markdown boilerplate.
    answer = (
        report_data.get("answer")
        or final_state.get("answer")
        or final_state.get("final_report")
        or ""
    )
    raw_evidence = list(final_state.get("source_units") or final_state.get("retrieved_docs") or [])
    references = report_data.get("references") if isinstance(report_data.get("references"), list) else []
    resolved_refs: List[Dict[str, Any]] = []
    if references:
        # Align positions 1..K to exact inline [1]..[K] bibliography references while retaining
        # uncited retrieved source units afterwards so Recall still penalizes missed relevant sources.
        ordered_refs = sorted(
            (r for r in references if isinstance(r, dict)),
            key=lambda r: int(r.get("ref_id") or 0),
        )
        aligned_evidence: List[Dict[str, Any]] = []
        used_unit_indices: set[int] = set()
        for ref_pos, ref in enumerate(ordered_refs, 1):
            r_id = int(ref.get("ref_id") or ref_pos)
            r_doc = str(ref.get("doc_id") or "").strip()
            r_page = ref.get("page_no")
            r_uid = str(ref.get("unit_id") or ref.get("chunk_id") or "").strip()
            matched_idx: int | None = None
            if r_uid:
                for u_idx, u in enumerate(raw_evidence):
                    if u_idx in used_unit_indices or not isinstance(u, dict):
                        continue
                    if str(u.get("id") or u.get("unit_id") or u.get("chunk_id") or "").strip() == r_uid:
                        matched_idx = u_idx
                        break
            if matched_idx is None:
                for u_idx, u in enumerate(raw_evidence):
                    if u_idx in used_unit_indices or not isinstance(u, dict):
                        continue
                    if str(u.get("doc_id") or "").strip() == r_doc and u.get("page_no") == r_page:
                        matched_idx = u_idx
                        break
            if matched_idx is not None:
                used_unit_indices.add(matched_idx)
                matched_u = raw_evidence[matched_idx]
                aligned_evidence.append(matched_u)
                resolved_refs.append({
                    "ref_id": r_id,
                    "doc_id": str(matched_u.get("doc_id") or r_doc),
                    "page_no": matched_u.get("page_no") if matched_u.get("page_no") is not None else r_page,
                    "unit_id": str(matched_u.get("id") or matched_u.get("unit_id") or r_uid),
                    "text": str(matched_u.get("text") or matched_u.get("content") or ref.get("preview") or ""),
                })
            else:
                fallback_u = {
                    "ref_id": r_id,
                    "doc_id": r_doc,
                    "page_no": r_page,
                    "unit_id": r_uid or f"ref_{r_id}",
                    "text": str(ref.get("text") or ref.get("preview") or ""),
                }
                aligned_evidence.append(fallback_u)
                resolved_refs.append(fallback_u)
        for u_idx, u in enumerate(raw_evidence):
            if u_idx not in used_unit_indices:
                aligned_evidence.append(u)
        evidence = aligned_evidence
    else:
        evidence = raw_evidence

    return {
        "answer": answer,
        "answer_status": str(final_state.get("answer_status") or ""),
        "retrieved_docs": evidence,
        "references": resolved_refs,
        "evidence_pages": _extract_evidence_page_keys(raw_evidence),
        "latency_sec": latency,
        "critic_loops": int(final_state.get("critic_iterations", 0)),
        "outer_retries": int(final_state.get("retry_count", 0)),
        "handoff_count": len(handoffs),
        "reader_handoff_count": len(reader_handoffs),
        "handoff_counts_by_role": handoff_counts_by_role,
        "strategy_switch_count": len(strategy_switch_events),
        "specialist_calls": _count_specialist_calls(trace),
        "handoff_pairs": [f"{h.get('sender')}->{h.get('recipient')}" for h in handoffs],
        "reasoning_trace": trace,
    }


def run_graph_variant(
    question: str,
    pdf_paths: List[str],
    *,
    mode: str = "cpu_min",
    max_reflection_loops: int = 2,
    parallel_retrieval: bool = False,
    auto_scout: bool = False,
    enable_reader_handoff: bool = True,
) -> Dict[str, Any]:
    """Run the real compiled Research RAG graph with explicit handoff/parallel/Reader toggles."""
    from core.graph import build_research_rag_graph

    app = build_research_rag_graph(
        mode=mode,
        auto_scout=auto_scout,
        parallel_retrieval=parallel_retrieval,
        enable_reader_handoff=enable_reader_handoff,
    )
    return _invoke_compiled_graph(
        app,
        question,
        pdf_paths,
        mode=mode,
        max_reflection_loops=max_reflection_loops,
        enable_reader_handoff=enable_reader_handoff,
    )


def _run_paired_graph_ablation(
    questions: List[Dict[str, Any]],
    *,
    experiment_type: str,
    label_off: str,
    label_on: str,
    mode: str = "cpu_min",
    pdf_root: Path | None = None,
    parallel_retrieval: bool = False,
    loops_off: int = 0,
    loops_on: int = 2,
    reader_handoff_off: bool = True,
    reader_handoff_on: bool = True,
    supervisor_mode_off: str = "pipeline",
    supervisor_mode_on: str = "pipeline",
    disabled_handoffs_off: List[str] | None = None,
    disabled_handoffs_on: List[str] | None = None,
    strategy_switch_off: bool = False,
    strategy_switch_on: bool = False,
    target_role: str | None = None,
    warm_pdf_cache: bool = True,
    repeats: int = 1,
) -> Dict[str, Any]:
    """
    Core fair paired ablation runner:
      - Pre-compiles both graphs BEFORE starting any latency timers.
      - Optionally pre-warms PDF parse cache once.
      - Alternates execution order `(off->on)` vs `(on->off)` per question and per repeat
        to eliminate ordering and cache-warmup bias.
      - Excludes `is_unanswerable=True` questions from average Strict Citation F1 (scoring them
        strictly via Abstention Accuracy & Groundedness) and reports `citation_f1_scored_count`.
      - Reports trace-verified actual handoff firing, question-level credit attribution,
        overhead-only triggers, before/after evidence pages & citation coverage, and empirical latency.
    """
    from core.graph import build_research_rag_graph

    rep_count = max(1, int(repeats))
    if warm_pdf_cache:
        warmed_paths: set[str] = set()
        for q in questions:
            for p in _resolve_doc_paths(q, pdf_root=pdf_root):
                if p and p not in warmed_paths and os.path.isfile(p):
                    warmed_paths.add(p)
                    try:
                        load_or_parse_selected_pdf(p)
                    except Exception:
                        pass

    app_off = build_research_rag_graph(
        mode=mode,
        auto_scout=False,
        parallel_retrieval=parallel_retrieval,
        enable_reader_handoff=reader_handoff_off,
        supervisor_mode=supervisor_mode_off,
        disabled_agent_handoffs=disabled_handoffs_off,
    )
    app_on = build_research_rag_graph(
        mode=mode,
        auto_scout=False,
        parallel_retrieval=parallel_retrieval,
        enable_reader_handoff=reader_handoff_on,
        supervisor_mode=supervisor_mode_on,
        disabled_agent_handoffs=disabled_handoffs_on,
    )

    per_question: List[Dict[str, Any]] = []
    off_metrics: List[Dict[str, Any]] = []
    on_metrics: List[Dict[str, Any]] = []
    lat_off_all: List[float] = []
    lat_on_all: List[float] = []
    lat_on_no_handoff: List[float] = []
    lat_on_with_handoff: List[float] = []
    lat_on_with_reader_handoff: List[float] = []

    improved = 0
    degraded = 0
    unchanged = 0
    handoff_triggered = 0
    handoff_improved = 0
    handoff_degraded = 0
    reader_handoff_triggered = 0
    reader_handoff_improved = 0
    reader_handoff_degraded = 0
    total_handoff_events = 0
    target_behavior_triggered_count = 0
    target_behavior_events_total = 0
    overhead_only_count = 0
    multi_handoff_question_count = 0
    extra_specialist_calls_total = 0
    evidence_pages_added_total = 0
    clean_target = str(target_role or "").strip().lower() or None

    for idx, q in enumerate(questions, 1):
        qid = str(q.get("id") or f"q_{idx}")
        prompt = str(q.get("question") or q.get("query") or "")
        pdf_paths = _resolve_doc_paths(q, pdf_root=pdf_root)
        is_unanswerable = bool(q.get("is_unanswerable", False)) or q.get("category") == "adversarial_trap"
        gold_keywords = list(q.get("gold_keywords") or [])
        gold_sources = q.get("gold_sources")

        off_lats: List[float] = []
        on_lats: List[float] = []
        res_off: Dict[str, Any] = {}
        res_on: Dict[str, Any] = {}
        orders_used: List[str] = []

        for rep in range(rep_count):
            run_on_first = ((idx + rep) % 2 == 0)
            orders_used.append("on_first" if run_on_first else "off_first")
            if run_on_first:
                r_on = _invoke_compiled_graph(
                    app_on, prompt, pdf_paths, mode=mode,
                    max_reflection_loops=loops_on, enable_reader_handoff=reader_handoff_on,
                    disabled_agent_handoffs=disabled_handoffs_on,
                    enable_retrieval_strategy_switch=strategy_switch_on,
                )
                r_off = _invoke_compiled_graph(
                    app_off, prompt, pdf_paths, mode=mode,
                    max_reflection_loops=loops_off, enable_reader_handoff=reader_handoff_off,
                    disabled_agent_handoffs=disabled_handoffs_off,
                    enable_retrieval_strategy_switch=strategy_switch_off,
                )
            else:
                r_off = _invoke_compiled_graph(
                    app_off, prompt, pdf_paths, mode=mode,
                    max_reflection_loops=loops_off, enable_reader_handoff=reader_handoff_off,
                    disabled_agent_handoffs=disabled_handoffs_off,
                    enable_retrieval_strategy_switch=strategy_switch_off,
                )
                r_on = _invoke_compiled_graph(
                    app_on, prompt, pdf_paths, mode=mode,
                    max_reflection_loops=loops_on, enable_reader_handoff=reader_handoff_on,
                    disabled_agent_handoffs=disabled_handoffs_on,
                    enable_retrieval_strategy_switch=strategy_switch_on,
                )
            off_lats.append(r_off["latency_sec"])
            on_lats.append(r_on["latency_sec"])
            res_off = r_off
            res_on = r_on

        med_off_lat = _percentile(off_lats, 50)
        med_on_lat = _percentile(on_lats, 50)

        def _score(res: Dict[str, Any]) -> Dict[str, Any]:
            ans = res["answer"]
            ev = res["retrieved_docs"]
            refs = res.get("references") or None
            ground = compute_strict_groundedness(
                ans,
                ev,
                is_unanswerable=is_unanswerable,
                references=refs,
            )
            abstain = compute_strict_abstention_accuracy(ans, is_unanswerable)
            if is_unanswerable:
                # Unanswerable traps are excluded from Citation F1 averages and scored via abstention + groundedness
                composite = round((ground + abstain) / 2.0, 4)
                return {
                    "citation_precision": None,
                    "citation_recall": None,
                    "citation_f1": None,
                    "groundedness": ground,
                    "abstention": abstain,
                    "keyword_recall": None,
                    "composite": composite,
                }
            p, r, f1 = compute_strict_citation_f1(
                ans,
                ev,
                gold_keywords,
                is_unanswerable=False,
                gold_sources=gold_sources,
                references=refs,
            )
            kw_hits = (
                sum(1 for kw in gold_keywords if kw and keyword_matches_text(kw, ans)) / len(gold_keywords)
                if gold_keywords
                else 0.0
            )
            composite = round((f1 + ground + abstain + kw_hits) / 4.0, 4)
            return {
                "citation_precision": p,
                "citation_recall": r,
                "citation_f1": f1,
                "groundedness": ground,
                "abstention": abstain,
                "keyword_recall": round(kw_hits, 4),
                "composite": composite,
            }

        m_off = _score(res_off)
        m_on = _score(res_on)
        off_metrics.append(m_off)
        on_metrics.append(m_on)
        lat_off_all.append(med_off_lat)
        lat_on_all.append(med_on_lat)

        delta = round(m_on["composite"] - m_off["composite"], 4)
        if delta > 1e-4:
            outcome = "improved"
            improved += 1
        elif delta < -1e-4:
            outcome = "degraded"
            degraded += 1
        else:
            outcome = "unchanged"
            unchanged += 1

        on_handoffs = int(res_on.get("handoff_count") or 0)
        total_handoff_events += on_handoffs
        if on_handoffs >= 2:
            multi_handoff_question_count += 1

        triggered = on_handoffs > 0
        reader_triggered = int(res_on.get("reader_handoff_count") or 0) > 0
        if clean_target == "retrieval_strategy_switch":
            target_count = int(res_on.get("strategy_switch_count") or 0)
        elif clean_target:
            target_count = int((res_on.get("handoff_counts_by_role") or {}).get(clean_target, 0))
        else:
            target_count = on_handoffs
        target_triggered = target_count > 0
        if target_triggered:
            target_behavior_triggered_count += 1
            target_behavior_events_total += target_count
        overhead_only = bool((target_triggered if clean_target else triggered) and outcome != "improved")
        if overhead_only:
            overhead_only_count += 1

        extra_calls = int(res_on.get("specialist_calls") or 0) - int(res_off.get("specialist_calls") or 0)
        extra_specialist_calls_total += extra_calls

        pages_before = list(res_off.get("evidence_pages") or [])
        pages_after = list(res_on.get("evidence_pages") or [])
        pages_added = [pg for pg in pages_after if pg not in set(pages_before)]
        evidence_pages_added_total += len(pages_added)

        if triggered:
            handoff_triggered += 1
            lat_on_with_handoff.append(med_on_lat)
            if outcome == "improved":
                handoff_improved += 1
            elif outcome == "degraded":
                handoff_degraded += 1
        else:
            lat_on_no_handoff.append(med_on_lat)

        if reader_triggered:
            reader_handoff_triggered += 1
            lat_on_with_reader_handoff.append(med_on_lat)
            if outcome == "improved":
                reader_handoff_improved += 1
            elif outcome == "degraded":
                reader_handoff_degraded += 1

        per_question.append(
            {
                "id": qid,
                "category": q.get("category", "unspecified"),
                "question": prompt,
                "is_unanswerable": is_unanswerable,
                "gold_keywords": list(gold_keywords),
                "gold_sources": [list(gs) for gs in gold_sources] if gold_sources else [],
                "order": orders_used[0] if len(orders_used) == 1 else orders_used,
                "outcome": outcome,
                "composite_delta": delta,
                "handoff_triggered": triggered,
                "reader_handoff_triggered": reader_triggered,
                "target_behavior_triggered": target_triggered,
                "target_behavior_count": target_count,
                "overhead_only": overhead_only,
                "handoff_count": on_handoffs,
                "reader_handoff_count": int(res_on.get("reader_handoff_count") or 0),
                "handoff_pairs": list(res_on.get("handoff_pairs") or []),
                "extra_specialist_calls": extra_calls,
                "evidence_pages_before": pages_before,
                "evidence_pages_after": pages_after,
                "evidence_pages_added": pages_added,
                "citation_coverage_before": m_off.get("citation_recall"),
                "citation_coverage_after": m_on.get("citation_recall"),
                "off": {
                    **m_off,
                    "latency_sec": med_off_lat,
                    "specialist_calls": int(res_off.get("specialist_calls") or 0),
                    "answer": res_off["answer"],
                    "answer_status": res_off.get("answer_status", ""),
                    "answer_preview": res_off["answer"][:220],
                    "references": _serialize_references_for_eval(res_off.get("references") or []),
                    "retrieved_docs": _compact_retrieved_docs_for_eval(res_off.get("retrieved_docs") or []),
                },
                "on": {
                    **m_on,
                    "latency_sec": med_on_lat,
                    "specialist_calls": int(res_on.get("specialist_calls") or 0),
                    "strategy_switch_count": int(res_on.get("strategy_switch_count") or 0),
                    "handoff_counts_by_role": dict(res_on.get("handoff_counts_by_role") or {}),
                    "answer": res_on["answer"],
                    "answer_status": res_on.get("answer_status", ""),
                    "answer_preview": res_on["answer"][:220],
                    "references": _serialize_references_for_eval(res_on.get("references") or []),
                    "retrieved_docs": _compact_retrieved_docs_for_eval(res_on.get("retrieved_docs") or []),
                },
            }
        )

    def _avg_non_null(rows: List[Dict[str, Any]], key: str) -> tuple[float, int]:
        vals = [float(row[key]) for row in rows if row.get(key) is not None]
        return (round(sum(vals) / len(vals), 4), len(vals)) if vals else (0.0, 0)

    off_f1, f1_n = _avg_non_null(off_metrics, "citation_f1")
    on_f1, _ = _avg_non_null(on_metrics, "citation_f1")
    off_cit_cov, _ = _avg_non_null(off_metrics, "citation_recall")
    on_cit_cov, _ = _avg_non_null(on_metrics, "citation_recall")
    off_kw, kw_n = _avg_non_null(off_metrics, "keyword_recall")
    on_kw, _ = _avg_non_null(on_metrics, "keyword_recall")
    off_gr, _ = _avg_non_null(off_metrics, "groundedness")
    on_gr, _ = _avg_non_null(on_metrics, "groundedness")
    off_ab, _ = _avg_non_null(off_metrics, "abstention")
    on_ab, _ = _avg_non_null(on_metrics, "abstention")
    off_comp, _ = _avg_non_null(off_metrics, "composite")
    on_comp, _ = _avg_non_null(on_metrics, "composite")

    lat_off_p50 = _percentile(lat_off_all, 50)
    lat_off_p95 = _percentile(lat_off_all, 95)
    lat_on_p50 = _percentile(lat_on_all, 50)
    lat_on_p95 = _percentile(lat_on_all, 95)

    return {
        "experiment_type": experiment_type,
        "blind_inference": True,
        "mode": mode,
        "parallel_retrieval": parallel_retrieval,
        "total_questions": len(questions),
        "citation_f1_scored_count": f1_n,
        "keyword_recall_scored_count": kw_n,
        "unanswerable_count": len(questions) - f1_n,
        "repeats": rep_count,
        "order_alternated": True,
        "graph_precompiled": True,
        label_off: {
            "citation_f1": off_f1,
            "citation_f1_scored_count": f1_n,
            "citation_coverage": off_cit_cov,
            "groundedness": off_gr,
            "abstention": off_ab,
            "keyword_recall": off_kw,
            "composite": off_comp,
            "latency_p50_s": lat_off_p50,
            "latency_p95_s": lat_off_p95,
        },
        label_on: {
            "citation_f1": on_f1,
            "citation_f1_scored_count": f1_n,
            "citation_coverage": on_cit_cov,
            "groundedness": on_gr,
            "abstention": on_ab,
            "keyword_recall": on_kw,
            "composite": on_comp,
            "latency_p50_s": lat_on_p50,
            "latency_p95_s": lat_on_p95,
            "latency_no_handoff_p50_s": _percentile(lat_on_no_handoff, 50),
            "latency_no_handoff_p95_s": _percentile(lat_on_no_handoff, 95),
            "latency_with_handoff_p50_s": _percentile(lat_on_with_handoff, 50),
            "latency_with_handoff_p95_s": _percentile(lat_on_with_handoff, 95),
            "latency_with_reader_handoff_p50_s": _percentile(lat_on_with_reader_handoff, 50),
            "latency_with_reader_handoff_p95_s": _percentile(lat_on_with_reader_handoff, 95),
        },
        "deltas_pp": {
            "citation_f1_pp": round((on_f1 - off_f1) * 100.0, 2),
            "groundedness_pp": round((on_gr - off_gr) * 100.0, 2),
            "abstention_pp": round((on_ab - off_ab) * 100.0, 2),
            "keyword_recall_pp": round((on_kw - off_kw) * 100.0, 2),
            "composite_delta": round(on_comp - off_comp, 4),
            "latency_delta_p50_s": round(lat_on_p50 - lat_off_p50, 4),
            "latency_delta_p95_s": round(lat_on_p95 - lat_off_p95, 4),
        },
        "outcomes": {
            "improved": improved,
            "degraded": degraded,
            "unchanged": unchanged,
            "improved_count": improved,
            "regressed_count": degraded,
            "unchanged_count": unchanged,
            "handoff_triggered": handoff_triggered,
            "actual_handoff_triggered_count": handoff_triggered,
            "total_handoff_events": total_handoff_events,
            "target_behavior_triggered_count": target_behavior_triggered_count,
            "target_behavior_events_total": target_behavior_events_total,
            "overhead_only_count": overhead_only_count,
            "multi_handoff_question_count": multi_handoff_question_count,
            "credit_attribution_level": "question_level_only",
            "extra_specialist_calls_total": extra_specialist_calls_total,
            "mean_extra_specialist_calls": round(extra_specialist_calls_total / len(questions), 3) if questions else 0.0,
            "evidence_pages_added_total": evidence_pages_added_total,
            "citation_coverage_before_mean": off_cit_cov,
            "citation_coverage_after_mean": on_cit_cov,
            "handoff_improved": handoff_improved,
            "handoff_degraded": handoff_degraded,
            "handoff_yield": round(handoff_improved / handoff_triggered, 4) if handoff_triggered else 0.0,
            "reader_handoff_triggered": reader_handoff_triggered,
            "reader_handoff_improved": reader_handoff_improved,
            "reader_handoff_degraded": reader_handoff_degraded,
            "reader_handoff_yield": (
                round(reader_handoff_improved / reader_handoff_triggered, 4)
                if reader_handoff_triggered else 0.0
            ),
        },
        "per_question": per_question,
    }


def run_paired_handoff_ablation(
    questions: List[Dict[str, Any]],
    *,
    mode: str = "cpu_min",
    pdf_root: Path | None = None,
    parallel_retrieval: bool = False,
    max_reflection_loops_on: int = 2,
    warm_pdf_cache: bool = True,
    repeats: int = 1,
) -> Dict[str, Any]:
    """
    Fair graph-level paired ablation toggling ONLY supervised reflection budget:
      - handoff_off: `max_reflection_loops = 0`
      - handoff_on:  `max_reflection_loops = max_reflection_loops_on`
    Measures the combined effect of all allowed handoffs under identical graph/docs/mode.
    """
    return _run_paired_graph_ablation(
        questions,
        experiment_type="handoff_budget_ablation",
        label_off="handoff_off",
        label_on="handoff_on",
        mode=mode,
        pdf_root=pdf_root,
        parallel_retrieval=parallel_retrieval,
        loops_off=0,
        loops_on=max_reflection_loops_on,
        reader_handoff_off=True,
        reader_handoff_on=True,
        warm_pdf_cache=warm_pdf_cache,
        repeats=repeats,
    )


def run_isolated_reader_handoff_ablation(
    questions: List[Dict[str, Any]],
    *,
    mode: str = "cpu_min",
    pdf_root: Path | None = None,
    parallel_retrieval: bool = False,
    max_reflection_loops: int = 2,
    warm_pdf_cache: bool = True,
    repeats: int = 2,
) -> Dict[str, Any]:
    """
    Strictly isolates the causal contribution of Reader's autonomous table-handoff proposal:
      - reader_handoff_off: `max_reflection_loops = 2`, `enable_reader_handoff = False`
                            (Summarizer & Fact-Checker handoffs remain identical!)
      - reader_handoff_on:  `max_reflection_loops = 2`, `enable_reader_handoff = True`
    Pre-compiles graphs, alternates order per question/repeat, and excludes unanswerable
    traps from the Citation F1 average.
    """
    return _run_paired_graph_ablation(
        questions,
        experiment_type="isolated_reader_handoff_ablation",
        label_off="reader_handoff_off",
        label_on="reader_handoff_on",
        mode=mode,
        pdf_root=pdf_root,
        parallel_retrieval=parallel_retrieval,
        loops_off=max_reflection_loops,
        loops_on=max_reflection_loops,
        reader_handoff_off=False,
        reader_handoff_on=True,
        warm_pdf_cache=warm_pdf_cache,
        repeats=repeats,
    )


def run_pipeline_vs_hub_ablation(
    questions: List[Dict[str, Any]],
    *,
    mode: str = "cpu_min",
    pdf_root: Path | None = None,
    parallel_retrieval: bool = False,
    max_reflection_loops: int = 2,
    warm_pdf_cache: bool = True,
    repeats: int = 3,
) -> Dict[str, Any]:
    """
    Fair graph-level paired ablation comparing fixed `pipeline` vs Hub-and-Spoke `hub` orchestration
    under identical questions, PDFs, mode, reflection budget, alternated order, and repeated timing.
    """
    return _run_paired_graph_ablation(
        questions,
        experiment_type="pipeline_vs_hub_ablation",
        label_off="pipeline",
        label_on="hub",
        mode=mode,
        pdf_root=pdf_root,
        parallel_retrieval=parallel_retrieval,
        loops_off=max_reflection_loops,
        loops_on=max_reflection_loops,
        reader_handoff_off=True,
        reader_handoff_on=True,
        supervisor_mode_off="pipeline",
        supervisor_mode_on="hub",
        warm_pdf_cache=warm_pdf_cache,
        repeats=repeats,
    )


def run_per_agent_autonomy_ablation(
    questions: List[Dict[str, Any]],
    *,
    roles: List[str] | None = None,
    mode: str = "cpu_min",
    supervisor_mode: str = "hub",
    pdf_root: Path | None = None,
    parallel_retrieval: bool = False,
    max_reflection_loops: int = 2,
    warm_pdf_cache: bool = True,
    repeats: int = 1,
) -> Dict[str, Any]:
    """
    Per-agent autonomy ablation: isolates each specialist's individual behavior under identical
    questions, PDFs, mode, `supervisor_mode`, and `max_reflection_loops`:
      - Specialist roles (`reader`, `retrieval`, `summarizer`, `fact_checker`, `writer`):
        toggles `disabled_agent_handoffs=[role]` (off) vs `disabled_agent_handoffs=[]` (on).
      - `retrieval_strategy_switch`: toggles `enable_retrieval_strategy_switch=False` (off)
        vs `True` (on) with all role handoffs kept identical.
    """
    target_roles = list(roles or ["reader", "retrieval", "summarizer", "fact_checker", "writer"])
    per_role: Dict[str, Any] = {}
    for role in target_roles:
        clean_role = str(role).strip().lower()
        if clean_role == "retrieval_strategy_switch":
            per_role[clean_role] = _run_paired_graph_ablation(
                questions,
                experiment_type="per_agent_autonomy_ablation:retrieval_strategy_switch",
                label_off="retrieval_strategy_switch_off",
                label_on="retrieval_strategy_switch_on",
                mode=mode,
                pdf_root=pdf_root,
                parallel_retrieval=parallel_retrieval,
                loops_off=max_reflection_loops,
                loops_on=max_reflection_loops,
                reader_handoff_off=True,
                reader_handoff_on=True,
                supervisor_mode_off=supervisor_mode,
                supervisor_mode_on=supervisor_mode,
                disabled_handoffs_off=[],
                disabled_handoffs_on=[],
                strategy_switch_off=False,
                strategy_switch_on=True,
                target_role="retrieval_strategy_switch",
                warm_pdf_cache=warm_pdf_cache,
                repeats=repeats,
            )
        else:
            per_role[clean_role] = _run_paired_graph_ablation(
                questions,
                experiment_type=f"per_agent_autonomy_ablation:{clean_role}",
                label_off=f"{clean_role}_handoff_off",
                label_on=f"{clean_role}_handoff_on",
                mode=mode,
                pdf_root=pdf_root,
                parallel_retrieval=parallel_retrieval,
                loops_off=max_reflection_loops,
                loops_on=max_reflection_loops,
                reader_handoff_off=(clean_role != "reader"),
                reader_handoff_on=True,
                supervisor_mode_off=supervisor_mode,
                supervisor_mode_on=supervisor_mode,
                disabled_handoffs_off=[clean_role],
                disabled_handoffs_on=[],
                target_role=clean_role,
                warm_pdf_cache=warm_pdf_cache,
                repeats=repeats,
            )
    return {
        "experiment_type": "per_agent_autonomy_ablation",
        "budget_controlled": True,
        "max_reflection_loops": max_reflection_loops,
        "mode": mode,
        "supervisor_mode": supervisor_mode,
        "sample_count": len(questions),
        "roles_evaluated": target_roles,
        "per_role": per_role,
    }


def run_full_multi_agent(question: str, selected_doc: str, mode: str = "cpu_min") -> Dict[str, Any]:
    """Config D: Full Multi-Agent RAG - Two-Tier Dual Loops (Inner Critic + Outer Fact-Checker)."""
    pdf_paths = [str(ROOT_DIR / "uploads" / selected_doc)] if selected_doc else []
    return run_graph_variant(question, pdf_paths, mode=mode, max_reflection_loops=2)


def execute_ablation_matrix(mode: str = "cpu_min", num_samples: int = 8):
    print("\n" + "=" * 90)
    print(f" ABLATION STUDY MATRIX: Mode = '{mode}', num_samples = {num_samples}")
    print(f" Benchmarking 4 Architectural Configurations on Standardized Research Set")
    print("=" * 90)

    bench_file = ROOT_DIR / "eval" / "benchmark_120.jsonl"
    questions: List[Dict[str, Any]] = []
    with open(bench_file, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                questions.append(json.loads(line))

    sampled = sample_stratified_questions(questions, num_samples)

    configs = [
        ("Config A: Naive RAG (BM25 + Direct Prompt)", run_naive_rag),
        ("Config B: Advanced RAG (Weighted RRF + No Loops)", run_advanced_rag),
        ("Config C: Multi-Agent (Tier-1 Inner Loop Only)", run_multi_agent_inner_only),
        ("Config D: Full Multi-Agent (Tier-1 & Tier-2 Dual Loops)", run_full_multi_agent),
    ]

    matrix_results = {}

    for config_name, runner_fn in configs:
        print(f"\n>>> Running: {config_name} ...")
        f1_list = []
        ground_list = []
        abstain_list = []
        lat_list = []

        for q in sampled:
            selected_doc = q.get("selected_doc", "")
            is_unanswerable = bool(q.get("is_unanswerable", False)) or q.get("category") == "adversarial_trap"
            gold_keywords = q.get("gold_keywords", [])
            gold_sources = q.get("gold_sources")

            res = runner_fn(q["question"], selected_doc, mode=mode)
            ans = res["answer"]
            ev = res["retrieved_docs"]

            if not is_unanswerable:
                _, _, f1 = compute_strict_citation_f1(
                    ans,
                    ev,
                    gold_keywords,
                    is_unanswerable=False,
                    gold_sources=gold_sources,
                )
                f1_list.append(f1)
            ground = compute_strict_groundedness(ans, ev, is_unanswerable)
            abstain = compute_strict_abstention_accuracy(ans, is_unanswerable)

            ground_list.append(ground)
            abstain_list.append(abstain)
            lat_list.append(res["latency_sec"])

        avg_f1 = sum(f1_list) / len(f1_list) if f1_list else 0.0
        avg_ground = sum(ground_list) / len(ground_list) if ground_list else 0.0
        avg_abstain = sum(abstain_list) / len(abstain_list) if abstain_list else 0.0

        matrix_results[config_name] = {
            "sample_count": len(sampled),
            "strict_f1": avg_f1,
            "strict_groundedness": avg_ground,
            "strict_abstention": avg_abstain,
            "latency_p50_s": _percentile(lat_list, 50),
            "latency_p95_s": _percentile(lat_list, 95),
        }

    # Print Final Markdown Matrix
    print("\n" + "=" * 118)
    print(" SUMMARY ABLATION STUDY RESULTS MATRIX")
    print("=" * 118)
    print(f"{'Configuration':<42} | {'Strict Citation F1':<18} | {'Strict Groundedness':<19} | {'Strict Abstention':<17} | {'p50 / p95'}")
    print("-" * 118)
    for cfg, stats in matrix_results.items():
        print(
            f"{cfg:<42} | "
            f"{stats['strict_f1']*100:>16.1f}% | "
            f"{stats['strict_groundedness']*100:>17.1f}% | "
            f"{stats['strict_abstention']*100:>15.1f}% | "
            f"{stats['latency_p50_s']:>5.2f}s / {stats['latency_p95_s']:>5.2f}s"
        )
    print("=" * 118 + "\n")

    return matrix_results


if __name__ == "__main__":
    mode_target = sys.argv[1] if len(sys.argv) > 1 else "cpu_min"
    num_target = int(sys.argv[2]) if len(sys.argv) > 2 else 8
    execute_ablation_matrix(mode_target, num_samples=num_target)

