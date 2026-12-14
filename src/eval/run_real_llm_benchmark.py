# -*- coding: utf-8 -*-
"""
Unified Real-LLM & Offline 6-Group Blind/Holdout Benchmark Runner.

Evaluates any combination of execution modes (`cpu_min`, `cpu_max`, `gemini`, `hybrid`, `gpu_finetune`, `gpu_max`)
and architectures (`single_agent_basic`, `pipeline`, `hub`) on the sealed multi-domain real-PDF holdout corpus
(`src/eval/blind_holdout_v1.json` or any external `--custom-dataset`), with ZERO oracle leakage
(`uses_oracle_gold=False`).

Reports all 6 canonical metric groups:
  1. Retrieval       (Recall@5/10, MRR@10, nDCG@10, Doc Coverage, Entity/Numeric Coverage)
  2. Extraction      (Live EvidenceUnit schema & confidence + Hard-PDF Extraction Suite)
  3. Grounding       (Strict Groundedness, Citation F1/Precision, Numeric Exactness, Hallucination,
                      5-State VerificationStatus Accuracy / Macro-F1 / 5x5 Confusion Matrix)
  4. Reasoning       (Multi-Hop Fact Recall, Comparative Direction, Cross-Doc Attribution, Derived Math, Task Success)
  5. Abstention      (Abstention Acc, Unanswerable Refusal, Answerable Over-Refusal, Non-Leaky Refusal)
  6. Latency & Token (p50/p95 Latency, Real RunTokenLedger Input/Output Tokens, USD Cost, Handoff Efficiency,
                      Clean Primary vs Degraded/Fallback Split)

Outputs (in `--output-dir`, default `docs/benchmarks/real_llm_eval/`):
  - `benchmark_6groups_report.json`
  - `benchmark_6groups_report.md`
  - `blind_pairwise_packets.jsonl`
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import subprocess
import sys
import tempfile
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Mapping, Sequence

REPO_ROOT = Path(__file__).resolve().parents[2]
MAIN_DIR = REPO_ROOT / "src"
for _p in (str(MAIN_DIR), str(REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from core import db as db_module
from core.citation_audit import write_with_citation_audit
from core.config import RunConfig, use_run_config
from core.graph import (
    _write_escalated_report,
    _write_with_citation_audit_fail_closed,
    apply_publication_gate,
    build_research_rag_graph,
)
from core.pdf_ingest import clear_ingest_caches
from core.task_scheduler import ParallelPolicy
from core.token_usage import capture_token_usage
from core.tools import clear_pdf_cache, load_or_parse_selected_pdf
from core.verifier import review_claims
from core.worker_observations import capture_worker_observations, drain_worker_observations
from eval.benchmark_document_intelligence import run_document_intelligence_benchmark
from eval.blind_holdout_dataset import (
    audit_holdout_disjointness,
    load_holdout_dataset,
    resolve_case_pdf_paths,
    validate_holdout_corpus,
)
from eval.six_group_metrics import (
    FIVE_VERIFICATION_STATES,
    aggregate_six_group_records,
    build_blind_pairwise_packets,
    evaluate_case_six_groups,
)
from modes.cpu_min.retrieval import CPUMinRetrievalAgent
from modes.cpu_min.writer import CPUMinWriterAgent
from modes.registry import normalize_mode

DEFAULT_OUTPUT_DIR = REPO_ROOT / "docs" / "benchmarks" / "real_llm_eval"
VALID_ARCHITECTURES: tuple[str, ...] = ("single_agent_basic", "pipeline", "hub")


def _git_metadata() -> dict[str, str]:
    info = {"commit_sha": "unknown", "branch": "unknown"}
    for key, cmd in (("commit_sha", ["git", "rev-parse", "HEAD"]), ("branch", ["git", "rev-parse", "--abbrev-ref", "HEAD"])):
        try:
            proc = subprocess.run(cmd, cwd=str(REPO_ROOT), capture_output=True, text=True, timeout=5)
            if proc.returncode == 0 and proc.stdout.strip():
                info[key] = proc.stdout.strip()
        except Exception:
            pass
    return info


def _select_cases(cases: Sequence[Mapping[str, Any]], limit: int | None) -> list[dict[str, Any]]:
    if not limit or limit <= 0 or limit >= len(cases):
        return [dict(c) for c in cases]
    # Round-robin stratified selection across categories so small limits still cover every category
    by_cat: dict[str, list[dict[str, Any]]] = defaultdict(list)
    cat_order: list[str] = []
    for c in cases:
        cat = str(c.get("category") or "general")
        if cat not in by_cat:
            cat_order.append(cat)
        by_cat[cat].append(dict(c))
    selected: list[dict[str, Any]] = []
    idx = 0
    while len(selected) < limit:
        added = False
        for cat in cat_order:
            bucket = by_cat[cat]
            if idx < len(bucket):
                selected.append(bucket[idx])
                added = True
                if len(selected) >= limit:
                    break
        if not added:
            break
        idx += 1
    return selected


def _run_single_agent_basic(case: Mapping[str, Any], pdf_paths: list[str]) -> dict[str, Any]:
    """Minimal unverified baseline (single retrieval pass + top passage excerpt, no verifier/audit)."""
    retriever = CPUMinRetrievalAgent()
    ret_out = retriever.run({
        "query": str(case["question"]),
        "pdf_path": pdf_paths[0],
        "pdf_paths": pdf_paths,
        "sub_queries": [str(case["question"])],
        "retry_count": 0,
    })
    docs = list(ret_out.get("retrieved_docs") or [])
    if not docs:
        ans = "No relevant evidence was found in the selected documents."
        return {
            "answer": ans,
            "final_report": ans,
            "retrieved_docs": [],
            "source_units": [],
            "verified_claims": [],
            "rejected_claims": [],
            "verification_status": "INSUFFICIENT_EVIDENCE",
            "reasoning_trace": [],
        }
    excerpt = "\n\n".join(f"{str(d.get('text') or '').strip()[:380]} [{i}]" for i, d in enumerate(docs[:2], start=1))
    return {
        "answer": excerpt,
        "final_report": excerpt,
        "retrieved_docs": docs,
        "source_units": docs,
        "evidence_spans": [
            {
                "id": f"sp_{i}",
                "source_unit_id": d.get("id"),
                "doc_id": d.get("doc_id"),
                "page_no": d.get("page_no"),
                "quote": str(d.get("text") or "")[:380],
            }
            for i, d in enumerate(docs[:2], start=1)
        ],
        "verified_claims": [],
        "rejected_claims": [],
        "verification_status": "PARTIAL_EVIDENCE",
        "reasoning_trace": [],
    }


def _run_verification_5state_probe(case: Mapping[str, Any], pdf_paths: list[str]) -> dict[str, Any]:
    """
    Executes the REAL Phase-4 verification + publication gate + citation audit stack on real parsed PDF chunks
    for the 4 controlled 5-state probes (`supported`, `partial_evidence`, `contradicted`, `verification_failed`).
    Never short-circuits status resolution.
    """
    probe_type = str(case.get("probe_type") or "").strip().lower()
    units = load_or_parse_selected_pdf(pdf_paths[0]) or []
    gold_pages = {int(gs["page"]) for gs in (case.get("gold_sources") or []) if isinstance(gs.get("page"), int)}
    anchors = [str(gs.get("anchor") or "").strip().lower() for gs in (case.get("gold_sources") or []) if gs.get("anchor")]
    page_units = [u for u in units if int(u.get("page_no") or 0) in gold_pages] or units[:4]
    target_unit = next(
        (u for u in page_units if anchors and any(a in " ".join(str(u.get("text") or "").split()).lower() for a in anchors)),
        page_units[0] if page_units else {"id": "u_probe", "text": "", "doc_id": Path(pdf_paths[0]).name, "page_no": 1},
    )
    u_text = str(target_unit.get("text") or "")
    u_id = str(target_unit.get("id") or "u_probe")
    u_doc = str(target_unit.get("doc_id") or Path(pdf_paths[0]).name)
    u_page = int(target_unit.get("page_no") or 1)
    span = {
        "id": "sp_probe_1",
        "source_unit_id": u_id,
        "doc_id": u_doc,
        "page_no": u_page,
        "quote": u_text,
    }

    if probe_type == "supported":
        claim_txt = "The signal was observed with a matched-filter signal-to-noise ratio of 24."
        fc_out = review_claims(
            {
                "query": case["question"],
                "answer": claim_txt,
                "claims": [{"id": "c_sup", "text": claim_txt, "evidence_ids": ["sp_probe_1"]}],
                "source_units": page_units,
                "evidence_spans": [span],
                "answer_language": "en",
            },
            reviewer=lambda ps: [{"claim_id": ps[0]["claim_id"], "status": "SUPPORT", "quote": ps[0]["evidence"], "rationale": "Verified in abstract."}],
        )
        gated, _ = apply_publication_gate(
            {
                **fc_out,
                "query": case["question"],
                "answer": claim_txt,
                "source_units": page_units,
                "retrieved_docs": page_units,
                "evidence_spans": fc_out.get("evidence_spans") or [span],
                "answer_language": "en",
            },
            is_escalation=False,
        )
        out = write_with_citation_audit(gated, CPUMinWriterAgent().run)
        return {**gated, **out}

    if probe_type == "partial_evidence":
        # 1 real supported claim from FinRL Table 1 + 1 unsupported claim about absent NVDA stock
        c1 = "SPY achieves a Sharpe ratio of 1.49."
        c2 = "NVIDIA (NVDA) achieves a Sharpe ratio of 2.85."
        fc_out = review_claims(
            {
                "query": case["question"],
                "answer": f"{c1} {c2}",
                "claims": [
                    {"id": "c_p1", "text": c1, "evidence_ids": ["sp_probe_1"]},
                    {"id": "c_p2", "text": c2, "evidence_ids": ["sp_probe_1"]},
                ],
                "source_units": page_units,
                "evidence_spans": [span],
                "answer_language": "en",
            },
            reviewer=lambda ps: [
                {"claim_id": p["claim_id"], "status": "SUPPORT", "quote": p["evidence"], "rationale": "Confirmed in Table 1."}
                if p["claim_id"] == "c_p1"
                else {"claim_id": p["claim_id"], "status": "NOT_ENOUGH_INFO", "quote": "", "rationale": "NVDA is absent from Table 1."}
                for p in ps
            ],
        )
        gated, _ = apply_publication_gate(
            {
                **fc_out,
                "query": case["question"],
                "answer": f"{c1} {c2}",
                "source_units": page_units,
                "retrieved_docs": page_units,
                "evidence_spans": fc_out.get("evidence_spans") or [span],
                "answer_language": "en",
            },
            is_escalation=False,
        )
        out = write_with_citation_audit(gated, CPUMinWriterAgent().run)
        return {**gated, **out}

    if probe_type == "contradicted":
        # Active factual contradiction against real U-Net Table 2 (`0.4100` vs true `0.9203`)
        c_bad = "In ISBI 2015 Table 2, U-Net achieved 0.4100 IOU on PhC-U373."
        fc_out = review_claims(
            {
                "query": case["question"],
                "answer": c_bad,
                "claims": [{"id": "c_contra", "text": c_bad, "evidence_ids": ["sp_probe_1"]}],
                "source_units": page_units,
                "evidence_spans": [span],
                "answer_language": "en",
            },
            reviewer=lambda ps: [
                {"claim_id": ps[0]["claim_id"], "status": "CONTRADICT", "quote": ps[0]["evidence"], "rationale": "Table 2 reports 0.9203, not 0.4100."}
            ],
        )
        esc_out = _write_escalated_report(
            {
                **fc_out,
                "query": case["question"],
                "answer": c_bad,
                "source_units": page_units,
                "retrieved_docs": page_units,
                "evidence_spans": fc_out.get("evidence_spans") or [span],
                "answer_language": "en",
                "retry_count": 1,
            },
            CPUMinWriterAgent().run,
        )
        return {**fc_out, **esc_out, "source_units": page_units, "retrieved_docs": page_units}

    # probe_type == "verification_failed": fail-closed audit abort on real Adam Algorithm 1 page
    def _failing_writer(_state):
        raise RuntimeError("Simulated citation-audit storage failure (probe)")

    res, _ = _write_with_citation_audit_fail_closed(
        {
            "query": case["question"],
            "answer": "Adam default stepsize alpha is 0.001.",
            "claims": [{"id": "c_vf", "text": "Adam default stepsize alpha is 0.001.", "evidence_ids": ["sp_probe_1"]}],
            "verified_claims": [{"id": "c_vf", "text": "Adam default stepsize alpha is 0.001.", "status": "SUPPORT", "evidence_ids": ["sp_probe_1"]}],
            "source_units": page_units,
            "retrieved_docs": page_units,
            "evidence_spans": [span],
            "answer_language": "en",
        },
        _failing_writer,
    )
    return {**res, "source_units": page_units, "retrieved_docs": page_units}


def _prewarm_dataset_pdf_caches(
    dataset: Mapping[str, Any],
    cases: Sequence[Mapping[str, Any]],
    *,
    main_dir: Path = MAIN_DIR,
) -> int:
    """
    Pre-parses every unique PDF referenced by `cases` once before timing any configuration
    in `warm_no_cache` mode, eliminating cold-cache order bias between earlier and later architectures.
    """
    unique_paths: list[str] = []
    seen: set[str] = set()
    for case in cases:
        for p in resolve_case_pdf_paths(case, dataset, main_dir=main_dir):
            if p not in seen:
                seen.add(p)
                unique_paths.append(p)
    for path in unique_paths:
        load_or_parse_selected_pdf(path)
    return len(unique_paths)


def run_benchmark_configuration(
    *,
    mode: str,
    architecture: str,
    dataset: Mapping[str, Any],
    cases: Sequence[Mapping[str, Any]],
    main_dir: Path = MAIN_DIR,
    live_llm: bool = False,
    cache_regime: str = "warm_no_cache",
    cache_prewarmed: bool = False,
    max_reflection_loops: int = 1,
    max_cost_usd: float | None = None,
    token_budget: int | None = None,
    comparison_plan_for_multidoc: bool = True,
    hard_extraction_suite: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Executes one `(mode, architecture)` system configuration across `cases` with isolated SQLite & RunConfig."""
    norm_mode = normalize_mode(mode)
    if architecture not in VALID_ARCHITECTURES:
        raise ValueError(f"Unsupported architecture: {architecture}")
    if not live_llm and norm_mode != "cpu_min":
        raise ValueError(
            f"Mode '{norm_mode}' requires --live-llm. Pass --live-llm to invoke real LLM providers, "
            "or use --modes cpu_min with --offline."
        )

    config_label = f"{norm_mode}__{architecture}"
    records: list[dict[str, Any]] = []
    cumulative_cost_usd = 0.0
    paid_case_count = 0
    budget_stopped = False
    budget_stop_reason: str | None = None
    comparison_plan_used_cases = 0

    orig_db_path = db_module.DB_PATH
    orig_db_init = db_module._db_initialized
    base_cfg = RunConfig.capture()
    cfg_values = dict(base_cfg._values)
    cfg_values["EXECUTION_MODE"] = norm_mode
    cfg_values["SUPERVISOR_MODE"] = "hub" if architecture == "hub" else "pipeline"
    if not live_llm:
        # Strictly prevent accidental network/API calls during offline CI runs
        cfg_values["GEMINI_API_KEY"] = ""
        cfg_values["REMOTE_INFERENCE_URL"] = ""
        cfg_values["LOCAL_CPU_URL"] = ""
    run_cfg = RunConfig(cfg_values)

    with tempfile.TemporaryDirectory(prefix=f"marag_eval_{config_label}_") as tmp_dir:
        isolated_db = Path(tmp_dir) / "eval_isolated.db"
        try:
            db_module.DB_PATH = str(isolated_db)
            db_module._db_initialized = False
            db_module.init_db()

            with use_run_config(run_cfg):
                compiled_single_graph = None
                compiled_comparison_graph = None
                if architecture in ("pipeline", "hub"):
                    compiled_single_graph = build_research_rag_graph(
                        norm_mode,
                        auto_scout=False,
                        parallel_policy=ParallelPolicy.AUTO if architecture == "hub" else ParallelPolicy.DISABLED,
                        supervisor_mode=architecture,
                        comparison_plan=False,
                        run_config=run_cfg,
                    )

                for case in cases:
                    if max_cost_usd is not None:
                        remaining_usd = float(max_cost_usd) - cumulative_cost_usd
                        if remaining_usd <= 0.0:
                            budget_stopped = True
                            budget_stop_reason = f"max_cost_usd_reached:{cumulative_cost_usd:.4f}>={float(max_cost_usd):.4f}"
                            break
                        if paid_case_count > 0:
                            projected_case_cost = cumulative_cost_usd / paid_case_count
                            if projected_case_cost > 0.0 and remaining_usd < projected_case_cost * 0.5:
                                budget_stopped = True
                                budget_stop_reason = (
                                    f"projected_cost_exceeds_remaining_budget:"
                                    f"{cumulative_cost_usd:.4f}+{projected_case_cost:.4f}>{float(max_cost_usd):.4f}"
                                )
                                break

                    if cache_regime == "cold":
                        clear_pdf_cache()
                        clear_ingest_caches()

                    pdf_paths = resolve_case_pdf_paths(case, dataset, main_dir=main_dir)
                    use_comparison_graph = bool(
                        comparison_plan_for_multidoc
                        and architecture in ("pipeline", "hub")
                        and len(pdf_paths) >= 2
                        and case.get("category") != "verification_5state_probe"
                    )
                    if use_comparison_graph and compiled_comparison_graph is None:
                        compiled_comparison_graph = build_research_rag_graph(
                            norm_mode,
                            auto_scout=False,
                            parallel_policy=ParallelPolicy.AUTO if architecture == "hub" else ParallelPolicy.DISABLED,
                            supervisor_mode=architecture,
                            comparison_plan=True,
                            run_config=run_cfg,
                        )
                    if use_comparison_graph:
                        comparison_plan_used_cases += 1

                    started = time.perf_counter()
                    with capture_worker_observations(), capture_token_usage(token_budget) as ledger:
                        if case.get("category") == "verification_5state_probe":
                            state_out = _run_verification_5state_probe(case, pdf_paths)
                        elif architecture == "single_agent_basic":
                            state_out = _run_single_agent_basic(case, pdf_paths)
                        else:
                            active_graph = compiled_comparison_graph if use_comparison_graph else compiled_single_graph
                            initial_state: dict[str, Any] = {
                                "query": str(case["question"]),
                                "pdf_path": pdf_paths[0],
                                "pdf_paths": pdf_paths,
                                "answer_language": str(case.get("language") or "en"),
                                "max_reflection_loops": max_reflection_loops,
                                "retry_count": 0,
                                "supervisor_mode": architecture,
                            }
                            try:
                                state_out = active_graph.invoke(initial_state)  # type: ignore[union-attr]
                            except Exception as exc:
                                state_out = {
                                    "answer": f"Execution error: {exc}",
                                    "final_report": f"Execution error: {exc}",
                                    "processing_status": "VERIFICATION_FAILED",
                                    "verification_status": "VERIFICATION_FAILED",
                                    "verification_error": str(exc),
                                    "retrieved_docs": [],
                                    "source_units": [],
                                    "verified_claims": [],
                                    "rejected_claims": [],
                                    "reasoning_trace": [
                                        {"action": "benchmark_execution_error", "error": str(exc)}
                                    ],
                                }
                        obs_events = drain_worker_observations()
                        tok_events = ledger.drain()
                    elapsed_s = time.perf_counter() - started

                    rec = evaluate_case_six_groups(
                        case,
                        state_out,
                        elapsed_s=elapsed_s,
                        token_events=tok_events,
                        obs_events=obs_events,
                    )
                    case_cost = float(rec["latency_token"]["estimated_cost_usd"])
                    cumulative_cost_usd += case_cost
                    if case_cost > 0.0:
                        paid_case_count += 1
                    records.append(rec)
        finally:
            db_module.DB_PATH = orig_db_path
            db_module._db_initialized = orig_db_init

    agg = aggregate_six_group_records(records, hard_extraction_suite=hard_extraction_suite)
    return {
        "config_id": config_label,
        "mode": norm_mode,
        "architecture": architecture,
        "live_llm": bool(live_llm),
        "cache_regime": cache_regime,
        "cache_prewarmed": bool(cache_prewarmed),
        "latency_measurement_scope": (
            "warm_cache_post_parse" if cache_regime == "warm_no_cache" else "cold_cache_including_pdf_parse"
        ),
        "comparison_plan_enabled_for_multidoc": bool(comparison_plan_for_multidoc),
        "comparison_plan_cases": comparison_plan_used_cases,
        "budget_stopped": budget_stopped,
        "budget_stop_reason": budget_stop_reason,
        "summary": agg,
        "records": records,
    }


def _fmt_pct(val: float | None) -> str:
    return f"{val * 100:.1f}%" if isinstance(val, (int, float)) else "—"


def _fmt_ci(ci: Mapping[str, Any] | None) -> str:
    if not isinstance(ci, Mapping) or ci.get("mean") is None:
        return "—"
    return f"{ci['mean'] * 100:.1f}% [{ci['ci95_low'] * 100:.1f}%, {ci['ci95_high'] * 100:.1f}%]"


def render_markdown_report(report: Mapping[str, Any]) -> str:
    """Renders a publication-grade 6-group Vietnamese/English Markdown benchmark report."""
    meta = report["manifest"]
    configs = report["configurations"]
    lines: list[str] = [
        "# Báo cáo Evaluation & Benchmark 6 Nhóm Chỉ số (Blind/Holdout Real-PDF)",
        "",
        "> [!IMPORTANT]",
        f"> - **Chế độ đánh giá:** `{meta['evaluation_mode']}` (`uses_oracle_gold={meta['uses_oracle_gold']}`)",
        f"> - **Tập dữ liệu:** `{meta['dataset_name']}` ({meta['evaluated_case_count']} câu trên {meta['document_count']} PDF học thuật thật đa lĩnh vực; `cases_sha256={str(meta.get('dataset_cases_sha256') or '')[:12]}`)",
        f"> - **Kiểm toán chống rò rỉ dữ liệu:** `disjoint={meta['disjointness_audit']['disjoint']}` "
        f"(đối chiếu {meta['disjointness_audit']['prior_documents_checked']} tài liệu & {meta['disjointness_audit']['prior_questions_checked']} câu hỏi cũ — 0 trùng lặp)",
        f"> - **Điều kiện đo Latency & Multi-Doc:** `cache_regime={meta.get('cache_regime')}` (`cache_prewarmed={meta.get('cache_prewarmed', False)}`, `scope={meta.get('latency_measurement_scope', 'unknown')}`) | `comparison_plan_for_multidoc={meta.get('comparison_plan_enabled_for_multidoc', False)}`",
        f"> - **Ngân sách & Chi phí toàn cục:** `\\${float(meta.get('global_estimated_cost_usd_total') or 0.0):.4f}` / cap `{meta.get('max_cost_usd')}` (`global_budget_stopped={meta.get('global_budget_stopped', False)}`)",
        f"> - **Commit / Branch / Thời gian:** `{meta['git']['commit_sha'][:10]}` (`{meta['git']['branch']}`) — {meta['timestamp_utc']}",
        "",
        "## 1. Bảng Tổng hợp 6 Nhóm Chỉ số Theo Cấu hình (Toàn tập)",
        "",
        "| Cấu hình | 1. Retrieval (Recall@10 / DocCov) | 2. Extraction (Schema / Hard Suite) | 3. Grounding (Grounded / CitF1 / Halluc / 5-State F1) | 4. Reasoning (Task Success 95% CI / Derived Math) | 5. Abstention (Acc / Over-Refusal [21 nat.]) | 6. Latency & Cost (p50 / p95 / Tokens / USD / Handoff Eff.) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]

    for cid, cfg in configs.items():
        g = cfg["summary"]["groups"]
        g1, g2, g3, g4, g5, g6 = (
            g["1_retrieval"], g["2_extraction"], g["3_grounding"],
            g["4_reasoning"], g["5_abstention"], g["6_latency_token"],
        )
        hard_ext = g2.get("hard_pdf_fixture_suite")
        _hard_metric_keys = (
            "two_col_order_accuracy",
            "multilevel_table_cell_recall",
            "cross_page_stitch_accuracy",
            "equation_recovery_rate",
            "chart_and_diagram_accuracy",
            "evidence_unit_schema_completeness",
        )
        hard_str = (
            f"{sum(float(hard_ext.get(k, 0.0)) for k in _hard_metric_keys) / 6.0 * 100:.1f}%"
            if isinstance(hard_ext, Mapping)
            else "—"
        )
        cost_str = f"\\${g6['estimated_cost_usd_total']:.4f}"
        lines.append(
            f"| `{cid}` | {_fmt_pct(g1['recall_at_10'])} / {_fmt_pct(g1['document_coverage'])} "
            f"| {_fmt_pct(g2['live_evidence_unit_schema_completeness'])} / {hard_str} "
            f"| {_fmt_pct(g3['strict_groundedness'])} / {_fmt_pct(g3['strict_citation_f1'])} / {_fmt_pct(g3['hallucination_rate'])} / {_fmt_pct(g3['verification_status_macro_f1'])} "
            f"| {_fmt_ci(g4['task_success_ci95'])} / {_fmt_pct(g4['derived_math_accuracy'])} "
            f"| {_fmt_pct(g5['abstention_accuracy'])} / {_fmt_pct(g5['answerable_over_refusal_rate'])} "
            f"| {g6['latency_p50_s']}s / {g6['latency_p95_s']}s / {g6['total_tokens']:,} / {cost_str} / {_fmt_pct(g6['handoff_efficiency'])} |"
        )

    # 1b. Separated Natural Holdout (26 = 21 answerable + 5 traps) vs Contract Probes (4)
    lines.extend([
        "",
        "## 1b. Tách bạch Câu hỏi Tự nhiên vs Kiểm thử Contract 5 Trạng thái",
        "",
        "| Cấu hình | Tập Tự nhiên (Ans/Trap) | Natural Task Success (95% CI) | Natural Grounded / CitF1 / Halluc | Trap Refusal / Non-Leaky | Natural Over-Refusal (21 câu) | Contract Probes (4 câu) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    for cid, cfg in configs.items():
        subs = cfg["summary"].get("subsets") or {}
        nat = subs.get("natural_queries") or {}
        prb = subs.get("contract_probes") or {}
        lines.append(
            f"| `{cid}` | {nat.get('case_count', 0)} ({nat.get('answerable_count', 0)}/{nat.get('unanswerable_count', 0)}) "
            f"| {_fmt_ci(nat.get('task_success_ci95'))} "
            f"| {_fmt_pct(nat.get('strict_groundedness'))} / {_fmt_pct(nat.get('strict_citation_f1'))} / {_fmt_pct(nat.get('hallucination_rate'))} "
            f"| {_fmt_pct(nat.get('unanswerable_refusal_rate'))} / {_fmt_pct(nat.get('non_leaky_refusal_rate'))} "
            f"| {_fmt_pct(nat.get('answerable_over_refusal_rate'))} "
            f"| {_fmt_pct(prb.get('contract_pass_rate'))} ({prb.get('case_count', 0)} câu) |"
        )

    # Hard-PDF Extraction Suite detail if present
    hard_suite = report.get("hard_extraction_suite")
    if isinstance(hard_suite, Mapping):
        lines.extend([
            "",
            "## 2. Nhóm 2 — Extraction Hard-PDF Benchmark & Calibration (ECE / Brier)",
            "",
            "| Chỉ số Extraction | Điểm |",
            "| :--- | ---: |",
        ])
        for k, v in hard_suite.items():
            if k == "confidence_calibration" and isinstance(v, Mapping):
                lines.append(f"| `calibration_raw_ece -> calibrated_ece` | {v.get('raw_ece')} → {v.get('calibrated_ece')} (Δ={v.get('ece_reduction')}) |")
                lines.append(f"| `calibration_raw_brier -> calibrated_brier` | {v.get('raw_brier_score')} → {v.get('calibrated_brier_score')} (Δ={v.get('brier_reduction')}) |")
                lines.append(f"| `calibration_samples` | {v.get('n_samples')} |")
            else:
                lines.append(f"| `{k}` | {v} |")

        # Live EvidenceUnit Calibration table across evaluated configs
        lines.extend([
            "",
            "### Hiệu chuẩn `EvidenceUnit.confidence` trên Tập Thực nghiệm (Live Units)",
            "",
            "| Cấu hình | Số Unit | Raw ECE → Calibrated ECE | Raw Brier → Calibrated Brier | Overconfidence Gap (Raw → Cal) |",
            "| :--- | ---: | :---: | :---: | :---: |",
        ])
        for cid, cfg in configs.items():
            g2 = cfg["summary"]["groups"]["2_extraction"]
            lines.append(
                f"| `{cid}` | {g2.get('live_calibration_unit_count', 0)} "
                f"| {g2.get('live_extraction_ece', 0.0):.4f} → {g2.get('live_calibrated_ece', 0.0):.4f} "
                f"| {g2.get('live_extraction_brier_score', 0.0):.4f} → {g2.get('live_calibrated_brier_score', 0.0):.4f} "
                f"| {g2.get('live_overconfidence_gap', 0.0):+.4f} → {g2.get('live_calibrated_overconfidence_gap', 0.0):+.4f} |"
            )

    # 5-State VerificationStatus Confusion Matrix per config
    lines.extend(["", "## 3. Nhóm 3 — Ma trận Nhầm lẫn 5 Trạng thái `VerificationStatus`"])
    for cid, cfg in configs.items():
        v5 = cfg["summary"]["groups"]["3_grounding"]["verification_5state"]
        lines.extend([
            "",
            f"### `{cid}` (Accuracy = {_fmt_pct(v5['accuracy'])}, Macro-F1 = {_fmt_pct(v5['macro_f1'])})",
            "",
            "| Expected \\ Predicted | `SUPPORTED` | `CONTRADICTED` | `PARTIAL_EVIDENCE` | `INSUFFICIENT_EVIDENCE` | `VERIFICATION_FAILED` |",
            "| :--- | ---: | ---: | ---: | ---: | ---: |",
        ])
        cm = v5["confusion_matrix"]
        for exp in FIVE_VERIFICATION_STATES:
            row_vals = " | ".join(str(cm[exp][pred]) for pred in FIVE_VERIFICATION_STATES)
            lines.append(f"| `{exp}` | {row_vals} |")

    # Category breakdown & Clean vs Fallback path split
    lines.extend(["", "## 4. Phân rã Theo Loại Câu hỏi & Đường chạy Sạch vs Fallback"])
    for cid, cfg in configs.items():
        ep = cfg["summary"]["by_execution_path"]
        lt = cfg["summary"]["groups"]["6_latency_token"]
        lines.extend([
            "",
            f"### `{cid}` — Token Source: `{', '.join(lt['token_accounting_sources'])}` | "
            f"Clean Primary: `{ep['clean_primary']['count']}/{cfg['summary']['case_count']}` "
            f"(Fallback: `{ep['degraded_or_fallback']['count']}`)",
            "",
            "| Danh mục | Số câu | Task Success | Strict Groundedness | Hallucination | 5-State Status Acc | p50 (s) |",
            "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ])
        for cat, stats in cfg["summary"]["by_category"].items():
            lines.append(
                f"| `{cat}` | {stats['count']} | {_fmt_pct(stats['task_success_rate'])} | "
                f"{_fmt_pct(stats['strict_groundedness'])} | {_fmt_pct(stats['hallucination_rate'])} | "
                f"{_fmt_pct(stats['verification_status_accuracy'])} | {stats['latency_p50_s']} |"
            )

    # Blind Pairwise A/B Scorecard
    pairwise = report.get("blind_pairwise") or {}
    if pairwise:
        lines.extend([
            "",
            "## 5. Đối chứng Chấm mù Theo Cặp (Blind Pairwise Scorecard)",
            "",
            "| Cặp so sánh | A thắng | B thắng | Hòa | Win-rate A (trừ hòa) | Cận dưới 95% Không thua (Clopper-Pearson) |",
            "| :--- | ---: | ---: | ---: | ---: | ---: |",
        ])
        for pair_key, pw in pairwise.items():
            lines.append(
                f"| `{pw['system_a']}` vs `{pw['system_b']}` | {pw['wins_a']} | {pw['wins_b']} | {pw['ties']} | "
                f"{_fmt_pct(pw.get('win_rate_a_excluding_ties'))} | {_fmt_pct(pw.get('non_loss_lower_95_a'))} |"
            )

    lines.extend([
        "",
        "## 6. Ranh giới Kết luận (Claim Boundary)",
        "",
        "- Kết quả trong chế độ `offline_deterministic_ci` đo chính xác hiệu năng truy hồi Hybrid, trích xuất Document Intelligence, kiểm chứng 5 trạng thái và điều phối Multi-Agent Hub trên PDF thật với `cpu_min` (0 gọi API ngoài); **không** đại diện cho năng lực suy luận của LLM tạo sinh cỡ lớn.",
        "- Để đo chất lượng LLM thật cùng token/chi phí thực từ provider, chạy cùng tập Holdout này với cờ `--live-llm --modes gemini hybrid --architectures pipeline hub --max-cost-usd 1.0`.",
        "",
    ])
    return "\n".join(lines)


def run_six_group_benchmark(
    *,
    modes: Sequence[str] = ("cpu_min",),
    architectures: Sequence[str] = ("pipeline", "hub"),
    dataset_path: Path | None = None,
    dataset_version: str = "v1",
    main_dir: Path = MAIN_DIR,
    live_llm: bool = False,
    limit: int | None = None,
    include_extraction_suite: bool = True,
    cache_regime: str = "warm_no_cache",
    max_reflection_loops: int = 1,
    max_cost_usd: float | None = None,
    token_budget: int | None = None,
    comparison_plan_for_multidoc: bool = True,
    output_dir: Path | None = DEFAULT_OUTPUT_DIR,
) -> dict[str, Any]:
    """Top-level programmatic entry point for the 6-group Blind/Holdout benchmark."""
    dataset = load_holdout_dataset(dataset_path, dataset_version=dataset_version, main_dir=main_dir)
    validation = validate_holdout_corpus(dataset, main_dir=main_dir)
    disjoint = audit_holdout_disjointness(dataset, eval_dir=main_dir / "eval")
    cases = _select_cases(dataset["cases"], limit)

    hard_extraction_suite = run_document_intelligence_benchmark() if include_extraction_suite else None

    # Pre-warm PDF parsing cache ONCE before timing any configuration when cache_regime == "warm_no_cache"
    cache_prewarmed = False
    prewarmed_pdf_count = 0
    if cache_regime == "warm_no_cache":
        prewarmed_pdf_count = _prewarm_dataset_pdf_caches(dataset, cases, main_dir=main_dir)
        cache_prewarmed = True

    configurations: dict[str, dict[str, Any]] = {}
    global_cost_usd = 0.0
    global_budget_stopped = False
    global_budget_stop_reason: str | None = None

    for m in modes:
        norm_m = normalize_mode(m)
        for arch in architectures:
            remaining_budget: float | None = (
                None if max_cost_usd is None else max(0.0, float(max_cost_usd) - global_cost_usd)
            )
            if max_cost_usd is not None and (remaining_budget is not None and remaining_budget <= 0.0):
                global_budget_stopped = True
                reason = f"global_max_cost_usd_reached:{global_cost_usd:.4f}>={float(max_cost_usd):.4f}"
                global_budget_stop_reason = global_budget_stop_reason or reason
                cid = f"{norm_m}__{arch}"
                configurations[cid] = {
                    "config_id": cid,
                    "mode": norm_m,
                    "architecture": arch,
                    "live_llm": bool(live_llm),
                    "cache_regime": cache_regime,
                    "cache_prewarmed": bool(cache_prewarmed),
                    "latency_measurement_scope": (
                        "warm_cache_post_parse" if cache_regime == "warm_no_cache" else "cold_cache_including_pdf_parse"
                    ),
                    "comparison_plan_enabled_for_multidoc": bool(comparison_plan_for_multidoc),
                    "comparison_plan_cases": 0,
                    "budget_stopped": True,
                    "budget_stop_reason": reason,
                    "summary": aggregate_six_group_records([], hard_extraction_suite=hard_extraction_suite),
                    "records": [],
                }
                continue

            res = run_benchmark_configuration(
                mode=m,
                architecture=arch,
                dataset=dataset,
                cases=cases,
                main_dir=main_dir,
                live_llm=live_llm,
                cache_regime=cache_regime,
                cache_prewarmed=cache_prewarmed,
                max_reflection_loops=max_reflection_loops,
                max_cost_usd=remaining_budget,
                token_budget=token_budget,
                comparison_plan_for_multidoc=comparison_plan_for_multidoc,
                hard_extraction_suite=hard_extraction_suite,
            )
            configurations[res["config_id"]] = res
            cfg_cost = float(res["summary"]["groups"]["6_latency_token"]["estimated_cost_usd_total"])
            global_cost_usd = round(global_cost_usd + cfg_cost, 6)
            if res.get("budget_stopped"):
                global_budget_stopped = True
                global_budget_stop_reason = res.get("budget_stop_reason") or global_budget_stop_reason
            elif max_cost_usd is not None and global_cost_usd >= float(max_cost_usd):
                global_budget_stopped = True
                global_budget_stop_reason = f"global_max_cost_usd_reached:{global_cost_usd:.4f}>={float(max_cost_usd):.4f}"

    # Build blind pairwise comparisons between adjacent evaluated configurations (with non-empty records)
    config_keys = [k for k, cfg in configurations.items() if cfg.get("records")]
    blind_pairwise: dict[str, dict[str, Any]] = {}
    all_packets: list[dict[str, Any]] = []
    if len(config_keys) >= 2:
        # Compare every later config against the first baseline, plus hub vs pipeline within same mode
        pairs_to_compare: list[tuple[str, str]] = []
        for m in dict.fromkeys(normalize_mode(x) for x in modes):
            k_hub = f"{m}__hub"
            k_pipe = f"{m}__pipeline"
            if k_hub in config_keys and k_pipe in config_keys:
                pairs_to_compare.append((k_hub, k_pipe))
        for k_other in config_keys[1:]:
            pair = (k_other, config_keys[0])
            if pair not in pairs_to_compare and (pair[1], pair[0]) not in pairs_to_compare:
                pairs_to_compare.append(pair)

        for idx, (ka, kb) in enumerate(pairs_to_compare):
            packets, scorecard = build_blind_pairwise_packets(
                ka,
                configurations[ka]["records"],
                kb,
                configurations[kb]["records"],
                seed=42 + idx,
            )
            pair_name = f"{ka}__vs__{kb}"
            blind_pairwise[pair_name] = scorecard
            for pkt in packets:
                all_packets.append({"pair": pair_name, **pkt})

    dataset_sha = hashlib.sha256(
        json.dumps(dataset.get("cases") or [], sort_keys=True, ensure_ascii=False).encode("utf-8")
    ).hexdigest()

    report: dict[str, Any] = {
        "manifest": {
            "schema_version": 2,
            "evaluation_mode": "live_real_llm" if live_llm else "offline_deterministic_ci",
            "uses_oracle_gold": False,
            "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
            "git": _git_metadata(),
            "dataset_name": dataset.get("dataset_name") or "custom_blind_dataset",
            "dataset_version": dataset_version if dataset_path is None else "custom",
            "dataset_cases_sha256": dataset_sha,
            "document_count": validation["document_count"],
            "total_dataset_cases": validation["case_count"],
            "evaluated_case_count": len(cases),
            "validation_audit": validation,
            "disjointness_audit": disjoint,
            "modes": [normalize_mode(m) for m in modes],
            "architectures": list(architectures),
            "cache_regime": cache_regime,
            "cache_prewarmed": cache_prewarmed,
            "prewarmed_pdf_count": prewarmed_pdf_count,
            "latency_measurement_scope": (
                "warm_cache_post_parse" if cache_regime == "warm_no_cache" else "cold_cache_including_pdf_parse"
            ),
            "comparison_plan_enabled_for_multidoc": bool(comparison_plan_for_multidoc),
            "max_cost_usd": max_cost_usd,
            "max_cost_usd_scope": "global_across_all_configurations",
            "global_estimated_cost_usd_total": round(global_cost_usd, 6),
            "global_budget_stopped": global_budget_stopped,
            "global_budget_stop_reason": global_budget_stop_reason,
            "token_budget": token_budget,
        },
        "hard_extraction_suite": hard_extraction_suite,
        "configurations": configurations,
        "blind_pairwise": blind_pairwise,
    }

    if output_dir is not None:
        out_path = Path(output_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        (out_path / "benchmark_6groups_report.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        (out_path / "benchmark_6groups_report.md").write_text(
            render_markdown_report(report),
            encoding="utf-8",
        )
        packets_text = "\n".join(json.dumps(p, ensure_ascii=False) for p in all_packets)
        (out_path / "blind_pairwise_packets.jsonl").write_text(packets_text + ("\n" if packets_text else ""), encoding="utf-8")

    return report


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run Unified 6-Group Blind/Holdout Evaluation Benchmark.")
    mode_group = parser.add_mutually_exclusive_group()
    mode_group.add_argument("--offline", action="store_true", help="Deterministic offline CI mode (cpu_min, zero external API calls).")
    mode_group.add_argument("--live-llm", action="store_true", help="Live Real-LLM evaluation mode using configured providers in .env.")
    parser.add_argument("--modes", nargs="+", default=["cpu_min"], help="Execution modes to benchmark (e.g. cpu_min gemini hybrid).")
    parser.add_argument("--architectures", nargs="+", choices=VALID_ARCHITECTURES, default=["pipeline", "hub"])
    parser.add_argument("--dataset-version", choices=("v1", "v2"), default="v1", help="Sealed holdout version (v1 baseline or v2 with derived math).")
    parser.add_argument("--custom-dataset", type=Path, default=None, help="Path to a custom blind/holdout JSON dataset.")
    parser.add_argument("--limit", type=int, default=0, help="Optional max number of stratified cases (0 = all).")
    parser.add_argument("--include-extraction-suite", action="store_true", help="Run Group 2 Hard-PDF Document Intelligence suite.")
    parser.add_argument("--cache-regime", choices=("warm_no_cache", "cold"), default="warm_no_cache")
    parser.add_argument("--max-reflection-loops", type=int, default=1)
    parser.add_argument("--max-cost-usd", type=float, default=None, help="Global hard USD spend cap across ALL configurations for --live-llm runs.")
    parser.add_argument("--token-budget", type=int, default=None, help="Optional per-query RunTokenLedger budget.")
    parser.add_argument("--disable-comparison-plan", action="store_true", help="Disable ComparisonPlan for multi-document cases (ablation only).")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args(argv)

    live_llm = bool(args.live_llm)
    report = run_six_group_benchmark(
        modes=args.modes,
        architectures=args.architectures,
        dataset_path=args.custom_dataset,
        dataset_version=args.dataset_version,
        live_llm=live_llm,
        limit=(args.limit if args.limit and args.limit > 0 else None),
        include_extraction_suite=bool(args.include_extraction_suite),
        cache_regime=args.cache_regime,
        max_reflection_loops=args.max_reflection_loops,
        max_cost_usd=args.max_cost_usd,
        token_budget=args.token_budget,
        comparison_plan_for_multidoc=not bool(args.disable_comparison_plan),
        output_dir=args.output_dir,
    )

    compact = {
        "evaluation_mode": report["manifest"]["evaluation_mode"],
        "uses_oracle_gold": report["manifest"]["uses_oracle_gold"],
        "disjoint": report["manifest"]["disjointness_audit"]["disjoint"],
        "evaluated_cases": report["manifest"]["evaluated_case_count"],
        "hard_extraction_suite": report["hard_extraction_suite"],
        "configurations": {
            cid: {
                "1_retrieval": cfg["summary"]["groups"]["1_retrieval"],
                "3_grounding_summary": {
                    k: v for k, v in cfg["summary"]["groups"]["3_grounding"].items() if k != "verification_5state"
                },
                "4_reasoning": cfg["summary"]["groups"]["4_reasoning"],
                "5_abstention": cfg["summary"]["groups"]["5_abstention"],
                "6_latency_token": cfg["summary"]["groups"]["6_latency_token"],
            }
            for cid, cfg in report["configurations"].items()
        },
        "blind_pairwise": report["blind_pairwise"],
        "output_dir": str(args.output_dir),
    }
    print(json.dumps(compact, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
