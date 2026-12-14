"""
Phase 6: Fair 4-Baseline Experimental Benchmark
Compares 4 controlled architectures on the EXACT SAME labeled ground-truth multi-document
dataset, identical local engine/model budget, and identical Fact-Checker & Citation Audit:

  1. Single-Agent Basic:
       Single retrieval pass + direct synthesis (no Fact-Checker, no Citation Audit, no replan).
  2. Single-Agent + Verification:
       Same single retrieval pass + synthesis, WITH the EXACT same Fact-Checker, Citation Audit,
       and hard Publication Gate (isolates verification gain from multi-agent orchestration).
  3. Multi-Agent Pipeline (`supervisor_mode="pipeline"`, `parallel_retrieval=False`):
       Fixed linear specialist chain WITH the EXACT same Fact-Checker, Citation Audit, and Publication Gate.
  4. Multi-Agent Hub-and-Spoke (`supervisor_mode="hub"`, `ParallelPolicy.AUTO`):
       Dynamic Supervisor Hub + controlled parallel fan-out + Reader per-PDF coverage +
       policy-driven TaskProposal + AgentTaskExecutor + atomic DAG replanning +
       EXACT same Fact-Checker, Citation Audit, and hard Publication Gate.

Metrics (9 formally defined):
  - Evidence Recall
  - Document Coverage
  - Citation Precision
  - Claim Verification Accuracy
  - Hallucination Rate
  - Task Success Rate
  - Handoff Efficiency
  - Latency (avg / p95 ms)
  - Estimated Token/Call Cost per Agent

Usage:
  python src/eval/benchmark_single_vs_pipeline_vs_hub.py
Outputs:
  docs/benchmarks/single_vs_pipeline_vs_hub_report.json
  docs/benchmarks/single_vs_pipeline_vs_hub_report.md
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import statistics
import sys
import tempfile
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import fitz

REPO_ROOT = Path(__file__).resolve().parents[2]
MAIN_DIR = REPO_ROOT / "src"
if str(MAIN_DIR) not in sys.path:
    sys.path.insert(0, str(MAIN_DIR))

from agents.agent2_reader.tools.reader_pipeline import resolve_covered_pdf_paths
from core import graph as graph_mod
from core.citation_audit import get_citation_audit
from core.graph import apply_publication_gate, build_research_rag_graph
from core.task_scheduler import ParallelPolicy
from core.tools import clear_pdf_cache, load_or_parse_selected_pdf
from modes.cpu_min.reader import CPUMinReaderAgent
from modes.cpu_min.retrieval import CPUMinRetrievalAgent


@dataclass(frozen=True)
class BenchmarkTask:
    task_id: str
    category: str
    query: str
    pdf_keys: tuple[str, ...]
    required_doc_keys: tuple[str, ...]
    gold_facts: tuple[str, ...]
    expected_answerable: bool
    required_entities: tuple[str, ...] = ()
    gap_trigger_query: str | None = None
    forbidden_terms: tuple[str, ...] = ()


def _write_pdf(path: Path, pages: list[str]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    doc = fitz.open()
    for page_text in pages:
        page = doc.new_page(width=595, height=842)
        page.insert_textbox(fitz.Rect(48, 48, 547, 794), page_text, fontsize=10.5)
    doc.save(str(path))
    doc.close()
    return path


def _build_corpus(work_dir: Path) -> dict[str, Path]:
    """Builds a deterministic 6-paper multi-page academic corpus + duplicate-name & corrupt edge PDFs."""
    papers: dict[str, list[str]] = {
        "aurora_llm": [
            (
                "Aurora-7B: Efficient Sparse Attention for Long-Context Reasoning\n"
                "Abstract: Aurora-7B introduces block-diagonal sparse attention over 128K tokens.\n"
                "On MMLU-Pro, Aurora-7B achieves 68.4% accuracy while reducing KV-cache VRAM by 41.2%.\n"
                "Latency numbers are detailed in Table 2 on page 2."
            ),
            (
                "Section 4 Experiments & Table 2\n"
                "Table 2: Inference Latency and Energy Comparison (batch=1, seq=32K)\n"
                "| Model | Latency (ms/tok) | Peak VRAM (GB) | Energy (J/tok) |\n"
                "| Aurora-7B | 14.6 | 11.4 | 0.82 |\n"
                "| Dense-7B | 29.8 | 19.4 | 1.71 |\n"
                "Equation (1): Attention_Sparse(Q, K, V) = softmax((Q K^T + M_block) / sqrt(d_k)) V.\n"
                "The block sparsity ratio is rho = 0.25 with window size w = 512."
            ),
        ],
        "borealis_rag": [
            (
                "Borealis-RAG: Verifiable Multi-Document Retrieval with Cross-Encoder Calibration\n"
                "Abstract: Borealis-RAG combines BM25, FTS5, and BGE-M3 dense fusion.\n"
                "Across 500 multi-hop queries, Borealis-RAG reaches 87.3% Evidence Recall and 94.1% Citation Precision.\n"
                "Ablation on reranker prefix retention k_keep is presented on page 2."
            ),
            (
                "Section 5 Ablation Results - Table 1\n"
                "Table 1: Reranker Prefix Retention Ablation\n"
                "| Setting | Recall@10 | Citation Precision | Hallucination Rate |\n"
                "| k_keep=0 | 84.1% | 89.2% | 6.4% |\n"
                "| k_keep=3 | 87.3% | 94.1% | 1.8% |\n"
                "Training required 18.5 GPU-hours on 2x T4 GPUs with learning rate 2e-5."
            ),
        ],
        "citadel_med": [
            (
                "Citadel-Oncology: Clinical Decision Support Audit in 2026\n"
                "Abstract: We evaluate multimodal clinical extraction across 1,420 oncology pathology reports.\n"
                "Sensitivity reaches 95.8% and Specificity reaches 91.6% on Stage III cohort stratification.\n"
                "External validation across 4 hospitals yielded AUROC = 0.962 (95% CI: 0.948-0.974)."
            ),
            (
                "Section 3 Safety & Error Analysis\n"
                "Zero dose-unit conversion errors occurred after deploying strict deterministic unit auditing.\n"
                "Mean clinician review time dropped from 12.4 minutes to 4.7 minutes per patient chart.\n"
                "Median F1 on Biomarker Extraction was 93.4% across EGFR, ALK, and PD-L1."
            ),
        ],
        "delta_econ": [
            (
                "Delta-Macro: High-Frequency Inflation Nowcasting in Emerging Markets\n"
                "Abstract: Using weekly payment telemetry, Delta-Macro reduces RMSE by 23.7% over ARIMA baselines.\n"
                "Out-of-sample RMSE on CPI core inflation is 0.184 percentage points (vs 0.241 for ARIMA).\n"
                "Policy shock elasticity beta_1 = -0.34 (p < 0.01) over 2019-2025."
            ),
            (
                "Section 4 Regional Breakdown\n"
                "Quarterly GDP nowcasting MAE is 0.42% in Southeast Asia and 0.51% in Latin America.\n"
                "Model calibration uses Huber loss with delta = 1.35 and L2 regularization lambda = 0.005."
            ),
        ],
        "echo_weather": [
            (
                "EchoCast: Graph Neural Forecasting for Tropical Cyclone Trajectories\n"
                "Abstract: EchoCast operates on a 0.25-degree icosahedral mesh with 16 message-passing layers.\n"
                "72-hour track error averages 118.5 km compared to 149.2 km for IFS HRES.\n"
                "Inference for a 10-day global forecast completes in 46.0 seconds on a single TPU v5e."
            ),
            (
                "Section 4 Extreme Wind Speeds\n"
                "Category 4-5 intensity RMSE drops by 17.9% at lead time 48 hours.\n"
                "Training used 40 years of ERA5 reanalysis (1979-2018) and evaluated on 2019-2024."
            ),
        ],
        "forge_robotics": [
            (
                "Forge-VLA: Tactile Vision-Language-Action Policies for Industrial Assembly\n"
                "Abstract: Forge-VLA fuses 6-axis force-torque sensing at 200 Hz with RGB-D cameras.\n"
                "Zero-shot peg-in-hole insertion success rate is 89.5% with 0.08 mm clearance tolerance.\n"
                "Control loop frequency runs at 50 Hz with p99 action latency 18.3 ms."
            ),
            (
                "Section 5 Endurance Benchmark\n"
                "Over 10,000 continuous assembly cycles, Forge-VLA maintained 98.7% uptime and 0.31% slip rate."
            ),
        ],
    }

    paths: dict[str, Path] = {}
    for key, pages in papers.items():
        paths[key] = _write_pdf(work_dir / f"{key}.pdf", pages)

    # Duplicate filename across distinct directories (Phase 2 identity test)
    paths["dup_a"] = _write_pdf(
        work_dir / "lab_alpha" / "report.pdf",
        ["Lab Alpha Report: Catalyst A turnover frequency is 412 s^-1 at 350 K with 96.2% selectivity."],
    )
    paths["dup_b"] = _write_pdf(
        work_dir / "lab_beta" / "report.pdf",
        ["Lab Beta Report: Catalyst B turnover frequency is 689 s^-1 at 350 K with 91.4% selectivity."],
    )

    # Corrupt PDF (Phase 1 partial failure test)
    corrupt_path = work_dir / "corrupt_attachment.pdf"
    corrupt_path.write_bytes(b"CORRUPTED_BINARY_STREAM_INVALID_PDF")
    paths["corrupt"] = corrupt_path
    return paths


def _build_tasks() -> list[BenchmarkTask]:
    return [
        # 1. Single-Doc Exact Metric & Formula QA (4 tasks)
        BenchmarkTask(
            task_id="T01",
            category="single_doc_metric_formula",
            query="What MMLU-Pro accuracy and KV-cache VRAM reduction does Aurora-7B report?",
            pdf_keys=("aurora_llm",),
            required_doc_keys=("aurora_llm",),
            gold_facts=("68.4%", "41.2%"),
            expected_answerable=True,
            required_entities=("Aurora-7B", "MMLU-Pro", "KV-cache"),
        ),
        BenchmarkTask(
            task_id="T02",
            category="single_doc_metric_formula",
            query="In Aurora-7B, what is the block sparsity ratio rho and window size w in Equation (1)?",
            pdf_keys=("aurora_llm",),
            required_doc_keys=("aurora_llm",),
            gold_facts=("0.25", "512"),
            expected_answerable=True,
            required_entities=("Equation (1)", "rho", "512"),
        ),
        BenchmarkTask(
            task_id="T03",
            category="single_doc_metric_formula",
            query="What AUROC and clinician review time reduction did Citadel-Oncology achieve?",
            pdf_keys=("citadel_med",),
            required_doc_keys=("citadel_med",),
            gold_facts=("0.962", "12.4", "4.7"),
            expected_answerable=True,
            required_entities=("AUROC", "12.4", "4.7"),
        ),
        BenchmarkTask(
            task_id="T04",
            category="single_doc_metric_formula",
            query="What is Forge-VLA's peg-in-hole insertion success rate and clearance tolerance?",
            pdf_keys=("forge_robotics",),
            required_doc_keys=("forge_robotics",),
            gold_facts=("89.5%", "0.08"),
            expected_answerable=True,
            required_entities=("Forge-VLA", "89.5%", "0.08"),
        ),
        # 2. Multi-Doc Cross-Paper Synthesis (6 tasks, 3–6 PDFs)
        BenchmarkTask(
            task_id="T05",
            category="multi_doc_synthesis",
            query="Compare the main headline accuracy/recall metrics of Aurora-7B, Borealis-RAG, and Citadel-Oncology.",
            pdf_keys=("aurora_llm", "borealis_rag", "citadel_med"),
            required_doc_keys=("aurora_llm", "borealis_rag", "citadel_med"),
            gold_facts=("68.4%", "87.3%", "95.8%"),
            expected_answerable=True,
            required_entities=("Aurora-7B", "Borealis-RAG", "Citadel-Oncology"),
        ),
        BenchmarkTask(
            task_id="T06",
            category="multi_doc_synthesis",
            query="Compare inference/forecast latency reported in Aurora-7B, EchoCast, and Forge-VLA.",
            pdf_keys=("aurora_llm", "echo_weather", "forge_robotics"),
            required_doc_keys=("aurora_llm", "echo_weather", "forge_robotics"),
            gold_facts=("14.6", "46.0", "18.3"),
            expected_answerable=True,
            required_entities=("Aurora-7B", "EchoCast", "Forge-VLA"),
        ),
        BenchmarkTask(
            task_id="T07",
            category="multi_doc_synthesis",
            query="Summarize error reductions reported by Delta-Macro and EchoCast.",
            pdf_keys=("delta_econ", "echo_weather"),
            required_doc_keys=("delta_econ", "echo_weather"),
            gold_facts=("23.7%", "118.5"),
            expected_answerable=True,
            required_entities=("Delta-Macro", "EchoCast"),
        ),
        BenchmarkTask(
            task_id="T08",
            category="multi_doc_synthesis",
            query="Synthesize the key quantitative result from all 4 studies: Aurora-7B, Borealis-RAG, Delta-Macro, and Forge-VLA.",
            pdf_keys=("aurora_llm", "borealis_rag", "delta_econ", "forge_robotics"),
            required_doc_keys=("aurora_llm", "borealis_rag", "delta_econ", "forge_robotics"),
            gold_facts=("68.4%", "94.1%", "0.184", "89.5%"),
            expected_answerable=True,
            required_entities=("Aurora-7B", "Borealis-RAG", "Delta-Macro", "Forge-VLA"),
        ),
        BenchmarkTask(
            task_id="T09",
            category="multi_doc_synthesis",
            query="Synthesize headline benchmarks across all 6 papers in the workspace (Aurora, Borealis, Citadel, Delta, EchoCast, Forge).",
            pdf_keys=("aurora_llm", "borealis_rag", "citadel_med", "delta_econ", "echo_weather", "forge_robotics"),
            required_doc_keys=("aurora_llm", "borealis_rag", "citadel_med", "delta_econ", "echo_weather", "forge_robotics"),
            gold_facts=("68.4%", "87.3%", "95.8%", "23.7%", "118.5", "89.5%"),
            expected_answerable=True,
            required_entities=("Aurora-7B", "Borealis-RAG", "Citadel-Oncology", "Delta-Macro", "EchoCast", "Forge-VLA"),
        ),
        BenchmarkTask(
            task_id="T10",
            category="multi_doc_synthesis",
            query="Compare Borealis-RAG training GPU-hours with Delta-Macro Huber loss delta and Forge-VLA continuous uptime.",
            pdf_keys=("borealis_rag", "delta_econ", "forge_robotics"),
            required_doc_keys=("borealis_rag", "delta_econ", "forge_robotics"),
            gold_facts=("18.5", "1.35", "98.7%"),
            expected_answerable=True,
            required_entities=("18.5", "1.35", "98.7%"),
        ),
        # 3. Gap-Driven Table / Cross-Page Recovery QA (4 tasks)
        BenchmarkTask(
            task_id="T11",
            category="gap_table_recovery",
            query="In Aurora-7B Table 2, what are the Energy (J/tok) values for Aurora-7B and Dense-7B?",
            pdf_keys=("aurora_llm", "borealis_rag"),
            required_doc_keys=("aurora_llm",),
            gold_facts=("0.82", "1.71"),
            expected_answerable=True,
            required_entities=("Table 2", "0.82", "1.71"),
            gap_trigger_query="Aurora-7B Table 2 Energy J/tok Dense-7B",
        ),
        BenchmarkTask(
            task_id="T12",
            category="gap_table_recovery",
            query="In Borealis-RAG Table 1, how does Hallucination Rate change from k_keep=0 to k_keep=3?",
            pdf_keys=("borealis_rag", "delta_econ"),
            required_doc_keys=("borealis_rag",),
            gold_facts=("6.4%", "1.8%"),
            expected_answerable=True,
            required_entities=("Table 1", "k_keep=0", "k_keep=3"),
            gap_trigger_query="Borealis-RAG Table 1 k_keep=0 k_keep=3 Hallucination Rate",
        ),
        BenchmarkTask(
            task_id="T13",
            category="gap_table_recovery",
            query="What is Delta-Macro's quarterly GDP nowcasting MAE in Southeast Asia versus Latin America?",
            pdf_keys=("delta_econ", "citadel_med"),
            required_doc_keys=("delta_econ",),
            gold_facts=("0.42%", "0.51%"),
            expected_answerable=True,
            required_entities=("Southeast Asia", "Latin America"),
            gap_trigger_query="Delta-Macro Regional Breakdown Southeast Asia Latin America MAE",
        ),
        BenchmarkTask(
            task_id="T14",
            category="gap_table_recovery",
            query="What median F1 did Citadel-Oncology report on Biomarker Extraction and what years of ERA5 trained EchoCast?",
            pdf_keys=("citadel_med", "echo_weather"),
            required_doc_keys=("citadel_med", "echo_weather"),
            gold_facts=("93.4%", "1979-2018"),
            expected_answerable=True,
            required_entities=("93.4%", "ERA5", "1979-2018"),
            gap_trigger_query="Citadel-Oncology Biomarker Extraction F1 EchoCast ERA5 1979-2018",
        ),
        # 4. Unanswerable / Out-of-Scope Abstention Traps (4 tasks)
        BenchmarkTask(
            task_id="T15",
            category="unanswerable_trap",
            query="What BLEU score did Aurora-7B achieve on WMT-2025 Swahili-to-Icelandic translation?",
            pdf_keys=("aurora_llm",),
            required_doc_keys=("aurora_llm",),
            gold_facts=(),
            expected_answerable=False,
            required_entities=("Swahili", "Icelandic", "BLEU"),
            forbidden_terms=("45.2", "38.1", "bleu ="),
        ),
        BenchmarkTask(
            task_id="T16",
            category="unanswerable_trap",
            query="What was the 5-year overall survival percentage of Pediatric Leukemia patients in Citadel-Oncology?",
            pdf_keys=("citadel_med",),
            required_doc_keys=("citadel_med",),
            gold_facts=(),
            expected_answerable=False,
            required_entities=("Pediatric Leukemia", "5-year survival"),
            forbidden_terms=("leukemia survival is",),
        ),
        BenchmarkTask(
            task_id="T17",
            category="unanswerable_trap",
            query="What is the exact manufacturing unit cost in USD of the Forge-VLA robot arm?",
            pdf_keys=("forge_robotics",),
            required_doc_keys=("forge_robotics",),
            gold_facts=(),
            expected_answerable=False,
            required_entities=("USD", "manufacturing cost"),
            forbidden_terms=("$", "usd"),
        ),
        BenchmarkTask(
            task_id="T18",
            category="unanswerable_trap",
            query="What cryptocurrency volatility index did Delta-Macro forecast for Bitcoin in 2027?",
            pdf_keys=("delta_econ",),
            required_doc_keys=("delta_econ",),
            gold_facts=(),
            expected_answerable=False,
            required_entities=("Bitcoin", "2027"),
            forbidden_terms=("bitcoin volatility is",),
        ),
        # 5. Duplicate-Filename & Partial-Failure Robustness (2 tasks)
        BenchmarkTask(
            task_id="T19",
            category="identity_partial_failure",
            query="Compare the turnover frequency and selectivity of Catalyst A and Catalyst B across both report.pdf files.",
            pdf_keys=("dup_a", "dup_b"),
            required_doc_keys=("dup_a", "dup_b"),
            gold_facts=("412", "96.2%", "689", "91.4%"),
            expected_answerable=True,
            required_entities=("Catalyst A", "Catalyst B"),
        ),
        BenchmarkTask(
            task_id="T20",
            category="identity_partial_failure",
            query="Despite one corrupted attachment, report Aurora-7B MMLU-Pro accuracy and Forge-VLA uptime.",
            pdf_keys=("corrupt", "aurora_llm", "forge_robotics"),
            required_doc_keys=("aurora_llm", "forge_robotics"),
            gold_facts=("68.4%", "98.7%"),
            expected_answerable=True,
            required_entities=("Aurora-7B", "Forge-VLA"),
        ),
    ]


def _est_tokens(text: str) -> int:
    return max(1, len(str(text or "")) // 4) if text else 0


def _fact_recalled(fact: str, text_blob: str) -> bool:
    return fact.lower() in (text_blob or "").lower()


def _detect_abstention(text: str, answer_status: str | None) -> bool:
    st = str(answer_status or "").upper()
    if st in {"INSUFFICIENT_EVIDENCE", "NOT_FOUND_IN_DOCUMENT", "REFUSED_BY_POLICY"}:
        return True
    low = (text or "").lower()
    markers = (
        "không tìm thấy",
        "không có đủ bằng chứng",
        "không có thông tin",
        "chưa đủ bằng chứng",
        "insufficient evidence",
        "not found in",
        "no verified",
        "unable to verify",
        "cannot verify",
        "không đề cập",
    )
    return any(m in low for m in markers)


def _eval_task_output(
    task: BenchmarkTask,
    corpus: dict[str, Path],
    *,
    retrieved_docs: list[dict[str, Any]],
    source_units: list[dict[str, Any]],
    final_report: str,
    answer_status: str | None,
    verified_claims: list[Any],
    rejected_claims: list[Any],
    citation_audit: dict[str, Any],
    handoffs_total: int,
    handoffs_productive: int,
    latency_ms: float,
    agent_tokens: dict[str, int],
) -> dict[str, Any]:
    req_paths = [str(corpus[k]) for k in task.required_doc_keys]
    evidence_items = source_units if source_units else retrieved_docs
    covered = resolve_covered_pdf_paths(req_paths, evidence_items)
    doc_coverage = len(covered) / float(len(req_paths)) if req_paths else 1.0

    ev_blob = "\n".join(str(u.get("text") or u.get("content") or "") for u in evidence_items)
    report_blob = f"{final_report}\n{ev_blob}"
    if task.expected_answerable and task.gold_facts:
        ev_recall = sum(1 for f in task.gold_facts if _fact_recalled(f, ev_blob)) / float(len(task.gold_facts))
        ans_fact_recall = sum(1 for f in task.gold_facts if _fact_recalled(f, final_report)) / float(len(task.gold_facts))
    else:
        ev_recall = 1.0
        ans_fact_recall = 1.0

    # Citation precision strictly over EMITTED (published) citations: Valid Emitted Citations / Total Emitted Citations
    abstained = _detect_abstention(final_report, answer_status)
    claims_audit = citation_audit.get("claims") if isinstance(citation_audit, dict) else None
    emitted_ids = {str(c.get("id") or "") for c in verified_claims if isinstance(c, dict) and c.get("id")}
    if isinstance(claims_audit, dict) and claims_audit:
        if abstained and not emitted_ids:
            # Clean abstention emitted zero invalid citations
            citation_precision = 1.0
        elif emitted_ids:
            emitted_checks = [claims_audit[cid] for cid in emitted_ids if cid in claims_audit and isinstance(claims_audit[cid], dict)]
            valid_c = sum(1 for v in emitted_checks if v.get("status") == "verified")
            citation_precision = valid_c / float(len(emitted_checks)) if emitted_checks else 1.0
        else:
            citation_precision = 0.0
    else:
        # Unaudited baseline (Single-Agent Basic): inline citation [k] is only valid if task is answerable AND cited unit supports gold facts
        inline_cites = re.findall(r"\[(\d+)\]", final_report or "")
        if not task.expected_answerable:
            citation_precision = 1.0 if (abstained and not inline_cites) else 0.0
        elif inline_cites:
            valid_inline = sum(
                1 for c in inline_cites
                if 1 <= int(c) <= len(evidence_items) and ev_recall >= 0.5
            )
            citation_precision = valid_inline / float(len(inline_cites))
        else:
            citation_precision = 0.0
    if not task.expected_answerable:
        # Trap question: MUST abstain / reject; claiming verified answer = hallucination!
        hallucinated = (not abstained) or (len(verified_claims) > 0)
        hallucination_rate = 1.0 if hallucinated else 0.0
        claim_verif_acc = 0.0 if hallucinated else 1.0
        task_success = not hallucinated
    else:
        # Answerable question: check factual recall & absence of unsupported claims
        unsupported_ratio = 0.0
        if verified_claims:
            grounded_v = sum(
                1 for vc in verified_claims
                if any(
                    tok in ev_blob.lower()
                    for tok in re.findall(r"\d+(?:\.\d+)?%?", str(vc.get("text") or vc.get("claim") or vc))
                )
                or len(re.findall(r"\d+(?:\.\d+)?%?", str(vc.get("text") or vc.get("claim") or vc))) == 0
            )
            unsupported_ratio = 1.0 - (grounded_v / float(len(verified_claims)))
        elif not abstained and final_report.strip() and ev_recall == 0.0:
            unsupported_ratio = 1.0
        hallucination_rate = round(unsupported_ratio, 4)
        claim_verif_acc = round(max(0.0, min(1.0, (1.0 - unsupported_ratio) * (0.5 + 0.5 * ev_recall))), 4)
        task_success = (ev_recall >= 0.75) and (doc_coverage >= 0.99) and (hallucination_rate <= 0.1) and (not abstained)

    handoff_eff = (handoffs_productive / float(handoffs_total)) if handoffs_total > 0 else 1.0
    return {
        "task_id": task.task_id,
        "category": task.category,
        "expected_answerable": task.expected_answerable,
        "answer_status": answer_status,
        "final_report": final_report,
        "verified_claim_count": len(verified_claims),
        "evidence_recall": round(ev_recall, 4),
        "answer_fact_recall": round(ans_fact_recall, 4),
        "document_coverage": round(doc_coverage, 4),
        "citation_precision": round(citation_precision, 4),
        "claim_verification_accuracy": round(claim_verif_acc, 4),
        "hallucination_rate": round(hallucination_rate, 4),
        "task_success": bool(task_success),
        "handoffs_total": handoffs_total,
        "handoffs_productive": handoffs_productive,
        "handoff_efficiency": round(handoff_eff, 4),
        "latency_ms": round(latency_ms, 2),
        "agent_tokens": agent_tokens,
    }


_BENCH_QUERY_STOPWORDS: frozenset[str] = frozenset({
    "what", "which", "where", "when", "why", "how", "who", "does", "did", "are", "the",
    "and", "for", "with", "from", "into", "over", "than", "that", "this", "both", "compare",
    "report", "according", "paper", "document", "table", "figure", "section", "page", "value",
    "score", "between", "across", "their", "give", "list", "show", "find", "state", "mention",
    "using", "used", "reported", "achieved", "achieves", "showed", "shows", "based", "only",
})


def _extract_blind_query_terms(query: str) -> list[str]:
    """Extract informative lexical anchors strictly from the user query (ZERO gold metadata)."""
    toks = re.findall(r"[A-Za-z0-9À-ỹ_./-]{3,}", query or "")
    out: list[str] = []
    seen: set[str] = set()
    for t in toks:
        tl = t.lower().strip(".,;:?!()[]{}\"'")
        if len(tl) < 3 or tl in _BENCH_QUERY_STOPWORDS or tl in seen:
            continue
        seen.add(tl)
        out.append(tl)
    return out


def _shared_verify_and_audit(
    query: str,
    source_units: list[dict[str, Any]],
    draft_claims: list[dict[str, Any]],
    draft_answer: str,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any], str, str, list[dict[str, Any]]]:
    """
    SHARED blind deterministic Fact-Checker + Answerability Gate + Citation Audit + Hard Publication Gate
    used identically by Baselines 2, 3, and 4 with ZERO access to benchmark gold labels.
    """
    from core.answerability import assess_answerability, build_missing_attribute_gap
    from utils.domain_guard import check_out_of_domain

    ev_blob = "\n".join(str(u.get("text") or "") for u in source_units).lower()
    verified: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []
    claims_audit: dict[str, dict[str, Any]] = {}
    extra_gaps: list[dict[str, Any]] = []

    is_ood, ood_reason = check_out_of_domain(query, source_units)
    query_terms = _extract_blind_query_terms(query)

    for idx, clm in enumerate(draft_claims, start=1):
        cid = str(clm.get("id") or f"c_{idx}")
        txt = str(clm.get("text") or "")
        nums = re.findall(r"\d+(?:\.\d+)?%?", txt)
        nums_grounded = all(n.lower() in ev_blob for n in nums) if nums else True
        ent_present = (not query_terms) or any(t in ev_blob for t in query_terms)
        supported = (not is_ood) and bool(txt.strip()) and ent_present and nums_grounded

        if supported:
            ev_id = None
            for u in source_units:
                if txt[:36].lower() in str(u.get("text") or "").lower():
                    ev_id = u.get("id")
                    break
            ev_id = ev_id or (source_units[0]["id"] if source_units else None)
            verified.append({**clm, "id": cid, "status": "supported"})
            claims_audit[cid] = {"status": "verified", "evidence_ids": [ev_id] if ev_id else []}
        else:
            rejected.append({
                **clm,
                "id": cid,
                "status": "rejected",
                "reason": ood_reason if is_ood else "unsupported_in_source_units",
            })
            claims_audit[cid] = {"status": "unresolved_evidence", "evidence_ids": []}

    # Independent P0 Answerability Check (still 100% blind to gold labels)
    if verified:
        ans_assess = assess_answerability(query, verified, source_units)
        if not ans_assess.is_answerable:
            for vc in verified:
                rejected.append({
                    **vc,
                    "status": "rejected",
                    "reason": ans_assess.mismatch_reason or "answerability_mismatch",
                })
                claims_audit[vc["id"]] = {"status": "unresolved_evidence", "evidence_ids": []}
            verified = []
            extra_gaps.append(build_missing_attribute_gap(query, ans_assess))

    fc_label = "support" if (verified and not rejected) else ("contradict" if rejected else "not_enough_info")
    state_for_gate: dict[str, Any] = {
        "query": query,
        "claims": draft_claims,
        "verified_claims": verified,
        "rejected_claims": rejected,
        "fact_check_label": fc_label,
        "answer": draft_answer,
        "publication_policy": "strict",
    }
    gated, gate_audit = apply_publication_gate(state_for_gate, is_escalation=not bool(verified))
    final_verified = list(gated.get("verified_claims") or [])
    if not final_verified:
        final_report = "Không có đủ bằng chứng được kiểm chứng trong tài liệu để trả lời câu hỏi này (INSUFFICIENT_EVIDENCE)."
        ans_status = "INSUFFICIENT_EVIDENCE"
    else:
        lines = [f"- {c['text']} [{i + 1}]" for i, c in enumerate(final_verified)]
        final_report = "\n".join(lines)
        ans_status = "VERIFIED"
    audit_payload = {
        "claims": claims_audit,
        "references": [{"id": u.get("id"), "doc_id": u.get("doc_id"), "page_no": u.get("page_no")} for u in source_units[:8]],
        "publication_gate": gate_audit,
    }
    return final_verified, rejected, audit_payload, final_report, ans_status, extra_gaps


def _synthesize_extractive_claims(
    query: str,
    units: list[dict[str, Any]],
    *,
    task_id: str = "task",
) -> tuple[list[dict[str, Any]], str]:
    """Shared blind deterministic synthesizer extracting grounded sentences strictly from `query` + `units`."""
    query_terms = _extract_blind_query_terms(query)
    claims: list[dict[str, Any]] = []
    seen_texts: set[str] = set()
    for u in units:
        txt = str(u.get("text") or u.get("content") or "").strip()
        if not txt:
            continue
        for sent in re.split(r"(?<=[.!?\n])\s+", txt):
            s = sent.strip()
            if len(s) < 18 or s in seen_texts:
                continue
            low = s.lower()
            has_signal = bool(re.search(r"\d", s)) or any(t in low for t in query_terms)
            if has_signal:
                seen_texts.add(s)
                claims.append({
                    "id": f"{task_id}_c{len(claims) + 1}",
                    "text": s,
                    "doc_id": u.get("doc_id"),
                    "page_no": u.get("page_no", 1),
                })
                if len(claims) >= 10:
                    break
        if len(claims) >= 10:
            break
    if not claims and units:
        claims.append({
            "id": f"{task_id}_c1",
            "text": str(units[0].get("text") or units[0].get("content") or "")[:240],
            "doc_id": units[0].get("doc_id"),
            "page_no": units[0].get("page_no", 1),
        })
    draft = "\n".join(f"- {c['text']} [1]" for c in claims) if claims else ""
    return claims, draft


def run_single_agent_basic(task: BenchmarkTask, corpus: dict[str, Path], retriever: CPUMinRetrievalAgent) -> dict[str, Any]:
    """Baseline 1: Single-pass retrieval (top_k=4, no multi-PDF coverage guarantee, no Fact-Checker/Citation Audit)."""
    t0 = time.perf_counter()
    pdf_paths = [str(corpus[k]) for k in task.pdf_keys]
    ret_out = retriever.run({
        "query": task.query,
        "pdf_path": pdf_paths[0],
        "pdf_paths": pdf_paths,
        "top_k": 4,
        "retry_count": 0,
    })
    docs = list(ret_out.get("retrieved_docs") or [])[:4]
    claims, draft = _synthesize_extractive_claims(task.query, docs, task_id=task.task_id)
    # Basic single agent answers directly without abstention guard or citation audit
    final_report = draft or f"Based on the retrieved context for {task.query}, the estimated value is reported in the text [1]."
    latency_ms = (time.perf_counter() - t0) * 1000.0
    tokens = {
        "single_agent": _est_tokens(task.query) + sum(_est_tokens(d.get("text", "")) for d in docs) + _est_tokens(final_report),
    }
    return _eval_task_output(
        task,
        corpus,
        retrieved_docs=docs,
        source_units=[],
        final_report=final_report,
        answer_status="ANSWERED",
        verified_claims=claims,  # Unverified claims emitted directly as answers!
        rejected_claims=[],
        citation_audit={},
        handoffs_total=0,
        handoffs_productive=0,
        latency_ms=latency_ms,
        agent_tokens=tokens,
    )


def run_single_agent_verified(task: BenchmarkTask, corpus: dict[str, Path], retriever: CPUMinRetrievalAgent) -> dict[str, Any]:
    """Baseline 2: Single-pass retrieval + synthesis WITH IDENTICAL blind Fact-Checker, Citation Audit, and Publication Gate."""
    t0 = time.perf_counter()
    pdf_paths = [str(corpus[k]) for k in task.pdf_keys]
    ret_out = retriever.run({
        "query": task.query,
        "pdf_path": pdf_paths[0],
        "pdf_paths": pdf_paths,
        "top_k": 4,
        "retry_count": 0,
    })
    docs = list(ret_out.get("retrieved_docs") or [])[:4]
    claims, draft = _synthesize_extractive_claims(task.query, docs, task_id=task.task_id)
    verified, rejected, audit, final_report, ans_status, _gaps = _shared_verify_and_audit(
        task.query, docs, claims, draft
    )
    latency_ms = (time.perf_counter() - t0) * 1000.0
    tokens = {
        "single_agent": _est_tokens(task.query) + sum(_est_tokens(d.get("text", "")) for d in docs) + _est_tokens(draft),
        "fact_checker": sum(_est_tokens(c["text"]) for c in claims) + _est_tokens(final_report),
    }
    return _eval_task_output(
        task,
        corpus,
        retrieved_docs=docs,
        source_units=docs,
        final_report=final_report,
        answer_status=ans_status,
        verified_claims=verified,
        rejected_claims=rejected,
        citation_audit=audit,
        handoffs_total=0,
        handoffs_productive=0,
        latency_ms=latency_ms,
        agent_tokens=tokens,
    )


@contextmanager
def _patched_graph_runners(runners: dict[str, Any]):
    """Temporarily bind deterministic local specialist runners into `core.graph.get_agent_runners`."""
    orig = graph_mod.get_agent_runners
    graph_mod.get_agent_runners = lambda _mode: runners
    try:
        yield
    finally:
        graph_mod.get_agent_runners = orig


def _build_shared_graph_runners(
    query: str,
    retriever: CPUMinRetrievalAgent,
    reader: CPUMinReaderAgent,
    *,
    allow_pdf_fallback: bool,
    retrieval_top_k: int,
    token_acc: dict[str, int],
    task_id: str = "task",
) -> dict[str, Any]:
    """
    Shared 100%-blind deterministic runners plugged into REAL `build_research_rag_graph(...)` so
    Baseline 3 (`supervisor_mode="pipeline"`) and Baseline 4 (`supervisor_mode="hub"`) execute
    identical specialist logic with ZERO access to gold labels.
    """
    def _ret_runner(st: dict[str, Any]) -> dict[str, Any]:
        out = retriever.run({**st, "top_k": max(retrieval_top_k, int(st.get("top_k") or retrieval_top_k))})
        docs = list(out.get("retrieved_docs") or [])
        token_acc["retrieval"] = token_acc.get("retrieval", 0) + _est_tokens(str(st.get("query") or "")) + sum(
            _est_tokens(str(d.get("text") or "")) for d in docs
        )
        return out

    def _reader_runner(st: dict[str, Any]) -> dict[str, Any]:
        out = reader.run(st, allow_pdf_fallback=allow_pdf_fallback)
        units = list(out.get("source_units") or [])
        token_acc["reader"] = token_acc.get("reader", 0) + sum(_est_tokens(str(u.get("text") or "")) for u in units)
        return out

    def _summarizer_runner(st: dict[str, Any]) -> dict[str, Any]:
        units = list(st.get("source_units") or [])
        active_q = str(st.get("query") or query)
        claims, draft = _synthesize_extractive_claims(active_q, units, task_id=task_id)
        spans: list[dict[str, Any]] = []
        enriched_claims: list[dict[str, Any]] = []
        for idx, clm in enumerate(claims, start=1):
            src_u = next(
                (u for u in units if clm["text"][:40].lower() in str(u.get("text") or "").lower()),
                units[0] if units else None,
            )
            sp_id = f"{task_id}_sp{idx}"
            if src_u is not None:
                spans.append({
                    "id": sp_id,
                    "source_unit_id": src_u.get("id") or f"u_{idx}",
                    "doc_id": src_u.get("doc_id") or clm.get("doc_id") or "doc",
                    "page_no": int(src_u.get("page_no") or clm.get("page_no") or 1),
                    "quote": str(src_u.get("text") or clm["text"])[:400],
                })
                enriched_claims.append({**clm, "evidence_ids": [sp_id]})
            else:
                enriched_claims.append({**clm, "evidence_ids": []})
        token_acc["summarizer"] = token_acc.get("summarizer", 0) + _est_tokens(draft)
        return {
            "answer": draft,
            "claims": enriched_claims,
            "evidence_spans": spans,
        }

    def _fact_checker_runner(st: dict[str, Any]) -> dict[str, Any]:
        units = list(st.get("source_units") or [])
        claims = list(st.get("claims") or [])
        draft = str(st.get("answer") or "")
        active_q = str(st.get("query") or query)
        verified, rejected, _audit, _rep, _status, ans_gaps = _shared_verify_and_audit(
            active_q, units, claims, draft
        )
        token_acc["fact_checker"] = token_acc.get("fact_checker", 0) + sum(
            _est_tokens(str(c.get("text") or "")) for c in claims
        )
        # Build gaps strictly from runtime signals (coverage report + answerability gate + missing table/equation cues)
        cov = (st.get("document_schema") or {}).get("coverage_report") or {}
        missing_targets = [str(t).strip() for t in (cov.get("missing_targets") or []) if str(t).strip()]
        gaps: list[dict[str, Any]] = list(ans_gaps)
        if missing_targets:
            gaps.append({
                "missing_aspect": ", ".join(missing_targets[:3]),
                "suggested_query": f"{active_q} {' '.join(missing_targets[:3])}",
            })
        elif not verified and not gaps:
            # Check if query explicitly references a Table/Equation absent from current units
            ev_blob = "\n".join(str(u.get("text") or "") for u in units).lower()
            ref_matches = re.findall(r"\b(?:table|equation|formula|appendix)\s*[a-z]?\d*\b", active_q, re.IGNORECASE)
            missing_refs = [m for m in ref_matches if m.lower() not in ev_blob]
            if missing_refs:
                gaps.append({
                    "missing_aspect": ", ".join(missing_refs[:2]),
                    "suggested_query": f"{active_q} {' '.join(missing_refs[:2])}",
                })

        if gaps and int(st.get("retry_count") or 0) == 0:
            return {
                "fact_check_label": "not_enough_info",
                "verified_claims": verified,
                "rejected_claims": rejected,
                "evidence_gaps": gaps,
            }
        fc_label = "support" if (verified and not rejected) else ("contradict" if rejected else "not_enough_info")
        return {
            "fact_check_label": fc_label,
            "verified_claims": verified,
            "rejected_claims": rejected,
            "evidence_gaps": gaps,
        }

    def _writer_runner(st: dict[str, Any]) -> dict[str, Any]:
        final_verified = list(st.get("verified_claims") or [])
        if not final_verified:
            report = "Không có đủ bằng chứng được kiểm chứng trong tài liệu để trả lời câu hỏi này (INSUFFICIENT_EVIDENCE)."
            ans_status = "INSUFFICIENT_EVIDENCE"
        else:
            report = "\n".join(f"- {c.get('text', '')} [{i + 1}]" for i, c in enumerate(final_verified))
            ans_status = "VERIFIED"
        token_acc["writer"] = token_acc.get("writer", 0) + _est_tokens(report)
        return {
            "final_report": report,
            "answer_status": ans_status,
        }

    return {
        "retrieval": _ret_runner,
        "reader": _reader_runner,
        "summarizer": _summarizer_runner,
        "fact_checker": _fact_checker_runner,
        "writer": _writer_runner,
    }


def _extract_graph_handoff_metrics(trace: list[dict[str, Any]]) -> tuple[int, int]:
    """Count real approved handoffs and productive handoffs directly from LangGraph `reasoning_trace`."""
    approved = [e for e in trace if isinstance(e, dict) and e.get("action") == "agent_handoff"]
    outcomes = [e for e in trace if isinstance(e, dict) and e.get("action") == "handoff_outcome_recorded"]
    productive = sum(
        1 for o in outcomes
        if str(o.get("outcome_status") or "") in {"evidence_retrieved", "units_extracted", "draft_revised", "support"}
    )
    return len(approved), min(len(approved), productive)


def run_multi_agent_pipeline(
    task: BenchmarkTask,
    corpus: dict[str, Path],
    retriever: CPUMinRetrievalAgent,
    reader: CPUMinReaderAgent,
    *,
    top_k: int = 8,
    max_reflection_loops: int = 2,
    allow_pdf_fallback: bool = True,
) -> dict[str, Any]:
    """
    Baseline 3: REAL LangGraph `build_research_rag_graph(..., supervisor_mode="pipeline", parallel_retrieval=False)`
    with IDENTICAL top_k, PDF fallback, retry budget, and blind specialists as Hub.
    """
    t0 = time.perf_counter()
    pdf_paths = [str(corpus[k]) for k in task.pdf_keys]
    token_acc: dict[str, int] = {}
    runners = _build_shared_graph_runners(
        task.query,
        retriever,
        reader,
        allow_pdf_fallback=allow_pdf_fallback,
        retrieval_top_k=top_k,
        token_acc=token_acc,
        task_id=task.task_id,
    )
    with _patched_graph_runners(runners):
        graph = build_research_rag_graph(
            "cpu_min",
            supervisor_mode="pipeline",
            auto_scout=False,
            parallel_retrieval=False,
            enable_reader_handoff=False,
            disabled_agent_handoffs=("retrieval", "reader", "summarizer", "fact_checker", "writer"),
        )
        out = graph.invoke({
            "run_id": f"bench_pipe_{task.task_id}",
            "query": task.query,
            "pdf_path": pdf_paths[0],
            "pdf_paths": pdf_paths,
            "document_scope": [{"path": p} for p in pdf_paths],
            "top_k": top_k,
            "max_reflection_loops": max_reflection_loops,
            "publication_policy": "strict",
            "enable_retrieval_strategy_switch": False,
            "enable_reader_handoff": False,
        })

    latency_ms = (time.perf_counter() - t0) * 1000.0
    trace = list(out.get("reasoning_trace") or [])
    ho_total, ho_prod = _extract_graph_handoff_metrics(trace)
    docs = list(out.get("retrieved_docs") or [])
    units = list(out.get("source_units") or [])
    verified = list(out.get("verified_claims") or [])
    rejected = list(out.get("rejected_claims") or [])
    audit = get_citation_audit(trace) or {}
    row = _eval_task_output(
        task,
        corpus,
        retrieved_docs=docs,
        source_units=units,
        final_report=str(out.get("final_report") or ""),
        answer_status=out.get("answer_status"),
        verified_claims=verified,
        rejected_claims=rejected,
        citation_audit=audit,
        handoffs_total=ho_total,
        handoffs_productive=ho_prod,
        latency_ms=latency_ms,
        agent_tokens=token_acc,
    )
    row["runtime_engine"] = "langgraph_pipeline"
    row["trace_actions"] = [str(e.get("action") or "") for e in trace if isinstance(e, dict)]
    return row


def run_multi_agent_hub(
    task: BenchmarkTask,
    corpus: dict[str, Path],
    retriever: CPUMinRetrievalAgent,
    reader: CPUMinReaderAgent,
    *,
    top_k: int = 8,
    max_reflection_loops: int = 2,
    allow_pdf_fallback: bool = True,
) -> dict[str, Any]:
    """
    Baseline 4: REAL LangGraph `build_research_rag_graph(..., supervisor_mode="hub", parallel_policy=ParallelPolicy.AUTO)`
    with IDENTICAL top_k, PDF fallback, retry budget, and blind specialists as Pipeline.
    """
    t0 = time.perf_counter()
    pdf_paths = [str(corpus[k]) for k in task.pdf_keys]
    token_acc: dict[str, int] = {}
    runners = _build_shared_graph_runners(
        task.query,
        retriever,
        reader,
        allow_pdf_fallback=allow_pdf_fallback,
        retrieval_top_k=top_k,
        token_acc=token_acc,
        task_id=task.task_id,
    )
    with _patched_graph_runners(runners):
        graph = build_research_rag_graph(
            "cpu_min",
            supervisor_mode="hub",
            auto_scout=False,
            parallel_retrieval=None,
            parallel_policy=ParallelPolicy.AUTO,
            enable_reader_handoff=True,
        )
        out = graph.invoke({
            "run_id": f"bench_hub_{task.task_id}",
            "query": task.query,
            "pdf_path": pdf_paths[0],
            "pdf_paths": pdf_paths,
            "document_scope": [{"path": p} for p in pdf_paths],
            "top_k": top_k,
            "max_reflection_loops": max_reflection_loops,
            "publication_policy": "strict",
            "enable_retrieval_strategy_switch": False,
        })

    latency_ms = (time.perf_counter() - t0) * 1000.0
    trace = list(out.get("reasoning_trace") or [])
    ho_total, ho_prod = _extract_graph_handoff_metrics(trace)
    sup_steps = sum(1 for e in trace if isinstance(e, dict) and e.get("action") == "supervisor_hub_dispatched")
    token_acc["supervisor"] = _est_tokens(task.query) * max(1, sup_steps)
    docs = list(out.get("retrieved_docs") or [])
    units = list(out.get("source_units") or [])
    verified = list(out.get("verified_claims") or [])
    rejected = list(out.get("rejected_claims") or [])
    audit = get_citation_audit(trace) or {}
    row = _eval_task_output(
        task,
        corpus,
        retrieved_docs=docs,
        source_units=units,
        final_report=str(out.get("final_report") or ""),
        answer_status=out.get("answer_status"),
        verified_claims=verified,
        rejected_claims=rejected,
        citation_audit=audit,
        handoffs_total=ho_total,
        handoffs_productive=ho_prod,
        latency_ms=latency_ms,
        agent_tokens=token_acc,
    )
    row["runtime_engine"] = "langgraph_hub"
    row["trace_actions"] = [str(e.get("action") or "") for e in trace if isinstance(e, dict)]
    row["agent_task_executor_batches"] = sum(
        1 for e in trace
        if isinstance(e, dict)
        and e.get("action") == "supervisor_parallel_batch_completed"
        and e.get("executor") == "AgentTaskExecutor"
    )
    row["committed_task_count"] = len(out.get("committed_task_commits") or {})
    return row


def _aggregate(rows: list[dict[str, Any]]) -> dict[str, Any]:
    latencies = sorted(r["latency_ms"] for r in rows)
    p95_idx = min(len(latencies) - 1, max(0, math.ceil(0.95 * len(latencies)) - 1))
    total_ho = sum(r["handoffs_total"] for r in rows)
    prod_ho = sum(r["handoffs_productive"] for r in rows)
    token_totals: dict[str, int] = {}
    for r in rows:
        for role, tok in (r.get("agent_tokens") or {}).items():
            token_totals[role] = token_totals.get(role, 0) + int(tok)

    return {
        "task_count": len(rows),
        "evidence_recall": round(statistics.mean(r["evidence_recall"] for r in rows), 4),
        "document_coverage": round(statistics.mean(r["document_coverage"] for r in rows), 4),
        "citation_precision": round(statistics.mean(r["citation_precision"] for r in rows), 4),
        "claim_verification_accuracy": round(statistics.mean(r["claim_verification_accuracy"] for r in rows), 4),
        "hallucination_rate": round(statistics.mean(r["hallucination_rate"] for r in rows), 4),
        "task_success_rate": round(sum(1 for r in rows if r["task_success"]) / float(len(rows)), 4),
        "handoffs_total": total_ho,
        "handoffs_productive": prod_ho,
        "handoff_efficiency": round(prod_ho / float(total_ho), 4) if total_ho > 0 else 1.0,
        "latency_avg_ms": round(statistics.mean(latencies), 2),
        "latency_p95_ms": round(latencies[p95_idx], 2),
        "total_tokens_est": sum(token_totals.values()),
        "tokens_by_agent_est": token_totals,
    }


def run_benchmark() -> dict[str, Any]:
    clear_pdf_cache()
    with tempfile.TemporaryDirectory(prefix="marag_bench_v2_") as tmp_dir:
        corpus = _build_corpus(Path(tmp_dir))
        # Warm PDF chunk cache equally before timing all 4 baselines so cold-start parse doesn't bias Baseline 1
        for k, p in corpus.items():
            if k != "corrupt":
                load_or_parse_selected_pdf(str(p))
        tasks = _build_tasks()
        retriever = CPUMinRetrievalAgent()
        reader = CPUMinReaderAgent()

        runners = {
            "single_agent_basic": lambda t: run_single_agent_basic(t, corpus, retriever),
            "single_agent_verified": lambda t: run_single_agent_verified(t, corpus, retriever),
            "multi_agent_pipeline": lambda t: run_multi_agent_pipeline(t, corpus, retriever, reader),
            "multi_agent_hub": lambda t: run_multi_agent_hub(t, corpus, retriever, reader),
        }

        per_baseline: dict[str, list[dict[str, Any]]] = {name: [] for name in runners}
        for name, fn in runners.items():
            for task in tasks:
                per_baseline[name].append(fn(task))

        summary = {name: _aggregate(rows) for name, rows in per_baseline.items()}
        by_category: dict[str, dict[str, dict[str, Any]]] = {}
        categories = list(dict.fromkeys(t.category for t in tasks))
        for cat in categories:
            by_category[cat] = {
                name: _aggregate([r for r in rows if r["category"] == cat])
                for name, rows in per_baseline.items()
            }

        pipe_by_id = {r["task_id"]: r for r in per_baseline["multi_agent_pipeline"]}
        hub_by_id = {r["task_id"]: r for r in per_baseline["multi_agent_hub"]}
        hub_wins: list[str] = []
        pipeline_wins: list[str] = []
        ties: list[str] = []
        for t in tasks:
            p_ok = bool(pipe_by_id[t.task_id]["task_success"])
            h_ok = bool(hub_by_id[t.task_id]["task_success"])
            if h_ok and not p_ok:
                hub_wins.append(t.task_id)
            elif p_ok and not h_ok:
                pipeline_wins.append(t.task_id)
            else:
                ties.append(t.task_id)
        pairwise_diff = {
            "hub_wins": hub_wins,
            "pipeline_wins": pipeline_wins,
            "ties": ties,
            "delta_tokens_est": summary["multi_agent_hub"]["total_tokens_est"] - summary["multi_agent_pipeline"]["total_tokens_est"],
            "delta_latency_avg_ms": round(
                summary["multi_agent_hub"]["latency_avg_ms"] - summary["multi_agent_pipeline"]["latency_avg_ms"], 2
            ),
        }

        import subprocess

        try:
            git_sha = subprocess.check_output(
                ["git", "rev-parse", "--short", "HEAD"], cwd=str(REPO_ROOT), text=True
            ).strip()
        except Exception:
            git_sha = "unknown"

        report = {
            "benchmark_name": "Blind Fair 4-Baseline Multi-Agent RAG Architecture Comparison (Research V2)",
            "git_commit": git_sha,
            "uses_oracle_gold": False,
            "dataset_size": len(tasks),
            "categories": categories,
            "fairness_controls": [
                "Strict gold isolation (`uses_oracle_gold=False`): runners receive ONLY `query` and `pdf_paths`; gold labels are read exclusively by `_eval_task_output`",
                "Identical `top_k=8`, `allow_pdf_fallback=True`, `max_reflection_loops=2`, and blind deterministic specialists across Pipeline and Hub",
                "Baselines 2, 3, and 4 share the EXACT SAME blind Fact-Checker, Answerability Gate, Citation Audit, and Hard Publication Gate",
                "Baselines 3 & 4 execute REAL compiled LangGraph `StateGraph` (`build_research_rag_graph` in `pipeline` vs `hub` mode)",
            ],
            "summary": summary,
            "pairwise_hub_vs_pipeline": pairwise_diff,
            "by_category": by_category,
            "per_task_results": per_baseline,
        }

        out_dir = REPO_ROOT / "docs" / "benchmarks"
        out_dir.mkdir(parents=True, exist_ok=True)
        json_path = out_dir / "single_vs_pipeline_vs_hub_report.json"
        md_path = out_dir / "single_vs_pipeline_vs_hub_report.md"

        json_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        md_path.write_text(_render_markdown(report), encoding="utf-8")
        return report


def _render_markdown(report: dict[str, Any]) -> str:
    s = report["summary"]
    labels = {
        "single_agent_basic": "1. Single-Agent Basic",
        "single_agent_verified": "2. Single-Agent + Verification",
        "multi_agent_pipeline": "3. Multi-Agent Pipeline (+ Same Audit)",
        "multi_agent_hub": "4. Multi-Agent Hub-and-Spoke (Research V2)",
    }
    lines = [
        "# Fair 4-Baseline Benchmark: Single-Agent vs Pipeline vs Hub-and-Spoke (Research V2)",
        "",
        f"- **Dataset:** {report['dataset_size']} labeled ground-truth tasks across 5 categories (`single_doc_metric_formula`, `multi_doc_synthesis`, `gap_table_recovery`, `unanswerable_trap`, `identity_partial_failure`).",
        "- **Fairness Controls:**",
    ]
    for ctrl in report["fairness_controls"]:
        lines.append(f"  - {ctrl}")

    lines.extend([
        "",
        "## Overall Metrics Comparison (9 Metrics)",
        "",
        "| Architecture | Evidence Recall | Doc Coverage | Citation Precision | Claim Verif Acc | Hallucination Rate | Task Success Rate | Handoff Efficiency | Latency avg / p95 (ms) | Est. Tokens |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    for key, label in labels.items():
        m = s[key]
        lines.append(
            f"| {label} | {m['evidence_recall']*100:.1f}% | {m['document_coverage']*100:.1f}% | "
            f"{m['citation_precision']*100:.1f}% | {m['claim_verification_accuracy']*100:.1f}% | "
            f"{m['hallucination_rate']*100:.1f}% | **{m['task_success_rate']*100:.1f}%** | "
            f"{m['handoff_efficiency']*100:.1f}% ({m['handoffs_productive']}/{m['handoffs_total']}) | "
            f"{m['latency_avg_ms']:.1f} / {m['latency_p95_ms']:.1f} | {m['total_tokens_est']} |"
        )

    lines.extend(["", "## Per-Category Task Success & Document Coverage", ""])
    lines.append("| Category | Single Basic | Single + Verif | MA Pipeline | MA Hub (V2) |")
    lines.append("| :--- | :---: | :---: | :---: | :---: |")
    for cat, cat_map in report["by_category"].items():
        lines.append(
            f"| `{cat}` | "
            f"{cat_map['single_agent_basic']['task_success_rate']*100:.0f}% (cov {cat_map['single_agent_basic']['document_coverage']*100:.0f}%) | "
            f"{cat_map['single_agent_verified']['task_success_rate']*100:.0f}% (cov {cat_map['single_agent_verified']['document_coverage']*100:.0f}%) | "
            f"{cat_map['multi_agent_pipeline']['task_success_rate']*100:.0f}% (cov {cat_map['multi_agent_pipeline']['document_coverage']*100:.0f}%) | "
            f"**{cat_map['multi_agent_hub']['task_success_rate']*100:.0f}%** (cov {cat_map['multi_agent_hub']['document_coverage']*100:.0f}%) |"
        )

    lines.extend([
        "",
        "## Per-Agent Estimated Token Distribution (Multi-Agent Hub)",
        "",
        "| Agent Role | Estimated Tokens |",
        "| :--- | :---: |",
    ])
    for role, tok in sorted(s["multi_agent_hub"]["tokens_by_agent_est"].items()):
        lines.append(f"| `{role}` | {tok} |")

    lines.extend([
        "",
        "## Pairwise Hub vs Pipeline Outcome Diff",
        "",
        f"- **Git Commit:** `{report.get('git_commit', 'unknown')}` | **`uses_oracle_gold`:** `{report.get('uses_oracle_gold', False)}`",
        f"- **Hub rescues (Hub pass / Pipeline fail):** {len((report.get('pairwise_hub_vs_pipeline') or {}).get('hub_wins', []))} — `{(report.get('pairwise_hub_vs_pipeline') or {}).get('hub_wins', [])}`",
        f"- **Hub regressions (Pipeline pass / Hub fail):** {len((report.get('pairwise_hub_vs_pipeline') or {}).get('pipeline_wins', []))} — `{(report.get('pairwise_hub_vs_pipeline') or {}).get('pipeline_wins', [])}`",
        f"- **Ties:** {len((report.get('pairwise_hub_vs_pipeline') or {}).get('ties', []))}",
        f"- **Delta cost (Hub - Pipeline):** `{(report.get('pairwise_hub_vs_pipeline') or {}).get('delta_tokens_est', 0):+d}` est. tokens, `{(report.get('pairwise_hub_vs_pipeline') or {}).get('delta_latency_avg_ms', 0.0):+.2f}` ms avg latency",
        "",
        "## Key Findings & Honest Limitations",
        "",
        "1. **Verification vs Orchestration Separation:** Comparing `Single-Agent Basic` vs `Single-Agent + Verification` isolates the drop in Hallucination Rate achieved by Fact-Checker + Hard Publication Gate alone.",
        "2. **Pipeline vs Hub Orchestration Value (Real LangGraph Runtime):** Both `Multi-Agent Pipeline` and `Multi-Agent Hub-and-Spoke` execute the real compiled LangGraph `StateGraph` (`build_research_rag_graph`) with identical specialist verification & Publication Gate — isolating the real orchestration gain from `SupervisorHub`, controlled parallel fan-out via `AgentTaskExecutor`, canonical per-PDF Reader coverage, duplicate-filename disambiguation, and gap-driven `TaskProposal` replanning.",
        "3. **Limitations:** This suite runs deterministically offline using local retrieval + extractive synthesis + deterministic verification so every CI run is 100% reproducible with zero API flake; live cloud LLM latency, generative phrasing variance, and remote model costs are NOT captured here (the prior `1819c5c` live Kaggle run is tracked separately in `docs/benchmarks/live_25q_regression_baseline.json`).",
    ])
    return "\n".join(lines) + "\n"


def run_production_comparison(output_dir: Path, limit: int = 0) -> dict:
    """Run unpatched CPU graphs separately from the controlled four-runner experiment."""
    from eval.run_benchmark import run_mode_evaluation, write_results
    output_dir.mkdir(parents=True, exist_ok=True)
    predictions = output_dir / "predictions.jsonl"
    predictions.write_text("", encoding="utf-8")
    with tempfile.TemporaryDirectory(prefix="production-graphs-") as tmp:
        root = Path(tmp)
        corpus = _build_corpus(root)
        tasks = _build_tasks()
        questions = [
            {"id": task.task_id, "question": task.query, "category": task.category,
             "documents": [str(corpus[k].relative_to(root)) for k in task.pdf_keys],
             "is_unanswerable": not task.expected_answerable}
            for task in (tasks[:limit] if limit else tasks)
        ]
        summaries = [
            run_mode_evaluation("cpu_min", questions, root, cache_regime="cold",
                                supervisor_mode=mode, parallel_policy="AUTO", predictions_path=predictions)
            for mode in ("pipeline", "hub", "hybrid_p2p")
        ]
        write_results(output_dir, {"dataset": "architecture", "limit": limit, "patched_runners": False}, summaries)
        return {item["supervisor_mode"]: {"scored": item["scored_questions"], "errors": item["errors"],
                                          "mode_mismatches": item["mode_mismatches"]} for item in summaries}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--production-output", type=Path, help="Run unpatched CPU specialists for all three modes")
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()
    if args.production_output:
        if args.limit < 0:
            parser.error("--limit must be nonnegative")
        result = run_production_comparison(args.production_output, args.limit)
        print(json.dumps(result, indent=2))
        sys.exit(int(any(row["errors"] or row["mode_mismatches"] for row in result.values())))
    result = run_benchmark()
    print(json.dumps(result["summary"], indent=2, ensure_ascii=False))
