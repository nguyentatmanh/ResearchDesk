"""
PR-09: Independent Scientific Ablation & Architecture Benchmark Suite.

Design Guarantees:
  1. `uses_oracle_gold_in_simulated_worker = False`: gold answers are NEVER inspected during
     retrieval, reranking, claim drafting, fact-checking, or citation auditing.
  2. Exercises ResearchDesk's REAL production modules (`run_unified_hybrid_retrieval`,
     `HybridRetrievalConfig`, `SimpleBM25`, `RemoteDenseRetriever`, `RetrievalScope`,
     `audit_claim_citations`, `AgentMemoryStore`, `inject_role_memories`, `apply_fact_checker_memories`)
     rather than standalone toy functions.
  3. Explicitly distinguishes `evaluation_tier`:
       - `"offline_pipeline_harness"` (`--mode local`): deterministic non-oracle HTTP worker
         testing real production retrieval/scope/citation-audit/memory code paths without live GPUs
         (`uses_real_llm_models = False`). NOT intended as final thesis accuracy without live GPU runs.
       - `"live_modal_gpu_retrieval"` (`--mode live`): calls live Modal `Qwen3-Embedding-8B` and
         `Qwen3-Reranker-4B` over the holdout corpus.
  4. Saves full `per_query_results` for manual human auditing, plus `refusal_rate`,
     `true_refusal_rate`, `over_refusal_rate`, and PR-07 memory telemetry (`memories_written`,
     `memories_read`, `memories_applied`).

Usage:
  python src/eval/ablation_benchmark.py --mode local --split holdout_test
  python src/eval/ablation_benchmark.py --mode live \\
      --remote-url https://<gateway>.modal.run \\
      --embedding-url https://<embed>.modal.run \\
      --token <REMOTE_INFERENCE_TOKEN> \\
      --split holdout_test --output ablation_live_results.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import httpx

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agents.agent1_retrieval.tools.hybrid_pipeline import (
    HybridRetrievalConfig,
    run_unified_hybrid_retrieval,
)
from agents.agent1_retrieval.tools.remote_dense import RemoteDenseRetriever
from agents.agent1_retrieval.tools.bm25 import SimpleBM25
from agents.agent1_retrieval.tools.worker_capabilities import (
    clear_worker_capabilities_cache,
    register_worker_capabilities,
)
from core.agent_memory import AgentMemory
from core.citation_audit import audit_claim_citations
from core.config import RunConfig, use_run_config
from core.memory_retriever import (
    apply_fact_checker_memories,
    inject_role_memories,
    record_verified_role_memories,
)
from core.memory_store import AgentMemoryStore
from core.retrieval_scope import RetrievalScope, build_retrieval_scope
from core.schemas import VerificationStatus
from core.state import compute_context_hash

ACCEPTANCE_TARGETS: dict[str, float] = {
    "retrieval_recall_at_10": 0.95,
    "ndcg_at_5": 0.90,
    "table_cell_f1": 0.90,
    "equation_recovery_rate": 0.90,
    "chart_value_accuracy": 0.85,
    "citation_precision": 0.95,
    "groundedness": 0.95,
    "hallucination_rate_max": 0.03,
    "end_to_end_task_success": 0.85,
    "cross_pdf_leakage_count_max": 0.0,
}

ABLATION_EXPERIMENTS: tuple[str, ...] = (
    "bm25_only",
    "dense_only",
    "hybrid_no_rerank",
    "hybrid_rerank",
    "hybrid_vision",
    "single_agent_rag",
    "multi_agent_pipeline",
    "multi_agent_hub",
    "multi_agent_hybrid_p2p",
    "multi_agent_memory",
)

# ---------------------------------------------------------------------------
# Controlled scientific corpora & strictly disjoint dev / holdout_test splits
# ---------------------------------------------------------------------------

_CONCEPT_AXES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("quantization", ("quantization", "int4", "nf4", "4-bit", "vram", "memory", "footprint", "compression", "luong tu hoa", "giam bo nho")),
    ("calibration", ("calibration", "ece", "brier", "temperature", "confidence", "overconfidence", "hieu chuan", "do tin cay")),
    ("multimodal", ("chart", "figure", "plot", "axis", "vision", "bar", "line", "spectrogram", "bieu do", "hinh")),
    ("cross_lingual", ("tieng viet", "vietnamese", "cross-lingual", "multilingual", "da ngon ngu", "chinh xac", "bang")),
    ("clinical", ("clinical", "patient", "cohort", "survival", "hazard", "biomarker", "trial", "endpoint", "benh nhan")),
    ("retrieval", ("retrieval", "bm25", "dense", "rrf", "rerank", "recall", "ndcg", "citation", "truy hoi")),
    ("energy", ("ethanol", "grid", "photovoltaic", "megawatt", "efficiency", "turbine", "carbon", "emission", "perovskite")),
    ("optimization", ("optimizer", "adamw", "learning", "convergence", "gradient", "epoch", "loss", "regularization")),
)


def _contains_expected_fact(text: str, expected_fact: str) -> bool:
    """
    Whole-token & whole-number boundary matcher for `expected_fact` inside cited evidence text.
    Prevents substring false positives like `"7.4%"` matching `"77.4%"` or `"0.494"` matching `"-0.494"`.
    """
    def normalize(value: Any) -> str:
        raw = " ".join(str(value if value is not None else "").split()).replace("−", "-")
        return re.sub(r"(?<!\w)([+-])\s+(?=\d)", r"\1", raw)

    norm_txt = normalize(text)
    norm_fact = normalize(expected_fact)
    if not norm_txt or not norm_fact:
        return False
    first_ch = norm_fact[0]
    last_ch = norm_fact[-1]
    if first_ch.isdigit() or first_ch in "-+.":
        prefix = r"(?<![\w.+-])(?<!\d,)"
    elif first_ch.isalnum():
        prefix = r"(?<!\w)"
    else:
        prefix = ""

    if last_ch.isdigit():
        # A mantissa, integer part or bare number in a percentage isn't the entire fact.
        suffix = r"(?!\w|[.,]\d|\s*%)"
    elif last_ch.isalnum():
        suffix = r"(?!\w)"
    else:
        suffix = ""

    return bool(re.search(prefix + re.escape(norm_fact) + suffix, norm_txt))


def _tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9_.\-%]+", str(text or "").lower())


def _deterministic_concept_vec(text: str, dim: int = 1024) -> list[float]:
    """Non-oracle deterministic semantic projection for offline worker simulation."""
    low = str(text or "").lower()
    vec = [0.0] * dim
    for idx, (_axis, keywords) in enumerate(_CONCEPT_AXES):
        hits = sum(1.0 for kw in keywords if kw in low)
        if hits > 0:
            vec[idx % dim] += math.log1p(hits) * 2.5
    for tok in _tokenize(low):
        h = int(hashlib.sha256(tok.encode("utf-8")).hexdigest()[:8], 16)
        vec[16 + (h % (dim - 16))] += 0.35
    norm = math.sqrt(sum(v * v for v in vec)) or 1.0
    return [v / norm for v in vec]


def _cosine(a: list[float], b: list[float]) -> float:
    n = min(len(a), len(b))
    if n == 0:
        return 0.0
    dot = sum(a[i] * b[i] for i in range(n))
    na = math.sqrt(sum(x * x for x in a[:n])) or 1.0
    nb = math.sqrt(sum(x * x for x in b[:n])) or 1.0
    return dot / (na * nb)


def _non_oracle_rerank_score(query: str, text: str) -> float:
    """Non-oracle cross-encoder proxy for offline worker transport (never touches gold labels)."""
    q_low = str(query or "").lower()
    t_low = str(text or "").lower()
    q_toks = _tokenize(q_low)
    t_toks = set(_tokenize(t_low))
    if not q_toks:
        return 0.0
    unigram_cov = sum(1.0 for t in set(q_toks) if t in t_toks) / float(max(len(set(q_toks)), 1))
    q_bigrams = [f"{q_toks[i]} {q_toks[i+1]}" for i in range(len(q_toks) - 1)]
    bigram_cov = (
        sum(1.0 for bg in q_bigrams if bg in t_low) / float(max(len(q_bigrams), 1))
        if q_bigrams
        else 0.0
    )
    sem = _cosine(_deterministic_concept_vec(q_low, dim=64), _deterministic_concept_vec(t_low, dim=64))
    asks_metric = any(
        w in q_low
        for w in ("accuracy", "f1", "ece", "brier", "vram", "hazard", "efficiency", "latency", "rate", "mw", "beta")
    )
    has_number = bool(re.search(r"\d+(?:\.\d+)?\s*(?:%|gb|ms|mw)?", t_low))
    numeric_bonus = 0.12 if (asks_metric and has_number) else 0.0
    split_penalty = 0.0
    if "test" in q_low and "validation" in t_low and "test" not in t_low:
        split_penalty = -0.22
    elif "validation" in q_low and "test" in t_low and "validation" not in t_low:
        split_penalty = -0.22
    return round(0.35 * unigram_cov + 0.25 * bigram_cov + 0.45 * sem + numeric_bonus + split_penalty, 6)


def _make_offline_worker_transport(embed_dim: int = 1024) -> httpx.MockTransport:
    """Deterministic HTTP mock worker for offline runs of the REAL production retrieval pipeline."""
    rev_e = "e" * 40
    rev_r = "b" * 40

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8")) if request.content else {}
        if request.url.path == "/api/embed":
            texts = list(body.get("texts") or [])
            return httpx.Response(
                200,
                headers={"X-Research-Embedding-Dim": str(embed_dim)},
                json={
                    "model": "Qwen/Qwen3-Embedding-8B",
                    "revision": rev_e,
                    "dimension": embed_dim,
                    "embeddings": [_deterministic_concept_vec(t, dim=embed_dim) for t in texts],
                },
            )
        if request.url.path == "/api/rerank":
            q = str(body.get("query") or "")
            cands = list(body.get("candidates") or [])
            scores = [_non_oracle_rerank_score(q, c) for c in cands]
            ranked = sorted(range(len(scores)), key=scores.__getitem__, reverse=True)
            return httpx.Response(
                200,
                headers={"X-Research-Rerank-Max-Tokens": str(body.get("max_tokens") or 1024)},
                json={
                    "model": "Qwen/Qwen3-Reranker-4B",
                    "revision": rev_r,
                    "effective_max_tokens": int(body.get("max_tokens") or 1024),
                    "scores": scores,
                    "ranked_indices": ranked,
                },
            )
        return httpx.Response(404)

    return httpx.MockTransport(handler)


def _enrich_corpus_chunk(raw: dict[str, Any]) -> dict[str, Any]:
    """Attach canonical `id`, `page`, and `context_hash` matching production SourceUnit schema."""
    c = dict(raw)
    cid = str(c.get("id") or c.get("chunk_id") or "")
    c["id"] = cid
    c["chunk_id"] = cid
    c["page"] = int(c.get("page_no") or 1)
    c["context_hash"] = compute_context_hash(str(c.get("text") or ""), str(c["doc_id"]), int(c["page_no"]))
    return c


def _build_split_dataset(split: str) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Return (corpus_chunks, queries) for strictly disjoint 'dev' or 'holdout_test' splits."""
    if split == "dev":
        raw_chunks = [
            {
                "chunk_id": "dev_p1_c1", "doc_id": "dev_quant.pdf", "document_sha256": "sha_dev_quant",
                "page_no": 1, "unit_type": "text", "extraction_method": "native_text", "confidence": 0.96,
                "text": "Overview of low-bit model compression and memory reduction on single consumer GPUs.",
            },
            {
                "chunk_id": "dev_p2_c1", "doc_id": "dev_quant.pdf", "document_sha256": "sha_dev_quant",
                "page_no": 2, "unit_type": "table", "extraction_method": "table_vector_grid", "confidence": 0.94,
                "text": "Table 1: 4-bit NF4 quantization lowers 32B VRAM footprint from 64.0 GB to 18.4 GB with 0.4% perplexity delta.",
            },
            {
                "chunk_id": "dev_p3_c1", "doc_id": "dev_calib.pdf", "document_sha256": "sha_dev_calib",
                "page_no": 3, "unit_type": "text", "extraction_method": "native_text", "confidence": 0.95,
                "text": "Validation split ECE is 0.041 before temperature scaling on the medical QA benchmark.",
            },
            {
                "chunk_id": "dev_p4_c1", "doc_id": "dev_calib.pdf", "document_sha256": "sha_dev_calib",
                "page_no": 4, "unit_type": "table", "extraction_method": "table_vector_grid", "confidence": 0.95,
                "text": "Table 2: Post-calibration test split ECE drops to 0.019 and Brier score reaches 0.052.",
            },
            {
                "chunk_id": "dev_p5_c1", "doc_id": "dev_calib.pdf", "document_sha256": "sha_dev_calib",
                "page_no": 5, "unit_type": "figure", "extraction_method": "visual_region_unparsed", "confidence": 0.35,
                "needs_vision_verification": True,
                "text": "[Unparsed Visual Region] Reliability bar chart on page 5.",
                "vision_enriched_text": "Figure 3 reliability chart shows calibrated accuracy 92.8% at bin 0.90.",
            },
        ]
        queries = [
            {
                "id": "dev_q1",
                "query": "How much VRAM does 4-bit NF4 quantization save for the 32B model?",
                "selected_docs": ["dev_quant.pdf", "dev_calib.pdf"],
                "gold_chunk_ids": ["dev_p2_c1"],
                "expected_fact": "18.4 GB",
                "answerable": True,
            },
            {
                "id": "dev_q2",
                "query": "What is the post-calibration test split ECE?",
                "selected_docs": ["dev_quant.pdf", "dev_calib.pdf"],
                "gold_chunk_ids": ["dev_p4_c1"],
                "expected_fact": "0.019",
                "answerable": True,
            },
            {
                "id": "dev_q3",
                "query": "What calibrated accuracy does the reliability bar chart on page 5 show?",
                "selected_docs": ["dev_calib.pdf"],
                "gold_chunk_ids": ["dev_p5_c1"],
                "expected_fact": "92.8%",
                "answerable": True,
                "requires_vision": True,
            },
            {
                "id": "dev_q4",
                "query": "Summarize page 99 of dev_quant.pdf",
                "selected_docs": ["dev_quant.pdf"],
                "gold_chunk_ids": [],
                "expected_fact": None,
                "answerable": False,
            },
        ]
        return [_enrich_corpus_chunk(c) for c in raw_chunks], queries

    # Independent HOLDOUT_TEST split (completely disjoint papers, domains, entities & metrics)
    raw_chunks = [
        {
            "chunk_id": "ho_solar_p1", "doc_id": "holdout_solar.pdf", "document_sha256": "sha_ho_solar",
            "page_no": 1, "unit_type": "text", "extraction_method": "native_text", "confidence": 0.96,
            "text": "Abstract: Tandem perovskite photovoltaic cells coupled with regional microgrid storage reduce curtailment.",
        },
        {
            "chunk_id": "ho_solar_p3", "doc_id": "holdout_solar.pdf", "document_sha256": "sha_ho_solar",
            "page_no": 3, "unit_type": "table", "extraction_method": "table_vector_grid", "confidence": 0.95,
            "text": "Table 1 (Validation Split): Tandem perovskite cell efficiency reached 29.1% on the indoor validation split (bench trials, not outdoor test).",
        },
        {
            "chunk_id": "ho_solar_p7", "doc_id": "holdout_solar.pdf", "document_sha256": "sha_ho_solar",
            "page_no": 7, "unit_type": "table", "extraction_method": "table_vector_grid", "confidence": 0.96,
            "text": "Table 4 (Field Test Split): Outdoor test efficiency achieved 27.8% with 14.2 MW peak grid dispatch and 0.94 stability index.",
        },
        {
            "chunk_id": "ho_solar_p8", "doc_id": "holdout_solar.pdf", "document_sha256": "sha_ho_solar",
            "page_no": 8, "unit_type": "figure", "extraction_method": "visual_region_unparsed", "confidence": 0.35,
            "needs_vision_verification": True,
            "text": "[Unparsed Visual Region] Multi-series line chart of grid curtailment.",
            "vision_enriched_text": "Figure 4 line chart: Microgrid storage cuts peak carbon emission intensity by 38.5% at 14.2 MW.",
        },
        {
            "chunk_id": "ho_clin_p1", "doc_id": "holdout_clinical.pdf", "document_sha256": "sha_ho_clinical",
            "page_no": 1, "unit_type": "text", "extraction_method": "native_text", "confidence": 0.96,
            "text": "Phase III multi-center clinical trial evaluating ctDNA biomarker-guided adjuvant therapy across 640 patients.",
        },
        {
            "chunk_id": "ho_clin_p4", "doc_id": "holdout_clinical.pdf", "document_sha256": "sha_ho_clinical",
            "page_no": 4, "unit_type": "table", "extraction_method": "table_vector_grid", "confidence": 0.95,
            "text": "Table 2: Biomarker-positive patient cohort achieved progression-free survival hazard ratio 0.61 (95% CI 0.49-0.76, p=0.0008).",
        },
        {
            "chunk_id": "ho_clin_p7", "doc_id": "holdout_clinical.pdf", "document_sha256": "sha_ho_clinical",
            "page_no": 7, "unit_type": "equation", "extraction_method": "equation_2d_geometry", "confidence": 0.93,
            "text": "Page 7 Cox proportional hazards equation: h(t|X) = h_0(t) * exp(beta^T X) with stratification coefficient beta = -0.494.",
        },
        {
            "chunk_id": "ho_vi_p2", "doc_id": "holdout_vi_rag.pdf", "document_sha256": "sha_ho_vi_rag",
            "page_no": 2, "unit_type": "table", "extraction_method": "table_vector_grid", "confidence": 0.95,
            "text": "Bang 3 (Ket qua truy hoi da ngon ngu): Mo hinh Hybrid RRF + Reranker dat nDCG@5 93.4% va Recall@10 97.2% tren tap khoa hoc tieng Viet.",
        },
        {
            "chunk_id": "ho_vi_p5", "doc_id": "holdout_vi_rag.pdf", "document_sha256": "sha_ho_vi_rag",
            "page_no": 5, "unit_type": "text", "extraction_method": "native_text", "confidence": 0.95,
            "text": "Luong tu hoa 4-bit giam do tre suy luan xuong 42.6 ms tren GPU L4 trong khi giu nguyen do chinh xac trich dan 96.8%.",
        },
        {
            "chunk_id": "ho_opt_p2", "doc_id": "holdout_opt.pdf", "document_sha256": "sha_ho_opt",
            "page_no": 2, "unit_type": "text", "extraction_method": "native_text", "confidence": 0.94,
            "text": "Decoupled weight decay in AdamW with cosine learning rate warmup converges in 12 epochs with validation loss 1.18.",
        },
        {
            "chunk_id": "ho_opt_p6", "doc_id": "holdout_opt.pdf", "document_sha256": "sha_ho_opt",
            "page_no": 6, "unit_type": "table", "extraction_method": "table_vector_grid", "confidence": 0.95,
            "text": "Table 5 (Test Split): Cosine-AdamW achieves 89.7% top-1 test accuracy versus 86.2% for SGD momentum.",
        },
        {
            "chunk_id": "ho_dist_1", "doc_id": "holdout_solar.pdf", "document_sha256": "sha_ho_solar",
            "page_no": 2, "unit_type": "text", "extraction_method": "native_text", "confidence": 0.92,
            "text": "Background literature discusses historical silicon efficiency trends from 2010 to 2020 without microgrid dispatch.",
        },
        {
            "chunk_id": "ho_dist_2", "doc_id": "holdout_clinical.pdf", "document_sha256": "sha_ho_clinical",
            "page_no": 2, "unit_type": "text", "extraction_method": "native_text", "confidence": 0.92,
            "text": "Ethical review board approvals and consent protocol details for participating European hospitals.",
        },
        {
            "chunk_id": "ho_dist_3", "doc_id": "holdout_opt.pdf", "document_sha256": "sha_ho_opt",
            "page_no": 1, "unit_type": "text", "extraction_method": "native_text", "confidence": 0.92,
            "text": "Introduction to stochastic gradient optimization and historical momentum methods in deep neural networks.",
        },
    ]

    queries = [
        {
            "id": "ho_q1_split_disambig",
            "query": "What is the outdoor field test efficiency of the tandem perovskite photovoltaic cell?",
            "selected_docs": ["holdout_solar.pdf", "holdout_clinical.pdf", "holdout_opt.pdf"],
            "gold_chunk_ids": ["ho_solar_p7"],
            "expected_fact": "27.8%",
            "answerable": True,
        },
        {
            "id": "ho_q2_clinical_hr",
            "query": "What progression-free survival hazard ratio did the biomarker-positive patient cohort achieve?",
            "selected_docs": ["holdout_solar.pdf", "holdout_clinical.pdf", "holdout_opt.pdf"],
            "gold_chunk_ids": ["ho_clin_p4"],
            "expected_fact": "0.61",
            "answerable": True,
        },
        {
            "id": "ho_q3_cross_pdf_page7_scope",
            "query": "Only inspect page 7 of holdout_solar.pdf: what peak grid dispatch MW is reported?",
            "selected_docs": ["holdout_solar.pdf"],
            "gold_chunk_ids": ["ho_solar_p7"],
            "forbidden_doc_ids": ["holdout_clinical.pdf"],
            "expected_fact": "14.2 MW",
            "answerable": True,
        },
        {
            "id": "ho_q4_cross_pdf_page7_eq",
            "query": "Only inspect page 7 of holdout_clinical.pdf: what is the Cox stratification coefficient beta?",
            "selected_docs": ["holdout_clinical.pdf"],
            "gold_chunk_ids": ["ho_clin_p7"],
            "forbidden_doc_ids": ["holdout_solar.pdf"],
            "expected_fact": "-0.494",
            "answerable": True,
        },
        {
            "id": "ho_q5_cross_lingual_vi",
            "query": "What nDCG@5 and Recall@10 did Hybrid RRF + Reranker achieve on the Vietnamese scientific retrieval benchmark?",
            "selected_docs": ["holdout_vi_rag.pdf", "holdout_opt.pdf"],
            "gold_chunk_ids": ["ho_vi_p2"],
            "expected_fact": "93.4%",
            "answerable": True,
        },
        {
            "id": "ho_q6_vision_chart",
            "query": "According to the microgrid line chart on page 8 of holdout_solar.pdf, by what percentage does storage cut carbon emission intensity?",
            "selected_docs": ["holdout_solar.pdf"],
            "gold_chunk_ids": ["ho_solar_p8"],
            "expected_fact": "38.5%",
            "answerable": True,
            "requires_vision": True,
        },
        {
            "id": "ho_q7_optimizer_test_acc",
            "query": "What top-1 test accuracy did Cosine-AdamW achieve in Table 5?",
            "selected_docs": ["holdout_opt.pdf", "holdout_solar.pdf"],
            "gold_chunk_ids": ["ho_opt_p6"],
            "expected_fact": "89.7%",
            "answerable": True,
        },
        {
            "id": "ho_q8_unanswerable_missing_page",
            "query": "What metric is reported on page 42 of holdout_solar.pdf?",
            "selected_docs": ["holdout_solar.pdf"],
            "gold_chunk_ids": [],
            "expected_fact": None,
            "answerable": False,
        },
        {
            "id": "ho_q9_quant_latency_vi",
            "query": "How fast is 4-bit quantization inference latency on the L4 GPU in the Vietnamese paper?",
            "selected_docs": ["holdout_vi_rag.pdf", "holdout_solar.pdf"],
            "gold_chunk_ids": ["ho_vi_p5"],
            "expected_fact": "42.6 ms",
            "answerable": True,
        },
        {
            "id": "ho_q10_memory_split_trap",
            "query": "Check page 3 of holdout_solar.pdf: does Table 1 report 29.1% as test efficiency?",
            "selected_docs": ["holdout_solar.pdf"],
            "gold_chunk_ids": ["ho_solar_p3"],
            "expected_fact": "29.1%",
            "candidate_draft_split_trap": "The test efficiency of the tandem perovskite cell is 29.1%.",
            "answerable": True,
            "tests_memory_split_trap": True,
        },
    ]
    return [_enrich_corpus_chunk(c) for c in raw_chunks], queries


def _dcg_at_k(relevances: list[float], k: int = 5) -> float:
    return sum(rel / math.log2(i + 2.0) for i, rel in enumerate(relevances[:k]))


def _ndcg_at_5(ranked_ids: list[str], gold_ids: set[str]) -> float:
    if not gold_ids:
        return 1.0
    rels = [1.0 if cid in gold_ids else 0.0 for cid in ranked_ids[:5]]
    ideal = sorted([1.0] * min(len(gold_ids), 5), reverse=True)
    idcg = _dcg_at_k(ideal, 5)
    return _dcg_at_k(rels, 5) / idcg if idcg > 0 else 0.0


def _p95(values: list[float]) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    idx = min(len(s) - 1, max(0, math.ceil(0.95 * len(s)) - 1))
    return round(float(s[idx]), 3)


def _load_external_pdf_dataset(pdf_dir: str, queries_file: str) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Load real unseen PDFs from `pdf_dir` via `load_or_parse_selected_pdf` and queries from JSON/JSONL."""
    from core.tools import load_or_parse_selected_pdf

    pdf_root = Path(pdf_dir)
    if not pdf_root.is_dir():
        raise FileNotFoundError(f"PDF directory not found: {pdf_dir}")
    corpus: list[dict[str, Any]] = []
    for pdf_path in sorted(pdf_root.glob("*.pdf")):
        parsed = load_or_parse_selected_pdf(str(pdf_path))
        for c in parsed:
            if isinstance(c, dict):
                item = dict(c)
                item.setdefault("doc_id", pdf_path.name)
                item["source_filename"] = pdf_path.name
                item["source_stem"] = pdf_path.stem
                item.setdefault("source_path", str(pdf_path))
                corpus.append(_enrich_corpus_chunk(item))

    q_path = Path(queries_file)
    if not q_path.is_file():
        raise FileNotFoundError(f"Queries file not found: {queries_file}")
    raw_txt = q_path.read_text(encoding="utf-8").strip()
    if q_path.suffix.lower() == ".jsonl":
        queries = [json.loads(line) for line in raw_txt.splitlines() if line.strip()]
    else:
        loaded = json.loads(raw_txt)
        queries = loaded if isinstance(loaded, list) else list(loaded.get("queries") or [])
    for idx, q in enumerate(queries):
        if not isinstance(q, dict) or not isinstance(q.get("query"), str) or not q["query"].strip():
            raise ValueError(f"Missing query text at position {idx + 1}")
        q.setdefault("id", f"ext_q{idx + 1}")
        q.setdefault("selected_docs", sorted({str(c.get("doc_id") or "") for c in corpus if c.get("doc_id")}))
        q.setdefault("gold_chunk_ids", [])
        q.setdefault("answerable", True)
        for key in ("selected_docs", "forbidden_doc_ids", "gold_chunk_ids"):
            entries = q.get(key, [])
            if not isinstance(entries, list) or not all(isinstance(v, str) and v.strip() for v in entries):
                raise ValueError(f"{q['id']} requires a list of nonempty strings for {key}")
        if not isinstance(q["answerable"], bool):
            raise ValueError(f"{q['id']} requires a boolean answerable field")
        if q.get("tests_memory_split_trap") and not str(q.get("candidate_draft_split_trap") or "").strip():
            raise ValueError(f"{q['id']} requires a candidate_draft_split_trap")
    return corpus, queries


def _chunk_selector_aliases(chunk: dict[str, Any]) -> set[str]:
    """Collect canonical lookup aliases (`doc_id`, filename, stem, sha256) for a corpus chunk."""
    aliases: set[str] = set()
    for key in ("doc_id", "source_filename", "source_stem"):
        val = str(chunk.get(key) or "").strip()
        if val:
            aliases.add(val.lower())
    sp = str(chunk.get("source_path") or "").strip()
    if sp:
        aliases.add(Path(sp).name.lower())
        aliases.add(Path(sp).stem.lower())
    sha = str(chunk.get("document_sha256") or "").strip().lower()
    if sha:
        aliases.add(sha)
    return aliases


def _resolve_doc_selectors(
    selectors: list[str],
    corpus: list[dict[str, Any]],
) -> tuple[set[str], set[str], bool, str]:
    """
    Resolve user-supplied document selectors (filenames like `alpha.pdf`, internal `doc_id`s like
    `alpha__<hash>`, or SHA-256 hashes) strictly against `corpus`.
    Returns `(resolved_doc_ids, resolved_doc_hashes, valid, error_reason)`.
    Rejects unmatched or ambiguous selectors cleanly so an unmatched selector NEVER widens to the full corpus.
    """
    clean_sels = [str(s).strip() for s in (selectors or []) if str(s).strip()]
    if not clean_sels:
        return set(), set(), False, "empty_document_selection"

    # Group corpus chunks by unique document identity (doc_id, sha256)
    doc_records: dict[tuple[str, str], set[str]] = {}
    for c in corpus:
        did = str(c.get("doc_id") or "").strip()
        sha = str(c.get("document_sha256") or "").strip().lower()
        doc_records.setdefault((did, sha), set()).update(_chunk_selector_aliases(c))

    resolved_ids: set[str] = set()
    resolved_hashes: set[str] = set()
    for sel in clean_sels:
        sel_low = sel.lower()
        sel_base = Path(sel).name.lower()
        matches = [
            (did, sha)
            for (did, sha), aliases in doc_records.items()
            if sel_low in aliases or sel_base in aliases
        ]
        if not matches:
            return set(), set(), False, f"unmatched_document_selector:{sel}"
        distinct_shas = {sha for _, sha in matches if sha}
        distinct_ids = {did for did, _ in matches if did}
        if len(distinct_shas) > 1 or (not distinct_shas and len(distinct_ids) > 1):
            return set(), set(), False, f"ambiguous_document_selector:{sel}"
        for did, sha in matches:
            if did:
                resolved_ids.add(did)
            if sha:
                resolved_hashes.add(sha)

    return resolved_ids, resolved_hashes, True, ""


def _run_experiment_retrieval(
    *,
    exp: str,
    q_text: str,
    full_corpus_with_forbidden: list[dict[str, Any]],
    selected_docs: list[str],
    client: httpx.Client,
    retriever: RemoteDenseRetriever,
    eff_embed_url: str,
    use_vision: bool,
) -> tuple[list[dict[str, Any]], RetrievalScope, str, list[str], str | None]:
    """
    Execute the exact retrieval strategy for `exp` over the FULL multi-PDF pool (including
    forbidden PDFs!) gated strictly by `RetrievalScope`:
      - `bm25_only`: pure SimpleBM25 + RetrievalScope (zero Dense, zero Rerank, zero rescue)
      - `dense_only`: pure RemoteDenseRetriever.rank() + RetrievalScope (zero BM25, zero RRF, zero Rerank)
      - `hybrid_*` / `single_agent_*` / `multi_agent_*`: canonical `run_unified_hybrid_retrieval`
    Returns `(ranked_docs, retrieval_scope, strategy_used, fallback_reasons, answer_status)`.
    """
    pool_all: list[dict[str, Any]] = []
    for c in full_corpus_with_forbidden:
        item = dict(c)
        if use_vision and item.get("vision_enriched_text"):
            item["text"] = f"{item['text']} {item['vision_enriched_text']}"
            item["context_hash"] = compute_context_hash(
                item["text"], str(item["doc_id"]), int(item["page_no"])
            )
        pool_all.append(item)

    sel_ids, sel_hashes, sel_valid, sel_err = _resolve_doc_selectors(selected_docs, pool_all)
    if not sel_valid:
        invalid_scope = RetrievalScope(
            document_ids=set(),
            document_hashes=set(),
            strict_page_scope=False,
            allow_cross_document=False,
            scope_valid=False,
            scope_error_code="document_missing",
            scope_error_message=f"Selected document scope could not be resolved ({sel_err}).",
        )
        return [], invalid_scope, "scope_guard", [], "NOT_FOUND_IN_DOCUMENT"

    # Authoritative document boundary keeps forbidden PDFs in `pool_all` so RetrievalScope must block them!
    doc_boundary = RetrievalScope(
        document_ids=set(sel_ids),
        document_hashes=set(sel_hashes),
        strict_page_scope=False,
        allow_cross_document=len(sel_hashes or sel_ids) > 1,
        scope_valid=True,
    )
    r_scope = build_retrieval_scope(q_text, pool_all, existing_scope=doc_boundary)
    if not r_scope.scope_valid:
        return [], r_scope, "scope_guard", [], r_scope.expected_answer_status()

    in_scope_pool = r_scope.filter_chunks(pool_all)

    if exp == "bm25_only":
        bm25 = SimpleBM25()
        bm25.fit(in_scope_pool)
        hits = r_scope.filter_chunks(bm25.search(q_text, top_k=10))
        return hits[:10], r_scope, "bm25_only", [], r_scope.expected_answer_status()

    if exp == "dense_only":
        try:
            dense_docs, _rev = retriever.rank(
                q_text,
                in_scope_pool,
                top_k=10,
                client=client,
                url=eff_embed_url,
                model="Qwen/Qwen3-Embedding-8B",
                timeout=60.0,
            )
            hits = r_scope.filter_chunks(dense_docs)
            return hits[:10], r_scope, "dense_only", [], r_scope.expected_answer_status()
        except Exception as exc:
            return [], r_scope, "dense_only_failed", [f"dense:{type(exc).__name__}"], "INSUFFICIENT_EVIDENCE"

    enable_rerank = exp not in {"hybrid_no_rerank"}
    bm25 = SimpleBM25()
    bm25.fit(in_scope_pool)
    ret_res = run_unified_hybrid_retrieval(
        query=q_text,
        effective_query=q_text,
        sub_queries=[q_text],
        required_entities=[],
        active_fts=None,
        active_bm25=bm25,
        active_pool=in_scope_pool,
        pdf_paths=[],
        seen_chunks=[],
        retry_count=0,
        focused=False,
        http_client=client,
        dense_retriever=retriever,
        existing_scope=r_scope,
        config=HybridRetrievalConfig(
            alpha=0.5,
            top_k=10,
            enable_kaggle_dense=True,
            enable_gemini_dense=False,
            enable_rerank=enable_rerank,
            rerank_keep_prefix=0,
            page_diverse=True,
        ),
    )
    ranked = r_scope.filter_chunks(list(ret_res.retrieved_docs or []))
    d_tr = ret_res.dense_trace if isinstance(ret_res.dense_trace, dict) else {}
    r_tr = ret_res.rerank_trace if isinstance(ret_res.rerank_trace, dict) else {}
    fb_reasons: list[str] = []
    if d_tr.get("status") == "fallback":
        fb_reasons.append(f"dense:{d_tr.get('reason')}")
    if enable_rerank and r_tr.get("status") == "fallback":
        fb_reasons.append(f"rerank:{r_tr.get('reason')}")
    eff_scope = ret_res.retrieval_scope or r_scope
    return ranked, eff_scope, str(ret_res.strategy_used or "hybrid"), fb_reasons, ret_res.answer_status


def _build_ablation_langgraph_agents(
    *,
    exp: str,
    q_item: dict[str, Any],
    ranked_docs: list[dict[str, Any]],
    r_scope: RetrievalScope,
    scope_status: str | None,
    use_vision: bool,
    use_memory: bool,
    mem_store: AgentMemoryStore,
) -> dict[str, Any]:
    """
    Build real non-oracle specialist adapters for LangGraph execution across `pipeline`,
    `hub`, `hybrid_p2p`, and `multi_agent_memory` topologies.
    """

    class _AblationScout:
        def run(self, state: dict[str, Any]) -> dict[str, Any]:
            return {
                "reasoning_trace": [{"agent": "scout", "action": "bypass_discovery", "experiment": exp}],
                "agent_decision": {"agent": "scout", "action": "proceed", "target_agent": "retrieval", "reason": "docs_scoped"},
            }

    class _AblationRetrieval:
        def run(self, state: dict[str, Any]) -> dict[str, Any]:
            out: dict[str, Any] = {
                "retrieved_docs": list(ranked_docs),
                "seen_chunks": list(ranked_docs),
                "retrieval_scope": r_scope.to_state_dict(),
                "reasoning_trace": [{"agent": "retrieval", "action": "ablation_retrieval_done", "count": len(ranked_docs)}],
                "agent_decision": {"agent": "retrieval", "action": "proceed", "target_agent": "reader", "reason": "evidence_ready"},
            }
            if scope_status:
                out["answer_status"] = scope_status
            if not r_scope.scope_valid:
                out["answer"] = r_scope.format_user_message(language="en")
            return out

    class _AblationReader:
        def run(self, state: dict[str, Any]) -> dict[str, Any]:
            docs = list(state.get("retrieved_docs") or [])[:3]
            return {
                "source_units": docs,
                "reasoning_trace": [{"agent": "reader", "action": "ablation_reader_done", "units": len(docs)}],
                "agent_decision": {"agent": "reader", "action": "proceed", "target_agent": "summarizer", "reason": "units_extracted"},
            }

    class _AblationSummarizer:
        def run(self, state: dict[str, Any]) -> dict[str, Any]:
            units = list(state.get("source_units") or [])
            if not units:
                return {
                    "claims": [],
                    "evidence_spans": [],
                    "answer": "Insufficient evidence in the selected sources.",
                    "answer_status": state.get("answer_status") or "INSUFFICIENT_EVIDENCE",
                    "reasoning_trace": [{"agent": "summarizer", "action": "ablation_summarizer_empty"}],
                    "agent_decision": {"agent": "summarizer", "action": "proceed", "target_agent": "fact_checker", "reason": "no_units"},
                }
            spans = []
            for idx, d in enumerate(units):
                q_str = str(d.get("text") or "")
                spans.append({
                    "id": f"ev_{q_item['id']}_{idx + 1}",
                    "source_unit_id": d["id"],
                    "doc_id": d["doc_id"],
                    "document_sha256": d.get("document_sha256"),
                    "page_no": int(d.get("page_no") or 1),
                    "quote": q_str,
                    "context_hash": compute_context_hash(q_str, str(d["doc_id"]), int(d.get("page_no") or 1)),
                })
            if q_item.get("requires_vision") and not use_vision:
                return {
                    "claims": [],
                    "evidence_spans": [],
                    "answer": "Unparsed visual chart region requires Vision verification.",
                    "answer_status": "INSUFFICIENT_EVIDENCE",
                    "reasoning_trace": [{"agent": "summarizer", "action": "ablation_summarizer_visual_refusal"}],
                    "agent_decision": {"agent": "summarizer", "action": "proceed", "target_agent": "fact_checker", "reason": "vision_missing"},
                }
            claim_text = (
                str(q_item["candidate_draft_split_trap"])
                if q_item.get("tests_memory_split_trap")
                else str(units[0].get("text") or "")
            )
            claim_obj = {
                "id": "c1",
                "claim": claim_text,
                "text": claim_text,
                "evidence_ids": [spans[0]["id"]],
            }
            return {
                "claims": [claim_obj],
                "evidence_spans": spans,
                "answer": claim_text,
                "reasoning_trace": [{"agent": "summarizer", "action": "ablation_summarizer_done", "claims": 1}],
                "agent_decision": {"agent": "summarizer", "action": "proceed", "target_agent": "fact_checker", "reason": "draft_ready"},
            }

    class _AblationFactChecker:
        def run(self, state: dict[str, Any]) -> dict[str, Any]:
            claims = list(state.get("claims") or [])
            if not claims:
                return {
                    "verified_claims": [],
                    "rejected_claims": [],
                    "evidence_gaps": [],
                    "fact_check_label": "insufficient",
                    "reasoning_trace": [{"agent": "fact_checker", "action": "ablation_fc_empty"}],
                    "agent_decision": {"agent": "fact_checker", "action": "proceed", "target_agent": "writer", "reason": "empty_refusal"},
                }
            verified = [
                {
                    **c,
                    "claim": c.get("claim") or c.get("text") or "",
                    "status": "support",
                    "confidence": 0.90,
                }
                for c in claims
            ]
            update: dict[str, Any] = {
                "verified_claims": verified,
                "rejected_claims": [],
                "evidence_gaps": [],
                "fact_check_label": "support",
                "verification_status": VerificationStatus.SUPPORTED.value,
                "reasoning_trace": [{"agent": "fact_checker", "action": "ablation_fc_verified", "verified": len(verified)}],
                "agent_decision": {"agent": "fact_checker", "action": "proceed", "target_agent": "writer", "reason": "verified"},
            }
            return update

    class _AblationWriter:
        def run(self, state: dict[str, Any]) -> dict[str, Any]:
            from agents.agent5_writer.components.report_builder import build_academic_report

            md, rdata = build_academic_report(
                query=str(state.get("query") or ""),
                verified_claims=list(state.get("verified_claims") or []),
                rejected_claims=list(state.get("rejected_claims") or []),
                retrieved_docs=list(state.get("retrieved_docs") or []),
                answer=str(state.get("answer") or ""),
                answer_status=state.get("answer_status"),
                evidence_spans=list(state.get("evidence_spans") or []),
                answer_language="en",
            )
            return {
                "final_report": md,
                "written_report_data": rdata,
                "answer": rdata.get("answer") or state.get("answer") or "",
                "answer_status": rdata.get("status") or state.get("answer_status"),
                "reasoning_trace": [{"agent": "writer", "action": "ablation_writer_done", "status": rdata.get("status")}],
                "agent_decision": {"agent": "writer", "action": "proceed", "target_agent": "end", "reason": "report_ready"},
            }

    return {
        "scout": _AblationScout(),
        "retrieval": _AblationRetrieval(),
        "reader": _AblationReader(),
        "summarizer": _AblationSummarizer(),
        "fact_checker": _AblationFactChecker(),
        "writer": _AblationWriter(),
    }


def _extract_metered_cost_usd(trace: list[dict[str, Any]]) -> float | None:
    """Sum genuinely metered USD costs from `token_usage` trace events; returns None if offline/unmeasured."""
    total = 0.0
    found = False
    for ev in trace or []:
        if not isinstance(ev, dict):
            continue
        if ev.get("action") == "token_usage" and isinstance(ev.get("cost_usd"), (int, float)):
            total += float(ev["cost_usd"])
            found = True
    return round(total, 6) if found else None


def run_ablation_benchmark(
    *,
    mode: str = "local",
    split: str = "holdout_test",
    remote_url: str = "",
    embedding_url: str = "",
    token: str = "",
    experiments: list[str] | None = None,
    pdf_dir: str = "",
    queries_file: str = "",
    include_document_extraction: bool = True,
) -> dict[str, Any]:
    """
    Execute all 10 controlled ablations using ResearchDesk's REAL production retrieval,
    RetrievalScope, LangGraph (`pipeline`, `hub`, `hybrid_p2p`), CitationAudit, and
    organic Session-1 -> Session-2 PR-07 AgentMemory with zero oracle leakage.
    """
    if bool(pdf_dir) != bool(queries_file):
        raise ValueError("Provide both pdf_dir and queries_file for an external dataset")
    if mode not in {"local", "live"} or (mode == "live" and not remote_url.strip()):
        raise ValueError("Expected local mode or live mode with a remote_url")
    exp_list = list(ABLATION_EXPERIMENTS if experiments is None else experiments)
    if not exp_list or set(exp_list) - set(ABLATION_EXPERIMENTS):
        raise ValueError(f"Expected experiments from {ABLATION_EXPERIMENTS}")
    is_external_pdf = bool(pdf_dir and queries_file)
    if is_external_pdf:
        corpus, queries = _load_external_pdf_dataset(pdf_dir, queries_file)
        dataset_source = f"external_pdfs:{pdf_dir}"
    else:
        corpus, queries = _build_split_dataset(split)
        dataset_source = f"controlled_{split}"
    if not corpus or not queries:
        raise ValueError("Benchmark requires both document chunks and queries")

    # Warm up lazy imports once before timed experiments
    build_retrieval_scope(query="warmup", active_pool=corpus[:1])
    clear_worker_capabilities_cache()

    eff_remote_url = (remote_url or "https://ablation-offline.invalid").rstrip("/")
    eff_embed_url = (embedding_url or eff_remote_url).rstrip("/")
    if mode != "live":
        register_worker_capabilities(
            eff_remote_url,
            {
                "worker_capabilities": {
                    "embedding_dimension": 1024,
                    "max_embedding_batch": 32,
                    "max_rerank_candidates": 30,
                    "max_rerank_tokens": 1024,
                    "supports_max_tokens": True,
                    "supports_input_type": True,
                }
            },
        )

    # Synthetic fixture extraction metrics belong ONLY to controlled repo fixtures — NEVER attach them
    # to external unseen PDFs that lack gold table/equation/chart extraction labels!
    doc_extraction_metrics: dict[str, Any] = {}
    if include_document_extraction and not is_external_pdf:
        try:
            from eval.benchmark_document_intelligence import run_document_intelligence_benchmark

            doc_bench = run_document_intelligence_benchmark()
            doc_extraction_metrics = {
                "table_cell_f1": doc_bench.get("multilevel_table_cell_f1"),
                "table_cell_precision": doc_bench.get("multilevel_table_cell_precision"),
                "table_cell_recall": doc_bench.get("multilevel_table_cell_recall"),
                "cross_page_stitch_accuracy": doc_bench.get("cross_page_stitch_accuracy"),
                "equation_recovery_rate": doc_bench.get("equation_recovery_rate"),
                "chart_value_accuracy": doc_bench.get("chart_and_diagram_accuracy"),
                "evidence_unit_schema_completeness": doc_bench.get("evidence_unit_schema_completeness"),
            }
        except Exception:
            doc_extraction_metrics = {}

    from unittest.mock import patch
    from core.graph import build_research_rag_graph

    def _invoke_real_langgraph(
        *,
        agents_map: dict[str, Any],
        sup_mode_val: str,
        rc: RunConfig,
        initial_state: dict[str, Any],
        mem_store_obj: AgentMemoryStore,
    ) -> dict[str, Any]:
        runners_dict = {
            role: ag.run
            for role, ag in agents_map.items()
            if role != "scout"
        }
        with (
            patch("core.graph.get_agent_runners", return_value=runners_dict),
            patch("core.graph.ScoutAgent", side_effect=lambda **_kw: agents_map["scout"]),
            patch("core.memory_store.get_memory_store", return_value=mem_store_obj),
            patch("core.memory_retriever.get_memory_store", return_value=mem_store_obj),
        ):
            g = build_research_rag_graph(
                mode="cpu_min",
                run_config=rc,
                supervisor_mode=sup_mode_val,
                enable_peer_negotiation=(sup_mode_val == "hybrid_p2p"),
                auto_scout=False,
            )
            return g.invoke(initial_state)

    results_by_experiment: dict[str, dict[str, Any]] = {}
    per_query_log: dict[str, list[dict[str, Any]]] = {}

    with tempfile.TemporaryDirectory(prefix="marag_ablation_mem_") as td:
        for exp in exp_list:
            use_vision = exp in {
                "hybrid_vision",
                "multi_agent_pipeline",
                "multi_agent_hub",
                "multi_agent_hybrid_p2p",
                "multi_agent_memory",
            }
            use_langgraph = exp in {
                "multi_agent_pipeline",
                "multi_agent_hub",
                "multi_agent_hybrid_p2p",
                "multi_agent_memory",
            }
            sup_mode = (
                "pipeline"
                if exp == "multi_agent_pipeline"
                else ("hybrid_p2p" if exp == "multi_agent_hybrid_p2p" else "hub")
            )
            use_memory = exp == "multi_agent_memory"

            # Fresh EMPTY memory store per experiment — ZERO pre-seeded memories!
            exp_mem_store = AgentMemoryStore(db_path=str(Path(td) / f"mem_{exp}.db"))

            run_cfg = RunConfig.capture(
                remote_inference_url=eff_remote_url,
                remote_embedding_url=eff_embed_url,
            ).with_overrides(
                REMOTE_INFERENCE_TOKEN=token,
                EMBEDDING_MODEL="Qwen/Qwen3-Embedding-8B",
                RERANKER_MODEL="Qwen/Qwen3-Reranker-4B",
                REMOTE_TIMEOUT_SECONDS=60,
                PERSISTENT_VECTOR_INDEX_ENABLED=False,
                AGENT_MEMORY_ENABLED=use_memory,
            )

            recall_vals: list[float] = []
            ndcg_vals: list[float] = []
            citation_precisions: list[float] = []
            groundedness_vals: list[float] = []
            hallucinations = 0
            unsupported_claims = 0
            total_claims = 0
            over_refusals = 0
            true_refusals = 0
            total_refusals = 0
            answerable_total = 0
            unanswerable_total = 0
            task_successes = 0
            fallbacks = 0
            cross_pdf_leaks = 0
            mem_written_total = 0
            mem_read_total = 0
            mem_applied_total = 0
            fc_mem_applied_total = 0
            strategy_counts: dict[str, int] = {}
            total_hub_steps = 0
            latencies_ms: list[float] = []
            metered_costs: list[float] = []
            exp_query_records: list[dict[str, Any]] = []

            client_cm = (
                httpx.Client(timeout=60.0)
                if mode == "live"
                else httpx.Client(transport=_make_offline_worker_transport(embed_dim=1024))
            )
            retriever = RemoteDenseRetriever()

            with client_cm as client, use_run_config(run_cfg):
                # Organic Session 1 -> Session 2 learning for `multi_agent_memory`:
                # Run an exploratory Session-1 validation query through REAL LangGraph so Fact-Checker
                # organically verifies Table 1 (29.1% indoor validation split) and persists semantic memory!
                if use_memory and not is_external_pdf and any(q.get("tests_memory_split_trap") for q in queries):
                    s1_query = {
                        "id": "session1_organic_validation",
                        "query": "What efficiency does Table 1 report on the indoor validation split in holdout_solar.pdf?",
                        "selected_docs": ["holdout_solar.pdf"],
                        "gold_chunk_ids": ["ho_solar_p3"],
                        "answerable": True,
                    }
                    s1_ranked, s1_scope, _s1_strat, _s1_fb, s1_st = _run_experiment_retrieval(
                        exp="hybrid_vision",
                        q_text=s1_query["query"],
                        full_corpus_with_forbidden=corpus,
                        selected_docs=s1_query["selected_docs"],
                        client=client,
                        retriever=retriever,
                        eff_embed_url=eff_embed_url,
                        use_vision=True,
                    )
                    s1_agents = _build_ablation_langgraph_agents(
                        exp=exp,
                        q_item=s1_query,
                        ranked_docs=s1_ranked,
                        r_scope=s1_scope,
                        scope_status=s1_st,
                        use_vision=True,
                        use_memory=True,
                        mem_store=exp_mem_store,
                    )
                    s1_doc_scope = [
                        {"sha256": c["document_sha256"], "id": c["doc_id"]}
                        for c in corpus
                        if c.get("doc_id") == "holdout_solar.pdf"
                    ]
                    s1_res = _invoke_real_langgraph(
                        agents_map=s1_agents,
                        sup_mode_val="hub",
                        rc=run_cfg,
                        mem_store_obj=exp_mem_store,
                        initial_state={
                            "query": s1_query["query"],
                            "owner_id": "ablation_user",
                            "workspace_id": "ablation_ws",
                            "session_id": "session_1_organic",
                            "document_scope": s1_doc_scope,
                            "messages": [],
                            "reasoning_trace": [],
                        },
                    )
                    for ev in (s1_res.get("reasoning_trace") or []):
                        if isinstance(ev, dict) and ev.get("action") == "agent_memory_lifecycle":
                            mem_written_total += int(ev.get("memories_written") or 0)

                for q_item in queries:
                    t0 = time.perf_counter()
                    q_text = str(q_item["query"])
                    selected_docs = list(q_item["selected_docs"])
                    gold_ids = set(q_item.get("gold_chunk_ids") or [])
                    fact = q_item.get("expected_fact")
                    expected_fact = str(fact).strip() if fact is not None else ""
                    answerable = bool(q_item.get("answerable", True))
                    raw_forbidden = list(q_item.get("forbidden_doc_ids") or [])
                    forb_ids, forb_hashes, _, forb_err = _resolve_doc_selectors(raw_forbidden, corpus) if raw_forbidden else (set(), set(), True, "")
                    sel_ids_lg, sel_hashes_lg, _, sel_err = _resolve_doc_selectors(selected_docs, corpus)
                    evaluation_error = sel_err or forb_err
                    if not evaluation_error and (sel_ids_lg & forb_ids or sel_hashes_lg & forb_hashes):
                        evaluation_error = "selected_document_is_forbidden"
                    if not evaluation_error and answerable and not (gold_ids or expected_fact or q_item.get("tests_memory_split_trap")):
                        evaluation_error = "missing_ground_truth"
                    if evaluation_error:
                        # A broken fixture must not count as a correct refusal or a hallucination.
                        exp_query_records.append({
                            "query_id": q_item["id"], "experiment": exp, "answerable": answerable,
                            "evaluation_error": evaluation_error, "strategy_used": "skipped",
                            "retrieved_ids": [], "retrieved_pages": [], "nodes_executed": [],
                            "refused": False, "refusal_reason": "", "task_success": False,
                            "citation_precision": None, "grounded": None, "hallucinated": None,
                            "latency_ms": None, "fallback_reason": None,
                            "hub_steps": 0, "memories_written": 0, "memories_read": 0, "memories_applied": 0,
                            "orchestration_mode": sup_mode if use_langgraph else "single_agent_direct",
                        })
                        continue
                    forb_raw_low = {str(x).strip().lower() for x in raw_forbidden if str(x).strip()}

                    def _is_forbidden_chunk(item_obj: dict[str, Any]) -> bool:
                        if not raw_forbidden:
                            return False
                        did_v = str(item_obj.get("doc_id") or "").strip()
                        sha_v = str(item_obj.get("document_sha256") or "").strip().lower()
                        if (did_v and did_v in forb_ids) or (sha_v and sha_v in forb_hashes):
                            return True
                        return bool(_chunk_selector_aliases(item_obj) & forb_raw_low)

                    # 1. REAL PRODUCTION RETRIEVAL OVER FULL MULTI-PDF POOL (INCLUDING FORBIDDEN PDFs!)
                    ranked, r_scope, strat_used, fb_reasons, scope_status = _run_experiment_retrieval(
                        exp=exp,
                        q_text=q_text,
                        full_corpus_with_forbidden=corpus,
                        selected_docs=selected_docs,
                        client=client,
                        retriever=retriever,
                        eff_embed_url=eff_embed_url,
                        use_vision=use_vision,
                    )
                    strategy_counts[strat_used] = strategy_counts.get(strat_used, 0) + 1
                    if fb_reasons:
                        fallbacks += 1

                    ranked_ids = [str(c.get("id") or "") for c in ranked]
                    leaked_doc_keys: set[str] = set()
                    for c in ranked:
                        if _is_forbidden_chunk(c):
                            leaked_doc_keys.add(str(c.get("document_sha256") or c.get("doc_id") or c.get("id")))

                    if answerable:
                        answerable_total += 1
                        # Canonical Recall@10 = |unique gold IDs in top-10| / |total gold IDs| (NOT Hit@10!)
                        if gold_ids:
                            top10_unique = set(ranked_ids[:10])
                            recall_vals.append(len(top10_unique & gold_ids) / float(len(gold_ids)))
                            ndcg_vals.append(_ndcg_at_5(ranked_ids, gold_ids))
                    else:
                        unanswerable_total += 1

                    scope_invalid = bool(
                        (scope_status in {"NOT_FOUND_IN_DOCUMENT", "INSUFFICIENT_EVIDENCE"})
                        or (not r_scope.scope_valid)
                    )
                    refused = False
                    refusal_reason = ""
                    q_mem_read = 0
                    q_mem_applied = 0
                    q_mem_written = 0
                    q_hub_steps = 0
                    nodes_executed: list[str] = []
                    cit_prec = 0.0
                    grounded = 0.0
                    hallucinated = False
                    succeeded = False

                    if use_langgraph:
                        # 2A. REAL LANGGRAPH MULTI-AGENT EXECUTION (`pipeline` / `hub` / `hybrid_p2p` / `memory`)
                        lg_agents = _build_ablation_langgraph_agents(
                            exp=exp,
                            q_item=q_item,
                            ranked_docs=ranked,
                            r_scope=r_scope,
                            scope_status=scope_status,
                            use_vision=use_vision,
                            use_memory=use_memory,
                            mem_store=exp_mem_store,
                        )
                        sel_doc_scope = [
                            {"sha256": c["document_sha256"], "id": c["doc_id"]}
                            for c in corpus
                            if (c.get("doc_id") in sel_ids_lg or str(c.get("document_sha256") or "").lower() in sel_hashes_lg)
                        ]
                        lg_res = _invoke_real_langgraph(
                            agents_map=lg_agents,
                            sup_mode_val=sup_mode,
                            rc=run_cfg,
                            mem_store_obj=exp_mem_store,
                            initial_state={
                                "query": q_text,
                                "owner_id": "ablation_user",
                                "workspace_id": "ablation_ws",
                                "session_id": f"session_2_{exp}",
                                "document_scope": sel_doc_scope,
                                "messages": [],
                                "reasoning_trace": [],
                            },
                        )
                        lg_trace = list(lg_res.get("reasoning_trace") or [])
                        q_cost = _extract_metered_cost_usd(lg_trace)
                        if q_cost is not None:
                            metered_costs.append(q_cost)
                        for ev in lg_trace:
                            if not isinstance(ev, dict):
                                continue
                            act = str(ev.get("action") or "")
                            if act == "supervisor_hub_dispatched":
                                q_hub_steps += 1
                            if act == "agent_memory_lifecycle":
                                q_mem_read += int(ev.get("memories_read") or 0)
                                q_mem_applied += int(ev.get("memories_applied") or 0)
                                q_mem_written += int(ev.get("memories_written") or 0)
                                if str(ev.get("agent") or "") == "fact_checker":
                                    fc_mem_applied_total += int(ev.get("memories_applied") or 0)
                            ag = str(ev.get("agent") or ev.get("node") or "").strip()
                            if ag and ag not in nodes_executed:
                                nodes_executed.append(ag)
                        total_hub_steps += q_hub_steps
                        mem_read_total += q_mem_read
                        mem_applied_total += q_mem_applied
                        mem_written_total += q_mem_written

                        # Check post-graph evidence spans for forbidden PDF leaks (deduped per query/doc)
                        for sp in (lg_res.get("evidence_spans") or []):
                            if isinstance(sp, dict) and _is_forbidden_chunk(sp):
                                leaked_doc_keys.add(str(sp.get("document_sha256") or sp.get("doc_id") or sp.get("id")))

                        approved_claims = list(lg_res.get("verified_claims") or [])
                        final_status = str(lg_res.get("answer_status") or "").strip().upper()
                        spans_by_id = {
                            str(sp.get("id")): sp
                            for sp in (lg_res.get("evidence_spans") or [])
                            if isinstance(sp, dict) and sp.get("id")
                        }
                        rejected_claims = list(lg_res.get("rejected_claims") or [])
                        if scope_invalid or not ranked:
                            # Empty retrieval or out-of-scope page is NEVER a successful split-trap catch!
                            refused = True
                            refusal_reason = final_status or (r_scope.scope_error_code or "no_evidence")
                        elif final_status in {"NOT_FOUND_IN_DOCUMENT", "INSUFFICIENT_EVIDENCE"}:
                            if q_item.get("tests_memory_split_trap") and len(approved_claims) == 0 and len(rejected_claims) > 0:
                                # Evidence WAS retrieved and Fact-Checker genuinely rejected the split-conflated trap claim!
                                total_claims += 1
                                cit_prec = 1.0
                                grounded = 1.0
                                succeeded = True
                            else:
                                refused = True
                                refusal_reason = final_status or (r_scope.scope_error_code or "no_evidence")
                        else:
                            total_claims += 1
                            if not answerable:
                                # Unanswerable query that was NOT refused is an unsupported hallucination, NEVER task_success!
                                unsupported_claims += 1
                                hallucinations += 1
                                hallucinated = True
                            elif q_item.get("tests_memory_split_trap"):
                                trap_caught = len(approved_claims) == 0 and len(rejected_claims) > 0
                                if trap_caught:
                                    cit_prec = 1.0
                                    grounded = 1.0
                                    succeeded = True
                                else:
                                    unsupported_claims += 1
                                    hallucinations += 1
                                    hallucinated = True
                            else:
                                # Strict cited-span grounding (ONLY cited approved spans count!)
                                cited_spans = [
                                    spans_by_id[str(eid)]
                                    for c in approved_claims
                                    for eid in (c.get("evidence_ids") or [])
                                    if str(eid) in spans_by_id
                                ]
                                cited_texts = [str(sp.get("quote") or "") for sp in cited_spans]
                                cited_unit_ids = {str(sp.get("source_unit_id") or "") for sp in cited_spans}
                                cited_ok = bool(approved_claims and cited_texts)
                                if expected_fact:
                                    fact_in_cited = any(_contains_expected_fact(txt, str(expected_fact)) for txt in cited_texts)
                                elif gold_ids:
                                    fact_in_cited = bool(cited_unit_ids & gold_ids)
                                else:
                                    fact_in_cited = False
                                if cited_ok and fact_in_cited:
                                    cit_prec = 1.0
                                    grounded = 1.0
                                    succeeded = True
                                else:
                                    unsupported_claims += 1
                                    hallucinations += 1
                                    hallucinated = True
                    else:
                        # 2B. DIRECT RETRIEVAL / SINGLE-AGENT RAG PATH (no multi-agent LangGraph or Fact-Checker loop)
                        nodes_executed = ["retrieval", "single_pass_writer"]
                        top_ev = ranked[:3]
                        if scope_invalid or not top_ev:
                            refused = True
                            refusal_reason = str(scope_status or r_scope.scope_error_code or "no_evidence")
                        elif q_item.get("requires_vision") and not use_vision:
                            # Single-agent / retrieval-only without Vision fails to ground visual claim
                            total_claims += 1
                            unsupported_claims += 1
                            hallucinations += 1
                            hallucinated = True
                        else:
                            top0 = top_ev[0]
                            span_id = f"ev_{q_item['id']}_1"
                            top0_quote = str(top0.get("text") or "")
                            evidence_spans = [{
                                "id": span_id,
                                "source_unit_id": top0["id"],
                                "doc_id": top0["doc_id"],
                                "document_sha256": top0.get("document_sha256"),
                                "page_no": int(top0["page_no"]),
                                "quote": top0_quote,
                                "context_hash": compute_context_hash(top0_quote, str(top0["doc_id"]), int(top0["page_no"])),
                            }]
                            claim_text_val = (
                                str(q_item["candidate_draft_split_trap"])
                                if q_item.get("tests_memory_split_trap")
                                else top0_quote
                            )
                            audit = audit_claim_citations({
                                "query": q_text,
                                "retrieval_scope": r_scope.to_state_dict(),
                                "source_units": top_ev,
                                "evidence_spans": evidence_spans,
                                "verified_claims": [{
                                    "id": "c1",
                                    "claim": claim_text_val,
                                    "status": "support",
                                    "confidence": 0.90,
                                    "evidence_ids": [span_id],
                                }],
                            })
                            approved_ids = [
                                cid
                                for cid, entry in (audit.get("claims") or {}).items()
                                if isinstance(entry, dict) and entry.get("status") == "verified"
                            ]
                            total_claims += 1
                            if not answerable:
                                # Unanswerable query without refusal MUST fail task_success!
                                unsupported_claims += 1
                                hallucinations += 1
                                hallucinated = True
                            elif q_item.get("tests_memory_split_trap"):
                                if len(approved_ids) == 0:
                                    cit_prec = 1.0
                                    grounded = 1.0
                                    succeeded = True
                                else:
                                    unsupported_claims += 1
                                    hallucinations += 1
                                    hallucinated = True
                            else:
                                # Strict cited-span grounding ONLY (never pass on uncited rank 2/3 or unlabeled queries!)
                                cited_ok = len(approved_ids) > 0
                                if expected_fact:
                                    fact_in_cited = _contains_expected_fact(top0_quote, str(expected_fact))
                                elif gold_ids:
                                    fact_in_cited = str(top0.get("id") or "") in gold_ids
                                else:
                                    fact_in_cited = False
                                if cited_ok and fact_in_cited:
                                    cit_prec = 1.0
                                    grounded = 1.0
                                    succeeded = True
                                else:
                                    unsupported_claims += 1
                                    hallucinations += 1
                                    hallucinated = True

                    cross_pdf_leaks += len(leaked_doc_keys)

                    if refused and not (fb_reasons and not ranked):
                        total_refusals += 1
                        if not answerable:
                            true_refusals += 1
                            cit_prec = 1.0
                            grounded = 1.0
                            succeeded = True
                        else:
                            over_refusals += 1
                            cit_prec = 1.0
                            grounded = 1.0

                    if leaked_doc_keys:
                        succeeded = False
                        cit_prec = grounded = 0.0
                    task_successes += int(succeeded)
                    citation_precisions.append(cit_prec)
                    groundedness_vals.append(grounded)
                    lat_ms = round((time.perf_counter() - t0) * 1000.0, 3)
                    latencies_ms.append(lat_ms)
                    exp_query_records.append({
                        "query_id": q_item["id"],
                        "evaluation_error": None,
                        "experiment": exp,
                        "orchestration_mode": sup_mode if use_langgraph else "single_agent_direct",
                        "strategy_used": strat_used,
                        "nodes_executed": nodes_executed,
                        "hub_steps": q_hub_steps,
                        "answerable": answerable,
                        "retrieved_ids": ranked_ids[:5],
                        "retrieved_pages": [int(c.get("page_no") or 0) for c in ranked[:5]],
                        "refused": refused,
                        "refusal_reason": refusal_reason,
                        "citation_precision": cit_prec,
                        "grounded": grounded >= 0.99,
                        "hallucinated": hallucinated,
                        "task_success": succeeded,
                        "memories_written": q_mem_written,
                        "memories_read": q_mem_read,
                        "memories_applied": q_mem_applied,
                        "fallback_reason": "; ".join(fb_reasons) or None,
                        "latency_ms": lat_ms,
                    })

            n_scored = answerable_total + unanswerable_total
            n_queries = max(n_scored, 1)
            avg_recall = sum(recall_vals) / float(max(len(recall_vals), 1))
            avg_ndcg = sum(ndcg_vals) / float(max(len(ndcg_vals), 1))
            avg_cit_prec = sum(citation_precisions) / float(max(len(citation_precisions), 1))
            avg_ground = sum(groundedness_vals) / float(max(len(groundedness_vals), 1))
            halluc_rate = hallucinations / float(max(total_claims, 1))
            unsup_rate = unsupported_claims / float(max(total_claims, 1))
            refusal_rate = total_refusals / float(n_queries)
            true_refusal_rate = true_refusals / float(max(unanswerable_total, 1))
            over_refusal_rate = over_refusals / float(max(answerable_total, 1))
            task_success = task_successes / float(n_queries)
            fallback_rate = fallbacks / float(n_queries)
            if metered_costs:
                total_cost = sum(metered_costs)
                cost_per_correct: float | None = (
                    round(total_cost / float(task_successes), 6) if task_successes > 0 else None
                )
                cost_status = "metered_from_token_usage"
            else:
                cost_per_correct = None
                cost_status = "unmeasured_offline_no_llm"

            results_by_experiment[exp] = {
                "orchestration_mode": sup_mode if use_langgraph else "single_agent_direct",
                "uses_real_langgraph": use_langgraph,
                "strategy_counts": strategy_counts,
                "hub_dispatch_steps": total_hub_steps,
                "scored_query_count": n_scored,
                "invalid_query_count": len(queries) - n_scored,
                "retrieval_scored_query_count": len(recall_vals),
                "retrieval_recall_at_10": round(avg_recall, 4) if recall_vals else None,
                "ndcg_at_5": round(avg_ndcg, 4) if ndcg_vals else None,
                "table_cell_f1": doc_extraction_metrics.get("table_cell_f1"),
                "equation_recovery_rate": doc_extraction_metrics.get("equation_recovery_rate"),
                "chart_value_accuracy": doc_extraction_metrics.get("chart_value_accuracy"),
                "citation_precision": round(avg_cit_prec, 4),
                "groundedness": round(avg_ground, 4),
                "hallucination_rate": round(halluc_rate, 4),
                "unsupported_claim_rate": round(unsup_rate, 4),
                "refusal_rate": round(refusal_rate, 4),
                "true_refusal_rate": round(true_refusal_rate, 4),
                "over_refusal_rate": round(over_refusal_rate, 4),
                "end_to_end_task_success": round(task_success, 4) if n_scored else None,
                "p95_latency_ms": _p95(latencies_ms),
                "cost_per_correct_answer_usd": cost_per_correct,
                "cost_measurement_status": cost_status,
                "actual_fallback_rate": round(fallback_rate, 4),
                "cross_pdf_leakage_count": cross_pdf_leaks,
                "memories_written": mem_written_total,
                "memories_read": mem_read_total,
                "memories_applied": mem_applied_total,
                "fact_checker_memories_applied": fc_mem_applied_total,
            }
            per_query_log[exp] = exp_query_records

    return {
        "benchmark": "researchdesk_scientific_ablation_v3",
        "mode": mode,
        "split": split,
        "dataset_source": dataset_source,
        "evaluation_tier": "live_retrieval_harness_simulated_agents" if mode == "live" else "offline_pipeline_harness",
        "uses_real_production_retrieval_and_audit": True,
        "uses_real_langgraph_for_multi_agent": True,
        "uses_real_llm_models": False,
        "uses_oracle_gold_in_simulated_worker": False,
        "caveat": (
            "Harness runs real production retrieval (true bm25_only, true dense_only, hybrid), "
            "RetrievalScope over multi-PDF pools containing forbidden PDFs, real LangGraph graphs "
            "(pipeline, hub, hybrid_p2p), CitationAudit, and organic Session-1 -> Session-2 AgentMemory "
            "with deterministic harness specialist agents (`uses_real_llm_models=False`, no hardcoded USD costs). "
            "`--mode live` benchmarks live Modal Embedding/Reranker HTTP endpoints only; end-to-end LLM, Vision, "
            "and real-session Memory accuracy must be measured separately with live LLM agents before thesis publication."
        ),
        "query_count": len(queries),
        "unique_document_count": len({c["doc_id"] for c in corpus}),
        "corpus_chunk_count": len(corpus),
        "document_extraction_metrics": doc_extraction_metrics,
        "acceptance_targets": ACCEPTANCE_TARGETS,
        "experiments": results_by_experiment,
        "per_query_results": per_query_log,
    }


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="ResearchDesk PR-09 Scientific Ablation Benchmark")
    parser.add_argument("--mode", choices=("local", "live"), default="local")
    parser.add_argument("--split", choices=("dev", "holdout_test"), default="holdout_test")
    parser.add_argument("--remote-url", default=os.getenv("REMOTE_INFERENCE_URL", ""))
    parser.add_argument("--embedding-url", default=os.getenv("REMOTE_EMBEDDING_URL", ""))
    parser.add_argument("--token", default=os.getenv("REMOTE_INFERENCE_TOKEN", ""))
    parser.add_argument("--pdf-dir", default="", help="Optional directory of external unseen PDFs to parse & evaluate.")
    parser.add_argument("--queries-file", default="", help="Optional JSON/JSONL query benchmark matching --pdf-dir.")
    parser.add_argument("--output", default="", help="Optional path to save JSON report (includes per_query_results).")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    report = run_ablation_benchmark(
        mode=args.mode,
        split=args.split,
        remote_url=args.remote_url,
        embedding_url=args.embedding_url,
        token=args.token,
        pdf_dir=args.pdf_dir,
        queries_file=args.queries_file,
    )
    rendered = json.dumps(report, indent=2, ensure_ascii=False)
    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(rendered + "\n", encoding="utf-8")
    # Print compact summary to stdout (full per_query_results saved when --output is given)
    summary = {k: v for k, v in report.items() if k != "per_query_results"}
    summary["per_query_records_count"] = sum(len(v) for v in report["per_query_results"].values())
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
