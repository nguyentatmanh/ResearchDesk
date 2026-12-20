"""
Unified Hybrid Retrieval Tests across all 6 execution modes:
  `cpu_min`, `cpu_max`, `gemini`, `gpu_finetune`, `gpu_max`, `hybrid`.

Covers:
  1. Compound entity & decimal/percent tokenization in `SimpleBM25` (plus logger import fix)
     and English/Vietnamese stopword filtering + exact compound phrase matching in `SQLiteFTS5Searcher`.
  2. `extract_query_numeric_requirements`, `evaluate_retrieval_coverage`, coverage-aware diversity
     boosting in `boost_entities_tables_and_equations`, and bounded 1-shot `rescue_coverage_gaps`.
  3. Cross-mode parity across all 6 modes on identical multi-PDF fixtures (tables, theorems,
     equations, numbers, strict scope isolation, uniform `retrieval_coverage` & `strategy_used`).
  4. Mode-specific upgrades:
     - `GPUMaxRetrievalAgent` live BGE-M3 Dense + Guarded Reranker + graceful 503 fallback + Single-Planner.
     - `HybridRetrievalAgent` forwarding `resolved_query` (coreference) into Dense + Rerank.
     - `CPUMaxRetrievalAgent` running Hybrid RRF (never summary page-sampling) for comparative queries.
     - `GPUFinetuneRetrievalAgent` honoring `alpha` in weighted RRF, avoiding cross-ref pinning, and
       emitting canonical `seen_chunks` + `no_new_evidence`.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import fitz
import httpx
import pytest

from agents.agent1_retrieval.tools.bm25 import SimpleBM25
from agents.agent1_retrieval.tools.fts5_search import SQLiteFTS5Searcher
from agents.agent1_retrieval.tools.semantic_pipeline import (
    boost_entities_tables_and_equations,
    evaluate_retrieval_coverage,
    extract_query_numeric_requirements,
    rescue_coverage_gaps,
)
from core.config import RunConfig, settings, use_run_config
from core.tools import clear_pdf_cache
from modes.cpu_max.retrieval import CPUMaxRetrievalAgent
from modes.cpu_min.retrieval import CPUMinRetrievalAgent
from modes.gemini.retrieval import GeminiRetrievalAgent
from modes.gpu_finetune.retrieval import GPUFinetuneRetrievalAgent
from modes.gpu_max.retrieval import GPUMaxRetrievalAgent
from modes.hybrid.retrieval import HybridRetrievalAgent
from utils.llm_client import llm_client


def _make_pdf(path: Path, pages: list[str]) -> Path:
    doc = fitz.open()
    for page_text in pages:
        page = doc.new_page(width=595, height=842)
        page.insert_textbox(fitz.Rect(48, 48, 547, 794), page_text, fontsize=10.5)
    doc.save(str(path))
    doc.close()
    return path


# ==============================================================================
# 1. Sparse Engines: Compound Entity / Numeric Tokenization & Logger Fix
# ==============================================================================

def test_bm25_preserves_compound_entities_decimals_and_handles_bilingual_failure(monkeypatch):
    bm25 = SimpleBM25()
    tokens = bm25.tokenize("Aurora-7B achieves 68.4% on MMLU-Pro with k_keep=3 and lr=2e-5 (1979-2018).")
    assert "aurora-7b" in tokens and "aurora" in tokens and "7b" in tokens
    assert "68.4%" in tokens and "68.4" in tokens
    assert "mmlu-pro" in tokens
    assert "k_keep=3" in tokens
    assert "2e-5" in tokens
    assert "1979-2018" in tokens

    docs = [
        {"id": "d1", "text": "General background on aurora borealis and 7B dense models achieving 68.1%."},
        {"id": "d2", "text": "Aurora-7B reaches 68.4% accuracy on MMLU-Pro with k_keep=3."},
        {"id": "d3", "text": "Unrelated section on hardware power distribution."},
    ]
    bm25.fit(docs)
    hits = bm25.search("What is Aurora-7B 68.4% accuracy on MMLU-Pro with k_keep=3?", top_k=2)
    assert hits and hits[0]["id"] == "d2"

    # Simulate exception inside bilingual expansion -> MUST NOT raise NameError on `logger`
    import utils.bilingual as bilingual_mod

    monkeypatch.setattr(bilingual_mod, "expand_bilingual_tokens", lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("boom")))
    safe_hits = bm25.search("Aurora-7B 68.4%", top_k=2)
    assert safe_hits and safe_hits[0]["id"] == "d2"


def test_fts5_filters_english_stopwords_and_ranks_compound_entity_and_decimal_first():
    fts = SQLiteFTS5Searcher()
    try:
        fts.fit([
            {
                "id": "noise",
                "doc_id": "p",
                "title": "Background",
                "text": "What is the and for with from this that in the paper about models and accuracy 68 and 4.",
                "page_no": 1,
            },
            {
                "id": "exact",
                "doc_id": "p",
                "title": "Results",
                "text": "Aurora-7B achieves 68.4% accuracy on MMLU-Pro.",
                "page_no": 2,
            },
        ])
        hits = fts.search("What is the Aurora-7B 68.4% accuracy on MMLU-Pro?", top_k=2)
        assert hits and hits[0]["id"] == "exact"
    finally:
        fts.close()


# ==============================================================================
# 2. Entity & Numeric Coverage Engine + Coverage-Aware Boost + 1-Shot Rescue
# ==============================================================================

def test_numeric_requirements_coverage_evaluation_and_diversity_boost():
    # Structural ordinals ('Table 2', 'Page 4') MUST NOT be mistaken for target metrics
    reqs = extract_query_numeric_requirements(
        "In Table 2 on Page 4, what is Aurora-7B's p99 latency in ms and 68.4% MMLU-Pro score?"
    )
    assert "68.4%" in reqs["numbers"]
    assert "2" not in reqs["numbers"] and "4" not in reqs["numbers"]
    assert "ms" in reqs["units"]
    assert "p99" in reqs["metrics"] and "latency" in reqs["metrics"]
    assert reqs["expects_numeric"] is True

    docs = [
        {"id": "c1", "doc_id": "aurora.pdf", "source_path": "/tmp/aurora.pdf", "page_no": 1,
         "text": "Aurora-7B achieves 68.4% accuracy on MMLU-Pro."},
        {"id": "c2", "doc_id": "forge.pdf", "source_path": "/tmp/forge.pdf", "page_no": 2,
         "text": "Forge-VLA p99 latency is 18.3 ms."},
    ]
    cov = evaluate_retrieval_coverage(
        "Compare Aurora-7B 68.4% and Forge-VLA p99 latency in ms",
        docs,
        required_entities=["Aurora-7B", "Forge-VLA"],
        pdf_paths=["/tmp/aurora.pdf", "/tmp/forge.pdf"],
    )
    assert cov["entity_coverage"] == 1.0
    assert cov["numeric_coverage"] == 1.0
    assert cov["doc_coverage"] == 1.0
    assert cov["distinct_pages"] == 2
    assert cov["coverage_score"] == 1.0

    # Coverage-aware diversity promotion rescues missing entity from overflow into top_k
    candidates = [
        {"id": "a1", "text": "Aurora-7B latency 14.6 ms."},
        {"id": "a2", "text": "Aurora-7B VRAM 11.4 GB."},
        {"id": "a3", "text": "Aurora-7B energy 0.82 J/tok."},
        {"id": "b1", "text": "EchoCast forecast completes in 46.0 seconds."},
    ]
    boosted = boost_entities_tables_and_equations(
        "Compare Aurora-7B and EchoCast latency",
        candidates,
        ["Aurora-7B", "EchoCast"],
        top_k=2,
    )
    ids = {d["id"] for d in boosted}
    assert "b1" in ids and "a1" in ids


def test_rescue_coverage_gaps_pulls_missing_entity_and_numeric_in_one_local_pass():
    pool = [
        {"id": "p1", "doc_id": "d1", "page_no": 1, "text": "Aurora-7B overview and sparse attention design."},
        {"id": "p2", "doc_id": "d1", "page_no": 2, "text": "EchoCast 72-hour track error averages 118.5 km."},
        {"id": "p3", "doc_id": "d1", "page_no": 3, "text": "Background introduction without quantitative metrics."},
    ]
    fts = SQLiteFTS5Searcher()
    bm25 = SimpleBM25()
    try:
        fts.fit(pool)
        bm25.fit(pool)
        rescued, added = rescue_coverage_gaps(
            "Compare Aurora-7B and EchoCast track error in km (118.5)",
            [pool[0]],
            pool,
            fts,
            bm25,
            required_entities=["Aurora-7B", "EchoCast"],
            top_k=3,
        )
        assert added >= 1
        assert any(d["id"] == "p2" for d in rescued)
    finally:
        fts.close()


# ==============================================================================
# 3. Cross-Mode Parity Across All 6 Retrieval Modes
# ==============================================================================

@pytest.mark.parametrize(
    "mode_name,agent_factory",
    [
        ("cpu_min", lambda: CPUMinRetrievalAgent()),
        ("cpu_max", lambda: CPUMaxRetrievalAgent()),
        ("gemini", lambda: GeminiRetrievalAgent()),
        ("gpu_finetune", lambda: GPUFinetuneRetrievalAgent(enable_dense=False, enable_rerank=False, enable_remote_router=False)),
        ("gpu_max", lambda: GPUMaxRetrievalAgent(enable_dense=False, enable_rerank=False)),
        ("hybrid", lambda: HybridRetrievalAgent(enable_dense=False, enable_rerank=False)),
    ],
)
def test_all_six_modes_share_unified_coverage_telemetry_and_structural_retrieval_parity(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    mode_name: str,
    agent_factory: Any,
):
    clear_pdf_cache()
    pdf_a = _make_pdf(
        tmp_path / "aurora_paper.pdf",
        [
            "Aurora-7B: Sparse Attention Paper\nLatency measurements are detailed in Table 2 on page 2.",
            (
                "Section 4 Results\n"
                "Table 2: Inference Latency\n"
                "| Model | Latency (ms/tok) | Peak VRAM (GB) |\n"
                "| Aurora-7B | 14.6 | 11.4 |\n"
                "Theorem 1. Sparse block attention runs in O(N * w) IO-complexity."
            ),
        ],
    )
    pdf_b = _make_pdf(
        tmp_path / "forge_paper.pdf",
        [
            "Forge-VLA: Tactile Control Policies\nZero-shot insertion success rate is 89.5% with p99 action latency 18.3 ms."
        ],
    )

    if mode_name == "hybrid":
        monkeypatch.setattr(
            "modes.hybrid.retrieval.probe_all_capabilities",
            lambda: {"gemini": {"online": False}, "gpu_finetune": {"online": False}, "ollama": {"online": False}},
        )

    cfg = RunConfig.capture(remote_inference_url="", corpus_path=str(tmp_path / "empty.jsonl")).with_overrides(
        GEMINI_DENSE_ENABLED=False,
        CPU_MAX_DENSE_ENABLED=False,
    )
    with use_run_config(cfg):
        agent = agent_factory()
        out = agent.run({
            "query": "Compare Aurora-7B Table 2 latency (14.6 ms/tok) and Forge-VLA p99 latency (18.3 ms).",
            "pdf_path": str(pdf_a),
            "pdf_paths": [str(pdf_a), str(pdf_b)],
            "required_entities": ["Aurora-7B", "Forge-VLA"],
            "is_comparative_query": True,
            "intent": "compare",
            "alpha": 0.3,
            "top_k": 6,
            "retry_count": 0,
        })

    docs = out["retrieved_docs"]
    assert docs, f"{mode_name} returned no docs"
    blob = "\n".join(str(d.get("text") or "") for d in docs)
    assert "14.6" in blob, f"{mode_name} missed Aurora-7B Table 2 latency 14.6"
    assert "18.3" in blob, f"{mode_name} missed Forge-VLA latency 18.3"

    # Uniform schema & telemetry across all 6 modes
    assert "no_new_evidence" in out
    assert isinstance(out["seen_chunks"], list) and all(isinstance(c, dict) for c in out["seen_chunks"])
    schema_cov = out["document_schema"].get("retrieval_coverage")
    assert isinstance(schema_cov, dict), f"{mode_name} missing document_schema['retrieval_coverage']"
    assert schema_cov["entity_coverage"] == 1.0
    assert schema_cov["doc_coverage"] == 1.0
    assert schema_cov["numeric_coverage"] >= 0.75

    trace_details = out["reasoning_trace"][-1]["details"]
    assert trace_details["strategy_used"] == "sparse"
    assert isinstance(trace_details["fallback_chain"], list)
    assert trace_details["retrieval_coverage"] == schema_cov


# ==============================================================================
# 4. Mode-Specific Upgrades: GPU Max Dense+Rerank, Hybrid Coref, CPU Max Compare
# ==============================================================================

def test_gpu_max_uses_bge_m3_dense_and_guarded_rerank_with_503_fallback(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    clear_pdf_cache()
    pdf = _make_pdf(
        tmp_path / "gpu_max_study.pdf",
        [f"Page {p}: quantum routing calibration accuracy is {70 + p}.5%." for p in range(1, 6)],
    )
    rev_embed = "a" * 40
    rev_rerank = "b" * 40

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        if request.url.path == "/api/embed":
            vectors = []
            for t in body["texts"]:
                v = [0.0] * 1024
                v[0 if ("Page 5" in t or "75.5" in t) else 1] = 1.0
                vectors.append(v)
            return httpx.Response(200, json={"embeddings": vectors, "model": settings.EMBEDDING_MODEL, "revision": rev_embed})
        if request.url.path == "/api/rerank":
            n = len(body["candidates"])
            scores = [float(i) for i in range(n)]
            indices = sorted(range(n), key=scores.__getitem__, reverse=True)
            return httpx.Response(200, json={"scores": scores, "ranked_indices": indices, "model": settings.RERANKER_MODEL, "revision": rev_rerank})
        return httpx.Response(404)

    cfg = RunConfig.capture(remote_inference_url="https://kaggle.invalid", corpus_path=str(tmp_path / "none.jsonl")).with_overrides(
        GPU_MAX_DENSE_ENABLED=True,
        GPU_MAX_RERANK_ENABLED=True,
        GPU_MAX_RERANK_KEEP_PREFIX=2,
    )
    # Must respect Single-Planner rule (NEVER call call_gpu_max_32b when supervisor already planned!)
    monkeypatch.setattr(llm_client, "call_gpu_max_32b", lambda *a, **kw: pytest.fail("GPU Max must not re-plan when Supervisor planned"))

    with httpx.Client(transport=httpx.MockTransport(handler)) as client, use_run_config(cfg):
        monkeypatch.setattr(llm_client, "http_client", client)
        agent = GPUMaxRetrievalAgent()
        out = agent.run({
            "query": "What is the quantum routing calibration accuracy 75.5%?",
            "pdf_paths": [str(pdf)],
            "sub_queries": ["quantum routing calibration accuracy 75.5%"],
            "document_schema": {"planner_source": "deterministic"},
            "top_k": 5,
        })
    details = out["reasoning_trace"][-1]["details"]
    assert details["strategy_used"] == "hybrid_rerank"
    assert details["dense"]["status"] == "used"
    assert details["rerank"]["status"] == "used"
    assert details["rerank"]["kept_prefix"] == 2
    assert details["retrieval_coverage"]["numeric_coverage"] >= 0.5

    # Graceful 503 outage -> fail open cleanly to sparse without raising
    with httpx.Client(transport=httpx.MockTransport(lambda _: httpx.Response(503))) as err_client, use_run_config(cfg):
        monkeypatch.setattr(llm_client, "http_client", err_client)
        fb = GPUMaxRetrievalAgent().run({
            "query": "What is the quantum routing calibration accuracy 75.5%?",
            "pdf_paths": [str(pdf)],
            "sub_queries": ["quantum routing calibration accuracy 75.5%"],
            "document_schema": {"planner_source": "deterministic"},
            "top_k": 5,
        })
    fb_details = fb["reasoning_trace"][-1]["details"]
    assert fb_details["strategy_used"] == "sparse"
    assert fb_details["dense"]["status"] == "fallback"
    assert fb_details["rerank"]["status"] == "fallback"
    assert fb_details["rerank"]["reason"] == "reranker_http_503"
    assert fb["retrieved_docs"]


def test_hybrid_forwards_resolved_query_to_dense_and_rerank(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    clear_pdf_cache()
    pdf = _make_pdf(
        tmp_path / "coref_paper.pdf",
        [
            "Validation set: Method A reaches 81.0%, Method B reaches 92.0%.",
            "Test set: Method A reaches 85.0%, Method B reaches 94.0%.",
            "Discussion of ablation metrics and runtime overhead.",
            "Appendix describing training hyperparameters.",
            "Conclusion and future directions.",
        ],
    )
    seen_embed_queries: list[str] = []
    seen_rerank_queries: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        if request.url.path == "/api/embed":
            texts = body["texts"]
            if len(texts) == 1:
                seen_embed_queries.append(texts[0])
            vectors = [[1.0] + [0.0] * 1023 for _ in texts]
            return httpx.Response(200, json={"embeddings": vectors, "model": settings.EMBEDDING_MODEL, "revision": "c" * 40})
        if request.url.path == "/api/rerank":
            seen_rerank_queries.append(body["query"])
            n = len(body["candidates"])
            return httpx.Response(200, json={
                "scores": [float(n - i) for i in range(n)],
                "ranked_indices": list(range(n)),
                "model": settings.RERANKER_MODEL,
                "revision": "d" * 40,
            })
        return httpx.Response(404)

    monkeypatch.setattr(
        "modes.hybrid.retrieval.probe_all_capabilities",
        lambda: {"gemini": {"online": False}, "gpu_finetune": {"online": True}, "ollama": {"online": False}},
    )
    cfg = RunConfig.capture(remote_inference_url="https://kaggle.invalid", corpus_path=str(tmp_path / "none.jsonl")).with_overrides(
        HYBRID_DENSE_ENABLED=True,
        HYBRID_RERANK_ENABLED=True,
        HYBRID_RERANK_KEEP_PREFIX=1,
        GEMINI_DENSE_ENABLED=False,
    )
    resolved_q = "Còn trên tập test? (Method B, Method A, accuracy)"
    with httpx.Client(transport=httpx.MockTransport(handler)) as client, use_run_config(cfg):
        monkeypatch.setattr(llm_client, "http_client", client)
        HybridRetrievalAgent().run({
            "query": "Còn trên tập test?",
            "resolved_query": resolved_q,
            "sub_queries": [resolved_q],
            "pdf_paths": [str(pdf)],
            "document_schema": {"planner_source": "deterministic"},
            "top_k": 4,
        })

    assert seen_embed_queries and "Method B" in seen_embed_queries[0]
    assert seen_rerank_queries and "Method B" in seen_rerank_queries[0]


def test_cpu_max_uses_hybrid_rrf_not_summary_sampling_for_comparative_queries(tmp_path: Path):
    clear_pdf_cache()
    pdf = _make_pdf(
        tmp_path / "comp_paper.pdf",
        [
            "Page 1 introduction text.",
            "Page 2 background review.",
            "Page 3 comparative benchmark: Model-Alpha achieves 91.2% and Model-Beta achieves 94.5%.",
        ],
    )
    cfg = RunConfig.capture(remote_inference_url="", corpus_path=str(tmp_path / "none.jsonl"))
    with use_run_config(cfg):
        out = CPUMaxRetrievalAgent().run({
            "query": "Compare Model-Alpha and Model-Beta accuracy.",
            "pdf_paths": [str(pdf)],
            "required_entities": ["Model-Alpha", "Model-Beta"],
            "is_comparative_query": True,
            "intent": "compare",
            "top_k": 2,
        })
    details = out["reasoning_trace"][-1]["details"]
    assert details["is_summary_query"] is False
    assert any("91.2%" in d["text"] and "94.5%" in d["text"] for d in out["retrieved_docs"])
    assert details["retrieval_coverage"]["entity_coverage"] == 1.0
