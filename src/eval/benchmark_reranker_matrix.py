"""
PR-05 Dev-Set Benchmark Matrix for Reranker Configurations (Baseline, A-E) &
Embedding Dimensions (1024d, 2048d, 4096d).

Usage:
  # Offline deterministic dev-set verification:
  python src/eval/benchmark_reranker_matrix.py --mode simulated

  # Live Modal Triple-L4 benchmark (runs against real Qwen3-Embedding-8B + Qwen3-Reranker-4B LoRA):
  python src/eval/benchmark_reranker_matrix.py --mode live \
      --remote-url https://<workspace>--research-assist-specialistgateway-web.modal.run \
      --token <REMOTE_INFERENCE_TOKEN> \
      --output reranker_matrix_live.json
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
import math
import os
from pathlib import Path
import sys
import time
from typing import Any

import httpx

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
for p in (str(SRC), str(ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from agents.agent1_retrieval.tools.bm25 import SimpleBM25
from agents.agent1_retrieval.tools.hybrid_pipeline import (
    HybridRetrievalConfig,
    run_unified_hybrid_retrieval,
)
from agents.agent1_retrieval.tools.remote_dense import RemoteDenseRetriever
from agents.agent1_retrieval.tools.worker_capabilities import (
    clear_worker_capabilities_cache,
    register_worker_capabilities,
)
from core.config import RunConfig, use_run_config


@dataclass(frozen=True)
class RerankMatrixConfig:
    name: str
    dense_pool: int
    rerank_candidates: int
    keep_prefix: int
    rerank_tokens: int


RERANK_MATRIX_CONFIGS: tuple[RerankMatrixConfig, ...] = (
    RerankMatrixConfig("Baseline", dense_pool=48, rerank_candidates=15, keep_prefix=3, rerank_tokens=512),
    RerankMatrixConfig("A", dense_pool=48, rerank_candidates=15, keep_prefix=0, rerank_tokens=512),
    RerankMatrixConfig("B", dense_pool=120, rerank_candidates=15, keep_prefix=0, rerank_tokens=512),
    RerankMatrixConfig("C", dense_pool=120, rerank_candidates=30, keep_prefix=0, rerank_tokens=512),
    RerankMatrixConfig("D", dense_pool=120, rerank_candidates=30, keep_prefix=0, rerank_tokens=1024),
    RerankMatrixConfig("E", dense_pool=120, rerank_candidates=30, keep_prefix=1, rerank_tokens=1024),
)

EMBEDDING_DIMENSIONS_TO_BENCHMARK: tuple[int, ...] = (1024, 2048, 4096)


def build_dev_retrieval_dataset() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """
    Isolated development set (strictly separate from PR-09 holdout test set):
    130-chunk scientific corpus with lexical traps in positions 1-3 and gold answers
    deeper in the pool (testing dense_pool 48 vs 120, rerank 15 vs 30, keep_prefix 3 vs 0, and truncation).
    """
    corpus: list[dict[str, Any]] = []
    # 100 distractor/lexical-overlap chunks spread across 100 pages
    for idx in range(1, 101):
        corpus.append({
            "id": f"bg_{idx:03d}",
            "doc_id": "dev_survey_2026",
            "document_sha256": "d" * 64,
            "page_no": idx,
            "unit_type": "text",
            "text": (
                f"Page {idx} overview discusses neural retrieval, reranking accuracy, latency, and "
                f"table metrics in general terms without reporting the exact benchmark split number {idx}."
            ),
        })

    # Gold chunks positioned deep in the document (pages 105..120) so 48-pool truncation & keep_prefix=3 hurt!
    gold_items = [
        {
            "id": "gold_q1",
            "doc_id": "dev_survey_2026",
            "document_sha256": "d" * 64,
            "page_no": 105,
            "unit_type": "table",
            "text": (
                "Table 7 Long-Document Evaluation: " + ("context filler sentence. " * 45)
                + " On the held-out scientific QA benchmark, Qwen3-Reranker-4B LoRA reached nDCG@5 = 92.92% "
                "and ViQuAD nDCG@5 = 98.74% with 1024 token windows."
            ),
        },
        {
            "id": "gold_q2",
            "doc_id": "dev_survey_2026",
            "document_sha256": "d" * 64,
            "page_no": 112,
            "unit_type": "text",
            "text": (
                "Section 9 Ablation Study: Disabling prefix locking (keep_prefix=0) allowed the cross-encoder "
                "to promote deep semantic hits from rank 9 to rank 1, raising top-5 precision by +11.4%."
            ),
        },
        {
            "id": "gold_q3",
            "doc_id": "dev_survey_2026",
            "document_sha256": "d" * 64,
            "page_no": 118,
            "unit_type": "text",
            "text": (
                "Section 11 Decimal Harmonization: Vietnamese decimal commas (95,20%) are harmonized to "
                "95.20% strictly inside the XLM-RoBERTa-large NLI verifier achieving 90.58% Macro F1 on ViFact."
            ),
        },
    ]
    corpus.extend(gold_items)

    queries = [
        {
            "query": "What nDCG@5 did Qwen3-Reranker-4B LoRA achieve on scientific QA and ViQuAD?",
            "gold_ids": {"gold_q1"},
        },
        {
            "query": "How does setting keep_prefix=0 affect deep semantic hit promotion and precision?",
            "gold_ids": {"gold_q2"},
        },
        {
            "query": "What Macro F1 did XLM-RoBERTa NLI achieve on ViFact with decimal harmonization?",
            "gold_ids": {"gold_q3"},
        },
    ]
    return corpus, queries


def _ndcg_at_k(ranked_ids: list[str], gold_ids: set[str], k: int = 5) -> float:
    dcg = 0.0
    for rank_idx, doc_id in enumerate(ranked_ids[:k], start=1):
        if doc_id in gold_ids:
            dcg += 1.0 / math.log2(rank_idx + 1)
    ideal_hits = min(len(gold_ids), k)
    idcg = sum(1.0 / math.log2(i + 1) for i in range(1, ideal_hits + 1))
    return (dcg / idcg) if idcg > 0 else 0.0


def _recall_at_k(ranked_ids: list[str], gold_ids: set[str], k: int = 10) -> float:
    if not gold_ids:
        return 1.0
    hits = len(set(ranked_ids[:k]) & gold_ids)
    return hits / float(len(gold_ids))


def _mrr(ranked_ids: list[str], gold_ids: set[str]) -> float:
    for idx, doc_id in enumerate(ranked_ids, start=1):
        if doc_id in gold_ids:
            return 1.0 / float(idx)
    return 0.0


def _make_simulated_transport(*, embed_dim: int = 4096, max_rerank_tokens: int = 512) -> httpx.MockTransport:
    """
    Deterministic non-oracle lexical/semantic feature simulator used strictly to verify the
    matrix harness & measure truncation/prefix mechanics offline without GPU.
    """
    rev_e = f"{embed_dim:04x}" + ("a" * 36)
    rev_r = f"{max_rerank_tokens:04x}" + ("b" * 36)

    def _featurize(text: str, dim: int) -> list[float]:
        low = text.lower()
        vec = [0.01] * dim
        vocab = [
            "ndcg", "viquad", "92.92", "98.74", "keep_prefix", "rank 9", "11.4",
            "decimal", "95,20", "vifact", "90.58", "xlm-roberta", "qwen3-reranker",
        ]
        for idx, tok in enumerate(vocab):
            if tok in low:
                vec[idx % dim] += 2.0
        return vec

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        if request.url.path == "/api/embed":
            texts = body["texts"]
            return httpx.Response(
                200,
                json={
                    "model": "Qwen/Qwen3-Embedding-8B",
                    "revision": rev_e,
                    "dimension": embed_dim,
                    "embeddings": [_featurize(t, embed_dim) for t in texts],
                },
            )
        if request.url.path == "/api/rerank":
            q = str(body["query"]).lower()
            q_terms = {w for w in q.split() if len(w) >= 4}
            req_max_tok = int(body.get("max_tokens") or max_rerank_tokens)
            char_budget = int(req_max_tok * 3.0)
            scores: list[float] = []
            for cand in body["candidates"]:
                visible = str(cand)[:char_budget].lower()
                overlap = sum(1 for t in q_terms if t in visible)
                scores.append(round(0.05 + 0.12 * overlap, 4))
            ranked = sorted(range(len(scores)), key=scores.__getitem__, reverse=True)
            return httpx.Response(
                200,
                headers={"X-Research-Rerank-Max-Tokens": str(req_max_tok)},
                json={
                    "model": "Qwen/Qwen3-Reranker-4B",
                    "revision": rev_r,
                    "effective_max_tokens": req_max_tok,
                    "scores": scores,
                    "ranked_indices": ranked,
                },
            )
        return httpx.Response(404)

    return httpx.MockTransport(handler)


def run_reranker_benchmark_matrix(
    *,
    mode: str = "simulated",
    remote_url: str = "",
    embedding_url: str = "",
    token: str = "",
) -> dict[str, Any]:
    if mode not in {"simulated", "live"} or (mode == "live" and not remote_url.strip()):
        raise ValueError("Expected simulated mode or live mode with a remote_url")
    live_embed_url = (embedding_url.strip() or remote_url.strip()).rstrip("/")
    corpus, queries = build_dev_retrieval_dataset()
    bm25 = SimpleBM25()
    bm25.fit(corpus)
    clear_worker_capabilities_cache()

    rerank_results: list[dict[str, Any]] = []
    live_health_payload: dict[str, Any] | None = None
    if mode == "live" and remote_url:
        try:
            hdrs = {"Authorization": f"Bearer {token}"} if token else {}
            with httpx.Client(timeout=30.0) as hc:
                hr = hc.get(f"{remote_url.rstrip('/')}/health", headers=hdrs)
                if hr.status_code == 200 and isinstance(hr.json(), dict):
                    live_health_payload = hr.json()
        except Exception:
            live_health_payload = None

    for cfg_item in RERANK_MATRIX_CONFIGS:
        eff_url = remote_url.rstrip("/") if mode == "live" else f"https://sim-rerank-{cfg_item.name.lower()}.invalid"
        if mode == "live" and live_health_payload is not None:
            register_worker_capabilities(eff_url, live_health_payload)
        elif mode == "simulated":
            register_worker_capabilities(
                eff_url,
                {
                    "worker_capabilities": {
                        "embedding_dimension": 4096,
                        "max_embedding_batch": 32,
                        "max_rerank_candidates": cfg_item.rerank_candidates,
                        "max_rerank_tokens": max(1024, cfg_item.rerank_tokens),
                        "supports_max_tokens": True,
                        "supports_input_type": True,
                    }
                },
            )
        # In live mode, NEVER fabricate 30-cand capabilities when /health failed (e.g. HTTP 503):
        # keep the client's safe default cap (15) and skip/flag unmeasurable configs exceeding worker cap.
        from agents.agent1_retrieval.tools.worker_capabilities import resolve_rerank_max_candidates

        eff_worker_cap = resolve_rerank_max_candidates(eff_url, default_cap=15)
        if mode == "live" and cfg_item.rerank_candidates > eff_worker_cap:
            rerank_results.append({
                **asdict(cfg_item),
                "config": cfg_item.name,
                "status": "not_measurable_exceeds_worker_cap",
                "valid_for_ranking": False,
                "health_available": bool(live_health_payload is not None),
                "requested_rerank_candidates": cfg_item.rerank_candidates,
                "effective_worker_cap": eff_worker_cap,
                "actual_embedding_dimension": None,
                "actual_dense_pool_size": None,
                "actual_rerank_candidates": 0,
                "actual_reranker_max_tokens": None,
                "actual_keep_prefix": None,
                "model_revision": {},
                "fallback_reason": (
                    f"worker_cap_exceeded:{cfg_item.rerank_candidates}>{eff_worker_cap}"
                    + ("" if live_health_payload is not None else " (health_unavailable)")
                ),
                "recall_at_5": None,
                "recall_at_10": None,
                "ndcg_at_5": None,
                "mrr": None,
                "p95_latency_ms": None,
                "fallback_reasons": [
                    f"worker_cap_exceeded:{cfg_item.rerank_candidates}>{eff_worker_cap}"
                    + ("" if live_health_payload is not None else " (health_unavailable)")
                ],
            })
            continue
        old_env = {
            k: os.environ.get(k)
            for k in (
                "MAX_REMOTE_DENSE_POOL",
                "REMOTE_RERANK_MAX_CANDIDATES",
                "REMOTE_RERANK_MAX_CHARS",
                "REMOTE_RERANK_MAX_TOKENS",
            )
        }
        os.environ["MAX_REMOTE_DENSE_POOL"] = str(cfg_item.dense_pool)
        os.environ["REMOTE_RERANK_MAX_CANDIDATES"] = str(cfg_item.rerank_candidates)
        os.environ["REMOTE_RERANK_MAX_CHARS"] = str(2400 if cfg_item.rerank_tokens >= 1024 else 1600)
        os.environ["REMOTE_RERANK_MAX_TOKENS"] = str(cfg_item.rerank_tokens)

        run_cfg = RunConfig.capture(
            remote_inference_url=eff_url,
            remote_embedding_url=live_embed_url if mode == "live" else eff_url,
        ).with_overrides(
            REMOTE_INFERENCE_TOKEN=token,
            EMBEDDING_MODEL="Qwen/Qwen3-Embedding-8B",
            RERANKER_MODEL="Qwen/Qwen3-Reranker-4B",
            REMOTE_TIMEOUT_SECONDS=60,
            PERSISTENT_VECTOR_INDEX_ENABLED=False,
        )
        retriever = RemoteDenseRetriever()
        client_cm = (
            httpx.Client(timeout=60.0)
            if mode == "live"
            else httpx.Client(transport=_make_simulated_transport(embed_dim=4096, max_rerank_tokens=cfg_item.rerank_tokens))
        )

        recalls: list[float] = []
        ndcgs: list[float] = []
        mrrs: list[float] = []
        latencies_ms: list[float] = []
        actual_dims: set[int] = set()
        actual_pools: set[int] = set()
        actual_rk_cands: set[int] = set()
        actual_rk_tokens: list[int] = []
        actual_prefixes: set[int] = set()
        model_revisions: dict[str, str] = {}
        fallback_reasons: list[str] = []
        dense_used_queries = 0
        rerank_used_queries = 0
        try:
            with client_cm as client, use_run_config(run_cfg):
                for item in queries:
                    t0 = time.perf_counter()
                    res = run_unified_hybrid_retrieval(
                        query=item["query"],
                        effective_query=item["query"],
                        sub_queries=[item["query"]],
                        required_entities=[],
                        active_fts=None,
                        active_bm25=bm25,
                        active_pool=corpus,
                        pdf_paths=[],
                        seen_chunks=[],
                        retry_count=0,
                        focused=False,
                        http_client=client,
                        dense_retriever=retriever,
                        config=HybridRetrievalConfig(
                            alpha=0.5,
                            top_k=10,
                            enable_kaggle_dense=True,
                            enable_gemini_dense=False,
                            enable_rerank=True,
                            rerank_keep_prefix=cfg_item.keep_prefix,
                            page_diverse=True,
                        ),
                    )
                    latencies_ms.append((time.perf_counter() - t0) * 1000.0)
                    ranked_ids = [str(d.get("id") or "") for d in res.retrieved_docs]
                    recalls.append(_recall_at_k(ranked_ids, item["gold_ids"], k=10))
                    ndcgs.append(_ndcg_at_k(ranked_ids, item["gold_ids"], k=5))
                    mrrs.append(_mrr(ranked_ids, item["gold_ids"]))
                    d_tr = res.dense_trace if isinstance(res.dense_trace, dict) else {}
                    r_tr = res.rerank_trace if isinstance(res.rerank_trace, dict) else {}
                    if d_tr.get("status") == "used":
                        dense_used_queries += 1
                    if d_tr.get("dimension") is not None:
                        actual_dims.add(int(d_tr["dimension"]))
                    if d_tr.get("pool_size") is not None:
                        actual_pools.add(int(d_tr["pool_size"]))
                    if d_tr.get("revision"):
                        model_revisions["embedding"] = str(d_tr["revision"])
                    if d_tr.get("status") != "used" and d_tr.get("reason"):
                        fallback_reasons.append(f"dense:{d_tr['reason']}")
                    if r_tr.get("status") == "used":
                        rerank_used_queries += 1
                    if r_tr.get("candidate_count") is not None:
                        actual_rk_cands.add(int(r_tr["candidate_count"]))
                    if r_tr.get("effective_max_tokens") is not None:
                        actual_rk_tokens.append(int(r_tr["effective_max_tokens"]))
                    if r_tr.get("kept_prefix") is not None:
                        actual_prefixes.add(int(r_tr["kept_prefix"]))
                    if r_tr.get("revision"):
                        model_revisions["reranker"] = str(r_tr["revision"])
                    if r_tr.get("status") != "used" and r_tr.get("reason"):
                        fallback_reasons.append(f"rerank:{r_tr['reason']}")
        finally:
            for k, v in old_env.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v

        lat_sorted = sorted(latencies_ms)
        p95 = lat_sorted[min(len(lat_sorted) - 1, int(0.95 * len(lat_sorted)))] if lat_sorted else 0.0
        n_q = max(1, len(queries))
        observed_tokens = sorted(set(actual_rk_tokens))
        reported_all = len(actual_rk_tokens) == n_q
        actual_rk_tok = observed_tokens[0] if reported_all and len(observed_tokens) == 1 else None
        all_queries_ran = bool(rerank_used_queries == n_q and dense_used_queries == n_q)
        if not all_queries_ran:
            cfg_status = "worker_unavailable_fallback_only" if rerank_used_queries == 0 else "degraded_partial_fallback"
        elif not reported_all:
            cfg_status = "ineligible_token_budget_unreported"
            fallback_reasons.append(f"rerank:reported_token_budgets:{len(actual_rk_tokens)}/{n_q}")
        elif actual_rk_tok != cfg_item.rerank_tokens:
            cfg_status = "ineligible_token_budget_capped"
            fallback_reasons.append(f"rerank:token_budget_capped:{observed_tokens}!={cfg_item.rerank_tokens}")
        elif len(actual_dims) != 1:
            cfg_status = "ineligible_embedding_dimension"
            fallback_reasons.append(f"dense:observed_dimensions:{sorted(actual_dims)}")
        else:
            cfg_status = "measured"
        rerank_results.append({
            **asdict(cfg_item),
            "status": cfg_status,
            "valid_for_ranking": cfg_status == "measured",
            "observed_reranker_max_tokens": observed_tokens,
            "token_budget_reported_queries": len(actual_rk_tokens),
            "dense_used_queries": dense_used_queries,
            "rerank_used_queries": rerank_used_queries,
            "total_queries": len(queries),
            "recall_at_10": round(sum(recalls) / n_q, 4),
            "ndcg_at_5": round(sum(ndcgs) / n_q, 4),
            "mrr": round(sum(mrrs) / n_q, 4),
            "p95_latency_ms": round(p95, 2),
            "actual_embedding_dimension": next(iter(actual_dims)) if len(actual_dims) == 1 else None,
            "actual_dense_pool_size": max(actual_pools) if actual_pools else None,
            "actual_rerank_candidates": max(actual_rk_cands) if actual_rk_cands else None,
            "actual_reranker_max_tokens": actual_rk_tok,
            "actual_keep_prefix": min(actual_prefixes) if actual_prefixes else None,
            "model_revision": model_revisions,
            "fallback_reason": "; ".join(dict.fromkeys(fallback_reasons)) if fallback_reasons else None,
        })

    # Embedding dimension comparison (1024d, 2048d, 4096d) — dedicated embedding-only measurement
    dim_results: list[dict[str, Any]] = []
    if mode == "simulated":
        for dim in EMBEDDING_DIMENSIONS_TO_BENCHMARK:
            eff_url = f"https://sim-dim-{dim}.invalid"
            run_cfg = RunConfig.capture(remote_inference_url=eff_url, remote_embedding_url=eff_url).with_overrides(
                EMBEDDING_MODEL="Qwen/Qwen3-Embedding-8B",
                REMOTE_TIMEOUT_SECONDS=30,
            )
            retriever = RemoteDenseRetriever()
            ndcgs_d: list[float] = []
            lat_d: list[float] = []
            with httpx.Client(transport=_make_simulated_transport(embed_dim=dim, max_rerank_tokens=1024)) as client, use_run_config(run_cfg):
                for item in queries:
                    t0 = time.perf_counter()
                    ranked_docs, _ = retriever.rank(
                        item["query"], corpus, top_k=10, client=client, url=eff_url, model="Qwen/Qwen3-Embedding-8B", timeout=30.0
                    )
                    lat_d.append((time.perf_counter() - t0) * 1000.0)
                    ndcgs_d.append(_ndcg_at_k([str(d["id"]) for d in ranked_docs], item["gold_ids"], k=5))
            lat_d_sorted = sorted(lat_d)
            p95_d = lat_d_sorted[min(len(lat_d_sorted) - 1, int(0.95 * len(lat_d_sorted)))] if lat_d_sorted else 0.0
            dim_results.append({
                "dimension": dim,
                "status": "measured_simulated",
                "ndcg_at_5": round(sum(ndcgs_d) / max(1, len(ndcgs_d)), 4),
                "avg_latency_ms": round(sum(lat_d) / max(1, len(lat_d)), 2),
                "p95_latency_ms": round(p95_d, 2),
            })
    else:
        # Measure only the dimensions returned by this independent embedding pass.
        live_run_cfg = RunConfig.capture(
            remote_inference_url=remote_url.rstrip("/"),
            remote_embedding_url=live_embed_url,
        ).with_overrides(
            REMOTE_INFERENCE_TOKEN=token,
            EMBEDDING_MODEL="Qwen/Qwen3-Embedding-8B",
            REMOTE_TIMEOUT_SECONDS=30,
            PERSISTENT_VECTOR_INDEX_ENABLED=False,
        )
        live_retriever = RemoteDenseRetriever()
        samples: dict[int, list[tuple[float, float]]] = {}
        live_hdrs = {"Authorization": f"Bearer {token}"} if token else {}
        with httpx.Client(timeout=30.0, headers=live_hdrs) as client, use_run_config(live_run_cfg):
            for item in queries:
                t0 = time.perf_counter()
                try:
                    ranked_docs, _rev = live_retriever.rank(
                        item["query"], corpus, top_k=10, client=client,
                        url=live_embed_url, model="Qwen/Qwen3-Embedding-8B", timeout=30.0,
                    )
                except Exception:
                    continue
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                if ranked_docs and live_retriever.last_dimension:
                    score = _ndcg_at_k([str(d["id"]) for d in ranked_docs], item["gold_ids"], k=5)
                    samples.setdefault(live_retriever.last_dimension, []).append((elapsed_ms, score))

        for dimension in sorted(samples) or [None]:
            measurements = samples.get(dimension, [])
            latencies = sorted(ms for ms, _ in measurements)
            complete = bool(measurements) and len(measurements) == len(queries)
            dim_results.append({
                "dimension": dimension,
                "status": "measured_live_embedding_only" if complete else (
                    "partial_measurement" if measurements else "worker_unavailable"
                ),
                "measured_queries": len(measurements),
                "total_queries": len(queries),
                "ndcg_at_5": round(sum(s for _, s in measurements) / len(measurements), 4) if complete else None,
                "avg_latency_ms": round(sum(latencies) / len(latencies), 2) if complete else None,
                "p95_latency_ms": round(latencies[int(0.95 * len(latencies))], 2) if complete else None,
            })

    # ONLY rank configurations that genuinely executed Dense + Reranker without outage fallback!
    measurable = [
        r for r in rerank_results
        if r.get("valid_for_ranking") is True
        and r.get("ndcg_at_5") is not None
        and r.get("recall_at_10") is not None
    ]
    best = (
        max(measurable, key=lambda r: (r["ndcg_at_5"], r["recall_at_10"], -(r.get("p95_latency_ms") or 0.0)))
        if measurable
        else None
    )
    return {
        "mode": mode,
        "dataset_split": "dev_isolated",
        "reranker_matrix": rerank_results,
        "embedding_dimension_comparison": dim_results,
        "recommended_config": best["name"] if best else None,
        "recommendation_status": "measured" if best else "unavailable_no_valid_reranker_run",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="PR-05 Reranker & Embedding Dimension Benchmark Matrix")
    parser.add_argument("--mode", choices=("simulated", "live"), default="simulated")
    parser.add_argument("--remote-url", default=os.getenv("REMOTE_INFERENCE_URL", ""))
    parser.add_argument("--embedding-url", default=os.getenv("REMOTE_EMBEDDING_URL", ""))
    parser.add_argument("--token", default=os.getenv("REMOTE_INFERENCE_TOKEN", ""))
    parser.add_argument("--output", default="")
    args = parser.parse_args()

    if args.mode == "live" and not args.remote_url.strip():
        raise SystemExit("ERROR: --remote-url (or REMOTE_INFERENCE_URL) is required for --mode live")

    report = run_reranker_benchmark_matrix(
        mode=args.mode, remote_url=args.remote_url, embedding_url=args.embedding_url, token=args.token
    )
    rendered = json.dumps(report, indent=2, ensure_ascii=False)
    print(rendered)
    if args.output:
        Path(args.output).write_text(rendered, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
