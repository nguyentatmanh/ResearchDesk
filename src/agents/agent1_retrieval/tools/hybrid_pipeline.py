"""
Unified Hybrid Retrieval Pipeline shared across all 6 execution modes:
  `cpu_min`, `cpu_max`, `gemini`, `gpu_finetune`, `gpu_max`, `hybrid`.

Standardizes:
  1. Cross-lingual VI<->EN & structural sub-query bridging (`effective_q = resolved_query or query`).
  2. Alpha-weighted multi-query Sparse Retrieval (SQLite FTS5 + SimpleBM25 + Weighted RRF).
  3. Bounded 1-shot Local Entity/Numeric Coverage Gap Rescue (zero extra remote calls).
  4. Adaptive Dense Retrieval (Kaggle BGE-M3 / Qwen3-Embedding primary, Gemini Embedding secondary)
     + Hybrid RRF fusion + `admitted_passages` tracking.
  5. Structural Anchor Rescue (referenced Tables, Theorems/Lemmas/Algorithms, Math Equations, List Continuity).
  6. Page Diversity (`prefer_distinct_pages`) + Guarded Cross-Encoder Reranking (`keep_prefix` protection).
  7. Standardized Entity/Numeric/Document/Page Coverage telemetry (`retrieval_coverage`),
     `strategy_used`, `fallback_chain`, `seen_chunks`, and `no_new_evidence`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Mapping

import httpx

from agents.agent1_retrieval.tools.hybrid import reciprocal_rank_fusion
from agents.agent1_retrieval.tools.remote_dense import (
    DEFAULT_DENSE_RRF_K,
    DEFAULT_DENSE_WEIGHT,
    RemoteDenseRetriever,
)
from agents.agent1_retrieval.tools.semantic_pipeline import (
    boost_entities_tables_and_equations,
    build_cross_lingual_subqueries,
    build_retrieval_scope_metadata,
    enhance_with_dense_and_rerank,
    evaluate_retrieval_coverage,
    extract_explicit_page_targets,
    find_explicit_page_chunks,
    prefer_distinct_pages,
    rescue_coverage_gaps,
    rescue_math_equations_and_list_continuations,
    rescue_structural_anchors,
)
from core.retrieval_scope import RetrievalScope, build_retrieval_scope
from core.state import compute_context_hash
from core.task_scheduler import raise_if_task_cancelled


@dataclass(frozen=True)
class HybridRetrievalConfig:
    """Mode-specific knobs feeding the single canonical Hybrid Retrieval Pipeline."""

    alpha: float = 0.5
    top_k: int = 8
    enable_kaggle_dense: bool = False
    enable_gemini_dense: bool = False
    enable_rerank: bool = False
    rerank_keep_prefix: int = 3
    page_diverse: bool = True
    dense_weight: float = DEFAULT_DENSE_WEIGHT
    dense_rrf_k: int = DEFAULT_DENSE_RRF_K
    enable_anchor_rescue: bool = True
    enable_math_and_list_rescue: bool = True
    enable_coverage_rescue: bool = True
    include_dense_backend_in_trace: bool = True
    merge_seen_into_output: bool = False
    max_output_docs: int | None = None
    allow_empty_sparse_pool_fallback: bool = True
    respect_structural_pre_diversity: bool = True


@dataclass
class UnifiedRetrievalResult:
    """Canonical structured output returned by `run_unified_hybrid_retrieval`."""

    retrieved_docs: list[dict[str, Any]]
    fresh_docs: list[dict[str, Any]]
    seen_chunks: list[dict[str, Any]]
    no_new_evidence: bool
    search_queries: list[str]
    cross_lingual_queries: list[str]
    strategy_used: str
    fallback_chain: list[dict[str, str]]
    dense_trace: dict[str, Any]
    rerank_trace: dict[str, Any]
    retrieval_coverage: dict[str, Any]
    coverage_rescue_applied: bool = False
    rescued_anchor_count: int = 0
    rescued_coverage_count: int = 0
    tools_used: list[str] = field(default_factory=list)
    retrieval_scope: RetrievalScope | None = None
    answer_status: str | None = None


def extract_seen_chunk_ids(seen_chunks: Iterable[Any] | None) -> set[Any]:
    """Extract seen chunk IDs tolerating both canonical `dict` chunks and legacy `str` IDs."""
    ids: set[Any] = set()
    for item in seen_chunks or ():
        if isinstance(item, Mapping):
            cid = item.get("id") or item.get("chunk_id")
            if cid is not None and str(cid).strip():
                ids.add(cid)
        elif isinstance(item, str) and item.strip():
            ids.add(item.strip())
    return ids


def scoped_seen_chunks(
    seen: Iterable[Any], scope: RetrievalScope, pool: Iterable[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Restore legacy ID-only entries from eligible chunks without trusting unscoped content."""
    rows = []
    by_id = None
    for item in seen:
        if isinstance(item, Mapping) and set(item) - {"id", "chunk_id"}:
            if scope.matches(item):
                rows.append(dict(item))
            continue
        if by_id is None:
            by_id = {
                c.get("id") or c.get("chunk_id"): c
                for c in pool if scope.matches(c)
            }
        for cid in extract_seen_chunk_ids([item]):
            if cid in by_id:
                rows.append(dict(by_id[cid]))
    return rows


def append_seen_chunks(
    existing_seen: Iterable[Any] | None,
    fresh_docs: Iterable[dict[str, Any]],
) -> list[dict[str, Any]]:
    """
    Append newly surfaced docs to `seen_chunks` in canonical `list[dict]` format while
    preserving existing entries without duplicates.
    """
    seen_ids = extract_seen_chunk_ids(existing_seen)
    normalized: list[dict[str, Any]] = []
    for item in existing_seen or ():
        if isinstance(item, Mapping):
            normalized.append(dict(item))
        elif isinstance(item, str) and item.strip():
            normalized.append({"id": item.strip()})
    for doc in fresh_docs:
        if not isinstance(doc, Mapping):
            continue
        cid = doc.get("id") or doc.get("chunk_id")
        if cid is not None and cid not in seen_ids:
            seen_ids.add(cid)
            normalized.append(dict(doc))
    return normalized


def ensure_chunk_score_and_hash(doc: dict[str, Any], *, fallback_score: float = 0.001) -> dict[str, Any]:
    """Ensure every returned retrieval chunk carries `context_hash` and positive `rrf_score`."""
    item = dict(doc)
    if "context_hash" not in item or not item["context_hash"]:
        item["context_hash"] = compute_context_hash(
            str(item.get("text") or item.get("content") or ""),
            str(item.get("doc_id") or ""),
            int(item.get("page_no") or item.get("page") or 1),
        )
    raw_score = item.get("rrf_score")
    if not isinstance(raw_score, (int, float)) or raw_score <= 0:
        item["rrf_score"] = round(float(fallback_score), 5)
    return item


def weighted_sparse_rrf_search(
    queries: list[str],
    *,
    primary_query: str,
    alpha: float,
    active_fts: Any,
    active_bm25: Any,
    top_k: int,
    rrf_k: int = 60,
    search_fn: Callable[[list[str], int], list[dict[str, Any]]] | None = None,
) -> list[dict[str, Any]]:
    """
    Executes multi-query Sparse FTS5 + BM25 search with `alpha`-weighted Reciprocal Rank Fusion:
      - `primary_query` gets `lexical_weight = max(0.1, 1.0 - alpha)` (favoring exact terms when alpha is low).
      - Expansion / sub-queries share `expansion_weight = max(0.1, alpha) / expansion_count`.
    """
    clean_queries = [q for q in dict.fromkeys(str(x).strip() for x in queries if isinstance(x, str) and x.strip())]
    if not clean_queries:
        return []
    if search_fn is not None:
        return search_fn(clean_queries, top_k)

    clamped_alpha = max(0.0, min(1.0, float(alpha)))
    lexical_weight = max(0.1, 1.0 - clamped_alpha)
    expansion_weight = max(0.1, clamped_alpha)
    p_norm = (primary_query or "").strip().casefold()
    expansion_count = sum(1 for q in clean_queries if q.casefold() != p_norm)

    all_lists: list[list[dict[str, Any]]] = []
    list_weights: list[float] = []
    for q in clean_queries:
        raise_if_task_cancelled("unified_sparse_search")
        weight = (
            lexical_weight
            if (q.casefold() == p_norm or expansion_count == 0)
            else (expansion_weight / max(1, expansion_count))
        )
        res_fts = active_fts.search(q, top_k=top_k) if active_fts is not None else []
        raise_if_task_cancelled("unified_sparse_bm25")
        res_bm25 = active_bm25.search(q, top_k=top_k) if active_bm25 is not None else []
        if res_fts:
            all_lists.append(res_fts)
            list_weights.append(weight)
        if res_bm25:
            all_lists.append(res_bm25)
            list_weights.append(weight)

    if not all_lists:
        return []
    raise_if_task_cancelled("unified_sparse_rrf")
    return reciprocal_rank_fusion(all_lists, k=rrf_k, top_n=top_k, weights=list_weights)


def compute_strategy_and_fallback(
    dense_trace: Mapping[str, Any],
    rerank_trace: Mapping[str, Any],
) -> tuple[str, list[dict[str, str]]]:
    """Compute canonical `strategy_used` and `fallback_chain` across all 6 modes."""
    fallback_chain: list[dict[str, str]] = []
    if dense_trace.get("status") == "fallback":
        fallback_chain.append({"stage": "dense", "reason": str(dense_trace.get("reason") or "unknown")})
    if rerank_trace.get("status") in {"fallback", "skipped"}:
        fallback_chain.append({
            "stage": "rerank",
            "status": str(rerank_trace.get("status")),
            "reason": str(rerank_trace.get("reason") or "unknown"),
        })

    if dense_trace.get("status") == "used" and rerank_trace.get("status") == "used":
        strategy_used = "hybrid_rerank"
    elif dense_trace.get("status") == "used":
        strategy_used = "hybrid"
    elif rerank_trace.get("status") == "used":
        strategy_used = "sparse_rerank"
    else:
        strategy_used = "sparse"
    return strategy_used, fallback_chain


def merge_retrieval_telemetry_into_schema(
    state: Mapping[str, Any],
    scope: Mapping[str, Any],
    coverage: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Merge both `retrieval_scope` and standardized `retrieval_coverage` into `document_schema`."""
    existing = dict(state.get("document_schema") or {}) if isinstance(state.get("document_schema"), Mapping) else {}
    existing["retrieval_scope"] = build_retrieval_scope_metadata(dict(scope))
    if isinstance(coverage, Mapping):
        existing["retrieval_coverage"] = dict(coverage)
    return existing


def run_unified_hybrid_retrieval(
    *,
    query: str,
    effective_query: str,
    sub_queries: list[str],
    required_entities: list[str],
    active_fts: Any,
    active_bm25: Any,
    active_pool: list[dict[str, Any]],
    pdf_paths: list[str],
    seen_chunks: list[Any],
    retry_count: int,
    focused: bool,
    http_client: httpx.Client,
    config: HybridRetrievalConfig,
    dense_retriever: RemoteDenseRetriever | None = None,
    sparse_search_fn: Callable[[list[str], int], list[dict[str, Any]]] | None = None,
    existing_scope: Any = None,
) -> UnifiedRetrievalResult:
    """
    Canonical Hybrid Retrieval Pipeline used uniformly across all execution modes.
    Enforces strict `RetrievalScope` end-to-end (Sparse -> Dense -> Rerank -> Rescue -> seen_chunks)
    and preserves strict fallback equivalence.
    """
    top_k = max(1, int(config.top_k))
    clean_eff_q = (effective_query or query or "").strip()
    boost_q = (
        " ".join(dict.fromkeys([*sub_queries[:2], clean_eff_q]))
        if focused and sub_queries
        else clean_eff_q
    )

    # 0. Build and validate canonical RetrievalScope BEFORE any search or fallback
    r_scope = build_retrieval_scope(
        clean_eff_q or query,
        active_pool,
        pdf_paths=pdf_paths,
        existing_scope=existing_scope,
    )
    if not r_scope.scope_valid:
        empty_cov = evaluate_retrieval_coverage(
            boost_q,
            [],
            required_entities=required_entities,
            pdf_paths=pdf_paths,
        )
        return UnifiedRetrievalResult(
            retrieved_docs=[],
            fresh_docs=[],
            seen_chunks=[],
            no_new_evidence=True,
            search_queries=[clean_eff_q] if clean_eff_q else [],
            cross_lingual_queries=[],
            strategy_used="sparse",
            fallback_chain=[{"stage": "scope", "reason": r_scope.scope_error_code or "invalid_scope"}],
            dense_trace={"status": "skipped", "reason": r_scope.scope_error_code or "invalid_scope"},
            rerank_trace={"status": "skipped", "reason": r_scope.scope_error_code or "invalid_scope"},
            retrieval_coverage=empty_cov,
            coverage_rescue_applied=False,
            rescued_anchor_count=0,
            rescued_coverage_count=0,
            tools_used=["retrieval_scope_guard"],
            retrieval_scope=r_scope,
            answer_status=r_scope.expected_answer_status(),
        )

    scope_constrains = bool(
        r_scope.strict_page_scope or r_scope.document_ids or r_scope.document_hashes or not r_scope.scope_valid
    )
    scoped_pool = r_scope.filter_chunks(active_pool) if scope_constrains else list(active_pool)
    if scope_constrains:
        seen_chunks = scoped_seen_chunks(seen_chunks, r_scope, scoped_pool)
    seen_ids = extract_seen_chunk_ids(seen_chunks)

    # 1. Cross-lingual VI<->EN & structural sub-query bridging
    bridged = build_cross_lingual_subqueries(clean_eff_q, scoped_pool)
    search_queries = list(dict.fromkeys([*sub_queries[:4], *bridged]))[:6]
    if not search_queries and clean_eff_q:
        search_queries = [clean_eff_q]

    candidate_limit = 2 * top_k if config.page_diverse else top_k

    # 1.5 Explicit page-number targeting enforced via canonical `RetrievalScope`:
    explicit_page_chunks = scoped_pool if r_scope.strict_page_scope else []
    if explicit_page_chunks:
        sparse_fused = [
            ensure_chunk_score_and_hash(c, fallback_score=round(1.0 / (10 + idx + 1), 5))
            for idx, c in enumerate(explicit_page_chunks)
        ]
        if sparse_search_fn is not None or active_fts is not None or active_bm25 is not None:
            raw_sparse = weighted_sparse_rrf_search(
                search_queries,
                primary_query=clean_eff_q,
                alpha=config.alpha,
                active_fts=active_fts,
                active_bm25=active_bm25,
                top_k=candidate_limit,
                search_fn=sparse_search_fn,
            )
            seen_ep_ids = {c.get("id") for c in sparse_fused}
            for item in raw_sparse:
                if (
                    isinstance(item, dict)
                    and r_scope.matches(item)
                    and item.get("id") not in seen_ep_ids
                ):
                    sparse_fused.append(ensure_chunk_score_and_hash(item))
                    seen_ep_ids.add(item.get("id"))
    else:
        # 2. Alpha-weighted Sparse FTS5 + BM25 + RRF
        sparse_fused = weighted_sparse_rrf_search(
            search_queries,
            primary_query=clean_eff_q,
            alpha=config.alpha,
            active_fts=active_fts,
            active_bm25=active_bm25,
            top_k=candidate_limit,
            search_fn=sparse_search_fn,
        )
        sparse_fused = r_scope.filter_chunks(sparse_fused)
        if not sparse_fused and scoped_pool and config.allow_empty_sparse_pool_fallback:
            if not (config.enable_kaggle_dense or config.enable_gemini_dense):
                sparse_fused = [ensure_chunk_score_and_hash(c) for c in scoped_pool[: min(candidate_limit, len(scoped_pool))]]

    # 3. Structural Table/Theorem Anchor Rescue (strictly inside scoped_pool)
    rescued_anchor_count = 0
    if config.enable_anchor_rescue and scoped_pool:
        anchor_queries = [clean_eff_q, *search_queries]
        sparse_fused, rescued_anchor_count = rescue_structural_anchors(
            scoped_pool,
            anchor_queries,
            sparse_fused,
            seen_ids=seen_ids if focused else set(),
        )

    # 4. Bounded 1-shot Local Entity/Numeric Coverage Gap Rescue (before Dense/Rerank; 0 remote calls)
    rescued_coverage_count = 0
    if config.enable_coverage_rescue and scoped_pool and sparse_fused and not explicit_page_chunks:
        sparse_fused, rescued_coverage_count = rescue_coverage_gaps(
            boost_q,
            sparse_fused,
            scoped_pool,
            active_fts,
            active_bm25,
            required_entities=required_entities,
            top_k=top_k,
            seen_ids=seen_ids,
        )
        sparse_fused = r_scope.filter_chunks(sparse_fused)

    # Ensure structured units (table/equation/figure/ocr_scan) outrank raw prose dumps on the same page
    if (
        config.respect_structural_pre_diversity
        and sparse_fused
        and not explicit_page_chunks
        and any(str(d.get("unit_type") or "") in {"equation", "table", "figure", "ocr_scan"} for d in sparse_fused)
    ):
        sparse_fused = boost_entities_tables_and_equations(
            boost_q, sparse_fused, required_entities, len(sparse_fused)
        )

    # Snapshot sparse context_hashes AFTER local rescues so `admitted_passages` counts ONLY dense-admitted hits
    sparse_fused = [ensure_chunk_score_and_hash(d) for d in r_scope.filter_chunks(sparse_fused)]
    sparse_hashes = {
        str(d.get("context_hash") or d.get("id") or "")
        for d in sparse_fused
        if isinstance(d, dict)
    }

    # Track full per-document chunk totals BEFORE page subsetting so PR-06 never marks a single-page
    # subset as a full-document READY vector index.
    doc_total_chunks_by_sha: dict[str, int] = {}
    for ch in active_pool or []:
        if not isinstance(ch, Mapping):
            continue
        if not str(ch.get("text") or "").strip():
            continue
        sha_k = str(ch.get("document_sha256") or "").strip().lower()
        if sha_k:
            doc_total_chunks_by_sha[sha_k] = doc_total_chunks_by_sha.get(sha_k, 0) + 1

    # 5. Adaptive Dense Fusion + Page Diversity + Guarded Rerank STRICTLY inside `scoped_pool`
    dense_query = clean_eff_q or query
    semantic_top_k = max(top_k + 2, 6) if config.merge_seen_into_output else top_k
    # Never inflate keep_prefix on strict single-page queries; honor configured `rerank_keep_prefix`.
    effective_keep_prefix = config.rerank_keep_prefix
    fused, dense_trace, rerank_trace = enhance_with_dense_and_rerank(
        dense_query,
        sparse_fused,
        scoped_pool,
        top_k=semantic_top_k,
        http_client=http_client,
        dense_retriever=dense_retriever,
        enable_kaggle_dense=config.enable_kaggle_dense,
        enable_gemini_dense=config.enable_gemini_dense,
        enable_rerank=config.enable_rerank,
        keep_prefix=effective_keep_prefix,
        page_diverse=(False if explicit_page_chunks else config.page_diverse),
        dense_weight=config.dense_weight,
        dense_rrf_k=config.dense_rrf_k,
        seen_ids=seen_ids,
        include_backend=config.include_dense_backend_in_trace,
        doc_total_chunks_by_sha=doc_total_chunks_by_sha,
    )
    fused = r_scope.filter_chunks(fused)

    # 6. Post-semantic Math Equation & Enumeration Continuation Rescue (strictly respecting RetrievalScope)
    if config.enable_math_and_list_rescue and scoped_pool and fused and not explicit_page_chunks:
        fused, math_list_added = rescue_math_equations_and_list_continuations(
            boost_q,
            scoped_pool,
            fused,
            seen_ids=seen_ids,
            top_k=top_k,
            retrieval_scope=r_scope,
        )
        rescued_anchor_count += math_list_added

    # 7. Entity + Numeric + Structural Boost (never scramble a validated live Cross-Encoder Rerank order)
    if fused and rerank_trace.get("status") != "used" and not explicit_page_chunks:
        if dense_trace.get("status") != "used":
            boost_limit = max(top_k, len(fused[: top_k + 3])) if config.merge_seen_into_output else top_k
            fused = boost_entities_tables_and_equations(boost_q, fused, required_entities, boost_limit)
        elif rescued_anchor_count > 0 and config.merge_seen_into_output:
            fused = fused[: max(top_k + 3, top_k)]

    # Normalize score & context_hash on every surviving candidate (rank-aware fallback score)
    fused = [
        ensure_chunk_score_and_hash(d, fallback_score=round(1.0 / (60 + idx + 1), 5))
        for idx, d in enumerate(r_scope.filter_chunks(fused))
    ]

    # 8. Deduplicate against seen_chunks & filter merged `seen_chunks` strictly by `RetrievalScope`
    fresh_docs = [d for d in fused if d.get("id") not in seen_ids]
    no_new_evidence = len(fresh_docs) == 0 and retry_count > 0

    if config.merge_seen_into_output:
        out_docs = list(fresh_docs) if fresh_docs else list(fused[:top_k])
        existing_out_ids = {d.get("id") for d in out_docs}
        for sc in seen_chunks:
            if (
                isinstance(sc, Mapping)
                and sc.get("id") not in existing_out_ids
                and r_scope.matches(sc)
            ):
                out_docs.append(ensure_chunk_score_and_hash(dict(sc)))
                existing_out_ids.add(sc.get("id"))
        cap = config.max_output_docs if config.max_output_docs is not None else (top_k + 4)
        final_docs = out_docs[:cap]
    else:
        final_docs = fresh_docs[:top_k] if fresh_docs else fused[:top_k]

    final_docs = r_scope.filter_chunks(final_docs)

    # Recompute exact `admitted_passages` on final delivered docs when Dense succeeded
    if dense_trace.get("status") == "used":
        dense_trace["admitted_passages"] = sum(
            str(doc.get("context_hash") or doc.get("id") or "") not in sparse_hashes
            for doc in final_docs
        )

    all_seen = append_seen_chunks(seen_chunks, fresh_docs if fresh_docs else final_docs)
    strategy_used, fallback_chain = compute_strategy_and_fallback(dense_trace, rerank_trace)

    # 9. Standardized Entity / Numeric / Document / Page Coverage Telemetry
    coverage = evaluate_retrieval_coverage(
        boost_q,
        final_docs,
        required_entities=required_entities,
        pdf_paths=pdf_paths,
    )

    tools_used = ["fts5_bm25_rrf"]
    if dense_trace.get("status") == "used":
        tools_used.append(f"dense_{dense_trace.get('backend', 'bge_m3')}")
    if rerank_trace.get("status") == "used":
        tools_used.append("cross_encoder_rerank")
    if rescued_anchor_count > 0 or focused:
        tools_used.append("referenced_anchor_lookup")
    if rescued_coverage_count > 0:
        tools_used.append("coverage_gap_rescue")

    return UnifiedRetrievalResult(
        retrieved_docs=final_docs,
        fresh_docs=fresh_docs,
        seen_chunks=all_seen,
        no_new_evidence=no_new_evidence,
        search_queries=search_queries,
        cross_lingual_queries=bridged,
        strategy_used=strategy_used,
        fallback_chain=fallback_chain,
        dense_trace=dense_trace,
        rerank_trace=rerank_trace,
        retrieval_coverage=coverage,
        coverage_rescue_applied=rescued_coverage_count > 0,
        rescued_anchor_count=rescued_anchor_count,
        rescued_coverage_count=rescued_coverage_count,
        tools_used=tools_used,
        retrieval_scope=r_scope,
        answer_status=r_scope.expected_answer_status(),
    )
