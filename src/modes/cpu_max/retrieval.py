"""
CPU Max Mode - Agentic Retrieval Agent (L3).
Maximal local performance on Lenovo ThinkBook 14 G8+ AHP (AMD Ryzen 7 H 255 + Radeon 780M):
  - Multi-document scoped indexing across all user-selected PDFs (state["pdf_paths"]).
  - Stanford STORM Multi-Perspective Query Decomposition + Supervisor DAG sub_queries.
  - Hybrid FTS5 + BM25 + Entity Coverage Reranking with Reciprocal Rank Fusion (RRF).
  - Distributed Page-Sampling for full-document & multi-document summary queries.
"""

from __future__ import annotations

import json
import os
import re
from typing import Any

from agents.agent1_retrieval.tools.bm25 import SimpleBM25
from agents.agent1_retrieval.tools.fts5_search import SQLiteFTS5Searcher
from agents.agent1_retrieval.tools.hybrid_pipeline import (
    HybridRetrievalConfig,
    append_seen_chunks,
    scoped_seen_chunks,
    extract_seen_chunk_ids,
    merge_retrieval_telemetry_into_schema,
    run_unified_hybrid_retrieval,
)
from agents.agent1_retrieval.tools.perspective import generate_research_perspectives
from agents.agent1_retrieval.tools.semantic_pipeline import (
    _SHARED_DENSE_RETRIEVER,
    build_cross_lingual_subqueries,
    build_retrieval_scope_metadata,
    evaluate_retrieval_coverage,
    resolve_scoped_retrieval_pool,
)
from core.base_agent import BaseAgent
from core.handoff_inputs import is_focused_retrieval
from core.state import AgentState
from core.supervisor import supervisor_planner
from core.tools import load_or_parse_selected_pdf
from utils.llm_client import llm_client


class CPUMaxRetrievalAgent(BaseAgent):
    """Retrieval Agent for CPU Max: Full STORM expansion + Unified Hybrid RRF + Entity/Numeric Coverage."""

    def __init__(self, max_internal_retry: int = 2):
        super().__init__(name="CPUMaxRetrievalAgent", max_internal_retry=max_internal_retry)
        self.fts5_searcher = SQLiteFTS5Searcher()
        self.bm25_fallback = SimpleBM25()
        self.corpus_docs: list[dict[str, Any]] = []
        self._load_corpus()

    def _load_corpus(self):
        corpus_path = self.settings.CORPUS_PATH
        docs = []
        if os.path.exists(corpus_path):
            try:
                with open(corpus_path, "r", encoding="utf-8") as f:
                    for line in f:
                        line = line.strip()
                        if line:
                            docs.append(json.loads(line))
            except Exception as e:
                self.logger.warning(f"[CPU Max Retrieval] Corpus load failed: {e}")

        self.corpus_docs = docs
        if docs:
            self.fts5_searcher.fit(docs)
            self.bm25_fallback.fit(docs)
            self.logger.info(f"[CPU Max Retrieval] Indexed {len(docs)} documents into C-Speed FTS5.")

    def run(self, state: AgentState) -> dict[str, Any]:
        query = state.get("query", "")
        clean_q = (query or "").strip()
        pdf_path = state.get("pdf_path")
        pdf_paths = state.get("pdf_paths") or ([pdf_path] if pdf_path else [])
        retry_count = state.get("retry_count", 0)
        evidence_gaps = state.get("evidence_gaps", [])
        seen_chunks = state.get("seen_chunks", []) or []
        plan_subs = state.get("sub_queries") or []
        focused = is_focused_retrieval(state)
        required_entities = state.get("required_entities") or []
        top_k = int(state.get("top_k") or 8)
        alpha = float(state.get("alpha", 0.5))

        if not plan_subs:
            plan = supervisor_planner.plan_query(clean_q, evidence_gaps, retry_count)
            plan_subs = plan.sub_queries
            required_entities = plan.required_entities
            top_k = plan.top_k
            alpha = plan.alpha

        # Detect broad summary/overview intent ONLY (comparative metric queries MUST use Hybrid RRF search!)
        is_comparative = bool(state.get("is_comparative_query") or state.get("intent") == "compare")
        is_summary_query = (
            not is_comparative
            and any(
                w in clean_q.lower()
                for w in [
                    "tóm tắt", "tổng quan", "nội dung chính", "ý chính", "điểm chính", "summary", "overview",
                    "abstract", "giới thiệu", "đóng góp chính", "2 bài báo",
                    "các bài báo", "nói về gì", "nói về cái gì", "/tom-tat", "tom-tat",
                ]
            )
            and not required_entities
        )

        self.logger.info(
            f"[CPU Max Retrieval] Running STORM + Unified Hybrid RRF for: '{clean_q[:65]}' "
            f"(Retry={retry_count}, PDFs={len(pdf_paths)}, IsSummary={is_summary_query})"
        )

        # 1. Scope strictly to all user-selected PDFs if provided (NEVER fall back to global corpus when scoped!)
        scope = resolve_scoped_retrieval_pool(
            pdf_paths,
            global_fts=self.fts5_searcher,
            global_bm25=self.bm25_fallback,
            global_pool=self.corpus_docs,
            loader=load_or_parse_selected_pdf,
            include_figures=True,
        )
        active_fts = scope["active_fts"]
        active_bm25 = scope["active_bm25"]
        active_pool = scope["active_pool"]
        scope_meta = build_retrieval_scope_metadata(scope)

        effective_q = str(state.get("resolved_query") or clean_q).strip() or clean_q
        perspectives: list[str] = []

        from core.retrieval_scope import build_retrieval_scope

        r_scope = build_retrieval_scope(
            effective_q,
            active_pool,
            pdf_paths=pdf_paths,
            existing_scope=state.get("retrieval_scope"),
        )
        scope_answer_status = r_scope.expected_answer_status()
        if r_scope.strict_page_scope or r_scope.document_hashes or r_scope.document_ids:
            seen_chunks = scoped_seen_chunks(seen_chunks, r_scope, active_pool)

        # 2. Retrieval Strategy:
        # Enforce RetrievalScope before summary sampling OR unified hybrid retrieval!
        if not r_scope.scope_valid:
            fresh_docs = []
            all_seen = []
            no_new_evidence = True
            combined_queries = [clean_q]
            bridged = []
            strategy_used = "sparse"
            fallback_chain = [{"stage": "scope", "reason": r_scope.scope_error_code or "invalid_scope"}]
            dense_trace = {"status": "skipped", "reason": r_scope.scope_error_code or "invalid_scope"}
            rerank_trace = {"status": "skipped", "reason": r_scope.scope_error_code or "invalid_scope"}
            coverage = evaluate_retrieval_coverage(
                effective_q, [], required_entities=required_entities, pdf_paths=pdf_paths
            )
            coverage_rescue_applied = False
            tools_used = ["retrieval_scope_guard"]
        elif is_summary_query and active_pool and not focused:
            summary_pool = r_scope.filter_chunks(active_pool)
            docs_by_id: dict[str, dict[int, list[dict[str, Any]]]] = {}
            for chunk in summary_pool:
                d_id = str(chunk.get("doc_id", "doc"))
                p_no = int(chunk.get("page_no", 1))
                docs_by_id.setdefault(d_id, {}).setdefault(p_no, []).append(chunk)

            sampled_summary: list[dict[str, Any]] = []
            for d_id, page_dict in docs_by_id.items():
                sorted_pages = sorted(page_dict.keys())
                max_page = sorted_pages[-1] if sorted_pages else 1
                if max_page > 20 and not r_scope.strict_page_scope:
                    body_pages = [p for p in sorted_pages if p >= 16]
                    pages_to_sample = body_pages if len(body_pages) >= 5 else sorted_pages
                else:
                    pages_to_sample = sorted_pages
                sample_count = min(len(pages_to_sample), 20)
                if sample_count > 0:
                    step = len(pages_to_sample) / float(sample_count)
                    chosen_pages = [pages_to_sample[int(i * step)] for i in range(sample_count)]
                    for p in chosen_pages:
                        chunks_on_page = page_dict[p]
                        best_chunk = max(chunks_on_page, key=lambda c: len(str(c.get("text", "")).strip()))
                        sampled_summary.append(best_chunk)

            fused = (sampled_summary if sampled_summary else summary_pool[: max(top_k, 20)])[: max(top_k, 8)]
            fused = r_scope.filter_chunks(fused)
            seen_ids = extract_seen_chunk_ids(seen_chunks)
            fresh_docs = [d for d in fused if d.get("id") not in seen_ids]
            no_new_evidence = len(fresh_docs) == 0 and retry_count > 0
            if not fresh_docs and fused:
                fresh_docs = fused[:top_k]
            all_seen = append_seen_chunks(seen_chunks, fresh_docs)
            coverage = evaluate_retrieval_coverage(
                effective_q, fresh_docs, required_entities=required_entities, pdf_paths=pdf_paths
            )
            combined_queries = [clean_q]
            bridged = build_cross_lingual_subqueries(effective_q, summary_pool)
            strategy_used = "sparse"
            fallback_chain: list[dict[str, str]] = []
            dense_trace: dict[str, Any] = {"status": "disabled"}
            rerank_trace: dict[str, Any] = {"status": "disabled"}
            coverage_rescue_applied = False
            tools_used = ["distributed_page_sampler"]
        else:
            from utils.llm_client import probe_ollama_models
            if not focused and probe_ollama_models(timeout=1.5).get("online"):
                perspectives, storm_subs = generate_research_perspectives(clean_q)
            else:
                perspectives, storm_subs = [], []
            query_candidates = [*plan_subs, effective_q] if focused else [effective_q, *plan_subs, *storm_subs]
            seed_queries = list(dict.fromkeys(q for q in query_candidates if isinstance(q, str) and q.strip()))[:4]
            opt_in_dense = bool(self.settings.CPU_MAX_DENSE_ENABLED)
            pipe_res = run_unified_hybrid_retrieval(
                query=clean_q,
                effective_query=effective_q,
                sub_queries=seed_queries,
                required_entities=required_entities,
                active_fts=active_fts,
                active_bm25=active_bm25,
                active_pool=active_pool,
                pdf_paths=pdf_paths,
                seen_chunks=seen_chunks,
                retry_count=retry_count,
                focused=focused,
                http_client=llm_client.http_client,
                dense_retriever=_SHARED_DENSE_RETRIEVER,
                existing_scope=state.get("retrieval_scope"),
                config=HybridRetrievalConfig(
                    alpha=alpha,
                    top_k=top_k,
                    enable_kaggle_dense=bool(opt_in_dense and self.settings.REMOTE_INFERENCE_URL),
                    enable_gemini_dense=False,
                    enable_rerank=False,
                    page_diverse=True,
                    enable_anchor_rescue=True,
                    enable_math_and_list_rescue=True,
                    enable_coverage_rescue=True,
                    include_dense_backend_in_trace=True,
                    merge_seen_into_output=False,
                ),
            )
            fresh_docs = pipe_res.retrieved_docs
            all_seen = pipe_res.seen_chunks
            no_new_evidence = pipe_res.no_new_evidence
            combined_queries = pipe_res.search_queries
            bridged = pipe_res.cross_lingual_queries
            strategy_used = pipe_res.strategy_used
            fallback_chain = pipe_res.fallback_chain
            dense_trace = pipe_res.dense_trace
            rerank_trace = pipe_res.rerank_trace
            coverage = pipe_res.retrieval_coverage
            coverage_rescue_applied = pipe_res.coverage_rescue_applied
            tools_used = pipe_res.tools_used
            if pipe_res.retrieval_scope is not None:
                r_scope = pipe_res.retrieval_scope
            if pipe_res.answer_status:
                scope_answer_status = pipe_res.answer_status

        trace = self.log_action(
            "cpu_max_retrieval_completed",
            {
                "engine": "STORM_Unified_Hybrid_RRF_Coverage",
                "strategy_used": strategy_used,
                "fallback_chain": fallback_chain,
                "alpha": alpha,
                "top_k": top_k,
                "scoped_to_selected_pdfs": len(pdf_paths),
                "scoped_to_selected_pdf": bool(scope["is_pdf_scoped"]),
                "retrieval_scope": scope_meta,
                "retrieval_coverage": coverage,
                "coverage_rescue_applied": coverage_rescue_applied,
                "is_summary_query": is_summary_query,
                "cross_lingual_queries": bridged,
                "dense": dense_trace,
                "rerank": rerank_trace,
                "queries_executed": len(combined_queries),
                "retrieved_count": len(fresh_docs),
                "perspectives_count": len(perspectives),
            },
        )

        out_payload: dict[str, Any] = {
            "perspectives": perspectives,
            "sub_queries": combined_queries,
            "required_entities": required_entities,
            "alpha": alpha,
            "retrieved_docs": fresh_docs,
            "seen_chunks": all_seen,
            "no_new_evidence": no_new_evidence,
            "tools_used": tools_used,
            "retrieval_scope": r_scope.to_state_dict(),
            "document_schema": merge_retrieval_telemetry_into_schema(state, scope, coverage),
            "reasoning_trace": [trace],
        }
        if scope_answer_status:
            out_payload["answer_status"] = scope_answer_status
        if r_scope is not None and not r_scope.scope_valid:
            out_payload["answer"] = r_scope.format_user_message(language=str(state.get("answer_language") or ""))
        return out_payload
