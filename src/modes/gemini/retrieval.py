"""
Gemini Mode - Agentic Retrieval Agent (L3-L4, Quota-Optimized).
Features:
  - Strictly scopes to user-selected PDF (state["pdf_path"]) via load_or_parse_selected_pdf().
  - Combines Supervisor DAG sub_queries + STORM perspectives.
  - Hybrid FTS5 + BM25 + Entity/Numeric Reranking (0 unnecessary API calls during local indexing).
"""

from __future__ import annotations

import json
import os
from typing import Any

from agents.agent1_retrieval.tools.bm25 import SimpleBM25
from agents.agent1_retrieval.tools.fts5_search import SQLiteFTS5Searcher
from agents.agent1_retrieval.tools.hybrid_pipeline import (
    HybridRetrievalConfig,
    merge_retrieval_telemetry_into_schema,
    run_unified_hybrid_retrieval,
)
from agents.agent1_retrieval.tools.semantic_pipeline import (
    build_retrieval_scope_metadata,
    resolve_scoped_retrieval_pool,
)
from core.base_agent import BaseAgent
from core.handoff_inputs import is_focused_retrieval
from core.state import AgentState
from core.supervisor import supervisor_planner
from core.tools import load_or_parse_selected_pdf
from utils.llm_client import llm_client


class GeminiRetrievalAgent(BaseAgent):
    """Agentic Retrieval for Gemini Mode: Document-scoped multi-query RRF + Entity Rerank."""

    def __init__(self, max_internal_retry: int = 2):
        super().__init__(name="GeminiRetrievalAgent", max_internal_retry=max_internal_retry)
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
                self.logger.warning(f"[Gemini Retrieval] Error loading corpus: {e}")
        self.corpus_docs = docs
        if docs:
            self.fts5_searcher.fit(docs)
            self.bm25_fallback.fit(docs)

    def run(self, state: AgentState) -> dict[str, Any]:
        query = state.get("query", "")
        pdf_path = state.get("pdf_path")
        retry_count = state.get("retry_count", 0)
        seen_chunks = state.get("seen_chunks", []) or []
        sub_queries = state.get("sub_queries") or []
        required_entities = state.get("required_entities") or []
        top_k = int(state.get("top_k") or 7)

        alpha = float(state.get("alpha", 0.5))
        if not sub_queries:
            plan = supervisor_planner.plan_query(query, state.get("evidence_gaps"), retry_count)
            sub_queries = plan.sub_queries
            required_entities = plan.required_entities
            top_k = plan.top_k
            alpha = plan.alpha

        self.logger.info(
            f"[Gemini Retrieval] Query='{query[:65]}' | SubQueries={len(sub_queries)} | "
            f"PDF={os.path.basename(pdf_path) if pdf_path else 'Corpus'}"
        )

        pdf_paths = state.get("pdf_paths") or ([pdf_path] if pdf_path else [])
        # 1. Scope strictly to user-selected PDF(s) if provided (NEVER leak global corpus when scoped!)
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

        # 2. Execute unified Hybrid Retrieval Pipeline (Alpha-Weighted FTS5+BM25 RRF + Optional Gemini Dense +
        #    Structural Anchor/Math/List Rescue + Page Diversity + Entity/Numeric Coverage)
        effective_q = str(state.get("resolved_query") or query).strip() or query
        focused = is_focused_retrieval(state)
        pipe_res = run_unified_hybrid_retrieval(
            query=query,
            effective_query=effective_q,
            sub_queries=sub_queries,
            required_entities=required_entities,
            active_fts=active_fts,
            active_bm25=active_bm25,
            active_pool=active_pool,
            pdf_paths=pdf_paths,
            seen_chunks=seen_chunks,
            retry_count=retry_count,
            focused=focused,
            http_client=llm_client.http_client,
            existing_scope=state.get("retrieval_scope"),
            config=HybridRetrievalConfig(
                alpha=alpha,
                top_k=top_k,
                enable_kaggle_dense=False,
                enable_gemini_dense=bool(self.settings.GEMINI_DENSE_ENABLED and self.settings.GEMINI_API_KEY),
                enable_rerank=False,
                page_diverse=True,
                enable_anchor_rescue=True,
                enable_math_and_list_rescue=True,
                enable_coverage_rescue=True,
                include_dense_backend_in_trace=True,
                merge_seen_into_output=False,
            ),
        )

        trace = self.log_action(
            "gemini_retrieval_completed",
            {
                "scoped_to_selected_pdf": bool(scope["is_pdf_scoped"]),
                "retrieval_scope": scope_meta,
                "retrieval_coverage": pipe_res.retrieval_coverage,
                "coverage_rescue_applied": pipe_res.coverage_rescue_applied,
                "alpha": alpha,
                "top_k": top_k,
                "strategy_used": pipe_res.strategy_used,
                "fallback_chain": pipe_res.fallback_chain,
                "sub_queries_count": len(pipe_res.search_queries),
                "cross_lingual_queries": pipe_res.cross_lingual_queries,
                "dense": pipe_res.dense_trace,
                "rerank": pipe_res.rerank_trace,
                "retrieved_count": len(pipe_res.retrieved_docs),
            },
        )

        out: dict[str, Any] = {
            "sub_queries": pipe_res.search_queries,
            "required_entities": required_entities,
            "alpha": alpha,
            "retrieved_docs": pipe_res.retrieved_docs,
            "seen_chunks": pipe_res.seen_chunks,
            "no_new_evidence": pipe_res.no_new_evidence,
            "tools_used": pipe_res.tools_used,
            "document_schema": merge_retrieval_telemetry_into_schema(state, scope, pipe_res.retrieval_coverage),
            "reasoning_trace": [trace],
        }
        if pipe_res.retrieval_scope is not None:
            out["retrieval_scope"] = pipe_res.retrieval_scope.to_state_dict()
            if not pipe_res.retrieval_scope.scope_valid:
                out["answer"] = pipe_res.retrieval_scope.format_user_message(
                    language=str(state.get("answer_language") or "")
                )
        if pipe_res.answer_status:
            out["answer_status"] = pipe_res.answer_status
        return out
