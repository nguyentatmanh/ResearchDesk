"""
GPU Max Mode - Agentic Retrieval Agent (L3-L4 32B Reasoning on Dual T4).
Features:
  - Uses fast /no_think mode on Qwen3-32B-AWQ for sub-query planning (avoids CoT latency during routing).
  - Strictly scopes to user-selected PDF (state["pdf_path"]) via load_or_parse_selected_pdf().
  - Multi-query Hybrid FTS5 + BM25 + RRF with Entity & Numeric priority reranking.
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
    _SHARED_DENSE_RETRIEVER,
    build_retrieval_scope_metadata,
    resolve_scoped_retrieval_pool,
)
from core.base_agent import BaseAgent
from core.handoff_inputs import is_focused_retrieval
from core.schemas import RouterPlanOutput
from core.state import AgentState
from core.supervisor import supervisor_planner
from core.tools import load_or_parse_selected_pdf
from utils.llm_client import llm_client


class GPUMaxRetrievalAgent(BaseAgent):
    """Retrieval Agent for GPU Max: 32B /no_think planner + Unified Hybrid BGE-M3 + Reranker Pipeline."""

    def __init__(
        self,
        max_internal_retry: int = 2,
        *,
        enable_dense: bool | None = None,
        enable_rerank: bool | None = None,
        rerank_keep_prefix: int | None = None,
    ):
        super().__init__(name="GPUMaxRetrievalAgent", max_internal_retry=max_internal_retry)
        self.fts5_searcher = SQLiteFTS5Searcher()
        self.bm25_fallback = SimpleBM25()
        self.corpus_docs: list[dict[str, Any]] = []
        self.enable_dense = self.settings.GPU_MAX_DENSE_ENABLED if enable_dense is None else enable_dense
        self.enable_rerank = self.settings.GPU_MAX_RERANK_ENABLED if enable_rerank is None else enable_rerank
        self.rerank_keep_prefix = (
            self.settings.GPU_MAX_RERANK_KEEP_PREFIX if rerank_keep_prefix is None else rerank_keep_prefix
        )
        self.dense = _SHARED_DENSE_RETRIEVER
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
                self.logger.warning(f"[GPU Max Retrieval] Corpus load failed: {e}")
        self.corpus_docs = docs
        if docs:
            self.fts5_searcher.fit(docs)
            self.bm25_fallback.fit(docs)

    def run(self, state: AgentState) -> dict[str, Any]:
        query = state.get("query") or state.get("question", "")
        pdf_path = state.get("pdf_path")
        pdf_paths = state.get("pdf_paths") or ([pdf_path] if pdf_path else [])
        retry_count = state.get("retry_count", 0)
        seen_chunks = state.get("seen_chunks", []) or []

        schema = state.get("document_schema") if isinstance(state.get("document_schema"), dict) else {}
        supervisor_planned = bool(schema.get("planner_source"))
        local_plan = supervisor_planner.plan_query(query, state.get("evidence_gaps"), retry_count)
        sub_queries = list(state.get("sub_queries") or local_plan.sub_queries)
        required_entities = list(state.get("required_entities") or local_plan.required_entities)
        alpha = float(state.get("alpha", local_plan.alpha))
        top_k = int(state.get("top_k") or 8)

        self.logger.info(f"[GPU Max Retrieval] 32B /no_think routing + Unified Hybrid search for: '{query[:65]}'")

        # Single-Planner rule: only invoke standalone 32B /no_think router when Supervisor hasn't planned yet
        if (
            not supervisor_planned
            and not state.get("sub_queries")
            and self.settings.REMOTE_INFERENCE_URL
            and retry_count == 0
            and local_plan.complexity == "HIGH"
        ):
            try:
                res_32b = llm_client.call_gpu_max_32b(
                    prompt=(
                        f"Phân tách câu hỏi nghiên cứu sau thành tối đa 3 câu truy vấn tìm kiếm con (sub_queries) "
                        f"ngắn gọn, chính xác: \"{query}\".\n"
                        f'Chỉ trả về JSON: {{"sub_queries": ["...", "..."], "top_k": 8}}'
                    ),
                    enable_thinking=False,  # Fast /no_think mode for tool routing!
                    temperature=0.1,
                    max_tokens=256,
                    json_mode=True,
                )
                parsed_plan = RouterPlanOutput.from_dict(res_32b.get("parsed", {}), default_query=query)
                if parsed_plan.sub_queries:
                    sub_queries = list(dict.fromkeys(parsed_plan.sub_queries + sub_queries))[:4]
            except Exception as exc:
                self.logger.info(f"[GPU Max Retrieval] Using local Supervisor sub_queries ({exc})")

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

        # 2. Execute unified Hybrid Retrieval Pipeline (Dense BGE-M3/Qwen3 + Alpha-Weighted FTS5/BM25 RRF +
        #    Structural Anchor/Math/List Rescue + Page Diversity + Guarded Reranker + Entity/Numeric Coverage)
        effective_q = str(state.get("resolved_query") or query).strip() or query
        focused = is_focused_retrieval(state)
        dedicated_embed_url = str(getattr(self.settings, "REMOTE_EMBEDDING_URL", "") or "").strip()
        has_embed_url = bool(dedicated_embed_url or self.settings.REMOTE_INFERENCE_URL)
        has_rerank_url = bool(self.settings.REMOTE_INFERENCE_URL)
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
            dense_retriever=self.dense,
            existing_scope=state.get("retrieval_scope"),
            config=HybridRetrievalConfig(
                alpha=alpha,
                top_k=top_k,
                enable_kaggle_dense=bool(self.enable_dense and has_embed_url),
                enable_gemini_dense=False,
                enable_rerank=bool(self.enable_rerank and has_rerank_url),
                rerank_keep_prefix=self.rerank_keep_prefix,
                page_diverse=True,
                enable_anchor_rescue=True,
                enable_math_and_list_rescue=True,
                enable_coverage_rescue=True,
                include_dense_backend_in_trace=True,
                merge_seen_into_output=False,
            ),
        )

        trace = self.log_action(
            "gpu_max_retrieval_completed",
            {
                "gpu": "Dual_T4_32GB_TP2",
                "model": "Qwen3-32B-AWQ (/no_think router)",
                "strategy_used": pipe_res.strategy_used,
                "fallback_chain": pipe_res.fallback_chain,
                "alpha": alpha,
                "top_k": top_k,
                "cross_lingual_queries": pipe_res.cross_lingual_queries,
                "dense": pipe_res.dense_trace,
                "rerank": pipe_res.rerank_trace,
                "scoped_to_selected_pdf": bool(scope["is_pdf_scoped"]),
                "retrieval_scope": scope_meta,
                "retrieval_coverage": pipe_res.retrieval_coverage,
                "coverage_rescue_applied": pipe_res.coverage_rescue_applied,
                "sub_queries": pipe_res.search_queries,
                "retrieved_count": len(pipe_res.retrieved_docs),
            },
        )

        out: dict[str, Any] = {
            "sub_queries": sub_queries,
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


