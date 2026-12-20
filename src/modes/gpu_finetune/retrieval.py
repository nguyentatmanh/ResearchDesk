"""
GPU Finetune Mode - Agentic Retrieval Agent (7-Model SOTA Pipeline).
Leverages Remote GPU Worker powered by:
  1. Fine-tuned 'router' (01_agent1_router) QLoRA on Qwen2.5-7B:
     - Predicts query intent, multi-angle sub-queries, dynamic alpha (dense/sparse weight), top_k.
  2. A versioned BGE-M3 dense encoder with FTS5/BM25 fallback.
  3. A versioned BGE cross-encoder for optional reranking.
  4. Scopes strictly to user-selected PDF via load_or_parse_selected_pdf().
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
    merge_retrieval_telemetry_into_schema,
    run_unified_hybrid_retrieval,
)
from agents.agent1_retrieval.tools.remote_dense import (
    DEFAULT_DENSE_RRF_K,
    DEFAULT_DENSE_WEIGHT,
    RemoteDenseRetriever,
)
from agents.agent1_retrieval.tools.remote_rerank import MAX_CANDIDATES
from agents.agent1_retrieval.tools.semantic_pipeline import (
    build_retrieval_scope_metadata,
    resolve_scoped_retrieval_pool,
)
from core.base_agent import BaseAgent
from core.handoff_inputs import is_focused_retrieval
from core.schemas import RouterPlanOutput
from core.state import AgentState
from core.supervisor import supervisor_planner
from core.task_scheduler import TaskCancelledError, raise_if_task_cancelled
from core.tools import load_or_parse_selected_pdf
from utils.llm_client import llm_client


ROUTER_TRAINING_SYSTEM_PROMPT = (
    "You are an intelligent routing agent for an Academic RAG system. "
    "Analyze the user query and output a JSON object with: intent, sub_queries, alpha (0.0 to 1.0), top_k (1 to 15), and reasoning."
)


def _prefer_distinct_pages(chunks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Keep the first hit per document/page ahead of lower-ranked passages from that page."""
    seen_pages = set()
    first_hits = []
    remaining = []
    for chunk in chunks:
        document = chunk.get("doc_id")
        page = chunk.get("page_no") or chunk.get("page")
        if document and page:
            key = (document, page)
            if key in seen_pages:
                remaining.append(chunk)
                continue
            seen_pages.add(key)
        first_hits.append(chunk)
    return first_hits + remaining


class GPUFinetuneRetrievalAgent(BaseAgent):
    """Scoped retrieval with optional dense embeddings and cross-encoder reranking."""

    def __init__(
        self, max_internal_retry: int = 2, *, enable_dense: bool | None = None,
        enable_remote_router: bool = True, enable_rerank: bool | None = None, dense_weight: float = DEFAULT_DENSE_WEIGHT,
        dense_rrf_k: int = DEFAULT_DENSE_RRF_K, page_diverse: bool | None = None,
        rerank_keep_prefix: int | None = None,
    ):
        super().__init__(name="GPUFinetuneRetrievalAgent", max_internal_retry=max_internal_retry)
        self.fts5_searcher = SQLiteFTS5Searcher()
        self.bm25_fallback = SimpleBM25()
        self.corpus_docs: list[dict[str, Any]] = []
        if enable_dense is None:
            enable_dense = self.settings.GPU_FINETUNE_DENSE_ENABLED
        self.dense = RemoteDenseRetriever() if enable_dense else None
        self.enable_remote_router = enable_remote_router
        self.enable_rerank = self.settings.GPU_FINETUNE_RERANK_ENABLED if enable_rerank is None else enable_rerank
        self.rerank_keep_prefix = (
            self.settings.GPU_FINETUNE_RERANK_KEEP_PREFIX if rerank_keep_prefix is None else rerank_keep_prefix
        )
        if not 0 <= self.rerank_keep_prefix < MAX_CANDIDATES:
            raise ValueError("Reranker protected prefix is outside the supported candidate budget")
        self.dense_weight = dense_weight
        self.dense_rrf_k = dense_rrf_k
        self.page_diverse = self.settings.GPU_FINETUNE_PAGE_DIVERSITY_ENABLED if page_diverse is None else page_diverse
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
                self.logger.warning(f"[GPU Finetune Retrieval] Corpus load failed: {e}")
        self.corpus_docs = docs
        if docs:
            self.fts5_searcher.fit(docs)
            self.bm25_fallback.fit(docs)

    def run(self, state: AgentState) -> dict[str, Any]:
        query = state.get("query", "")
        pdf_path = state.get("pdf_path")
        pdf_paths = state.get("pdf_paths") or ([pdf_path] if pdf_path else [])
        retry_count = state.get("retry_count", 0)
        seen_chunks = state.get("seen_chunks", []) or []

        # 1. Single-Planner rule: reuse Supervisor plan whenever already planned; only invoke remote router standalone.
        schema = state.get("document_schema") if isinstance(state.get("document_schema"), dict) else {}
        supervisor_planned = bool(schema.get("planner_source"))
        local_plan = supervisor_planner.plan_query(query, state.get("evidence_gaps"), retry_count)
        sub_queries = list(state.get("sub_queries") or local_plan.sub_queries)
        required_entities = list(state.get("required_entities") or local_plan.required_entities)
        alpha = float(state.get("alpha") or local_plan.alpha)
        top_k = int(state.get("top_k") or local_plan.top_k)
        intent = local_plan.intent

        if (
            not supervisor_planned
            and self.enable_remote_router
            and self.settings.REMOTE_INFERENCE_URL
            and retry_count == 0
            and not state.get("sub_queries")
        ):
            raise_if_task_cancelled("gpu_finetune_router")
            try:
                router_res = llm_client.call_kaggle_specialist(
                    endpoint="api/router",
                    payload={"query": query, "adapter": "router"},
                    fallback_prompt=query,
                    fallback_system=ROUTER_TRAINING_SYSTEM_PROMPT,
                    adapter="router",
                    timeout=20.0,
                )
                lora_plan = RouterPlanOutput.from_dict(router_res, default_query=query)
                if lora_plan.sub_queries:
                    merged_subs = list(dict.fromkeys(lora_plan.sub_queries + sub_queries))[:4]
                    sub_queries = merged_subs
                alpha = lora_plan.alpha
                top_k = lora_plan.top_k
                intent = lora_plan.intent
                self.logger.info(f"[GPU Finetune Retrieval] Router fine-tuned plan: intent={intent}, sub_queries={len(sub_queries)}, alpha={alpha:.2f}")
            except TaskCancelledError:
                raise
            except Exception as e:
                self.logger.warning(f"[GPU Finetune Retrieval] Remote router fallback to Supervisor ({e})")

        # 2. Scope strictly to user-selected PDF if provided (NEVER leak global corpus when scoped!)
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
        pdf_chunks = scope["pdf_chunks"]
        scope_meta = build_retrieval_scope_metadata(scope)

        # 3. Execute unified Hybrid Retrieval Pipeline (Alpha-Weighted FTS5+BM25 RRF + Dense BGE-M3/Qwen3 +
        #    Structural Anchor/Math/List Rescue + Page Diversity + Guarded Rerank + Entity/Numeric Coverage)
        effective_query = str(state.get("resolved_query") or query).strip() or query
        focused = is_focused_retrieval(state)
        pipe_res = run_unified_hybrid_retrieval(
            query=query,
            effective_query=effective_query,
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
                enable_kaggle_dense=self.dense is not None,
                enable_gemini_dense=False,
                enable_rerank=self.enable_rerank,
                rerank_keep_prefix=self.rerank_keep_prefix,
                page_diverse=self.page_diverse,
                dense_weight=self.dense_weight,
                dense_rrf_k=self.dense_rrf_k,
                enable_anchor_rescue=True,
                enable_math_and_list_rescue=True,
                enable_coverage_rescue=True,
                include_dense_backend_in_trace=False,
                merge_seen_into_output=False,
            ),
        )

        trace = self.log_action(
            "gpu_finetune_retrieval_completed",
            {
                "query": query,
                "retrieved_count": len(pipe_res.retrieved_docs),
                "intent": intent,
                "sub_queries": sub_queries,
                "cross_lingual_queries": pipe_res.cross_lingual_queries,
                "strategy_used": pipe_res.strategy_used,
                "fallback_chain": pipe_res.fallback_chain,
                "scoped_to_selected_pdf": bool(scope["is_pdf_scoped"]),
                "retrieval_scope": scope_meta,
                "retrieval_coverage": pipe_res.retrieval_coverage,
                "coverage_rescue_applied": pipe_res.coverage_rescue_applied,
                "alpha": alpha,
                "top_k": top_k,
                "dense": pipe_res.dense_trace,
                "rerank": pipe_res.rerank_trace,
            },
        )

        out: dict[str, Any] = {
            "retrieved_docs": pipe_res.retrieved_docs,
            "sub_queries": sub_queries,
            "required_entities": required_entities,
            "alpha": alpha,
            "top_k": top_k,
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
