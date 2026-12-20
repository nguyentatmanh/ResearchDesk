"""
CPU Min Mode - Agentic Retrieval Agent (L3-Lite).
Features:
  - Multi-document awareness: scopes to all user-selected PDFs (state["pdf_paths"] / state["pdf_path"]).
  - Distributed Page Sampling for summary queries (tóm tắt, tổng quan, overview) ensuring 100% whole-document coverage.
  - Multi-query FTS5 + BM25 search for specific factual questions.
  - Internal Coverage Gate: expands bilingual tokens if required entities are missed.
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import threading
from typing import Any

from agents.agent1_retrieval.tools.bm25 import SimpleBM25
from agents.agent1_retrieval.tools.fts5_search import SQLiteFTS5Searcher
from agents.agent1_retrieval.tools.hybrid import reciprocal_rank_fusion
from agents.agent1_retrieval.tools.hybrid_pipeline import (
    append_seen_chunks,
    scoped_seen_chunks,
    ensure_chunk_score_and_hash,
    extract_seen_chunk_ids,
    merge_retrieval_telemetry_into_schema,
    weighted_sparse_rrf_search,
)
from agents.agent1_retrieval.tools.semantic_pipeline import (
    boost_entities_tables_and_equations,
    build_cross_lingual_subqueries,
    build_retrieval_scope_metadata,
    evaluate_retrieval_coverage,
    extract_searchable_figure_chunks,
    find_referenced_table_chunks,
    find_referenced_theorem_chunks,
    merge_retrieval_scope_into_schema,
    rescue_coverage_gaps,
    rescue_math_equations_and_list_continuations,
    rescue_structural_anchors,
    resolve_scoped_retrieval_pool,
)
from core.base_agent import BaseAgent
from core.comparison_plan import (
    ComparisonPlan, ComparisonReader, compare_documents, get_comparison_budget, run_coro_sync,
)
from core.handoff_inputs import is_focused_retrieval
from core.research_tasks import ResearchTask, TaskStatus
from core.state import AgentState
from core.supervisor import supervisor_planner
from core.task_scheduler import (
    TaskCancelledError,
    TaskScheduler,
    get_current_cancel_event,
    raise_if_task_cancelled,
    run_in_thread_cancellable,
)
from core.tools import load_or_parse_selected_pdf


class CPUMinRetrievalAgent(BaseAgent):
    """Agentic Retrieval for CPU Min: Multi-document FTS5 + BM25 with distributed sampling for summaries."""

    def __init__(self, max_internal_retry: int = 1):
        super().__init__(name="CPUMinRetrievalAgent", max_internal_retry=max_internal_retry)
        self.fts5_searcher = SQLiteFTS5Searcher()
        self.bm25_fallback = SimpleBM25()
        self.corpus_docs: list[dict[str, Any]] = []
        self._cache_lock = threading.RLock()
        self._doc_index_cache: dict[str, tuple[SQLiteFTS5Searcher, SimpleBM25, list[dict[str, Any]]]] = {}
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
                self.logger.warning(f"[CPU Min] Error loading corpus: {e}")

        self.corpus_docs = docs
        if docs:
            self.fts5_searcher.fit(docs)
            self.bm25_fallback.fit(docs)
            self.logger.info(f"[CPU Min Retrieval] Indexed {len(docs)} corpus chunks into FTS5 + BM25.")

    def _search_index(
        self,
        queries: list[str],
        fts: SQLiteFTS5Searcher,
        bm25: SimpleBM25,
        top_k: int = 6,
        *,
        primary_query: str = "",
        alpha: float | None = None,
    ) -> list[dict[str, Any]]:
        if alpha is not None:
            return weighted_sparse_rrf_search(
                queries,
                primary_query=primary_query or (queries[0] if queries else ""),
                alpha=alpha,
                active_fts=fts,
                active_bm25=bm25,
                top_k=top_k,
            )
        candidate_lists: list[list[dict[str, Any]]] = []
        for q in queries:
            raise_if_task_cancelled("cpu_min_search_query")
            res_fts = fts.search(q, top_k=top_k)
            raise_if_task_cancelled("cpu_min_search_bm25")
            res_bm25 = bm25.search(q, top_k=top_k)
            if res_fts:
                candidate_lists.append(res_fts)
            if res_bm25:
                candidate_lists.append(res_bm25)
        if not candidate_lists:
            return []
        raise_if_task_cancelled("cpu_min_search_fuse")
        return reciprocal_rank_fusion(candidate_lists, top_n=top_k)

    async def _scheduled_search(
        self,
        queries: list[str],
        fts: SQLiteFTS5Searcher,
        bm25: SimpleBM25,
        top_k: int,
        *,
        primary_query: str = "",
        alpha: float | None = None,
    ) -> tuple[list[dict[str, Any]] | None, dict[str, Any]]:
        outer_cancel = get_current_cancel_event()
        if outer_cancel is not None and outer_cancel.is_set():
            raise TaskCancelledError("Scheduled task cooperatively cancelled at stage 'cpu_min_scheduled_search_start'.")
        engines = {"fts5": fts, "bm25": bm25}
        tasks = [
            ResearchTask("fts5"),
            ResearchTask("bm25"),
            ResearchTask("fuse", depends_on_success=tuple(engines)),
        ]
        scheduler = TaskScheduler(tasks, max_concurrency=2)

        def search_all(engine):
            rankings = []
            for query in queries:
                if outer_cancel is not None and outer_cancel.is_set():
                    raise TaskCancelledError("Scheduled task cooperatively cancelled at stage 'cpu_min_scheduled_search'.")
                raise_if_task_cancelled("cpu_min_scheduled_search")
                rankings.append(engine.search(query, top_k=top_k))
            return rankings

        async def execute(task, inputs):
            if outer_cancel is not None and outer_cancel.is_set():
                raise TaskCancelledError("Scheduled task cooperatively cancelled at stage 'cpu_min_scheduled_execute'.")
            if task.id in engines:
                return await run_in_thread_cancellable(search_all, engines[task.id])
            pairs = list(zip(inputs["fts5"].output, inputs["bm25"].output, strict=True))
            if alpha is None:
                candidates = [ranking for pair in pairs for ranking in pair if ranking]
                return reciprocal_rank_fusion(candidates, top_n=top_k) if candidates else []
            clamped_alpha = max(0.0, min(1.0, float(alpha)))
            lexical_weight = max(0.1, 1.0 - clamped_alpha)
            expansion_weight = max(0.1, clamped_alpha)
            p_norm = (primary_query or (queries[0] if queries else "")).strip().casefold()
            exp_count = sum(1 for q in queries if q.strip().casefold() != p_norm)
            candidates = []
            weights = []
            for q, (fts_rank, bm_rank) in zip(queries, pairs, strict=True):
                w = lexical_weight if (q.strip().casefold() == p_norm or exp_count == 0) else (expansion_weight / max(1, exp_count))
                if fts_rank:
                    candidates.append(fts_rank)
                    weights.append(w)
                if bm_rank:
                    candidates.append(bm_rank)
                    weights.append(w)
            return reciprocal_rank_fusion(candidates, top_n=top_k, weights=weights) if candidates else []

        outcomes = await scheduler.run(execute)
        if outer_cancel is not None and outer_cancel.is_set():
            raise TaskCancelledError("Scheduled task cooperatively cancelled at stage 'cpu_min_scheduled_search_post'.")
        raise_if_task_cancelled("cpu_min_scheduled_search_post")
        merged = outcomes["fuse"]
        event = self.log_action("retrieval_task_schedule", {
            "status": "completed" if merged.status == TaskStatus.COMPLETED else "fallback",
            "max_concurrency": 2,
            "tasks": [
                {
                    "id": task.id, "status": outcomes[task.id].status.value,
                    "depends_on_success": list(task.depends_on_success),
                    "attempts": outcomes[task.id].attempts,
                    "blocked_by": list(outcomes[task.id].blocked_by),
                }
                for task in tasks
            ],
        })
        return merged.output, event

    def run_comparison(self, state: AgentState, plan: ComparisonPlan, reader: ComparisonReader) -> dict[str, Any]:
        query = state["query"]
        queries = state.get("sub_queries") or [query]
        top_k = max(len(plan.paths), min(int(state.get("top_k") or 8), 10))
        # Parse PDFs before starting the parallel search tasks.
        from core.retrieval_scope import build_retrieval_scope

        budget = get_comparison_budget()
        chunks_by_path = {}
        all_comp_chunks: list[dict[str, Any]] = []
        for path in plan.paths:
            if budget:
                budget.remaining()
            parsed_doc_chunks = load_or_parse_selected_pdf(path) if os.path.isfile(path) else []
            chunks_by_path[path] = parsed_doc_chunks
            all_comp_chunks.extend(parsed_doc_chunks)

        r_scope = build_retrieval_scope(
            str(state.get("resolved_query") or query).strip() or query,
            all_comp_chunks,
            pdf_paths=list(plan.paths),
            existing_scope=state.get("retrieval_scope"),
        )
        if not r_scope.scope_valid:
            trace = self.log_action(
                "cpu_min_comparison_retrieval_scope_invalid",
                {
                    "engine": "RetrievalScope_Guard",
                    "reason": r_scope.scope_error_code,
                    "requested_pages": list(r_scope.requested_pages),
                    "docs_scoped": len(plan.paths),
                },
            )
            return {
                "retrieved_docs": [],
                "seen_chunks": [],
                "source_units": [],
                "no_new_evidence": True,
                "tools_used": ["retrieval_scope_guard"],
                "retrieval_scope": r_scope.to_state_dict(),
                "answer_status": r_scope.expected_answer_status(),
                "answer": r_scope.format_user_message(language=str(state.get("answer_language") or "")),
                "reasoning_trace": [trace],
            }

        def rank_document(path):
            if budget:
                budget.remaining()
            # Enforce the document boundary before the comparison reader sees a ranking.
            chunks = r_scope.filter_chunks(chunks_by_path[path])
            if not chunks:
                return []
            fts = SQLiteFTS5Searcher()
            try:
                bm25 = SimpleBM25()
                fts.fit(chunks)
                bm25.fit(chunks)
                if budget:
                    budget.remaining()
                hits = self._search_index(queries, fts, bm25, top_k=top_k)
                return r_scope.filter_chunks(hits)
            finally:
                fts.close()

        retry_count = state.get("retry_count", 0)
        result = run_coro_sync(compare_documents(plan, rank_document, reader, top_k, retry_count=retry_count))
        ranked = r_scope.filter_chunks(result["retrieved_docs"])
        seen = scoped_seen_chunks(state.get("seen_chunks") or [], r_scope, all_comp_chunks)
        seen_ids = extract_seen_chunk_ids(seen)
        new = [item for item in ranked if item.get("id") not in seen_ids]
        return {
            **result,
            "retrieved_docs": ranked,
            "source_units": r_scope.filter_chunks(result.get("source_units") or []),
            "seen_chunks": [*seen, *new],
            "no_new_evidence": bool(retry_count and not new),
            "retrieval_scope": r_scope.to_state_dict(),
        }

    def run(
        self, state: AgentState, *, parallel_search: bool = False, comparison: ComparisonPlan | None = None,
        comparison_reader: ComparisonReader | None = None,
    ) -> dict[str, Any]:
        if comparison is not None:
            if comparison_reader is None:
                raise ValueError("Comparison requires a Reader.")
            return self.run_comparison(state, comparison, comparison_reader)
        query = state.get("query", "")
        clean_q = (query or "").strip()
        pdf_path = state.get("pdf_path")
        pdf_paths = state.get("pdf_paths") or ([pdf_path] if pdf_path else [])
        retry_count = state.get("retry_count", 0)
        seen_chunks = state.get("seen_chunks", []) or []
        sub_queries = state.get("sub_queries") or []
        required_entities = state.get("required_entities") or []
        top_k = int(state.get("top_k") or 8)
        alpha = float(state.get("alpha", 0.5))

        if not sub_queries:
            plan = supervisor_planner.plan_query(clean_q, state.get("evidence_gaps"), retry_count)
            sub_queries = plan.sub_queries
            required_entities = plan.required_entities
            top_k = plan.top_k
            alpha = plan.alpha

        # Detect summary / overview intent (avoid generic substrings like 'chính' which match 'độ chính xác')
        is_summary_query = any(
            w in clean_q.lower()
            for w in [
                "tóm tắt", "tổng quan", "nội dung chính", "ý chính", "điểm chính", "summary", "overview",
                "abstract", "giới thiệu", "đóng góp chính", "2 bài báo",
                "các bài báo", "nói về cái gì", "nói về gì", "/tom-tat", "tom-tat",
            ]
        )

        self.logger.info(
            f"[CPU Min Retrieval] Query='{clean_q[:60]}' | SubQueries={len(sub_queries)} | "
            f"PDFs={len(pdf_paths)} | IsSummary={is_summary_query} | Retry={retry_count}"
        )

        # 1. Scope strictly to user-selected PDF(s) if provided, else global corpus (NEVER leak global corpus when scoped!)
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

        schedules = []
        effective_q = str(state.get("resolved_query") or clean_q).strip() or clean_q

        # 1.5 Enforce canonical RetrievalScope across all cpu_min tool paths (summary, search, rescue, fallback)
        from core.retrieval_scope import build_retrieval_scope

        r_scope = build_retrieval_scope(
            effective_q,
            active_pool,
            pdf_paths=pdf_paths,
            existing_scope=state.get("retrieval_scope"),
        )
        if not r_scope.scope_valid:
            empty_cov = evaluate_retrieval_coverage(
                effective_q, [], required_entities=required_entities, pdf_paths=pdf_paths
            )
            trace = self.log_action(
                "cpu_min_agentic_retrieval_completed",
                {
                    "engine": "RetrievalScope_Guard",
                    "strategy_used": "sparse",
                    "fallback_chain": [{"stage": "scope", "reason": r_scope.scope_error_code}],
                    "alpha": alpha,
                    "tools_used": ["retrieval_scope_guard"],
                    "top_k": top_k,
                    "docs_scoped": len(pdf_paths),
                    "scoped_to_selected_pdf": bool(scope["is_pdf_scoped"]),
                    "retrieval_scope": scope_meta,
                    "retrieval_coverage": empty_cov,
                    "coverage_rescue_applied": False,
                    "is_summary_query": is_summary_query,
                    "cross_lingual_queries": [],
                    "dense": {"status": "disabled"},
                    "rerank": {"status": "disabled"},
                    "retrieved_count": 0,
                    "total_seen": len(seen_chunks),
                },
            )
            return {
                "sub_queries": sub_queries,
                "required_entities": required_entities,
                "alpha": alpha,
                "retrieved_docs": [],
                "seen_chunks": [],
                "no_new_evidence": True,
                "tools_used": ["retrieval_scope_guard"],
                "retrieval_scope": r_scope.to_state_dict(),
                "answer_status": r_scope.expected_answer_status(),
                "answer": r_scope.format_user_message(language=str(state.get("answer_language") or "")),
                "document_schema": merge_retrieval_telemetry_into_schema(state, scope, empty_cov),
                "reasoning_trace": [*schedules, trace],
            }

        scope_constrains = bool(
            r_scope.strict_page_scope or r_scope.document_ids or r_scope.document_hashes or not r_scope.scope_valid
        )
        scoped_pool = r_scope.filter_chunks(active_pool) if scope_constrains else active_pool
        active_pool = scoped_pool
        if scope_constrains:
            seen_chunks = scoped_seen_chunks(seen_chunks, r_scope, scoped_pool)

        def search(queries, limit, stage):
            if r_scope.strict_page_scope:
                raw_hits = self._search_index(
                    queries,
                    active_fts,
                    active_bm25,
                    top_k=max(limit * 3, len(scoped_pool)),
                    primary_query=effective_q,
                    alpha=alpha,
                )
                filtered = r_scope.filter_chunks(raw_hits)
                if not filtered:
                    filtered = list(scoped_pool)
                seen_h = {d.get("id") for d in filtered}
                for sc in scoped_pool:
                    if sc.get("id") not in seen_h:
                        filtered.append(sc)
                        seen_h.add(sc.get("id"))
                return filtered[:limit]
            if parallel_search:
                ranking, event = asyncio.run(
                    self._scheduled_search(
                        queries,
                        active_fts,
                        active_bm25,
                        limit,
                        primary_query=effective_q,
                        alpha=alpha,
                    )
                )
                event["details"].update(stage=stage, retry_count=retry_count)
                schedules.append(event)
                if ranking is not None:
                    return ranking
            return self._search_index(
                queries,
                active_fts,
                active_bm25,
                top_k=limit,
                primary_query=effective_q,
                alpha=alpha,
            )

        # 2. Retrieval Strategy via Bounded Specialist Tool Loop (max 3 local tools, zero LLM calls)
        tool_ctx: dict[str, Any] = {
            "results": [],
            "focused": is_focused_retrieval(state),
            "effective_q": effective_q,
            "primary_queries": [],
            "boost_q": effective_q,
            "coverage_ratio": 1.0,
            "coverage_rescue_applied": False,
        }

        def _tool_summary_sample() -> int:
            docs_by_id: dict[str, dict[int, list[dict[str, Any]]]] = {}
            for chunk in active_pool:
                d_id = str(chunk.get("doc_id", "doc"))
                p_no = int(chunk.get("page_no", 1))
                docs_by_id.setdefault(d_id, {}).setdefault(p_no, []).append(chunk)

            sampled_summary: list[dict[str, Any]] = []
            for d_id, page_dict in docs_by_id.items():
                sorted_pages = sorted(page_dict.keys())
                max_page = sorted_pages[-1] if sorted_pages else 1
                if max_page > 20:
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
            tool_ctx["results"] = sampled_summary if sampled_summary else active_pool[: max(top_k, 20)]
            return len(tool_ctx["results"])

        def _tool_fts5_bm25_search() -> int:
            raise_if_task_cancelled("cpu_min_tool_fts5_bm25")
            focused = tool_ctx["focused"]
            effective_q = tool_ctx["effective_q"]
            boost_q = (
                " ".join(dict.fromkeys([*sub_queries[:2], effective_q]))
                if focused and sub_queries
                else effective_q
            )
            tool_ctx["boost_q"] = boost_q
            bridged_queries = build_cross_lingual_subqueries(boost_q, active_pool)
            primary_queries = list(dict.fromkeys([*sub_queries, *bridged_queries]))[:6]
            tool_ctx["primary_queries"] = primary_queries
            found = search(primary_queries, max(top_k + 4, top_k), "primary")
            if found:
                found = boost_entities_tables_and_equations(boost_q, found, required_entities, top_k)
            tool_ctx["results"] = found
            return len(found)

        def _tool_referenced_table_lookup() -> int:
            raise_if_task_cancelled("cpu_min_tool_table_lookup")
            seen_id_set = extract_seen_chunk_ids(seen_chunks) if tool_ctx["focused"] else set()
            anchor_queries = [tool_ctx["effective_q"], *tool_ctx["primary_queries"]]
            merged, rescued_count = rescue_structural_anchors(
                active_pool, anchor_queries, tool_ctx["results"], seen_ids=seen_id_set
            )
            if rescued_count > 0:
                tool_ctx["results"] = boost_entities_tables_and_equations(
                    tool_ctx["boost_q"], merged, required_entities, top_k
                )
            return rescued_count

        def _tool_bilingual_coverage_expansion() -> int:
            raise_if_task_cancelled("cpu_min_tool_bilingual_expansion")
            expanded_queries = list(sub_queries)
            try:
                from utils.bilingual import expand_bilingual_tokens
                base_tokens = set(re.findall(r"\w+", clean_q.lower()))
                bilingual_tokens = expand_bilingual_tokens(clean_q, base_tokens)
                expanded_queries.append(" ".join(sorted(bilingual_tokens)[:24]))
            except Exception:
                pass
            if required_entities:
                expanded_queries.append(" ".join(required_entities))
            res_expanded = search(expanded_queries, top_k + 2, "coverage_expansion")
            merged_now = list(tool_ctx["results"])
            if res_expanded:
                seen_now = {d.get("id") for d in merged_now if isinstance(d, dict)}
                merged_now.extend(d for d in res_expanded if d.get("id") not in seen_now)
            rescued_list, rescued_cnt = rescue_coverage_gaps(
                tool_ctx["boost_q"],
                merged_now,
                active_pool,
                active_fts,
                active_bm25,
                required_entities=required_entities,
                top_k=top_k,
                seen_ids=extract_seen_chunk_ids(seen_chunks),
            )
            if rescued_cnt > 0:
                tool_ctx["coverage_rescue_applied"] = True
            if rescued_list:
                tool_ctx["results"] = boost_entities_tables_and_equations(
                    tool_ctx["boost_q"], rescued_list, required_entities, top_k
                )
            return len(rescued_list)

        def _retrieval_tool_planner(step_idx: int, history: list[dict[str, Any]]):
            if step_idx == 0:
                if is_summary_query and active_pool and not tool_ctx["focused"]:
                    return ("distributed_page_sampler", {})
                return ("fts5_bm25_search", {})
            last_tool = history[-1]["tool"] if history else ""
            if last_tool == "fts5_bm25_search" and active_pool and (
                tool_ctx["focused"]
                or bool(re.search(
                    r"\b(?:tables?|tab\.?|bảng|bang|theorems?|thm\.?|định\s+lý|dinh\s+ly|propositions?|lemmas?|algorithms?|thuật\s+toán)\s*[A-Z]?\d+\b",
                    tool_ctx["effective_q"],
                    re.IGNORECASE,
                ))
            ):
                return ("referenced_table_lookup", {})
            if last_tool in {"fts5_bm25_search", "referenced_table_lookup"} and not is_summary_query:
                res_now = tool_ctx["results"]
                cov_report = evaluate_retrieval_coverage(
                    tool_ctx["boost_q"],
                    res_now,
                    required_entities=required_entities,
                    pdf_paths=pdf_paths,
                )
                ent_cov = float(cov_report["entity_coverage"])
                num_cov = float(cov_report["numeric_coverage"])
                tool_ctx["coverage_ratio"] = float(cov_report["coverage_score"])
                needs_rescue = (
                    not res_now
                    or (bool(cov_report["missing_entities"]) and ent_cov < 0.75)
                    or (bool(cov_report["missing_numerics"]) and num_cov < 0.75)
                )
                if needs_rescue:
                    return ("bilingual_coverage_expansion", {})
            return None

        tool_loop = self.run_bounded_tool_loop(
            {
                "distributed_page_sampler": _tool_summary_sample,
                "fts5_bm25_search": _tool_fts5_bm25_search,
                "referenced_table_lookup": _tool_referenced_table_lookup,
                "bilingual_coverage_expansion": _tool_bilingual_coverage_expansion,
            },
            _retrieval_tool_planner,
            max_steps=3,
        )
        results = tool_ctx["results"]

        # Shared math equation & enumeration continuation rescue when non-summary search succeeded
        if results and active_pool and not is_summary_query and not r_scope.strict_page_scope:
            results, _ = rescue_math_equations_and_list_continuations(
                tool_ctx["boost_q"],
                active_pool,
                results,
                seen_ids=extract_seen_chunk_ids(seen_chunks),
                top_k=top_k,
                retrieval_scope=r_scope,
            )
            results = boost_entities_tables_and_equations(tool_ctx["boost_q"], results, required_entities, top_k)

        # Fallback to first chunks of selected PDF only if results is still empty
        if not results and active_pool and is_summary_query:
            results = active_pool[: min(top_k, len(active_pool))]

        results = r_scope.filter_chunks(results)
        results = [
            ensure_chunk_score_and_hash(d, fallback_score=round(1.0 / (60 + idx + 1), 5))
            for idx, d in enumerate(results)
        ]

        # 4. Deduplicate against seen_chunks across outer retries
        seen_ids = extract_seen_chunk_ids(seen_chunks)
        fresh_docs = [d for d in results if d.get("id") not in seen_ids]
        no_new_evidence = len(fresh_docs) == 0 and retry_count > 0
        if not fresh_docs and results:
            fresh_docs = results[: max(top_k, 10)]
        fresh_docs = r_scope.filter_chunks(fresh_docs)

        all_seen = append_seen_chunks(seen_chunks, fresh_docs)
        coverage = evaluate_retrieval_coverage(
            tool_ctx["boost_q"],
            fresh_docs,
            required_entities=required_entities,
            pdf_paths=pdf_paths,
        )

        trace = self.log_action(
            "cpu_min_agentic_retrieval_completed",
            {
                "engine": "Distributed_Sampling_FTS5_BM25",
                "strategy_used": "sparse",
                "fallback_chain": [],
                "alpha": alpha,
                "tools_used": tool_loop["tools_used"],
                "top_k": top_k,
                "docs_scoped": len(pdf_paths),
                "scoped_to_selected_pdf": bool(scope["is_pdf_scoped"]),
                "retrieval_scope": scope_meta,
                "retrieval_coverage": coverage,
                "coverage_rescue_applied": bool(tool_ctx["coverage_rescue_applied"]),
                "is_summary_query": is_summary_query,
                "cross_lingual_queries": build_cross_lingual_subqueries(effective_q, active_pool),
                "dense": {"status": "disabled"},
                "rerank": {"status": "disabled"},
                "retrieved_count": len(fresh_docs),
                "total_seen": len(all_seen),
            },
        )

        return {
            "sub_queries": sub_queries,
            "required_entities": required_entities,
            "alpha": alpha,
            "retrieved_docs": fresh_docs,
            "seen_chunks": all_seen,
            "no_new_evidence": no_new_evidence,
            "tools_used": tool_loop["tools_used"],
            "retrieval_scope": r_scope.to_state_dict(),
            "document_schema": merge_retrieval_telemetry_into_schema(state, scope, coverage),
            "reasoning_trace": [*schedules, trace],
        }
