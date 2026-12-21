import asyncio
from copy import deepcopy
from functools import partial
import hashlib
import inspect
import os
import re
from pathlib import Path
from typing import Any, Callable, Optional
from langchain_core.runnables import RunnableLambda
from langgraph.graph import END, START, StateGraph

from agents.agent0_scout.node import ScoutAgent
from core.checkpoint_provenance import task_fingerprint
from core.agent_decisions import decide_for_role
from core.agent_executor import (
    AgentTaskAdapter,
    AgentTaskExecutor,
    _doc_matches_target,
    _resolve_doc_shard_paths,
    scope_document_inputs,
    scope_documents_inputs,
    InvalidTaskDependencyError,
    compute_commit_id,
)
from core.agent_protocol import (
    AgentResult,
    AgentTask,
    compact_result_summary,
    make_agent_message,
    normalize_decision_dict,
    resolve_terminal_task_status,
)
from core.citation_audit import citation_location, get_citation_audit, write_with_citation_audit
from core.comparison_plan import (
    compare_documents, comparison_schedule, get_comparison_budget, incomplete_comparison, review_comparison,
    run_coro_sync,
)
from core.config import RunConfig, agent_inference_mode, get_run_settings, use_run_config
from core.coordination import (
    decide_handoff,
    evaluate_agent_handoff,
    fact_check_accepted,
    next_handoff_budgets,
)
from core.evidence_store import EvidenceStore
from core.figure_qa import (
    add_figure_evidence, add_vision_equation_evidence, add_vision_scanned_page_evidence,
    attach_answer_figures, check_visual_answer,
    draft_visual_answer, figure_context, write_visual_answer,
)
from core.handoff_inputs import prepare_handoff_input
from core.provider_router import is_gemini_permitted
from core.research_dag import (
    build_dag_task_summaries,
    build_research_dag_plan,
    execute_document_fanout_dag,
    execute_retrieval_dag,
    mark_dag_stage_status,
    merge_parallel_branch_results,
    pending_dag_investigation_queries,
    replan_research_dag_for_gaps,
    sync_dag_manifest_from_retrieval,
)
from core.research_tasks import ResearchTask, TaskStatus
from core.retrieval_scope import RetrievalScope
from core.task_scheduler import (
    GLOBAL_PROCESS_CONCURRENCY_LIMITER,
    MAX_PER_RUN_CONCURRENT_TASKS,
    ParallelPolicy,
    TaskOutcome,
    TaskPolicy,
    TaskScheduler,
    get_default_concurrency_limiter,
    is_task_cancelled,
    raise_if_task_cancelled,
    resolve_parallel_policy,
    run_in_thread_cancellable,
)
from core.schemas import (
    RouterPlanOutput,
    VerificationResult,
    VerificationStatus,
    canonical_claim_id,
    is_pre_research_control_status,
    legacy_confidence_from_status,
    resolve_verification_status,
)
from core.state import AgentState
from core.supervisor import supervisor_planner
from core.supervisor_hub import route_from_supervisor_hub, supervisor_hub_step
from modes.registry import get_active_agents, get_agent_runners, normalize_mode, resolve_agent_modes
from utils.language import detect_corpus_language, localized_status_message, resolve_language_bundle
from utils.logger import logger


_TERMINAL_TASK_STATUS_MAP: dict[str, TaskStatus] = {
    "COMPLETED": TaskStatus.COMPLETED,
    "FAILED": TaskStatus.FAILED,
    "SKIPPED": TaskStatus.SKIPPED,
    "CANCELLED": TaskStatus.CANCELLED,
}


def _enforce_scope_on_items(items: Any, scope_raw: Any) -> list[dict[str, Any]]:
    """Enforce authoritative PR-03 RetrievalScope on chunk/source_unit lists when strict or invalid."""
    rows = [x for x in (items or []) if isinstance(x, dict)]
    scope = RetrievalScope.from_state(scope_raw)
    if scope is None:
        return rows
    if not scope.scope_valid:
        return []
    if scope.strict_page_scope or scope.document_ids or scope.document_hashes:
        return scope.filter_chunks(rows)
    return rows


def _collect_run_task_statuses(state: AgentState) -> dict[str, TaskStatus]:
    """
    Reconstruct known terminal task statuses across the current research run from Blackboard state
    (`research_dag`, `reasoning_trace`, `agent_messages`, `last_result`) so out-of-batch
    `AgentTask.dependencies` are verified against real execution history rather than silently dropped.
    Uses `resolve_terminal_task_status` so explicit terminal statuses (including Scout `blocked -> SKIPPED`)
    are distinguished cleanly from unknown/pending dependencies.
    """
    statuses: dict[str, TaskStatus] = {}

    schema = state.get("document_schema")
    if isinstance(schema, dict):
        dag = schema.get("research_dag")
        if isinstance(dag, dict):
            for node in dag.get("nodes") or []:
                if not isinstance(node, dict):
                    continue
                nid = str(node.get("id") or "").strip()
                resolved = resolve_terminal_task_status(node.get("status"))
                if nid and resolved is not None:
                    statuses[nid] = _TERMINAL_TASK_STATUS_MAP[resolved]

    for ev in state.get("reasoning_trace") or []:
        if not isinstance(ev, dict):
            continue
        for t in ev.get("tasks") or []:
            if not isinstance(t, dict):
                continue
            tid = str(t.get("id") or "").strip()
            resolved = resolve_terminal_task_status(t.get("status"))
            if tid and resolved is not None:
                statuses[tid] = _TERMINAL_TASK_STATUS_MAP[resolved]
        if ev.get("action") == "supervisor_parallel_batch_completed" and ev.get("batch_id"):
            bid = str(ev["batch_id"]).strip()
            if bid:
                statuses[bid] = TaskStatus.COMPLETED if int(ev.get("completed_tasks") or 0) > 0 else TaskStatus.FAILED

    for msg in state.get("agent_messages") or []:
        if not isinstance(msg, dict):
            continue
        tid = str(msg.get("task_id") or "").strip()
        if not tid:
            continue
        summary = msg.get("summary") if isinstance(msg.get("summary"), dict) else {}
        explicit_msg_status = resolve_terminal_task_status(summary.get("status") or msg.get("status"))
        if explicit_msg_status is not None:
            statuses[tid] = _TERMINAL_TASK_STATUS_MAP[explicit_msg_status]
            continue
        kind = str(msg.get("kind") or "").strip().lower()
        mtype = str(msg.get("message_type") or "").strip().lower()
        if kind in {"result_reported", "parallel_task_completed"} or mtype == "task_completed":
            statuses[tid] = TaskStatus.COMPLETED
        elif kind == "parallel_task_skipped" or mtype == "task_skipped":
            statuses[tid] = TaskStatus.SKIPPED
        elif kind == "parallel_task_failed" or mtype == "task_failed":
            statuses[tid] = TaskStatus.FAILED

    last_res = state.get("last_result")
    if isinstance(last_res, dict):
        resolved_lr = resolve_terminal_task_status(last_res.get("status"))
        if resolved_lr is not None:
            mapped = _TERMINAL_TASK_STATUS_MAP[resolved_lr]
            for key in ("task_id", "batch_id"):
                tid = str(last_res.get(key) or "").strip()
                if tid:
                    statuses[tid] = mapped

    return statuses


# ===================== NODE FUNCTIONS =====================

def orchestrator_router_node(
    state: AgentState,
    *,
    planner_llm_fn: Optional[Callable[[str], Any]] = None,
    execution_mode: Optional[str] = None,
) -> dict[str, Any]:
    """
    Agentic Supervisor Router Node (L3-L4):
    Phân tích query, phân loại intent + độ phức tạp (LOW/MEDIUM/HIGH),
    tách sub_queries đa bước (kết hợp LLM DAG Planner khi chế độ cho phép)
    và dựng kế hoạch ResearchPlan DAG đã kiểm chứng.
    """
    query = state.get("query", "")
    retry_count = state.get("retry_count", 0)
    evidence_gaps = state.get("evidence_gaps") or []
    chat_history = state.get("chat_history") or []

    coref = supervisor_planner.resolve_conversational_query(
        query,
        chat_history,
        existing_resolved=state.get("resolved_query") or state.get("query_with_context"),
    )
    resolved_query = coref["resolved_query"] or query
    inherited_entities = list(
        dict.fromkeys([*(state.get("inherited_entities") or []), *(coref.get("inherited_entities") or [])])
    )[:8]

    base_plan = supervisor_planner.plan_query(
        query=resolved_query,
        evidence_gaps=evidence_gaps,
        retry_count=retry_count,
    )
    if inherited_entities:
        base_plan.required_entities = list(dict.fromkeys([*base_plan.required_entities, *inherited_entities]))[:8]
        if coref.get("is_followup") and query.strip() and query.strip() not in base_plan.sub_queries:
            base_plan.sub_queries = list(dict.fromkeys([resolved_query, query.strip(), *base_plan.sub_queries]))[:4]
    plan = base_plan
    planning_source = "deterministic"

    custom_llm_fn = planner_llm_fn or state.get("planner_llm_fn")
    if callable(custom_llm_fn):
        refined = supervisor_planner.plan_query_with_llm(
            query=resolved_query,
            evidence_gaps=evidence_gaps,
            retry_count=retry_count,
            llm_fn=custom_llm_fn,
        )
        if refined is not base_plan and refined.reasoning.startswith("LLM-Refined"):
            plan = refined
            planning_source = "llm_refined"
    else:
        run_settings = get_run_settings()
        active_mode = (
            execution_mode
            or run_settings.get_inference_mode("retrieval")
            or run_settings.EXECUTION_MODE
            or "cpu_min"
        )
        has_gemini_key = bool(
            (getattr(run_settings, "GEMINI_API_KEY", "") or "").strip()
            or (getattr(run_settings, "GEMINI_API_KEYS", "") or "").strip()
        )
        pdf_paths_in_state = [p for p in (state.get("pdf_paths") or []) if p]
        high_only = bool(getattr(run_settings, "PLANNER_LLM_HIGH_COMPLEXITY_ONLY", False))
        planner_needs_llm = (
            base_plan.complexity == "HIGH"
            or len(set(pdf_paths_in_state)) >= 2
            or (not high_only and base_plan.complexity == "MEDIUM")
        )
        should_refine_gemini = (
            retry_count == 0
            and planner_needs_llm
            and is_gemini_permitted(active_mode, role="planner")
            and has_gemini_key
        )
        if should_refine_gemini:
            from core.supervisor import SUPERVISOR_PLANNER_SYSTEM_PROMPT
            from utils.llm_client import llm_client

            def _planner_llm(prompt: str) -> Any:
                with agent_inference_mode("gemini"):
                    return llm_client.generate_json(
                        prompt,
                        system_instruction=SUPERVISOR_PLANNER_SYSTEM_PROMPT,
                        temperature=0.0,
                        agent="planner",
                    )

            refined = supervisor_planner.plan_query_with_llm(
                query=resolved_query,
                evidence_gaps=evidence_gaps,
                retry_count=retry_count,
                llm_fn=_planner_llm,
            )
            if refined.reasoning.startswith("LLM-Refined"):
                plan = refined
                planning_source = "llm_refined"

        # Single-Planner consolidation: when Gemini didn't refine and Kaggle router tool is available
        # in gpu_finetune/hybrid mode, Supervisor invokes `/api/router` ONLY for HIGH-complexity queries
        # (multi-hop / multi-document comparison / synthesis) so simple/medium single-doc queries stay fast.
        if (
            planning_source == "deterministic"
            and retry_count == 0
            and base_plan.complexity == "HIGH"
            and active_mode in {"gpu_finetune", "hybrid"}
            and bool(getattr(run_settings, "REMOTE_INFERENCE_URL", ""))
        ):
            try:
                from utils.llm_client import llm_client

                router_res = llm_client.call_kaggle_specialist(
                    endpoint="api/router",
                    payload={"query": resolved_query, "adapter": "router", "max_new_tokens": 160},
                    adapter="router",
                    timeout=25.0,
                    allow_generate_fallback=False,
                )
                if isinstance(router_res, dict) and router_res:
                    lora_plan = RouterPlanOutput.from_dict(router_res, default_query=resolved_query)
                    merged_subs = list(dict.fromkeys([*lora_plan.sub_queries, *plan.sub_queries]))[:4]
                    if merged_subs:
                        plan.sub_queries = merged_subs
                    plan.alpha = lora_plan.alpha
                    plan.top_k = lora_plan.top_k
                    if lora_plan.intent:
                        plan.intent = lora_plan.intent
                    planning_source = "kaggle_router_tool"
            except Exception as exc:
                logger.warning("[Supervisor Planner] Kaggle /api/router tool fallback to deterministic plan: %s", exc)

    dag_round_index = int(state.get("dag_round_index") or 0)
    dag = build_research_dag_plan(
        plan,
        evidence_gaps=evidence_gaps,
        round_index=dag_round_index,
    )
    dag_manifest = dag.to_manifest()
    existing_schema = dict(state.get("document_schema") or {})
    existing_schema["research_dag"] = dag_manifest
    existing_schema["planner_source"] = planning_source
    req_fig_flag = getattr(plan, "requires_figure_inspection", None)
    if req_fig_flag is not None:
        existing_schema["planner_requires_figure"] = req_fig_flag

    logger.info(
        f"[Supervisor Planner] Query='{query[:70]}' | Intent={plan.intent} | "
        f"Complexity={plan.complexity} | SubQueries={len(plan.sub_queries)} | "
        f"Source={planning_source} | DAGTasks={dag_manifest['total_tasks']} | Retry={retry_count}"
    )

    intent_labels = {
        "FACTOID": "Tra cứu số liệu / Thực thể",
        "results": "Tra cứu số liệu / Thực thể",
        "COMPARISON": "So sánh đối chiếu đa tài liệu",
        "compare": "So sánh đối chiếu đa tài liệu",
        "SYNTHESIS": "Tổng quan & Phân tích chuyên sâu",
        "summarize": "Tóm tắt & Tổng quan tài liệu",
        "methodology": "Phân tích phương pháp & Kiến trúc",
        "limitation": "Đánh giá hạn chế & Thách thức",
        "academic_research": "Nghiên cứu khoa học chuyên sâu",
        "OUT_OF_DOMAIN": "Kiểm tra phạm vi dữ liệu",
    }
    intent_desc = intent_labels.get(plan.intent, plan.intent)
    trace = {
        "node": "SupervisorPlanner",
        "stage": "Thought",
        "action": f"Phân tích mục tiêu: Ý định '{intent_desc}' • Độ phức tạp '{plan.complexity}' • Tự động phân rã {len(plan.sub_queries)} sub-queries",
        "intent": plan.intent,
        "complexity": plan.complexity,
        "planning_source": planning_source,
        "sub_queries": plan.sub_queries,
        "required_entities": plan.required_entities,
        "alpha": plan.alpha,
        "top_k": plan.top_k,
        "dag_task_count": dag_manifest["total_tasks"],
        "retry_count": retry_count,
    }
    lang_bundle = resolve_language_bundle(
        query,
        explicit_answer_language=state.get("answer_language"),
        units_or_docs=state.get("source_units") or state.get("retrieved_docs"),
        existing_source_language=state.get("source_language"),
    )
    doc_scope = list(state.get("document_scope") or [])
    if not doc_scope:
        raw_paths = list(dict.fromkeys(state.get("pdf_paths") or ([state["pdf_path"]] if state.get("pdf_path") else [])))
        for rp in raw_paths:
            if isinstance(rp, str) and rp.strip():
                doc_scope.append({"path": rp.strip()})

    sup_traces: list[dict[str, Any]] = [trace]
    sup_memories: list[dict[str, Any]] = []
    try:
        from core.memory_retriever import inject_role_memories

        sup_enriched, sup_mem_tel = inject_role_memories(
            "supervisor",
            {**dict(state), "document_scope": doc_scope, "resolved_query": resolved_query},
        )
        if sup_mem_tel.get("enabled"):
            sup_memories = list(sup_enriched.get("agent_memories") or [])
            if isinstance(sup_enriched.get("document_schema"), dict):
                existing_schema["agent_memories_by_role"] = dict(
                    sup_enriched["document_schema"].get("agent_memories_by_role") or {}
                )
            sup_traces.append(
                {
                    "agent": "supervisor",
                    "action": "agent_memory_lifecycle",
                    "memories_read": int(sup_mem_tel.get("memories_read") or 0),
                    "memories_applied": int(sup_mem_tel.get("memories_applied") or 0),
                    "memories_written": 0,
                    "memory_ids_read": list(sup_mem_tel.get("memory_ids_read") or []),
                    "memory_ids_applied": list(sup_mem_tel.get("memory_ids_applied") or []),
                    "memory_ids_written": [],
                }
            )
    except Exception:
        pass

    root_scope_dict: dict[str, Any] | None = None
    try:
        from core.retrieval_scope import build_root_retrieval_scope_from_state

        root_scope = build_root_retrieval_scope_from_state(
            state, doc_scope=doc_scope, query=resolved_query
        )
        if root_scope is not None:
            root_scope_dict = root_scope.to_state_dict()
    except Exception:
        pass

    router_out: dict[str, Any] = {
        "query_language": lang_bundle["query_language"],
        "answer_language": lang_bundle["answer_language"],
        "source_language": lang_bundle["source_language"],
        "resolved_query": resolved_query,
        "query_with_context": coref["query_with_context"],
        "inherited_entities": inherited_entities,
        "document_scope": doc_scope,
        "intent": plan.intent,
        "complexity": plan.complexity,
        "sub_queries": plan.sub_queries,
        "required_entities": plan.required_entities,
        "is_numeric_query": plan.is_numeric_query,
        "is_comparative_query": plan.is_comparative_query,
        "alpha": plan.alpha,
        "top_k": plan.top_k,
        "retry_count": retry_count,
        "dag_round_index": dag_round_index,
        "handoff_budgets": dict(state.get("handoff_budgets") or {}),
        "draft_revision_needed": bool(state.get("draft_revision_needed", False)),
        "document_schema": existing_schema,
        "agent_memories": sup_memories,
        "reasoning_trace": sup_traces,
    }
    if root_scope_dict is not None:
        router_out["retrieval_scope"] = root_scope_dict
    return router_out


def _get_fallback_agents():
    global _agents
    if not _agents:
        _agents.update({"scout": ScoutAgent(), **get_active_agents()})
    return _agents


def scout_node(state: AgentState) -> dict[str, Any]:
    """Standalone node runner for Scout Agent (for unit testing and direct invocation)."""
    return _get_fallback_agents()["scout"].run(state)


def retrieval_node(state: AgentState) -> dict[str, Any]:
    """Standalone node runner for Retrieval Agent (for unit testing and direct invocation)."""
    return _get_fallback_agents()["retrieval"].run(state)


def reader_node(state: AgentState) -> dict[str, Any]:
    """Standalone node runner for Reader Agent (for unit testing and direct invocation)."""
    return _get_fallback_agents()["reader"].run(state)


def summarizer_node(state: AgentState) -> dict[str, Any]:
    """Standalone node runner for Summarizer Agent (for unit testing and direct invocation)."""
    return _get_fallback_agents()["summarizer"].run(state)


def fact_checker_node(state: AgentState) -> dict[str, Any]:
    """Standalone node runner for Fact Checker Agent (for unit testing and direct invocation)."""
    return _get_fallback_agents()["fact_checker"].run(state)


def escalation_node(state: AgentState) -> dict[str, Any]:
    """
    Escalation Node (Lối thoát an toàn):
    Khi vượt quá số vòng retry nhưng vẫn còn mệnh đề chưa kiểm chứng,
    chuyển sang Writer với cờ confidence='low' hoặc xuất báo cáo có cảnh báo rõ ràng.
    """
    return _write_escalated_report(state, _get_fallback_agents()["writer"].run)


def _banner_key_for_verification_status(status: str | None) -> str:
    """Maps canonical 5-state `VerificationStatus` to its localized status banner key."""
    key = str(status or "").strip().upper()
    if key == VerificationStatus.VERIFICATION_FAILED.value:
        return "VERIFICATION_FAILED_BANNER"
    if key == VerificationStatus.CONTRADICTED.value:
        return "CONTRADICTED_BANNER"
    if key == VerificationStatus.PARTIAL_EVIDENCE.value:
        return "PARTIAL_EVIDENCE_BANNER"
    if key == VerificationStatus.INSUFFICIENT_EVIDENCE.value:
        return "INSUFFICIENT_EVIDENCE_BANNER"
    return "LOW_CONFIDENCE_BANNER"


def apply_publication_gate(
    state: AgentState,
    *,
    is_escalation: bool = False,
) -> tuple[AgentState, dict[str, Any]]:
    """
    Hard Publication Gate enforced on ALL terminal publication paths (`writer_node`, `_writer_node`,
    `_write_escalated_report`, and `escalate_or_finalize`).
    Physically filters `verified_claims` down to ONLY `VerificationResult.verified_claim_ids`
    (excluding rejected and unverified claims) so Writer literally cannot publish unverified claims
    as verified regardless of prompt phrasing.
    """
    vr = VerificationResult.from_state(dict(state))
    policy = str(state.get("publication_policy") or "strict").strip().lower()
    if policy not in {"strict", "partial_verified"}:
        policy = "strict"

    allowed_ids = set(vr.verified_claim_ids) - set(vr.rejected_claim_ids)
    raw_verified = list(state.get("verified_claims") or [])
    filtered_verified: list[Any] = []
    blocked_claim_ids: list[str] = []
    unverified_pool: list[Any] = []

    for idx, clm in enumerate(raw_verified):
        cid = canonical_claim_id(clm, fallback_index=idx)
        if cid in allowed_ids:
            filtered_verified.append(clm)
        else:
            blocked_claim_ids.append(cid)
            unverified_pool.append(clm)

    for idx, clm in enumerate(state.get("claims") or []):
        cid = canonical_claim_id(clm, fallback_index=idx)
        if cid not in allowed_ids:
            if cid not in blocked_claim_ids:
                blocked_claim_ids.append(cid)
            unverified_pool.append(clm)

    doc_schema = dict(state.get("document_schema") or {}) if isinstance(state.get("document_schema"), dict) else {}
    dag_meta = doc_schema.get("research_dag") if isinstance(doc_schema.get("research_dag"), dict) else {}

    budget_exhausted = bool(vr.budget_exhausted or state.get("budget_exhausted") or dag_meta.get("budget_exhausted"))
    verification_incomplete = bool(
        (not vr.verification_complete)
        or state.get("verification_incomplete")
        or dag_meta.get("verification_incomplete")
    )
    research_completed = bool(
        (not verification_incomplete)
        and (not budget_exhausted)
        and (not is_escalation)
        and str(state.get("answer_status") or "").strip().upper() not in {"INSUFFICIENT_EVIDENCE", "REFUSED_BY_POLICY", "COMPARISON_INCOMPLETE"}
    )

    gated: dict[str, Any] = dict(state)
    gated["verified_claims"] = filtered_verified
    gated["unverified_claims"] = unverified_pool
    gated["budget_exhausted"] = budget_exhausted
    gated["verification_incomplete"] = verification_incomplete
    gated["research_completed"] = research_completed

    # Strict gate: when verification is incomplete AND zero verified claims exist alongside unverified claims
    # or budget exhaustion, physically prevent any unverified draft from passing as a verified report.
    blocked_unverified_draft = False
    if verification_incomplete:
        gated["confidence"] = "low"
        if not filtered_verified and (vr.unverified_claim_ids or budget_exhausted):
            blocked_unverified_draft = True
            if not str(gated.get("answer_status") or "").strip():
                gated["answer_status"] = "INSUFFICIENT_EVIDENCE"
            if policy == "strict":
                gated["answer"] = ""

    v_status, v_summary = resolve_verification_status(
        supported_count=len(filtered_verified),
        contradicted_count=len(vr.contradicted_claim_ids),
        insufficient_count=len(vr.insufficient_claim_ids),
        unverified_count=len(vr.unverified_claim_ids),
        audit_dropped_count=len(vr.audit_dropped_claim_ids),
        evidence_gap_count=len(state.get("evidence_gaps") or []),
        fact_check_label=vr.fact_check_label,
        answer_status=state.get("answer_status"),
        processing_status=state.get("processing_status"),
        verification_complete=not verification_incomplete,
        budget_exhausted=budget_exhausted,
        is_escalation=is_escalation,
        critic_action=state.get("critic_action"),
        audit_failed=vr.audit_failed,
        verification_error=vr.verification_error,
        abstention_justified=vr.abstention_justified,
        extraction_caveats=vr.extraction_caveats,
        nli_degraded_to_deterministic=bool((vr.verification_summary or {}).get("nli_degraded_to_deterministic")),
    )
    if is_pre_research_control_status(gated.get("answer_status")):
        gated["verification_status"] = None
    else:
        gated["verification_status"] = v_status.value
    gated["verification_summary"] = v_summary
    gated["confidence"] = legacy_confidence_from_status(v_status)

    vr.verification_status = v_status.value
    vr.verification_summary = v_summary

    gate_audit = {
        "node": "PublicationGate",
        "action": "publication_gate_applied",
        "policy": policy,
        "is_escalation": is_escalation,
        "allowed_claim_ids": [canonical_claim_id(c, idx) for idx, c in enumerate(filtered_verified)],
        "blocked_claim_ids": blocked_claim_ids,
        "contradicted_claim_ids": list(vr.contradicted_claim_ids),
        "insufficient_claim_ids": list(vr.insufficient_claim_ids),
        "blocked_unverified_draft": blocked_unverified_draft,
        "verification_complete": vr.verification_complete,
        "verification_incomplete": verification_incomplete,
        "budget_exhausted": budget_exhausted,
        "research_completed": research_completed,
        "verification_status": gated["verification_status"],
        "reason": vr.reason,
    }
    doc_schema["verification_result"] = vr.to_dict()
    doc_schema["publication_gate"] = gate_audit
    gated["document_schema"] = doc_schema
    return gated, gate_audit  # type: ignore[return-value]


def _write_with_citation_audit_fail_closed(
    state: AgentState,
    writer_fn: Callable[[AgentState], dict[str, Any]],
) -> tuple[dict[str, Any], bool]:
    """Run Writer through Citation Audit in strict fail-closed mode.

    If `write_with_citation_audit` raises an unexpected exception, never bypass verification
    by falling back to an unaudited writer call; instead return a deterministic
    VERIFICATION_FAILED payload with `confidence='low'`.
    """
    try:
        return write_with_citation_audit(state, writer_fn), False
    except Exception as exc:
        logger.error(f"[CitationAudit] Fail-closed abort during publication audit: {exc}")
        lang = str(state.get("answer_language") or "").strip().lower()
        msg = (
            "Unable to complete citation verification. Report cannot be published as verified."
            if lang == "en"
            else "Không thể hoàn thành việc kiểm chứng nguồn trích dẫn. Báo cáo chưa được xác minh."
        )
        banner = localized_status_message(
            "VERIFICATION_FAILED_BANNER",
            language=lang,
            query=str(state.get("query") or ""),
        )
        v_status, v_summary = resolve_verification_status(
            supported_count=0,
            contradicted_count=0,
            insufficient_count=0,
            unverified_count=len(state.get("verified_claims") or state.get("claims") or []),
            evidence_gap_count=len(state.get("evidence_gaps") or []),
            fact_check_label=state.get("fact_check_label"),
            answer_status="VERIFICATION_FAILED",
            processing_status="VERIFICATION_FAILED",
            verification_complete=False,
            budget_exhausted=bool(state.get("budget_exhausted")),
            audit_failed=True,
            verification_error=str(exc),
        )
        return (
            {
                "processing_status": "VERIFICATION_FAILED",
                "answer_status": "VERIFICATION_FAILED",
                "verification_status": v_status.value,
                "verification_summary": v_summary,
                "verification_error": str(exc),
                "confidence": "low",
                "final_report": f"{banner}\n\n{msg}",
                "answer": msg,
                "error_message": str(exc),
                "verification_incomplete": True,
                "research_completed": False,
                "reasoning_trace": [
                    {
                        "node": "CitationAudit",
                        "action": "citation_audit_failed_closed",
                        "status": "VERIFICATION_FAILED",
                        "verification_status": v_status.value,
                        "error": str(exc),
                    }
                ],
            },
            True,
        )


def _write_escalated_report(
    state: AgentState, write: Callable[[AgentState], dict[str, Any]]
) -> dict[str, Any]:
    logger.warning("[Escalation] Bằng chứng chưa đủ sau khi thẩm định. Chuyển sang Writer với độ tin cậy thấp.")
    gated_state, gate_audit = apply_publication_gate(state, is_escalation=True)
    state_copy = gated_state.copy()
    state_copy["confidence"] = "low"

    def write_or_warn(writer_state: AgentState) -> dict[str, Any]:
        try:
            return write(writer_state)
        except Exception as exc:
            lang = writer_state.get("answer_language") or "vi"
            answer = (
                "Unable to compile a source-audited report."
                if lang == "en"
                else "Chưa thể xuất báo cáo đã đối chiếu với nguồn."
            )
            v_st, v_sum = resolve_verification_status(
                supported_count=0,
                verification_complete=False,
                is_escalation=True,
                verification_error=str(exc),
                answer_status="VERIFICATION_FAILED",
                processing_status="VERIFICATION_FAILED",
            )
            return {
                "final_report": answer,
                "answer": answer,
                "answer_status": "VERIFICATION_FAILED",
                "verification_status": v_st.value,
                "verification_summary": v_sum,
                "verification_error": str(exc),
                "reasoning_trace": [
                    {
                        "node": "EscalationNode",
                        "action": "escalate_with_warning",
                        "verification_status": v_st.value,
                        "error": str(exc),
                    }
                ],
            }

    result, audit_failed = _write_with_citation_audit_fail_closed(state_copy, write_or_warn)
    final_v_status = (
        VerificationStatus.VERIFICATION_FAILED.value
        if audit_failed
        else (result.get("verification_status") or gated_state.get("verification_status") or VerificationStatus.INSUFFICIENT_EVIDENCE.value)
    )
    if final_v_status == VerificationStatus.SUPPORTED.value:
        final_v_status = VerificationStatus.PARTIAL_EVIDENCE.value
    result["verification_status"] = final_v_status
    if isinstance(result.get("verification_summary"), dict):
        result["verification_summary"]["status"] = final_v_status
        result["verification_summary"]["legacy_confidence"] = "low"
    result["confidence"] = "low"
    result["budget_exhausted"] = bool(gate_audit["budget_exhausted"])
    result["verification_incomplete"] = bool(gate_audit["verification_incomplete"] or audit_failed)
    result["research_completed"] = False
    result["document_schema"] = {
        **(gated_state.get("document_schema") or {}),
        **(result.get("document_schema") or {}),
    }
    if not audit_failed:
        banner_key = _banner_key_for_verification_status(final_v_status)
        banner = localized_status_message(
            banner_key,
            language=str(state.get("answer_language") or ""),
            query=str(state.get("query") or ""),
        )
        existing_report = str(result.get("final_report") or "")
        if not existing_report.startswith(banner):
            result["final_report"] = f"{banner}\n\n" + existing_report
    result["reasoning_trace"] = [
        *(result.get("reasoning_trace") or []),
        gate_audit,
        {
            "node": "EscalationNode",
            "action": "unresolved_review",
            "retry_count": state.get("retry_count", 0),
            "verification_status": final_v_status,
        },
    ]
    return result


def writer_node(state: AgentState) -> dict[str, Any]:
    gated_state, gate_audit = apply_publication_gate(state, is_escalation=False)
    res, audit_failed = _write_with_citation_audit_fail_closed(gated_state, _get_fallback_agents()["writer"].run)
    final_v_status = (
        VerificationStatus.VERIFICATION_FAILED.value
        if audit_failed
        else (res.get("verification_status") or gated_state.get("verification_status"))
    )
    if not is_pre_research_control_status(res.get("answer_status") or gated_state.get("answer_status")):
        res["verification_status"] = final_v_status or VerificationStatus.INSUFFICIENT_EVIDENCE.value
    if audit_failed or gate_audit["verification_incomplete"]:
        res["confidence"] = "low"
    else:
        res["confidence"] = legacy_confidence_from_status(res.get("verification_status"))
    res["budget_exhausted"] = bool(gate_audit["budget_exhausted"])
    res["verification_incomplete"] = bool(gate_audit["verification_incomplete"] or audit_failed)
    res["research_completed"] = False if audit_failed else bool(gate_audit["research_completed"])
    res["document_schema"] = {
        **(gated_state.get("document_schema") or {}),
        **(res.get("document_schema") or {}),
    }
    res["reasoning_trace"] = [*(res.get("reasoning_trace") or []), gate_audit]
    return res


# ===================== UNIFIED CONDITIONAL DISPATCH =====================

def _handoff_for(state: AgentState, role: str, key: str) -> dict[str, Any] | None:
    trace = state.get("reasoning_trace") or []
    if trace:
        last = trace[-1]
        if last.get("action") == "agent_handoff" and last.get(key) == role:
            return last
    return None


_HUB_SPECIALIST_RETURN_NODES: tuple[str, ...] = (
    "scout_node",
    "retrieval_node",
    "parallel_dispatch_node",
    "reader_node",
    "summarizer_node",
    "fact_checker_node",
    "writer_node",
)

_HUB_RETURN_TO_SUPERVISOR_NODES: frozenset[str] = frozenset({
    "orchestrator_router",
    *_HUB_SPECIALIST_RETURN_NODES,
    "comparison_review_node",
})


def dispatch_next_node(
    completed_node: str | None,
    state: AgentState,
    *,
    comparison_plan: bool = False,
    supervisor_mode: str | None = None,
) -> str:
    """
    Single unified dispatch policy shared by fresh LangGraph runs, retry loops, and checkpoint resume.
    Routes every completed node across all 6 specialist roles + Supervisor consistently in both
    `pipeline` and `hub` orchestration modes.
    """
    node = (completed_node or "").strip()
    effective_sup_mode = str(supervisor_mode or state.get("supervisor_mode") or "pipeline").strip().lower()
    if effective_sup_mode in {"hub", "hybrid_p2p"}:
        if not node:
            return "orchestrator_router"
        if node == "supervisor_node":
            return route_from_supervisor_hub(state)
        if node in {"escalation_node", END, "__end__"}:
            return END
        if effective_sup_mode == "hybrid_p2p" and node in {"reader_node", "summarizer_node", "fact_checker_node", "writer_node"}:
            p2p = state.get("peer_negotiation_outcome")
            if isinstance(p2p, dict) and p2p.get("status") == "accepted":
                sender_node = f"{p2p.get('sender')}_node"
                rec_role = str(p2p.get("recipient") or "").strip()
                if sender_node == node and rec_role in {"retrieval", "summarizer"}:
                    return f"{rec_role}_node"
        if node in _HUB_RETURN_TO_SUPERVISOR_NODES:
            return "supervisor_node"
        return "orchestrator_router"

    if not node:
        return "orchestrator_router"
    if node == "orchestrator_router":
        request = _handoff_for(state, "supervisor", "sender")
        return f"{request['recipient']}_node" if request else "scout_node"
    if node == "scout_node":
        trace = state.get("reasoning_trace") or []
        if trace and trace[-1].get("action") in {
            "discovery_clarify", "discovery_rejected", "discovery_failed", "download_failed", "waiting_for_document",
        }:
            return END
        request = _handoff_for(state, "scout", "sender")
        return f"{request['recipient']}_node" if request else "retrieval_node"
    if node == "retrieval_node":
        from core.retrieval_scope import is_invalid_retrieval_scope

        if is_invalid_retrieval_scope(state) and not (state.get("retrieved_docs") or []):
            return "writer_node"
        request = _handoff_for(state, "retrieval", "sender")
        if request:
            return f"{request['recipient']}_node"
        if comparison_plan:
            schedule = comparison_schedule(state.get("reasoning_trace") or [])
            if schedule is not None:
                return "comparison_review_node" if schedule["status"] == "COMPLETED" else END
        return "reader_node"
    if node == "reader_node":
        if comparison_plan:
            schedule = comparison_schedule(state.get("reasoning_trace") or [])
            if schedule is not None:
                return "comparison_review_node" if schedule["status"] == "COMPLETED" else END
        request = _handoff_for(state, "reader", "sender")
        return f"{request['recipient']}_node" if request else "summarizer_node"
    if node == "summarizer_node":
        request = _handoff_for(state, "summarizer", "sender")
        return f"{request['recipient']}_node" if request else "fact_checker_node"
    if node == "fact_checker_node":
        request = _handoff_for(state, "fact_checker", "sender")
        if request:
            return f"{request['recipient']}_node"
        if figure_context(state).get("explicit") and not state.get("rejected_claims"):
            return "writer_node"
        return "writer_node" if fact_check_accepted(state) else "escalation_node"
    if node == "comparison_review_node":
        trace = state.get("reasoning_trace") or []
        last = trace[-1] if trace else {}
        if last.get("action") != "agent_handoff":
            return END
        return "comparison_review_node" if last.get("recipient") == "summarizer" else f"{last['recipient']}_node"
    if node == "writer_node":
        request = _handoff_for(state, "writer", "sender")
        return f"{request['recipient']}_node" if request else END
    if node in {"escalation_node", END, "__end__"}:
        return END
    return "orchestrator_router"


def route_after_router(state: AgentState) -> str:
    return dispatch_next_node("orchestrator_router", state)


def route_after_scout(state: AgentState) -> str:
    return dispatch_next_node("scout_node", state)


def route_after_retrieval(state: AgentState) -> str:
    return dispatch_next_node("retrieval_node", state)


def route_after_reader(state: AgentState) -> str:
    return dispatch_next_node("reader_node", state)


def route_after_summarizer(state: AgentState) -> str:
    return dispatch_next_node("summarizer_node", state)


def route_after_fact_check(state: AgentState) -> str:
    return dispatch_next_node("fact_checker_node", state)


def route_after_writer(state: AgentState) -> str:
    return dispatch_next_node("writer_node", state)


def resolve_next_node_after_checkpoint(
    completed_node: str | None,
    state: AgentState,
    *,
    comparison_plan: bool = False,
    supervisor_mode: str | None = None,
) -> str:
    """Resolve the exact successor node to execute when resuming after `completed_node`."""
    return dispatch_next_node(
        completed_node,
        state,
        comparison_plan=comparison_plan,
        supervisor_mode=supervisor_mode,
    )


_agents: dict[str, Any] = {}


def build_research_rag_graph(
    mode: Optional[str] = None, *, run_config: RunConfig | None = None, auto_scout: bool = True,
    allow_scout_handoff: Optional[bool] = None,
    parallel_retrieval: bool | None = False,
    parallel_policy: ParallelPolicy | str | None = None,
    comparison_plan: bool = False,
    planner_llm_fn: Optional[Callable[[str], Any]] = None,
    arbiter_llm_fn: Optional[Callable[[str], Any]] = None,
    specialist_planner_fn: Optional[Callable[..., Any]] = None,
    enable_specialist_llm_planner: Optional[bool] = None,
    enable_peer_negotiation: Optional[bool] = None,
    start_at_node: Optional[str] = None,
    enable_reader_handoff: bool = True,
    supervisor_mode: Optional[str] = None,
    disabled_agent_handoffs: Optional[list[str]] = None,
):
    """Build a run-local team supporting `hub` (default Hub-and-Spoke), `hybrid_p2p` (bounded P2P + Hub), and `pipeline` (baseline)."""
    resolved_par_policy = resolve_parallel_policy(parallel_retrieval, parallel_policy)
    effective_parallel_enabled = resolved_par_policy != ParallelPolicy.DISABLED
    run_config = run_config or RunConfig.capture()
    effective_supervisor_mode = str(
        supervisor_mode
        if supervisor_mode is not None
        else (getattr(run_config, "SUPERVISOR_MODE", "hub") or "hub")
    ).strip().lower()
    if effective_supervisor_mode not in {"hub", "hybrid_p2p", "pipeline"}:
        effective_supervisor_mode = "hub"
    p2p_enabled = (effective_supervisor_mode == "hybrid_p2p") or bool(enable_peer_negotiation)
    hub_mode = effective_supervisor_mode != "pipeline"
    effective_llm_planner_enabled = (
        bool(enable_specialist_llm_planner)
        if enable_specialist_llm_planner is not None
        else bool(getattr(run_config, "ENABLE_SPECIALIST_LLM_PLANNER", True))
    )
    graph_disabled_handoffs = [
        str(r).strip().lower()
        for r in (disabled_agent_handoffs or [])
        if isinstance(r, str) and r.strip()
    ]
    with use_run_config(run_config):
        run_agents = get_agent_runners(mode)
        reader_mode = normalize_mode(mode or run_config.get_agent_mode("reader") or run_config.EXECUTION_MODE)
        scout = ScoutAgent(auto_scout=auto_scout)
        scout_mode = normalize_mode(mode or run_config.EXECUTION_MODE)

        _DOC_SCOPED_QUERY_RE = re.compile(
            r"(?:"
            r"\b(?:in\s+(?:this|the)\s+(?:paper|document|article|study|pdf|report)|"
            r"according\s+to\s+(?:this|the)\s+(?:paper|document|table|figure)|"
            r"the\s+authors?\s+(?:report|state|claim|show))\b|"
            r"(?:trong\s+(?:bài\s+báo|tài\s+liệu|nghiên\s+cứu|báo\s+cáo)|"
            r"(?:bài\s+báo|tài\s+liệu|nghiên\s+cứu)\s+(?:này|trên|được\s+cung\s+cấp)|"
            r"nhóm\s+tác\s+giả\s+(?:báo\s+cáo|trình\s+bày|nêu|đề\s+cập))"
            r")",
            re.IGNORECASE,
        )

        def _effective_scout_handoff_allowed(state_like: dict[str, Any]) -> bool:
            if allow_scout_handoff is not None:
                return bool(allow_scout_handoff)
            if state_like.get("allow_scout_handoff") is not None:
                return bool(state_like.get("allow_scout_handoff"))
            if not auto_scout:
                return False
            # When the user explicitly scopes the question to the attached paper/document
            # (e.g. "Trong bài báo X, nhóm tác giả báo cáo..." or "In this paper..."),
            # keep evidence strictly scoped to the attached PDF(s) rather than fetching other papers.
            attached = state_like.get("pdf_paths") or ([state_like.get("pdf_path")] if state_like.get("pdf_path") else [])
            if any(isinstance(p, str) and p.strip() and os.path.isfile(p) for p in attached):
                q_str = str(state_like.get("query") or "")
                if _DOC_SCOPED_QUERY_RE.search(q_str):
                    return False
            return True
        agent_modes = resolve_agent_modes(run_config, mode)
        pilot_enabled = effective_parallel_enabled and agent_modes["retrieval"] == "cpu_min"
        is_cpu_min_team = set(agent_modes.values()) == {"cpu_min"}
        comparison_enabled = bool(comparison_plan)
    if comparison_enabled:
        from modes.cpu_min.reader import read_comparison_document

    def _read_comparison_generic(query: str, path: str, ranking: list[dict[str, Any]]) -> dict[str, Any]:
        from core.citation_audit import evidence_quote
        from core.state import compute_context_hash
        ranked_locs = {citation_location(chunk) for chunk in ranking if citation_location(chunk)}
        ranked_ids = {chunk.get("id") for chunk in ranking if chunk.get("id")}
        result = run_agents["reader"]({
            "query": query, "pdf_path": path, "pdf_paths": [path], "retrieved_docs": ranking,
        })
        units = []
        for unit in result.get("source_units") or []:
            location = citation_location(unit)
            text = evidence_quote(unit)
            if not location or not text.strip() or location not in ranked_locs:
                continue
            if unit.get("id") not in ranked_ids and not str(unit.get("id") or "").startswith("table_"):
                continue
            unit_hash = unit.get("context_hash") or compute_context_hash(text, *location)
            units.append({**unit, "context_hash": unit_hash, "source_path": path})
        if not units:
            raise ValueError("Reader returned no traceable evidence from the selected document.")
        return {**result, "source_units": units}

    def _accepts_kwarg(fn: Callable[..., Any], kwarg: str) -> bool:
        try:
            params = inspect.signature(fn).parameters
            return kwarg in params or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
        except (TypeError, ValueError):
            return False

    def run_comparison_step(role, inputs, plan, previous):
        from core.retrieval_scope import (
            RetrievalScope,
            is_invalid_retrieval_scope,
            merge_parallel_retrieval_scopes,
        )

        use_cpu_min_reader = is_cpu_min_team and _accepts_kwarg(run_agents["reader"], "allow_pdf_fallback")
        reader = (
            partial(read_comparison_document, run_agents["reader"], inputs.get("query", ""))
            if use_cpu_min_reader
            else partial(_read_comparison_generic, inputs.get("query", ""))
        )
        top_k = max(len(plan.paths), min(int(inputs.get("top_k") or 8), 10))
        if role == "retrieval":
            if is_cpu_min_team and _accepts_kwarg(run_agents[role], "comparison"):
                update = run_agents[role](inputs, comparison=plan, comparison_reader=reader)
            else:
                per_doc_k = max(2, min(top_k, 8))
                branch_scopes: list[RetrievalScope] = []
                branch_traces: list[dict[str, Any]] = []

                def rank_single_doc(path: str) -> list[dict[str, Any]]:
                    res = run_agents["retrieval"]({
                        **inputs,
                        "pdf_path": path,
                        "pdf_paths": [path],
                        "top_k": per_doc_k,
                    })
                    sc = RetrievalScope.from_state(res.get("retrieval_scope"))
                    if sc is not None:
                        branch_scopes.append(sc)
                    for ev in (res.get("reasoning_trace") or []):
                        if isinstance(ev, dict):
                            branch_traces.append(ev)
                    ranking = _enforce_scope_on_items(res.get("retrieved_docs"), inputs.get("retrieval_scope"))
                    return _enforce_scope_on_items(ranking, sc)

                update = run_coro_sync(compare_documents(
                    plan, rank_single_doc, reader, top_k,
                    retry_count=inputs.get("retry_count", 0), read_only=False,
                ))
                if branch_scopes:
                    merged_comp_scope = merge_parallel_retrieval_scopes(
                        RetrievalScope.from_state(inputs.get("retrieval_scope")),
                        branch_scopes,
                    )
                    update["retrieval_scope"] = merged_comp_scope.to_state_dict()
                    if not merged_comp_scope.scope_valid:
                        return {
                            "retrieved_docs": [],
                            "source_units": [],
                            "seen_chunks": [],
                            "no_new_evidence": True,
                            "tools_used": ["retrieval_scope_guard"],
                            "retrieval_scope": merged_comp_scope.to_state_dict(),
                            "answer_status": merged_comp_scope.expected_answer_status(),
                            "answer": merged_comp_scope.format_user_message(
                                language=str(inputs.get("answer_language") or "")
                            ),
                            "reasoning_trace": [
                                *branch_traces,
                                {
                                    "agent": role,
                                    "action": "comparison_retrieval_scope_invalid",
                                    "reason": merged_comp_scope.scope_error_code,
                                },
                            ],
                        }
        else:
            source_by_path = dict(zip(plan.paths, previous["required_sources"], strict=True))

            def reuse_ranking(path):
                return [chunk for chunk in inputs.get("retrieved_docs") or [] if chunk.get("doc_id") == source_by_path[path]]

            update = run_coro_sync(compare_documents(
                plan, reuse_ranking, reader, top_k,
                retry_count=inputs.get("retry_count", 0), read_only=True,
            ))
        if is_invalid_retrieval_scope(update) and not (update.get("retrieved_docs") or []):
            if not isinstance(update.get("reasoning_trace"), list) or not update["reasoning_trace"]:
                update = {
                    **update,
                    "reasoning_trace": [
                        {
                            "agent": role,
                            "action": "comparison_retrieval_scope_invalid",
                            "status": update.get("answer_status"),
                        }
                    ],
                }
            return update
        sched = comparison_schedule(update.get("reasoning_trace") or [])
        if isinstance(sched, dict) and sched.get("status") == "COMPLETED":
            budget = get_comparison_budget()
            if budget:
                budget.remaining()
            update = add_figure_evidence(inputs, update, reader_mode)
            update = add_vision_scanned_page_evidence(inputs, update, reader_mode)
            update = add_vision_equation_evidence(inputs, update, reader_mode)
        return update

    def _path_identity(raw_path: str) -> tuple[str, str | None]:
        try:
            resolved = os.path.normcase(str(Path(raw_path).resolve()))
        except Exception:
            resolved = os.path.normcase(os.path.abspath(str(raw_path)))
        digest: str | None = None
        try:
            if os.path.isfile(raw_path):
                h = hashlib.sha256()
                with open(raw_path, "rb") as fh:
                    for block in iter(lambda: fh.read(65536), b""):
                        h.update(block)
                digest = h.hexdigest()
        except OSError:
            digest = None
        return resolved, digest

    def _active_task_for(state: AgentState, role: str) -> AgentTask | None:
        pending = state.get("pending_tasks") or []
        if pending and isinstance(pending[0], dict) and pending[0].get("role") == role:
            return AgentTask.from_dict(pending[0])
        return None

    def _resolve_role_planner_fn(role: str) -> Callable[[str], Any] | None:
        if specialist_planner_fn is not None:
            try:
                sig_p = inspect.signature(specialist_planner_fn).parameters
                if len(sig_p) >= 2:
                    return partial(specialist_planner_fn, role)
            except (TypeError, ValueError):
                pass
            return specialist_planner_fn
        if effective_llm_planner_enabled:
            from core.agent_decisions import make_role_specialist_planner_fn

            role_mode = agent_modes.get(role) or mode or getattr(run_config, "EXECUTION_MODE", "cpu_min")
            return make_role_specialist_planner_fn(
                role,
                mode=role_mode,
                enable_llm_planner=effective_llm_planner_enabled,
            )
        return None

    def _attach_protocol_envelope(
        role: str,
        state: AgentState,
        update: dict[str, Any],
        task: AgentTask | None,
        *,
        explicit_decision: Any = None,
        batch_id: str | None = None,
        child_task_ids: tuple[str, ...] = (),
        summary_extra: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Wrap specialist update with mandatory `AgentDecision`, compact `AgentResult`, and blackboard message."""
        merged_for_decide = {
            **state,
            "allow_scout_handoff": _effective_scout_handoff_allowed(state),
            "enable_reader_handoff": False if (not enable_reader_handoff or state.get("enable_reader_handoff") is False) else True,
        }
        decision = (
            explicit_decision
            if explicit_decision is not None
            else decide_for_role(
                role,
                merged_for_decide,
                update,
                task.to_dict() if task else None,
                specialist_planner_fn=_resolve_role_planner_fn(role),
            )
        )
        round_idx = int(update.get("retry_count") if update.get("retry_count") is not None else (state.get("retry_count") or 0))
        dec_dict = normalize_decision_dict(
            role,
            decision,
            round_index=round_idx,
            task_id=task.task_id if task else None,
        )
        summary = compact_result_summary(role, state, update)
        if summary_extra:
            summary = {**summary, **summary_extra}
        raw_tools = update.get("tools_used")
        tools_used = tuple(str(t) for t in raw_tools if isinstance(t, str) and t.strip()) if isinstance(raw_tools, (list, tuple)) else ()
        parent_tid = task.parent_task_id if task else None
        corr_id = (task.correlation_id if task else None) or (task.task_id if task else None)
        active_run_id = str(state.get("run_id") or (task.run_id if task else "") or "").strip() or None
        raw_update_status = str(update.get("status") or "").strip().lower()
        raw_task_status = str(task.status or "").strip().lower() if task is not None else ""
        if raw_update_status:
            resolved_result_status = raw_update_status
        elif raw_task_status in {"failed", "insufficient", "blocked", "cancelled"}:
            resolved_result_status = raw_task_status
        else:
            resolved_result_status = str(dec_dict.get("status") or "completed").strip().lower()
        result_obj = AgentResult(
            role=role,
            status=resolved_result_status,
            decision=dec_dict,
            task_id=task.task_id if task else None,
            parent_task_id=parent_tid,
            correlation_id=corr_id,
            run_id=active_run_id,
            batch_id=batch_id,
            child_task_ids=child_task_ids,
            summary=summary,
            tools_used=tools_used,
            round_index=round_idx,
        )
        msg_kind = "decision_proposed" if dec_dict.get("action") not in {"proceed", ""} else "result_reported"
        msg = make_agent_message(
            sender=role,
            recipient="supervisor" if hub_mode else str(dec_dict.get("target_agent") or "supervisor"),
            kind=msg_kind,
            action=str(dec_dict.get("action") or "proceed"),
            reason=str(dec_dict.get("reason") or ""),
            task_id=task.task_id if task else None,
            parent_task_id=parent_tid,
            correlation_id=corr_id,
            run_id=active_run_id,
            focus=(dec_dict.get("parameters") or {}).get("focus") if isinstance(dec_dict.get("parameters"), dict) else (),
            summary=summary,
            round_index=round_idx,
        )
        existing_msgs = list(update.get("agent_messages") or [])
        existing_msgs.append(msg)
        wrapped = {
            **update,
            "last_result": result_obj.to_dict(),
            "agent_messages": existing_msgs,
            "peer_negotiation_outcome": None,
        }

        # Phase 5C: Bounded Peer-to-Peer Negotiation (`hybrid_p2p` / `enable_peer_negotiation`)
        target_agent = str(dec_dict.get("target_agent") or "").strip().lower()
        dec_action = str(dec_dict.get("action") or "proceed").strip()
        if (
            p2p_enabled
            and hub_mode
            and role in {"reader", "summarizer", "fact_checker", "writer"}
            and dec_action not in {"proceed", "escalate_or_finalize", ""}
            and target_agent in {"retrieval", "summarizer"}
        ):
            from core.peer_negotiation import negotiate_peer_handoff

            raw_focus = (dec_dict.get("parameters") or {}).get("focus") if isinstance(dec_dict.get("parameters"), dict) else ()
            focus_tuple = tuple(str(f) for f in (raw_focus or ()) if str(f).strip())
            p2p_outcome = negotiate_peer_handoff(
                role,
                target_agent,
                state,
                update,
                reason=str(dec_dict.get("reason") or dec_action),
                focus=focus_tuple,
                decision=dec_dict,
            )
            if p2p_outcome is not None:
                p2p_trace = list(wrapped.get("reasoning_trace") or [])
                p2p_trace.extend(p2p_outcome.trace_events)
                wrapped["agent_messages"] = [*existing_msgs, *p2p_outcome.agent_messages]
                wrapped["peer_negotiation_outcome"] = p2p_outcome.to_dict()
                if p2p_outcome.status == "accepted":
                    next_retry = int(state.get("retry_count") or 0) + 1
                    approval = p2p_outcome.trace_events[0]
                    wrapped["handoff_budgets"] = next_handoff_budgets(
                        state.get("handoff_budgets"), approval["budget_category"], fallback_total=next_retry - 1,
                    )
                    wrapped["peer_negotiation_outcome"]["policy_signature"] = approval["signature"]
                    wrapped["retry_count"] = next_retry
                    wrapped["peer_negotiation_rounds"] = int(state.get("peer_negotiation_rounds") or 0) + 1
                    if p2p_outcome.agreed_focus:
                        wrapped["sub_queries"] = list(p2p_outcome.agreed_focus)
                    elif p2p_outcome.agreed_query:
                        wrapped["sub_queries"] = [p2p_outcome.agreed_query]
                    if role in {"summarizer", "fact_checker", "writer"}:
                        wrapped["draft_revision_needed"] = True
                    p2p_trace.append({
                        "action": "peer_handoff_executed",
                        "agent": role,
                        "sender": role,
                        "recipient": target_agent,
                        "offer_id": p2p_outcome.offer.offer_id,
                        "signature": p2p_outcome.offer.signature(),
                        "agreed_query": p2p_outcome.agreed_query,
                        "candidate_pages": list(p2p_outcome.candidate_pages),
                        "candidate_locations": [list(v) for v in p2p_outcome.candidate_locations],
                        "retry_count": next_retry,
                    })
                    p2p_trace.append({
                        "action": "agent_handoff",
                        "sender": role,
                        "recipient": target_agent,
                        "reason": f"peer_accepted:{p2p_outcome.offer.offer_id}",
                        "focus": list(p2p_outcome.agreed_focus or (p2p_outcome.agreed_query,)),
                        "signature": approval["signature"],
                        "offer_id": p2p_outcome.offer.offer_id,
                        "retry_count": next_retry,
                        "peer_direct": True,
                    })
                wrapped["reasoning_trace"] = p2p_trace
        if role == "scout" and isinstance(wrapped.get("reasoning_trace"), list):
            state_run_id = str(state.get("run_id") or "").strip() or None
            stamped_trace: list[Any] = []
            for ev in wrapped["reasoning_trace"]:
                if isinstance(ev, dict):
                    ev_copy = dict(ev)
                    ev_copy.setdefault("round_index", round_idx)
                    if task and task.task_id:
                        ev_copy.setdefault("task_id", task.task_id)
                    if corr_id:
                        ev_copy.setdefault("correlation_id", corr_id)
                    if state_run_id:
                        ev_copy.setdefault("run_id", state_run_id)
                    stamped_trace.append(ev_copy)
                else:
                    stamped_trace.append(ev)
            wrapped["reasoning_trace"] = stamped_trace
        if hub_mode:
            wrapped["pending_tasks"] = []
        return wrapped

    def _run_scout(state: AgentState) -> dict[str, Any]:
        task = _active_task_for(state, "scout") if hub_mode else None
        request = (task.to_handoff_request() if task else None) or _handoff_for(state, "scout", "recipient")
        if not request:
            base_out = scout.run(state)
            if state.get("retrieval_scope") and (base_out.get("pdf_paths") or base_out.get("pdf_path") or base_out.get("document_scope") or base_out.get("discovered_documents")):
                from core.retrieval_scope import expand_scope_for_scout_documents

                widened = expand_scope_for_scout_documents(
                    state.get("retrieval_scope"),
                    new_paths=[*(base_out.get("pdf_paths") or []), base_out.get("pdf_path")],
                    new_documents=[*(base_out.get("document_scope") or []), *(base_out.get("discovered_documents") or [])],
                )
                if widened is not None:
                    base_out = {**base_out, "retrieval_scope": widened}
            return _attach_protocol_envelope("scout", state, base_out, task)
        existing_paths = list(dict.fromkeys(
            state.get("pdf_paths") or ([state["pdf_path"]] if state.get("pdf_path") else [])
        ))
        focus = [item for item in request.get("focus") or [] if isinstance(item, str) and item.strip()]
        discovery_query = focus[0] if focus else state.get("query", "")
        discovery_state = {**state, "query": discovery_query, "pdf_path": None, "pdf_paths": []}
        active_scout = scout if (scout.auto_scout or not _effective_scout_handoff_allowed(state)) else ScoutAgent(auto_scout=True)
        update = active_scout.run(discovery_state)
        receipt = {
            "action": "agent_handoff_received",
            "agent": "scout",
            "sender": request["sender"],
            "recipient": "scout",
            "reason": request["reason"],
            "signature": request.get("signature"),
            "retry_count": request.get("retry_count", int(state.get("retry_count") or 0)),
        }
        if request.get("decision_id"):
            receipt["decision_id"] = request["decision_id"]
        if request.get("task_id"):
            receipt["task_id"] = request["task_id"]
        candidate_paths = list(dict.fromkeys(
            p for p in (update.get("pdf_paths") or ([update["pdf_path"]] if update.get("pdf_path") else []))
            if isinstance(p, str) and p.strip()
        ))
        seen_resolved: set[str] = set()
        seen_hashes: set[str] = set()
        for existing in existing_paths:
            res_path, file_hash = _path_identity(existing)
            seen_resolved.add(res_path)
            if file_hash:
                seen_hashes.add(file_hash)
        truly_new_paths: list[str] = []
        for candidate in candidate_paths:
            res_path, file_hash = _path_identity(candidate)
            if res_path in seen_resolved or (file_hash and file_hash in seen_hashes):
                continue
            seen_resolved.add(res_path)
            if file_hash:
                seen_hashes.add(file_hash)
            truly_new_paths.append(candidate)

        merged_paths = [*existing_paths, *truly_new_paths]
        outcome_event = {
            "action": "handoff_outcome_recorded",
            "agent": "scout",
            "sender": request["sender"],
            "recipient": "scout",
            "signature": request.get("signature"),
            "decision_id": request.get("decision_id"),
            "task_id": request.get("task_id"),
            "outcome_status": "discovered_new_documents" if truly_new_paths else "no_new_documents",
            "new_documents_count": len(truly_new_paths),
        }
        trace = [
            receipt,
            *(update.get("reasoning_trace") or []),
            outcome_event,
        ]
        if truly_new_paths and merged_paths:
            out = {
                **update,
                "pdf_path": merged_paths[0],
                "pdf_paths": merged_paths,
                "no_new_evidence": False,
                "agent_decision": None,
                "reasoning_trace": trace,
            }
            if state.get("retrieval_scope"):
                from core.retrieval_scope import expand_scope_for_scout_documents

                widened = expand_scope_for_scout_documents(
                    state.get("retrieval_scope"),
                    new_paths=merged_paths,
                    new_documents=[*(update.get("document_scope") or []), *(update.get("discovered_documents") or [])],
                )
                if widened is not None:
                    out["retrieval_scope"] = widened
            return _attach_protocol_envelope("scout", state, out, task)
        if not existing_paths and update.get("answer_status"):
            out = {
                **update,
                "pdf_path": None,
                "pdf_paths": [],
                "no_new_evidence": True,
                "agent_decision": None,
                "reasoning_trace": [receipt, *(update.get("reasoning_trace") or [])],
            }
            return _attach_protocol_envelope("scout", state, out, task)
        # If discovery found no genuinely new PDF, preserve existing paths and mark no_new_evidence=True
        out = {
            "pdf_path": existing_paths[0] if existing_paths else None,
            "pdf_paths": existing_paths,
            "no_new_evidence": True,
            "agent_decision": None,
            "reasoning_trace": trace,
        }
        return _attach_protocol_envelope("scout", state, out, task)

    def run_specialist(role: str, state: AgentState, *, inline_handoff: bool | None = None) -> dict[str, Any]:
        use_inline_handoff = (not hub_mode) if inline_handoff is None else bool(inline_handoff)
        task = _active_task_for(state, role) if hub_mode else None
        signature = task_fingerprint(task, state, run_config, mode) if task is not None else None
        if hub_mode and task is not None:
            committed_map = state.get("committed_task_commits")
            if isinstance(committed_map, dict):
                existing_commit = committed_map.get(task.task_id)
                if (isinstance(existing_commit, dict) and existing_commit.get("commit_id")
                        and existing_commit.get("input_fingerprint") == signature
                        and str(existing_commit.get("status", "COMPLETED")).upper() == "COMPLETED"):
                    cached_out = dict(existing_commit.get("output") or {})
                    cached_res = existing_commit.get("agent_result")
                    cached_out["pending_tasks"] = []
                    cached_out["committed_task_commits"] = dict(committed_map)
                    if isinstance(cached_res, dict):
                        cached_out["last_result"] = dict(cached_res)
                    cached_out["reasoning_trace"] = [
                        {
                            "agent": role,
                            "action": "committed_task_skipped_on_resume",
                            "task_id": task.task_id,
                            "commit_id": existing_commit["commit_id"],
                        }
                    ]
                    return cached_out
        request = (task.to_handoff_request() if task else None) or _handoff_for(state, role, "recipient")
        inputs = prepare_handoff_input(state, request) if request else deepcopy(state)
        role_mem_tel: dict[str, Any] = {"enabled": False}
        try:
            from core.memory_retriever import inject_role_memories

            inputs, role_mem_tel = inject_role_memories(role, inputs)
        except Exception:
            role_mem_tel = {"enabled": False}
        if task is not None and isinstance(task.metadata, dict):
            shard_paths = _resolve_doc_shard_paths(task.metadata, inputs)
            if shard_paths is not None:
                inputs = scope_documents_inputs(inputs, shard_paths, fail_closed=True)
            else:
                t_doc = str(task.metadata.get("target_doc_id") or task.metadata.get("target_pdf") or "").strip()
                if t_doc:
                    inputs = scope_document_inputs(inputs, t_doc, fail_closed=(role == "retrieval"))
            t_query = str(task.metadata.get("target_query") or "").strip()
            if t_query:
                existing_subs = [
                    q.strip()
                    for q in (inputs.get("sub_queries") or [])
                    if isinstance(q, str) and q.strip()
                ]
                inputs = {
                    **inputs,
                    "query": t_query,
                    "sub_queries": list(dict.fromkeys([t_query, *existing_subs])),
                }
        if role == "reader":
            active_scope_in = inputs.get("retrieval_scope") or state.get("retrieval_scope")
            if active_scope_in:
                inputs = {
                    **inputs,
                    "retrieved_docs": _enforce_scope_on_items(inputs.get("retrieved_docs"), active_scope_in),
                    "seen_chunks": _enforce_scope_on_items(inputs.get("seen_chunks"), active_scope_in),
                    "source_units": _enforce_scope_on_items(inputs.get("source_units"), active_scope_in),
                }
            if not enable_reader_handoff or state.get("enable_reader_handoff") is False:
                inputs = {**inputs, "enable_reader_handoff": False}
        existing_schema = dict(inputs.get("document_schema") or state.get("document_schema") or {})
        dag_manifest = existing_schema.get("research_dag") if isinstance(existing_schema.get("research_dag"), dict) else None
        current_dag_round = int(
            state.get("dag_round_index")
            if state.get("dag_round_index") is not None
            else (dag_manifest.get("round_index", 0) if isinstance(dag_manifest, dict) else 0)
        )
        is_targeted_proposal_task = bool(
            task is not None
            and isinstance(task.metadata, dict)
            and task.metadata.get("proposal_id")
            and (task.metadata.get("target_query") or task.metadata.get("target_doc_id") or task.metadata.get("target_pdf"))
        )
        gap_queries = (
            pending_dag_investigation_queries(dag_manifest)
            if role == "retrieval" and current_dag_round > 0 and not is_targeted_proposal_task
            else []
        )
        if gap_queries:
            merged_sub_queries = list(dict.fromkeys([
                *gap_queries,
                *(q.strip() for q in (inputs.get("sub_queries") or []) if isinstance(q, str) and q.strip()),
            ]))
            inputs = {**inputs, "sub_queries": merged_sub_queries}

        visual = figure_context(inputs).get("explicit", False)
        previous = comparison_schedule(state.get("reasoning_trace") or []) if comparison_enabled and role == "reader" else None
        comparison = (
            supervisor_planner.plan_document_comparison(inputs)
            if comparison_enabled and (role == "retrieval" or (previous and request)) else None
        )
        dag_trace: dict[str, Any] | None = None
        retrieval_budget_blocked = False
        _dag_budget = (
            dag_manifest.get("budget")
            if isinstance(dag_manifest, dict) and isinstance(dag_manifest.get("budget"), dict)
            else {}
        )
        _has_explicit_budget = isinstance(dag_manifest, dict) and (
            "budget" in dag_manifest or "max_tasks" in _dag_budget
        )
        _dag_nodes = dag_manifest.get("nodes") if isinstance(dag_manifest, dict) and isinstance(dag_manifest.get("nodes"), list) else []
        _has_pending_investigate = any(
            isinstance(n, dict)
            and n.get("kind") in {"investigate", "gap_investigate"}
            and str(n.get("status") or "PENDING") == "PENDING"
            for n in _dag_nodes
        )
        _rem_dag_budget: int | None = (
            max(0, int(_dag_budget.get("max_tasks", 16) or 16) - int(dag_manifest.get("total_tasks", 0) or 0))
            if _has_explicit_budget
            else None
        )
        _is_dag_budget_exhausted = bool(
            state.get("budget_exhausted")
            or (dag_manifest.get("budget_exhausted") if isinstance(dag_manifest, dict) else False)
            or (_rem_dag_budget is not None and _rem_dag_budget <= 0 and not _has_pending_investigate)
        )
        # Single-authority branching invariant: when Supervisor Hub explicitly dispatched a single
        # sequential retrieval task (rather than `parallel_dispatch_node`), OR when remaining DAG
        # budget < 2 / exhausted, `retrieval_node` MUST NOT secretly fan out a second parallel batch.
        _allow_inner_parallel = bool(
            (effective_parallel_enabled or bool(gap_queries))
            and not is_targeted_proposal_task
            and not _is_dag_budget_exhausted
            and (_rem_dag_budget is None or _rem_dag_budget >= 2)
            and not (hub_mode and task is not None and not gap_queries)
        )
        if visual and role == "summarizer":
            update = draft_visual_answer(inputs, mode=agent_modes["summarizer"])
        elif visual and role == "fact_checker":
            update = check_visual_answer(inputs)
        elif comparison is not None:
            update = run_comparison_step(role, inputs, comparison, previous)
        elif role == "retrieval" and _is_dag_budget_exhausted:
            retrieval_budget_blocked = True
            blocked_schema = dict(existing_schema)
            if isinstance(dag_manifest, dict):
                blocked_schema["research_dag"] = {**dag_manifest, "budget_exhausted": True}
            update = {
                "retrieved_docs": [],
                "status": "blocked",
                "reason": "dag_task_budget_exhausted",
                "budget_exhausted": True,
                "no_new_evidence": True,
                "document_schema": blocked_schema,
                "reasoning_trace": [
                    {
                        "agent": "retrieval",
                        "action": "budget_exhausted_skip",
                        "reason": "dag_task_budget_exhausted",
                        "remaining_budget": _rem_dag_budget,
                    }
                ],
            }
        elif pilot_enabled and role == "retrieval" and _accepts_kwarg(run_agents[role], "parallel_search"):
            update = run_agents[role](inputs, parallel_search=True)
        elif _allow_inner_parallel and role == "retrieval":
            sub_queries = list(dict.fromkeys(
                q.strip() for q in (inputs.get("sub_queries") or [])
                if isinstance(q, str) and q.strip()
            ))
            selected_pdfs = list(dict.fromkeys(
                p for p in (inputs.get("pdf_paths") or ([inputs["pdf_path"]] if inputs.get("pdf_path") else []))
                if isinstance(p, str) and p.strip()
            ))
            if _rem_dag_budget is not None:
                sub_queries = sub_queries[:_rem_dag_budget]
            if len(sub_queries) >= 2:
                def _run_branch(branch_query: str) -> dict[str, Any]:
                    branch_state = {
                        **inputs,
                        "query": branch_query,
                        "sub_queries": [branch_query],
                    }
                    return run_agents["retrieval"](branch_state)

                prev_seen = inputs.get("seen_chunks") or state.get("seen_chunks") or []
                try:
                    dag_update, dag_trace = execute_retrieval_dag(
                        sub_queries,
                        _run_branch,
                        top_k=int(inputs.get("top_k") or 10),
                        round_index=current_dag_round,
                        dag_manifest=dag_manifest,
                        previous_seen_chunks=prev_seen,
                        retrieval_scope=inputs.get("retrieval_scope") or state.get("retrieval_scope"),
                    )
                except Exception as exc:
                    logger.warning(
                        f"[ResearchDAG] Parallel retrieval DAG fell back to single-pass retrieval: {exc}"
                    )
                    dag_update, dag_trace = {}, {
                        "agent": "task_scheduler",
                        "action": "research_dag_fallback",
                        "status": "fallback",
                        "reason": str(exc),
                    }
                if dag_trace.get("status") != "fallback" and dag_update:
                    update = {
                        **dag_update,
                        "reasoning_trace": [dag_trace],
                    }
                else:
                    fallback_update = run_agents[role](inputs)
                    fallback_trace = list(fallback_update.get("reasoning_trace") or [])
                    if dag_trace:
                        fallback_trace.insert(0, dag_trace)
                    update = {**fallback_update, "reasoning_trace": fallback_trace}
            elif (
                effective_parallel_enabled
                and len(selected_pdfs) >= 2
                and (_rem_dag_budget is None or _rem_dag_budget >= len(selected_pdfs))
            ):
                def _run_doc_branch(doc_path: str) -> dict[str, Any]:
                    branch_state = {
                        **inputs,
                        "pdf_path": doc_path,
                        "pdf_paths": [doc_path],
                    }
                    return run_agents["retrieval"](branch_state)

                prev_seen = inputs.get("seen_chunks") or state.get("seen_chunks") or []
                try:
                    fanout_update, fanout_trace = execute_document_fanout_dag(
                        selected_pdfs,
                        _run_doc_branch,
                        top_k=int(inputs.get("top_k") or 10),
                        round_index=current_dag_round,
                        previous_seen_chunks=prev_seen,
                        retrieval_scope=inputs.get("retrieval_scope") or state.get("retrieval_scope"),
                    )
                except Exception as exc:
                    logger.warning(
                        f"[ResearchDAG] Per-document fan-out fell back to single-pass retrieval: {exc}"
                    )
                    fanout_update, fanout_trace = {}, {
                        "agent": "task_scheduler",
                        "action": "document_fanout_fallback",
                        "status": "fallback",
                        "reason": str(exc),
                    }
                if fanout_trace.get("status") != "fallback" and fanout_update:
                    dag_trace = fanout_trace
                    update = {
                        **fanout_update,
                        "reasoning_trace": [fanout_trace],
                    }
                else:
                    fallback_update = run_agents[role](inputs)
                    fallback_trace = list(fallback_update.get("reasoning_trace") or [])
                    if fanout_trace:
                        fallback_trace.insert(0, fanout_trace)
                    update = {**fallback_update, "reasoning_trace": fallback_trace}
            else:
                update = run_agents[role](inputs)
        else:
            update = run_agents[role](inputs)

        if comparison is None and not visual:
            work_order = task or AgentTask(role=role, objective=state.get("query") or role)
            update = AgentTaskExecutor.validate_specialist_result(work_order, update, inputs)
        if role == "retrieval":
            # Enforce active PR-03 RetrievalScope before merging seen_chunks so prior-turn out-of-scope pages never leak.
            active_scope_out = update.get("retrieval_scope") or inputs.get("retrieval_scope") or state.get("retrieval_scope")
            if active_scope_out:
                update = dict(update)
                for field in ("retrieved_docs", "seen_chunks", "source_units"):
                    if field in update:
                        update[field] = _enforce_scope_on_items(update[field], active_scope_out)
                if "source_units" not in update and state.get("source_units"):
                    update["source_units"] = _enforce_scope_on_items(state["source_units"], active_scope_out)
                if "retrieval_scope" not in update:
                    parsed_sc = RetrievalScope.from_state(active_scope_out)
                    if parsed_sc is not None:
                        update = {**update, "retrieval_scope": parsed_sc.to_state_dict()}
            # Track cumulative seen_chunks & truthful evidence growth across retries for ALL retrieval modes
            prev_seen_list = _enforce_scope_on_items(state.get("seen_chunks") or [], active_scope_out)
            new_docs = [d for d in (update.get("retrieved_docs") or []) if isinstance(d, dict)]
            prev_ids = {
                (d.get("id") or d.get("chunk_id") or (d.get("doc_id"), d.get("page_no"), str(d.get("text") or "")[:80]))
                for d in prev_seen_list
                if isinstance(d, dict)
            }
            fresh_docs = [
                d for d in new_docs
                if (d.get("id") or d.get("chunk_id") or (d.get("doc_id"), d.get("page_no"), str(d.get("text") or "")[:80])) not in prev_ids
            ]
            if "retrieved_docs" in update and "no_new_evidence" not in update:
                if "seen_chunks" not in update:
                    update = {**update, "seen_chunks": [*prev_seen_list, *fresh_docs]}
                if state.get("retry_count", 0) > 0 and prev_seen_list and not fresh_docs:
                    update = {**update, "no_new_evidence": True}
            is_strategy_switch = bool(
                (request and (request.get("sender") == "retrieval" or request.get("strategy_hint")))
                or (task and (task.metadata or {}).get("strategy_switched"))
            )
            if is_strategy_switch:
                missing_ents = list(
                    (request or {}).get("missing_entities")
                    or ((task.metadata or {}).get("missing_entities") if task else None)
                    or (request or {}).get("focus")
                    or (list(task.focus) if task else [])
                )
                switch_ev = {
                    "agent": "retrieval",
                    "action": "retrieval_strategy_switch_outcome",
                    "reason": str(
                        (request or {}).get("decision_reason")
                        or ((task.metadata or {}).get("decision_reason") if task else "")
                        or (request or {}).get("reason")
                        or (task.reason if task else "")
                        or "low_entity_coverage_switch_strategy"
                    ),
                    "strategy_hint": str(
                        (request or {}).get("strategy_hint")
                        or ((task.metadata or {}).get("strategy_hint") if task else "")
                        or ""
                    ),
                    "missing_entities": missing_ents,
                    "new_evidence_count": len(fresh_docs),
                    "new_evidence_ids": [
                        str(d.get("id") or d.get("chunk_id") or "")
                        for d in fresh_docs
                        if d.get("id") or d.get("chunk_id")
                    ][:8],
                    "total_retrieved_count": len(new_docs),
                    "retry_count": int(state.get("retry_count") or 0),
                }
                update = {
                    **update,
                    "reasoning_trace": [*(update.get("reasoning_trace") or []), switch_ev],
                }

        if role == "retrieval" and dag_manifest is not None:
            schema = dict(update.get("document_schema") or existing_schema)
            sync_event = dag_trace if (isinstance(dag_trace, dict) and dag_trace.get("action") == "research_dag_executed") else None
            if isinstance(dag_trace, dict) and dag_trace.get("action") == "document_fanout_dag_executed":
                schema["document_fanout"] = dag_trace
            synced_dag = sync_dag_manifest_from_retrieval(
                dag_manifest,
                sync_event,
                retrieved_count=len(update.get("retrieved_docs") or []),
                round_index=current_dag_round,
            )
            if not synced_dag.get("nodes") and not retrieval_budget_blocked:
                executed_units = (
                    int(dag_trace.get("branch_count") or dag_trace.get("document_count") or 1)
                    if isinstance(dag_trace, dict) and dag_trace.get("status") != "fallback"
                    else 1
                )
                synced_dag["total_tasks"] = int(synced_dag.get("total_tasks") or 0) + executed_units
            schema["research_dag"] = synced_dag
            update = {**update, "document_schema": schema}

        if role == "reader" and comparison is None:
            update = add_figure_evidence(inputs, update, reader_mode)
            update = add_vision_scanned_page_evidence(inputs, update, reader_mode)
            update = add_vision_equation_evidence(inputs, update, reader_mode)
        if role == "reader":
            active_scope_reader = inputs.get("retrieval_scope") or state.get("retrieval_scope")
            if active_scope_reader and "source_units" in update:
                update = {
                    **update,
                    "source_units": _enforce_scope_on_items(update.get("source_units"), active_scope_reader),
                }
        if role == "reader" and comparison is None and state.get("retry_count") and state.get("source_units"):
            # A corrective read supplements the evidence already gathered for this question (within active scope).
            active_scope_retry = inputs.get("retrieval_scope") or state.get("retrieval_scope")
            prior_units = _enforce_scope_on_items(state["source_units"], active_scope_retry)
            units = []
            seen = set()
            for unit in [*(update.get("source_units") or []), *prior_units]:
                key = (unit.get("doc_id"), unit.get("page_no"), unit.get("id") or unit.get("text"))
                if key not in seen:
                    seen.add(key)
                    units.append(unit)
            update = {**update, "source_units": units}
        trace = [
            entry for entry in update.get("reasoning_trace") or []
            if entry.get("action") not in {"agent_handoff", "agent_handoff_received"}
        ]
        if request:
            receipt = {
                "action": "agent_handoff_received",
                "agent": role,
                "sender": request["sender"],
                "recipient": role,
                "reason": request["reason"],
                "signature": request.get("signature"),
                "retry_count": request.get("retry_count", int(state.get("retry_count") or 0)),
            }
            if request.get("decision_id"):
                receipt["decision_id"] = request["decision_id"]
            if request.get("task_id"):
                receipt["task_id"] = request["task_id"]
            trace.insert(0, receipt)
            outcome_status = "completed"
            if role == "retrieval":
                outcome_status = "no_new_evidence" if update.get("no_new_evidence") else "evidence_retrieved"
            elif role == "reader":
                outcome_status = "units_extracted" if update.get("source_units") else "no_units"
            elif role == "summarizer":
                outcome_status = "draft_revised" if (update.get("answer") or "").strip() else "draft_empty"
            elif role == "fact_checker":
                outcome_status = str(update.get("fact_check_label") or "evaluated")
            outcome_payload: dict[str, Any] = {
                "action": "handoff_outcome_recorded",
                "agent": role,
                "sender": request["sender"],
                "recipient": role,
                "signature": request["signature"],
                "decision_id": request.get("decision_id"),
                "task_id": request.get("task_id"),
                "outcome_status": outcome_status,
            }
            if role in {"retrieval", "reader"}:
                prev_items = state.get("retrieved_docs") or [] if role == "retrieval" else (state.get("source_units") or [])
                next_items = update.get("retrieved_docs") or [] if role == "retrieval" else (update.get("source_units") or [])
                prev_ids = {str(x.get("id") or "") for x in prev_items if isinstance(x, dict) and x.get("id")}
                prev_docs = {str(x.get("doc_id") or "") for x in prev_items if isinstance(x, dict) and x.get("doc_id")}
                prev_pages = {
                    (str(x.get("doc_id") or ""), int(x.get("page_no") or 1))
                    for x in prev_items
                    if isinstance(x, dict)
                }
                new_items = [x for x in next_items if isinstance(x, dict) and str(x.get("id") or "") not in prev_ids]
                added_docs = sorted({str(x.get("doc_id") or "") for x in new_items if x.get("doc_id") and str(x.get("doc_id")) not in prev_docs})
                added_pages = sorted({
                    f"{x.get('doc_id')}:p{int(x.get('page_no') or 1)}"
                    for x in new_items
                    if (str(x.get("doc_id") or ""), int(x.get("page_no") or 1)) not in prev_pages
                })
                added_tables = sum(1 for x in new_items if str(x.get("unit_type") or "").lower() == "table")
                resolved_attrs: list[str] = []
                prev_gaps = [g for g in (state.get("evidence_gaps") or []) if isinstance(g, dict)]
                missing_attr_keys = [
                    a for g in prev_gaps for a in (g.get("missing_attributes") or [])
                    if isinstance(a, str)
                ]
                if missing_attr_keys and new_items:
                    from core.answerability import ATTRIBUTE_RULE_MAP, _collect_text_blob, _matches_any_pattern

                    nl, nun = _collect_text_blob([], new_items)
                    for akey in dict.fromkeys(missing_attr_keys):
                        arule = ATTRIBUTE_RULE_MAP.get(akey)
                        if arule and _matches_any_pattern(arule.evidence_patterns, nl, nun):
                            resolved_attrs.append(akey)
                outcome_payload["evidence_gain"] = {
                    "new_items_count": len(new_items),
                    "added_doc_ids": added_docs,
                    "added_pages": added_pages,
                    "added_table_units": added_tables,
                    "resolved_missing_attributes": resolved_attrs,
                }
            trace.append(outcome_payload)

        if role == "reader":
            schema = {
                **(state.get("document_schema") or {}),
                **(update.get("document_schema") or {}),
            }
            schema["evidence_store"] = EvidenceStore.from_state({**state, **update}).to_dict()
            src_lang = detect_corpus_language(
                update.get("source_units") or state.get("source_units") or state.get("retrieved_docs"),
                default=state.get("source_language") or "en",
            )
            update = {**update, "document_schema": schema, "source_language": src_lang}

        should_reset_draft = role == "summarizer" and (
            bool(state.get("draft_revision_needed"))
            or (request is not None and request.get("sender") in {"summarizer", "fact_checker", "writer"})
            or bool(state.get("verified_claims") or state.get("rejected_claims"))
        )
        if should_reset_draft:
            # Event-driven draft reset: clear stale verification/claims only when revising an earlier draft,
            # never falsely on a pre-draft reader->retrieval handoff.
            update = {
                "answer": "", "claims": [], "evidence_spans": [],
                "critic_action": "approve", "critic_feedback": {},
                "verified_claims": [], "rejected_claims": [], "evidence_gaps": [],
                "short_answer": None, "answer_status": None, "fact_check_label": "not_enough_info",
                "statistical_audit": None, "code_verification": None,
                "draft_revision_needed": False,
                **update,
            }
        elif role == "summarizer":
            update = {**update, "draft_revision_needed": False}

        if role == "summarizer":
            schema = dict(update.get("document_schema") or state.get("document_schema") or {})
            schema["evidence_store"] = EvidenceStore.from_state({**state, **update}).to_dict()
            if isinstance(schema.get("research_dag"), dict):
                has_answer = bool((update.get("answer") or state.get("answer") or "").strip())
                schema["research_dag"] = mark_dag_stage_status(
                    schema.get("research_dag"),
                    "synthesize",
                    TaskStatus.COMPLETED if has_answer else TaskStatus.FAILED,
                    round_index=current_dag_round,
                    metadata_update={"claims_count": len(update.get("claims") or [])},
                )
            update = {**update, "document_schema": schema}

        merged_disabled = list(dict.fromkeys([
            *graph_disabled_handoffs,
            *(str(r).strip().lower() for r in (state.get("disabled_agent_handoffs") or []) if isinstance(r, str) and r.strip()),
        ]))
        reviewed_snapshot = {
            **state,
            **update,
            "agent_decision": update.get("agent_decision"),
            "allow_scout_handoff": _effective_scout_handoff_allowed({**state, **update}),
            "enable_reader_handoff": False if (not enable_reader_handoff or state.get("enable_reader_handoff") is False) else True,
            "disabled_agent_handoffs": merged_disabled,
            "reasoning_trace": [*(state.get("reasoning_trace") or []), *trace],
        }

        if role == "fact_checker" and not visual:
            schema = dict(update.get("document_schema") or state.get("document_schema") or {})
            store = EvidenceStore.from_state(reviewed_snapshot)
            schema["evidence_store"] = store.to_dict()
            vr_fc = VerificationResult.from_state({**reviewed_snapshot, "document_schema": schema})
            if not update.get("verification_status"):
                update["verification_status"] = vr_fc.verification_status
            if not update.get("verification_summary"):
                update["verification_summary"] = vr_fc.verification_summary
            if isinstance(schema.get("research_dag"), dict):
                if fact_check_accepted(reviewed_snapshot):
                    verify_outcome = "PASSED"
                else:
                    label = str(reviewed_snapshot.get("fact_check_label") or "").lower()
                    rejected = reviewed_snapshot.get("rejected_claims") or []
                    has_contradiction = label in {"contradict", "contradicted", "refuted"} or any(
                        str(item.get("status", "")).lower() in {"contradict", "contradicted", "refuted"}
                        for item in rejected if isinstance(item, dict)
                    )
                    verify_outcome = "CONTRADICTED" if has_contradiction else "NEEDS_MORE_EVIDENCE"
                schema["research_dag"] = mark_dag_stage_status(
                    schema.get("research_dag"),
                    "verify",
                    TaskStatus.COMPLETED,
                    round_index=current_dag_round,
                    review_outcome=verify_outcome,
                    metadata_update={
                        "fact_check_label": reviewed_snapshot.get("fact_check_label"),
                        "verification_status": update.get("verification_status") or vr_fc.verification_status,
                        "verified_count": len(reviewed_snapshot.get("verified_claims") or []),
                        "rejected_count": len(reviewed_snapshot.get("rejected_claims") or []),
                    },
                )
            schema["verification_result"] = vr_fc.to_dict()
            update["document_schema"] = schema

        # Every specialist computes its own mandatory `AgentDecision` via `decide_for_role`.
        role_decision = (
            decide_for_role(
                role,
                reviewed_snapshot,
                update,
                task.to_dict() if task else None,
                specialist_planner_fn=_resolve_role_planner_fn(role),
            )
            if not visual
            else None
        )

        if use_inline_handoff:
            should_evaluate_decision = not visual and (
                role in {"summarizer", "fact_checker"}
                or (role in {"reader", "retrieval"} and (update.get("agent_decision") is not None or (role_decision is not None and role_decision.action != "proceed")))
            )
            if should_evaluate_decision:
                reviewed_inline = {
                    **reviewed_snapshot,
                    "agent_decision": (
                        update.get("agent_decision")
                        if update.get("agent_decision") is not None
                        else (role_decision.to_dict() if role_decision is not None and role_decision.action != "proceed" else None)
                    ),
                }
                decision, audit_event = evaluate_agent_handoff(role, reviewed_inline)
                if audit_event is not None:
                    trace.append(audit_event)
                if role == "fact_checker":
                    schema = dict(update.get("document_schema") or state.get("document_schema") or {})
                    gaps = reviewed_inline.get("evidence_gaps") or []
                    if gaps and decision is not None and decision.recipient in {"retrieval", "scout", "reader"}:
                        replanned = replan_research_dag_for_gaps(schema.get("research_dag"), gaps)
                        schema["research_dag"] = replanned
                        update["dag_round_index"] = int(replanned.get("round_index", current_dag_round))
                        if replanned.get("budget_exhausted"):
                            update["budget_exhausted"] = True
                            update["verification_incomplete"] = True
                            update["research_completed"] = False
                            trace.append({
                                "agent": "task_scheduler",
                                "action": "research_dag_budget_exhausted",
                                "round_index": replanned["round_index"],
                                "replan_status": replanned.get("replan_status"),
                                "reasons": replanned.get("budget_exhaustion_reasons") or [],
                            })
                        elif replanned.get("added_gap_tasks", 0) > 0:
                            trace.append({
                                "agent": "task_scheduler",
                                "action": "research_dag_replanned",
                                "round_index": replanned["round_index"],
                                "added_gap_tasks": replanned["added_gap_tasks"],
                                "added_round_tasks": replanned.get("added_round_tasks", 0),
                                "total_tasks": replanned["total_tasks"],
                            })
                    schema["verification_result"] = VerificationResult.from_state({**reviewed_snapshot, "document_schema": schema}).to_dict()
                    update["document_schema"] = schema
                if decision is not None:
                    attempt = state.get("retry_count", 0) + 1
                    budget_cat = str((audit_event or {}).get("budget_category") or "revise")
                    updated_budgets = next_handoff_budgets(
                        state.get("handoff_budgets"),
                        budget_cat,
                        fallback_total=int(state.get("retry_count") or 0),
                    )
                    handoff_event = {
                        **decision.as_trace(),
                        "agent": role,
                        "retry_count": attempt,
                        "budget_category": budget_cat,
                    }
                    if audit_event and audit_event.get("decision_id"):
                        handoff_event["decision_id"] = audit_event["decision_id"]
                    trace.append(handoff_event)
                    update["retry_count"] = attempt
                    update["handoff_budgets"] = updated_budgets
                    if role in {"summarizer", "fact_checker", "writer"}:
                        update["draft_revision_needed"] = True

        if role == "fact_checker" and role_mem_tel.get("enabled"):
            try:
                from core.memory_retriever import apply_fact_checker_memories

                update, fc_applied_ids = apply_fact_checker_memories(inputs, update)
                if fc_applied_ids:
                    merged_app = list(
                        dict.fromkeys([*(role_mem_tel.get("memory_ids_applied") or []), *fc_applied_ids])
                    )
                    role_mem_tel["memory_ids_applied"] = merged_app
                    role_mem_tel["memories_applied"] = len(merged_app)
            except Exception:
                pass

        if role_mem_tel.get("enabled"):
            try:
                from core.memory_retriever import record_verified_role_memories

                written_mem_ids = record_verified_role_memories(role, inputs, update)
            except Exception:
                written_mem_ids = []
            trace.append(
                {
                    "agent": role,
                    "action": "agent_memory_lifecycle",
                    "memories_read": int(role_mem_tel.get("memories_read") or 0),
                    "memories_applied": int(role_mem_tel.get("memories_applied") or 0),
                    "memories_written": len(written_mem_ids),
                    "memory_ids_read": list(role_mem_tel.get("memory_ids_read") or []),
                    "memory_ids_applied": list(role_mem_tel.get("memory_ids_applied") or []),
                    "memory_ids_written": written_mem_ids,
                }
            )

        update["agent_decision"] = None
        update["reasoning_trace"] = trace
        wrapped = _attach_protocol_envelope(role, state, update, task, explicit_decision=role_decision)
        if hub_mode and task is not None:
            lr = dict(wrapped.get("last_result") or {})
            cid = compute_commit_id(
                run_id=task.run_id or (str(state.get("run_id") or "").strip() or None),
                task_id=task.task_id,
                role=role,
                round_index=task.round_index,
                output_summary=lr.get("summary") if isinstance(lr.get("summary"), dict) else None,
            )
            lr["commit_id"] = cid
            wrapped["last_result"] = lr
            commit_store = dict(state.get("committed_task_commits") or {})
            commit_output = {
                k: v
                for k, v in wrapped.items()
                if k not in {"committed_task_commits", "agent_messages", "pending_tasks", "last_result", "reasoning_trace"}
            }
            raw_commit_status = str(lr.get("status") or wrapped.get("status") or "completed").strip().lower()
            commit_status = resolve_terminal_task_status(raw_commit_status) or (
                "SKIPPED" if raw_commit_status in {"insufficient", "insufficient_evidence", "no_data", "blocked"} else "COMPLETED"
            )
            commit_store[task.task_id] = {
                "input_fingerprint": signature,
                "commit_id": cid,
                "task_id": task.task_id,
                "role": role,
                "status": commit_status,
                "round_index": task.round_index,
                "output": commit_output,
                "agent_result": lr,
            }
            wrapped["committed_task_commits"] = commit_store
        return wrapped

    def _mark_write_stage(state: AgentState, result: dict[str, Any]) -> dict[str, Any]:
        schema = dict(result.get("document_schema") or state.get("document_schema") or {})
        if isinstance(schema.get("research_dag"), dict):
            write_round = int(
                result.get("dag_round_index")
                if result.get("dag_round_index") is not None
                else (
                    state.get("dag_round_index")
                    if state.get("dag_round_index") is not None
                    else schema["research_dag"].get("round_index", 0)
                )
            )
            schema["research_dag"] = mark_dag_stage_status(
                schema.get("research_dag"),
                "write",
                TaskStatus.COMPLETED,
                round_index=write_round,
                metadata_update={
                    "confidence": result.get("confidence"),
                    "verification_status": result.get("verification_status"),
                },
            )
            result = {**result, "document_schema": schema}
        try:
            from core.memory_retriever import record_verified_role_memories

            if bool(getattr(get_run_settings(), "AGENT_MEMORY_ENABLED", False)):
                w_written = record_verified_role_memories("writer", state, result)
                s_written = record_verified_role_memories(
                    "supervisor",
                    {**dict(state), "supervisor_mode": effective_supervisor_mode},
                    result,
                )
                if w_written or s_written:
                    result = {
                        **result,
                        "reasoning_trace": [
                            *(result.get("reasoning_trace") or []),
                            {
                                "agent": "supervisor",
                                "action": "agent_memory_lifecycle",
                                "memories_read": 0,
                                "memories_applied": 0,
                                "memories_written": len(w_written) + len(s_written),
                                "memory_ids_read": [],
                                "memory_ids_applied": [],
                                "memory_ids_written": [*w_written, *s_written],
                            },
                        ],
                    }
        except Exception:
            pass
        return result

    def _writer_node(state: AgentState, *, inline_handoff: bool | None = None) -> dict[str, Any]:
        use_inline_handoff = (not hub_mode) if inline_handoff is None else bool(inline_handoff)
        task = _active_task_for(state, "writer") if hub_mode else None
        gated_state, gate_audit = apply_publication_gate(state, is_escalation=False)
        writer = write_visual_answer if figure_context(gated_state).get("explicit") else run_agents["writer"]
        result, audit_failed = _write_with_citation_audit_fail_closed(gated_state, writer)
        result["document_schema"] = {
            **(gated_state.get("document_schema") or {}),
            **(result.get("document_schema") or {}),
        }
        result["budget_exhausted"] = bool(gate_audit["budget_exhausted"])
        result["verification_incomplete"] = bool(gate_audit["verification_incomplete"] or audit_failed)
        result["research_completed"] = False if audit_failed else bool(gate_audit["research_completed"])
        result["reasoning_trace"] = [*(result.get("reasoning_trace") or []), gate_audit]
        if audit_failed:
            return _attach_protocol_envelope("writer", state, result, task)
        from core.retrieval_scope import is_invalid_retrieval_scope as _is_inv_scope

        comparison = (
            comparison_schedule(state.get("reasoning_trace") or [])
            if (comparison_enabled and not _is_inv_scope(state))
            else None
        )
        if comparison:
            references = get_citation_audit(result["reasoning_trace"]).get("references", [])
            cited = {location[0] for ref in references if (location := citation_location(ref))}
            if not cited.issuperset(comparison["required_sources"]):
                inc = incomplete_comparison("missing_audited_source")
                inc.setdefault("verification_status", VerificationStatus.INSUFFICIENT_EVIDENCE.value)
                inc.setdefault("confidence", "low")
                return _attach_protocol_envelope("writer", state, inc, task)
        final_v_status = result.get("verification_status") or gated_state.get("verification_status")
        if (
            (state.get("critic_action") == "lower_confidence" or gate_audit["verification_incomplete"])
            and final_v_status == VerificationStatus.SUPPORTED.value
        ):
            final_v_status = VerificationStatus.PARTIAL_EVIDENCE.value
        if not is_pre_research_control_status(result.get("answer_status") or gated_state.get("answer_status")):
            result["verification_status"] = final_v_status or VerificationStatus.INSUFFICIENT_EVIDENCE.value
            if isinstance(result.get("verification_summary"), dict):
                result["verification_summary"]["status"] = result["verification_status"]
                result["verification_summary"]["legacy_confidence"] = legacy_confidence_from_status(
                    result["verification_status"]
                )
        if state.get("critic_action") == "lower_confidence" or gate_audit["verification_incomplete"]:
            result["confidence"] = "low"
        else:
            result["confidence"] = legacy_confidence_from_status(result.get("verification_status"))

        writer_decision = decide_for_role(
            "writer",
            state,
            result,
            task.to_dict() if task else None,
            specialist_planner_fn=_resolve_role_planner_fn("writer"),
        )
        if use_inline_handoff:
            raw_proposal = (
                result.get("agent_decision")
                if result.get("agent_decision") is not None
                else (writer_decision.to_dict() if writer_decision.action != "proceed" else None)
            )
            if raw_proposal is not None:
                w_trace = list(result.get("reasoning_trace") or [])
                reviewed_w = {
                    **state,
                    **result,
                    "agent_decision": raw_proposal,
                    "allow_scout_handoff": _effective_scout_handoff_allowed({**state, **result}),
                    "disabled_agent_handoffs": list(dict.fromkeys([
                        *graph_disabled_handoffs,
                        *(str(r).strip().lower() for r in (state.get("disabled_agent_handoffs") or []) if isinstance(r, str) and r.strip()),
                    ])),
                    "reasoning_trace": [*(state.get("reasoning_trace") or []), *w_trace],
                }
                w_decision, w_audit = evaluate_agent_handoff("writer", reviewed_w)
                if w_audit is not None:
                    w_trace.append(w_audit)
                if w_decision is not None:
                    attempt = state.get("retry_count", 0) + 1
                    w_cat = str((w_audit or {}).get("budget_category") or "verify")
                    w_budgets = next_handoff_budgets(
                        state.get("handoff_budgets"),
                        w_cat,
                        fallback_total=int(state.get("retry_count") or 0),
                    )
                    w_handoff = {
                        **w_decision.as_trace(),
                        "agent": "writer",
                        "retry_count": attempt,
                        "budget_category": w_cat,
                    }
                    if w_audit and w_audit.get("decision_id"):
                        w_handoff["decision_id"] = w_audit["decision_id"]
                    w_trace.append(w_handoff)
                    result = {
                        **result,
                        "retry_count": attempt,
                        "handoff_budgets": w_budgets,
                        "draft_revision_needed": True,
                        "agent_decision": None,
                        "reasoning_trace": w_trace,
                    }
                else:
                    result = {**result, "agent_decision": None, "reasoning_trace": w_trace}
            else:
                result = {**result, "agent_decision": None}
        else:
            result = {**result, "agent_decision": None}
        finalized = _mark_write_stage(state, attach_answer_figures(state, result))
        return _attach_protocol_envelope("writer", state, finalized, task, explicit_decision=writer_decision)

    def _escalation(state: AgentState) -> dict[str, Any]:
        out = _mark_write_stage(
            state,
            attach_answer_figures(state, _write_escalated_report(state, run_agents["writer"])),
        )
        if hub_mode:
            out = {**out, "pending_tasks": []}
        return out

    def _comparison_review(state: AgentState) -> dict[str, Any]:
        task = _active_task_for(state, "comparison_review") if hub_mode else None
        evidence = comparison_schedule(state.get("reasoning_trace") or [])
        out = run_coro_sync(
            review_comparison(
                state,
                evidence["required_sources"],
                lambda r, v: run_specialist(r, v, inline_handoff=True),
                lambda v: _writer_node(v, inline_handoff=True),
            )
        )
        if hub_mode:
            comp_dec = normalize_decision_dict(
                "comparison_review",
                None,
                round_index=int(out.get("retry_count") or state.get("retry_count") or 0),
                task_id=task.task_id if task else None,
            )
            comp_summary = compact_result_summary("comparison_review", state, out)
            comp_run_id = str(state.get("run_id") or (task.run_id if task else "") or "").strip() or None
            out = {
                **out,
                "pending_tasks": [],
                "last_result": AgentResult(
                    role="comparison_review",
                    status="completed",
                    decision=comp_dec,
                    task_id=task.task_id if task else None,
                    parent_task_id=task.parent_task_id if task else None,
                    correlation_id=task.correlation_id if task else None,
                    run_id=comp_run_id,
                    summary=comp_summary,
                    round_index=int(out.get("retry_count") or state.get("retry_count") or 0),
                ).to_dict(),
            }
        return out

    def _after_comparison_review(state: AgentState) -> str:
        return dispatch_next_node("comparison_review_node", state, comparison_plan=True)

    def _after_retrieval(state: AgentState) -> str:
        return dispatch_next_node("retrieval_node", state, comparison_plan=comparison_enabled)

    def _after_reader(state: AgentState) -> str:
        return dispatch_next_node("reader_node", state, comparison_plan=comparison_enabled)

    def _parallel_dispatch_node(state: AgentState) -> dict[str, Any]:
        """Execute a Supervisor-dispatched batch of `AgentTask`s across ANY authorized specialist role(s)
        via `AgentTaskAdapter` + `AgentTaskExecutor` + `TaskScheduler`, enforcing per-task `priority`,
        `depends_on_success` / `depends_on_terminal`, `deadline_seconds` / `deadline_at`, two-tier
        concurrency bounds, and idempotent commit reconciliation on resume."""
        pending_raw = [dict(t) for t in (state.get("pending_tasks") or []) if isinstance(t, dict)]
        if not pending_raw:
            return {"pending_tasks": []}
        raw_tasks = [AgentTask.from_dict(item) for item in pending_raw]
        ordered_preview = [
            task for _, task in sorted(
                enumerate(raw_tasks),
                key=lambda pair: (-int(pair[1].priority or 0), pair[0]),
            )
        ]
        batch_kind = str((ordered_preview[0].metadata or {}).get("batch_kind") or "sub_query")
        top_k = max(4, int(state.get("top_k") or 10))
        round_idx = int(state.get("retry_count") or 0)

        requested_conc = next(
            (
                (t.metadata or {}).get("max_concurrency")
                for t in ordered_preview
                if (t.metadata or {}).get("max_concurrency") is not None
            ),
            None,
        )
        if requested_conc is not None:
            try:
                max_conc = max(1, min(int(requested_conc), len(ordered_preview), MAX_PER_RUN_CONCURRENT_TASKS))
            except (TypeError, ValueError):
                max_conc = min(2, len(ordered_preview), MAX_PER_RUN_CONCURRENT_TASKS)
        else:
            max_conc = min(2, len(ordered_preview), MAX_PER_RUN_CONCURRENT_TASKS)

        all_explicit_deadlines = all(
            t.deadline_seconds is not None and float(t.deadline_seconds) > 0 for t in ordered_preview
        )
        timeout_values = [
            float(t.deadline_seconds) if (t.deadline_seconds is not None and float(t.deadline_seconds) > 0) else 75.0
            for t in ordered_preview
        ]
        if all_explicit_deadlines:
            run_timeout_s = max(1.0, min(150.0, sum(timeout_values) + 5.0))
        else:
            run_timeout_s = max(150.0, max(timeout_values) + 5.0)

        def _exec_retrieval_runner(branch_state: dict[str, Any]) -> dict[str, Any]:
            with use_run_config(run_config):
                if pilot_enabled and _accepts_kwarg(run_agents["retrieval"], "parallel_search"):
                    return run_agents["retrieval"](branch_state, parallel_search=True)
                return run_agents["retrieval"](branch_state)

        def _exec_reader_runner(branch_state: dict[str, Any]) -> dict[str, Any]:
            with use_run_config(run_config):
                scoped_in = dict(branch_state)
                active_sc = scoped_in.get("retrieval_scope")
                if active_sc:
                    scoped_in["retrieved_docs"] = _enforce_scope_on_items(scoped_in.get("retrieved_docs"), active_sc)
                    scoped_in["seen_chunks"] = _enforce_scope_on_items(scoped_in.get("seen_chunks"), active_sc)
                    scoped_in["source_units"] = _enforce_scope_on_items(scoped_in.get("source_units"), active_sc)
                if not enable_reader_handoff or branch_state.get("enable_reader_handoff") is False:
                    scoped_in["enable_reader_handoff"] = False
                out = run_agents["reader"](scoped_in)
                if not comparison_enabled:
                    out = add_figure_evidence(scoped_in, out, reader_mode)
                    out = add_vision_scanned_page_evidence(scoped_in, out, reader_mode)
                    out = add_vision_equation_evidence(scoped_in, out, reader_mode)
                if active_sc and "source_units" in out:
                    out = {**out, "source_units": _enforce_scope_on_items(out.get("source_units"), active_sc)}
                schema = {
                    **(scoped_in.get("document_schema") or {}),
                    **(out.get("document_schema") or {}),
                }
                schema["evidence_store"] = EvidenceStore.from_state({**scoped_in, **out}).to_dict()
                src_lang = detect_corpus_language(
                    out.get("source_units") or scoped_in.get("source_units") or scoped_in.get("retrieved_docs"),
                    default=scoped_in.get("source_language") or "en",
                )
                return {**out, "document_schema": schema, "source_language": src_lang}

        def _exec_summarizer_runner(branch_state: dict[str, Any]) -> dict[str, Any]:
            with use_run_config(run_config):
                out = run_agents["summarizer"](branch_state)
                out = {**out, "draft_revision_needed": False}
                schema = dict(out.get("document_schema") or branch_state.get("document_schema") or {})
                schema["evidence_store"] = EvidenceStore.from_state({**branch_state, **out}).to_dict()
                return {**out, "document_schema": schema}

        def _exec_fact_checker_runner(branch_state: dict[str, Any]) -> dict[str, Any]:
            with use_run_config(run_config):
                out = run_agents["fact_checker"](branch_state)
                try:
                    from core.memory_retriever import apply_fact_checker_memories, record_verified_role_memories

                    if bool(getattr(get_run_settings(), "AGENT_MEMORY_ENABLED", False)):
                        out, fc_applied = apply_fact_checker_memories(branch_state, out)
                        fc_written = record_verified_role_memories("fact_checker", branch_state, out)
                        out["reasoning_trace"] = [
                            *(out.get("reasoning_trace") or []),
                            {
                                "agent": "fact_checker",
                                "action": "agent_memory_lifecycle",
                                "memories_read": len(branch_state.get("agent_memories") or []),
                                "memories_applied": len(fc_applied),
                                "memories_written": len(fc_written),
                                "memory_ids_read": [str(m.get("memory_id") or "") for m in (branch_state.get("agent_memories") or []) if isinstance(m, dict)],
                                "memory_ids_applied": fc_applied,
                                "memory_ids_written": fc_written,
                            },
                        ]
                except Exception:
                    pass
                snap = {**branch_state, **out}
                schema = dict(out.get("document_schema") or branch_state.get("document_schema") or {})
                schema["evidence_store"] = EvidenceStore.from_state(snap).to_dict()
                schema["verification_result"] = VerificationResult.from_state(snap).to_dict()
                return {**out, "document_schema": schema}

        def _exec_writer_runner(branch_state: dict[str, Any]) -> dict[str, Any]:
            with use_run_config(run_config):
                gated_state, gate_audit = apply_publication_gate(branch_state, is_escalation=False)
                writer_fn = write_visual_answer if figure_context(gated_state).get("explicit") else run_agents["writer"]
                out, audit_failed = _write_with_citation_audit_fail_closed(gated_state, writer_fn)
                out["document_schema"] = {
                    **(gated_state.get("document_schema") or {}),
                    **(out.get("document_schema") or {}),
                }
                out["budget_exhausted"] = bool(gate_audit["budget_exhausted"])
                out["verification_incomplete"] = bool(gate_audit["verification_incomplete"] or audit_failed)
                out["research_completed"] = False if audit_failed else bool(gate_audit["research_completed"])
                out["reasoning_trace"] = [*(out.get("reasoning_trace") or []), gate_audit]
                if audit_failed or branch_state.get("critic_action") == "lower_confidence" or gate_audit["verification_incomplete"]:
                    out["confidence"] = "low"
                else:
                    out.setdefault("confidence", "high" if gated_state.get("verified_claims") else "low")
                return _mark_write_stage(branch_state, attach_answer_figures(branch_state, out))

        def _exec_scout_runner(branch_state: dict[str, Any]) -> dict[str, Any]:
            with use_run_config(run_config):
                return scout.run(branch_state)

        executor_runners: dict[str, Callable[[dict[str, Any]], dict[str, Any]]] = {
            "scout": _exec_scout_runner,
            "retrieval": _exec_retrieval_runner,
            "reader": _exec_reader_runner,
            "summarizer": _exec_summarizer_runner,
            "fact_checker": _exec_fact_checker_runner,
            "writer": _exec_writer_runner,
        }

        executor = AgentTaskExecutor(
            executor_runners,
            max_concurrency=max_conc,
            run_timeout_seconds=run_timeout_s,
            concurrency_limiter=get_default_concurrency_limiter(),
        )
        exec_batch = executor.execute_tasks(
            raw_tasks,
            state,
            committed_commits=state.get("committed_task_commits"),
            external_task_statuses=_collect_run_task_statuses(state),
        )

        ordered_tasks = exec_batch.ordered_tasks or ordered_preview
        outcomes = exec_batch.outcomes
        skipped_committed_set = set(exec_batch.skipped_committed_ids)
        child_task_ids = [t.task_id for t in ordered_tasks]
        child_task_id_set = set(child_task_ids)

        existing_batch_id = next(
            (
                str((t.metadata or {}).get("batch_id") or "").strip()
                for t in ordered_tasks
                if (t.metadata or {}).get("batch_id")
            ),
            "",
        )
        if existing_batch_id and existing_batch_id not in child_task_id_set:
            batch_id = existing_batch_id
        else:
            batch_sig = hashlib.sha256(
                f"{batch_kind}|{round_idx}|{'|'.join(child_task_ids)}".encode("utf-8")
            ).hexdigest()[:8]
            batch_id = f"batch_{batch_kind}_r{round_idx}_{batch_sig}"

        batch_parent_id = next((t.parent_task_id for t in ordered_tasks if t.parent_task_id), None)
        batch_corr = next((t.correlation_id for t in ordered_tasks if t.correlation_id), None) or batch_id
        batch_run_id = next((t.run_id for t in ordered_tasks if t.run_id), None) or (
            str(state.get("run_id") or "").strip() or None
        )

        # Unified RRF merge + multi-branch provenance + pre-truncation seen_chunks & multi-role telemetry
        completed_ids: list[str] = []
        failed_ids: list[str] = []
        skipped_ids: list[str] = []
        cancelled_ids: list[str] = []
        branch_outputs: list[tuple[str, dict[str, Any]]] = []
        doc_path_by_branch: dict[str, str | None] = {}
        query_by_task: dict[str, str] = {}
        path_by_task: dict[str, str] = {}
        branch_messages: list[dict[str, Any]] = []
        branch_schedule_traces: list[dict[str, Any]] = []
        branch_tools_used: list[str] = ["agent_task_executor", "task_scheduler_parallel_batch"]
        branch_summaries: list[dict[str, Any]] = []
        has_retrieval_tasks = any(t.role == "retrieval" for t in ordered_tasks)

        for t in ordered_tasks:
            meta = t.metadata or {}
            t_pdf = str(meta.get("target_doc_id") or meta.get("target_pdf") or "").strip() or None
            t_query = str(meta.get("target_query") or "").strip()
            doc_path_by_branch[t.task_id] = t_pdf
            if t_query:
                query_by_task[t.task_id] = t_query
            if t_pdf:
                path_by_task[t.task_id] = t_pdf

            outcome = outcomes.get(t.task_id)
            commit_rec = exec_batch.committed_commits.get(t.task_id) or {}
            commit_id = commit_rec.get("commit_id")
            resolved_out = (
                outcome.output
                if (outcome is not None and isinstance(outcome.output, dict))
                else (commit_rec.get("output") if isinstance(commit_rec.get("output"), dict) else None)
            )
            if outcome and outcome.status == TaskStatus.COMPLETED and isinstance(resolved_out, dict):
                completed_ids.append(t.task_id)
                if t.role == "retrieval":
                    branch_outputs.append((t.task_id, resolved_out))
                for ev in resolved_out.get("reasoning_trace") or []:
                    if isinstance(ev, dict) and ev.get("action") == "retrieval_task_schedule":
                        branch_schedule_traces.append(ev)
                for tool_name in resolved_out.get("tools_used") or []:
                    if isinstance(tool_name, str) and tool_name.strip() and tool_name not in branch_tools_used:
                        branch_tools_used.append(tool_name)
                branch_docs = [d for d in (resolved_out.get("retrieved_docs") or []) if isinstance(d, dict)]
                branch_units = [u for u in (resolved_out.get("source_units") or []) if isinstance(u, dict)]
                branch_summaries.append({
                    "id": t.task_id,
                    "task_id": t.task_id,
                    "role": t.role,
                    "status": "COMPLETED",
                    "attempts": int(getattr(outcome, "attempts", 0) or (0 if t.task_id in skipped_committed_set else 1)),
                    "hits": len(branch_docs) if t.role == "retrieval" else len(branch_units),
                    "retrieved_count": len(branch_docs),
                    "source_units_count": len(branch_units),
                    "commit_id": commit_id,
                    "skipped_committed": t.task_id in skipped_committed_set,
                    "error": None,
                    "priority": t.priority,
                    "deadline_seconds": t.deadline_seconds,
                    "dependencies": list(t.dependencies),
                    "target_pdf": t_pdf,
                    "target_query": t_query or None,
                })
                branch_messages.append(make_agent_message(
                    sender=t.role,
                    recipient="supervisor",
                    kind="parallel_task_completed",
                    action="parallel_branch_done",
                    reason=t.reason,
                    task_id=t.task_id,
                    parent_task_id=t.parent_task_id or batch_id,
                    correlation_id=t.correlation_id or batch_corr,
                    run_id=t.run_id or (str(state.get("run_id") or "").strip() or None),
                    focus=t.focus,
                    summary={
                        "role": t.role,
                        "commit_id": commit_id,
                        "skipped_committed": t.task_id in skipped_committed_set,
                        "retrieved_count": len(branch_docs),
                        "source_units_count": len(branch_units),
                        "batch_kind": batch_kind,
                        "batch_id": batch_id,
                    },
                    round_index=round_idx,
                ))
            elif outcome and outcome.status == TaskStatus.SKIPPED:
                skipped_ids.append(t.task_id)
                blocked_by = list(getattr(outcome, "blocked_by", ()) or ())
                branch_summaries.append({
                    "id": t.task_id,
                    "task_id": t.task_id,
                    "role": t.role,
                    "status": str(TaskStatus.SKIPPED),
                    "attempts": int(getattr(outcome, "attempts", 0) or 0),
                    "hits": 0,
                    "retrieved_count": 0,
                    "error": "DependencyBlocked",
                    "blocked_by": blocked_by,
                    "priority": t.priority,
                    "deadline_seconds": t.deadline_seconds,
                    "dependencies": list(t.dependencies),
                    "target_pdf": t_pdf,
                    "target_query": t_query or None,
                })
                branch_messages.append(make_agent_message(
                    sender=t.role,
                    recipient="supervisor",
                    kind="parallel_task_skipped",
                    action="parallel_branch_skipped",
                    reason=f"blocked_by:{','.join(blocked_by)}" if blocked_by else "dependency_blocked",
                    task_id=t.task_id,
                    parent_task_id=t.parent_task_id or batch_id,
                    correlation_id=t.correlation_id or batch_corr,
                    run_id=t.run_id or (str(state.get("run_id") or "").strip() or None),
                    focus=t.focus,
                    summary={
                        "role": t.role,
                        "batch_kind": batch_kind,
                        "batch_id": batch_id,
                        "blocked_by": blocked_by,
                    },
                    round_index=round_idx,
                ))
            else:
                is_cancelled_out = bool(outcome is not None and outcome.status == TaskStatus.CANCELLED)
                if is_cancelled_out:
                    cancelled_ids.append(t.task_id)
                else:
                    failed_ids.append(t.task_id)
                err_name = (
                    type(outcome.error).__name__
                    if (outcome and outcome.error)
                    else ("TaskCancelled" if is_cancelled_out else "TaskFailed")
                )
                st_str = str(outcome.status) if outcome is not None else str(TaskStatus.FAILED)
                branch_summaries.append({
                    "id": t.task_id,
                    "task_id": t.task_id,
                    "role": t.role,
                    "status": st_str,
                    "attempts": int(getattr(outcome, "attempts", 0) or 0) if outcome is not None else 0,
                    "hits": 0,
                    "retrieved_count": 0,
                    "error": err_name,
                    "priority": t.priority,
                    "deadline_seconds": t.deadline_seconds,
                    "dependencies": list(t.dependencies),
                    "target_pdf": t_pdf,
                    "target_query": t_query or None,
                })
                branch_messages.append(make_agent_message(
                    sender=t.role,
                    recipient="supervisor",
                    kind="parallel_task_failed",
                    action="parallel_branch_cancelled" if is_cancelled_out else "parallel_branch_failed",
                    reason=str(getattr(outcome, "error", "cancelled" if is_cancelled_out else "failed"))[:180],
                    task_id=t.task_id,
                    parent_task_id=t.parent_task_id or batch_id,
                    correlation_id=t.correlation_id or batch_corr,
                    run_id=t.run_id or (str(state.get("run_id") or "").strip() or None),
                    focus=t.focus,
                    summary={"role": t.role, "batch_kind": batch_kind, "batch_id": batch_id, "error": err_name},
                    round_index=round_idx,
                ))

        prev_seen_list = list(state.get("seen_chunks") or [])
        state_selected_pdfs = list(dict.fromkeys(
            str(p).strip()
            for p in (state.get("pdf_paths") or ([state["pdf_path"]] if state.get("pdf_path") else []))
            if isinstance(p, str) and str(p).strip()
        ))
        if has_retrieval_tasks:
            effective_limit = max(top_k, len(ordered_tasks) * 2)
            merged_docs, merged_seen, no_new_ev = merge_parallel_branch_results(
                branch_outputs,
                top_k=effective_limit,
                guarantee_top_per_branch=True,
                previous_seen_chunks=prev_seen_list,
                round_index=round_idx,
                doc_path_by_branch=doc_path_by_branch,
                retrieval_scope=state.get("retrieval_scope"),
            )
            # Defense-in-depth post-merge PDF scope filter: never allow out-of-scope documents
            # to survive merge when the user explicitly selected a PDF list.
            if state_selected_pdfs:
                def _within_selected_scope(doc: dict[str, Any]) -> bool:
                    row_path = str(doc.get("source_path") or doc.get("pdf_path") or "").strip()
                    if not row_path:
                        return True
                    return any(_doc_matches_target(doc, sp, state_selected_pdfs) for sp in state_selected_pdfs)

                merged_docs = [d for d in merged_docs if isinstance(d, dict) and _within_selected_scope(d)]
                merged_seen = [d for d in merged_seen if isinstance(d, dict) and _within_selected_scope(d)]
        else:
            merged_docs = list(exec_batch.merged_state_update.get("retrieved_docs") or state.get("retrieved_docs") or [])
            merged_seen = list(exec_batch.merged_state_update.get("seen_chunks") or prev_seen_list)
            no_new_ev = False

        envelope_role = exec_batch.terminal_role or ordered_tasks[-1].role or "retrieval"
        canonical_tasks = build_dag_task_summaries(
            outcomes,
            query_by_task=query_by_task or None,
            path_by_task=path_by_task or None,
        )

        # Compute accurate queried-PDF vs shard vs evidence-bearing-PDF counts for document fan-out batches
        queried_pdfs_all: list[str] = []
        completed_pdfs_all: list[str] = []
        failed_pdfs_all: list[str] = []
        skipped_pdfs_all: list[str] = []
        if batch_kind == "document":
            completed_id_set = set(completed_ids)
            failed_id_set = set(failed_ids)
            skipped_id_set = set(skipped_ids)
            for t in ordered_tasks:
                t_meta = t.metadata if isinstance(t.metadata, dict) else {}
                shard_paths: list[str] = []
                if "doc_shard_offset" in t_meta and "doc_shard_count" in t_meta and state_selected_pdfs:
                    try:
                        s_off = int(t_meta["doc_shard_offset"])
                        s_cnt = int(t_meta["doc_shard_count"])
                        if 0 <= s_off and s_cnt > 0 and s_off + s_cnt <= len(state_selected_pdfs):
                            shard_paths = state_selected_pdfs[s_off : s_off + s_cnt]
                    except (TypeError, ValueError):
                        shard_paths = []
                if not shard_paths:
                    t_pdf_single = str(t_meta.get("target_doc_id") or t_meta.get("target_pdf") or "").strip()
                    if t_pdf_single:
                        shard_paths = [t_pdf_single]
                    elif t.source_ids:
                        shard_paths = [str(s).strip() for s in t.source_ids if str(s).strip()]
                for sp in shard_paths:
                    if sp not in queried_pdfs_all:
                        queried_pdfs_all.append(sp)
                    if t.task_id in completed_id_set and sp not in completed_pdfs_all:
                        completed_pdfs_all.append(sp)
                    elif t.task_id in failed_id_set and sp not in failed_pdfs_all:
                        failed_pdfs_all.append(sp)
                    elif t.task_id in skipped_id_set and sp not in skipped_pdfs_all:
                        skipped_pdfs_all.append(sp)
        docs_with_evidence_count = len({
            str(d.get("source_path") or d.get("doc_id") or "").strip()
            for d in merged_docs
            if isinstance(d, dict) and str(d.get("source_path") or d.get("doc_id") or "").strip()
        })

        scoped_ctx = exec_batch.scoped_context_stats or {}
        batch_trace = {
            "agent": "task_scheduler",
            "action": "supervisor_parallel_batch_completed",
            "executor": "AgentTaskExecutor",
            "batch_id": batch_id,
            "batch_kind": batch_kind,
            "executed_roles": list(exec_batch.executed_roles),
            "terminal_role": envelope_role,
            "skipped_committed_ids": list(exec_batch.skipped_committed_ids),
            "total_tasks": len(ordered_tasks),
            "completed_tasks": len(completed_ids),
            "failed_tasks": len(failed_ids),
            "skipped_tasks": len(skipped_ids),
            "cancelled_tasks": len(cancelled_ids),
            "task_ids": child_task_ids,
            "child_task_ids": child_task_ids,
            "merged_docs_count": len(merged_docs),
            "scoped_context_stats": {
                "tasks_scoped": int(scoped_ctx.get("tasks_scoped", 0)),
                "avg_base_keys": scoped_ctx.get("avg_base_keys", 0.0),
                "avg_scoped_keys": scoped_ctx.get("avg_scoped_keys", 0.0),
                "avg_base_bytes": scoped_ctx.get("avg_base_bytes", 0),
                "avg_scoped_bytes": scoped_ctx.get("avg_scoped_bytes", 0),
                "avg_byte_reduction_ratio": scoped_ctx.get("avg_byte_reduction_ratio", 0.0),
            },
            "round_index": round_idx,
        }
        canonical_dag_trace: dict[str, Any] = (
            {
                "agent": "task_scheduler",
                "action": "document_fanout_dag_executed",
                "batch_id": batch_id,
                "child_task_ids": child_task_ids,
                "status": "completed" if completed_ids else "failed",
                "round_index": round_idx,
                "shard_count": len(ordered_tasks),
                "completed_shards": len(completed_ids),
                "document_count": len(queried_pdfs_all) or len(ordered_tasks),
                "completed_documents": len(completed_pdfs_all) if queried_pdfs_all else len(completed_ids),
                "failed_documents": len(failed_pdfs_all) if queried_pdfs_all else len(failed_ids),
                "skipped_documents": len(skipped_pdfs_all) if queried_pdfs_all else len(skipped_ids),
                "documents_with_evidence": docs_with_evidence_count,
                "merged_chunks": len(merged_docs),
                "tasks": canonical_tasks,
                "task_outcomes": {b["task_id"]: b["status"] for b in branch_summaries},
                "branches": branch_summaries,
            }
            if batch_kind == "document"
            else {
                "agent": "task_scheduler",
                "action": "research_dag_executed",
                "batch_id": batch_id,
                "child_task_ids": child_task_ids,
                "status": "completed" if completed_ids else "failed",
                "round_index": round_idx,
                "branch_count": len(ordered_tasks),
                "completed_branches": len(completed_ids),
                "failed_branches": len(failed_ids),
                "skipped_branches": len(skipped_ids),
                "merged_chunks": len(merged_docs),
                "tasks": canonical_tasks,
                "task_outcomes": {b["task_id"]: b["status"] for b in branch_summaries},
                "branches": branch_summaries,
            }
        )
        batch_no_new = bool(no_new_ev and prev_seen_list)
        batch_trace_entries: list[dict[str, Any]] = [*branch_schedule_traces, canonical_dag_trace, batch_trace]
        lead_task = ordered_tasks[0]
        lead_meta = lead_task.metadata or {}
        if lead_task.sender != "supervisor" and lead_meta.get("signature"):
            receipt_role = lead_task.role or envelope_role
            handoff_receipt = {
                "action": "agent_handoff_received",
                "agent": receipt_role,
                "sender": lead_task.sender,
                "recipient": receipt_role,
                "reason": lead_task.reason,
                "signature": lead_meta.get("signature"),
                "retry_count": lead_task.round_index,
                "task_id": batch_id,
            }
            if lead_meta.get("decision_id"):
                handoff_receipt["decision_id"] = lead_meta["decision_id"]
            if envelope_role == "retrieval":
                h_outcome_status = (
                    "failed"
                    if (not completed_ids and (failed_ids or skipped_ids or cancelled_ids))
                    else ("no_new_evidence" if batch_no_new else "evidence_retrieved")
                )
            elif envelope_role == "reader":
                h_outcome_status = (
                    "units_extracted"
                    if (exec_batch.merged_state_update.get("source_units") or [])
                    else "no_units"
                )
            else:
                h_outcome_status = "completed"
            handoff_outcome = {
                "action": "handoff_outcome_recorded",
                "agent": receipt_role,
                "sender": lead_task.sender,
                "recipient": receipt_role,
                "signature": lead_meta.get("signature"),
                "decision_id": lead_meta.get("decision_id"),
                "task_id": batch_id,
                "outcome_status": h_outcome_status,
            }
            batch_trace_entries = [handoff_receipt, *batch_trace_entries, handoff_outcome]

        batch_all_failed = bool(not completed_ids and (failed_ids or skipped_ids or cancelled_ids))
        batch_update: dict[str, Any] = {
            **exec_batch.merged_state_update,
            "committed_task_commits": dict(exec_batch.committed_commits),
            "tools_used": branch_tools_used,
            "agent_messages": branch_messages,
            "reasoning_trace": batch_trace_entries,
        }
        if has_retrieval_tasks:
            batch_update["retrieved_docs"] = merged_docs
            batch_update["seen_chunks"] = merged_seen
            batch_update["no_new_evidence"] = batch_no_new
        if batch_all_failed:
            batch_update["status"] = "failed" if failed_ids else ("cancelled" if cancelled_ids else "insufficient")

        existing_schema = {
            **(state.get("document_schema") or {}),
            **(batch_update.get("document_schema") or {}),
        }
        if batch_kind == "document":
            existing_schema["document_fanout"] = canonical_dag_trace
        if has_retrieval_tasks and isinstance(existing_schema.get("research_dag"), dict):
            synced_dag = sync_dag_manifest_from_retrieval(
                existing_schema["research_dag"],
                canonical_dag_trace if batch_kind != "document" else None,
                retrieved_count=len(merged_docs),
                round_index=int(state.get("dag_round_index") or 0),
            )
            if not synced_dag.get("nodes"):
                newly_executed = max(0, len(ordered_tasks) - len(exec_batch.skipped_committed_ids))
                synced_dag["total_tasks"] = int(synced_dag.get("total_tasks") or 0) + newly_executed
            existing_schema["research_dag"] = synced_dag
        existing_schema["evidence_store"] = EvidenceStore.from_state({**state, **batch_update}).to_dict()
        batch_update["document_schema"] = existing_schema

        if isinstance(exec_batch.terminal_output.get("agent_decision"), dict):
            batch_update["agent_decision"] = exec_batch.terminal_output["agent_decision"]

        batch_task = AgentTask(
            role=envelope_role,
            objective=f"Aggregate parallel {batch_kind} batch ({len(ordered_tasks)} tasks)",
            sender="supervisor",
            reason=f"parallel_{batch_kind}_batch",
            round_index=round_idx,
            task_id=batch_id,
            parent_task_id=batch_parent_id,
            correlation_id=batch_corr,
            run_id=batch_run_id,
            dependencies=tuple(child_task_ids),
            status="completed" if completed_ids else "failed",
            metadata={
                "parallel_batch": True,
                "is_aggregate_batch": True,
                "executor": "AgentTaskExecutor",
                "batch_id": batch_id,
                "batch_kind": batch_kind,
                "child_task_ids": child_task_ids,
            },
        )
        wrapped = _attach_protocol_envelope(
            envelope_role,
            state,
            batch_update,
            batch_task,
            batch_id=batch_id,
            child_task_ids=tuple(child_task_ids),
            summary_extra={
                "parallel_batch": True,
                "executor": "AgentTaskExecutor",
                "executed_roles": list(exec_batch.executed_roles),
                "terminal_role": envelope_role,
                "skipped_committed_count": len(exec_batch.skipped_committed_ids),
                "batch_id": batch_id,
                "batch_kind": batch_kind,
                "child_task_count": len(child_task_ids),
                "completed_tasks": len(completed_ids),
                "failed_tasks": len(failed_ids),
                "skipped_tasks": len(skipped_ids),
                "cancelled_tasks": len(cancelled_ids),
            },
        )
        wrapped["agent_decision"] = None
        return wrapped

    def _make_graph_node(
        fn: Callable[[AgentState], dict[str, Any]],
        *,
        inference_mode: str | None = None,
    ) -> RunnableLambda:
        """Bind `RunConfig` (and optional `agent_inference_mode`) for BOTH sync `.invoke()` and non-blocking async `.astream()`/`.ainvoke()`."""
        def _sync(state: AgentState) -> dict[str, Any]:
            with use_run_config(run_config):
                if inference_mode:
                    with agent_inference_mode(inference_mode):
                        return fn(state)
                return fn(state)

        async def _async(state: AgentState) -> dict[str, Any]:
            return await asyncio.to_thread(_sync, state)

        return RunnableLambda(_sync, afunc=_async)

    workflow = StateGraph(AgentState)

    # Bind the snapshot at the node boundary, supporting both sync `.invoke()` and non-blocking async `.astream()`.
    def _router_wrapper(state: AgentState) -> dict[str, Any]:
        out = orchestrator_router_node(
            state,
            planner_llm_fn=planner_llm_fn,
            execution_mode=mode,
        )
        out["supervisor_mode"] = effective_supervisor_mode
        if graph_disabled_handoffs:
            out["disabled_agent_handoffs"] = list(dict.fromkeys([
                *graph_disabled_handoffs,
                *(str(r).strip().lower() for r in (state.get("disabled_agent_handoffs") or []) if isinstance(r, str) and r.strip()),
            ]))
        if hub_mode:
            out["last_result"] = {}
            out["pending_tasks"] = []
        return out

    workflow.add_node("orchestrator_router", _make_graph_node(_router_wrapper))
    workflow.add_node("scout_node", _make_graph_node(_run_scout, inference_mode=scout_mode))
    for role in ("retrieval", "reader", "summarizer", "fact_checker"):
        workflow.add_node(f"{role}_node", _make_graph_node(partial(run_specialist, role)))
    workflow.add_node("escalation_node", _make_graph_node(_escalation))
    workflow.add_node("writer_node", _make_graph_node(_writer_node))
    if comparison_enabled:
        workflow.add_node("comparison_review_node", _make_graph_node(_comparison_review))

    valid_entry_nodes = [
        "orchestrator_router",
        "scout_node",
        "retrieval_node",
        "reader_node",
        "summarizer_node",
        "fact_checker_node",
        "writer_node",
        "escalation_node",
    ]
    if comparison_enabled:
        valid_entry_nodes.append("comparison_review_node")
    if hub_mode:
        def _hub_wrapper(state: AgentState) -> dict[str, Any]:
            scoped = state
            if graph_disabled_handoffs:
                merged_dis = list(dict.fromkeys([
                    *graph_disabled_handoffs,
                    *(str(r).strip().lower() for r in (state.get("disabled_agent_handoffs") or []) if isinstance(r, str) and r.strip()),
                ]))
                scoped = {**state, "disabled_agent_handoffs": merged_dis}
            return supervisor_hub_step(
                scoped,
                comparison_plan=comparison_enabled,
                allow_scout_handoff=_effective_scout_handoff_allowed(scoped),
                parallel_retrieval=parallel_retrieval,
                parallel_policy=resolved_par_policy,
                arbiter_llm_fn=arbiter_llm_fn,
                execution_mode=mode,
            )

        workflow.add_node("supervisor_node", _make_graph_node(_hub_wrapper))
        workflow.add_node("parallel_dispatch_node", _make_graph_node(_parallel_dispatch_node))
        valid_entry_nodes.extend(["supervisor_node", "parallel_dispatch_node"])

    if start_at_node and start_at_node in valid_entry_nodes and start_at_node != "orchestrator_router":
        workflow.add_conditional_edges(
            START,
            lambda _state, _target=start_at_node: _target,
            valid_entry_nodes,
        )
    else:
        workflow.add_edge(START, "orchestrator_router")

    if hub_mode:
        # True Hub-and-Spoke Multi-Agent Topology:
        # Planner -> Supervisor Hub <-> all specialist nodes (+ controlled parallel batch dispatch);
        # ZERO hardcoded edges between specialists!
        hub_targets = [
            "scout_node",
            "retrieval_node",
            "parallel_dispatch_node",
            "reader_node",
            "summarizer_node",
            "fact_checker_node",
            "writer_node",
            "escalation_node",
            END,
        ]
        if comparison_enabled:
            hub_targets.append("comparison_review_node")
        workflow.add_edge("orchestrator_router", "supervisor_node")
        workflow.add_conditional_edges("supervisor_node", route_from_supervisor_hub, hub_targets)
        if p2p_enabled:
            # Phase 5C: Bounded Peer-to-Peer Direct Handoff Edges (`hybrid_p2p`)
            # Accepted peer offers transition directly between authorized specialist pairs without
            # going through SupervisorHub; rejected or budget-capped offers escalate back to Hub.
            _p2p_edges: dict[str, list[str]] = {
                "reader_node": ["retrieval_node", "supervisor_node"],
                "summarizer_node": ["retrieval_node", "supervisor_node"],
                "fact_checker_node": ["retrieval_node", "supervisor_node"],
                "writer_node": ["summarizer_node", "supervisor_node"],
            }

            def _make_p2p_router(source_node: str, allowed_targets: list[str]):
                expected_sender = source_node.replace("_node", "")

                def _route_peer(st: AgentState) -> str:
                    p2p = st.get("peer_negotiation_outcome")
                    if isinstance(p2p, dict) and p2p.get("status") == "accepted":
                        if (expected_sender in (st.get("disabled_agent_handoffs") or [])
                                or st.get("processing_status") == "CANCELLED"
                                or p2p.get("round_index") != int(st.get("retry_count") or 0) - 1
                                or not p2p.get("policy_signature")):
                            return "supervisor_node"
                        if str(p2p.get("sender") or "") == expected_sender:
                            dest = f"{p2p.get('recipient')}_node"
                            if dest in allowed_targets:
                                return dest
                    return "supervisor_node"

                return _route_peer

            for specialist_node in _HUB_SPECIALIST_RETURN_NODES:
                if specialist_node in _p2p_edges:
                    targets_for_node = _p2p_edges[specialist_node]
                    workflow.add_conditional_edges(
                        specialist_node,
                        _make_p2p_router(specialist_node, targets_for_node),
                        targets_for_node,
                    )
                else:
                    workflow.add_edge(specialist_node, "supervisor_node")
        else:
            for specialist_node in _HUB_SPECIALIST_RETURN_NODES:
                workflow.add_edge(specialist_node, "supervisor_node")
        if comparison_enabled:
            workflow.add_edge("comparison_review_node", "supervisor_node")
        workflow.add_edge("escalation_node", END)
        return workflow.compile()

    workflow.add_conditional_edges("orchestrator_router", route_after_router, ["scout_node", "retrieval_node"])
    workflow.add_conditional_edges("scout_node", route_after_scout, ["retrieval_node", END])
    if comparison_enabled:
        workflow.add_conditional_edges(
            "retrieval_node",
            _after_retrieval,
            ["reader_node", "retrieval_node", "scout_node", "comparison_review_node", "writer_node", END],
        )
        workflow.add_conditional_edges(
            "reader_node",
            _after_reader,
            ["summarizer_node", "retrieval_node", "reader_node", "scout_node", "comparison_review_node", END],
        )
        workflow.add_conditional_edges(
            "comparison_review_node", _after_comparison_review,
            ["retrieval_node", "reader_node", "comparison_review_node", "scout_node", END],
        )
    else:
        workflow.add_conditional_edges(
            "retrieval_node",
            route_after_retrieval,
            ["reader_node", "retrieval_node", "scout_node", "writer_node"],
        )
        workflow.add_conditional_edges(
            "reader_node",
            route_after_reader,
            ["summarizer_node", "retrieval_node", "reader_node", "scout_node"],
        )

    correction_targets = ["retrieval_node", "reader_node", "summarizer_node"]
    workflow.add_conditional_edges(
        "summarizer_node", route_after_summarizer, [*correction_targets, "fact_checker_node"]
    )
    workflow.add_conditional_edges(
        "fact_checker_node", route_after_fact_check, [*correction_targets, "scout_node", "writer_node", "escalation_node"]
    )
    workflow.add_conditional_edges(
        "writer_node", route_after_writer, ["summarizer_node", "fact_checker_node", END]
    )
    workflow.add_edge("escalation_node", END)

    return workflow.compile()


build_graph = build_research_rag_graph

