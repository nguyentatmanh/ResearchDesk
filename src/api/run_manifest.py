"""Record research settings at admission and read observations from the same run."""

from typing import Any

from core.config import RunConfig, use_run_config
from core.comparison_plan import COMPARISON_SCHEDULE
from core.coordination import reflection_limit
from core.task_scheduler import ParallelPolicy, resolve_parallel_policy
from core.token_usage import TOKEN_BUDGET_EXHAUSTED, TOKEN_USAGE_ACTION
from core.worker_observations import PROVIDER_INFERENCE_ACTION, WORKER_INFERENCE_ACTION
from modes.registry import normalize_mode, resolve_agent_modes


RUN_MANIFEST_ACTION = "run_manifest"


def manifest_event(
    config: RunConfig, *, mode: str | None, auto_scout: bool, scout_enabled: bool,
    reflection_loops: int | None, parallel_retrieval: bool | None = False,
    parallel_policy: ParallelPolicy | str | None = None,
    independent_task_count: int = 1,
    comparison_plan: bool = False,
    token_budget: int | None = None,
    supervisor_mode: str | None = None,
) -> dict[str, Any]:
    with use_run_config(config):
        limit = reflection_limit({} if reflection_loops is None else {"max_reflection_loops": reflection_loops})

    raw_supervisor_mode = str(
        supervisor_mode
        if supervisor_mode is not None
        else getattr(config, "SUPERVISOR_MODE", "hub")
    ).strip().lower()
    resolved_supervisor_mode = (
        raw_supervisor_mode
        if raw_supervisor_mode in {"pipeline", "hub", "hybrid_p2p"}
        else "hub"
    )
    resolved_policy = resolve_parallel_policy(parallel_retrieval, parallel_policy)
    effective_parallel = (
        resolved_policy == ParallelPolicy.ENABLED
        or (resolved_policy == ParallelPolicy.AUTO and int(independent_task_count) >= 2)
    )
    agent_modes = resolve_agent_modes(config, mode)
    retrieval_mode = str(agent_modes.get("retrieval") or config.EXECUTION_MODE or "").strip().lower()
    if retrieval_mode == "hybrid":
        manifest_dense = bool(config.HYBRID_DENSE_ENABLED)
        manifest_page_div = True
        manifest_rerank = bool(config.HYBRID_RERANK_ENABLED)
        manifest_keep_prefix = int(config.HYBRID_RERANK_KEEP_PREFIX)
    elif retrieval_mode == "gpu_max":
        manifest_dense = bool(config.GPU_MAX_DENSE_ENABLED)
        manifest_page_div = True
        manifest_rerank = bool(config.GPU_MAX_RERANK_ENABLED)
        manifest_keep_prefix = int(config.GPU_MAX_RERANK_KEEP_PREFIX)
    elif retrieval_mode == "gpu_finetune":
        manifest_dense = bool(config.GPU_FINETUNE_DENSE_ENABLED)
        manifest_page_div = bool(config.GPU_FINETUNE_PAGE_DIVERSITY_ENABLED)
        manifest_rerank = bool(config.GPU_FINETUNE_RERANK_ENABLED)
        manifest_keep_prefix = int(config.GPU_FINETUNE_RERANK_KEEP_PREFIX)
    elif retrieval_mode == "cpu_max":
        manifest_dense = bool(config.CPU_MAX_DENSE_ENABLED)
        manifest_page_div = True
        manifest_rerank = False
        manifest_keep_prefix = 0
    elif retrieval_mode == "gemini":
        manifest_dense = bool(config.GEMINI_DENSE_ENABLED)
        manifest_page_div = True
        manifest_rerank = False
        manifest_keep_prefix = 0
    else:
        manifest_dense = False
        manifest_page_div = False
        manifest_rerank = False
        manifest_keep_prefix = 0
    parallel_pilot_enabled = bool(effective_parallel and agent_modes["retrieval"] == "cpu_min")
    parallel_mode = (
        "cpu_min_pilot"
        if parallel_pilot_enabled
        else ("research_dag" if effective_parallel else "disabled")
    )
    # Allowlist replay metadata. RunConfig also contains provider credentials and private paths.
    return {
        "action": RUN_MANIFEST_ACTION,
        "schema_version": 1,
        "configuration": {
            "execution_mode": config.EXECUTION_MODE,
            "mode_override": normalize_mode(mode) if mode else None,
            "supervisor_mode": resolved_supervisor_mode,
            "agent_modes": agent_modes,
            "auto_scout_requested": auto_scout,
            "auto_scout_enabled": scout_enabled,
            "comparison_plan_requested": comparison_plan,
            "comparison_plan_enabled": bool(comparison_plan),
            "token_budget": token_budget,
            "remote_inference_configured": bool(config.REMOTE_INFERENCE_URL),
            "local_cpu_configured": bool(config.LOCAL_CPU_URL),
            "models": {
                "default_llm": config.DEFAULT_LLM_MODEL,
                "fallback_llm": config.FALLBACK_LLM_MODEL,
                "local_cpu": config.LOCAL_CPU_MODEL,
                "embedding": config.EMBEDDING_MODEL,
                "fallback_embedding": config.FALLBACK_EMBEDDING_MODEL,
                "reranker": config.RERANKER_MODEL,
            },
            "retrieval": {
                "parallel_policy": resolved_policy.value,
                "parallel_requested": bool(effective_parallel),
                "parallel_enabled": bool(effective_parallel),
                "parallel_mode": parallel_mode,
                "parallel_pilot_cpu_min": parallel_pilot_enabled,
                "dense_enabled": manifest_dense,
                "page_diversity_enabled": manifest_page_div,
                "rerank_enabled": manifest_rerank,
                "rerank_keep_prefix": manifest_keep_prefix,
            },
            "figures": {
                "vision_provider": config.FIGURE_VISION_PROVIDER,
                "vision_model": config.FIGURE_VISION_MODEL,
                "ocr_language": config.FIGURE_OCR_LANGUAGE,
            },
            "limits": {
                "reflection_loops": limit,
                "requested_reflection_loops": reflection_loops,
                "default_max_internal_retry": config.DEFAULT_MAX_INTERNAL_RETRY,
                "max_factcheck_calls": config.MAX_FACTCHECK_CALLS,
                "max_retrieved_chunks": config.MAX_RETRIEVED_CHUNKS,
                "top_k_rerank": config.TOP_K_RERANK,
                "remote_timeout_seconds": config.REMOTE_TIMEOUT_SECONDS,
            },
        },
    }


def _component(details: Any, fields: set[str]) -> dict[str, Any]:
    return {key: value for key, value in details.items() if key in fields} if isinstance(details, dict) else {}


_RETRIEVAL_TRACE_ACTIONS = {
    "gpu_finetune_retrieval_completed",
    "hybrid_retrieval_completed",
    "gemini_retrieval_completed",
    "cpu_min_agentic_retrieval_completed",
    "cpu_max_retrieval_completed",
    "gpu_max_retrieval_completed",
}


def _retrieval_attempts(trace: list[dict[str, Any]]) -> list[dict[str, Any]]:
    attempts = []
    for event in trace:
        action = str(event.get("action") or "")
        if action not in _RETRIEVAL_TRACE_ACTIONS and not action.startswith("Truy hồi Hybrid"):
            continue
        details = event.get("details")
        if not isinstance(details, dict):
            continue
        attempt: dict[str, Any] = {
            "top_k": details.get("top_k"),
            "retrieved_count": details.get("retrieved_count"),
            "dense": _component(details.get("dense"), {"status", "backend", "reason", "model", "revision", "dimension", "admitted_passages"}),
            "rerank": _component(details.get("rerank"), {"status", "reason", "model", "revision", "changed", "kept_prefix"}),
        }
        if action != "gpu_finetune_retrieval_completed":
            attempt["action"] = action
        if details.get("strategy_used"):
            attempt["strategy_used"] = details["strategy_used"]
        if details.get("cross_lingual_queries"):
            attempt["cross_lingual_queries"] = list(details["cross_lingual_queries"])
        if details.get("fallback_chain"):
            attempt["fallback_chain"] = list(details["fallback_chain"])
        attempts.append(attempt)
    return attempts


def _reported_revision(inferences: list[dict[str, Any]], component: str) -> str | None:
    calls = [
        call for call in inferences
        if call["component"] == component and call["status"] in {"reported", "unreported", "cache_hit"}
    ]
    if not calls or any(call["status"] != "reported" for call in calls):
        return None
    identities = {(call["model"], call["revision"], call.get("adapter_sha256")) for call in calls}
    if len(identities) == 1:
        _, revision, _ = identities.pop()
        return revision
    return None


def get_run_manifest(record: dict[str, Any]) -> dict[str, Any] | None:
    """Assemble the manifest from persisted admission, sources and run-local observations."""
    trace = [event for event in record.get("reasoning_trace") or [] if isinstance(event, dict)]
    admission = next((event for event in trace if event.get("action") == RUN_MANIFEST_ACTION), None)
    if admission is None:
        return None
    inferences = [
        {key: value for key, value in event.items() if key != "action"}
        for event in trace if event.get("action") == WORKER_INFERENCE_ACTION
    ]
    provider_inferences = [
        {key: value for key, value in event.items() if key != "action"}
        for event in trace if event.get("action") == PROVIDER_INFERENCE_ACTION
    ]
    usage = None
    if "token_budget" in admission["configuration"]:
        calls = [
            {key: value for key, value in event.items() if key != "action"}
            for event in trace if event.get("action") == TOKEN_USAGE_ACTION
        ]
        reported = [call for call in calls if call["status"] == "reported"]
        exhausted = any(event.get("answer_status") == TOKEN_BUDGET_EXHAUSTED for event in trace)
        usage = {
            "total_tokens": sum(call["total_tokens"] for call in reported),
            "reported_calls": len(reported),
            "unreported_calls": len(calls) - len(reported),
            "complete": len(reported) == len(calls) and (record["status"] == "completed" or exhausted),
            "calls": calls,
        }
    retrieval_schedules = [
        event["details"] for event in trace if event.get("action") == "retrieval_task_schedule"
    ]
    parallel_dag_executions = [
        {
            "action": event.get("action"),
            "status": event.get("status"),
            "round_index": int(event.get("round_index", 0) or 0),
            "branch_count": int(
                event.get("branch_count")
                or event.get("document_count")
                or event.get("total_tasks")
                or event.get("completed_branches")
                or event.get("completed_documents")
                or 0
            ),
            "completed_branches": int(
                event.get("completed_branches")
                or event.get("completed_documents")
                or event.get("completed_tasks")
                or 0
            ),
            "merged_chunks": int(event.get("merged_chunks") or event.get("merged_docs_count") or 0),
        }
        for event in trace
        if event.get("action") in {
            "research_dag_executed",
            "document_fanout_dag_executed",
            "supervisor_parallel_batch_completed",
        }
        and event.get("status") != "skipped"
    ]
    run_outcome_event = next(
        (event for event in reversed(trace) if event.get("action") == "run_outcome"),
        None,
    )
    observed_verification_status = (
        run_outcome_event.get("verification_status")
        if isinstance(run_outcome_event, dict)
        else None
    )
    if not observed_verification_status:
        audit_ev = next(
            (event.get("citation_audit") for event in reversed(trace) if event.get("action") == "citation_audit" and isinstance(event.get("citation_audit"), dict)),
            None,
        )
        if isinstance(audit_ev, dict):
            observed_verification_status = audit_ev.get("verification_status")
    return {
        "schema_version": admission["schema_version"],
        "run_id": record["id"],
        "status": record["status"],
        "created_at": record["created_at"],
        "configuration": admission["configuration"],
        "documents": [
            {key: document[key] for key in ("id", "name", "sha256")} for document in record.get("documents") or []
        ],
        "observed": {
            "verification_status": observed_verification_status,
            "token_usage": usage,
            "retrieval_attempts": _retrieval_attempts(trace),
            "retrieval_schedules": retrieval_schedules,
            "parallel_dag_executions": parallel_dag_executions,
            "parallel_execution_observed": bool(retrieval_schedules or parallel_dag_executions),
            "comparison_schedules": [event["details"] for event in trace if event.get("action") == COMPARISON_SCHEDULE],
            "worker_inference": inferences,
            "provider_inference": provider_inferences,
            "generator_revision": _reported_revision(inferences, "generator"),
            "verifier_revision": _reported_revision(inferences, "verifier"),
        },
    }


_TRACE_MODE_PREFIXES: tuple[tuple[str, str], ...] = (
    ("hybrid_", "hybrid"),
    ("gpu_finetune_", "gpu_finetune"),
    ("gpu_ft_", "gpu_finetune"),
    ("kaggle_fn_", "gpu_finetune"),
    ("gpu_max_", "gpu_max"),
    ("kaggle_max_", "gpu_max"),
    ("gemini_", "gemini"),
    ("cpu_max_", "cpu_max"),
    ("cpu_min_", "cpu_min"),
)


def _safe_normalize_mode(raw: Any) -> str | None:
    if not isinstance(raw, str) or not raw.strip():
        return None
    cleaned = raw.strip().lower()
    if cleaned == "custom":
        return "custom"
    try:
        return normalize_mode(cleaned)
    except ValueError:
        return cleaned


def resolve_run_execution_mode(
    record: dict[str, Any],
    manifest: dict[str, Any] | None = None,
) -> str | None:
    """Resolve the persisted execution mode of a run so history reloads never drift when GPU goes offline."""
    resolved_manifest = manifest if isinstance(manifest, dict) else get_run_manifest(record)
    config = resolved_manifest.get("configuration") if isinstance(resolved_manifest, dict) else None
    if isinstance(config, dict):
        mode_override = _safe_normalize_mode(config.get("mode_override"))
        if mode_override:
            return mode_override
        agent_modes = config.get("agent_modes")
        if isinstance(agent_modes, dict) and agent_modes:
            normalized_vals = [
                m for m in (_safe_normalize_mode(v) for v in agent_modes.values()) if m
            ]
            if normalized_vals:
                unique_vals = set(normalized_vals)
                return next(iter(unique_vals)) if len(unique_vals) == 1 else "custom"
        exec_mode = _safe_normalize_mode(config.get("execution_mode"))
        if exec_mode:
            return exec_mode

    for event in reversed(record.get("reasoning_trace") or []):
        if not isinstance(event, dict):
            continue
        action = str(event.get("action") or "").strip().lower()
        agent = str(event.get("agent") or event.get("node") or "").strip().lower()
        for prefix, mode_name in _TRACE_MODE_PREFIXES:
            if action.startswith(prefix) or agent.startswith(prefix):
                return mode_name
    return None
