"""
Hardware Accelerator & Real-Time Backend Capability Probe for:
  - Lenovo ThinkBook 14 G8+ AHP (AMD Ryzen 7 H 255 + AMD Radeon 780M 12-CU RDNA3 iGPU + 32GB LPDDR5X-7500)
  - Automatic OLLAMA_VULKAN=1 & AVX-512 environment optimization
  - Real-time capability probing across all 5 backends for Hybrid Orchestration
"""

from __future__ import annotations

import os
import threading
import time
from typing import Any, Optional
import httpx

from core.config import get_run_settings, is_modal_serverless_url
from core.task_scheduler import (
    TaskCancelledError,
    cancellable_get,
    get_current_cancel_event,
    get_remaining_task_timeout,
    is_task_cancelled,
    raise_if_task_cancelled,
    register_cancel_hook,
)
from utils.logger import logger


# Automatically set Radeon 780M Vulkan acceleration environment variables for Ollama / ONNX
os.environ.setdefault("OLLAMA_VULKAN", "1")
os.environ.setdefault("OLLAMA_FLASH_ATTENTION", "1")
os.environ.setdefault("OLLAMA_KEEP_ALIVE", "30m")
os.environ.setdefault("OMP_NUM_THREADS", "8")


_PROBE_CACHE: tuple[tuple[Any, ...], float, dict[str, Any]] | None = None
_PROBE_LOCK = threading.RLock()
_PROBE_IN_FLIGHT: dict[tuple[Any, ...], threading.Event] = {}


def _wait_for_in_flight_probe(event: threading.Event, *, max_wait: float = 2.0) -> bool:
    """
    Bounded single-flight waiter that honors the waiting task's own deadline and cooperative
    cancellation without ever cancelling or modifying the leader's probe event.
    """
    raise_if_task_cancelled("probe_single_flight_wait_entry")
    wait_budget = max(0.01, float(max_wait))
    rem = get_remaining_task_timeout()
    if rem is not None:
        if rem <= 0:
            raise TaskCancelledError("Scheduled task deadline exhausted while waiting for capability probe.")
        wait_budget = min(wait_budget, rem)

    cancel_ev = get_current_cancel_event()
    if cancel_ev is None and rem is None:
        return event.wait(timeout=wait_budget)

    end_at = time.monotonic() + wait_budget
    wake = threading.Event()
    unregister = register_cancel_hook(wake.set)
    try:
        while not event.is_set():
            raise_if_task_cancelled("probe_single_flight_wait")
            cur_rem = get_remaining_task_timeout()
            if cur_rem is not None and cur_rem <= 0:
                raise TaskCancelledError("Scheduled task deadline exhausted while waiting for capability probe.")
            slice_rem = end_at - time.monotonic()
            if slice_rem <= 0:
                return event.is_set()
            if event.wait(timeout=min(0.02, slice_rem)):
                return True
            if wake.is_set() or is_task_cancelled():
                raise_if_task_cancelled("probe_single_flight_wait_aborted")
        return True
    finally:
        unregister()


def get_local_hardware_profile() -> dict[str, Any]:
    """Report host hardware and include psutil details when available."""
    import platform

    try:
        import psutil
    except ImportError:
        psutil = None

    cpu_name = platform.processor() or platform.machine() or "Host Processor"
    cores_physical = psutil.cpu_count(logical=False) if psutil else None
    cores_logical = os.cpu_count() or 1
    core_count = f"{cores_physical}C/{cores_logical}T" if cores_physical else f"{cores_logical}T"

    ram_gb = round(psutil.virtual_memory().total / (1024 ** 3)) if psutil else None

    node_name = platform.node() or "Local Host"
    system_os = f"{platform.system()} {platform.release()}"

    igpu_desc = "Auto-detected Accelerator"
    if "AMD" in cpu_name.upper():
        igpu_desc = "AMD Radeon Graphics (Vulkan / ROCm compatible)"
    elif "INTEL" in cpu_name.upper():
        igpu_desc = "Intel Iris / Arc Graphics (OpenVINO compatible)"
    elif "APPLE" in cpu_name.upper() or platform.system() == "Darwin":
        igpu_desc = "Apple Silicon Metal Acceleration"

    return {
        "device": node_name,
        "os": system_os,
        "cpu": f"{cpu_name} ({core_count})",
        "igpu": igpu_desc,
        "ram_gb": ram_gb,
        "ollama_vulkan_enabled": os.environ.get("OLLAMA_VULKAN") == "1",
        "recommended_cpu_min_model": "qwen2.5:1.5b",
        "recommended_cpu_max_model": "qwen2.5:7b-instruct",
    }


def probe_ollama_models(base_url: Optional[str] = None, timeout: float = 0.6) -> dict[str, Any]:
    """Checks if local Ollama server is running and lists installed models."""
    settings = get_run_settings()
    url = (base_url or settings.LOCAL_CPU_URL or "http://localhost:11434").rstrip("/")
    try:
        resp = cancellable_get(f"{url}/api/tags", timeout=timeout)
        if resp.status_code == 200:
            data = resp.json()
            models = [m.get("name", "") for m in data.get("models", []) if m.get("name")]
            # Select best small model for CPU Min and best 7B/8B model for CPU Max
            small_model = next(
                (m for m in models if any(k in m.lower() for k in ["1.5b", "1.7b", "0.5b", "3b"])),
                models[0] if models else settings.LOCAL_CPU_MODEL,
            )
            large_model = next(
                (m for m in models if any(k in m.lower() for k in ["7b", "8b", "14b", "qwen3", "qwen2.5"])),
                models[0] if models else "qwen2.5:7b-instruct",
            )
            return {
                "online": True,
                "url": url,
                "models": models,
                "cpu_min_model": small_model,
                "cpu_max_model": large_model,
            }
    except TaskCancelledError:
        raise
    except Exception:
        pass
    return {
        "online": False,
        "url": url,
        "models": [],
        "cpu_min_model": settings.LOCAL_CPU_MODEL or "qwen2.5:1.5b",
        "cpu_max_model": "qwen2.5:7b-instruct",
    }


_UNREADY_WORKER_STATUSES = frozenset({
    "degraded",
    "starting",
    "starting_or_offline",
    "offline",
    "stopped",
    "error",
    "switching",
    "unhealthy",
    "initializing",
    "failed",
})


def _is_health_payload_ready(data: dict[str, Any]) -> tuple[bool, str]:
    """
    Strictly validates readiness signals from Kaggle Finetune Server and Supervisor Gateway `/health`
    payloads so an HTTP 200 degraded/starting/empty worker is never treated as `online=True`.
    """
    if not isinstance(data, dict) or not data:
        return False, "empty_or_invalid_health_payload"
    if data.get("ready") is False:
        return False, "ready_false"
    if data.get("mandatory_ready") is False:
        return False, "mandatory_ready_false"

    top_status = str(data.get("status") or "").strip().lower()
    if top_status in _UNREADY_WORKER_STATUSES:
        return False, f"status_{top_status}"

    runtime_status = str(data.get("runtime_status") or "").strip().lower()
    if runtime_status and runtime_status not in {"running", "online", "ready", "ok"}:
        return False, f"runtime_{runtime_status}"

    transition_state = str(data.get("transition_state") or "").strip().lower()
    if transition_state and transition_state != "ready":
        return False, f"transition_{transition_state}"

    if "active_worker" in data and not data.get("active_worker"):
        return False, "no_active_worker"

    worker_health = data.get("worker_health")
    if isinstance(worker_health, dict):
        if worker_health.get("ready") is False or worker_health.get("mandatory_ready") is False:
            return False, "worker_health_not_ready"
        wh_status = str(worker_health.get("status") or "").strip().lower()
        wh_wstatus = str(worker_health.get("worker_status") or "").strip().lower()
        if wh_status in _UNREADY_WORKER_STATUSES:
            return False, f"worker_health_{wh_status}"
        if wh_wstatus in _UNREADY_WORKER_STATUSES:
            return False, f"worker_status_{wh_wstatus}"

    # Require at least one positive readiness/identity signal (rejects `{}` or arbitrary HTTP 200 JSON)
    has_positive_signal = bool(
        data.get("ready") is True
        or data.get("mandatory_ready") is True
        or top_status in {"online", "ok", "healthy", "ready"}
        or runtime_status in {"running", "online", "ready", "ok"}
        or transition_state == "ready"
        or bool(str(data.get("active_worker") or "").strip())
        or bool(str(data.get("pipeline") or "").strip())
        or bool(str(data.get("model") or data.get("base_model") or "").strip())
        or (
            isinstance(worker_health, dict)
            and (
                worker_health.get("ready") is True
                or str(worker_health.get("status") or "").strip().lower() in {"online", "ok", "healthy", "ready"}
                or str(worker_health.get("worker_status") or "").strip().lower() in {"online", "ok", "healthy", "ready"}
            )
        )
    )
    if not has_positive_signal:
        return False, "missing_readiness_signal"

    return True, "ready"


def _normalize_worker_capabilities(
    data: dict[str, Any],
    worker_health: dict[str, Any],
    *,
    adapters: list[str],
    is_32b: bool,
    active_worker: str,
    has_explicit_caps: bool,
) -> dict[str, bool]:
    """
    Normalizes both Supervisor Gateway (`active_worker_capabilities` / `worker_health.capabilities`
    using `fact_checker_nli`) and direct Finetune Server (`capabilities` using `factcheck` /
    `qwen_cluster`, plus `active_models` / `loaded_adapters`) into one canonical per-role dict.
    """
    raw_caps: dict[str, Any] = {}
    if isinstance(worker_health.get("capabilities"), dict):
        raw_caps.update(worker_health["capabilities"])
    if isinstance(data.get("capabilities"), dict):
        raw_caps.update(data["capabilities"])
    if isinstance(data.get("active_worker_capabilities"), dict):
        raw_caps.update(data["active_worker_capabilities"])

    raw_active_models = (
        data.get("active_models")
        if isinstance(data.get("active_models"), list)
        else (worker_health.get("active_models") if isinstance(worker_health.get("active_models"), list) else None)
    )
    active_models_set = {str(m).strip().lower() for m in (raw_active_models or []) if isinstance(m, str)}
    adapters_set = {str(a).strip().lower() for a in adapters if isinstance(a, str)}

    if "fact_checker_nli" in raw_caps:
        fact_checker_nli = bool(raw_caps["fact_checker_nli"])
    elif "factcheck" in raw_caps:
        fact_checker_nli = bool(raw_caps["factcheck"])
    elif raw_active_models is not None:
        fact_checker_nli = ("factcheck" in active_models_set) or ("fact_checker_nli" in active_models_set)
    elif "nli_loaded" in data:
        fact_checker_nli = bool(data["nli_loaded"])
    elif has_explicit_caps:
        fact_checker_nli = False
    else:
        fact_checker_nli = not is_32b

    if "embedding" in raw_caps:
        embedding = bool(raw_caps["embedding"])
    elif raw_active_models is not None:
        embedding = "embedding" in active_models_set
    elif has_explicit_caps:
        embedding = False
    else:
        embedding = not is_32b

    if "reranker" in raw_caps:
        reranker = bool(raw_caps["reranker"])
    elif raw_active_models is not None:
        reranker = "reranker" in active_models_set
    elif has_explicit_caps:
        reranker = False
    else:
        reranker = not is_32b

    if "layout_reader" in raw_caps:
        layout_reader = bool(raw_caps["layout_reader"])
    elif raw_active_models is not None:
        layout_reader = "layout_reader" in active_models_set
    else:
        layout_reader = False

    vllm_32b = bool(raw_caps["vllm_32b_awq"]) if "vllm_32b_awq" in raw_caps else bool(is_32b or active_worker == "gpu_max")

    qwen_roles: dict[str, bool] = {}
    for role_name in ("router", "generator", "critic", "writer"):
        if role_name in raw_caps:
            qwen_roles[role_name] = bool(raw_caps[role_name])
        elif "qwen_cluster" in raw_caps:
            qwen_roles[role_name] = bool(raw_caps["qwen_cluster"]) and (not adapters_set or role_name in adapters_set)
        elif has_explicit_caps:
            qwen_roles[role_name] = (role_name in adapters_set) or (
                "qwen_cluster" in active_models_set and (not adapters_set or role_name in adapters_set)
            )
        else:
            qwen_roles[role_name] = (role_name in adapters_set) or vllm_32b

    return {
        "router": qwen_roles["router"],
        "generator": qwen_roles["generator"],
        "critic": qwen_roles["critic"],
        "writer": qwen_roles["writer"],
        "fact_checker_nli": fact_checker_nli,
        "layout_reader": layout_reader,
        "embedding": embedding,
        "reranker": reranker,
        "vllm_32b_awq": vllm_32b,
    }


def probe_kaggle_worker(remote_url: Optional[str] = None, timeout: float = 2.0) -> dict[str, Any]:
    """Checks if the remote Kaggle / Modal GPU Worker is online and ready."""
    run_cfg = get_run_settings()
    url = (remote_url or run_cfg.REMOTE_INFERENCE_URL or "").rstrip("/")
    if not url:
        return {
            "online": False,
            "ready": False,
            "url": "",
            "adapters": [],
            "has_vllm_32b": False,
            "has_nli": False,
            "has_embedding": False,
            "has_reranker": False,
            "is_gpu_finetune": False,
            "capabilities": {},
        }

    effective_timeout = float(timeout)
    if effective_timeout <= 2.5 and is_modal_serverless_url(url):
        effective_timeout = max(15.0, float(getattr(run_cfg, "MODAL_HEALTH_TIMEOUT_S", 45) or 45))

    token = (getattr(run_cfg, "REMOTE_INFERENCE_TOKEN", "") or "").strip()
    health_reachable = False
    try:
        if token:
            resp = cancellable_get(
                f"{url}/health",
                timeout=effective_timeout,
                headers={"Authorization": f"Bearer {token}"},
            )
        else:
            resp = cancellable_get(f"{url}/health", timeout=effective_timeout)
        health_reachable = True
        if resp.status_code == 200:
            content_type = resp.headers.get("content-type", "").lower()
            is_json = "application/json" in content_type
            if not is_json:
                return {
                    "online": False,
                    "ready": False,
                    "status": "non_json_health",
                    "url": url,
                    "adapters": [],
                    "has_vllm_32b": False,
                    "has_nli": False,
                    "has_embedding": False,
                    "has_reranker": False,
                    "is_gpu_finetune": False,
                    "capabilities": {},
                }
            try:
                data = resp.json()
            except ValueError:
                return {
                    "online": False,
                    "ready": False,
                    "status": "invalid_json_health",
                    "url": url,
                    "adapters": [],
                    "has_vllm_32b": False,
                    "has_nli": False,
                    "has_embedding": False,
                    "has_reranker": False,
                    "is_gpu_finetune": False,
                    "capabilities": {},
                }
            if not isinstance(data, dict):
                return {
                    "online": False,
                    "ready": False,
                    "status": "non_dict_health",
                    "url": url,
                    "adapters": [],
                    "has_vllm_32b": False,
                    "has_nli": False,
                    "has_embedding": False,
                    "has_reranker": False,
                    "is_gpu_finetune": False,
                    "capabilities": {},
                }
            is_ready, readiness_reason = _is_health_payload_ready(data)
            if not is_ready:
                return {
                    "online": False,
                    "ready": False,
                    "status": readiness_reason,
                    "url": url,
                    "adapters": [],
                    "has_vllm_32b": False,
                    "has_nli": False,
                    "has_embedding": False,
                    "has_reranker": False,
                    "is_gpu_finetune": False,
                    "capabilities": {},
                }
            worker_health = data.get("worker_health") if isinstance(data.get("worker_health"), dict) else {}
            raw_caps_present = bool(
                isinstance(data.get("active_worker_capabilities"), dict)
                or isinstance(data.get("capabilities"), dict)
                or isinstance(worker_health.get("capabilities"), dict)
            )
            has_explicit_caps = bool(
                raw_caps_present
                or isinstance(data.get("active_models"), list)
                or isinstance(worker_health.get("active_models"), list)
                or isinstance(data.get("loaded_adapters"), list)
                or isinstance(worker_health.get("loaded_adapters"), list)
            )
            model_name = str(data.get("model") or data.get("base_model") or worker_health.get("model") or "")
            is_32b = "32b" in model_name.lower() or "qwq" in model_name.lower() or "qwen3-32b" in model_name.lower()
            active_worker = str(data.get("active_worker") or worker_health.get("active_worker") or "").strip().lower()
            if "adapters" in data and isinstance(data.get("adapters"), list):
                adapters = list(data["adapters"])
            elif "loaded_adapters" in data and isinstance(data.get("loaded_adapters"), list):
                adapters = list(data["loaded_adapters"])
            elif "loaded_adapters" in worker_health and isinstance(worker_health.get("loaded_adapters"), list):
                adapters = list(worker_health["loaded_adapters"])
            elif has_explicit_caps:
                # Derive adapters strictly from declared capabilities rather than fabricating 3 defaults
                merged_raw_caps: dict[str, Any] = {}
                if isinstance(worker_health.get("capabilities"), dict):
                    merged_raw_caps.update(worker_health["capabilities"])
                if isinstance(data.get("capabilities"), dict):
                    merged_raw_caps.update(data["capabilities"])
                if isinstance(data.get("active_worker_capabilities"), dict):
                    merged_raw_caps.update(data["active_worker_capabilities"])
                if active_worker == "gpu_max" or merged_raw_caps.get("vllm_32b_awq"):
                    adapters = []
                else:
                    adapters = [
                        r for r in ("router", "generator", "critic", "writer")
                        if merged_raw_caps.get(r) or merged_raw_caps.get("qwen_cluster")
                    ]
            else:
                adapters = [] if (is_32b or active_worker == "gpu_max") else ["router", "generator", "critic"]

            capabilities = _normalize_worker_capabilities(
                data,
                worker_health,
                adapters=adapters,
                is_32b=is_32b,
                active_worker=active_worker,
                has_explicit_caps=has_explicit_caps,
            )
            try:
                from agents.agent1_retrieval.tools.worker_capabilities import register_worker_capabilities

                register_worker_capabilities(url, data)
            except Exception:
                pass
            has_vllm_32b = bool(capabilities["vllm_32b_awq"])
            pipeline = str(data.get("pipeline") or worker_health.get("pipeline") or "").strip().lower()
            active_mode = str(data.get("active_mode") or "").strip().lower()
            worker_profile = str(data.get("worker_profile") or worker_health.get("worker_profile") or "").strip().lower()
            active_models_list = data.get("active_models") if isinstance(data.get("active_models"), list) else []
            if active_worker == "gpu_max" or has_vllm_32b:
                is_gpu_finetune = False
            else:
                is_gpu_finetune = bool(
                    active_worker in {"gpu_finetune", "gpu_ft"}
                    or pipeline in {"gpu_finetune_7_models", "gpu_finetune"}
                    or active_mode == "gpu_finetune"
                    or ("writer" in adapters)
                    or ("qwen_cluster" in active_models_list)
                    or capabilities["fact_checker_nli"]
                    or capabilities["embedding"]
                    or capabilities["reranker"]
                )
            return {
                "online": True,
                "ready": True,
                "status": "online",
                "url": url,
                "adapters": adapters,
                "model": model_name,
                "active_worker": active_worker,
                "active_mode": active_mode,
                "worker_profile": worker_profile,
                "has_vllm_32b": has_vllm_32b,
                "has_nli": bool(capabilities["fact_checker_nli"]),
                "has_embedding": bool(capabilities["embedding"]),
                "has_reranker": bool(capabilities["reranker"]),
                "is_gpu_finetune": is_gpu_finetune,
                "capabilities": capabilities,
            }
    except TaskCancelledError:
        raise
    except Exception:
        # Fast-fail if host/tunnel is completely unreachable instead of timing out a second time on /v1/models
        return {
            "online": False,
            "ready": False,
            "url": url,
            "adapters": [],
            "has_vllm_32b": False,
            "has_nli": False,
            "has_embedding": False,
            "has_reranker": False,
            "is_gpu_finetune": False,
            "capabilities": {},
        }

    # Only check OpenAI-compatible /v1/models if host responded over HTTP (e.g. 404 on /health for pure vLLM)
    if health_reachable:
        try:
            resp = cancellable_get(f"{url}/v1/models", timeout=timeout)
            if resp.status_code == 200:
                data = resp.json()
                model_ids = [m.get("id", "") for m in data.get("data", [])]
                return {
                    "online": True,
                    "url": url,
                    "adapters": [],
                    "model": model_ids[0] if model_ids else "Qwen/Qwen3-32B-AWQ",
                    "has_vllm_32b": True,
                    "has_nli": False,
                }
        except TaskCancelledError:
            raise
        except Exception:
            pass

    return {"online": False, "url": url, "adapters": [], "has_vllm_32b": False}


_GEMINI_ACCESS_CACHE: dict[tuple[str, str], tuple[float, dict[str, Any]]] = {}


def probe_gemini_model_access(
    api_key: str,
    model_name: str,
    *,
    timeout: float = 4.0,
    force_refresh: bool = False,
    http_client: Any | None = None,
) -> dict[str, Any]:
    """
    Verifies real per-model Gemini API permission (`GET /v1beta/models/{model}`) instead of
    inferring readiness solely from API key presence + daily count.
    Returns `{"ok": bool, "status": str, "model": str, "http_status": int | None, "detail": str}`.
    """
    key = (api_key or "").strip()
    clean_model = (model_name or "").strip().removeprefix("models/")
    if not key or len(key) <= 10:
        return {"ok": False, "status": "api_key_missing", "model": clean_model, "http_status": None, "detail": "GEMINI_API_KEY not configured"}
    if not clean_model:
        return {"ok": False, "status": "model_unspecified", "model": "", "http_status": None, "detail": "No Gemini model specified"}

    cache_key = (key[:8] + ":" + str(len(key)), clean_model)
    now = time.monotonic()
    if not force_refresh and http_client is None and cache_key in _GEMINI_ACCESS_CACHE:
        ts, cached_res = _GEMINI_ACCESS_CACHE[cache_key]
        if now - ts < 60.0:
            return dict(cached_res)

    url = f"https://generativelanguage.googleapis.com/v1beta/models/{clean_model}"
    try:
        resp = cancellable_get(
            url,
            timeout=timeout,
            headers={"x-goog-api-key": key},
            client=http_client,
        )
        code = int(resp.status_code)
        if code == 200:
            data = resp.json() if resp.content else {}
            methods = data.get("supportedGenerationMethods") or []
            if methods and "generateContent" not in methods:
                res = {
                    "ok": False,
                    "status": "unsupported_method",
                    "model": clean_model,
                    "http_status": code,
                    "detail": f"Model '{clean_model}' does not support generateContent",
                }
            else:
                res = {
                    "ok": True,
                    "status": "verified",
                    "model": str(data.get("name") or clean_model).removeprefix("models/"),
                    "http_status": code,
                    "detail": "Model permission verified via Gemini Models API",
                }
        elif code in {401, 403}:
            res = {"ok": False, "status": "permission_denied", "model": clean_model, "http_status": code, "detail": f"HTTP {code} permission denied for model '{clean_model}'"}
        elif code == 404:
            res = {"ok": False, "status": "model_not_found", "model": clean_model, "http_status": code, "detail": f"HTTP 404 model '{clean_model}' not accessible for this key"}
        elif code == 429:
            res = {"ok": False, "status": "quota_exhausted", "model": clean_model, "http_status": code, "detail": "HTTP 429 Gemini API quota exhausted"}
        else:
            res = {"ok": False, "status": f"http_{code}", "model": clean_model, "http_status": code, "detail": f"Unexpected HTTP {code}"}
    except TaskCancelledError:
        raise
    except Exception as exc:
        res = {"ok": False, "status": "unreachable", "model": clean_model, "http_status": None, "detail": f"{type(exc).__name__}: {exc}"}

    if http_client is None:
        _GEMINI_ACCESS_CACHE[cache_key] = (now, res)
    return dict(res)


def _execute_capability_probe(
    settings: Any,
    *,
    gemini_ready: bool,
    default_model: str,
    do_live_probe: bool,
    force_refresh: bool,
) -> dict[str, Any]:
    """Executes outbound capability probes strictly OUTSIDE `_PROBE_LOCK` with full cancellation support."""
    ollama_info = probe_ollama_models()
    kaggle_info = probe_kaggle_worker()

    # Check remaining Gemini quota today (bypass server counter when BYOK is active)
    byok_active = bool(getattr(settings, "BYOK_ACTIVE", False))
    force_qwen = bool(getattr(settings, "FORCE_QWEN_FALLBACK", False))
    gemini_used_today = 0
    try:
        from core.db import get_daily_api_usage
        usage = get_daily_api_usage("gemini")
        gemini_used_today = int(usage.get("used", 0))
    except Exception:
        pass

    if force_qwen:
        gemini_quota_ok = False
        status_label = "quota_qwen_fallback"
    elif byok_active:
        gemini_quota_ok = gemini_ready
        status_label = "byok_ready" if gemini_quota_ok else "api_key_missing"
    else:
        gemini_quota_ok = gemini_ready and (gemini_used_today < 1480)
        status_label = "unverified_offline" if gemini_quota_ok else ("quota_exhausted" if gemini_ready else "api_key_missing")

    gemini_access: dict[str, Any] = {
        "ok": gemini_quota_ok,
        "status": status_label,
        "model": default_model,
        "http_status": None,
        "detail": "",
    }
    if gemini_quota_ok and do_live_probe:
        probe_key = (settings.GEMINI_API_KEY or "").strip()
        if not probe_key and not byok_active:
            raw_pool = (getattr(settings, "GEMINI_API_KEYS", "") or "").strip()
            probe_key = next((k.strip() for k in raw_pool.split(",") if k.strip()), "")
        gemini_access = probe_gemini_model_access(
            probe_key,
            default_model,
            force_refresh=force_refresh,
        )
        gemini_quota_ok = bool(gemini_access.get("ok"))

    return {
        "hardware": get_local_hardware_profile(),
        "cpu_min": {"online": True, "engine": "BM25 C-Engine + PyMuPDF + Ollama 1.5B Vulkan"},
        "cpu_max": {
            "online": True,
            "ollama_online": ollama_info["online"],
            "model": ollama_info["cpu_max_model"],
            "models_installed": ollama_info["models"],
        },
        "gemini": {
            "online": gemini_quota_ok,
            "api_key_configured": gemini_ready,
            "local_only_profile": (getattr(settings, "HYBRID_PROVIDER_PROFILE", "auto") or "auto").strip().lower() == "local_only",
            "model": default_model,
            "model_access_status": gemini_access.get("status"),
            "model_access_detail": gemini_access.get("detail"),
            "used_today": gemini_used_today,
            "daily_limit": 1500,
        },
        "gpu_finetune": {
            "online": bool(kaggle_info["online"] and kaggle_info.get("is_gpu_finetune", True)),
            "url": kaggle_info["url"],
            "adapters": kaggle_info["adapters"],
            "active_worker": kaggle_info.get("active_worker", ""),
            "worker_profile": kaggle_info.get("worker_profile", ""),
            **(
                {"has_nli": bool(kaggle_info["has_nli"])}
                if "has_nli" in kaggle_info
                else {}
            ),
            **(
                {"has_embedding": bool(kaggle_info["has_embedding"])}
                if "has_embedding" in kaggle_info
                else {}
            ),
            **(
                {"has_reranker": bool(kaggle_info["has_reranker"])}
                if "has_reranker" in kaggle_info
                else {}
            ),
            **(
                {"capabilities": dict(kaggle_info["capabilities"])}
                if isinstance(kaggle_info.get("capabilities"), dict) and kaggle_info["capabilities"]
                else (
                    {"capabilities": {}}
                    if "capabilities" in kaggle_info
                    else {}
                )
            ),
        },
        "kaggle_max": {
            "online": bool(kaggle_info["online"]),
            "url": kaggle_info["url"],
            "model": kaggle_info.get("model", "Qwen/Qwen3-32B-AWQ"),
            "has_vllm_32b": bool(kaggle_info.get("has_vllm_32b", False)),
            "capabilities": dict(kaggle_info.get("capabilities") or {}),
        },
    }


def probe_all_capabilities(force_refresh: bool = False, *, live_gemini_probe: bool | None = None) -> dict[str, Any]:
    """
    Lock-free, bounded single-flight capability probe (TTL = 45s) across Local CPU/Vulkan, Gemini API,
    and Kaggle GPU:
      - `_PROBE_LOCK` protects ONLY short in-memory snapshot/in-flight state reads & writes (ZERO HTTP I/O under lock).
      - Fresh cache (< 45s) returns immediately.
      - Expired cache with stale snapshot & active leader refresh returns the stale snapshot immediately.
      - Empty cache with concurrent same-key callers lets 1 leader probe while waiters wait bounded by
        `min(remaining_task_timeout, 2.0)` and abort promptly with `TaskCancelledError` on cancel/deadline.
      - Cancelled probes (`TaskCancelledError`) NEVER overwrite a previously valid cached snapshot with `online=False`.
    """
    global _PROBE_CACHE
    raise_if_task_cancelled("probe_all_capabilities_entry")

    settings = get_run_settings()
    byok_active = bool(getattr(settings, "BYOK_ACTIVE", False))
    force_qwen = bool(getattr(settings, "FORCE_QWEN_FALLBACK", False))
    has_primary_key = bool(settings.GEMINI_API_KEY and len(settings.GEMINI_API_KEY.strip()) > 10)
    has_pool_key = (not byok_active) and any(
        len(k.strip()) > 10 for k in (getattr(settings, "GEMINI_API_KEYS", "") or "").split(",") if k.strip()
    )
    gemini_ready = (not force_qwen) and (has_primary_key or has_pool_key)
    do_live_probe = (
        live_gemini_probe
        if live_gemini_probe is not None
        else os.getenv("GEMINI_LIVE_PROBE_ENABLED", "false").strip().lower() in {"true", "1", "yes"}
    )
    default_model = getattr(settings, "DEFAULT_LLM_MODEL", "") or ""
    key = (
        settings.LOCAL_CPU_URL,
        settings.LOCAL_CPU_MODEL,
        settings.REMOTE_INFERENCE_URL,
        gemini_ready,
        default_model,
        do_live_probe,
        byok_active,
        force_qwen,
    )

    while True:
        is_leader = False
        leader_event: threading.Event | None = None
        wait_event: threading.Event | None = None

        with _PROBE_LOCK:
            now = time.monotonic()
            cached = _PROBE_CACHE
            same_key_cached = cached if (cached is not None and cached[0] == key) else None
            cache_ttl = 45.0
            if (
                same_key_cached is not None
                and is_modal_serverless_url(settings.REMOTE_INFERENCE_URL)
                and not bool((same_key_cached[2].get("gpu_finetune") or {}).get("online"))
            ):
                cache_ttl = 5.0
            if not force_refresh and same_key_cached is not None and (now - same_key_cached[1]) < cache_ttl:
                return same_key_cached[2]

            existing_in_flight = _PROBE_IN_FLIGHT.get(key)
            if existing_in_flight is not None:
                if not force_refresh and same_key_cached is not None:
                    return same_key_cached[2]
                wait_event = existing_in_flight
            else:
                leader_event = threading.Event()
                _PROBE_IN_FLIGHT[key] = leader_event
                is_leader = True

        if not is_leader:
            assert wait_event is not None
            # Strict single-flight: NEVER launch a duplicate probe while an active leader is still
            # probing the same key. Wait in short cancellable slices that honor this caller's own
            # task deadline / cancellation event until the leader finishes or hands off leadership.
            while not wait_event.is_set():
                _wait_for_in_flight_probe(wait_event, max_wait=0.5)
                raise_if_task_cancelled("probe_all_capabilities_post_wait")
                with _PROBE_LOCK:
                    if not force_refresh and _PROBE_CACHE is not None and _PROBE_CACHE[0] == key:
                        return _PROBE_CACHE[2]
                    if _PROBE_IN_FLIGHT.get(key) is not wait_event:
                        break
            raise_if_task_cancelled("probe_all_capabilities_post_wait")
            with _PROBE_LOCK:
                cached = _PROBE_CACHE
                if cached is not None and cached[0] == key:
                    return cached[2]
            # Leader exited without populating cache (e.g., leader was cancelled): re-enter the
            # outer loop so at most ONE healthy waiter atomically claims leadership under _PROBE_LOCK.
            continue

        assert leader_event is not None
        try:
            status = _execute_capability_probe(
                settings,
                gemini_ready=gemini_ready,
                default_model=default_model,
                do_live_probe=do_live_probe,
                force_refresh=force_refresh,
            )
            raise_if_task_cancelled("probe_all_capabilities_before_cache_write")
            with _PROBE_LOCK:
                _PROBE_CACHE = (key, time.monotonic(), status)
            return status
        finally:
            with _PROBE_LOCK:
                if _PROBE_IN_FLIGHT.get(key) is leader_event:
                    _PROBE_IN_FLIGHT.pop(key, None)
            leader_event.set()


# =====================================================================
# PR-08 Split Per-Endpoint Capability Probes (Zero Unintended Cold Starts)
# =====================================================================

_SPLIT_PROBE_LOCK = threading.RLock()
_EMBED_PROBE_CACHE: dict[str, tuple[float, dict[str, Any]]] = {}
_RERANK_PROBE_CACHE: dict[str, tuple[float, dict[str, Any]]] = {}
_REASONING_PROBE_CACHE: dict[str, tuple[float, dict[str, Any]]] = {}
_SPLIT_PROBE_TTL_S = 45.0


def clear_split_probe_caches() -> None:
    with _SPLIT_PROBE_LOCK:
        _EMBED_PROBE_CACHE.clear()
        _RERANK_PROBE_CACHE.clear()
        _REASONING_PROBE_CACHE.clear()


def probe_embedding_capabilities(
    remote_embedding_url: Optional[str] = None,
    *,
    timeout: float = 2.0,
    force_refresh: bool = False,
) -> dict[str, Any]:
    """
    Probe ONLY the dedicated embedding endpoint (`REMOTE_EMBEDDING_URL`, falling back to
    `REMOTE_INFERENCE_URL` only when no dedicated embedding URL is configured).
    Guarantees ZERO requests (including `/health`) to `SpecialistGateway` or `ReasoningWorker`
    when `REMOTE_EMBEDDING_URL` is configured!
    """
    run_cfg = get_run_settings()
    dedicated = (remote_embedding_url or getattr(run_cfg, "REMOTE_EMBEDDING_URL", "") or "").strip().rstrip("/")
    target_url = dedicated or (getattr(run_cfg, "REMOTE_INFERENCE_URL", "") or "").strip().rstrip("/")
    if not target_url:
        return {"online": False, "ready": False, "url": "", "dedicated": False, "capabilities": {}}

    now = time.monotonic()
    with _SPLIT_PROBE_LOCK:
        cached = _EMBED_PROBE_CACHE.get(target_url)
        if not force_refresh and cached is not None and (now - cached[0]) < _SPLIT_PROBE_TTL_S:
            return dict(cached[1])

    res = probe_kaggle_worker(remote_url=target_url, timeout=timeout)
    out = {
        "online": bool(res.get("online")) and bool(res.get("has_embedding", True)),
        "ready": bool(res.get("ready")),
        "url": target_url,
        "dedicated": bool(dedicated),
        "status": res.get("status", "offline"),
        "capabilities": dict(res.get("capabilities") or {}),
    }
    with _SPLIT_PROBE_LOCK:
        _EMBED_PROBE_CACHE[target_url] = (time.monotonic(), out)
    return dict(out)


def probe_reranker_capabilities(
    remote_url: Optional[str] = None,
    *,
    timeout: float = 2.0,
    force_refresh: bool = False,
) -> dict[str, Any]:
    """Probe ONLY the SpecialistGateway reranker endpoint with its own independent TTL cache."""
    run_cfg = get_run_settings()
    target_url = (remote_url or getattr(run_cfg, "REMOTE_INFERENCE_URL", "") or "").strip().rstrip("/")
    if not target_url:
        return {"online": False, "ready": False, "url": "", "has_reranker": False, "capabilities": {}}

    now = time.monotonic()
    with _SPLIT_PROBE_LOCK:
        cached = _RERANK_PROBE_CACHE.get(target_url)
        if not force_refresh and cached is not None and (now - cached[0]) < _SPLIT_PROBE_TTL_S:
            return dict(cached[1])

    res = probe_kaggle_worker(remote_url=target_url, timeout=timeout)
    out = {
        "online": bool(res.get("online")) and bool(res.get("has_reranker")),
        "ready": bool(res.get("ready")),
        "url": target_url,
        "has_reranker": bool(res.get("has_reranker")),
        "has_nli": bool(res.get("has_nli")),
        "status": res.get("status", "offline"),
        "capabilities": dict(res.get("capabilities") or {}),
    }
    with _SPLIT_PROBE_LOCK:
        _RERANK_PROBE_CACHE[target_url] = (time.monotonic(), out)
    return dict(out)


def probe_reasoning_capabilities(
    remote_url: Optional[str] = None,
    *,
    timeout: float = 2.0,
    force_refresh: bool = False,
) -> dict[str, Any]:
    """Probe reasoning availability (Gemini config + Ollama + SpecialistGateway) cached independently."""
    run_cfg = get_run_settings()
    target_url = (remote_url or getattr(run_cfg, "REMOTE_INFERENCE_URL", "") or "").strip().rstrip("/")
    cache_key = f"{target_url}::{getattr(run_cfg, 'DEFAULT_LLM_MODEL', '')}"
    now = time.monotonic()
    with _SPLIT_PROBE_LOCK:
        cached = _REASONING_PROBE_CACHE.get(cache_key)
        if not force_refresh and cached is not None and (now - cached[0]) < _SPLIT_PROBE_TTL_S:
            return dict(cached[1])

    ollama_info = probe_ollama_models(timeout=min(timeout, 1.5))
    gw_info = probe_kaggle_worker(remote_url=target_url, timeout=timeout) if target_url else {}
    gemini_ready = bool((getattr(run_cfg, "GEMINI_API_KEY", "") or "").strip() or (getattr(run_cfg, "GEMINI_API_KEYS", "") or "").strip())
    out = {
        "gemini_configured": gemini_ready and not bool(getattr(run_cfg, "FORCE_QWEN_FALLBACK", False)),
        "ollama_online": bool(ollama_info.get("online")),
        "remote_gateway_online": bool(gw_info.get("online")),
        "has_vllm_32b": bool(gw_info.get("has_vllm_32b")),
        "url": target_url,
    }
    with _SPLIT_PROBE_LOCK:
        _REASONING_PROBE_CACHE[cache_key] = (time.monotonic(), out)
    return dict(out)
