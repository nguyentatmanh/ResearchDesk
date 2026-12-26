"""
Unified LLM & Remote Inference Client (L3-L4 Agentic Upgrade).
Supports:
  1. Google Gemini API (gemini-2.5-flash / gemini-1.5-flash) with quota tracking & batch JSON.
  2. Local AMD Radeon 780M Vulkan / AVX-512 via Ollama (qwen2.5:1.5b for CPU Min, qwen2.5:7b-instruct / qwen3:8b for CPU Max).
  3. Remote Kaggle Multi-LoRA Specialist Worker (/api/router, /api/summarize/generator, /api/summarize/critic, /api/factcheck, /generate) with canonical adapter mapping.
  4. Remote Kaggle Max 32B Reasoning Worker (Qwen/Qwen3-32B-AWQ or QwQ-32B-AWQ on Dual T4 TP=2) with dynamic /think and /no_think control.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import threading
import time
from typing import Any, Optional
import httpx

from core.config import get_role_max_tokens, get_run_settings, is_modal_serverless_url
from core.db import get_cached_llm, log_api_usage, set_cached_llm
from core.schemas import canonical_adapter_name
from core.task_scheduler import (
    HttpClientConfig,
    TaskCancelledError,
    build_http_client,
    effective_http_timeout,
    make_cancellable_post,
    raise_if_task_cancelled,
)
from core.token_usage import TokenBudgetStop, metered_post
from core.worker_observations import record_provider_observation, record_worker_observation
from utils.local_vulkan_setup import probe_ollama_models
from utils.logger import logger


_REMOTE_MODES = {"model", "kaggle", "kaggle_max", "kaggle_gpu", "gpu_max", "gpu_finetune"}


class UnifiedLLMClient:
    """Client for generating completions, structured JSON, and routing remote/local inference."""

    def __init__(self, *, http_client_config: HttpClientConfig | None = None):
        self.http_client_config = http_client_config or HttpClientConfig(timeout=120.0)
        self.http_client = build_http_client(self.http_client_config)
        self._circuit_breaker_until: dict[str, float] = {}
        self._quota_lock = threading.RLock()

    @staticmethod
    def _key_fingerprint(api_key: str) -> str:
        return hashlib.sha256((api_key or "").encode("utf-8")).hexdigest()[:12]

    @staticmethod
    def _resolve_gemini_keys(config: Any) -> list[str]:
        """
        Resolve ordered Gemini API keys for the current RunConfig:
          - FORCE_QWEN_FALLBACK=True -> [] (strictly skip Gemini).
          - BYOK_ACTIVE=True -> [config.GEMINI_API_KEY] only (never leak into server pool).
          - Default -> deduplicated list from GEMINI_API_KEY + comma-separated GEMINI_API_KEYS.
        """
        if bool(getattr(config, "FORCE_QWEN_FALLBACK", False)):
            return []
        primary = (getattr(config, "GEMINI_API_KEY", "") or "").strip()
        if bool(getattr(config, "BYOK_ACTIVE", False)):
            return [primary] if primary else []
        keys: list[str] = []
        if primary:
            keys.append(primary)
        raw_pool = (getattr(config, "GEMINI_API_KEYS", "") or "").strip()
        if raw_pool:
            for item in raw_pool.split(","):
                k = item.strip()
                if k and k not in keys:
                    keys.append(k)
        return keys

    @property
    def settings(self):
        return get_run_settings()

    def _build_cache_key(
        self,
        *,
        target_mode: str,
        agent: Optional[str],
        prompt: str,
        system_instruction: Optional[str],
        json_mode: bool,
        temperature: float,
        max_tokens: int,
    ) -> str:
        """
        Builds a deterministic SHA-256 SQLite cache key scoped ONLY to parameters that affect
        the active backend. Crucially, `REMOTE_INFERENCE_URL` is only hashed for remote Kaggle
        modes so rotating Cloudflare tunnels never invalidates Gemini Cloud cache entries.
        """
        config = self.settings
        mode_norm = (target_mode or "cpu_max").lower()
        from core.pdf_ingest import EXTRACTOR_VERSION

        key_parts: list[Any] = [
            EXTRACTOR_VERSION, getattr(config, "FIGURE_OCR_LANGUAGE", None),
            getattr(config, "SOURCE_MANIFEST_SHA256", None),
            mode_norm, agent, prompt, system_instruction, json_mode, temperature, max_tokens,
        ]
        if mode_norm in {"cpu", "cpu_min", "cpu_max", "local_cpu"}:
            key_parts.extend([config.LOCAL_CPU_URL, config.LOCAL_CPU_MODEL])
        elif mode_norm in _REMOTE_MODES:
            key_parts.append(config.REMOTE_INFERENCE_URL)
        else:
            key_parts.extend([
                config.DEFAULT_LLM_MODEL,
                config.FALLBACK_LLM_MODEL,
                bool(self._resolve_gemini_keys(config)),
                bool(config.DEEPSEEK_API_KEY),
                bool(config.OPENAI_API_KEY),
            ])
        cache_key_str = json.dumps(key_parts, ensure_ascii=False)
        return hashlib.sha256(cache_key_str.encode("utf-8")).hexdigest()

    def call_gemini_cached(
        self,
        *,
        prompt: str,
        system_instruction: Optional[str] = None,
        temperature: float = 0.0,
        max_tokens: int = 4096,
        json_mode: bool = False,
        agent: str = "summarizer",
    ) -> str:
        """
        Calls `_call_gemini(...)` backed by SQLite `llm_cache` when caching is enabled and
        `_call_gemini` is not monkeypatched in tests. Guarantees identical repeated outputs
        and avoids burning redundant Gemini quota on identical (prompt, source_units) calls.
        """
        config = self.settings
        cache_enabled = bool(getattr(config, "LLM_CACHE_ENABLED", True))
        is_real_method = getattr(self._call_gemini, "__func__", None) is UnifiedLLMClient._call_gemini
        if not (cache_enabled and is_real_method):
            return self._call_gemini(
                prompt=prompt,
                system_instruction=system_instruction,
                temperature=temperature,
                max_tokens=max_tokens,
                json_mode=json_mode,
            )

        cache_key = self._build_cache_key(
            target_mode="gemini",
            agent=agent,
            prompt=prompt,
            system_instruction=system_instruction,
            json_mode=json_mode,
            temperature=temperature,
            max_tokens=max_tokens,
        )
        cached = get_cached_llm(cache_key)
        if cached:
            logger.info(f"LLM Semantic Cache Hit [{cache_key[:8]}] (gemini:{agent}). Saved 1 Gemini API call.")
            record_provider_observation(
                provider="gemini",
                operation="generateContent",
                status="cache_hit",
                requested_model=config.DEFAULT_LLM_MODEL,
                agent=agent,
            )
            return cached

        response_text = self._call_gemini(
            prompt=prompt,
            system_instruction=system_instruction,
            temperature=temperature,
            max_tokens=max_tokens,
            json_mode=json_mode,
        )
        if response_text:
            set_cached_llm(cache_key, prompt, response_text)
        return response_text

    def generate(
        self,
        prompt: str,
        system_instruction: Optional[str] = None,
        temperature: float = 0.2,
        max_tokens: int = 2048,
        json_mode: bool = False,
        agent: Optional[str] = None,
    ) -> str:
        """Main generation entry point with Semantic SQLite Cache and multi-tier fallback."""
        config = self.settings
        target_mode = config.get_inference_mode(agent)
        target_mode = (target_mode or "cpu_max").lower()

        cache_enabled = bool(getattr(config, "LLM_CACHE_ENABLED", True))
        cache_key = self._build_cache_key(
            target_mode=target_mode,
            agent=agent,
            prompt=prompt,
            system_instruction=system_instruction,
            json_mode=json_mode,
            temperature=temperature,
            max_tokens=max_tokens,
        )
        cached = get_cached_llm(cache_key) if cache_enabled else None
        if cached:
            logger.info(f"LLM Semantic Cache Hit [{cache_key[:8]}]. Saved 1 external API/GPU call.")
            if target_mode in _REMOTE_MODES:
                adapter = "none" if target_mode == "gpu_max" else canonical_adapter_name(agent)
                record_worker_observation("generate", adapter, status="cache_hit")
            else:
                record_provider_observation(
                    provider=target_mode,
                    operation="generate",
                    status="cache_hit",
                    requested_model=config.LOCAL_CPU_MODEL if target_mode in {"cpu", "cpu_min", "cpu_max", "local_cpu"} else config.DEFAULT_LLM_MODEL,
                    agent=agent,
                )
            return cached

        response_text = ""
        used_degraded_fallback = False
        is_cpu_mode = target_mode in ["cpu", "cpu_min", "cpu_max", "local_cpu"]

        # 0. Pure Local CPU / Radeon 780M Vulkan execution (100% Offline - ZERO Cloud API calls)
        if is_cpu_mode:
            model_tier = "1.5b" if target_mode == "cpu_min" else "7b"
            try:
                response_text = self._call_local_cpu(
                    prompt=prompt,
                    system_instruction=system_instruction,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    json_mode=json_mode,
                    agent=agent,
                    model_tier=model_tier,
                )
            except (TokenBudgetStop, TaskCancelledError):
                raise
            except Exception as e:
                used_degraded_fallback = True
                logger.info(
                    f"[CPU Mode: {target_mode}] Local Ollama server is offline ({e}). "
                    f"Using pure in-memory CPU extractive processing (100% offline, zero cloud API calls)."
                )
                record_provider_observation(
                    provider="heuristic_fallback",
                    operation="offline_extractive_fallback",
                    status="fallback",
                    requested_model=config.LOCAL_CPU_MODEL,
                    fallback_reason=f"local_cpu_offline:{type(e).__name__}",
                    agent=agent,
                )
                response_text = self._offline_extractive_fallback(prompt, json_mode)

            if response_text and cache_enabled and not used_degraded_fallback:
                set_cached_llm(cache_key, prompt, response_text)
            return response_text

        # 1. Remote Kaggle Worker (Explicit Kaggle FN, Kaggle Max, or GPU Finetune mode)
        elif target_mode in _REMOTE_MODES:
            if not self.settings.REMOTE_INFERENCE_URL:
                raise RuntimeError(
                    f"Kaggle mode '{target_mode}' requires REMOTE_INFERENCE_URL to be set in environment or settings."
                )
            try:
                canon_adapter = "none" if target_mode == "gpu_max" else canonical_adapter_name(agent)
                response_text = self._call_remote_kaggle(
                    task="generate",
                    payload={
                        "prompt": prompt,
                        "system_instruction": system_instruction,
                        "temperature": temperature,
                        "max_tokens": max_tokens,
                        "json_mode": json_mode,
                        "adapter": canon_adapter,
                        "mode": target_mode,
                    },
                )
            except (TokenBudgetStop, TaskCancelledError):
                raise
            except Exception as e:
                logger.warning(f"Kaggle remote for agent '{agent}' failed ({e}). Cascading to Cloud Foundation Model for high-fidelity generative synthesis...")
                response_text = ""
            if response_text and cache_enabled:
                set_cached_llm(cache_key, prompt, response_text)
            return response_text

        # 2. Cloud Foundation Model (Enforced by centralized Provider Policy Gate)
        from core.provider_router import is_gemini_permitted

        force_qwen_fallback = bool(getattr(config, "FORCE_QWEN_FALLBACK", False))
        if force_qwen_fallback and self.settings.REMOTE_INFERENCE_URL:
            try:
                canon_adapter = canonical_adapter_name(agent)
                response_text = self._call_remote_kaggle(
                    task="generate",
                    payload={
                        "prompt": prompt,
                        "system_instruction": system_instruction,
                        "temperature": temperature,
                        "max_tokens": max_tokens,
                        "json_mode": json_mode,
                        "adapter": canon_adapter,
                        "mode": "gpu_finetune",
                    },
                )
            except (TokenBudgetStop, TaskCancelledError):
                raise
            except Exception as e:
                logger.warning(f"Forced Qwen fallback for agent '{agent}' failed ({e}).")
                response_text = ""
            if response_text and cache_enabled:
                set_cached_llm(cache_key, prompt, response_text)
            if response_text:
                return response_text

        cloud_failure_reason = ""
        has_gemini_keys = bool(self._resolve_gemini_keys(self.settings))
        if has_gemini_keys and is_gemini_permitted(target_mode, role=agent or ""):
            try:
                response_text = self._call_gemini(
                    prompt, system_instruction, temperature, max_tokens, json_mode
                )
            except (TokenBudgetStop, TaskCancelledError):
                raise
            except Exception as e:
                cloud_failure_reason = f"gemini_error:{type(e).__name__}"
                logger.warning(f"Gemini API call failed: {e}. Trying fallback provider...")
        elif (self.settings.GEMINI_API_KEY or getattr(self.settings, "GEMINI_API_KEYS", "")) and not is_gemini_permitted(target_mode, role=agent or ""):
            cloud_failure_reason = "quota_qwen_fallback" if force_qwen_fallback else "provider_policy_blocked"
            logger.info(
                "[ProviderGate] Blocked Gemini API call under mode='%s' (profile='%s', agent='%s', force_qwen=%s).",
                target_mode,
                getattr(self.settings, "HYBRID_PROVIDER_PROFILE", "auto"),
                agent or "",
                force_qwen_fallback,
            )
        else:
            cloud_failure_reason = "missing_gemini_api_key"

        # 2b. Hybrid Qwen3-14B Modal GPU fallback when Gemini hits 429/unavailable in hybrid mode
        if (
            not response_text
            and target_mode in {"hybrid", "auto", "optimal"}
            and self.settings.REMOTE_INFERENCE_URL
        ):
            try:
                canon_adapter = canonical_adapter_name(agent)
                response_text = self._call_remote_kaggle(
                    task="generate",
                    payload={
                        "prompt": prompt,
                        "system_instruction": system_instruction,
                        "temperature": temperature,
                        "max_tokens": max_tokens,
                        "json_mode": json_mode,
                        "adapter": canon_adapter,
                        "mode": "gpu_finetune",
                    },
                )
            except (TokenBudgetStop, TaskCancelledError):
                raise
            except Exception as e:
                cloud_failure_reason = f"{cloud_failure_reason};qwen_fallback_error:{type(e).__name__}".lstrip(";")
                logger.warning(f"Hybrid Qwen GPU fallback failed ({e}).")

        # 3. Fallback to DeepSeek / OpenAI-compatible API if Gemini fails
        if not response_text and (self.settings.DEEPSEEK_API_KEY or self.settings.OPENAI_API_KEY):
            try:
                response_text = self._call_openai_compatible(
                    prompt, system_instruction, temperature, max_tokens, json_mode
                )
            except (TokenBudgetStop, TaskCancelledError):
                raise
            except Exception as e:
                cloud_failure_reason = f"{cloud_failure_reason};openai_error:{type(e).__name__}".lstrip(";")
                logger.error(f"Fallback OpenAI/DeepSeek API failed: {e}")

        # 4. Fallback if cloud APIs fail — NEVER persist heuristic fallback into llm_cache!
        if not response_text:
            used_degraded_fallback = True
            logger.warning("Cloud APIs unreachable! Returning heuristic deterministic response.")
            record_provider_observation(
                provider="heuristic_fallback",
                operation="offline_extractive_fallback",
                status="fallback",
                requested_model=config.DEFAULT_LLM_MODEL,
                fallback_reason=cloud_failure_reason or "cloud_unreachable",
                agent=agent,
            )
            response_text = self._offline_extractive_fallback(prompt, json_mode)

        if response_text and cache_enabled and not used_degraded_fallback:
            set_cached_llm(cache_key, prompt, response_text)

        return response_text

    def generate_json(
        self,
        prompt: str,
        system_instruction: Optional[str] = None,
        temperature: float = 0.1,
        max_tokens: Optional[int] = None,
        agent: Optional[str] = None,
    ) -> dict[str, Any]:
        """Convenience wrapper ensuring valid JSON output with role-bounded token caps."""
        effective_max_tokens = (
            int(max_tokens)
            if max_tokens is not None
            else get_role_max_tokens(agent, default=2048)
        )
        response = self.generate(
            prompt=prompt,
            system_instruction=system_instruction,
            temperature=temperature,
            max_tokens=effective_max_tokens,
            json_mode=True,
            agent=agent,
        )
        return self._clean_and_parse_json(response)

    def _worker_headers(self) -> dict[str, str]:
        headers: dict[str, str] = {}
        token = (getattr(self.settings, "REMOTE_INFERENCE_TOKEN", "") or "").strip()
        if token:
            headers["Authorization"] = f"Bearer {token}"
        remote_url = (getattr(self.settings, "REMOTE_INFERENCE_URL", "") or "").lower()
        if "ngrok" in remote_url:
            headers["ngrok-skip-browser-warning"] = "true"
        return headers

    def _post_with_deadline(
        self,
        url: str,
        *,
        provider: str,
        operation: str,
        protocol: str,
        timeout: float,
        model: str | None = None,
        caller: str | None = None,
        **kwargs: Any,
    ) -> httpx.Response:
        """Unified deadline-aware, cooperatively cancellable HTTP POST gateway for all LLM providers."""
        req_timeout = effective_http_timeout(timeout)
        attached_cfg = getattr(self.http_client, "_http_client_config", None)
        effective_cfg = attached_cfg if isinstance(attached_cfg, HttpClientConfig) else None
        try:
            return metered_post(
                make_cancellable_post(self.http_client, client_config=effective_cfg),
                url,
                provider=provider,
                operation=operation,
                protocol=protocol,
                model=model,
                caller=caller,
                timeout=req_timeout,
                **kwargs,
            )
        except TaskCancelledError:
            raise
        except httpx.RequestError:
            raise_if_task_cancelled(f"llm_http_error:{provider}:{operation}")
            raise

    def _post_worker(
        self,
        base_url: str,
        endpoint: str,
        payload: dict[str, Any],
        timeout: float,
        adapter: str | None,
        *,
        caller: str | None = None,
    ) -> httpx.Response:
        headers = self._worker_headers()
        kwargs: dict[str, Any] = {"json": payload}
        if headers:
            kwargs["headers"] = headers
        try:
            response = self._post_with_deadline(
                f"{base_url}/{endpoint}",
                provider="kaggle",
                operation=endpoint,
                protocol="openai" if endpoint == "v1/chat/completions" else "worker",
                timeout=timeout,
                model=str(payload.get("model") or "") or None,
                caller=caller,
                **kwargs,
            )
        except TaskCancelledError:
            raise
        except httpx.RequestError:
            record_worker_observation(endpoint, adapter)
            raise
        record_worker_observation(endpoint, adapter, response)
        return response

    ENDPOINT_DEFAULT_TIMEOUTS: dict[str, float] = {
        "api/router": 20.0,
        "api/embed": 45.0,
        "api/rerank": 45.0,
        "api/factcheck": 30.0,
        "api/reader/layout": 45.0,
        "api/summarize/critic": 45.0,
        "api/writer": 60.0,
        "api/summarize/generator": 90.0,
        "generate": 90.0,
    }

    def _endpoint_timeout(self, clean_ep: str, explicit_timeout: Optional[float]) -> float:
        if explicit_timeout is not None:
            return float(explicit_timeout)
        configured = float(self.settings.REMOTE_TIMEOUT_SECONDS or 90.0)
        default_ep = self.ENDPOINT_DEFAULT_TIMEOUTS.get(clean_ep, configured)
        if is_modal_serverless_url(getattr(self.settings, "REMOTE_INFERENCE_URL", "")):
            cold_cap = max(90.0, float(getattr(self.settings, "MODAL_COLD_START_TIMEOUT_S", 120) or 120))
            if clean_ep in {"generate", "api/generate", "api/summarize/generator", "api/summarize/critic", "api/writer"}:
                return max(configured, cold_cap, 210.0)
            if clean_ep == "api/embed":
                return max(configured, cold_cap, 180.0)
            return max(configured, cold_cap)
        return min(configured, default_ep)

    def call_kaggle_specialist(
        self,
        endpoint: str,
        payload: dict[str, Any],
        fallback_prompt: str = "",
        fallback_system: str = "",
        adapter: str = "generator",
        timeout: Optional[float] = None,
        allow_generate_fallback: bool = True,
    ) -> dict[str, Any]:
        """
        Calls dedicated specialist endpoints on Kaggle Dual-T4 Worker with per-endpoint
        timeouts and per-endpoint circuit breaker (so a slow generator never blocks GPU 1 NLI/embed):
          - /api/router
          - /api/summarize/generator
          - /api/summarize/critic
          - /api/factcheck
        And automatically falls back to /generate or /api/generate with canonical adapter name!
        """
        base_url = (self.settings.REMOTE_INFERENCE_URL or "").rstrip("/")
        if not base_url:
            raise RuntimeError("Chưa kết nối được hãy kết nối lại. (REMOTE_INFERENCE_URL trống)")

        canon_adapter = canonical_adapter_name(adapter)
        clean_ep = endpoint.lstrip("/")
        cb_key = f"{base_url}::{clean_ep}"
        now = time.time()
        blocked_until = self._circuit_breaker_until.get(cb_key, 0.0)
        if now < blocked_until:
            rem = max(1, int(blocked_until - now))
            record_worker_observation(clean_ep, canon_adapter, status="circuit_open")
            if not allow_generate_fallback:
                return {}
            raise RuntimeError(f"Kaggle endpoint /{clean_ep} tạm ngắt (Circuit Breaker active {rem}s).")

        try:
            effective_timeout = self._endpoint_timeout(clean_ep, timeout)
            resp = self._post_worker(base_url, clean_ep, payload, effective_timeout, canon_adapter)
            if resp.status_code == 200:
                self._circuit_breaker_until.pop(cb_key, None)
                data = resp.json()
                if isinstance(data, dict):
                    return data
            elif resp.status_code == 503:
                retry_hdr = resp.headers.get("Retry-After")
                if retry_hdr is not None:
                    try:
                        retry_after = min(30.0, max(2.0, float(retry_hdr)))
                    except (TypeError, ValueError):
                        retry_after = 5.0
                    self._circuit_breaker_until[cb_key] = time.time() + retry_after
                if not allow_generate_fallback:
                    return {}
                retry_msg = f", Retry-After={retry_hdr}s" if retry_hdr is not None else ""
                raise RuntimeError(f"Kaggle endpoint /{clean_ep} busy (HTTP 503{retry_msg}).")
        except (TokenBudgetStop, TaskCancelledError):
            raise
        except Exception as exc:
            if isinstance(exc, (httpx.TimeoutException, httpx.ConnectError)):
                self._circuit_breaker_until[cb_key] = time.time() + 10.0
            if not allow_generate_fallback:
                logger.info("[Kaggle Specialist] Invalid or unavailable /%s (%s)", clean_ep, type(exc).__name__)
                return {}
            logger.info(f"[Kaggle Specialist] Dedicated endpoint /{clean_ep} fallback to /generate ({exc})")
            if "timeout" in str(exc).lower() or "timed out" in str(exc).lower() or "http 503" in str(exc).lower():
                raise exc

        if not allow_generate_fallback:
            return {}

        # Fallback to /generate with canonical adapter name ('router', 'generator', 'critic')
        role_cap = get_role_max_tokens(canon_adapter, default=1024)
        requested_cap = payload.get("max_tokens") or payload.get("max_new_tokens")
        effective_max_tokens = min(int(requested_cap), 1536) if requested_cap else role_cap
        raw_out = self._call_remote_kaggle(
            task="generate",
            payload={
                "prompt": fallback_prompt or json.dumps(payload, ensure_ascii=False),
                "system_instruction": fallback_system,
                "temperature": 0.1,
                "max_tokens": effective_max_tokens,
                "json_mode": True,
                "adapter": canon_adapter,
            },
        )
        if isinstance(raw_out, dict):
            return raw_out
        return self._clean_and_parse_json(str(raw_out))

    def call_kaggle_max_32b(
        self,
        prompt: str,
        system_instruction: Optional[str] = None,
        enable_thinking: bool = True,
        temperature: float = 0.2,
        max_tokens: int = 2048,
        json_mode: bool = False,
    ) -> dict[str, Any]:
        """
        Calls Kaggle Max 32B Reasoning Model (Qwen/Qwen3-32B-AWQ or QwQ-32B-AWQ on Dual T4 TP=2).
        Controls thinking budget via /think (for deep synthesis/verification) vs /no_think (for fast tool calls).
        Returns {"text": ..., "thinking": ..., "parsed": ...}.
        """
        base_url = (self.settings.REMOTE_INFERENCE_URL or "").rstrip("/")
        if not base_url:
            raise RuntimeError("Chưa kết nối được hãy kết nối lại. (REMOTE_INFERENCE_URL trống)")

        think_prefix = "/think\n" if enable_thinking else "/no_think\n"
        decorated_prompt = f"{think_prefix}{prompt}"

        raw_response = self._call_remote_kaggle(
            task="generate",
            payload={
                "prompt": decorated_prompt,
                "system_instruction": system_instruction,
                "temperature": temperature,
                "max_tokens": max_tokens,
                "json_mode": json_mode,
                "enable_thinking": enable_thinking,
                "mode": "kaggle_max",
                "adapter": "none",
            },
        )
        raw_str = raw_response if isinstance(raw_response, str) else json.dumps(raw_response, ensure_ascii=False)
        thinking = ""
        think_match = re.search(r"<think>(.*?)</think>", raw_str, flags=re.DOTALL)
        if think_match:
            thinking = think_match.group(1).strip()
            raw_str = re.sub(r"<think>.*?</think>", "", raw_str, flags=re.DOTALL).strip()

        parsed = self._clean_and_parse_json(raw_str) if json_mode else {}
        return {
            "text": raw_str,
            "thinking": thinking,
            "parsed": parsed,
        }

    # Alias for GPU Max 32B Reasoning call
    call_gpu_max_32b = call_kaggle_max_32b

    def _call_gemini(
        self,
        prompt: str,
        system_instruction: Optional[str] = None,
        temperature: float = 0.2,
        max_tokens: int = 2048,
        json_mode: bool = False,
    ) -> str:
        """Call Gemini REST API with multi-key rotation, per-key 429 cooldown isolation, and model cascade."""
        config = self.settings
        if bool(getattr(config, "FORCE_QWEN_FALLBACK", False)):
            raise RuntimeError("Gemini API disabled for this run (FORCE_QWEN_FALLBACK active).")
        api_keys = self._resolve_gemini_keys(config)
        is_byok = bool(getattr(config, "BYOK_ACTIVE", False))
        if not api_keys:
            if is_byok:
                raise RuntimeError("BYOK Gemini API key is empty.")
            # Preserve direct unit-test compatibility when `_call_gemini` is invoked with mocked transport
            # and PYTHON_DOTENV_DISABLED=1 (callers in `generate()` still gate on `_resolve_gemini_keys`).
            api_keys = [""]
        single_server_key = (not is_byok) and len(api_keys) == 1

        raw_candidates = [
            config.DEFAULT_LLM_MODEL,
            config.FALLBACK_LLM_MODEL,
            "gemini-3-flash-preview",
            "gemini-2.5-flash",
            "gemini-2.5-flash-lite",
            "gemini-3.5-flash-lite",
        ]
        candidate_models: list[str] = []
        for m in raw_candidates:
            if m and m not in candidate_models:
                candidate_models.append(m)

        with self._quota_lock:
            cooldowns = getattr(self, "_quota_cooldown_until", None)
            if cooldowns is None:
                cooldowns = {}
                self._quota_cooldown_until = cooldowns
            strikes = getattr(self, "_quota_429_strikes", None)
            if strikes is None:
                strikes = {}
                self._quota_429_strikes = strikes

            def _slot(key_fp: str, mdl: str) -> str:
                return f"byok:{key_fp}:{mdl}" if is_byok else f"key:{key_fp}:{mdl}"

            def _key_cooldown(key_fp: str, mdl: str) -> float:
                val = cooldowns.get(_slot(key_fp, mdl), 0.0)
                if single_server_key:
                    val = max(val, cooldowns.get(mdl, 0.0))
                return val

            def _model_min_cooldown(mdl: str) -> float:
                return min(_key_cooldown(self._key_fingerprint(k), mdl) for k in api_keys)

            now_mono = time.monotonic()
            active_models = [m for m in candidate_models if _model_min_cooldown(m) <= now_mono]
            if active_models:
                candidate_models = active_models
            elif candidate_models:
                soonest = min(candidate_models, key=_model_min_cooldown)
                remaining = _model_min_cooldown(soonest) - now_mono
                if remaining > 30.0:
                    raise RuntimeError(
                        f"All Gemini models in quota cooldown (soonest={soonest} in {remaining:.0f}s)"
                    )
                candidate_models = [soonest]

        requested_model = candidate_models[0] if candidate_models else (config.DEFAULT_LLM_MODEL or "")
        attempted_models: list[str] = []
        cascade_reasons: list[str] = []
        last_error: Optional[Exception] = None

        for model in candidate_models:
            if not model:
                continue
            attempted_models.append(model)
            url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
            contents = [{"role": "user", "parts": [{"text": prompt}]}]

            effective_max_tokens = max(16, int(max_tokens or 1024))
            no_thinking_models = getattr(self, "_no_thinking_budget_models", None)
            if no_thinking_models is None:
                no_thinking_models = set()
                self._no_thinking_budget_models = no_thinking_models
            use_thinking_budget = bool(json_mode) and (model not in no_thinking_models)

            no_seed_models = getattr(self, "_no_seed_models", None)
            if no_seed_models is None:
                no_seed_models = set()
                self._no_seed_models = no_seed_models
            use_seed = (temperature == 0 or temperature == 0.0) and (model not in no_seed_models)

            with self._quota_lock:
                now_m = time.monotonic()
                ready_keys = [k for k in api_keys if _key_cooldown(self._key_fingerprint(k), model) <= now_m]
                if not ready_keys:
                    soonest_k = min(api_keys, key=lambda k: _key_cooldown(self._key_fingerprint(k), model))
                    if _key_cooldown(self._key_fingerprint(soonest_k), model) - now_m <= 30.0:
                        ready_keys = [soonest_k]
                    else:
                        cascade_reasons.append(f"{model}:cooldown")
                        continue

            model_retired_404 = False
            for key_idx, active_key in enumerate(ready_keys):
                if model_retired_404:
                    break
                key_fp = self._key_fingerprint(active_key)
                headers = {
                    "Content-Type": "application/json",
                    "x-goog-api-key": active_key,
                }
                # Bounded retries for transient 429/503, unsupported thinkingConfig/seed (400), or MAX_TOKENS truncation
                max_tokens_retried = False
                for attempt in range(4):
                    generation_config: dict[str, Any] = {
                        "temperature": temperature,
                        "maxOutputTokens": effective_max_tokens,
                    }
                    if use_seed:
                        generation_config["seed"] = 42
                    if json_mode:
                        generation_config["responseMimeType"] = "application/json"
                        if use_thinking_budget:
                            generation_config["thinkingConfig"] = {"thinkingBudget": 0}

                    payload: dict[str, Any] = {
                        "contents": contents,
                        "generationConfig": generation_config,
                    }
                    if system_instruction:
                        payload["systemInstruction"] = {"parts": [{"text": system_instruction}]}

                    try:
                        resp = self._post_with_deadline(
                            url,
                            provider="gemini",
                            operation="generateContent",
                            protocol="gemini",
                            timeout=35.0,
                            model=model,
                            json=payload,
                            headers=headers,
                        )
                        if resp.status_code == 200:
                            log_api_usage("gemini_byok" if is_byok else "gemini", model, "generateContent")
                            data = resp.json()
                            raw_version = data.get("modelVersion") if isinstance(data, dict) else None
                            actual_version = raw_version.strip() if isinstance(raw_version, str) and raw_version.strip() else model
                            cands = data.get("candidates", []) if isinstance(data, dict) else []
                            if cands:
                                cand0 = cands[0] if isinstance(cands[0], dict) else {}
                                finish_reason = str(cand0.get("finishReason") or "").upper()
                                content = cand0.get("content", {})
                                parts = content.get("parts", [])
                                non_thought = [
                                    p["text"]
                                    for p in parts
                                    if isinstance(p, dict) and isinstance(p.get("text"), str) and not p.get("thought")
                                ]
                                text_out = non_thought[-1] if non_thought else (parts[0]["text"] if parts and "text" in parts[0] else None)

                                if finish_reason == "MAX_TOKENS":
                                    if not max_tokens_retried and effective_max_tokens < 8192:
                                        max_tokens_retried = True
                                        effective_max_tokens = min(8192, max(effective_max_tokens * 2, effective_max_tokens + 1024))
                                        logger.warning(
                                            "Gemini model %s hit finishReason=MAX_TOKENS; retrying with maxOutputTokens=%d",
                                            model,
                                            effective_max_tokens,
                                        )
                                        continue
                                    if json_mode and text_out is not None:
                                        try:
                                            json.loads(text_out)
                                        except (TypeError, ValueError):
                                            cascade_reasons.append(f"{model}:max_tokens_truncated_json")
                                            last_error = RuntimeError(
                                                f"Gemini model '{model}' truncated JSON response (finishReason=MAX_TOKENS)"
                                            )
                                            logger.warning(
                                                "Gemini model %s returned truncated JSON with finishReason=MAX_TOKENS; cascading.",
                                                model,
                                            )
                                            model_retired_404 = True
                                            break
                                    cascade_reasons.append(f"{model}:max_tokens")
                                    logger.warning("Gemini model %s stopped at finishReason=MAX_TOKENS.", model)

                                if text_out is not None:
                                    with self._quota_lock:
                                        slot = _slot(key_fp, model)
                                        strikes.pop(slot, None)
                                        cooldowns.pop(slot, None)
                                        if not is_byok:
                                            strikes.pop(model, None)
                                            cooldowns.pop(model, None)
                                    cascaded = model != requested_model or bool(cascade_reasons)
                                    record_provider_observation(
                                        provider="gemini",
                                        operation="generateContent",
                                        status="fallback" if cascaded else "reported",
                                        requested_model=requested_model,
                                        attempted_models=attempted_models,
                                        served_model=model,
                                        model_version=actual_version,
                                        fallback_reason="; ".join(cascade_reasons) if cascade_reasons else None,
                                    )
                                    return text_out
                            cascade_reasons.append(f"{model}:empty_candidates")
                            logger.warning(f"Gemini response has no text parts: {data}")
                            model_retired_404 = True
                            break
                        elif resp.status_code == 400 and (use_thinking_budget or use_seed):
                            body_low_400 = (resp.text or "").lower()
                            if use_seed and ("seed" in body_low_400 or not use_thinking_budget):
                                use_seed = False
                                no_seed_models.add(model)
                                logger.info(
                                    "Gemini model %s returned HTTP 400 with seed; caching model and retrying without seed.",
                                    model,
                                )
                                continue
                            if use_thinking_budget:
                                use_thinking_budget = False
                                no_thinking_models.add(model)
                                logger.info(
                                    "Gemini model %s returned HTTP 400 with thinkingConfig; caching model and retrying without thinkingConfig.",
                                    model,
                                )
                                continue
                        elif resp.status_code == 404:
                            # Cache 404 retired model IDs for 1 hour so they are skipped immediately
                            with self._quota_lock:
                                until_404 = time.monotonic() + 3600.0
                                for k in api_keys:
                                    cooldowns[_slot(self._key_fingerprint(k), model)] = until_404
                                if not is_byok:
                                    cooldowns[model] = until_404
                            cascade_reasons.append(f"{model}:http_404")
                            last_error = RuntimeError(f"Gemini HTTP 404 (model '{model}' not found)")
                            logger.info(f"Gemini model '{model}' returned 404; caching skip and cascading to next model...")
                            model_retired_404 = True
                            break
                        elif resp.status_code in (429, 503):
                            last_error = RuntimeError(f"Gemini HTTP {resp.status_code} on {model}")
                            with self._quota_lock:
                                slot = _slot(key_fp, model)
                                if resp.status_code == 429:
                                    strike = strikes.get(slot, 0) + 1
                                    strikes[slot] = strike
                                    body_low = (resp.text or "").lower()
                                    is_daily = "exceeded your current quota" in body_low or "daily" in body_low
                                    cooldown_s = (
                                        min(600.0, 180.0 * strike)
                                        if is_daily
                                        else min(600.0, 60.0 * (2 ** min(strike - 1, 3)))
                                    )
                                    until = time.monotonic() + cooldown_s
                                    cooldowns[slot] = until
                                    if not is_byok:
                                        if single_server_key:
                                            strikes[model] = strike
                                            cooldowns[model] = until
                                        else:
                                            now_chk = time.monotonic()
                                            all_cd = [cooldowns.get(_slot(self._key_fingerprint(k), model), 0.0) for k in api_keys]
                                            if all(ts > now_chk for ts in all_cd):
                                                strikes[model] = strike
                                                cooldowns[model] = min(all_cd)
                                elif resp.status_code == 503:
                                    until = time.monotonic() + 15.0
                                    cooldowns[slot] = until
                                    if single_server_key:
                                        cooldowns[model] = until
                            has_next_key = (key_idx + 1) < len(ready_keys)
                            if has_next_key:
                                cascade_reasons.append(f"{model}:key_rotate_http_{resp.status_code}")
                                logger.warning(
                                    f"Gemini model {model} hit HTTP {resp.status_code} on key #{key_idx + 1}; rotating to next server key..."
                                )
                                break
                            retry_after = 0.0
                            try:
                                retry_after = min(2.0, max(0.0, float(resp.headers.get("Retry-After", "0"))))
                            except (TypeError, ValueError):
                                retry_after = 0.0
                            if attempt == 0 and retry_after > 0:
                                time.sleep(retry_after)
                                continue
                            cascade_reasons.append(f"{model}:http_{resp.status_code}")
                            logger.warning(f"Gemini model {model} hit HTTP {resp.status_code}. Trying next model...")
                            break
                        elif resp.status_code in (401, 403):
                            last_error = RuntimeError(f"Gemini HTTP {resp.status_code} (invalid/unauthorized key)")
                            with self._quota_lock:
                                cooldowns[_slot(key_fp, model)] = time.monotonic() + 300.0
                            if (key_idx + 1) < len(ready_keys):
                                cascade_reasons.append(f"{model}:key_rotate_http_{resp.status_code}")
                                logger.warning(f"Gemini key #{key_idx + 1} returned HTTP {resp.status_code}; rotating key...")
                                break
                            cascade_reasons.append(f"{model}:http_{resp.status_code}")
                            resp.raise_for_status()
                        else:
                            cascade_reasons.append(f"{model}:http_{resp.status_code}")
                            resp.raise_for_status()
                    except (TokenBudgetStop, TaskCancelledError):
                        raise
                    except Exception as e:
                        last_error = e
                        if isinstance(e, (httpx.TimeoutException, TimeoutError)) or "timed out" in str(e).lower():
                            with self._quota_lock:
                                until_to = time.monotonic() + 180.0
                                cooldowns[_slot(key_fp, model)] = until_to
                                if single_server_key:
                                    cooldowns[model] = until_to
                        if not cascade_reasons or not cascade_reasons[-1].startswith(f"{model}:"):
                            cascade_reasons.append(f"{model}:{type(e).__name__}")
                        logger.warning(f"Gemini call to {model} failed: {e}. Trying fallback...")
                        break

        record_provider_observation(
            provider="gemini",
            operation="generateContent",
            status="error",
            requested_model=requested_model,
            attempted_models=attempted_models,
            fallback_reason="; ".join(cascade_reasons) or (str(last_error) if last_error else "all_models_failed"),
        )
        if last_error:
            raise last_error
        raise RuntimeError("Tất cả các mô hình Gemini đều không phản hồi.")

    def _call_openai_compatible(
        self,
        prompt: str,
        system_instruction: Optional[str],
        temperature: float,
        max_tokens: int,
        json_mode: bool,
    ) -> str:
        """Call DeepSeek or OpenAI-compatible endpoint."""
        api_key = self.settings.DEEPSEEK_API_KEY or self.settings.OPENAI_API_KEY
        base_url = (
            "https://api.deepseek.com/v1"
            if self.settings.DEEPSEEK_API_KEY
            else "https://api.openai.com/v1"
        )
        deepseek_model = (getattr(self.settings, "DEEPSEEK_MODEL", "") or "deepseek-chat").strip() or "deepseek-chat"
        openai_model = (getattr(self.settings, "OPENAI_MODEL", "") or "gpt-4o-mini").strip() or "gpt-4o-mini"
        model = (
            deepseek_model
            if self.settings.DEEPSEEK_API_KEY
            else openai_model
        )

        messages = []
        if system_instruction:
            messages.append({"role": "system", "content": system_instruction})
        messages.append({"role": "user", "content": prompt})

        payload: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if json_mode:
            payload["response_format"] = {"type": "json_object"}

        provider_name = "deepseek" if self.settings.DEEPSEEK_API_KEY else "openai"
        resp = self._post_with_deadline(
            f"{base_url}/chat/completions",
            provider=provider_name,
            operation="chat/completions",
            protocol="openai",
            timeout=45.0,
            json=payload,
            headers={"Authorization": f"Bearer {api_key}"},
        )
        resp.raise_for_status()
        body = resp.json()
        served_name = str(body.get("model") or model)
        record_provider_observation(
            provider=provider_name,
            operation="chat/completions",
            status="reported",
            requested_model=model,
            attempted_models=[model],
            served_model=served_name,
            model_version=served_name,
        )
        return body["choices"][0]["message"]["content"]

    def _call_local_cpu(
        self,
        prompt: str,
        system_instruction: Optional[str] = None,
        temperature: float = 0.2,
        max_tokens: int = 2048,
        json_mode: bool = False,
        agent: Optional[str] = None,
        model_tier: str = "7b",
    ) -> str:
        """
        Call local inference on Lenovo ThinkBook 14 G8+ AHP (Radeon 780M Vulkan / AVX-512)
        via Ollama or OpenAI-compatible server.
        Automatically picks 1.5B for CPU Min and 7B/8B for CPU Max when installed.
        """
        raise_if_task_cancelled("llm_local_cpu_probe")
        base_url = (self.settings.LOCAL_CPU_URL or "http://localhost:11434").rstrip("/")
        ollama_probe = probe_ollama_models(base_url=base_url)
        raise_if_task_cancelled("llm_local_cpu_post_probe")
        if not ollama_probe["online"]:
            raise ConnectionError("Ollama local server not running on port 11434")

        if model_tier == "1.5b":
            model_name = ollama_probe.get("cpu_min_model") or self.settings.LOCAL_CPU_MODEL or "qwen2.5:1.5b"
        else:
            model_name = ollama_probe.get("cpu_max_model") or "qwen2.5:7b-instruct"

        messages = []
        if system_instruction:
            messages.append({"role": "system", "content": system_instruction})
        messages.append({"role": "user", "content": prompt})

        # 1. Try Ollama native endpoint (/api/chat) with Vulkan / Flash-Attention options
        ollama_url = f"{base_url}/api/chat"
        payload: dict[str, Any] = {
            "model": model_name,
            "messages": messages,
            "stream": False,
            "options": {
                "temperature": temperature,
                "num_predict": max_tokens,
                "num_ctx": 4096,
            },
        }
        if json_mode:
            payload["format"] = "json"

        resp = self._post_with_deadline(
            ollama_url,
            provider="ollama",
            operation="api/chat",
            protocol="ollama",
            timeout=75.0,
            json=payload,
        )
        if resp.status_code == 200:
            data = resp.json()
            content = data.get("message", {}).get("content", "")
            if content:
                served_ollama = str(data.get("model") or model_name)
                record_provider_observation(
                    provider="ollama",
                    operation="api/chat",
                    status="reported",
                    requested_model=model_name,
                    attempted_models=[model_name],
                    served_model=served_ollama,
                    model_version=served_ollama,
                    agent=agent,
                )
                logger.info(f"Local Radeon 780M Vulkan [Ollama {model_name}] generated response ({len(content)} chars)")
                return content

        # 2. Fallback to OpenAI-compatible endpoint (/v1/chat/completions)
        compat_url = f"{base_url}/v1/chat/completions"
        compat_payload: dict[str, Any] = {
            "model": model_name,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if json_mode:
            compat_payload["response_format"] = {"type": "json_object"}

        resp = self._post_with_deadline(
            compat_url,
            provider="local_openai",
            operation="chat/completions",
            protocol="openai",
            timeout=75.0,
            json=compat_payload,
        )
        resp.raise_for_status()
        data = resp.json()
        served_compat = str(data.get("model") or model_name)
        record_provider_observation(
            provider="local_openai",
            operation="chat/completions",
            status="reported",
            requested_model=model_name,
            attempted_models=[model_name],
            served_model=served_compat,
            model_version=served_compat,
            agent=agent,
        )
        return data["choices"][0]["message"]["content"]

    def _call_remote_kaggle(self, task: str, payload: dict[str, Any]) -> Any:
        """
        Send task to remote Kaggle GPU server with Circuit Breaker resilience.
        Supports:
          1. /generate (FastAPI server in kaggle_worker.ipynb)
          2. /api/{task} (Unified API router)
          3. /v1/chat/completions (vLLM Dual T4 server for Qwen3-32B-AWQ / QwQ-32B-AWQ)
        """
        base_url = self.settings.REMOTE_INFERENCE_URL.rstrip("/")
        ep_key = "generate" if task == "generate" else f"api/{str(task).lstrip('/')}"
        timeout = max(30.0, self._endpoint_timeout(ep_key, None))

        # Circuit Breaker: Fail fast in 0.001s if remote recently timed out
        now = time.time()
        blocked_until = self._circuit_breaker_until.get(base_url, 0.0)
        if now < blocked_until:
            rem = int(blocked_until - now)
            endpoint = "generate" if task == "generate" else f"api/{task}"
            record_worker_observation(endpoint, payload.get("adapter", "generator"), status="circuit_open")
            raise RuntimeError(f"Kaggle GPU Worker đang offline hoặc không phản hồi (Circuit Breaker active {rem}s).")

        # Normalize adapter name so 'generator_qlora' -> 'generator', 'critic_qlora' -> 'critic', etc.
        if "adapter" in payload and payload["adapter"] not in (None, "none"):
            payload["adapter"] = canonical_adapter_name(str(payload["adapter"]))
        adapter = payload.get("adapter", "generator")

        # 1. Try /generate (primary endpoint in kaggle_worker.ipynb)
        if task == "generate":
            try:
                resp = self._post_worker(base_url, "generate", payload, timeout, adapter)
                if resp.status_code == 200:
                    self._circuit_breaker_until.pop(base_url, None)
                    result = resp.json()
                    if isinstance(result, dict):
                        return (
                            result.get("text")
                            or result.get("output")
                            or result.get("response")
                            or json.dumps(result, ensure_ascii=False)
                        )
                    return str(result)
            except (httpx.TimeoutException, httpx.ConnectError) as exc:
                self._circuit_breaker_until[base_url] = time.time() + 10.0
                raise RuntimeError(f"Không thể kết nối tới Kaggle GPU Worker tại {base_url}.") from exc
            except (TokenBudgetStop, TaskCancelledError):
                raise
            except Exception:
                pass
        else:
            try:
                resp = self._post_worker(base_url, f"api/{task}", payload, timeout, adapter)
                if resp.status_code == 200:
                    self._circuit_breaker_until.pop(base_url, None)
                    result = resp.json()
                    return result.get("output", result)
            except (httpx.TimeoutException, httpx.ConnectError) as exc:
                self._circuit_breaker_until[base_url] = time.time() + 10.0
                raise RuntimeError(f"Không thể kết nối tới Kaggle GPU Worker tại {base_url}.") from exc
            except (TokenBudgetStop, TaskCancelledError):
                raise
            except Exception:
                pass

        # 2. Try direct vLLM OpenAI-compatible endpoint (/v1/chat/completions) for 32B AWQ
        messages = []
        if payload.get("system_instruction"):
            messages.append({"role": "system", "content": payload["system_instruction"]})
        messages.append({"role": "user", "content": payload.get("prompt", "")})

        model_id = payload.get("model") or "Qwen/Qwen3-32B-AWQ"
        v1_payload: dict[str, Any] = {
            "model": model_id,
            "messages": messages,
            "temperature": payload.get("temperature", 0.2),
            "max_tokens": payload.get("max_tokens", 2048),
        }
        if payload.get("json_mode"):
            v1_payload["response_format"] = {"type": "json_object"}
        try:
            resp = self._post_worker(base_url, "v1/chat/completions", v1_payload, timeout, adapter)
            if resp.status_code == 200:
                self._circuit_breaker_until.pop(base_url, None)
                data = resp.json()
                return data["choices"][0]["message"]["content"]
        except (httpx.TimeoutException, httpx.ConnectError) as exc:
            self._circuit_breaker_until[base_url] = time.time() + 10.0
            raise RuntimeError(f"Không thể kết nối tới Kaggle GPU Worker tại {base_url}.") from exc
        except (TokenBudgetStop, TaskCancelledError):
            raise
        except Exception:
            pass

        self._circuit_breaker_until[base_url] = time.time() + 10.0
        raise RuntimeError(f"Không thể kết nối tới Kaggle GPU Worker tại {base_url}.")

    def _clean_and_parse_json(self, raw_text: str) -> dict[str, Any]:
        """Strip <think> blocks and markdown fences, then parse valid JSON."""
        no_think = re.sub(r"<think>.*?</think>", "", (raw_text or "").strip(), flags=re.DOTALL)
        cleaned = re.sub(r"^```json\s*", "", no_think.strip(), flags=re.MULTILINE)
        cleaned = re.sub(r"^```\s*", "", cleaned.strip(), flags=re.MULTILINE)
        cleaned = re.sub(r"```$", "", cleaned.strip(), flags=re.MULTILINE)
        try:
            return json.loads(cleaned)
        except json.JSONDecodeError:
            match = re.search(r"\{.*\}", cleaned, re.DOTALL)
            if match:
                try:
                    return json.loads(match.group(0))
                except json.JSONDecodeError:
                    pass
            return {"raw_text": raw_text, "error": "Failed to parse JSON response"}

    # Backward compatibility alias
    def _mock_fallback(self, prompt: str, json_mode: bool) -> str:
        return self._offline_extractive_fallback(prompt, json_mode)

    def _offline_extractive_fallback(self, prompt: str, json_mode: bool) -> str:
        raw_json = self._offline_extractive_fallback_json(prompt)
        if json_mode:
            return raw_json
        try:
            parsed = json.loads(raw_json)
            if isinstance(parsed, dict) and isinstance(parsed.get("answer"), str):
                return parsed["answer"]
        except Exception:
            pass
        return raw_json

    def _offline_extractive_fallback_json(self, prompt: str) -> str:
        """Context-aware dynamic offline fallback when API keys are unreachable or local mode.
        Produces clean, truthful, academic summaries and handles negative/unanswered quantitative queries.
        """
        match = re.search(
            r"""(?:Câu hỏi nghiên cứu|Câu hỏi|User Question|Question|Query):\s*\n?["']?([^\n"']+)""",
            prompt,
            re.IGNORECASE,
        )
        user_query = match.group(1).strip() if match else ""
        if not user_query:
            m2 = re.search(r"""(?:User Question|Question|Câu hỏi):\s*(.*?)(?:\n\n|\n[A-Z]|\Z)""", prompt, re.DOTALL | re.IGNORECASE)
            user_query = m2.group(1).strip() if m2 else prompt[:120].strip()

        prompt_content = prompt
        cut_markers = [
            "YÊU CẦU TRẢ VỀ",
            "Yêu cầu trả về",
            "OUTPUT FORMAT",
            "FORMAT REQUIREMENTS",
            "Trả về JSON",
            "ĐỊNH DẠNG JSON",
        ]
        for marker in cut_markers:
            if marker in prompt_content:
                prompt_content = prompt_content.split(marker)[0]

        unit_pattern = re.compile(
            r"\[Unit ID:\s*([^\|]+)\s*\|\s*Doc:\s*([^\|]+)\s*\|\s*Trang:\s*(\d+)\]:?\s*(.*?)(?=\n\s*\[Unit ID:|\Z)",
            re.DOTALL,
        )
        units = []
        for m in unit_pattern.finditer(prompt_content):
            uid = m.group(1).strip()
            doc = m.group(2).strip()
            page = int(m.group(3).strip())
            body = m.group(4).strip()
            if body:
                units.append({"id": uid, "doc_id": doc, "page_no": page, "text": body})

        def clean_doc_title(name: str) -> str:
            s = re.sub(r"^(?:gemini|doc)_corpus_[a-f0-9]+_", "", name, flags=re.IGNORECASE)
            s = re.sub(r"^(?:gemini|doc)_corpus_[a-f0-9]+", "", s, flags=re.IGNORECASE)
            s = re.sub(r"^(?:gemini|doc)_[a-f0-9]+_", "", s, flags=re.IGNORECASE)
            s = re.sub(r"^(?:gemini|doc)_[a-f0-9]+", "", s, flags=re.IGNORECASE)
            s = re.sub(r"^(?:gemini|doc)_", "", s, flags=re.IGNORECASE)
            s = re.sub(r"\.(?:pdf|md|txt)$", "", s, flags=re.IGNORECASE)
            clean = s.replace("_", " ").strip()
            return clean if clean else "Tài liệu nghiên cứu"

        def clean_caption_credit(s: str) -> str:
            res = re.sub(r"\(Ảnh:[^)]*\)", "", s).strip()
            res = re.sub(r"\(Nguồn:[^)]*\)", "", res).strip()
            return res

        def is_complete_sentence(s: str) -> bool:
            s_clean = clean_caption_credit(s).strip()
            if len(s_clean) < 25:
                return False
            if s_clean[-1] not in '.!?:\u201c\u201d;':
                return False
            last_tokens = re.findall(r"\w+", s_clean)
            last_word = last_tokens[-1].lower() if last_tokens else ""
            dangling_words = {
                "được", "là", "và", "của", "đã", "cho", "nhưng", "bởi", "ở", "vào",
                "ra", "tại", "với", "về", "trong", "để", "có", "sau", "trước", "khi",
                "mà", "theo", "các", "những", "thì", "do", "bị", "rằng", "gồm", "như",
            }
            if last_word in dangling_words:
                return False
            if not (s_clean[0].isalnum() or s_clean[0] in '\u201c\u201d\'['):
                return False
            return True

        def is_metadata_or_header(line: str) -> bool:
            l = clean_caption_credit(line).strip()
            if not l or len(l) < 20:
                return True
            if l.startswith("#") or l.startswith("---") or l.startswith("==="):
                return True
            if l.startswith("http://") or l.startswith("https://"):
                return True
            bad_phrases = [
                "Tác giả", "Năm xuất bản", "Nguồn công bố", "Liên kết tham chiếu",
                "Quyền riêng tư", "Cookie", "Theo tư liệu",
                "YÊU CẦU TRẢ VỀ", "ĐỊNH DẠNG JSON", "markdown bên ngoài",
                "Tóm tắt nội dung nghiên cứu", "Bối cảnh và Giá trị khoa học",
            ]
            for phrase in bad_phrases:
                if phrase.lower() in l.lower():
                    return True
            if l.lower().startswith("ảnh:"):
                return True
            return False

        def has_quantity_for_entity(sentence: str, query: str) -> bool:
            s = re.sub(r"\b\d{1,2}[./-]\d{1,2}[./-]\d{2,4}\b", "", sentence)
            s = re.sub(r"\b(?:ngày|tháng|năm|số)\s+\d+[\w-]*\b", "", s, flags=re.IGNORECASE)
            s = re.sub(r"\b(19\d\d|20\d\d)\b", "", s)

            num_match = re.search(r"\b\d+(?:[.,]\d+)?\b", s)
            if not num_match:
                return False

            m = re.search(r"bao nhiêu\s+([\w\s]+)", query, re.IGNORECASE)
            target = m.group(1).strip().split()[0] if m else ""
            if target and target.lower() in sentence.lower():
                return bool(
                    re.search(r"\b\d+\s*(?:nghìn|triệu|vạn|" + re.escape(target) + r")", s, re.IGNORECASE)
                    or re.search(re.escape(target) + r"[\w\s]{1,30}\b\d+", s, re.IGNORECASE)
                )
            return True

        if not units:
            return json.dumps(
                {
                    "answer": f"Không tìm thấy dữ liệu liên quan đến câu hỏi '{user_query}' trong tài liệu ngữ cảnh.",
                    "evidence_spans": [],
                    "claims": [],
                    "approved_claim_ids": [],
                    "perspectives": ["Yêu cầu cung cấp tài liệu"],
                    "sub_queries": [user_query],
                },
                ensure_ascii=False,
            )

        stop_words = {
            "và", "của", "cho", "với", "như", "thế", "nào", "được", "khi", "là", "gì",
            "ở", "đâu", "các", "những", "này", "đó", "ra", "vào", "từ", "về", "trong", "để", "có",
        }
        query_tokens = set(re.findall(r"\w+", user_query.lower())) - stop_words
        try:
            from utils.bilingual import expand_bilingual_tokens
            query_tokens = expand_bilingual_tokens(user_query, query_tokens)
        except Exception:
            pass
        is_slash_cmd = user_query.strip().startswith("/")
        is_general_summary = is_slash_cmd or any(
            kw in user_query.lower()
            for kw in [
                "tóm tắt", "tổng quan", "nội dung chính", "/tom-tat", "/so-sanh",
                "so sánh", "đóng góp", "/dong-gop", "điểm mới", "ưu nhược điểm"
            ]
        )
        is_numeric_query = any(
            kw in user_query.lower()
            for kw in ["bao nhiêu", "mấy", "số lượng", "tỷ lệ", "phần trăm", "chi phí", "ước lượng", "point", "kích thước", "size", "cần gì"]
        )
        is_temporal_query = any(
            kw in user_query.lower()
            for kw in ["khi nào", "ngày", "tháng", "năm", "thời gian", "giai đoạn", "lúc nào", "khi", "lịch sử"]
        )
        full_doc_text = " ".join(u["text"].lower() for u in units)
        content_words = [w for w in re.findall(r"\w+", user_query.lower()) if len(w) > 2 and w not in stop_words]
        content_overlap = [w for w in content_words if w in full_doc_text]
        content_cov = len(content_overlap) / max(1, len(content_words)) if content_words else 1.0

        expanded_words = set(content_words)
        try:
            from utils.bilingual import expand_bilingual_tokens
            expanded_words = expand_bilingual_tokens(user_query, expanded_words)
        except Exception:
            pass
        bilingual_overlap = [w for w in expanded_words if w.lower() in full_doc_text]

        # Generalized Out-of-Domain Detection:
        # If user query has substantive content words but ZERO overlap (even after bilingual expansion),
        # or contains foreign technical/proper terms that do not appear anywhere in the corpus.
        tech_q_tokens = [
            w.lower() for w in re.findall(r"\b[a-zA-Z0-9_-]{4,}\b", user_query)
            if w.lower() not in stop_words
        ]
        unmatched_tech = [t for t in tech_q_tokens if t not in full_doc_text]

        is_ood_subject = False
        if not is_general_summary and content_words:
            if len(bilingual_overlap) == 0:
                is_ood_subject = True
            elif tech_q_tokens and len(unmatched_tech) == len(tech_q_tokens) and len(content_overlap) <= 1:
                is_ood_subject = True

        if is_ood_subject and not is_general_summary:
            clean_q = user_query.strip()
            return json.dumps(
                {
                    "answer": (
                        f"Dựa trên các bài báo và tài liệu hiện có trong hệ thống, thông tin về \"{clean_q}\" "
                        f"**hoàn toàn không được đề cập**.\n\n"
                        f"Vui lòng hỏi các câu hỏi liên quan đến nội dung tài liệu được cung cấp hoặc tải thêm tài liệu liên quan lên hệ thống để phân tích."
                    ),
                    "evidence_spans": [],
                    "claims": [],
                    "approved_claim_ids": [],
                    "is_out_of_domain": True,
                    "perspectives": ["Từ chối trung thực (Honest Refusal)"],
                    "sub_queries": [clean_q],
                },
                ensure_ascii=False,
            )

        if is_general_summary:
            def is_admin_or_biblio(text: str) -> bool:
                t = text.lower()
                # 1. Emails & student identifiers
                if "@" in t and any(domain in t for domain in [".edu", ".vn", ".com", ".org", "@st.", "@huflit"]):
                    return True
                # 2. Author names, affiliations & academic/publisher metadata noise
                noise_keywords = [
                    "người thực hiện", "ước lượng (point)", "ước lượng point", "point",
                    "tổng cộng 27", "slide thuyết trình", "luyện tập thuyết trình",
                    "chuẩn bị nội dung slide", "tài liệu tham khảo", "tài liệu chính thức:",
                    "certbot.eff.org", "nginx.org/en/docs", "tv1", "tv2", "tv3", "nhóm trưởng", "cả nhóm",
                    "journal of science", "khoa công nghệ", "trường đại học", "tạp chí",
                    "huflit", "email:", "nhận bài:", "chấp nhận đăng:", "thông tin tác giả",
                    "tóm tắt—", "abstract—", "nguyễn thị", "tân khoa", "minh ý", "mai sương",
                    "mcgraw-hill", "series in computer science", "consulting editor", "tsing hua",
                    "practitioner's approach", "edition roger", "roger s. pressman", "all rights reserved",
                    "printed in the united states", "library of congress", "isbn", "cataloging-in-publication",
                    "publishing company", "dedication", "to barbara"
                ]
                if any(b in t for b in noise_keywords):
                    return True
                # 3. Uppercase document title header lines (e.g. NGHIÊN CỨU ĐA PHƯƠNG PHÁP...)
                words = [w for w in text.split() if len(w) > 1]
                if words and sum(1 for w in words if w.isupper()) / len(words) > 0.5:
                    return True
                return False

            sections_def = [
                {
                    "title": "1. Mục tiêu & Bối cảnh Nghiên cứu",
                    "keywords": ["mục tiêu", "bối cảnh", "nghiên cứu", "phát hiện", "đặt vấn đề", "tổng quan", "phương pháp", "thành phần cốt lõi"],
                },
                {
                    "title": "2. Phương pháp Tiếp cận & Kiến trúc Đánh giá",
                    "keywords": ["phương pháp", "mô hình", "kiến trúc", "bert", "transformer", "llama", "roberta", "thuật toán", "tiếp cận", "phân loại", "bốn nhóm"],
                },
                {
                    "title": "3. Kết quả Thực nghiệm & Số liệu Cốt lõi",
                    "keywords": ["kết quả", "thực nghiệm", "độ chính xác", "f1", "dữ liệu", "chính xác", "đạt", "số liệu", "chỉ số", "bộ dữ liệu", "8.453"],
                },
                {
                    "title": "4. Kết luận & Đánh đổi Triển khai (Trade-offs)",
                    "keywords": ["kết luận", "đánh đổi", "triển khai", "hạn chế", "khuyến nghị", "chi phí", "vận hành", "tối ưu", "cân nhắc", "thực tế"],
                }
            ]

            all_sents = []
            for u in units:
                unit_text = re.sub(r"(?<!\n)\r?\n(?!\r?\n)", " ", u["text"])
                raw_paras = [p.strip() for p in re.split(r"[\r\n]{2,}", unit_text) if len(p.strip()) > 20]
                for p in raw_paras:
                    if is_admin_or_biblio(p):
                        continue
                    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", p) if len(s.strip()) > 25]
                    for s in sentences:
                        if is_admin_or_biblio(s):
                            continue
                        all_sents.append((s, u))

            assigned_per_sec = {i: [] for i in range(len(sections_def))}
            used_sents = set()

            for sec_idx, sec in enumerate(sections_def):
                candidates_sec = []
                for s, u in all_sents:
                    norm_s = re.sub(r"\s+", " ", s.lower().strip())[:90]
                    if norm_s in used_sents:
                        continue
                    s_l = s.lower()
                    match_count = sum(1 for kw in sec["keywords"] if kw in s_l)
                    if match_count > 0:
                        candidates_sec.append((match_count, s, u, norm_s))
                candidates_sec.sort(key=lambda x: (x[0], len(x[1])), reverse=True)
                for _, s, u, norm_s in candidates_sec[:2]:
                    assigned_per_sec[sec_idx].append((s, u))
                    used_sents.add(norm_s)

            for sec_idx in range(len(sections_def)):
                if not assigned_per_sec[sec_idx] and all_sents:
                    for s, u in all_sents:
                        norm_s = re.sub(r"\s+", " ", s.lower().strip())[:90]
                        if norm_s not in used_sents and 50 <= len(s) <= 300:
                            assigned_per_sec[sec_idx].append((s, u))
                            used_sents.add(norm_s)
                            break

            clean_doc_names = list(dict.fromkeys(clean_doc_title(u["doc_id"]) for u in units if "doc_id" in u))
            main_title = clean_doc_names[0] if clean_doc_names else "Tài liệu Nghiên cứu"
            output_lines = [f"### Tóm tắt Trọng tâm: {main_title}\n\n---"]
            claims = []
            evidence_spans = []
            claim_idx = 1

            for sec_idx, sec in enumerate(sections_def):
                items = assigned_per_sec[sec_idx]
                if not items:
                    continue
                output_lines.append(f"\n#### {sec['title']}")
                for s, u in items:
                    output_lines.append(f"• {s} [{claim_idx}] (Trang {u['page_no']})")
                    claims.append({
                        "id": f"claim_{claim_idx}",
                        "text": s,
                        "evidence_unit_id": u["id"]
                    })
                    evidence_spans.append({
                        "quote": s,
                        "unit_id": u["id"],
                        "doc_id": u["doc_id"],
                        "page_no": u["page_no"]
                    })
                    claim_idx += 1

            if claims:
                return json.dumps({
                    "answer": "\n".join(output_lines),
                    "evidence_spans": evidence_spans,
                    "claims": claims,
                    "approved_claim_ids": [c["id"] for c in claims],
                    "perspectives": ["Tóm tắt cấu trúc điều hành (Executive Summary)"],
                    "sub_queries": [user_query],
                }, ensure_ascii=False)

        candidates = []
        for u in units:
            unit_text = re.sub(r"(?<!\n)\r?\n(?!\r?\n)", " ", u["text"])
            raw_paras = [p.strip() for p in re.split(r"[\r\n]{2,}", unit_text) if len(p.strip()) > 20]
            if not raw_paras:
                raw_paras = [unit_text.strip()]
            for p in raw_paras:
                if is_metadata_or_header(p):
                    continue
                sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", p) if len(s.strip()) > 20]
                if not sentences:
                    sentences = [p]
                for idx_s, raw_s in enumerate(sentences):
                    s = clean_caption_credit(raw_s).strip()
                    if is_metadata_or_header(s) or not is_complete_sentence(s):
                        continue
                    s_tokens = set(re.findall(r"\w+", s.lower())) - stop_words
                    overlap = len(query_tokens & s_tokens)
                    has_quant = has_quantity_for_entity(s, user_query)
                    has_date = bool(re.search(r"\b\d{1,2}[./-]\d{1,2}[./-]\d{2,4}\b", s) or re.search(r"\b(19\d\d|20\d\d)\b", s))

                    if is_general_summary:
                        richness = 3 if 60 <= len(s) <= 350 else 1
                        score = overlap * 2 + richness
                    elif is_numeric_query:
                        score = overlap * 2 + (6 if has_quant else 0)
                    elif is_temporal_query:
                        score = overlap * 2 + (7 if has_date else 0)
                    else:
                        score = overlap

                    # Expand ±1 neighboring sentence for richer context window
                    window_sents = [s]
                    if idx_s + 1 < len(sentences) and is_complete_sentence(sentences[idx_s + 1]):
                        window_sents.append(sentences[idx_s + 1])
                    window_text = " ".join(window_sents)
                    candidates.append((score, window_text, u, has_quant))

        candidates.sort(key=lambda x: x[0], reverse=True)

        selected = []
        seen = set()
        min_score_required = 1 if is_general_summary else min(2, max(1, len(query_tokens)))
        for score, s, u, has_quant in candidates:
            norm_s = re.sub(r"\s+", " ", s.lower().strip())[:90]
            if (score >= min_score_required or is_general_summary) and norm_s not in seen:
                seen.add(norm_s)
                selected.append((s, u, has_quant))
                if len(selected) >= 4:
                    break

        if not selected and candidates and candidates[0][0] >= 1:
            for score, s, u, has_quant in candidates:
                norm_s = re.sub(r"\s+", " ", s.lower().strip())[:90]
                if score >= 1 and norm_s not in seen:
                    seen.add(norm_s)
                    selected.append((s, u, has_quant))
                    if len(selected) >= 4:
                        break

        if not selected:
            return json.dumps(
                {
                    "answer": f"Tài liệu đã chọn không chứa nội dung trả lời cho câu hỏi: '{user_query}'.",
                    "evidence_spans": [],
                    "claims": [],
                    "approved_claim_ids": [],
                    "perspectives": ["Tìm kiếm bổ sung"],
                    "sub_queries": [user_query],
                },
                ensure_ascii=False,
            )

        evidence_spans = []
        claims = []
        summary_bullets = []

        for idx, (quote, u, has_quant) in enumerate(selected):
            cl_id = f"claim_{idx + 1}"
            evidence_spans.append(
                {
                    "quote": quote,
                    "unit_id": u["id"],
                    "doc_id": u["doc_id"],
                    "page_no": u["page_no"],
                }
            )
            claims.append(
                {
                    "id": cl_id,
                    "text": quote,
                    "evidence_unit_id": u["id"],
                }
            )
            summary_bullets.append(f"• {quote} [{idx + 1}] (Trang {u['page_no']})")

        clean_doc_names = list(dict.fromkeys(clean_doc_title(u["doc_id"]) for _, u, _ in selected))
        doc_header = f"Dựa trên tài liệu đã chọn (**{', '.join(clean_doc_names)}**):"

        any_quantity = any(has_quant for _, _, has_quant in selected)
        if is_numeric_query and not any_quantity:
            answer_text = (
                f"{doc_header}\n\n"
                f"**Lưu ý:** Tài liệu nguồn không cung cấp số lượng hoặc con số cụ thể cho câu hỏi: *\"{user_query}\"*.\n\n"
                f"Văn bản nguồn chỉ đề cập đến nội dung liên quan sau:\n\n"
                + "\n\n".join(summary_bullets)
            )
        elif is_general_summary:
            answer_text = (
                f"Dưới đây là tóm tắt các phát hiện và nội dung khoa học trọng tâm từ (**{', '.join(clean_doc_names)}**):\n\n"
                + "\n\n".join(summary_bullets)
            )
        else:
            answer_text = f"{doc_header}\n\n" + "\n\n".join(summary_bullets)

        return json.dumps(
            {
                "answer": answer_text,
                "evidence_spans": evidence_spans,
                "claims": claims,
                "approved_claim_ids": [c["id"] for c in claims],
                "perspectives": ["Phân tích nội dung văn bản gốc"],
                "sub_queries": [user_query],
            },
            ensure_ascii=False,
        )


llm_client = UnifiedLLMClient()
