"""
Worker capability negotiation & TTL cache for remote Dense/Rerank backends.
Prevents HTTP 422 on legacy Kaggle workers (max_rerank_candidates=15, max_embedding_batch=16)
while automatically unlocking Modal Triple-L4 limits (30 candidates, 32 batch, 2048 embed tokens, 1024 rerank tokens, 4096d).
"""

from __future__ import annotations

from dataclasses import dataclass
import os
import threading
import time
from typing import Any, Mapping
from urllib.parse import urlsplit


MODAL_EMBEDDING_MAX_CHARS = 8192


@dataclass(frozen=True)
class WorkerCapabilities:
    embedding_dimension: int = 1024
    max_embedding_batch: int = 16
    max_embedding_tokens: int = 512
    max_embedding_chars: int = 4096
    max_rerank_candidates: int = 15
    max_rerank_tokens: int = 512
    supports_input_type: bool = False
    supports_max_tokens: bool = False
    source: str = "default_safe"


_DEFAULT_SAFE_CAPS = WorkerCapabilities()
_MODAL_EMBEDDING_CAPS = WorkerCapabilities(
    max_embedding_chars=MODAL_EMBEDDING_MAX_CHARS, max_embedding_tokens=2048, max_embedding_batch=32,
)
_LEGACY_CAPS = WorkerCapabilities(source="legacy_health")
_CAP_LOCK = threading.RLock()
_CAP_CACHE: dict[str, tuple[float, WorkerCapabilities]] = {}
_CAP_TTL_SECONDS = 300.0


def clear_worker_capabilities_cache() -> None:
    with _CAP_LOCK:
        _CAP_CACHE.clear()


def parse_worker_capabilities(health_payload: Mapping[str, Any] | None) -> WorkerCapabilities:
    """Parse `worker_capabilities` from a worker `/health` payload with safe Kaggle defaults."""
    if not isinstance(health_payload, Mapping):
        return _DEFAULT_SAFE_CAPS
    raw = health_payload.get("worker_capabilities")
    if not isinstance(raw, Mapping):
        return _LEGACY_CAPS

    def _pos_int(key: str, default: int, *, low: int = 1, high: int = 32768) -> int:
        val = raw.get(key)
        if isinstance(val, bool):
            return default
        try:
            iv = int(val)
            return max(low, min(high, iv))
        except (TypeError, ValueError, OverflowError):
            return default

    return WorkerCapabilities(
        embedding_dimension=_pos_int("embedding_dimension", 1024, low=128, high=4096),
        max_embedding_batch=_pos_int("max_embedding_batch", 16, low=1, high=64),
        max_embedding_tokens=_pos_int("max_embedding_tokens", 512, low=128, high=32768),
        max_embedding_chars=_pos_int("max_embedding_chars", 4096, high=32768),
        max_rerank_candidates=_pos_int("max_rerank_candidates", 15, low=2, high=64),
        max_rerank_tokens=_pos_int("max_rerank_tokens", 512, low=128, high=4096),
        supports_input_type=bool(raw.get("supports_input_type", False)),
        supports_max_tokens=bool(raw.get("supports_max_tokens", False)),
        source="declared_health",
    )


def register_worker_capabilities(url: str, health_payload: Mapping[str, Any] | None) -> WorkerCapabilities:
    clean_url = str(url or "").strip().rstrip("/")
    caps = parse_worker_capabilities(health_payload)
    if clean_url:
        with _CAP_LOCK:
            _CAP_CACHE[clean_url] = (time.monotonic(), caps)
    return caps


def _embedding_host_limits(url: str | None) -> WorkerCapabilities:
    # MODAL_SERVERLESS_MODE describes the caller, not the target worker.
    host = urlsplit(url or "").hostname or ""
    return _MODAL_EMBEDDING_CAPS if host.endswith((".modal.run", ".modal.direct")) else _DEFAULT_SAFE_CAPS


def get_cached_worker_capabilities(url: str | None) -> WorkerCapabilities:
    """Return cached declared capabilities for `url`, or safe Kaggle-compatible defaults (zero I/O)."""
    clean_url = str(url or "").strip().rstrip("/")
    if not clean_url:
        return _DEFAULT_SAFE_CAPS
    now = time.monotonic()
    with _CAP_LOCK:
        entry = _CAP_CACHE.get(clean_url)
        if entry is not None:
            if now - entry[0] <= _CAP_TTL_SECONDS:
                return entry[1]
            # Keep the preprocessing key stable for standard Modal workers while
            # respecting narrower limits observed on this specific endpoint.
            limits = _embedding_host_limits(clean_url)
            previous = entry[1]
            return WorkerCapabilities(
                source="expired",
                max_embedding_chars=min(previous.max_embedding_chars, limits.max_embedding_chars),
                max_embedding_tokens=min(previous.max_embedding_tokens, limits.max_embedding_tokens),
                max_embedding_batch=min(previous.max_embedding_batch, limits.max_embedding_batch),
            )
    return _DEFAULT_SAFE_CAPS


def resolve_rerank_max_candidates(url: str | None, *, default_cap: int = 15) -> int:
    """Resolve effective rerank candidate ceiling respecting BOTH env config and worker capability."""
    caps = get_cached_worker_capabilities(url)
    env_raw = os.getenv("REMOTE_RERANK_MAX_CANDIDATES", "").strip()
    if env_raw.isdigit() and int(env_raw) >= 2:
        desired = int(env_raw)
    elif caps.source == "declared_health":
        desired = caps.max_rerank_candidates
    else:
        desired = int(default_cap)
    return max(2, min(desired, caps.max_rerank_candidates))


def resolve_rerank_max_chars(url: str | None, *, default_chars: int = 1600) -> int:
    caps = get_cached_worker_capabilities(url)
    env_raw = os.getenv("REMOTE_RERANK_MAX_CHARS", "").strip()
    if env_raw.isdigit() and int(env_raw) >= 256:
        return min(4096, int(env_raw))
    if caps.source == "declared_health" and caps.max_rerank_tokens >= 1024:
        return max(default_chars, 2400)
    return default_chars


def resolve_rerank_max_tokens(url: str | None) -> int | None:
    """Resolve optional per-request `max_tokens` for `/api/rerank` ONLY when worker declares support."""
    caps = get_cached_worker_capabilities(url)
    if not caps.supports_max_tokens:
        return None
    env_raw = os.getenv("REMOTE_RERANK_MAX_TOKENS", "").strip()
    if env_raw.isdigit() and int(env_raw) >= 128:
        return max(128, min(int(env_raw), caps.max_rerank_tokens))
    return None


def resolve_embedding_batch_size(url: str | None, *, default_batch: int = 16) -> int:
    caps = get_cached_worker_capabilities(url)
    return max(1, min(int(default_batch), caps.max_embedding_batch))


def _embedding_limits(url: str | None, default_chars: int) -> tuple[int, int]:
    caps = get_cached_worker_capabilities(url)
    if caps.source in {"declared_health", "expired"}:
        return caps.max_embedding_chars, caps.max_embedding_tokens
    if caps.source == "default_safe":
        limits = _embedding_host_limits(url)
        if limits is _MODAL_EMBEDDING_CAPS:
            return limits.max_embedding_chars, limits.max_embedding_tokens
    return min(default_chars, caps.max_embedding_chars), caps.max_embedding_tokens


def resolve_embedding_query_max_chars(url: str | None, *, default_chars: int = 4096) -> int:
    return _embedding_limits(url, default_chars)[0]


def resolve_embedding_max_chars(
    url: str | None,
    model_name: str = "",
    *,
    legacy_qwen_chars: int = 1400,
    default_chars: int = 4096,
) -> int:
    """Bound the transmitted text. Only the worker tokenizer can enforce a token budget."""
    schema_cap, token_cap = _embedding_limits(url, default_chars)
    env_raw = os.getenv("REMOTE_DENSE_MAX_CHARS", "").strip()
    if env_raw.isdecimal() and int(env_raw) >= 256:
        schema_cap = min(schema_cap, int(env_raw))
    if token_cap >= 2048:
        return min(schema_cap, MODAL_EMBEDDING_MAX_CHARS)
    if token_cap >= 1024:
        return min(schema_cap, default_chars)
    clean_model = str(model_name or "").strip().lower()
    if "qwen3-embedding" in clean_model and any(sz in clean_model for sz in ("-8b", "-4b")):
        return min(schema_cap, int(legacy_qwen_chars))
    return min(schema_cap, int(default_chars))
