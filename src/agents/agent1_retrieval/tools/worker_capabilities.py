"""
Worker capability negotiation & TTL cache for remote Dense/Rerank backends.
Prevents HTTP 422 on legacy Kaggle workers (max_rerank_candidates=15, max_embedding_batch=16)
while automatically unlocking Modal Triple-L4 limits (30 candidates, 32 batch, 1024 tokens, 4096d).
"""

from __future__ import annotations

from dataclasses import dataclass
import os
import threading
import time
from typing import Any, Mapping


@dataclass(frozen=True)
class WorkerCapabilities:
    embedding_dimension: int = 1024
    max_embedding_batch: int = 16
    max_rerank_candidates: int = 15
    max_rerank_tokens: int = 512
    supports_input_type: bool = False
    supports_max_tokens: bool = False
    source: str = "default_safe"


_DEFAULT_SAFE_CAPS = WorkerCapabilities()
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
        return _DEFAULT_SAFE_CAPS

    def _pos_int(key: str, default: int, *, low: int = 1, high: int = 8192) -> int:
        val = raw.get(key)
        if isinstance(val, bool):
            return default
        try:
            iv = int(val)
            return max(low, min(high, iv))
        except (TypeError, ValueError):
            return default

    return WorkerCapabilities(
        embedding_dimension=_pos_int("embedding_dimension", 1024, low=128, high=4096),
        max_embedding_batch=_pos_int("max_embedding_batch", 16, low=1, high=64),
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


def get_cached_worker_capabilities(url: str | None) -> WorkerCapabilities:
    """Return cached declared capabilities for `url`, or safe Kaggle-compatible defaults (zero I/O)."""
    clean_url = str(url or "").strip().rstrip("/")
    if not clean_url:
        return _DEFAULT_SAFE_CAPS
    now = time.monotonic()
    with _CAP_LOCK:
        entry = _CAP_CACHE.get(clean_url)
        if entry is not None and (now - entry[0]) <= _CAP_TTL_SECONDS:
            return entry[1]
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
