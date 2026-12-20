"""Cross-encoder client that preserves the candidate set and validates every score."""

import math
import re
import threading
from typing import Any

import httpx

from agents.agent1_retrieval.tools.worker_capabilities import (
    resolve_rerank_max_candidates,
    resolve_rerank_max_tokens,
)
from core.config import get_run_settings
from core.task_scheduler import effective_http_timeout, make_cancellable_post, raise_if_task_cancelled
from core.token_usage import metered_post


MAX_CANDIDATES = 15
MAX_TEXT_LENGTH = 4096

_LAST_RERANK_META = threading.local()


def get_last_rerank_model() -> str | None:
    """Returns the concrete model name returned by the most recent `rerank_passages()` call on this thread."""
    val = getattr(_LAST_RERANK_META, "model", None)
    return str(val) if isinstance(val, str) and val.strip() else None


def get_last_rerank_meta() -> dict[str, Any]:
    """Returns exact runtime metadata from the most recent `rerank_passages()` call on this thread."""
    return {
        "model": get_last_rerank_model(),
        "effective_max_tokens": getattr(_LAST_RERANK_META, "effective_max_tokens", None),
        "candidates_sent": getattr(_LAST_RERANK_META, "candidates_sent", None),
    }


def clear_last_rerank_model() -> None:
    _LAST_RERANK_META.model = None
    _LAST_RERANK_META.effective_max_tokens = None
    _LAST_RERANK_META.candidates_sent = None


ALLOWED_QWEN3_RERANKER_MODELS = frozenset({
    "Qwen/Qwen3-Reranker-8B",
    "Qwen/Qwen3-Reranker-4B",
    "Qwen/Qwen3-Reranker-0.6B",
})


class RerankError(RuntimeError):
    """The caller can keep the original retrieval ranking."""


def rerank_passages(
    query: str,
    candidates: list[dict[str, Any]],
    *,
    client: httpx.Client,
    url: str,
    model: str,
    timeout: float,
    keep_prefix: int = 0,
    max_text_length: int = MAX_TEXT_LENGTH,
    max_candidates: int | None = None,
    max_tokens: int | None = None,
) -> tuple[list[dict[str, Any]], str, bool]:
    effective_max = max(256, min(int(max_text_length or MAX_TEXT_LENGTH), MAX_TEXT_LENGTH))
    worker_cap = resolve_rerank_max_candidates(url, default_cap=MAX_CANDIDATES)
    effective_cands = (
        max(2, min(int(max_candidates), worker_cap))
        if max_candidates is not None
        else worker_cap
    )
    texts = [str(doc.get("text") or "").strip()[:effective_max] for doc in candidates[:effective_cands]]
    clean_query = query.strip()[:MAX_TEXT_LENGTH]
    if not clean_query or not all(texts):
        raise RerankError("missing_rerank_input")
    token = (getattr(get_run_settings(), "REMOTE_INFERENCE_TOKEN", "") or "").strip()
    req_timeout = effective_http_timeout(timeout)
    payload: dict[str, Any] = {"query": clean_query, "candidates": texts}
    eff_req_max_tokens = max_tokens if max_tokens is not None else resolve_rerank_max_tokens(url)
    if eff_req_max_tokens is not None:
        payload["max_tokens"] = int(eff_req_max_tokens)
    req_kwargs: dict[str, Any] = {"json": payload, "timeout": req_timeout}
    if token:
        req_kwargs["headers"] = {"Authorization": f"Bearer {token}"}
    raise_if_task_cancelled("remote_rerank_pre_request")
    try:
        response = metered_post(
            make_cancellable_post(client), f"{url.rstrip('/')}/api/rerank", provider="kaggle", operation="api/rerank", protocol="worker",
            **req_kwargs,
        )
    except httpx.TimeoutException as exc:
        raise_if_task_cancelled("remote_rerank_timeout")
        raise RerankError("reranker_timeout") from exc
    except httpx.RequestError as exc:
        raise_if_task_cancelled("remote_rerank_request_error")
        raise RerankError("reranker_unreachable") from exc
    raise_if_task_cancelled("remote_rerank_post_request")
    if response.status_code != 200:
        raise RerankError(f"reranker_http_{response.status_code}")
    try:
        data = response.json()
        if data["model"] != model and data["model"] not in ALLOWED_QWEN3_RERANKER_MODELS:
            raise RerankError("reranker_model_mismatch")
        _LAST_RERANK_META.model = str(data["model"])
        _LAST_RERANK_META.candidates_sent = len(texts)
        hdr_max_tok = response.headers.get("X-Research-Rerank-Max-Tokens") if hasattr(response, "headers") else None
        raw_eff_tok = data.get("effective_max_tokens")
        if raw_eff_tok is None and hdr_max_tok and str(hdr_max_tok).isdigit():
            raw_eff_tok = int(hdr_max_tok)
        # A request is not evidence that the worker honored the requested budget.
        _LAST_RERANK_META.effective_max_tokens = int(raw_eff_tok) if raw_eff_tok is not None else None
        revision, scores, indices = data["revision"], data["scores"], data["ranked_indices"]
        if not isinstance(revision, str) or not re.fullmatch(r"[a-f0-9]{40}", revision):
            raise ValueError("Invalid reranker revision")
        if (not isinstance(scores, list) or len(scores) != len(texts)
                or any(type(score) not in (float, int) or not math.isfinite(score) for score in scores)):
            raise ValueError("Expected one finite score for each passage")
        original_order = list(range(len(texts)))
        expected_order = sorted(original_order, key=scores.__getitem__, reverse=True)
        if not isinstance(indices, list) or any(type(index) is not int for index in indices) or indices != expected_order:
            raise ValueError("Invalid reranker indices")
    except (KeyError, TypeError, ValueError, OverflowError) as exc:
        raise RerankError("invalid_reranker_response") from exc
    # Protect top-ranked evidence after validating the full model order.
    order = original_order[:keep_prefix] + [index for index in indices if index >= keep_prefix]
    ordered = [candidates[index] for index in order]
    return ordered + candidates[len(texts):], revision, order != original_order
