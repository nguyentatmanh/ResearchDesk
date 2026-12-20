"""Scoped dense retrieval using the versioned worker embedding contract."""

from collections import OrderedDict
import os
import re
import threading
import time
from typing import Any

import httpx
import numpy as np

from core.config import get_run_settings
from core.task_scheduler import effective_http_timeout, make_cancellable_post, raise_if_task_cancelled
from core.token_usage import metered_post


DEFAULT_DENSE_WEIGHT = 0.67
# The second pass combines two short rankings. A smaller offset lets dense-only hits compete.
DEFAULT_DENSE_RRF_K = 2

ALLOWED_EMBEDDING_DIMENSIONS = frozenset({256, 384, 512, 768, 1024, 1536, 2048, 2560, 3072, 4096})

MODEL_ALLOWED_DIMENSIONS: dict[str, frozenset[int]] = {
    "Qwen/Qwen3-Embedding-8B": frozenset({256, 384, 512, 768, 1024, 1536, 2048, 3072, 4096}),
    "Qwen/Qwen3-Embedding-4B": frozenset({256, 384, 512, 768, 1024, 1536, 2048, 2560}),
    "Qwen/Qwen3-Embedding-0.6B": frozenset({256, 384, 512, 768, 1024}),
    "BAAI/bge-m3": frozenset({1024}),
    "BAAI/bge-large-en-v1.5": frozenset({1024}),
}


class DenseRetrievalError(RuntimeError):
    """A dense failure that allows the caller to keep its sparse ranking."""


def allowed_dimensions_for_model(model_name: str) -> frozenset[int]:
    """Return valid embedding dimensions for a given embedding model identifier."""
    clean = str(model_name or "").strip()
    if clean in MODEL_ALLOWED_DIMENSIONS:
        return MODEL_ALLOWED_DIMENSIONS[clean]
    return ALLOWED_EMBEDDING_DIMENSIONS


class RemoteDenseRetriever:
    BATCH_SIZE = 16
    MAX_TEXT_LENGTH = 4096
    QWEN3_LARGE_PASSAGE_MAX_LENGTH = 1400
    DIMENSION = 1024  # Legacy reference default for BGE-M3; validated dynamically per model/revision
    CACHE_SIZE = 4096

    def __init__(self) -> None:
        self._identity: tuple[str, str, str, int] | None = None
        self._cache: OrderedDict[str, np.ndarray] = OrderedDict()
        self._unreachable_until: dict[str, float] = {}
        self._inflight: dict[tuple[tuple[str, str, str, int], str], threading.Event] = {}
        self._lock = threading.RLock()

    ALLOWED_QWEN3_EMBEDDING_MODELS = frozenset({
        "Qwen/Qwen3-Embedding-8B",
        "Qwen/Qwen3-Embedding-4B",
        "Qwen/Qwen3-Embedding-0.6B",
    })

    def _embed(
        self,
        client: httpx.Client,
        url: str,
        model: str,
        texts: list[str],
        deadline: float,
        *,
        input_type: str = "auto",
        expected_dim: int | None = None,
    ) -> tuple[str, str, int, np.ndarray]:
        now = time.monotonic()
        with self._lock:
            unreachable_until = self._unreachable_until.get(url, 0.0)
        if unreachable_until > now:
            raise DenseRetrievalError("embedding_worker_unreachable")
        remaining = deadline - now
        if remaining <= 0:
            raise DenseRetrievalError("embedding_timeout")
        req_timeout = effective_http_timeout(remaining)
        token = (getattr(get_run_settings(), "REMOTE_INFERENCE_TOKEN", "") or "").strip()
        payload: dict[str, Any] = {"texts": texts}
        if input_type in {"query", "passage"}:
            payload["input_type"] = input_type
        req_kwargs: dict[str, Any] = {"json": payload, "timeout": req_timeout}
        if token:
            req_kwargs["headers"] = {"Authorization": f"Bearer {token}"}
        try:
            response = metered_post(
                make_cancellable_post(client), f"{url}/api/embed", provider="kaggle", operation="api/embed",
                protocol="worker", **req_kwargs,
            )
        except httpx.TimeoutException as exc:
            raise_if_task_cancelled("remote_dense_timeout")
            raise DenseRetrievalError("embedding_timeout") from exc
        except httpx.RequestError as exc:
            raise_if_task_cancelled("remote_dense_request_error")
            with self._lock:
                self._unreachable_until[url] = time.monotonic() + 15.0
            raise DenseRetrievalError("embedding_worker_unreachable") from exc
        if time.monotonic() >= deadline:
            raise DenseRetrievalError("embedding_timeout")
        if response.status_code != 200:
            raise DenseRetrievalError(f"embedding_http_{response.status_code}")

        try:
            data = response.json()
            worker_model = data["model"]
            if not isinstance(worker_model, str) or not worker_model.strip():
                raise ValueError("Invalid worker model name")
            if worker_model != model and worker_model not in self.ALLOWED_QWEN3_EMBEDDING_MODELS:
                raise DenseRetrievalError("embedding_model_mismatch")
            revision = data["revision"]
            if not isinstance(revision, str) or not re.fullmatch(r"[a-f0-9]{40}", revision):
                raise ValueError("Invalid checkpoint revision")
            rows = data["embeddings"]
            if not isinstance(rows, list) or len(rows) != len(texts) or not rows:
                raise ValueError("Expected one numeric vector for each input")
            first_row = rows[0]
            if not isinstance(first_row, list) or not first_row:
                raise ValueError("Invalid first embedding row")

            declared_dim = data.get("dimension")
            if declared_dim is not None:
                if type(declared_dim) is not int or declared_dim <= 0:
                    raise ValueError("Invalid declared embedding dimension")
                actual_dim = declared_dim
            else:
                actual_dim = len(first_row)

            allowed_dims = allowed_dimensions_for_model(worker_model)
            if actual_dim not in allowed_dims:
                raise ValueError(f"Dimension {actual_dim} not allowed for model {worker_model}")
            if expected_dim is not None and actual_dim != expected_dim:
                raise DenseRetrievalError("embedding_dimension_mismatch")

            if any(
                not isinstance(row, list)
                or len(row) != actual_dim
                or any(type(value) not in (float, int) for value in row)
                for row in rows
            ):
                raise ValueError("Expected uniform numeric vectors matching embedding dimension")
            vectors = np.asarray(rows, dtype=np.float32)
            if vectors.shape != (len(texts), actual_dim) or not np.isfinite(vectors).all():
                raise ValueError("Invalid embedding shape or non-finite values")
            norms = np.linalg.norm(vectors, axis=1, keepdims=True)
            if not np.isfinite(norms).all() or (norms <= 0).any():
                raise ValueError("Invalid embedding norm")
        except DenseRetrievalError:
            raise
        except (KeyError, ValueError, TypeError, OverflowError) as exc:
            raise DenseRetrievalError("invalid_embedding_response") from exc
        self.last_dimension: int | None = int(actual_dim)
        return str(worker_model), revision, int(actual_dim), vectors / norms

    def _fetch_batches_outside_lock(
        self,
        *,
        client: httpx.Client,
        url: str,
        model: str,
        worker_model: str,
        revision: str,
        dim: int,
        texts_to_fetch: list[str],
        deadline: float,
        batch_size: int,
    ) -> dict[str, np.ndarray]:
        fetched: dict[str, np.ndarray] = {}
        eff_batch = max(1, int(batch_size or self.BATCH_SIZE))
        for start in range(0, len(texts_to_fetch), eff_batch):
            raise_if_task_cancelled("remote_dense_batch_embed")
            batch = texts_to_fetch[start : start + eff_batch]
            batch_model, batch_revision, batch_dim, batch_vectors = self._embed(
                client,
                url,
                model,
                batch,
                deadline,
                input_type="passage",
                expected_dim=dim,
            )
            raise_if_task_cancelled("remote_dense_post_batch_embed")
            if batch_revision != revision or batch_model != worker_model or batch_dim != dim:
                raise DenseRetrievalError("embedding_revision_changed")
            fetched.update(zip(batch, batch_vectors, strict=True))
        return fetched

    def rank(
        self,
        query: str,
        passages: list[dict[str, Any]],
        *,
        top_k: int,
        client: httpx.Client,
        url: str,
        model: str,
        timeout: float,
        batch_size: int | None = None,
    ) -> tuple[list[dict[str, Any]], str]:
        raw_texts = [str(passage.get("text") or "").strip() for passage in passages]
        if not any(raw_texts) or not query.strip():
            raise DenseRetrievalError("missing_embedding_input")

        deadline = time.monotonic() + effective_http_timeout(timeout)
        url = url.rstrip("/")
        raise_if_task_cancelled("remote_dense_query_embed")
        worker_model, revision, dim, query_vectors = self._embed(
            client,
            url,
            model,
            [query.strip()[: self.MAX_TEXT_LENGTH]],
            deadline,
            input_type="query",
        )
        raise_if_task_cancelled("remote_dense_post_query_embed")
        identity = (url, worker_model, revision, dim)

        env_max = os.getenv("REMOTE_DENSE_MAX_CHARS", "").strip()
        if env_max.isdigit() and int(env_max) >= 256:
            passage_max_len = min(self.MAX_TEXT_LENGTH, int(env_max))
        elif worker_model in self.ALLOWED_QWEN3_EMBEDDING_MODELS and any(
            sz in worker_model.lower() for sz in ("-8b", "-4b")
        ):
            passage_max_len = self.QWEN3_LARGE_PASSAGE_MAX_LENGTH
        else:
            passage_max_len = self.MAX_TEXT_LENGTH

        candidates = [(index, text[:passage_max_len]) for index, text in enumerate(raw_texts) if text]
        unique_texts = list(dict.fromkeys(text for _, text in candidates))
        eff_batch = max(1, int(batch_size or self.BATCH_SIZE))

        # Single-flight cache lookup without holding `self._lock` during remote HTTP calls.
        vectors: dict[str, np.ndarray] = {}
        wait_events: list[tuple[str, threading.Event]] = []
        owned_keys: list[tuple[tuple[str, str, str, int], str]] = []
        to_fetch: list[str] = []

        with self._lock:
            if self._identity != identity:
                self._cache.clear()
                self._identity = identity
            for text in unique_texts:
                cached = self._cache.get(text)
                if cached is not None and cached.shape == (dim,):
                    vectors[text] = cached
                    self._cache.move_to_end(text)
                    continue
                ik = (identity, text)
                existing_ev = self._inflight.get(ik)
                if existing_ev is not None:
                    wait_events.append((text, existing_ev))
                else:
                    ev = threading.Event()
                    self._inflight[ik] = ev
                    owned_keys.append(ik)
                    to_fetch.append(text)

        # Fetch our owned missing texts strictly OUTSIDE `self._lock` and ALWAYS release events in `finally`.
        try:
            if to_fetch:
                fetched = self._fetch_batches_outside_lock(
                    client=client,
                    url=url,
                    model=model,
                    worker_model=worker_model,
                    revision=revision,
                    dim=dim,
                    texts_to_fetch=to_fetch,
                    deadline=deadline,
                    batch_size=eff_batch,
                )
                vectors.update(fetched)
                with self._lock:
                    if self._identity == identity:
                        for text, vec in fetched.items():
                            self._cache[text] = vec
                            self._cache.move_to_end(text)
                        while len(self._cache) > self.CACHE_SIZE:
                            self._cache.popitem(last=False)
        finally:
            if owned_keys:
                with self._lock:
                    for ik in owned_keys:
                        ev = self._inflight.pop(ik, None)
                        if ev is not None:
                            ev.set()

        # Wait on texts currently being embedded by sibling DAG branches (with timeout & cancellation safety).
        fallback_refetch: list[str] = []
        for text, ev in wait_events:
            while not ev.is_set():
                raise_if_task_cancelled("remote_dense_wait_inflight")
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise DenseRetrievalError("embedding_timeout")
                ev.wait(timeout=min(0.2, remaining))
            with self._lock:
                cached = self._cache.get(text) if self._identity == identity else None
                if cached is not None and cached.shape == (dim,):
                    vectors[text] = cached
                    self._cache.move_to_end(text)
                else:
                    fallback_refetch.append(text)

        # If a sibling thread failed or was cancelled, fetch any remaining texts cleanly ourselves.
        if fallback_refetch:
            fetched_extra = self._fetch_batches_outside_lock(
                client=client,
                url=url,
                model=model,
                worker_model=worker_model,
                revision=revision,
                dim=dim,
                texts_to_fetch=fallback_refetch,
                deadline=deadline,
                batch_size=eff_batch,
            )
            vectors.update(fetched_extra)
            with self._lock:
                if self._identity == identity:
                    for text, vec in fetched_extra.items():
                        self._cache[text] = vec
                        self._cache.move_to_end(text)
                    while len(self._cache) > self.CACHE_SIZE:
                        self._cache.popitem(last=False)

        matrix = np.stack([vectors[text] for _, text in candidates])
        scores = matrix @ query_vectors[0]
        if time.monotonic() >= deadline:
            raise DenseRetrievalError("embedding_timeout")
        order = np.argsort(-scores, kind="stable")[:top_k]
        return [passages[candidates[index][0]] for index in order], revision
