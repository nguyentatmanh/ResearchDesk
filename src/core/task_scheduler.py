"""Bounded asynchronous execution of a validated research DAG."""

import asyncio
import contextvars
import json
import math
import os
import socket
import tempfile
import time
from collections.abc import Awaitable, Callable, Iterable, Mapping
from contextlib import asynccontextmanager
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from threading import Event, Lock
from types import MappingProxyType
from typing import Any, Protocol, runtime_checkable

from core.motion_events import utc_iso_now
from core.research_tasks import DependencyStatus, ResearchPlan, ResearchTask, TaskStatus


MAX_PER_RUN_CONCURRENT_TASKS = 3
MAX_PROCESS_CONCURRENT_TASKS = 8


class ParallelPolicy(str, Enum):
    """Tri-state controlled concurrency policy for multi-agent parallel dispatch."""

    AUTO = "AUTO"
    ENABLED = "ENABLED"
    DISABLED = "DISABLED"


def resolve_parallel_policy(
    parallel_retrieval: bool | None = None,
    parallel_policy: ParallelPolicy | str | None = None,
) -> ParallelPolicy:
    """
    Resolves tri-state parallel policy while preserving strict backwards compatibility
    with legacy boolean `parallel_retrieval=False` / `True` callers:
      - `parallel_retrieval=False` -> `DISABLED`
      - `parallel_retrieval=True`  -> `ENABLED`
      - `parallel_retrieval=None`  -> `parallel_policy` (default `AUTO`)
    """
    if parallel_retrieval is False:
        return ParallelPolicy.DISABLED
    if parallel_retrieval is True:
        return ParallelPolicy.ENABLED
    if isinstance(parallel_policy, ParallelPolicy):
        return parallel_policy
    if isinstance(parallel_policy, str) and parallel_policy.strip():
        raw = parallel_policy.strip().upper()
        if raw in {p.value for p in ParallelPolicy}:
            return ParallelPolicy(raw)
    return ParallelPolicy.AUTO


def should_enable_parallel_dispatch(
    policy: ParallelPolicy | str,
    *,
    independent_task_count: int,
    budget_remaining: int = 4,
    budget_exhausted: bool = False,
) -> bool:
    """Determines whether parallel batch execution should trigger under the resolved policy and budget."""
    resolved = policy if isinstance(policy, ParallelPolicy) else resolve_parallel_policy(None, policy)
    if resolved == ParallelPolicy.DISABLED:
        return False
    if budget_exhausted or independent_task_count < 2:
        return False
    if resolved == ParallelPolicy.ENABLED:
        return True
    # AUTO: activate ONLY when >=2 independent tasks exist and sufficient budget remains
    return int(budget_remaining) >= 2


@runtime_checkable
class ConcurrencyLimiter(Protocol):
    """Pluggable concurrency limiter interface (single-process default; swappable for multi-worker Redis/etc.)."""

    @property
    def max_slots(self) -> int: ...

    @property
    def active_count(self) -> int: ...

    def slot(self) -> Any: ...


class ProcessConcurrencyLimiter:
    """
    Event-loop-agnostic process-wide concurrency limiter enforcing `MAX_PROCESS_CONCURRENT_TASKS`
    across concurrent runs with guaranteed `try/finally` release on timeout, cancellation, or error.
    """

    def __init__(self, max_slots: int = MAX_PROCESS_CONCURRENT_TASKS):
        if type(max_slots) is not int or max_slots < 1:
            raise ValueError("max_slots must be a positive integer.")
        self._max_slots = max_slots
        self._lock = Lock()
        self._active = 0
        self._peak_active = 0

    @property
    def max_slots(self) -> int:
        return self._max_slots

    @property
    def active_count(self) -> int:
        with self._lock:
            return self._active

    @property
    def peak_active_count(self) -> int:
        with self._lock:
            return self._peak_active

    def reset_peak(self) -> None:
        with self._lock:
            self._peak_active = self._active

    def _try_acquire(self) -> bool:
        with self._lock:
            if self._active < self._max_slots:
                self._active += 1
                if self._active > self._peak_active:
                    self._peak_active = self._active
                return True
            return False

    def _release(self) -> None:
        with self._lock:
            if self._active > 0:
                self._active -= 1

    @asynccontextmanager
    async def slot(self):
        acquired = False
        try:
            while not self._try_acquire():
                await asyncio.sleep(0.005)
            acquired = True
            yield
        finally:
            if acquired:
                self._release()


GLOBAL_PROCESS_CONCURRENCY_LIMITER = ProcessConcurrencyLimiter(MAX_PROCESS_CONCURRENT_TASKS)


def _pid_is_alive(pid: int) -> bool:
    """Best-effort check whether an OS process ID is still alive (POSIX & Windows)."""
    if pid <= 0:
        return False
    if pid == os.getpid():
        return True
    if os.name == "nt":
        try:
            import ctypes

            SYNCHRONIZE = 0x00100000
            PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
            STILL_ACTIVE = 259
            handle = ctypes.windll.kernel32.OpenProcess(
                SYNCHRONIZE | PROCESS_QUERY_LIMITED_INFORMATION, False, int(pid)
            )
            if not handle:
                return False
            try:
                exit_code = ctypes.c_ulong(0)
                if ctypes.windll.kernel32.GetExitCodeProcess(handle, ctypes.byref(exit_code)):
                    return exit_code.value == STILL_ACTIVE
                return True
            finally:
                ctypes.windll.kernel32.CloseHandle(handle)
        except Exception:
            return True
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False


class FileLockConcurrencyLimiter:
    """
    Cross-process, multi-worker concurrency limiter implementing `ConcurrencyLimiter` via atomic
    exclusive lockfiles (`os.O_CREAT | os.O_EXCL`). Works across multiple Uvicorn/Gunicorn workers
    on both Windows NTFS and Linux POSIX without requiring external Redis infrastructure, with
    guaranteed `try/finally` slot cleanup and stale-PID/stale-age lock recovery.
    """

    def __init__(
        self,
        max_slots: int = MAX_PROCESS_CONCURRENT_TASKS,
        lock_dir: str | Path | None = None,
        *,
        stale_seconds: float = 300.0,
        poll_interval: float = 0.008,
    ):
        if type(max_slots) is not int or max_slots < 1:
            raise ValueError("max_slots must be a positive integer.")
        self._max_slots = max_slots
        base_dir = Path(lock_dir) if lock_dir is not None else (Path(tempfile.gettempdir()) / "marag_concurrency_slots")
        self._lock_dir = base_dir
        self._lock_dir.mkdir(parents=True, exist_ok=True)
        self._stale_seconds = max(1.0, float(stale_seconds))
        self._poll_interval = max(0.002, float(poll_interval))
        self._local_lock = Lock()
        self._peak_active = 0

    @property
    def max_slots(self) -> int:
        return self._max_slots

    @property
    def lock_dir(self) -> Path:
        return self._lock_dir

    @property
    def active_count(self) -> int:
        count = 0
        for idx in range(self._max_slots):
            slot_path = self._lock_dir / f"slot_{idx}.lock"
            if slot_path.exists() and not self._is_stale_lock(slot_path):
                count += 1
        return count

    @property
    def peak_active_count(self) -> int:
        with self._local_lock:
            return self._peak_active

    def reset_peak(self) -> None:
        with self._local_lock:
            self._peak_active = self.active_count

    def _is_stale_lock(self, slot_path: Path) -> bool:
        try:
            stat = slot_path.stat()
        except FileNotFoundError:
            return False
        except OSError:
            return False
        age = time.time() - stat.st_mtime
        if age > self._stale_seconds:
            return True
        # Give freshly created files a brief grace period before reading JSON metadata
        if age < 0.05:
            return False
        try:
            raw = slot_path.read_text(encoding="utf-8").strip()
            if not raw:
                return age > 2.0
            meta = json.loads(raw)
            pid = int(meta.get("pid") or 0)
            if pid > 0 and not _pid_is_alive(pid):
                return True
        except Exception:
            return age > self._stale_seconds
        return False

    def _try_acquire(self) -> Path | None:
        self._lock_dir.mkdir(parents=True, exist_ok=True)
        flags = os.O_CREAT | os.O_EXCL | os.O_WRONLY
        for idx in range(self._max_slots):
            slot_path = self._lock_dir / f"slot_{idx}.lock"
            for _attempt in range(2):
                try:
                    fd = os.open(str(slot_path), flags)
                    try:
                        payload = json.dumps({"pid": os.getpid(), "slot": idx, "created_at": round(time.time(), 4)})
                        os.write(fd, payload.encode("utf-8"))
                    finally:
                        os.close(fd)
                    cur = self.active_count
                    with self._local_lock:
                        if cur > self._peak_active:
                            self._peak_active = cur
                    return slot_path
                except FileExistsError:
                    if _attempt == 0 and self._is_stale_lock(slot_path):
                        try:
                            slot_path.unlink(missing_ok=True)
                        except OSError:
                            break
                        continue
                    break
                except OSError:
                    break
        return None

    def _release(self, slot_path: Path) -> None:
        try:
            slot_path.unlink(missing_ok=True)
        except OSError:
            pass

    @asynccontextmanager
    async def slot(self):
        acquired_path: Path | None = None
        try:
            while True:
                acquired_path = self._try_acquire()
                if acquired_path is not None:
                    break
                await asyncio.sleep(self._poll_interval)
            yield
        finally:
            if acquired_path is not None:
                self._release(acquired_path)


_FILE_LIMITER_CACHE: dict[tuple[str, int], FileLockConcurrencyLimiter] = {}
_FILE_LIMITER_CACHE_LOCK = Lock()


def get_default_concurrency_limiter() -> ConcurrencyLimiter:
    """
    Returns the active global concurrency limiter:
      - If `CONCURRENCY_LOCK_DIR` is set in the environment (multi-worker Uvicorn/Gunicorn),
        returns a cached `FileLockConcurrencyLimiter` coordinating across worker processes.
      - Otherwise returns the zero-overhead in-process `GLOBAL_PROCESS_CONCURRENCY_LIMITER`.
    """
    lock_dir = os.environ.get("CONCURRENCY_LOCK_DIR", "").strip()
    if lock_dir:
        key = (os.path.abspath(lock_dir), MAX_PROCESS_CONCURRENT_TASKS)
        with _FILE_LIMITER_CACHE_LOCK:
            limiter = _FILE_LIMITER_CACHE.get(key)
            if limiter is None:
                limiter = FileLockConcurrencyLimiter(
                    max_slots=MAX_PROCESS_CONCURRENT_TASKS,
                    lock_dir=key[0],
                )
                _FILE_LIMITER_CACHE[key] = limiter
            return limiter
    return GLOBAL_PROCESS_CONCURRENCY_LIMITER


def _extract_httpcore_limits(pool: Any) -> Any:
    """Extract `httpx.Limits` from an httpcore pool if present."""
    if pool is None:
        return None
    try:
        import httpx

        max_conn = getattr(pool, "_max_connections", None)
        max_ka = getattr(pool, "_max_keepalive_connections", None)
        ka_exp = getattr(pool, "_keepalive_expiry", None)
        if max_conn is not None or max_ka is not None or ka_exp is not None:
            return httpx.Limits(
                max_connections=max_conn,
                max_keepalive_connections=max_ka,
                keepalive_expiry=ka_exp,
            )
    except Exception:
        return None
    return None


def _clone_standard_http_transport(transport: Any) -> Any:
    """
    Create a brand-new, independent `httpx.HTTPTransport` mirroring `transport`'s TLS (`SSLContext`),
    proxy, limits, retries, and HTTP version settings so closing one attempt's client NEVER closes
    another attempt's or the base client's transport.
    Returns `None` if `transport` is a non-standard custom `BaseTransport` that cannot be safely cloned.
    """
    if transport is None:
        return None
    import httpx

    if type(transport) is not httpx.HTTPTransport:
        return None
    pool = getattr(transport, "_pool", None)
    if pool is None:
        return httpx.HTTPTransport()

    kwargs: dict[str, Any] = {}
    ssl_ctx = getattr(pool, "_ssl_context", None)
    if ssl_ctx is not None:
        kwargs["verify"] = ssl_ctx
    limits = _extract_httpcore_limits(pool)
    if limits is not None:
        kwargs["limits"] = limits
    retries = getattr(pool, "_retries", 0)
    if isinstance(retries, int) and retries > 0:
        kwargs["retries"] = retries
    if hasattr(pool, "_http1"):
        kwargs["http1"] = bool(pool._http1)
    if hasattr(pool, "_http2"):
        kwargs["http2"] = bool(pool._http2)
    local_addr = getattr(pool, "_local_address", None)
    if local_addr is not None:
        kwargs["local_address"] = local_addr
    uds = getattr(pool, "_uds", None)
    if uds is not None:
        kwargs["uds"] = uds
    sock_opts = getattr(pool, "_socket_options", None)
    if sock_opts is not None:
        kwargs["socket_options"] = sock_opts

    proxy_url = getattr(pool, "_proxy_url", None)
    if proxy_url is not None:
        scheme = proxy_url.scheme.decode("ascii") if isinstance(proxy_url.scheme, bytes) else str(proxy_url.scheme)
        host = proxy_url.host.decode("ascii") if isinstance(proxy_url.host, bytes) else str(proxy_url.host)
        target = proxy_url.target.decode("ascii") if isinstance(proxy_url.target, bytes) else str(proxy_url.target)
        port_part = f":{proxy_url.port}" if getattr(proxy_url, "port", None) is not None else ""
        url_str = f"{scheme}://{host}{port_part}{target}"
        proxy_headers: dict[str, str] = {}
        for hk, hv in getattr(pool, "_proxy_headers", ()) or ():
            k_str = hk.decode("latin-1") if isinstance(hk, bytes) else str(hk)
            v_str = hv.decode("latin-1") if isinstance(hv, bytes) else str(hv)
            proxy_headers[k_str] = v_str
        proxy_ssl = getattr(pool, "_proxy_ssl_context", None)
        kwargs["proxy"] = httpx.Proxy(
            url=url_str,
            headers=proxy_headers or None,
            ssl_context=proxy_ssl,
        )

    return httpx.HTTPTransport(**kwargs)


def _mounts_are_clone_safe(mounts: Mapping[Any, Any] | None) -> bool:
    if not mounts:
        return True
    try:
        import httpx

        return all(v is None or type(v) is httpx.HTTPTransport for v in mounts.values())
    except Exception:
        return False


def _can_clone_client_for_attempt(
    client: Any,
    method_name: str,
    client_config: "HttpClientConfig | None" = None,
) -> bool:
    """
    Return True only when a per-attempt `httpx.Client` can be constructed with 100% isolated
    transports (no shared custom `BaseTransport` / `MockTransport` instances that `close()`
    would tear down for sibling attempts or the base client).
    """
    try:
        import httpx

        if not isinstance(client, httpx.Client):
            return False
        if method_name in getattr(client, "__dict__", {}):
            return False
        if type(getattr(client, "_transport", None)) is not httpx.HTTPTransport:
            return False

        cfg = client_config if isinstance(client_config, HttpClientConfig) else getattr(client, "_http_client_config", None)
        if isinstance(cfg, HttpClientConfig):
            if cfg.mounts_factory is not None:
                return True
            if cfg.mounts is not None:
                return _mounts_are_clone_safe(cfg.mounts)

        raw_mounts = getattr(client, "_mounts", None)
        if isinstance(raw_mounts, Mapping) and raw_mounts:
            return _mounts_are_clone_safe(raw_mounts)
        return True
    except Exception:
        return False


@dataclass(frozen=True)
class HttpClientConfig:
    """
    Canonical HTTP client configuration shared between `UnifiedLLMClient` and per-attempt
    pooled `httpx.Client` instances created inside `_AttemptControl.get_or_create_http_client()`.

    Use `mounts_factory` (preferred for custom transports) so every client/attempt receives fresh,
    independent transport instances. Standard `httpx.HTTPTransport` values in `mounts` are cloned
    into fresh instances per client; live non-standard `BaseTransport` instances are never shared
    across attempts.
    """

    timeout: Any = 120.0
    headers: Mapping[str, str] | None = None
    follow_redirects: bool = False
    auth: Any = None
    base_url: str | None = None
    event_hooks: Mapping[str, list[Callable[..., Any]]] | None = None
    cookies: Any = None
    params: Any = None
    trust_env: bool = True
    verify: Any = True
    cert: Any = None
    proxy: Any = None
    limits: Any = None
    mounts: Mapping[str, Any] | None = None
    mounts_factory: Callable[[], Mapping[str, Any]] | None = None

    def to_client_kwargs(self, *, for_attempt: bool = False) -> dict[str, Any]:
        kwargs: dict[str, Any] = {
            "timeout": self.timeout,
            "follow_redirects": bool(self.follow_redirects),
            "trust_env": bool(self.trust_env),
            "verify": self.verify,
        }
        if self.headers is not None:
            kwargs["headers"] = dict(self.headers)
        if self.auth is not None:
            kwargs["auth"] = self.auth
        if self.base_url:
            kwargs["base_url"] = str(self.base_url)
        if isinstance(self.event_hooks, Mapping) and any(self.event_hooks.values()):
            kwargs["event_hooks"] = {k: list(v) for k, v in self.event_hooks.items()}
        if self.cookies is not None:
            kwargs["cookies"] = dict(self.cookies) if isinstance(self.cookies, Mapping) else self.cookies
        if self.params is not None:
            kwargs["params"] = dict(self.params) if isinstance(self.params, Mapping) else self.params
        if self.cert is not None:
            kwargs["cert"] = self.cert
        if self.proxy is not None:
            kwargs["proxy"] = self.proxy
        if self.limits is not None:
            kwargs["limits"] = self.limits
        if self.mounts_factory is not None:
            built_mounts = dict(self.mounts_factory())
            if built_mounts:
                kwargs["mounts"] = built_mounts
        elif isinstance(self.mounts, Mapping) and self.mounts:
            resolved_mounts: dict[str, Any] = {}
            for pattern, tr in self.mounts.items():
                if tr is None:
                    resolved_mounts[str(pattern)] = None
                else:
                    cloned = _clone_standard_http_transport(tr)
                    if cloned is not None:
                        resolved_mounts[str(pattern)] = cloned
                    elif for_attempt:
                        raise TypeError(
                            f"Mount {pattern!r} uses a custom transport ({type(tr).__name__}) without "
                            "a `mounts_factory`; refusing to share a live transport instance across attempts."
                        )
                    else:
                        resolved_mounts[str(pattern)] = tr
            kwargs["mounts"] = resolved_mounts
        return kwargs

    @classmethod
    def from_client(cls, base_client: Any) -> "HttpClientConfig":
        """
        Build an `HttpClientConfig` from an attached config or by inspecting an existing `httpx.Client`
        (preserving `headers`, `cookies`, `params`, `timeout`, `follow_redirects`, `auth`, `base_url`,
        `event_hooks`, `trust_env`, `limits`, TLS `verify`/`cert` via `SSLContext`, `proxy`, and
        freshly cloned `HTTPTransport` mounts).
        """
        attached = getattr(base_client, "_http_client_config", None)
        if isinstance(attached, cls):
            return attached
        headers = dict(base_client.headers) if getattr(base_client, "headers", None) else None
        raw_base_url = getattr(base_client, "base_url", None)
        base_url = str(raw_base_url) if raw_base_url and str(raw_base_url) else None
        raw_hooks = getattr(base_client, "event_hooks", None)
        event_hooks = (
            {k: list(v) for k, v in raw_hooks.items()}
            if isinstance(raw_hooks, Mapping) and any(raw_hooks.values())
            else None
        )
        raw_cookies = getattr(base_client, "cookies", None)
        cookies = dict(raw_cookies) if raw_cookies else None
        raw_params = getattr(base_client, "params", None)
        params = dict(raw_params) if raw_params else None
        trust_env = bool(getattr(base_client, "_trust_env", True))

        transport = getattr(base_client, "_transport", None)
        pool = getattr(transport, "_pool", None)
        limits = _extract_httpcore_limits(pool)
        ssl_ctx = getattr(pool, "_ssl_context", None)
        verify: Any = ssl_ctx if ssl_ctx is not None else True

        mounts_factory: Callable[[], Mapping[str, Any]] | None = None
        raw_mounts = getattr(base_client, "_mounts", None)
        if isinstance(raw_mounts, Mapping) and raw_mounts:
            if _mounts_are_clone_safe(raw_mounts):
                mount_specs = [
                    (getattr(pat, "pattern", str(pat)), tr)
                    for pat, tr in raw_mounts.items()
                ]

                def _clone_mounts_factory() -> dict[str, Any]:
                    return {
                        pat_str: (_clone_standard_http_transport(tr) if tr is not None else None)
                        for pat_str, tr in mount_specs
                    }

                mounts_factory = _clone_mounts_factory

        return cls(
            timeout=getattr(base_client, "timeout", 120.0),
            headers=headers,
            follow_redirects=bool(getattr(base_client, "follow_redirects", False)),
            auth=getattr(base_client, "auth", None),
            base_url=base_url,
            event_hooks=event_hooks,
            cookies=cookies,
            params=params,
            trust_env=trust_env,
            verify=verify,
            limits=limits,
            mounts_factory=mounts_factory,
        )


def build_http_client(config: HttpClientConfig, *, for_attempt: bool = False) -> Any:
    """Create an `httpx.Client` from `HttpClientConfig` and attach the canonical config for per-attempt cloning."""
    import httpx

    client = httpx.Client(**config.to_client_kwargs(for_attempt=for_attempt))
    client._http_client_config = config  # type: ignore[attr-defined]
    return client


class _AttemptControl:
    """Thread-safe cancellation signal, monotonic deadline, cancel hooks, and worker-thread trackers."""

    def __init__(
        self,
        *,
        deadline_monotonic: float | None = None,
        parent: "_AttemptControl | None" = None,
    ) -> None:
        self.cancel_event = Event()
        self.deadline_monotonic = deadline_monotonic
        self._lock = Lock()
        self._hooks: dict[int, Callable[[], None]] = {}
        self._next_hook_id = 0
        self._worker_done_events: list[Event] = []
        self._pooled_clients: dict[int, Any] = {}
        self._closed = False
        self._parent_unregister: Callable[[], None] | None = None

        if parent is not None:
            if parent.deadline_monotonic is not None:
                if self.deadline_monotonic is None or parent.deadline_monotonic < self.deadline_monotonic:
                    self.deadline_monotonic = parent.deadline_monotonic
            if parent.cancel_event.is_set():
                self.cancel_event.set()
            else:
                self._parent_unregister = parent.register_hook(self.cancel)

    def cancel(self) -> None:
        with self._lock:
            self.cancel_event.set()
            hooks = list(self._hooks.values())
            self._hooks.clear()
            clients = list(self._pooled_clients.values())
            self._pooled_clients.clear()
        for client in clients:
            _abort_httpx_client_sockets(client)
        for callback in hooks:
            try:
                callback()
            except Exception:
                pass

    def close(self) -> None:
        """Close all per-attempt pooled HTTP clients cleanly when the attempt finishes."""
        with self._lock:
            self._closed = True
            clients = list(self._pooled_clients.values())
            self._pooled_clients.clear()
        for client in clients:
            try:
                client.close()
            except Exception:
                pass

    def get_or_create_http_client(
        self,
        base_client: Any,
        *,
        config: HttpClientConfig | None = None,
    ) -> Any:
        """
        Return a per-attempt pooled `httpx.Client` created from the canonical `HttpClientConfig`
        so repeated HTTP calls within the same task attempt reuse TCP/TLS keep-alive connections
        while remaining cleanly cancellable without closing any shared singleton client.
        """
        key = id(base_client)
        with self._lock:
            if self.cancel_event.is_set() or self._closed:
                raise TaskCancelledError("Scheduled task cooperatively cancelled before HTTP client dispatch.")
            existing = self._pooled_clients.get(key)
            if existing is not None and not getattr(existing, "is_closed", False):
                return existing
            resolved_cfg = config if isinstance(config, HttpClientConfig) else HttpClientConfig.from_client(base_client)
            pooled = build_http_client(resolved_cfg, for_attempt=True)
            self._pooled_clients[key] = pooled
            return pooled

    def detach_parent(self) -> None:
        unreg = self._parent_unregister
        self._parent_unregister = None
        if unreg is not None:
            try:
                unreg()
            except Exception:
                pass

    def register_hook(self, callback: Callable[[], None]) -> Callable[[], None]:
        fire_now = False
        hook_id = -1
        with self._lock:
            if self.cancel_event.is_set():
                fire_now = True
            else:
                self._next_hook_id += 1
                hook_id = self._next_hook_id
                self._hooks[hook_id] = callback
        if fire_now:
            try:
                callback()
            except Exception:
                pass
            return lambda: None

        def _unregister() -> None:
            with self._lock:
                self._hooks.pop(hook_id, None)

        return _unregister

    def track_worker(self) -> Event:
        done = Event()
        with self._lock:
            self._worker_done_events.append(done)
        return done

    def has_active_workers(self) -> bool:
        with self._lock:
            return any(not ev.is_set() for ev in self._worker_done_events)

    def wait_for_workers(self, timeout_seconds: float) -> bool:
        with self._lock:
            events = list(self._worker_done_events)
        if not events:
            return True
        end_at = time.monotonic() + max(0.0, float(timeout_seconds))
        for ev in events:
            rem = end_at - time.monotonic()
            if rem <= 0:
                return all(e.is_set() for e in events)
            if not ev.wait(timeout=rem):
                return False
        return True


_CURRENT_CANCEL_EVENT: contextvars.ContextVar[Event | None] = contextvars.ContextVar(
    "task_scheduler_cancel_event",
    default=None,
)
_CURRENT_ATTEMPT_CONTROL: contextvars.ContextVar[_AttemptControl | None] = contextvars.ContextVar(
    "task_scheduler_attempt_control",
    default=None,
)


def get_current_cancel_event() -> Event | None:
    """Return the cooperative cancellation `threading.Event` for the active scheduled attempt, if any."""
    control = _CURRENT_ATTEMPT_CONTROL.get()
    if control is not None:
        return control.cancel_event
    return _CURRENT_CANCEL_EVENT.get()


def get_current_task_deadline() -> float | None:
    """Return the monotonic deadline timestamp for the active scheduled attempt (bounded by run timeout), if any."""
    control = _CURRENT_ATTEMPT_CONTROL.get()
    return control.deadline_monotonic if control is not None else None


def get_remaining_task_timeout() -> float | None:
    """Return remaining seconds before the active scheduled task deadline, or None if unscheduled."""
    deadline = get_current_task_deadline()
    if deadline is None:
        return None
    return deadline - time.monotonic()


def register_cancel_hook(callback: Callable[[], None]) -> Callable[[], None]:
    """
    Register a thread-safe callback fired immediately if/when the active scheduled attempt is cancelled.
    Returns an idempotent unregister callable.
    """
    control = _CURRENT_ATTEMPT_CONTROL.get()
    if control is None:
        ev = _CURRENT_CANCEL_EVENT.get()
        if ev is not None and ev.is_set():
            try:
                callback()
            except Exception:
                pass
        return lambda: None
    return control.register_hook(callback)


class TaskCancelledError(RuntimeError):
    """Cooperative cancellation triggered inside a scheduled worker thread."""


def is_task_cancelled() -> bool:
    """Return True when the active scheduled attempt has timed out or been cancelled."""
    ev = get_current_cancel_event()
    return bool(ev is not None and ev.is_set())


def raise_if_task_cancelled(stage: str = "") -> None:
    """Abort the active scheduled worker promptly when its cooperative cancel event is set."""
    if is_task_cancelled():
        suffix = f" at stage '{stage}'" if stage else ""
        raise TaskCancelledError(f"Scheduled task cooperatively cancelled{suffix}.")


def effective_http_timeout(default_timeout: float, *, min_timeout: float = 0.01) -> float:
    """
    Clamp an outbound HTTP timeout to the remaining `TaskScheduler` deadline so blocking requests
    never outlive the active attempt or schedule timeout.
    """
    raise_if_task_cancelled("http_timeout_check")
    base = max(float(min_timeout), float(default_timeout))
    remaining = get_remaining_task_timeout()
    if remaining is None:
        return base
    if remaining <= 0:
        raise TaskCancelledError("Scheduled task deadline exhausted before HTTP request.")
    return max(float(min_timeout), min(base, remaining))


def _abort_httpx_client_sockets(client: Any) -> None:
    """Best-effort immediate socket shutdown + close for an in-flight scoped `httpx.Client` (main & mounted transports)."""
    try:
        transports = [getattr(client, "_transport", None)]
        mounts = getattr(client, "_mounts", None)
        if isinstance(mounts, Mapping):
            transports.extend(mounts.values())
        for tr in transports:
            pool = getattr(tr, "_pool", None)
            for conn in list(getattr(pool, "_connections", ()) or ()):
                for holder in (conn, getattr(conn, "_connection", None)):
                    ns = getattr(holder, "_network_stream", None)
                    sock = getattr(ns, "_sock", None)
                    if sock is not None:
                        try:
                            sock.shutdown(socket.SHUT_RDWR)
                        except OSError:
                            pass
    except Exception:
        pass
    try:
        client.close()
    except Exception:
        pass


def _raise_if_deadline_timeout(exc: BaseException, stage: str, *, deadline_clamped: bool = False) -> None:
    """
    Re-raise as `TaskCancelledError` if the active task was cooperatively cancelled OR if an
    HTTP timeout fired right at the clamped task deadline (eliminating the sub-millisecond race
    where OS socket `ReadTimeout` fires right before `asyncio.timeout` sets `cancel_event`).
    """
    raise_if_task_cancelled(stage)
    try:
        import httpx

        is_timeout_exc = isinstance(exc, (TimeoutError, httpx.TimeoutException))
    except Exception:
        is_timeout_exc = isinstance(exc, TimeoutError)
    if is_timeout_exc:
        rem = get_remaining_task_timeout()
        if rem is not None and (rem <= 0.005 or (deadline_clamped and rem <= 0.05)):
            raise TaskCancelledError(f"Scheduled task deadline exhausted at stage '{stage}'.") from exc


def make_cancellable_post(
    client: Any,
    *,
    client_config: HttpClientConfig | None = None,
) -> Callable[..., Any]:
    """
    Wrap `client.post` so requests running inside a `TaskScheduler` attempt:
      1. Clamp `timeout` to the remaining task/schedule deadline (`effective_http_timeout`).
      2. Reuse one per-attempt pooled `httpx.Client` created from `HttpClientConfig` (preserving
         TCP/TLS keep-alive pooling across multi-batch requests inside the same attempt) that is
         aborted & closed on cancellation without ever closing a shared singleton `client`.
      3. Preserve custom `httpx.MockTransport` and monkeypatched `client.post` callables.
    """
    def _post(url: str, **kwargs: Any) -> Any:
        control = _CURRENT_ATTEMPT_CONTROL.get()
        if control is None:
            return client.post(url, **kwargs)
        raise_if_task_cancelled("http_pre_request")
        req_kwargs = dict(kwargs)
        raw_timeout = req_kwargs.get("timeout")
        deadline_clamped = False
        if isinstance(raw_timeout, (int, float)):
            eff = effective_http_timeout(float(raw_timeout))
            deadline_clamped = eff < float(raw_timeout)
            req_kwargs["timeout"] = eff
        elif raw_timeout is None:
            rem = get_remaining_task_timeout()
            if rem is not None:
                if rem <= 0:
                    raise TaskCancelledError("Scheduled task deadline exhausted before HTTP request.")
                deadline_clamped = True
                req_kwargs["timeout"] = max(0.01, rem)

        use_attempt_pool = _can_clone_client_for_attempt(client, "post", client_config)

        if not use_attempt_pool:
            try:
                resp = client.post(url, **req_kwargs)
            except Exception as exc:
                _raise_if_deadline_timeout(exc, "http_post_error", deadline_clamped=deadline_clamped)
                raise
            raise_if_task_cancelled("http_post_response")
            return resp

        pooled = control.get_or_create_http_client(client, config=client_config)
        try:
            raise_if_task_cancelled("http_pre_send")
            resp = pooled.post(url, **req_kwargs)
        except Exception as exc:
            _raise_if_deadline_timeout(exc, "http_aborted_in_flight", deadline_clamped=deadline_clamped)
            raise
        raise_if_task_cancelled("http_post_response")
        return resp

    return _post


def cancellable_get(
    url: str,
    *,
    timeout: float = 5.0,
    headers: dict[str, str] | None = None,
    client: Any | None = None,
    **kwargs: Any,
) -> Any:
    """
    Execute an HTTP GET request that respects the active `TaskScheduler` deadline and cooperative
    cancellation control (`_AttemptControl`):
      - Outside a scheduled task, falls back cleanly to `client.get(...)` or `httpx.get(...)`.
      - Inside a scheduled attempt, clamps `timeout` via `effective_http_timeout()` and aborts
        the underlying TCP socket immediately on cancellation without touching any shared client.
      - Always re-raises `TaskCancelledError` when cancelled.
    """
    import httpx

    control = _CURRENT_ATTEMPT_CONTROL.get()
    req_kwargs: dict[str, Any] = dict(kwargs)
    merged_headers: dict[str, str] = dict(headers) if headers else {}
    if "ngrok" in str(url or "").lower():
        merged_headers.setdefault("ngrok-skip-browser-warning", "true")
        merged_headers.setdefault("Accept", "application/json")
    if merged_headers:
        req_kwargs["headers"] = merged_headers

    if control is None:
        if client is not None:
            return client.get(url, timeout=timeout, **req_kwargs)
        return httpx.get(url, timeout=timeout, **req_kwargs)

    raise_if_task_cancelled("http_get_pre_request")
    deadline_clamped = False
    if isinstance(timeout, (int, float)):
        req_timeout: Any = effective_http_timeout(float(timeout))
        deadline_clamped = float(req_timeout) < float(timeout)
    else:
        rem = get_remaining_task_timeout()
        if rem is not None:
            if rem <= 0:
                raise TaskCancelledError("Scheduled task deadline exhausted before HTTP GET request.")
            deadline_clamped = True
            req_timeout = max(0.01, rem)
        else:
            req_timeout = timeout

    if client is not None:
        use_attempt_pool = _can_clone_client_for_attempt(client, "get")
        if not use_attempt_pool:
            try:
                resp = client.get(url, timeout=req_timeout, **req_kwargs)
            except Exception as exc:
                _raise_if_deadline_timeout(exc, "http_get_error", deadline_clamped=deadline_clamped)
                raise
            raise_if_task_cancelled("http_get_response")
            return resp
        pooled = control.get_or_create_http_client(client)
        try:
            raise_if_task_cancelled("http_get_pre_send")
            resp = pooled.get(url, timeout=req_timeout, **req_kwargs)
        except Exception as exc:
            _raise_if_deadline_timeout(exc, "http_get_aborted_in_flight", deadline_clamped=deadline_clamped)
            raise
        raise_if_task_cancelled("http_get_response")
        return resp

    scoped = httpx.Client(timeout=req_timeout)
    unregister = control.register_hook(lambda: _abort_httpx_client_sockets(scoped))
    try:
        raise_if_task_cancelled("http_get_pre_send")
        resp = scoped.get(url, timeout=req_timeout, **req_kwargs)
    except Exception as exc:
        _raise_if_deadline_timeout(exc, "http_get_aborted_in_flight", deadline_clamped=deadline_clamped)
        raise
    finally:
        unregister()
        try:
            scoped.close()
        except Exception:
            pass
    raise_if_task_cancelled("http_get_response")
    return resp


async def run_in_thread_cancellable(func: Callable[..., Any], /, *args: Any, **kwargs: Any) -> Any:
    """
    Execute a synchronous callable inside a worker thread while propagating the active
    `TaskScheduler` cooperative cancellation control/deadline, tracking worker completion
    to prevent overlapping retries, and short-circuiting if already cancelled.
    """
    control = _CURRENT_ATTEMPT_CONTROL.get()
    cancel_event = control.cancel_event if control is not None else _CURRENT_CANCEL_EVENT.get()
    if cancel_event is not None and cancel_event.is_set():
        raise asyncio.CancelledError("Task cancelled before worker thread dispatch.")
    done_event = control.track_worker() if control is not None else None

    def _invoke() -> Any:
        try:
            if cancel_event is not None and cancel_event.is_set():
                raise asyncio.CancelledError("Task cancelled before worker execution.")
            return func(*args, **kwargs)
        finally:
            if done_event is not None:
                done_event.set()

    return await asyncio.to_thread(_invoke)


class TaskTimeoutError(TimeoutError):
    """One executor attempt exceeded its time limit."""


class ScheduleTimeoutError(TimeoutError):
    """The schedule exhausted its overall time limit."""


def _seconds(value: float, name: str, *, allow_zero: bool = False) -> float:
    try:
        seconds = float(value) if type(value) in {int, float} else math.nan
    except OverflowError:
        seconds = math.inf
    if not math.isfinite(seconds) or seconds < 0 or (seconds == 0 and not allow_zero):
        raise ValueError(f"{name} must be a finite {'nonnegative' if allow_zero else 'positive'} number.")
    return seconds


@dataclass(frozen=True)
class TaskPolicy:
    """Limit each attempt and retry only configured exceptions after it has finished."""

    timeout_seconds: float | None = None
    max_retries: int = 0
    retry_delay_seconds: float = 0
    retry_on: tuple[type[Exception], ...] = (TimeoutError,)

    def __post_init__(self):
        if type(self.max_retries) is not int or self.max_retries < 0:
            raise ValueError("max_retries must be a nonnegative integer.")
        if self.timeout_seconds is not None:
            timeout = _seconds(self.timeout_seconds, "timeout_seconds")
            object.__setattr__(self, "timeout_seconds", timeout)
        delay = _seconds(self.retry_delay_seconds, "retry_delay_seconds", allow_zero=True)
        object.__setattr__(self, "retry_delay_seconds", delay)
        if not isinstance(self.retry_on, Iterable):
            raise ValueError("retry_on must contain Exception classes.")
        retry_on = tuple(self.retry_on)
        if any(not isinstance(error, type) or not issubclass(error, Exception) for error in retry_on):
            raise ValueError("retry_on must contain Exception classes.")
        object.__setattr__(self, "retry_on", retry_on)


@dataclass(frozen=True)
class TaskOutcome:
    status: TaskStatus
    output: Any = None
    error: Exception | None = None
    blocked_by: tuple[str, ...] = ()
    attempts: int = 0


TaskExecutor = Callable[[ResearchTask, Mapping[str, TaskOutcome]], Awaitable[Any]]
TaskLifecycleCallback = Callable[[dict[str, Any]], None]


def _emit_lifecycle(callback: TaskLifecycleCallback | None, payload: dict[str, Any]) -> None:
    if callback is None:
        return
    try:
        callback(payload)
    except Exception:
        pass


async def _execute(
    executor: TaskExecutor, task: ResearchTask, dependencies: Mapping[str, TaskOutcome],
    policy: TaskPolicy, attempt_counts: dict[str, int],
    *,
    run_deadline_monotonic: float | None = None,
    schedule_control: _AttemptControl | None = None,
    on_lifecycle_event: TaskLifecycleCallback | None = None,
) -> TaskOutcome:
    execution = asyncio.current_task()
    clock = asyncio.get_running_loop().time
    attempt = 0
    while True:
        attempt += 1
        attempt_counts[task.id] = attempt
        deadline = asyncio.timeout(policy.timeout_seconds)
        now_mono = time.monotonic()
        attempt_start_epoch = time.time()
        started_iso = utc_iso_now(attempt_start_epoch)
        attempt_dl = (now_mono + policy.timeout_seconds) if policy.timeout_seconds is not None else None
        if attempt_dl is not None and run_deadline_monotonic is not None:
            effective_dl: float | None = min(attempt_dl, run_deadline_monotonic)
        else:
            effective_dl = attempt_dl if attempt_dl is not None else run_deadline_monotonic

        _emit_lifecycle(
            on_lifecycle_event,
            {
                "task_id": task.id,
                "event_type": "task_started" if attempt == 1 else "task_retried",
                "status": "running" if attempt == 1 else "retrying",
                "attempt": attempt,
                "started_at": started_iso,
                "finished_at": None,
                "duration_ms": None,
            },
        )

        control = _AttemptControl(deadline_monotonic=effective_dl, parent=schedule_control)
        control_token = _CURRENT_ATTEMPT_CONTROL.set(control)
        cancel_token = _CURRENT_CANCEL_EVENT.set(control.cancel_event)
        error = None
        output = None
        try:
            try:
                async with deadline:
                    output = await executor(task, dependencies)
            except Exception as exc:
                control.cancel()
                error = exc
            except BaseException:
                control.cancel()
                raise
            finally:
                expires_at = deadline.when()
                if deadline.expired() or (expires_at is not None and clock() >= expires_at):
                    control.cancel()
        finally:
            control.close()
            control.detach_parent()
            _CURRENT_CANCEL_EVENT.reset(cancel_token)
            _CURRENT_ATTEMPT_CONTROL.reset(control_token)
        if execution is not None and execution.cancelling():
            raise asyncio.CancelledError
        finished_epoch = time.time()
        finished_iso = utc_iso_now(finished_epoch)
        duration_ms = max(0, int(round((time.monotonic() - now_mono) * 1000)))
        expires_at = deadline.when()
        timed_out = deadline.expired() or (expires_at is not None and clock() >= expires_at)
        if timed_out:
            error = TaskTimeoutError(f"Task {task.id!r} attempt {attempt} timed out.")
        if error is None:
            _emit_lifecycle(
                on_lifecycle_event,
                {
                    "task_id": task.id,
                    "event_type": "task_completed",
                    "status": "completed",
                    "attempt": attempt,
                    "started_at": started_iso,
                    "finished_at": finished_iso,
                    "duration_ms": duration_ms,
                    "output": output,
                },
            )
            return TaskOutcome(TaskStatus.COMPLETED, output=output, attempts=attempt)
        will_retry = attempt <= policy.max_retries and isinstance(error, policy.retry_on)
        if not will_retry:
            _emit_lifecycle(
                on_lifecycle_event,
                {
                    "task_id": task.id,
                    "event_type": "task_timed_out" if (timed_out or isinstance(error, TimeoutError)) else "task_failed",
                    "status": "timed_out" if (timed_out or isinstance(error, TimeoutError)) else "failed",
                    "attempt": attempt,
                    "started_at": started_iso,
                    "finished_at": finished_iso,
                    "duration_ms": duration_ms,
                    "error": f"{type(error).__name__}: {error}",
                },
            )
            return TaskOutcome(TaskStatus.FAILED, error=error, attempts=attempt)

        # Record failed attempt before retrying so UI shows every retry attempt truthfully
        _emit_lifecycle(
            on_lifecycle_event,
            {
                "task_id": task.id,
                "event_type": "task_timed_out" if (timed_out or isinstance(error, TimeoutError)) else "task_failed",
                "status": "retrying",
                "attempt": attempt,
                "started_at": started_iso,
                "finished_at": finished_iso,
                "duration_ms": duration_ms,
                "error": f"{type(error).__name__}: {error}",
                "will_retry": True,
            },
        )

        # Never start an overlapping retry while a worker thread from the previous attempt is still active.
        drain_elapsed = 0.0
        if control.has_active_workers():
            drain_budget = min(max(policy.retry_delay_seconds, 0.25), 1.5)
            if run_deadline_monotonic is not None:
                rem_run = run_deadline_monotonic - time.monotonic()
                if rem_run <= 0:
                    return TaskOutcome(TaskStatus.FAILED, error=error, attempts=attempt)
                drain_budget = min(drain_budget, max(0.05, rem_run))
            drain_t0 = time.monotonic()
            drained = await asyncio.to_thread(control.wait_for_workers, drain_budget)
            drain_elapsed = time.monotonic() - drain_t0
            if not drained:
                err_overlap = TaskTimeoutError(
                    f"Task {task.id!r} attempt {attempt} timed out and previous worker thread is still active; "
                    "refusing overlapping retry."
                )
                _emit_lifecycle(
                    on_lifecycle_event,
                    {
                        "task_id": task.id,
                        "event_type": "task_timed_out",
                        "status": "timed_out",
                        "attempt": attempt,
                        "started_at": started_iso,
                        "finished_at": utc_iso_now(),
                        "duration_ms": max(0, int(round((time.monotonic() - now_mono) * 1000))),
                        "error": str(err_overlap),
                    },
                )
                return TaskOutcome(
                    TaskStatus.FAILED,
                    error=err_overlap,
                    attempts=attempt,
                )

        remaining_delay = policy.retry_delay_seconds - drain_elapsed
        if remaining_delay > 0:
            await asyncio.sleep(remaining_delay)


def _serialize_checkpoint_output(value: Any) -> tuple[bool, Any]:
    """Return `(is_json_safe, detached_json_copy)` so checkpoint snapshots never fail on arbitrary objects."""
    try:
        encoded = json.dumps(value, ensure_ascii=False)
        return True, json.loads(encoded)
    except (TypeError, ValueError, OverflowError):
        return False, None


class TaskScheduler:
    """Own the task state for one plan and pass dependency outcomes to its executor."""

    def __init__(
        self, tasks: Iterable[ResearchTask], *, max_concurrency: int,
        task_policies: Mapping[str, TaskPolicy] | None = None,
        run_timeout_seconds: float | None = None,
        concurrency_limiter: ConcurrencyLimiter | None = None,
        on_lifecycle_event: TaskLifecycleCallback | None = None,
    ):
        if type(max_concurrency) is not int or max_concurrency < 1:
            raise ValueError("max_concurrency must be a positive integer.")
        self._plan = ResearchPlan(tasks)
        self._max_concurrency = max_concurrency
        self._concurrency_limiter = concurrency_limiter
        self._on_lifecycle_event = on_lifecycle_event
        self._default_policy = TaskPolicy()
        self._task_policies = dict(task_policies or {})
        self._run_timeout = (
            None if run_timeout_seconds is None else _seconds(run_timeout_seconds, "run_timeout_seconds")
        )
        self._run_lock = Lock()
        self._outcomes: dict[str, TaskOutcome] = {}
        snapshot = self._plan.tasks
        for task_id, policy in self._task_policies.items():
            if task_id not in snapshot:
                raise ValueError(f"Execution policy names unknown task {task_id!r}.")
            if not isinstance(policy, TaskPolicy):
                raise ValueError(f"Execution policy for task {task_id!r} must be a TaskPolicy.")
        for task in snapshot.values():
            if task.status == TaskStatus.RUNNING:
                raise ValueError(f"Task {task.id!r} is already running.")
            if task.status.is_terminal:
                self._outcomes[task.id] = TaskOutcome(task.status)

    @property
    def tasks(self) -> Mapping[str, ResearchTask]:
        return self._plan.tasks

    def snapshot_checkpoint(self) -> dict[str, Any]:
        """Export a JSON-safe checkpoint of the `ResearchPlan` and terminal task outcomes."""
        plan_ckpt = self._plan.to_checkpoint()
        outcomes_payload: dict[str, dict[str, Any]] = {}
        for task_id, outcome in list(self._outcomes.items()):
            serializable, safe_output = _serialize_checkpoint_output(outcome.output)
            entry: dict[str, Any] = {
                "status": outcome.status.value,
                "attempts": int(outcome.attempts),
                "blocked_by": list(outcome.blocked_by),
                "output_serializable": serializable,
            }
            if serializable:
                entry["output"] = safe_output
            if outcome.error is not None:
                entry["error_type"] = type(outcome.error).__name__
                entry["error_message"] = str(outcome.error)
            outcomes_payload[task_id] = entry
        return {
            "version": 1,
            "max_concurrency": self._max_concurrency,
            "run_timeout_seconds": self._run_timeout,
            "plan": plan_ckpt,
            "outcomes": outcomes_payload,
        }

    @classmethod
    def from_checkpoint(
        cls,
        checkpoint: Mapping[str, Any],
        *,
        max_concurrency: int | None = None,
        task_policies: Mapping[str, TaskPolicy] | None = None,
        run_timeout_seconds: float | None = None,
        concurrency_limiter: ConcurrencyLimiter | None = None,
        restored_outputs: Mapping[str, Any] | None = None,
        reset_running_to_pending: bool = True,
    ) -> "TaskScheduler":
        """
        Restore a `TaskScheduler` from `snapshot_checkpoint()` (or a `ResearchPlan.to_checkpoint()`).
        Terminal tasks keep their restored `TaskOutcome` (skipping re-execution and exposing their
        outputs to downstream dependents), while interrupted `RUNNING` tasks reset to `PENDING`
        when `reset_running_to_pending=True`.
        """
        if not isinstance(checkpoint, Mapping):
            raise ValueError("Scheduler checkpoint must be a mapping.")
        raw_plan = checkpoint.get("plan")
        plan_payload = raw_plan if isinstance(raw_plan, Mapping) else checkpoint
        plan = ResearchPlan.from_checkpoint(
            plan_payload,
            reset_running_to_pending=reset_running_to_pending,
        )
        eff_concurrency = (
            max_concurrency
            if max_concurrency is not None
            else (checkpoint.get("max_concurrency") if checkpoint.get("max_concurrency") is not None else 1)
        )
        eff_timeout = (
            run_timeout_seconds
            if run_timeout_seconds is not None
            else checkpoint.get("run_timeout_seconds")
        )
        scheduler = cls(
            plan.tasks.values(),
            max_concurrency=eff_concurrency,
            task_policies=task_policies,
            run_timeout_seconds=eff_timeout,
            concurrency_limiter=concurrency_limiter,
        )
        raw_outcomes = checkpoint.get("outcomes") if isinstance(checkpoint.get("outcomes"), Mapping) else {}
        ext_outputs = restored_outputs if isinstance(restored_outputs, Mapping) else {}
        for task in scheduler.tasks.values():
            if not task.status.is_terminal:
                continue
            entry = raw_outcomes.get(task.id) if isinstance(raw_outcomes.get(task.id), Mapping) else {}
            attempts = max(0, int(entry.get("attempts") or 0))
            blocked_by = tuple(str(b) for b in (entry.get("blocked_by") or ()) if str(b).strip())
            if task.id in ext_outputs:
                output = ext_outputs[task.id]
            elif entry.get("output_serializable"):
                output = entry.get("output")
            else:
                output = None
            error: Exception | None = None
            if task.status == TaskStatus.FAILED and (entry.get("error_message") or entry.get("error_type")):
                err_type = str(entry.get("error_type") or "RuntimeError")
                err_msg = str(entry.get("error_message") or "Restored task failure")
                error = RuntimeError(f"{err_type}: {err_msg}")
            scheduler._outcomes[task.id] = TaskOutcome(
                task.status,
                output=output,
                error=error,
                blocked_by=blocked_by,
                attempts=attempts,
            )
        return scheduler

    def _record(self, task_id: str, outcome: TaskOutcome) -> None:
        self._plan.transition(task_id, outcome.status)
        self._outcomes[task_id] = outcome

    async def run(self, executor: TaskExecutor) -> dict[str, TaskOutcome]:
        """Run pending work and return outcomes in plan order, retaining prior results."""
        if not self._run_lock.acquire(blocking=False):
            raise RuntimeError("The scheduler is already running.")
        attempt_counts: dict[str, int] = {}
        deadline = asyncio.timeout(self._run_timeout)
        run_deadline_mono = (time.monotonic() + self._run_timeout) if self._run_timeout is not None else None
        schedule_control = _AttemptControl(
            deadline_monotonic=run_deadline_mono,
            parent=_CURRENT_ATTEMPT_CONTROL.get(),
        )
        try:
            pending = {task.id: task for task in self.tasks.values() if task.status == TaskStatus.PENDING}
            active: dict[asyncio.Task[TaskOutcome], str] = {}
            async with deadline, asyncio.TaskGroup() as group:
                while pending or active:
                    skipped = False
                    for task_id, task in tuple(pending.items()):
                        check = self._plan.check_dependencies(task_id)
                        if check.status == DependencyStatus.BLOCKED:
                            self._record(task_id, TaskOutcome(TaskStatus.SKIPPED, blocked_by=check.blocked_by))
                            _emit_lifecycle(
                                self._on_lifecycle_event,
                                {
                                    "task_id": task_id,
                                    "event_type": "task_skipped",
                                    "status": "skipped",
                                    "attempt": 0,
                                    "finished_at": utc_iso_now(),
                                    "blocked_by": list(check.blocked_by),
                                },
                            )
                            del pending[task_id]
                            skipped = True
                        elif check.status == DependencyStatus.READY and len(active) < self._max_concurrency:
                            dependencies = MappingProxyType({key: self._outcomes[key] for key in task.dependencies})
                            running = self._plan.transition(task_id, TaskStatus.RUNNING)
                            policy = self._task_policies.get(task_id, self._default_policy)
                            limiter = self._concurrency_limiter

                            async def _run_guarded(
                                _running=running,
                                _deps=dependencies,
                                _policy=policy,
                                _limiter=limiter,
                            ) -> TaskOutcome:
                                if _limiter is not None:
                                    async with _limiter.slot():
                                        return await _execute(
                                            executor,
                                            _running,
                                            _deps,
                                            _policy,
                                            attempt_counts,
                                            run_deadline_monotonic=run_deadline_mono,
                                            schedule_control=schedule_control,
                                            on_lifecycle_event=self._on_lifecycle_event,
                                        )
                                return await _execute(
                                    executor,
                                    _running,
                                    _deps,
                                    _policy,
                                    attempt_counts,
                                    run_deadline_monotonic=run_deadline_mono,
                                    schedule_control=schedule_control,
                                    on_lifecycle_event=self._on_lifecycle_event,
                                )

                            future = group.create_task(_run_guarded())
                            active[future] = task_id
                            del pending[task_id]

                    # Skips can unlock cleanup or block an earlier task in plan order.
                    if skipped:
                        continue
                    if not active:
                        if pending:
                            raise RuntimeError("The research plan has pending tasks with no way to progress.")
                        break
                    done, _ = await asyncio.wait(active, return_when=asyncio.FIRST_COMPLETED)
                    for future in done:
                        task_id = active.pop(future)
                        outcome = (
                            TaskOutcome(TaskStatus.CANCELLED, attempts=attempt_counts.get(task_id, 0))
                            if future.cancelled() else future.result()
                        )
                        self._record(task_id, outcome)
            return {task_id: self._outcomes[task_id] for task_id in self.tasks}
        except TimeoutError as exc:
            schedule_control.cancel()
            if deadline.expired():
                raise ScheduleTimeoutError("Research schedule timed out.") from exc
            raise
        except BaseException:
            schedule_control.cancel()
            raise
        finally:
            # TaskGroup awaits coroutine cancellation, while Python worker threads launched via
            # asyncio.to_thread cannot be forcibly killed and exit cooperatively via schedule_control
            # (cancel_event + deadline-clamped socket timeouts + registered socket-abort hooks).
            schedule_control.cancel()
            schedule_control.close()
            schedule_control.detach_parent()
            try:
                for task in self.tasks.values():
                    if not task.status.is_terminal:
                        self._record(
                            task.id, TaskOutcome(TaskStatus.CANCELLED, attempts=attempt_counts.get(task.id, 0)),
                        )
                        _emit_lifecycle(
                            self._on_lifecycle_event,
                            {
                                "task_id": task.id,
                                "event_type": "task_cancelled",
                                "status": "cancelled",
                                "attempt": attempt_counts.get(task.id, 0),
                                "finished_at": utc_iso_now(),
                            },
                        )
            finally:
                self._run_lock.release()
