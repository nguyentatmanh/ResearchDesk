import asyncio
import collections
import datetime
import logging
import re
import sys
import threading
from typing import Any, Dict, List, Optional, Set


_RUN_ID_RE = re.compile(r"\b(run_[a-zA-Z0-9_-]+)\b")
_COMPONENT_HINTS = [
    ("SUPERVISOR", re.compile(r"supervisor", re.I)),
    ("RETRIEVAL", re.compile(r"retrieval|fts5|bm25|scout|arxiv|openalex", re.I)),
    ("READER", re.compile(r"reader|pymupdf|pdf|bbox", re.I)),
    ("SUMMARIZER", re.compile(r"summariz", re.I)),
    ("CRITIC", re.compile(r"critic|fact.?check|verifier|nli", re.I)),
    ("WRITER", re.compile(r"writer|report|export", re.I)),
    ("KAGGLE", re.compile(r"kaggle|remote|tunnel|vllm|gpu_max|gpu_finetune", re.I)),
    ("API", re.compile(r"\[API\]|HTTP\s+\d{3}|/api/", re.I)),
]


def _detect_component(logger_name: str, msg: str) -> str:
    for comp, pat in _COMPONENT_HINTS:
        if pat.search(msg) or pat.search(logger_name):
            return comp
    if logger_name.startswith("uvicorn"):
        return "UVICORN"
    return "CORE"


class MemoryRingBufferHandler(logging.Handler):
    """Thread-safe in-memory ring buffer + SSE broadcaster for live terminal logs."""

    def __init__(self, maxlen: int = 2000) -> None:
        super().__init__()
        self._buffer: collections.deque = collections.deque(maxlen=maxlen)
        self._lock = threading.Lock()
        self._seq = 0
        self._subscribers: Set[tuple] = set()  # (loop, asyncio.Queue)

    def emit(self, record: logging.LogRecord) -> None:
        try:
            msg = record.getMessage()
            exc_text = ""
            if record.exc_info:
                formatter = self.formatter or logging.Formatter()
                exc_text = formatter.formatException(record.exc_info)
            elif record.exc_text:
                exc_text = str(record.exc_text)

            run_match = _RUN_ID_RE.search(msg)
            run_id = run_match.group(1) if run_match else None
            component = _detect_component(record.name, msg)

            with self._lock:
                self._seq += 1
                entry = {
                    "id": self._seq,
                    "ts": datetime.datetime.fromtimestamp(record.created).strftime("%Y-%m-%d %H:%M:%S.%f")[:-3],
                    "level": record.levelname,
                    "logger": record.name,
                    "component": component,
                    "module": record.module,
                    "func": record.funcName,
                    "line": record.lineno,
                    "run_id": run_id,
                    "message": msg,
                    "exc_text": exc_text,
                }
                self._buffer.append(entry)
                subs = list(self._subscribers)

            for loop, queue in subs:
                try:
                    if not loop.is_closed():
                        loop.call_soon_threadsafe(self._safe_put, queue, entry)
                except Exception:
                    pass
        except Exception:
            self.handleError(record)

    @staticmethod
    def _safe_put(queue: asyncio.Queue, entry: Dict[str, Any]) -> None:
        if queue.full():
            try:
                queue.get_nowait()
            except asyncio.QueueEmpty:
                pass
        try:
            queue.put_nowait(entry)
        except asyncio.QueueFull:
            pass

    def get_recent(
        self,
        limit: int = 300,
        level: str = "ALL",
        q: str = "",
        run_id: str = "",
        component: str = "ALL",
    ) -> List[Dict[str, Any]]:
        with self._lock:
            items = list(self._buffer)

        lvl_upper = (level or "ALL").upper()
        comp_upper = (component or "ALL").upper()
        q_low = (q or "").strip().lower()
        run_filter = (run_id or "").strip()

        if lvl_upper != "ALL":
            items = [e for e in items if e["level"] == lvl_upper]
        if comp_upper != "ALL":
            items = [e for e in items if e["component"] == comp_upper]
        if run_filter:
            items = [e for e in items if (e.get("run_id") or "") == run_filter or run_filter.lower() in e["message"].lower()]
        if q_low:
            items = [
                e for e in items
                if q_low in e["message"].lower()
                or q_low in (e.get("exc_text") or "").lower()
                or q_low in (e.get("component") or "").lower()
            ]
        return items[-max(1, min(limit, 2000)):]

    def get_counts(self) -> Dict[str, int]:
        with self._lock:
            items = list(self._buffer)
        counts = {"total": len(items), "INFO": 0, "WARNING": 0, "ERROR": 0, "DEBUG": 0}
        for e in items:
            lvl = e["level"]
            counts[lvl] = counts.get(lvl, 0) + 1
        return counts

    def clear(self) -> None:
        with self._lock:
            self._buffer.clear()

    def register_subscriber(self, loop: asyncio.AbstractEventLoop) -> asyncio.Queue:
        queue: asyncio.Queue = asyncio.Queue(maxsize=500)
        with self._lock:
            self._subscribers.add((loop, queue))
        return queue

    def unregister_subscriber(self, loop: asyncio.AbstractEventLoop, queue: asyncio.Queue) -> None:
        with self._lock:
            self._subscribers.discard((loop, queue))


ring_buffer_handler = MemoryRingBufferHandler(maxlen=2000)


def setup_logger(name: str = "MultiAgentRAG", level: int = logging.INFO) -> logging.Logger:
    logger = logging.getLogger(name)
    if not logger.handlers:
        if sys.platform == "win32":
            try:
                sys.stdout.reconfigure(encoding="utf-8")
            except Exception:
                pass
            try:
                sys.stderr.reconfigure(encoding="utf-8")
            except Exception:
                pass
        handler = logging.StreamHandler(sys.stdout)
        formatter = logging.Formatter(
            fmt="[%(asctime)s] [%(levelname)s] [%(name)s]: %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)

    if ring_buffer_handler not in logger.handlers:
        logger.addHandler(ring_buffer_handler)

    logger.setLevel(level)
    return logger


def attach_log_capture(logger_names: Optional[List[str]] = None) -> None:
    """Attach the ring buffer to additional framework loggers (e.g. uvicorn.error)."""
    for lname in (logger_names or ["uvicorn.error"]):
        ext_logger = logging.getLogger(lname)
        if ring_buffer_handler not in ext_logger.handlers:
            ext_logger.addHandler(ring_buffer_handler)


logger = setup_logger()
