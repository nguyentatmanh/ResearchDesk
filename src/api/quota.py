"""
Multi-layer Proxy-Aware Quota Enforcement, Anti-Spam & GPU-Drain Protection, and BYOK Extraction.

Defense-in-Depth Layers:
  1. Multi-identity bucketing (exact IP + network subnet /24 or /64 + HMAC visitor cookie + device fingerprint)
     — hashed one-way with salted SHA-256 (never stores raw IPs in SQLite).
  2. Strict per-category daily limits (query / upload / scout / warmup) using max-across-identities so
     switching Wi-Fi <-> 4G or clearing cookies in Incognito cannot bypass caps.
  3. Hard cap on Qwen3-32B GPU fallback (`FREE_DAILY_FALLBACK_LIMIT` + `GLOBAL_DAILY_FALLBACK_LIMIT`)
     eliminating infinite GPU drain after free Gemini quota runs out.
  4. Sliding-window burst limiter (`ANTI_SPAM_BURST_PER_MIN`), duplicate-query cooldown, and active
     concurrency caps (per-client & global) preventing multi-tab / scripted request floods.
  5. Dedicated `/api/remote/warmup` shared cooldown + daily per-client cap preventing 24/7 GPU keep-alive abuse.
  6. Global daily circuit breaker (`GLOBAL_DAILY_QUERY_LIMIT`) capping worst-case server budget while keeping
     Interactive $0 Showcase Demo and BYOK keys operational.
"""

from __future__ import annotations

import datetime
import hashlib
import ipaddress
import os
import re
import threading
import time
from collections import deque
from dataclasses import dataclass
from typing import Literal

from fastapi import Request

from api import auth
from core import db
from core.config import settings

QuotaCategory = Literal["query", "upload", "scout", "gpu_fallback", "warmup"]
QuotaMode = Literal["byok", "server_pool", "qwen_fallback", "quota_exceeded", "rate_limited", "unlimited"]

BYOK_HEADER_NAME = "x-gemini-api-key"
DEVICE_ID_HEADER_NAME = "x-device-id"
_DEVICE_ID_RE = re.compile(r"^[a-zA-Z0-9_\-]{12,80}$")
_MIN_KEY_LEN = 20
_MAX_KEY_LEN = 256

# Thread-safe in-memory sliding-window anti-spam trackers (reset cleanly on restart/test)
_ANTI_SPAM_LOCK = threading.Lock()
_BURST_TIMESTAMPS: dict[str, deque[float]] = {}
_RECENT_QUERY_HASHES: dict[str, float] = {}
_LAST_WARMUP_TS: float = 0.0
_DUPLICATE_WINDOW_S = 15.0


def reset_anti_spam_memory() -> None:
    """Clear in-memory burst/cooldown state (used by unit tests)."""
    global _LAST_WARMUP_TS
    with _ANTI_SPAM_LOCK:
        _BURST_TIMESTAMPS.clear()
        _RECENT_QUERY_HASHES.clear()
        _LAST_WARMUP_TS = 0.0


@dataclass(frozen=True)
class QuotaDecision:
    allowed: bool
    mode: QuotaMode
    category: QuotaCategory
    used: int
    limit: int
    remaining: int | None
    byok_key: str | None = None
    byok_active: bool = False
    force_qwen_fallback: bool = False
    detail: str = ""
    retry_after_seconds: int | None = None


def _utc_day() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d")


def _trust_proxy_headers() -> bool:
    raw = os.getenv("TRUST_PROXY_HEADERS", "").strip().lower()
    if raw in {"1", "true", "yes", "on"}:
        return True
    if raw in {"0", "false", "no", "off"}:
        return False
    return bool(os.getenv("MODAL_ENVIRONMENT") or settings.APP_PUBLIC_DEMO_MODE)


def _clean_ip(candidate: str) -> str:
    raw = (candidate or "").strip()
    if not raw:
        return ""
    # Strip optional IPv4 :port or bracketed IPv6 [addr]:port
    if raw.startswith("[") and "]" in raw:
        raw = raw[1 : raw.index("]")]
    elif raw.count(":") == 1 and "." in raw:
        raw = raw.split(":", 1)[0]
    try:
        return str(ipaddress.ip_address(raw))
    except ValueError:
        return ""


_INTERNAL_IP_NETWORKS = (
    ipaddress.ip_network("10.0.0.0/8"),
    ipaddress.ip_network("172.16.0.0/12"),
    ipaddress.ip_network("192.168.0.0/16"),
    ipaddress.ip_network("127.0.0.0/8"),
    ipaddress.ip_network("169.254.0.0/16"),
    ipaddress.ip_network("100.64.0.0/10"),
    ipaddress.ip_network("::1/128"),
    ipaddress.ip_network("fc00::/7"),
    ipaddress.ip_network("fe80::/10"),
)


def _is_internal_proxy_ip(addr: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    return any(addr in net for net in _INTERNAL_IP_NETWORKS)


def resolve_client_ip(request: Request) -> str:
    """
    Extract client IP reliably behind Modal / reverse proxy.
    Reads X-Forwarded-For (choosing the right-most non-internal hop appended by the edge proxy,
    preventing clients from spoofing left-side entries) only when proxy headers are trusted.
    """
    if _trust_proxy_headers():
        xff = request.headers.get("x-forwarded-for", "")
        if xff:
            parsed = [_clean_ip(part) for part in xff.split(",")]
            valid = [ip for ip in parsed if ip]
            if valid:
                for ip in reversed(valid):
                    try:
                        addr = ipaddress.ip_address(ip)
                        if not _is_internal_proxy_ip(addr):
                            return ip
                    except ValueError:
                        continue
                return valid[-1]
        for hdr in ("cf-connecting-ip", "x-real-ip"):
            val = _clean_ip(request.headers.get(hdr, ""))
            if val:
                return val

    host = request.client.host if request.client else ""
    return _clean_ip(host) or (host or "unknown")


def resolve_network_subnet(ip_str: str) -> str:
    """
    Normalize a client IP to its network subnet (/24 for IPv4, /64 for IPv6)
    to detect IPv6 suffix rotation and coordinated LAN/mobile-network spam.
    """
    try:
        addr = ipaddress.ip_address(ip_str)
        if isinstance(addr, ipaddress.IPv4Address):
            return str(ipaddress.ip_network(f"{addr}/24", strict=False))
        return str(ipaddress.ip_network(f"{addr}/64", strict=False))
    except ValueError:
        return ""


def _quota_salt() -> str:
    return (
        os.getenv("QUOTA_HASH_SALT", "").strip()
        or getattr(settings, "APP_ADMIN_TOKEN", "")
        or "research-assist-quota-salt"
    )


def _salted_hash(prefix: str, value: str) -> str:
    digest = hashlib.sha256(f"{_quota_salt()}:{prefix}:{value}".encode("utf-8")).hexdigest()[:20]
    return f"{prefix}:{digest}"


def hash_client_identity(request: Request) -> str:
    """Return a non-reversible salted SHA-256 fingerprint of the client's exact IP."""
    ip = resolve_client_ip(request)
    return hashlib.sha256(f"{_quota_salt()}:{ip}".encode("utf-8")).hexdigest()[:24]


def resolve_identity_buckets(request: Request) -> dict[str, str]:
    """
    Build multi-dimensional privacy-preserving hashed buckets for a request:
      - `ip`: exact client IP (backwards-compatible with `hash_client_identity`)
      - `subnet`: IPv4 /24 or IPv6 /64 network prefix (blocks IPv6 rotation & LAN flood)
      - `visitor`: verified HMAC browser cookie (`researchdesk_vid`, persists across Wi-Fi <-> 4G)
      - `device`: non-invasive browser device fingerprint header (`X-Device-Id` + UA hints)
    """
    ip = resolve_client_ip(request)
    buckets: dict[str, str] = {"ip": hash_client_identity(request)}

    subnet = resolve_network_subnet(ip)
    if subnet:
        buckets["subnet"] = _salted_hash("net", subnet)

    vid = getattr(request.state, "visitor_id", None) or auth.verify_visitor_cookie(
        request.cookies.get(auth._VISITOR_COOKIE)
    )
    if vid:
        buckets["visitor"] = _salted_hash("vid", vid)

    raw_dev = (request.headers.get(DEVICE_ID_HEADER_NAME) or "").strip()
    if raw_dev and _DEVICE_ID_RE.match(raw_dev):
        ua = (request.headers.get("user-agent") or "")[:120]
        plat = (request.headers.get("sec-ch-ua-platform") or "")[:40]
        buckets["device"] = _salted_hash("dev", f"{raw_dev}|{plat}|{ua[:48]}")

    return buckets


def extract_byok_gemini_key(request: Request) -> str | None:
    """
    Extract and validate an optional per-request BYOK Gemini API key from `X-Gemini-Api-Key`.
    Never logs or persists the key.
    """
    raw = request.headers.get(BYOK_HEADER_NAME)
    if raw is None:
        return None
    clean = raw.strip()
    if not clean:
        return None
    if any(ch in clean for ch in ("\r", "\n", "\x00", " ", "\t")):
        return None
    if not (_MIN_KEY_LEN <= len(clean) <= _MAX_KEY_LEN):
        return None
    return clean


def _category_limit(category: QuotaCategory) -> int:
    if category == "query":
        return max(0, int(getattr(settings, "FREE_DAILY_QUERY_LIMIT", 0) or 0))
    if category == "gpu_fallback":
        return max(0, int(getattr(settings, "FREE_DAILY_FALLBACK_LIMIT", 3) or 0))
    if category == "upload":
        return max(0, int(getattr(settings, "FREE_DAILY_UPLOAD_LIMIT", 0) or 0))
    if category == "scout":
        return max(0, int(getattr(settings, "FREE_DAILY_SCOUT_LIMIT", 0) or 0))
    if category == "warmup":
        return max(0, int(getattr(settings, "FREE_DAILY_WARMUP_LIMIT", 3) or 0))
    return 0


def _is_privileged_admin(request: Request) -> bool:
    if auth._has_admin_token(request) or auth._local_dev_access(request):
        return True
    token, _ = auth._credential(request)
    return bool(auth._valid_session(token))


def _is_public_protection_enabled() -> bool:
    return bool(auth._public_demo_access() or getattr(settings, "APP_PUBLIC_DEMO_MODE", False))


def has_server_gemini_pool() -> list[str]:
    """Return deduplicated list of configured server Gemini API keys (never logged)."""
    keys: list[str] = []
    primary = (getattr(settings, "GEMINI_API_KEY", "") or "").strip()
    if primary:
        keys.append(primary)
    extra = (getattr(settings, "GEMINI_API_KEYS", "") or "").strip()
    if extra:
        for item in extra.split(","):
            k = item.strip()
            if k and k not in keys:
                keys.append(k)
    return keys


def _record_and_check_burst(keys: list[str], max_per_min: int) -> tuple[bool, int]:
    """Sliding 60-second burst limiter across IP/cookie/device keys. Returns `(allowed, retry_after_s)`."""
    if max_per_min <= 0:
        return True, 0
    now = time.monotonic()
    cutoff = now - 60.0
    with _ANTI_SPAM_LOCK:
        worst_retry = 0
        for key in keys:
            dq = _BURST_TIMESTAMPS.get(key)
            if dq is None:
                dq = deque()
                _BURST_TIMESTAMPS[key] = dq
            while dq and dq[0] <= cutoff:
                dq.popleft()
            if len(dq) >= max_per_min:
                wait_s = max(1, int(round(60.0 - (now - dq[0]))))
                worst_retry = max(worst_retry, wait_s)
        if worst_retry > 0:
            return False, worst_retry
        for key in keys:
            _BURST_TIMESTAMPS[key].append(now)
        # Periodic light pruning so memory stays bounded under high traffic
        if len(_BURST_TIMESTAMPS) > 4096:
            stale = [k for k, q in _BURST_TIMESTAMPS.items() if not q or q[-1] <= cutoff]
            for k in stale[:2048]:
                _BURST_TIMESTAMPS.pop(k, None)
    return True, 0


def _check_duplicate_query_spam(identity_key: str, query_text: str) -> tuple[bool, int]:
    """Reject identical repeated questions submitted by the same client within 15 seconds."""
    norm = " ".join((query_text or "").strip().lower().split())
    if not norm:
        return True, 0
    qhash = hashlib.sha256(f"{identity_key}:{norm}".encode("utf-8")).hexdigest()[:24]
    now = time.monotonic()
    with _ANTI_SPAM_LOCK:
        prev = _RECENT_QUERY_HASHES.get(qhash)
        if prev is not None and (now - prev) < _DUPLICATE_WINDOW_S:
            return False, max(1, int(round(_DUPLICATE_WINDOW_S - (now - prev))))
        _RECENT_QUERY_HASHES[qhash] = now
        if len(_RECENT_QUERY_HASHES) > 2048:
            cutoff = now - _DUPLICATE_WINDOW_S
            for k in [k for k, ts in _RECENT_QUERY_HASHES.items() if ts <= cutoff][:1024]:
                _RECENT_QUERY_HASHES.pop(k, None)
    return True, 0


def _read_max_personal_usage(buckets: dict[str, str], day: str, category: QuotaCategory) -> int:
    personal_keys = [buckets[k] for k in ("ip", "visitor", "device") if k in buckets]
    return max((db.get_daily_quota_count(k, day, category=category) for k in personal_keys), default=0)


def _increment_buckets(buckets: dict[str, str], day: str, category: QuotaCategory, include_global: bool = True) -> int:
    counts = []
    for name in ("ip", "visitor", "device"):
        if name in buckets:
            counts.append(db.increment_daily_quota(buckets[name], day, category=category))
    if "subnet" in buckets:
        db.increment_daily_quota(buckets["subnet"], day, category=category)
    if include_global:
        db.increment_daily_quota("global:all", day, category=category)
    return max(counts) if counts else 0


def evaluate_warmup_guard(request: Request) -> QuotaDecision:
    """
    Protect `/api/remote/warmup` against keep-alive spam loops that would otherwise keep GPU L4 awake 24/7.
    Enforces both a shared server-wide cooldown (`ANTI_SPAM_WARMUP_COOLDOWN_S`) and a per-client daily cap.
    """
    global _LAST_WARMUP_TS
    if _is_privileged_admin(request):
        return QuotaDecision(allowed=True, mode="unlimited", category="warmup", used=0, limit=0, remaining=None)

    day = _utc_day()
    buckets = resolve_identity_buckets(request)
    limit = _category_limit("warmup")
    used = _read_max_personal_usage(buckets, day, "warmup")
    if limit > 0 and used >= limit:
        return QuotaDecision(
            allowed=False,
            mode="quota_exceeded",
            category="warmup",
            used=used,
            limit=limit,
            remaining=0,
            detail=(
                f"Bạn đã dùng hết {limit}/{limit} lượt đánh thức GPU hôm nay. "
                "GPU sẽ tự động khởi động khi bạn gửi câu hỏi thực tế hoặc bạn có thể xem Demo Tương Tác ($0)."
            ),
        )

    cooldown = max(0, int(getattr(settings, "ANTI_SPAM_WARMUP_COOLDOWN_S", 45) or 0))
    now = time.monotonic()
    with _ANTI_SPAM_LOCK:
        if cooldown > 0 and _LAST_WARMUP_TS > 0 and (now - _LAST_WARMUP_TS) < cooldown:
            wait_s = max(1, int(round(cooldown - (now - _LAST_WARMUP_TS))))
            return QuotaDecision(
                allowed=False,
                mode="rate_limited",
                category="warmup",
                used=used,
                limit=limit,
                remaining=max(0, limit - used) if limit > 0 else None,
                retry_after_seconds=wait_s,
                detail=f"GPU vừa được đánh thức gần đây — vui lòng chờ {wait_s} giây rồi thử lại.",
            )
        _LAST_WARMUP_TS = now

    new_used = _increment_buckets(buckets, day, "warmup", include_global=True) if limit > 0 else used
    return QuotaDecision(
        allowed=True,
        mode="server_pool",
        category="warmup",
        used=new_used,
        limit=limit,
        remaining=max(0, limit - new_used) if limit > 0 else None,
    )


def evaluate_request_quota(
    request: Request,
    *,
    category: QuotaCategory = "query",
    consume: bool = True,
    query_text: str = "",
    owner_id: str | None = None,
) -> QuotaDecision:
    """
    Evaluate 6-layer anti-spam protection, BYOK extraction, and daily quota for `(request, category)`:
      1. Burst sliding-window guard (per IP + cookie + device) & duplicate-query guard
      2. Active concurrent-run guard (prevents multi-tab GPU overload)
      3. Valid BYOK key bypasses server Gemini quota (still obeys burst & concurrency guards)
      4. Multi-identity daily cap (`max(ip, cookie, device)`) + network subnet cap (`/24` or `/64`)
      5. Global server daily circuit breaker (`GLOBAL_DAILY_QUERY_LIMIT`)
      6. Bounded Qwen3-32B GPU fallback (`FREE_DAILY_FALLBACK_LIMIT` + `GLOBAL_DAILY_FALLBACK_LIMIT`)
    """
    byok_key = extract_byok_gemini_key(request)
    limit = _category_limit(category)
    day = _utc_day()
    buckets = resolve_identity_buckets(request)
    used = _read_max_personal_usage(buckets, day, category)
    is_admin = _is_privileged_admin(request)
    public_guard = _is_public_protection_enabled() and not is_admin

    # Layer 4a: Sliding-window burst protection & duplicate query guard (applies when consuming on public demo)
    if consume and public_guard and category in {"query", "upload", "scout"}:
        burst_limit = max(0, int(getattr(settings, "ANTI_SPAM_BURST_PER_MIN", 5) or 0))
        burst_keys = [f"{category}:{buckets[k]}" for k in ("ip", "visitor", "device") if k in buckets]
        burst_ok, retry_s = _record_and_check_burst(burst_keys, burst_limit)
        if not burst_ok:
            return QuotaDecision(
                allowed=False,
                mode="rate_limited",
                category=category,
                used=used,
                limit=limit,
                remaining=max(0, limit - used) if limit > 0 else None,
                retry_after_seconds=retry_s,
                detail=f"Bạn thao tác quá nhanh (chống spam). Vui lòng chờ {retry_s} giây rồi gửi tiếp.",
            )

        if category == "query" and query_text:
            dup_ok, dup_wait = _check_duplicate_query_spam(buckets["ip"], query_text)
            if not dup_ok:
                return QuotaDecision(
                    allowed=False,
                    mode="rate_limited",
                    category=category,
                    used=used,
                    limit=limit,
                    remaining=max(0, limit - used) if limit > 0 else None,
                    retry_after_seconds=dup_wait,
                    detail=f"Câu hỏi giống hệt vừa được gửi — vui lòng chờ {dup_wait} giây hoặc sửa nội dung câu hỏi.",
                )

    # Layer 4b: Active concurrent-run guard (prevents 10-tab GPU flood)
    if consume and public_guard and category == "query":
        max_per_client = max(1, int(getattr(settings, "ANTI_SPAM_MAX_CONCURRENT_PER_CLIENT", 1) or 1))
        max_global = max(1, int(getattr(settings, "ANTI_SPAM_MAX_CONCURRENT_GLOBAL", 3) or 3))
        if owner_id:
            active_mine = db.count_active_processing_runs(owner_id=owner_id)
            if active_mine >= max_per_client:
                return QuotaDecision(
                    allowed=False,
                    mode="rate_limited",
                    category=category,
                    used=used,
                    limit=limit,
                    remaining=max(0, limit - used) if limit > 0 else None,
                    retry_after_seconds=10,
                    detail="Bạn đang có một câu hỏi đang chạy xử lý. Vui lòng đợi hoàn tất (hoặc bấm Dừng) trước khi gửi câu mới.",
                )
        active_all = db.count_active_processing_runs(owner_id=None)
        if active_all >= max_global:
            return QuotaDecision(
                allowed=False,
                mode="rate_limited",
                category=category,
                used=used,
                limit=limit,
                remaining=max(0, limit - used) if limit > 0 else None,
                retry_after_seconds=15,
                detail="Hệ thống GPU đang bận xử lý nhiều yêu cầu cùng lúc. Vui lòng thử lại sau 15 giây hoặc xem Demo Tương Tác ($0).",
            )

    # BYOK bypasses daily server-key query limit (runs strictly on user's own Gemini API key)
    if byok_key and category == "query":
        return QuotaDecision(
            allowed=True,
            mode="byok",
            category=category,
            used=used,
            limit=limit,
            remaining=None,
            byok_key=byok_key,
            byok_active=True,
            force_qwen_fallback=False,
        )

    if limit <= 0 or is_admin:
        return QuotaDecision(
            allowed=True,
            mode="byok" if byok_key else "unlimited",
            category=category,
            used=used,
            limit=0 if is_admin else limit,
            remaining=None,
            byok_key=byok_key,
            byok_active=bool(byok_key),
            force_qwen_fallback=False,
        )

    # Layer 6: Global Server Daily Circuit Breaker (protects owner's $30/mo Modal credit from botnets)
    if public_guard and category == "query":
        global_cap = max(0, int(getattr(settings, "GLOBAL_DAILY_QUERY_LIMIT", 80) or 0))
        if global_cap > 0:
            global_used = db.get_daily_quota_count("global:all", day, category="query")
            if global_used >= global_cap:
                return QuotaDecision(
                    allowed=False,
                    mode="quota_exceeded",
                    category=category,
                    used=used,
                    limit=limit,
                    remaining=0,
                    detail=(
                        "Hệ thống demo miễn phí đã chạm giới hạn bảo vệ chi phí toàn server trong hôm nay. "
                        "Bạn vẫn có thể bấm 'Xem Demo tương tác ($0)' hoặc dán Gemini API Key cá nhân (BYOK) trong Cài đặt để hỏi không giới hạn."
                    ),
                )

    # Layer 1b: Network Subnet cap (/24 IPv4 or /64 IPv6) blocks IPv6 suffix rotation & LAN spam farms
    subnet_mult = max(1, int(getattr(settings, "FREE_DAILY_SUBNET_MULTIPLIER", 3) or 3))
    subnet_limit = limit * subnet_mult
    subnet_exceeded = False
    if "subnet" in buckets:
        subnet_used = db.get_daily_quota_count(buckets["subnet"], day, category=category)
        if subnet_used >= subnet_limit:
            subnet_exceeded = True

    if used < limit and not subnet_exceeded:
        new_used = _increment_buckets(buckets, day, category, include_global=True) if consume else used
        return QuotaDecision(
            allowed=True,
            mode="byok" if byok_key else "server_pool",
            category=category,
            used=new_used,
            limit=limit,
            remaining=max(0, limit - new_used),
            byok_key=byok_key,
            byok_active=bool(byok_key),
            force_qwen_fallback=False,
        )

    # Daily free quota (or subnet quota) reached without BYOK -> Layer 3: Bounded Qwen3-32B GPU fallback
    has_gpu_fallback = bool((getattr(settings, "REMOTE_INFERENCE_URL", "") or "").strip())
    if category == "query" and has_gpu_fallback and not subnet_exceeded:
        fb_limit = _category_limit("gpu_fallback")
        fb_used = _read_max_personal_usage(buckets, day, "gpu_fallback")
        global_fb_cap = max(0, int(getattr(settings, "GLOBAL_DAILY_FALLBACK_LIMIT", 20) or 0))
        global_fb_used = db.get_daily_quota_count("global:all", day, category="gpu_fallback") if global_fb_cap > 0 else 0

        fb_allowed_client = (fb_limit <= 0) or (fb_used < fb_limit)
        fb_allowed_global = (not public_guard) or (global_fb_cap <= 0) or (global_fb_used < global_fb_cap)
        if fb_allowed_client and fb_allowed_global:
            new_fb = _increment_buckets(buckets, day, "gpu_fallback", include_global=True) if consume else fb_used
            fb_rem = max(0, fb_limit - new_fb) if fb_limit > 0 else None
            rem_note = f" (còn {fb_rem}/{fb_limit} lượt dự phòng GPU hôm nay)" if fb_rem is not None else ""
            return QuotaDecision(
                allowed=True,
                mode="qwen_fallback",
                category=category,
                used=used,
                limit=limit,
                remaining=0,
                byok_key=None,
                byok_active=False,
                force_qwen_fallback=True,
                detail=(
                    f"Đã dùng hết {limit}/{limit} lượt miễn phí chính hôm nay; "
                    f"hệ thống chuyển sang Qwen3-32B trên Modal GPU{rem_note}. "
                    "Dán Gemini API Key cá nhân (BYOK) trong Cài đặt để dùng Gemini không giới hạn."
                ),
            )

    if subnet_exceeded:
        detail = (
            f"Dải mạng (IP mạng) của bạn đã đạt giới hạn bảo vệ chống spam hôm nay ({subnet_limit} lượt/mạng/ngày). "
            "Hãy trải nghiệm 'Xem Demo tương tác ($0)' hoặc dán Gemini API Key cá nhân (BYOK) trong Cài đặt."
        )
    elif category == "upload":
        detail = (
            f"Bạn đã đạt giới hạn {limit} file PDF tải lên mỗi ngày ở chế độ dùng thử. "
            "Hãy thử lại vào ngày mai hoặc dùng bài báo mẫu có sẵn trong kho."
        )
    elif category == "scout":
        detail = (
            f"Bạn đã đạt giới hạn {limit} lượt Auto-Scout miễn phí hôm nay. "
            "Hãy thử lại vào ngày mai."
        )
    else:
        detail = (
            f"Bạn đã dùng hết hạn mức miễn phí hôm nay (cả lượt chính lẫn dự phòng GPU). "
            "Hãy bấm 'Xem Demo tương tác ($0)' hoặc dán Gemini API Key cá nhân miễn phí (Google AI Studio) vào Cài đặt -> BYOK để hỏi không giới hạn."
        )

    return QuotaDecision(
        allowed=False,
        mode="quota_exceeded",
        category=category,
        used=used,
        limit=limit,
        remaining=0,
        byok_key=None,
        byok_active=False,
        force_qwen_fallback=False,
        detail=detail,
    )


def build_quota_status_payload(request: Request) -> dict[str, object]:
    """Return an anonymous quota status summary for the Web UI (never exposes any secret/IP)."""
    day = _utc_day()
    buckets = resolve_identity_buckets(request)
    byok_present = bool(extract_byok_gemini_key(request))

    q_limit = _category_limit("query")
    fb_limit = _category_limit("gpu_fallback")
    u_limit = _category_limit("upload")
    s_limit = _category_limit("scout")

    q_used = _read_max_personal_usage(buckets, day, "query") if q_limit > 0 else 0
    fb_used = _read_max_personal_usage(buckets, day, "gpu_fallback") if fb_limit > 0 else 0
    u_used = _read_max_personal_usage(buckets, day, "upload") if u_limit > 0 else 0
    s_used = _read_max_personal_usage(buckets, day, "scout") if s_limit > 0 else 0

    max_upload_mb = max(1, int(getattr(settings, "FREE_MAX_UPLOAD_MB", 100) or 100))
    return {
        "day_utc": day,
        "daily_limit": q_limit,
        "used_today": q_used,
        "remaining_free_today": max(0, q_limit - q_used) if q_limit > 0 else None,
        "fallback_daily_limit": fb_limit,
        "fallback_used_today": fb_used,
        "fallback_remaining_today": max(0, fb_limit - fb_used) if fb_limit > 0 else None,
        "upload_daily_limit": u_limit,
        "upload_used_today": u_used,
        "upload_remaining_today": max(0, u_limit - u_used) if u_limit > 0 else None,
        "scout_daily_limit": s_limit,
        "scout_used_today": s_used,
        "scout_remaining_today": max(0, s_limit - s_used) if s_limit > 0 else None,
        "max_upload_mb": max_upload_mb,
        "byok_supported": True,
        "byok_active_in_request": byok_present,
        "qwen_fallback_available": bool((getattr(settings, "REMOTE_INFERENCE_URL", "") or "").strip()),
        "public_demo_mode": bool(getattr(settings, "APP_PUBLIC_DEMO_MODE", False)),
        "server_keys_count": len(has_server_gemini_pool()),
        "anti_spam_layers": 6,
    }
