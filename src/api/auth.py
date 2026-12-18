"""Workspace authentication shared by browser sessions and API clients."""

import hashlib
import hmac
import ipaddress
import os
import re
import secrets
import threading
import time

from fastapi import APIRouter, HTTPException, Request, Response
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from core.config import settings

router = APIRouter(prefix="/api/auth")
AUTH_DEV_MODE = os.getenv("APP_DEV_MODE", "false").strip().lower() in {"true", "1", "yes"}
AUTH_SECRET_PASSWORD = os.getenv("APP_AUTH_PASSWORD", "")
AUTH_PUBLIC_DEMO_MODE = os.getenv("APP_PUBLIC_DEMO_MODE", "false").strip().lower() in {"true", "1", "yes", "on"}
AUTH_ADMIN_TOKEN = os.getenv("APP_ADMIN_TOKEN", "").strip()
_COOKIE = "researchdesk_session"
_VISITOR_COOKIE = "researchdesk_vid"
_VISITOR_MAX_AGE = 180 * 24 * 60 * 60  # 180 days
_VISITOR_TOKEN_RE = re.compile(r"^(v_[0-9a-f]{20})\.([0-9a-f]{16})$")
_SESSION_SECONDS = 12 * 60 * 60


def _visitor_hmac_secret() -> bytes:
    raw = (
        os.getenv("QUOTA_HASH_SALT", "").strip()
        or AUTH_ADMIN_TOKEN
        or AUTH_SECRET_PASSWORD
        or getattr(settings, "APP_ADMIN_TOKEN", "")
        or "researchdesk-visitor-hmac-v1"
    )
    return raw.encode("utf-8")


def _sign_visitor_id(owner_id: str) -> str:
    sig = hmac.new(_visitor_hmac_secret(), owner_id.encode("utf-8"), hashlib.sha256).hexdigest()[:16]
    return f"{owner_id}.{sig}"


def verify_visitor_cookie(raw_cookie: str | None) -> str | None:
    """Verify HMAC-signed visitor cookie; returns canonical owner_id or None if invalid/tampered."""
    if not raw_cookie or not isinstance(raw_cookie, str):
        return None
    m = _VISITOR_TOKEN_RE.match(raw_cookie.strip())
    if not m:
        return None
    owner_id, supplied_sig = m.group(1), m.group(2)
    expected_sig = hmac.new(_visitor_hmac_secret(), owner_id.encode("utf-8"), hashlib.sha256).hexdigest()[:16]
    if secrets.compare_digest(supplied_sig, expected_sig):
        return owner_id
    return None


def ensure_visitor_identity(request: Request) -> tuple[str, str | None]:
    """
    Resolve or mint a cryptographically signed anonymous browser workspace ID (`v_<20hex>`).
    Returns `(owner_id, signed_cookie_to_set_or_None)`. Never requires a login screen.
    """
    existing_state = getattr(request.state, "visitor_id", None)
    if existing_state:
        return existing_state, getattr(request.state, "visitor_new_cookie", None)
    verified = verify_visitor_cookie(request.cookies.get(_VISITOR_COOKIE))
    if verified:
        request.state.visitor_id = verified
        request.state.visitor_new_cookie = None
        return verified, None
    new_owner = f"v_{secrets.token_hex(10)}"
    signed = _sign_visitor_id(new_owner)
    request.state.visitor_id = new_owner
    request.state.visitor_new_cookie = signed
    return new_owner, signed


def attach_visitor_cookie(request: Request, response: Response) -> None:
    """Set the signed HttpOnly visitor cookie on response if a fresh visitor ID was minted."""
    new_cookie = getattr(request.state, "visitor_new_cookie", None)
    if not new_cookie:
        return
    response.set_cookie(
        _VISITOR_COOKIE,
        new_cookie,
        max_age=_VISITOR_MAX_AGE,
        path="/",
        httponly=True,
        secure=request.url.scheme == "https",
        samesite="lax",
    )


def resolve_owner_scope(request: Request | None) -> str | None:
    """
    Return the isolated visitor `owner_id` in public demo mode for non-admin visitors.
    Returns `None` (full workspace visibility) for authenticated admins and local single-user dev.
    """
    if request is None or not _public_demo_access():
        return None
    token, _ = _credential(request)
    if _valid_session(token) or _local_dev_access(request) or _has_admin_token(request):
        return None
    owner_id, _ = ensure_visitor_identity(request)
    return owner_id


def call_scoped(fn, *args, owner_id: str | None = None, **kwargs):
    """Invoke a db helper, forwarding `owner_id` only when visitor isolation is active."""
    if owner_id is not None:
        kwargs["owner_id"] = owner_id
    return fn(*args, **kwargs)
_sessions: dict[str, float] = {}
_session_lock = threading.Lock()
_public_routes = {
    ("GET", "/api/health"),
    ("GET", "/api/auth/status"),
    ("POST", "/api/auth/login"),
    ("POST", "/api/auth/logout"),
}
_ADMIN_ONLY_PREFIXES = (
    "/api/config/mode",
    "/api/config/supervisor-mode",
    "/api/config/remote-url/register",
    "/api/config/local-cpu",
    "/api/config/agents",
    "/api/remote/switch-mode",
    "/api/cache/clear",
    "/api/logs",
    "/api/diagnostics",
    "/api/documents/reindex",
    "/api/documents/rebuild",
    "/api/documents/batch-delete",
)
_ADMIN_ONLY_EXACT_METHODS = {
    ("POST", "/api/config/remote-url"),
}


def _public_demo_access() -> bool:
    """Opt-in passwordless demo mode, active ONLY when explicitly enabled and no password is set."""
    return bool(AUTH_PUBLIC_DEMO_MODE) and not bool(AUTH_SECRET_PASSWORD)


def _has_admin_token(request: Request) -> bool:
    expected = (AUTH_ADMIN_TOKEN or "").strip()
    if not expected:
        return False
    token, bearer = _credential(request)
    if bearer and token and secrets.compare_digest(token.encode("utf-8"), expected.encode("utf-8")):
        return True
    header_tok = (request.headers.get("x-admin-token") or "").strip()
    if header_tok and secrets.compare_digest(header_tok.encode("utf-8"), expected.encode("utf-8")):
        return True
    return False


def _is_admin_only_route(method: str, path: str) -> bool:
    if (method, path) in _ADMIN_ONLY_EXACT_METHODS:
        return True
    if any(path == prefix or path.startswith(prefix + "/") for prefix in _ADMIN_ONLY_PREFIXES):
        return True
    if method == "DELETE" and (path == "/api/runs" or path.startswith("/api/runs/") or path.startswith("/api/documents/")):
        return True
    return False


class LoginRequest(BaseModel):
    password: str = ""


def _is_loopback(host: str | None) -> bool:
    if not host:
        return False
    if host.lower() == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def _local_dev_access(request: Request) -> bool:
    return (
        AUTH_DEV_MODE
        and not AUTH_SECRET_PASSWORD
        and request.client is not None
        and _is_loopback(request.client.host)
        and _is_loopback(request.url.hostname)
    )


def _credential(request: Request) -> tuple[str | None, bool]:
    header = request.headers.get("authorization")
    if header is None:
        return request.cookies.get(_COOKIE), False
    scheme, _, token = header.partition(" ")
    return (token.strip() or None, True) if scheme.lower() == "bearer" else (None, True)


def _valid_session(token: str | None) -> bool:
    if not token:
        return False
    with _session_lock:
        expiry = _sessions.get(token)
        if expiry is None:
            return False
        if expiry <= time.monotonic():
            _sessions.pop(token)
            return False
        return True


def _same_origin(request: Request) -> bool:
    origin = request.headers.get("origin")
    return not origin or origin == f"{request.url.scheme}://{request.url.netloc}"


def check_api_access(request: Request) -> Response | None:
    path = request.url.path
    method = request.method
    if (method, path) in _public_routes:
        return None
    if method == "OPTIONS" and request.headers.get("origin") and request.headers.get("access-control-request-method"):
        return None

    token, bearer = _credential(request)
    valid = _valid_session(token)
    local_dev = _local_dev_access(request)
    admin_tok = _has_admin_token(request)
    public_demo = _public_demo_access()

    if not valid and not local_dev and not admin_tok:
        if public_demo:
            if _is_admin_only_route(method, path):
                return JSONResponse(
                    {"detail": "Admin credentials required for this operation in public demo mode."},
                    status_code=403,
                )
        else:
            return JSONResponse(
                {"detail": "Workspace authentication required."},
                status_code=401,
                headers={"WWW-Authenticate": "Bearer"},
            )

    if not (valid and bearer) and not admin_tok and method not in {"GET", "HEAD", "OPTIONS"} and not _same_origin(request):
        return JSONResponse({"detail": "Cross-origin workspace writes are forbidden."}, status_code=403)
    return None


@router.get("/status")
def auth_status(request: Request):
    local_dev = _local_dev_access(request)
    public_demo = _public_demo_access()
    valid_sess = _valid_session(_credential(request)[0])
    admin_tok = _has_admin_token(request)
    authenticated = local_dev or valid_sess or admin_tok or public_demo
    admin_access = bool(local_dev or valid_sess or admin_tok)
    return {
        "authenticated": authenticated,
        "configured": bool(AUTH_SECRET_PASSWORD) or local_dev or public_demo,
        "write_access": authenticated,
        "mode": settings.EXECUTION_MODE if authenticated else None,
        "dev_mode": local_dev,
        "public_demo_mode": public_demo,
        "admin_access": admin_access,
    }


@router.post("/login")
def auth_login(request: Request, response: Response, req: LoginRequest | None = None):
    if not _same_origin(request):
        raise HTTPException(status_code=403, detail="Cross-origin login is forbidden.")
    if not AUTH_SECRET_PASSWORD:
        raise HTTPException(status_code=503, detail="Workspace password is not configured.")
    password = req.password if req else ""
    if not secrets.compare_digest(password.encode("utf-8"), AUTH_SECRET_PASSWORD.encode("utf-8")):
        raise HTTPException(status_code=401, detail="Invalid authentication credentials.")

    token = secrets.token_urlsafe(32)
    now = time.monotonic()
    previous, _ = _credential(request)
    with _session_lock:
        for expired in [key for key, expiry in _sessions.items() if expiry <= now]:
            _sessions.pop(expired)
        if previous:
            _sessions.pop(previous, None)
        _sessions[token] = now + _SESSION_SECONDS
    response.set_cookie(
        _COOKIE, token, max_age=_SESSION_SECONDS, path="/api",
        httponly=True, secure=request.url.scheme == "https", samesite="strict",
    )
    return {"authenticated": True, "token": token, "write_access": True, "dev_mode": False}


@router.post("/logout")
def auth_logout(request: Request, response: Response):
    if not _same_origin(request):
        raise HTTPException(status_code=403, detail="Cross-origin logout is forbidden.")
    token, _ = _credential(request)
    with _session_lock:
        for value in (token, request.cookies.get(_COOKIE)):
            if value:
                _sessions.pop(value, None)
    response.delete_cookie(
        _COOKIE, path="/api", httponly=True, samesite="strict",
        secure=request.url.scheme == "https",
    )
    return {"authenticated": False}
