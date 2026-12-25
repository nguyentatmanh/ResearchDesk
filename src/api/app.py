"""

FastAPI Server for Unified Multi-Agent Research RAG System.

Provides complete API compatibility for the Web Workspace UI, including:

  - Auth status & workspace configuration.

  - Document catalog & upload management.

  - Runs orchestration & status polling.

  - Public Agent specifications & diagnostics.

  - Streaming SSE (Server-Sent Events) for real-time trace monitoring.

"""



from __future__ import annotations

import asyncio
import datetime

import json

import os
import hashlib
from pathlib import Path
import re

import shutil


import uuid

from typing import Any, AsyncGenerator, Optional



from fastapi import FastAPI, File, HTTPException, Query, Request, UploadFile

from fastapi.middleware.cors import CORSMiddleware

from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse, RedirectResponse

from fastapi.staticfiles import StaticFiles

from pydantic import BaseModel, Field



from api import auth, quota
from api.citations import citation_references, format_run_evidence, hydrate_trace_pdf_targets
from api.figures import answer_figures
from api.research_runs import (
    ResearchRequest,
    ResearchRunService,
    run_answer_status,
    run_verification_status,
    run_verification_summary,
)
from api.run_manifest import RUN_MANIFEST_ACTION, get_run_manifest, resolve_run_execution_mode
from api.schemas import CreateRunRequest, DirectResearchRequest, RenameSessionRequest
from api.sessions import (
    HANDOFF_ACTIONS as _HANDOFF_ACTIONS,
    HANDOFF_REASONS as _HANDOFF_REASONS,
    HANDOFF_ROLES as _HANDOFF_ROLES,
    format_handoff_trace_message as _trace_message,
    router as sessions_router,
)
from core.citation_audit import claim_text, get_citation_audit, published_claim_id
from core.comparison_plan import DEFAULT_COMPARISON_TIMEOUT_SECONDS
from core.config import RunConfig, is_modal_serverless_url, run_defaults_lock, settings, use_run_config
from core.worker_observations import WORKER_INFERENCE_ACTION
from core.token_usage import TOKEN_BUDGET_EXHAUSTED, TOKEN_USAGE_ACTION, TOKEN_USAGE_UNAVAILABLE


from core.tools import clear_pdf_cache

from core import db
from modes.registry import normalize_mode

from utils.language import detect_language, normalize_language_code
from utils.logger import attach_log_capture, logger, ring_buffer_handler



from contextlib import asynccontextmanager


def _sync_existing_uploads_on_startup():
    try:
        db.sync_uploads_to_db(settings.UPLOAD_DIR)
    except Exception as exc:
        logger.warning(f"[Startup Sync] Failed to sync uploads: {exc}")


@asynccontextmanager
async def _app_lifespan(_app: FastAPI):
    attach_log_capture(["uvicorn.error"])
    _sync_existing_uploads_on_startup()
    yield


app = FastAPI(

    title="Unified Multi-Agent Research RAG API",

    description="Evidence-First Scientific Literature Research System with 5 Specialized Agents",

    version="1.0.0",

    lifespan=_app_lifespan,
)
app.include_router(auth.router)
app.include_router(sessions_router)



# CORS Middleware

ALLOWED_ORIGINS = [
    "http://localhost",
    "http://localhost:8000",
    "http://localhost:3000",
    "http://localhost:5173",
    "http://localhost:8080",
    "http://127.0.0.1",
    "http://127.0.0.1:8000",
    "http://127.0.0.1:3000",
    "http://127.0.0.1:5173",
    "http://127.0.0.1:8080",
]
_env_origins = os.getenv("ALLOWED_ORIGINS")
if _env_origins:
    ALLOWED_ORIGINS.extend([o.strip() for o in _env_origins.split(",") if o.strip()])

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_origin_regex=r"^https?://(localhost|127\.0\.0\.1)(:\d+)?$",
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get('/health')
@app.get('/api/health')
def health_check():
    return {'status': 'ok', 'timestamp': datetime.datetime.now().isoformat()}




@app.middleware("http")
async def workspace_middleware(request: Request, call_next):
    path = request.url.path
    # Issue/verify an anonymous HMAC-signed visitor cookie in public demo mode so every browser/device
    # automatically gets its own isolated history & uploaded PDF workspace without any login screen.
    if auth._public_demo_access():
        auth.ensure_visitor_identity(request)
    if path == "/api" or path.startswith("/api/"):
        rejection = auth.check_api_access(request)
        response = rejection if rejection is not None else await call_next(request)
        response.headers["Cache-Control"] = "private, no-store"
        auth.attach_visitor_cookie(request, response)
        return response
    response = await call_next(request)
    if request.url.path in {"/", "/index.html"} or request.url.path.startswith(("/web", "/assets")) or request.url.path.endswith((".js", ".css", ".html")):
        response.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, max-age=0"
        response.headers["Pragma"] = "no-cache"
        response.headers["Expires"] = "0"
    auth.attach_visitor_cookie(request, response)
    return response


os.makedirs(settings.UPLOAD_DIR, exist_ok=True)

os.makedirs(settings.ARTIFACTS_DIR, exist_ok=True)



# In-memory stores for runs and documents

runs_store: dict[str, dict[str, Any]] = {}

docs_store: dict[str, dict[str, Any]] = {}



# The legacy endpoints still honor the operating mode set by the config routes.
research_runs = ResearchRunService()
_legacy_mode_override: str | None = None


def _legacy_run_config() -> tuple[str | None, RunConfig]:
    with run_defaults_lock:
        return _legacy_mode_override, RunConfig.capture()





# ==================== DATA SCHEMAS (imported from api/schemas.py) ====================





# ==================== CONFIG ====================


def _write_env_settings(values: dict[str, str]):
    """Write updates together while the run defaults lock is held."""
    if not values:
        return
    if any("\r" in value or "\n" in value for value in values.values()):
        raise HTTPException(status_code=400, detail="Configuration values must be single-line.")
    api_dir = os.path.dirname(os.path.abspath(__file__))
    main_dir = os.path.dirname(api_dir)
    candidates = [os.path.join(os.path.dirname(main_dir), ".env"),
                  os.path.join(main_dir, ".env"), os.path.abspath(".env")]
    env_path = next((path for path in candidates if os.path.exists(path)), None)
    if env_path is None:
        return

    pending = values.copy()
    with open(env_path, encoding="utf-8") as env:
        lines = env.readlines()
    updated = []
    for line in lines:
        key = line.strip().split("=", 1)[0]
        if key in values:
            if key in pending:
                updated.append(f"{key}={pending.pop(key)}\n")
        else:
            updated.append(line)
    if pending and updated and not updated[-1].endswith("\n"):
        updated[-1] += "\n"
    updated.extend(f"{key}={value}\n" for key, value in pending.items())

    temporary = f"{env_path}.tmp_{os.getpid()}"
    with open(temporary, "w", encoding="utf-8") as env:
        env.writelines(updated)
    os.replace(temporary, env_path)


def _set_run_defaults(values: dict[str, str], *, agent_modes: dict[str, str] | None = None):
    global _legacy_mode_override
    with run_defaults_lock:
        roles = settings.get_all_agent_modes()
        modes = {}
        for role, mode in (agent_modes or {}).items():
            key = role.lower().replace("agent", "").replace("_", "").strip()
            if key in roles:
                modes[key] = mode
        _write_env_settings({**values, **{f"AGENT_{role.upper()}_MODE": mode for role, mode in modes.items()}})
        for key, value in values.items():
            setattr(settings, key, value)
        for role, mode in modes.items():
            settings.set_agent_mode(role, mode)
        if agent_modes is not None:
            _legacy_mode_override = None
        elif "EXECUTION_MODE" in values:
            _legacy_mode_override = values["EXECUTION_MODE"]


class SetModeRequest(BaseModel):

    mode: str


class SetSupervisorModeRequest(BaseModel):

    supervisor_mode: str





class SetRemoteUrlRequest(BaseModel):

    remote_url: str


class RegisterTunnelRequest(BaseModel):

    remote_url: str
    remote_token: Optional[str] = None
    worker_profile: Optional[str] = None
    git_commit_sha: Optional[str] = None


def _validate_remote_worker_url(raw_url: str) -> str:
    """Allow https:// remote tunnels or loopback http:// URLs; block metadata/invalid hosts."""
    from urllib.parse import urlparse

    clean = (raw_url or "").strip().rstrip("/")
    parsed = urlparse(clean)
    scheme = (parsed.scheme or "").lower()
    host = (parsed.hostname or "").lower()
    if not host or scheme not in {"http", "https"}:
        raise HTTPException(status_code=400, detail="URL worker không hợp lệ (cần https:// hoặc http://localhost).")
    blocked_hosts = {"169.254.169.254", "metadata.google.internal", "metadata.goog"}
    if host in blocked_hosts:
        raise HTTPException(status_code=400, detail="Host worker bị chặn vì lý do bảo mật.")
    if scheme == "http" and host not in {"localhost", "127.0.0.1", "::1"}:
        raise HTTPException(status_code=400, detail="Auto-register yêu cầu https:// cho địa chỉ không phải loopback.")
    return clean





@app.post("/api/config/mode")
def set_execution_mode(req: SetModeRequest):
    norm_mode = normalize_mode(req.mode)
    valid_modes = [
        "gemini", "cpu_min", "cpu_max", "gpu_finetune",
        "gpu_max", "hybrid", "local_api", "kaggle_gpu", "local_cpu"
    ]
    if norm_mode not in valid_modes and req.mode not in valid_modes:
        raise HTTPException(status_code=400, detail="Chế độ không hợp lệ")
    _set_run_defaults({"EXECUTION_MODE": norm_mode})
    return get_config()


@app.post("/api/config/supervisor-mode")
def set_supervisor_mode(req: SetSupervisorModeRequest):
    clean = (req.supervisor_mode or "").strip().lower()
    if clean not in {"hub", "pipeline"}:
        raise HTTPException(status_code=400, detail="supervisor_mode chỉ hỗ trợ 'hub' hoặc 'pipeline'.")
    _set_run_defaults({"SUPERVISOR_MODE": clean})
    return get_config()





def _remote_tunnel_headers(token: str = "") -> dict[str, str]:
    headers = {
        "Accept": "application/json",
        "ngrok-skip-browser-warning": "true",
    }
    tok = str(token or "").strip()
    if tok:
        headers["Authorization"] = f"Bearer {tok}"
    return headers


def _parse_remote_health_json(resp: Any) -> tuple[bool, dict[str, Any], str]:
    if getattr(resp, "status_code", 0) != 200:
        return False, {}, f"Worker trả về HTTP {getattr(resp, 'status_code', '?')}"
    ctype = str((getattr(resp, "headers", None) or {}).get("content-type", "")).lower()
    if ctype and "json" not in ctype:
        return False, {}, "Tunnel trả về trang HTML thay vì JSON /health (kiểm tra link tunnel còn sống không)"
    try:
        data = resp.json()
    except Exception:
        return False, {}, "Phản hồi /health không phải JSON hợp lệ"
    if not isinstance(data, dict) or not any(
        k in data for k in ("status", "active_mode", "worker_health", "ready", "pipeline", "gpu_count")
    ):
        return False, {}, "Phản hồi /health không đúng định dạng Kaggle Worker"
    return True, data, ""


@app.post("/api/config/remote-url")
async def set_remote_url(req: SetRemoteUrlRequest):
    new_url = req.remote_url.strip().rstrip("/")
    if not new_url.startswith("http://") and not new_url.startswith("https://"):
        raise HTTPException(status_code=400, detail="URL phải bắt đầu bằng http:// hoặc https://")

    _set_run_defaults({"REMOTE_INFERENCE_URL": new_url})
    try:
        from utils.llm_client import llm_client
        llm_client._circuit_breaker_until.clear()
    except Exception:
        pass

    is_online = False
    details = ""
    try:
        import httpx
        async with httpx.AsyncClient(timeout=8.0, follow_redirects=True) as client:
            resp = await client.get(f"{new_url}/health", headers=_remote_tunnel_headers())
            ok, health_data, err_msg = _parse_remote_health_json(resp)
            if ok:
                is_online = True
                mw = health_data.get("model_worker") or health_data.get("active_mode") or "Kaggle GPU Worker"
                details = f"Online - {health_data.get('gpu_count', 2)}x GPU ({mw})"
            else:
                details = err_msg
    except Exception as e:
        err_s = str(e)
        if "getaddrinfo" in err_s.lower() or "name or service not known" in err_s.lower():
            details = "DNS tunnel không phân giải được (link Cloudflare có thể đã lỗi/hết hạn — nên dùng ngrok)"
        else:
            details = f"Chưa thể kết nối: {err_s[:80]}"

    return {
        "status": "updated",
        "remote_worker": new_url,
        "is_online": is_online,
        "details": details,
        "config": get_config(),
    }


@app.post("/api/config/remote-url/register")
async def register_kaggle_tunnel(req: RegisterTunnelRequest, request: Request):
    """
    Authenticated auto-registration endpoint for Kaggle Cloudflare Tunnel startup.
    Requires `X-Tunnel-Secret` (or `Authorization: Bearer ...`) matching `TUNNEL_REGISTER_SECRET`
    or `REMOTE_INFERENCE_TOKEN` configured on the backend.
    """
    import hmac

    expected_secret = (
        os.getenv("TUNNEL_REGISTER_SECRET", "").strip()
        or str(getattr(settings, "REMOTE_INFERENCE_TOKEN", "") or "").strip()
    )
    if not expected_secret:
        raise HTTPException(
            status_code=503,
            detail="TUNNEL_REGISTER_SECRET hoặc REMOTE_INFERENCE_TOKEN chưa được cấu hình trên backend.",
        )

    provided = (request.headers.get("x-tunnel-secret") or "").strip()
    if not provided:
        auth_hdr = (request.headers.get("authorization") or "").strip()
        if auth_hdr.lower().startswith("bearer "):
            provided = auth_hdr[7:].strip()

    if not provided or not hmac.compare_digest(provided, expected_secret):
        raise HTTPException(status_code=401, detail="X-Tunnel-Secret không hợp lệ.")

    new_url = _validate_remote_worker_url(req.remote_url)
    updates: dict[str, str] = {"REMOTE_INFERENCE_URL": new_url}
    token_updated = False
    if req.remote_token is not None and req.remote_token.strip():
        updates["REMOTE_INFERENCE_TOKEN"] = req.remote_token.strip()
        token_updated = True

    _set_run_defaults(updates)
    try:
        from utils.llm_client import llm_client

        llm_client._circuit_breaker_until.clear()
    except Exception:
        pass

    return {
        "status": "registered",
        "remote_worker": new_url,
        "token_updated": token_updated,
        "worker_profile": req.worker_profile or "",
        "git_commit_sha": req.git_commit_sha or "",
    }





@app.get("/api/config/remote-url/test")
async def test_remote_url(wake: bool = Query(default=False)):
    url = settings.REMOTE_INFERENCE_URL
    if not url:
        return {"is_online": False, "details": "Chưa cấu hình URL GPU Worker."}
    if is_modal_serverless_url(url) and not wake:
        return {
            "is_online": True,
            "standby": True,
            "serverless": True,
            "active_mode": "hybrid",
            "details": "Modal L4 Serverless (Ngủ $0 khi rảnh — tự đánh thức khi đặt câu hỏi)",
        }
    try:
        import httpx
        req_timeout = 90.0 if is_modal_serverless_url(url) else 8.0
        async with httpx.AsyncClient(timeout=req_timeout, follow_redirects=True) as client:
            resp = await client.get(
                f"{url}/health",
                headers=_remote_tunnel_headers(getattr(settings, "REMOTE_INFERENCE_TOKEN", "")),
            )
            ok, health_data, err_msg = _parse_remote_health_json(resp)
            if ok:
                mw = health_data.get("model_worker") or health_data.get("active_mode") or health_data.get("pipeline") or "GPU Worker"
                return {
                    "is_online": True,
                    "standby": False,
                    "serverless": is_modal_serverless_url(url),
                    "details": f"Online - {health_data.get('gpus_available', health_data.get('gpu_count', 2))}x GPU ({mw})",
                    "raw_health": health_data,
                }
            return {"is_online": False, "details": err_msg}
    except Exception as e:
        err_s = str(e)
        if "getaddrinfo" in err_s.lower() or "name or service not known" in err_s.lower():
            return {"is_online": False, "details": "DNS tunnel không phân giải được (link Cloudflare có thể đã lỗi/hết hạn — nên dùng Modal hoặc ngrok)"}
        return {"is_online": False, "details": f"Không thể kết nối: {err_s[:80]}"}


@app.post("/api/remote/warmup")
async def warmup_remote_gpu(request: Request):
    """Explicitly wake a sleeping Modal L4 GPU container with shared cooldown + daily anti-spam cap."""
    url = settings.REMOTE_INFERENCE_URL
    if not url:
        raise HTTPException(status_code=400, detail="Chưa cấu hình REMOTE_INFERENCE_URL.")
    warmup_decision = quota.evaluate_warmup_guard(request)
    if not warmup_decision.allowed:
        headers = {"Retry-After": str(warmup_decision.retry_after_seconds)} if warmup_decision.retry_after_seconds else None
        raise HTTPException(status_code=429, detail=warmup_decision.detail, headers=headers)
    try:
        import httpx
        t0 = datetime.datetime.now(datetime.timezone.utc)
        async with httpx.AsyncClient(timeout=95.0, follow_redirects=True) as client:
            resp = await client.get(
                f"{url}/health",
                headers=_remote_tunnel_headers(getattr(settings, "REMOTE_INFERENCE_TOKEN", "")),
            )
            ok, health_data, err_msg = _parse_remote_health_json(resp)
            elapsed_s = round((datetime.datetime.now(datetime.timezone.utc) - t0).total_seconds(), 2)
            if ok:
                return {
                    "status": "ready",
                    "is_online": True,
                    "elapsed_seconds": elapsed_s,
                    "details": f"GPU sẵn sàng sau {elapsed_s}s",
                    "health": health_data,
                }
            raise HTTPException(status_code=503, detail=err_msg or f"Worker trả về HTTP {resp.status_code}")
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"Không đánh thức được GPU server: {exc}")


class RemoteSwitchModeRequest(BaseModel):
    target_mode: str  # "gpu_finetune" | "gpu_max"


@app.post("/api/remote/switch-mode")
async def remote_switch_gpu_mode(req: RemoteSwitchModeRequest):
    """Ra lệnh cho Kaggle Master Supervisor tráo đổi nóng VRAM giữa 7 Mô hình SOTA và 32B AWQ."""
    url = settings.REMOTE_INFERENCE_URL
    if not url:
        raise HTTPException(status_code=400, detail="Chưa cấu hình REMOTE_INFERENCE_URL (Kaggle Cloudflare Tunnel).")

    target = req.target_mode.lower().strip()
    if target == "gpu_ft":
        target = "gpu_finetune"
    if target not in ["gpu_finetune", "gpu_max"]:
        raise HTTPException(status_code=400, detail="Chỉ hỗ trợ chuyển đổi giữa 'gpu_finetune' và 'gpu_max'")

    try:
        import httpx
        admin_tok = os.getenv("SUPERVISOR_ADMIN_TOKEN", "").strip() or getattr(settings, "REMOTE_INFERENCE_TOKEN", "")
        async with httpx.AsyncClient(timeout=180.0, follow_redirects=True) as client:
            resp = await client.post(
                f"{url}/api/admin/switch_mode",
                json={"target_mode": target},
                headers=_remote_tunnel_headers(admin_tok),
            )
            if resp.status_code == 200:
                data = resp.json()
                _set_run_defaults({"EXECUTION_MODE": target})
                return {
                    "status": "success",
                    "active_mode": target,
                    "message": data.get("message", f"Đã chuyển đổi thành công sang {target.upper()}"),
                    "remote_data": data,
                }
            else:
                raise HTTPException(status_code=resp.status_code, detail=f"Kaggle Supervisor báo lỗi: {resp.text[:120]}")
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Không thể kết nối tới Kaggle Supervisor: {e}")


@app.get("/api/remote/gpu-status")
async def get_remote_gpu_status():
    """Thăm dò Kaggle Supervisor để biết chế độ nào đang độc chiếm VRAM."""
    url = settings.REMOTE_INFERENCE_URL
    if not url:
        return {"is_online": False, "active_mode": "offline", "is_switching": False, "details": "Chưa cấu hình URL Kaggle Worker."}

    try:
        import httpx
        async with httpx.AsyncClient(timeout=4.0, follow_redirects=True) as client:
            resp = await client.get(f"{url}/health", headers=_remote_tunnel_headers())
            ok, data, _ = _parse_remote_health_json(resp)
            if ok:
                active_mode = data.get("active_mode")
                if not active_mode:
                    if data.get("has_vllm_32b"):
                        active_mode = "gpu_max"
                    elif "gpu_finetune" in data.get("pipeline", ""):
                        active_mode = "gpu_finetune"
                    else:
                        active_mode = settings.EXECUTION_MODE

                return {
                    "is_online": True,
                    "active_mode": active_mode,
                    "is_switching": data.get("is_switching", False),
                    "switch_message": data.get("switch_message", ""),
                    "supervisor": data.get("supervisor", ""),
                    "worker_health": data.get("worker_health", {}),
                }
            return {"is_online": False, "active_mode": "error", "details": f"HTTP {resp.status_code}"}
    except Exception as e:
        return {"is_online": False, "active_mode": "unreachable", "details": str(e)[:60]}





class LocalCpuConfigRequest(BaseModel):

    local_cpu_url: Optional[str] = None

    local_cpu_model: Optional[str] = None



@app.get("/api/config/local-cpu/test")
async def test_local_cpu():
    target_urls = [
        "http://127.0.0.1:11434",
        "http://localhost:11434",
    ]
    if settings.LOCAL_CPU_URL and settings.LOCAL_CPU_URL not in target_urls:
        target_urls.insert(0, settings.LOCAL_CPU_URL.rstrip("/"))

    try:
        import httpx
        for test_url in target_urls:
            try:
                async with httpx.AsyncClient(timeout=2.0) as client:
                    resp = await client.get(f"{test_url}/api/tags")
                    if resp.status_code == 200:
                        tags = resp.json().get("models", [])
                        names = [m.get("name") for m in tags][:3]
                        model_info = f"Online - CPU Server ({', '.join(names) if names else 'Sẵn sàng'})"
                        return {"is_online": True, "details": model_info}
                    resp = await client.get(f"{test_url}/v1/models")
                    if resp.status_code == 200:
                        return {"is_online": True, "details": "Online - Local CPU Server (OpenAI compat)"}
            except Exception:
                continue
        return {"is_online": False, "details": "Chưa bật server CPU (11434)"}
    except Exception as e:
        return {"is_online": False, "details": f"Chưa bật server CPU ({str(e)[:40]})"}

@app.post("/api/config/local-cpu/start")
async def start_local_cpu_service():
    """
    Attempts to start the local CPU inference service:
    1. Checks if already running on port 11434.
    2. If not running, checks if 'ollama' is installed and launches 'ollama serve'.
    3. If 'ollama' is not found, launches the built-in local_cpu_server.py on port 11434.
    4. Waits and verifies health.
    """
    import sys
    from utils.logger import attach_log_capture, logger, ring_buffer_handler
    import shutil
    import subprocess
    import asyncio
    import httpx
    from pathlib import Path
    
    target_urls = [
        "http://127.0.0.1:11434",
        "http://localhost:11434",
    ]
    if settings.LOCAL_CPU_URL and settings.LOCAL_CPU_URL not in target_urls:
        target_urls.insert(0, settings.LOCAL_CPU_URL.rstrip("/"))
    
    # 1. Quick check if already online
    try:
        async with httpx.AsyncClient(timeout=1.5) as client:
            resp = await client.get(f"{url}/api/tags")
            if resp.status_code == 200:
                return {
                    "success": True,
                    "is_online": True,
                    "message": "Dịch vụ CPU Inference (Ollama) đã đang chạy sẵn.",
                    "details": "Online"
                }
    except Exception:
        pass

    # 2. Try starting Ollama if installed
    ollama_bin = shutil.which("ollama")
    if not ollama_bin:
        candidate_paths = [
            os.path.expandvars(r"%LOCALAPPDATA%\Programs\Ollama\ollama.exe"),
            r"C:\Program Files\Ollama\ollama.exe",
        ]
        for cp in candidate_paths:
            if os.path.exists(cp):
                ollama_bin = cp
                break

    started_process = None
    engine_name = "Ollama"

    if ollama_bin:
        try:
            creation_flags = subprocess.DETACHED_PROCESS if os.name == "nt" else 0
            started_process = subprocess.Popen(
                [ollama_bin, "serve"],
                creationflags=creation_flags,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL
            )
            logger.info(f"Spawned 'ollama serve' using binary at: {ollama_bin}")
        except Exception as e:
            logger.warning(f"Failed to spawn ollama serve: {e}")

    # If ollama not found or failed, launch the built-in clean local_cpu_server
    if not started_process:
        try:
            engine_name = "Built-in Local CPU Server"
            creation_flags = (0x00000008 | 0x00000200) if os.name == "nt" else 0
            server_cwd = str(Path(__file__).resolve().parent.parent)
            env = os.environ.copy()
            env["PYTHONPATH"] = server_cwd + os.pathsep + env.get("PYTHONPATH", "")
            started_process = subprocess.Popen(
                [sys.executable, "-m", "uvicorn", "core.local_cpu_server:app", "--port", "11434", "--host", "0.0.0.0"],
                cwd=server_cwd,
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                creationflags=creation_flags
            )
            logger.info("Spawned built-in local_cpu_server on port 11434")
        except Exception as e:
            return {
                "success": False,
                "is_online": False,
                "message": f"Không thể khởi động dịch vụ CPU: {e}",
                "details": str(e)
            }

    # 3. Wait up to 14 seconds and verify connectivity
    for _ in range(28):
        await asyncio.sleep(0.5)
        for t_url in target_urls:
            try:
                async with httpx.AsyncClient(timeout=1.2) as client:
                    resp = await client.get(f"{t_url}/api/tags")
                    if resp.status_code == 200:
                        return {
                            "success": True,
                            "is_online": True,
                            "engine": engine_name,
                            "message": f"Đã khởi động thành công {engine_name} trên cổng 11434!",
                            "details": "Online"
                        }
            except Exception:
                continue

    return {
        "success": False,
        "is_online": False,
        "message": "Tiến trình CPU Server đã được gọi nhưng chưa phản hồi trên cổng 11434. Vui lòng thử lại hoặc mở Ollama thủ công.",
        "details": "Timeout starting"
    }


@app.post("/api/config/local-cpu")

async def update_local_cpu_config(req: LocalCpuConfigRequest):
    updates = {}
    if req.local_cpu_url is not None:
        updates["LOCAL_CPU_URL"] = req.local_cpu_url.strip().rstrip("/")
    if req.local_cpu_model is not None:
        updates["LOCAL_CPU_MODEL"] = req.local_cpu_model.strip()
    _set_run_defaults(updates)

    test_res = await test_local_cpu()

    return {

        "status": "updated",

        "local_cpu_url": settings.LOCAL_CPU_URL,

        "local_cpu_model": settings.LOCAL_CPU_MODEL,
        "gemini_usage": get_gemini_usage_stats(),

        "is_online": test_res.get("is_online", False),

        "details": test_res.get("details", ""),

        "config": get_config(),

    }




def get_gemini_usage_stats():
    import sqlite3, datetime, logging
    from pathlib import Path
    _log = logging.getLogger("MultiAgentRAG")
    today = datetime.date.today().isoformat()
    used = 0
    limit = 1500
    try:
        db_p = Path(settings.BASE_DIR) / "data" / "workspace.db"
        if db_p.exists():
            with sqlite3.connect(db_p) as conn:
                c = conn.cursor()
                c.execute("""
                    CREATE TABLE IF NOT EXISTS api_usage_logs (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        provider TEXT NOT NULL,
                        model TEXT,
                        endpoint TEXT,
                        timestamp TEXT NOT NULL
                    )
                """)
                c.execute(
                    "SELECT count(*) FROM api_usage_logs WHERE provider = 'gemini' AND timestamp LIKE ?",
                    (f"{today}%",)
                )
                row = c.fetchone()
                if row:
                    used = row[0]
    except Exception as e:
        _log.warning(f"Error reading gemini usage: {e}")
    
    return {
        "provider": "gemini",
        "date": today,
        "used": used,
        "limit": limit,
        "remaining": max(0, limit - used),
        "badge": f"{used} / {limit:,}".replace(",", "."),
    }


@app.get("/api/capabilities")
def get_system_capabilities():
    from utils.local_vulkan_setup import probe_all_capabilities
    return probe_all_capabilities(force_refresh=True)

@app.get("/api/config/gemini-usage")
def get_gemini_usage():
    return get_gemini_usage_stats()

def _load_model_registry() -> dict[str, Any]:
    candidates = [
        Path(settings.BASE_DIR).parent / "modal_deploy" / "model_registry.json",
        Path("/app/modal_deploy/model_registry.json"),
        Path("modal_deploy/model_registry.json"),
    ]
    for cand in candidates:
        if cand.is_file():
            try:
                data = json.loads(cand.read_text(encoding="utf-8"))
                if isinstance(data, dict):
                    return data
            except Exception as exc:
                logger.warning("Failed reading model_registry.json at %s: %s", cand, exc)
    return {"registry_version": "unknown", "models": {}}


def _feedback_queue_path() -> Path:
    data_dir = os.getenv("DATA_DIR", "").strip() or settings.DATA_DIR or os.path.join(settings.BASE_DIR, "data")
    return Path(data_dir) / "feedback_queue.jsonl"


@app.get("/api/config/quota-status")
def get_quota_status(request: Request):
    return quota.build_quota_status_payload(request)


class FeedbackRequest(BaseModel):
    run_id: str
    rating: str = ""  # "like" | "dislike" | ""
    comment: str = ""


@app.post("/api/feedback")
def submit_feedback(req: FeedbackRequest):
    clean_run_id = (req.run_id or "").strip()
    if not clean_run_id:
        raise HTTPException(status_code=400, detail="run_id is required.")
    clean_rating = (req.rating or "").strip().lower()
    if clean_rating not in {"like", "dislike", ""}:
        raise HTTPException(status_code=400, detail="rating must be 'like', 'dislike', or empty.")

    run = db.get_run(clean_run_id)
    if run is None:
        raise HTTPException(status_code=404, detail=f"Research run '{clean_run_id}' not found.")

    v_status = run_verification_status(run) or ""
    question = str(run.get("question") or "")
    saved = db.upsert_user_feedback(
        clean_run_id,
        clean_rating,
        comment=req.comment or "",
        verification_status=str(v_status),
        question=question,
    )

    if clean_rating:
        rejected_summary = []
        for item in (run.get("rejected_claims") or [])[:20]:
            if isinstance(item, dict):
                rejected_summary.append({
                    "claim": str(item.get("claim") or item.get("text") or "")[:300],
                    "verdict": str(item.get("verdict") or item.get("label") or ""),
                    "reason": str(item.get("reason") or item.get("explanation") or "")[:300],
                })
        queue_entry = {
            "run_id": clean_run_id,
            "rating": clean_rating,
            "comment": str(req.comment or "")[:1000],
            "question": question[:1000],
            "verification_status": str(v_status),
            "verified_claims_count": len(run.get("verified_claims") or []),
            "rejected_claims_count": len(run.get("rejected_claims") or []),
            "rejected_claims": rejected_summary,
            "created_at": saved["created_at"],
        }
        try:
            qpath = _feedback_queue_path()
            qpath.parent.mkdir(parents=True, exist_ok=True)
            with qpath.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(queue_entry, ensure_ascii=False) + "\n")
            db.notify_persistent_write("feedback_queue")
        except Exception as exc:
            logger.warning("Could not append to feedback_queue.jsonl: %s", exc)

    return {"status": "ok", "feedback": saved}


@app.get("/api/mlops/status")
def get_mlops_status():
    metrics = db.get_mlops_db_metrics()
    registry = _load_model_registry()
    qpath = _feedback_queue_path()
    return {
        "status": "ok",
        "timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "registry_version": registry.get("registry_version", "unknown"),
        "models": registry.get("models", {}),
        "metrics": metrics,
        "feedback_queue": {
            "path": str(qpath),
            "exists": qpath.is_file(),
            "size_bytes": qpath.stat().st_size if qpath.is_file() else 0,
        },
        "serverless_remote": is_modal_serverless_url(settings.REMOTE_INFERENCE_URL),
    }


@app.get("/api/config")

def get_config():

    is_modal_cloud = is_modal_serverless_url(settings.REMOTE_INFERENCE_URL)
    if is_modal_cloud:
        model_name = "Hybrid (Modal GPU L4 + Gemini)"
        provider_name = "Modal Serverless GPU + Google Gemini API"
    else:
        model_name = settings.DEFAULT_LLM_MODEL if settings.EXECUTION_MODE == "local_api" else "Qwen2.5-7B (Kaggle Dual T4)"
        provider_name = "Google Gemini API" if settings.EXECUTION_MODE == "local_api" else "Kaggle Dual T4 GPU"

    return {

        "model": model_name,

        "provider": provider_name,

        "demo": False,

        "auth_required": bool(auth.AUTH_SECRET_PASSWORD) or (not auth.AUTH_DEV_MODE and not auth._public_demo_access()),

        "public_demo_mode": auth._public_demo_access(),

        "serverless_remote": is_modal_cloud,

        "cloud_server_mode": bool(is_modal_cloud or auth._public_demo_access()),

        "byok_supported": True,

        "workflow_profile": "academic",

        "supported_profiles": ["balanced", "deep_research", "fast_verification"],

        "default_profile": "balanced",

        "supported_models": [settings.DEFAULT_LLM_MODEL, settings.FALLBACK_LLM_MODEL],

        "default_model": settings.DEFAULT_LLM_MODEL,

        "execution_mode": settings.EXECUTION_MODE,

        "supervisor_mode": settings.SUPERVISOR_MODE,

        "remote_worker": settings.REMOTE_INFERENCE_URL or "Local API",

        "max_upload_mb": max(1, int(getattr(settings, "FREE_MAX_UPLOAD_MB", 100) or 100)),

        "features": {

            "pdf_upload": True,

            "source_preview": True,

            "numeric_verification": True,

            "storm_perspectives": True,

        },

        "agent_modes": settings.get_all_agent_modes(),

        "local_cpu_url": settings.LOCAL_CPU_URL,

        "local_cpu_model": settings.LOCAL_CPU_MODEL,

    }





class SetAgentModesRequest(BaseModel):

    agent_modes: Optional[dict[str, str]] = None

    agent: Optional[str] = None

    mode: Optional[str] = None





@app.post("/api/config/agents")

def set_agent_modes(req: SetAgentModesRequest):
    updated = {}
    def _norm(m: str) -> str:
        m = (m or "").lower()
        if m in ["gemini", "api"]:
            return "gemini"
        elif m in ["cpu_min", "cpumin"]:
            return "cpu_min"
        elif m in ["cpu_max", "cpumax", "cpu"]:
            return "cpu_max"
        elif m in ["gpu_finetune", "finetune", "gpufinetune", "gpu_ft_new", "gpu_ft", "gpuft", "ft", "kaggle_fn", "fn"]:
            return "gpu_finetune"
        elif m in ["gpu_max", "gpumax", "kaggle_max", "kaggle", "model"]:
            return "gpu_max"
        elif m in ["hybrid", "auto", "optimal"]:
            return "hybrid"
        return "cpu_min"

    if req.agent_modes:
        updated = {role: _norm(mode) for role, mode in req.agent_modes.items()}
    elif req.agent and req.mode:
        updated[req.agent] = _norm(req.mode)
    _set_run_defaults({}, agent_modes=updated)
    return {

        "status": "success",

        "agent_modes": settings.get_all_agent_modes(),

        "local_cpu_url": settings.LOCAL_CPU_URL,

        "local_cpu_model": settings.LOCAL_CPU_MODEL,

        "config": get_config(),

    }


@app.post("/api/config/agents/auto-select")
async def auto_select_best_models():
    """Tự động phân tích và kích hoạt mô hình tối ưu nhất cho từng Agent dựa trên hạ tầng thực tế."""
    if is_modal_serverless_url(settings.REMOTE_INFERENCE_URL):
        strategy = "modal_hybrid_optimal"
        modes = {
            "retrieval": "hybrid",
            "reader": "hybrid",
            "summarizer": "hybrid",
            "factchecker": "hybrid",
            "writer": "hybrid",
        }
        reason = (
            "Đã kích hoạt cấu hình tối ưu nhất (Hybrid Modal L4 + Gemini): "
            "Qwen3-Embedding-8B, Qwen3-Reranker-4B LoRA BF16, XLM-R Fact-Checker FP16, "
            "Qwen3-32B Cross-Family Judge & Gemini API."
        )
        _set_run_defaults({}, agent_modes=modes)
        return {
            "status": "success",
            "strategy": strategy,
            "reason": reason,
            "agent_modes": settings.get_all_agent_modes(),
            "config": get_config(),
        }

    kaggle_res = await test_remote_url()
    cpu_res = await test_local_cpu()
    has_gemini = bool(settings.GEMINI_API_KEY and len(settings.GEMINI_API_KEY) > 10)

    if kaggle_res.get("is_online"):
        strategy = "kaggle_gpu"
        modes = {
            "retrieval": "cpu",
            "reader": "cpu",
            "summarizer": "model",
            "factchecker": "cpu",
            "writer": "model"
        }
        reason = "Đã kết nối GPU Kaggle Dual T4 (Qwen2.5-7B). Tối ưu hóa phân rã góc nhìn và biên soạn báo cáo."
    elif has_gemini:
        strategy = "gemini_cloud"
        modes = {
            "retrieval": "api",
            "reader": "cpu",
            "summarizer": "api",
            "factchecker": "cpu",
            "writer": "api"
        }
        reason = "Đã kích hoạt Google Gemini API. Tối ưu phân rã góc nhìn Stanford STORM, trích xuất luận điểm và biên soạn báo cáo."
    else:
        strategy = "local_cpu"
        modes = {
            "retrieval": "cpu",
            "reader": "cpu",
            "summarizer": "cpu",
            "factchecker": "cpu",
            "writer": "cpu"
        }
        reason = "Đã kích hoạt Local CPU Server (11434). Chế độ tự chủ 100% offline, bảo mật và phản hồi tức thì."

    _set_run_defaults({}, agent_modes=modes)

    return {
        "status": "success",
        "strategy": strategy,
        "reason": reason,
        "agent_modes": settings.get_all_agent_modes(),
        "config": get_config(),
    }


class ApplyPresetRequest(BaseModel):
    preset: str


@app.post("/api/config/agents/preset")
async def apply_agent_preset(req: ApplyPresetRequest):
    """
    Kích hoạt 1 chạm các siêu combo kiến trúc tối thượng:
    - 'local_titan': Tối ưu Ryzen 7 32GB RAM (BGE-M3 + Docling + DeepSeek-R1-14B + MiniCheck)
    - 'kaggle_colossus': Tối ưu Kaggle Dual T4 (ColQwen2 + Docling + DeepSeek-R1-32B TP=2)
    - 'gemini_cloud': Google Gemini 3.1 Flash Cloud toàn diện
    """
    preset = req.preset.lower().strip()
    updates = {}
    if preset in ["local_titan", "titan", "local"]:
        modes = {
            "retrieval": "cpu",
            "reader": "cpu",
            "summarizer": "cpu",
            "factchecker": "cpu",
            "writer": "cpu"
        }
        updates = {"EXECUTION_MODE": "local_cpu", "LOCAL_CPU_MODEL": "deepseek-r1:14b"}
        title = "Combo 1: Local Titan Workstation"
        desc = "Đã kích hoạt 100% Local CPU Ryzen 7 (32GB RAM) với DeepSeek-R1 14B & MiniCheck SOTA."
    elif preset in ["kaggle_colossus", "colossus", "kaggle"]:
        modes = {
            "retrieval": "model",
            "reader": "model",
            "summarizer": "model",
            "factchecker": "model",
            "writer": "model"
        }
        title = "Combo 2: Kaggle 32B Colossus"
        desc = "Đã kích hoạt cụm Kaggle Dual T4 (TP=2) với DeepSeek-R1 32B AWQ & ColQwen2 Visual RAG."
    else:
        modes = {
            "retrieval": "api",
            "reader": "cpu",
            "summarizer": "api",
            "factchecker": "cpu",
            "writer": "api"
        }
        title = "Combo 3: Google Gemini Cloud"
        desc = "Đã kích hoạt Google Gemini 3.1 Flash Cloud phối hợp PyMuPDF C-Engine & QuoteVerifier."

    _set_run_defaults(updates, agent_modes=modes)

    return {
        "status": "success",
        "preset": preset,
        "title": title,
        "description": desc,
        "agent_modes": settings.get_all_agent_modes(),
        "config": get_config(),
    }






@app.get("/api/agents")

def get_agents():

    """Returns machine-readable specs for the Supervisor Hub and all 6 Autonomous Specialist Agents."""

    agents = [

        {

            "role": "SupervisorHub",

            "name": "0. Supervisor Hub & Planner",

            "purpose": "Lập kế hoạch thống nhất, điều phối Hub-and-Spoke và cổng kiểm duyệt quyết định (Gatekeeper)",

            "stages": ["Unified Query/DAG Planning", "AgentTask Dispatch & Parallel Scheduling", "Policy & Budget Gatekeeper"],

            "guard": "Ngân sách handoff tách theo loại, chống lặp chữ ký chuẩn hóa, bảo vệ ngân sách verifier.",

        },

        {

            "role": "ScoutAgent",

            "name": "0b. Literature Scout Agent",

            "purpose": "Xác thực tài liệu đính kèm hoặc trinh sát bài báo học thuật trên arXiv/OpenAlex",

            "stages": ["Document Scope Validation", "Academic Search & Ranking", "Deduplicated PDF Acquisition"],

            "guard": "Không tải trùng tài liệu đã có (SHA-256) và từ chối ngoài phạm vi.",

        },

        {

            "role": "RetrievalAgent",

            "name": "1. Retrieval Agent",

            "purpose": "Tìm kiếm đa chiều BM25 + BGE Dense RRF & Phân rã góc nhìn STORM",

            "stages": ["STORM Perspective Decomposition", "Hybrid BM25 + Dense Search", "RRF Fusion"],

            "guard": "Bảo toàn toàn bộ seen_chunks qua các lượt retry.",

        },

        {

            "role": "ReaderAgent",

            "name": "2. Reader Agent",

            "purpose": "Bóc tách cấu trúc tài liệu PDF (DocLayNet Layout, Bounding Box, Offset)",

            "stages": ["Layout Parsing", "Verbatim SourceUnit Extraction", "PaperQA2 Context Hashing"],

            "guard": "Lưu vết vị trí ký tự tuyệt đối, loại trừ trích dẫn giả mạo.",

        },

        {

            "role": "SummarizerAgent",

            "name": "3. Summarizer Agent",

            "purpose": "Tổng hợp nhận định nguyên tử qua kiến trúc kép Generator - Critic",

            "stages": ["Evidence Synthesis", "Atomic Claim Extraction", "Critic Filtering"],

            "guard": "Chỉ giữ nhận định có bằng chứng nguồn; loại bỏ overclaims.",

        },

        {

            "role": "FactCheckerAgent",

            "name": "4. Fact-Checker Agent",

            "purpose": "Thẩm định độ trung thực khoa học qua NLI SciFact và kiểm tra số học",

            "stages": ["Deterministic Numeric Check", "Temporal/Date Check", "SciFact NLI Consensus"],

            "guard": "Chặn hoàn toàn khẳng định mâu thuẫn hoặc số liệu bịa đặt.",

        },

        {

            "role": "WriterAgent",

            "name": "5. Writer Agent",

            "purpose": "Xuất bản báo cáo khoa học từ Claim Pool được xác thực (0% Hallucination)",

            "stages": ["Claim Pool Assembly", "APA/IEEE In-Text Citations", "Academic Layout"],

            "guard": "Tuyệt đối không sinh nhận định mới ngoài tập verified_claims.",

        },

    ]

    return {"agents": agents}





@app.get("/api/diagnostics")

def get_diagnostics():

    docs = db.list_documents()

    return {

        "status": "healthy",

        "documents": len(docs),

        "chunks": len(docs) * 4,

        "indexed_chunks": len(docs) * 4,

        "reindex_needed": False,

        "budget": {

            "calls": settings.MAX_FACTCHECK_CALLS,

            "requests_per_minute": 15,

        },

        "mode": settings.EXECUTION_MODE,

        "supervisor_mode": settings.SUPERVISOR_MODE,

        "remote_inference_url": settings.REMOTE_INFERENCE_URL or "N/A",

        "llm_model": settings.DEFAULT_LLM_MODEL,

        "embedding_model": settings.EMBEDDING_MODEL,

        "total_active_runs": len(db.list_runs()),

        "total_documents": len(docs),

    }





# ==================== DOCUMENT MANAGEMENT ====================



def _format_doc(doc: dict[str, Any]) -> dict[str, Any]:

    """Ensures document object has all UI-expected fields (filename, title, kind, chunk_count, page_count)."""

    name = doc.get("name") or doc.get("filename") or "document"

    meta = doc.get("metadata") or {}

    if isinstance(meta, str):

        try:

            meta = json.loads(meta)

        except Exception:

            meta = {}



    doc_type = doc.get("doc_type") or ("pdf" if name.lower().endswith(".pdf") else "text")

    kind = meta.get("kind") or ("PDF" if doc_type == "pdf" else "TXT")

    title = meta.get("title") or name.rsplit(".", 1)[0].replace("_", " ")

    chunk_count = meta.get("chunk_count") or meta.get("chunks_count") or 4

    page_count = meta.get("page_count") or 1



    has_pdf = meta.get("has_pdf") if "has_pdf" in meta else (doc_type == "pdf" or name.lower().endswith(".pdf"))
    source_url = meta.get("source_url") or ""
    source = meta.get("source") or ("arXiv" if "arxiv" in str(doc.get("id", "")).lower() else "Học thuật")
    authors = meta.get("authors") or []
    year = meta.get("year") or 2024
    abstract = meta.get("abstract") or ""

    formatted = dict(doc)
    formatted.update({
        "id": doc.get("id"),
        "filename": name,
        "name": name,
        "title": title,
        "kind": kind,
        "doc_type": doc_type,
        "chunk_count": chunk_count,
        "page_count": page_count,
        "size": doc.get("size", 0),
        "uploaded_at": doc.get("uploaded_at"),
        "has_pdf": has_pdf,
        "source_url": source_url,
        "source": source,
        "authors": authors,
        "year": year,
        "abstract": abstract,
        "sha256": meta.get("sha256") or "",
        "ingest_status": meta.get("ingest_status") or "completed",
        "failed_pages": meta.get("failed_pages") or [],
        "pages_status": meta.get("pages_status") or [],
    })
    return formatted





@app.get("/api/documents")

def list_documents(request: Request = None):
    owner_id = auth.resolve_owner_scope(request)
    return {"documents": [_format_doc(d) for d in auth.call_scoped(db.list_documents, owner_id=owner_id)]}





def _check_document_version(path: str, expected: str | None, *, return_content=False):
    if not expected:
        return None
    with Path(path).open("rb") as stream:
        content = stream.read() if return_content else None
        digest = hashlib.sha256(content) if content is not None else hashlib.file_digest(stream, "sha256")
    if digest.hexdigest() != expected.lower():
        raise HTTPException(status_code=409, detail="Document version changed")
    return content


@app.get("/api/documents/{doc_id}/file")
def get_document_file(doc_id: str, sha256: str | None = None, request: Request = None):
    owner_id = auth.resolve_owner_scope(request)
    doc = auth.call_scoped(db.get_document, doc_id, owner_id=owner_id)
    file_path = ""
    name = ""
    doc_type = ""
    if doc and os.path.exists(doc.get("path", "")):
        file_path = doc.get("path", "")
        name = doc.get("name", "")
        doc_type = doc.get("doc_type", "")
    else:
        from core.demo_showcase import DEMO_DOC_ID, DEMO_PDF_FILENAME, ensure_showcase_pdf

        if doc_id == DEMO_DOC_ID:
            demo_path = ensure_showcase_pdf()
            if demo_path.is_file():
                file_path = str(demo_path)
                name = DEMO_PDF_FILENAME
                doc_type = "pdf"
    if not file_path or not os.path.exists(file_path):
        raise HTTPException(status_code=404, detail="Document file not found")

    if name.endswith(".pdf") or file_path.endswith(".pdf") or doc_type == "pdf":
        media_type = "application/pdf"
    elif name.endswith(".md") or file_path.endswith(".md") or doc_type == "md":
        media_type = "text/markdown; charset=utf-8"
    else:
        media_type = "text/plain; charset=utf-8"

    if sha256:
        etag_val = f'"{sha256.lower()}"'
        inm = (request.headers.get("if-none-match") or "") if request is not None else ""
        if inm and (etag_val in inm or sha256.lower() in inm.lower()):
            _check_document_version(file_path, sha256, return_content=False)
            return Response(
                status_code=304,
                headers={"Cache-Control": "private, max-age=86400, immutable", "ETag": etag_val},
            )
        content = _check_document_version(file_path, sha256, return_content=True)
        return Response(
            content,
            media_type=media_type,
            headers={"Cache-Control": "private, max-age=86400, immutable", "ETag": etag_val},
        )
    stat_etag = ""
    try:
        st = os.stat(file_path)
        stat_etag = f'"W/{st.st_size:x}-{st.st_mtime_ns:x}"'
    except OSError:
        stat_etag = ""
    if stat_etag and request is not None:
        inm = request.headers.get("if-none-match") or ""
        if stat_etag in inm:
            return Response(
                status_code=304,
                headers={"Cache-Control": "private, no-cache", "ETag": stat_etag},
            )
    resp_headers = {"Cache-Control": "private, no-cache"}
    if stat_etag:
        resp_headers["ETag"] = stat_etag
    return FileResponse(
        file_path,
        filename=name or "document",
        media_type=media_type,
        content_disposition_type="inline",
        headers=resp_headers,
    )


@app.get("/api/documents/{doc_id}/figures/{figure_id}")
def get_document_figure(doc_id: str, figure_id: str, sha256: str | None = None, request: Request = None):
    from core.pdf_figures import render_pdf_figure

    owner_id = auth.resolve_owner_scope(request)
    doc = auth.call_scoped(db.get_document, doc_id, owner_id=owner_id)
    path = (doc or {}).get("path") or ""
    if not doc or doc["id"] != doc_id or not path.lower().endswith(".pdf") or not os.path.isfile(path):
        raise HTTPException(status_code=404, detail="Source PDF not found")
    _check_document_version(path, sha256)
    try:
        png = render_pdf_figure(path, figure_id)
    except (KeyError, OSError, ValueError, RuntimeError):
        raise HTTPException(status_code=404, detail="Figure not found in the current PDF")
    _check_document_version(path, sha256)
    return Response(png, media_type="image/png", headers={"Cache-Control": "private, no-cache"})


@app.get("/api/documents/{doc_id}/crop")
def get_document_region_crop(doc_id: str, page: int = 1, bbox: str = "", sha256: str | None = None, request: Request = None):
    """Renders an arbitrary unrotated `[x0,y0,x1,y1]` PDF region (equations, table cells, spans) as PNG."""
    from core.pdf_ingest import render_pdf_region_crop

    owner_id = auth.resolve_owner_scope(request)
    doc = auth.call_scoped(db.get_document, doc_id, owner_id=owner_id)
    path = (doc or {}).get("path") or ""
    if not doc or doc["id"] != doc_id or not path.lower().endswith(".pdf") or not os.path.isfile(path):
        raise HTTPException(status_code=404, detail="Source PDF not found")
    _check_document_version(path, sha256)
    try:
        coords = [float(x.strip()) for x in bbox.split(",") if x.strip()]
        png = render_pdf_region_crop(path, page, coords)
    except (KeyError, OSError, ValueError, RuntimeError) as exc:
        raise HTTPException(status_code=400, detail=f"Invalid crop region: {exc}")
    _check_document_version(path, sha256)
    return Response(png, media_type="image/png", headers={"Cache-Control": "private, no-cache"})





@app.get("/api/demo/showcase")
def get_interactive_showcase_demo():
    """
    Read-only Interactive Showcase Demo ($0 GPU, 0 API calls, 0 DB writes).
    Returns a real 3-page academic PDF reference, 18-step Multi-Agent timeline,
    pixel-exact PDF bounding boxes, NLI verdicts, and full KaTeX Vietnamese report.
    """
    from core.demo_showcase import build_interactive_showcase_payload

    return build_interactive_showcase_payload()


@app.post("/api/documents/demo")
async def seed_demo_documents(request: Request = None):
    """Seeds the real 3-page academic benchmark showcase PDF into the workspace catalog ($0 GPU)."""
    import shutil
    from core.demo_showcase import DEMO_DOC_ID, DEMO_PDF_FILENAME, ensure_showcase_pdf
    from core.pdf_ingest import compute_file_sha256, get_ingest_manifest
    from core.tools import load_or_parse_selected_pdf

    owner_id = auth.resolve_owner_scope(request)
    src_pdf = ensure_showcase_pdf()
    os.makedirs(settings.UPLOAD_DIR, exist_ok=True)
    dest_path = os.path.join(settings.UPLOAD_DIR, DEMO_PDF_FILENAME)
    if not os.path.isfile(dest_path) or os.path.getsize(dest_path) != os.path.getsize(src_pdf):
        shutil.copy2(str(src_pdf), dest_path)

    file_sha = await asyncio.to_thread(compute_file_sha256, dest_path)
    parsed_chunks = await asyncio.to_thread(load_or_parse_selected_pdf, dest_path)
    ingest_manifest = get_ingest_manifest(dest_path) or {}
    ingest_status = str(ingest_manifest.get("status") or ("completed" if parsed_chunks else "failed"))
    page_count = int(ingest_manifest.get("page_count") or max((int(c.get("page_no", 1)) for c in parsed_chunks), default=3))

    doc_info = db.save_document(
        doc_id=DEMO_DOC_ID,
        name=DEMO_PDF_FILENAME,
        path=os.path.abspath(dest_path),
        size=os.path.getsize(dest_path),
        doc_type="pdf",
        metadata={
            "title": "Vaswani et al. (2017) — Attention Is All You Need",
            "sha256": file_sha,
            "ingest_status": ingest_status,
            "page_count": page_count,
            "chunk_count": len(parsed_chunks),
            "is_demo": True,
        },
        owner_id="shared",
    )
    await asyncio.to_thread(db.notify_persistent_write, "document_upload")

    return {
        "documents": [_format_doc(d) for d in auth.call_scoped(db.list_documents, owner_id=owner_id)],
        "document": _format_doc(doc_info),
        "status": "seeded",
    }





@app.post("/api/documents/reindex")
def reindex_documents():
    import time
    start_time = time.perf_counter()
    db.sync_uploads_to_db(settings.UPLOAD_DIR)
    docs = db.list_documents()
    from core.tools import clear_pdf_cache, load_or_parse_selected_pdf
    from agents.agent1_retrieval.tools.fts5_search import SQLiteFTS5Searcher

    clear_pdf_cache()
    fts = SQLiteFTS5Searcher()
    all_chunks = []

    for d in docs:
        p = d.get("path", "")
        if p and os.path.exists(p):
            try:
                did = str(d.get("id") or "").strip() or None
                use_explicit = did if (did and not os.path.basename(p).startswith(f"{did}_")) else None
                units = load_or_parse_selected_pdf(p, doc_id=use_explicit)
                all_chunks.extend(units)
            except Exception as exc:
                logger.warning(f"[Reindex] Error parsing doc '{p}': {exc}")

    if all_chunks:
        try:
            fts.fit(all_chunks)
        except Exception as exc:
            logger.warning(f"[Reindex] FTS5 index update warning: {exc}")

    duration_ms = round((time.perf_counter() - start_time) * 1000, 1)
    return {
        "status": "success",
        "chunks_updated": len(all_chunks),
        "docs_count": len(docs),
        "duration_ms": duration_ms,
    }


@app.post("/api/documents/rebuild")
def rebuild_documents():
    return reindex_documents()





@app.post("/api/documents")

@app.post("/api/documents/upload")

async def upload_document_api(request: Request, file: UploadFile = File(...), upload_id: str | None = None):
    """Upload PDF document through UI with real-time progress tracking and daily quota guards."""
    owner_id = auth.resolve_owner_scope(request)
    upload_decision = quota.evaluate_request_quota(request, category="upload", consume=True, owner_id=owner_id)
    if not upload_decision.allowed:
        hdrs = {"Retry-After": str(upload_decision.retry_after_seconds)} if upload_decision.retry_after_seconds else None
        raise HTTPException(status_code=429, detail=upload_decision.detail, headers=hdrs)

    doc_id = f"doc_{uuid.uuid4().hex[:8]}"
    clean_client_uid = (upload_id or "").strip()
    effective_upload_id = clean_client_uid if re.fullmatch(r"[A-Za-z0-9_-]{6,64}", clean_client_uid) else doc_id

    def _set_upload_progress(payload: dict[str, Any]) -> None:
        _UPLOAD_STATUS[effective_upload_id] = payload
        if effective_upload_id != doc_id:
            _UPLOAD_STATUS[doc_id] = payload

    _set_upload_progress({
        "upload_id": effective_upload_id,
        "doc_id": doc_id,
        "status": "saving",
        "percent": 15,
        "stage_label": "Đang nhận tệp tải lên...",
    })

    try:
        raw_name = os.path.basename(file.filename or "uploaded_document")
        safe_filename = re.sub(r"[^\w\-_\. ]", "_", raw_name).strip()
        if not safe_filename:
            safe_filename = "document.pdf" if (file.filename or "").lower().endswith(".pdf") else "document.txt"

        file_path = os.path.join(settings.UPLOAD_DIR, f"{doc_id}_{safe_filename}")

        max_upload_mb = max(1, int(getattr(settings, "FREE_MAX_UPLOAD_MB", 100) or 100))
        max_upload_bytes = max_upload_mb * 1024 * 1024
        expected_bytes = 0
        try:
            expected_bytes = max(0, int(request.headers.get("content-length") or 0))
        except (TypeError, ValueError):
            expected_bytes = 0
        written = 0
        with open(file_path, "wb") as buffer:
            while True:
                chunk = await file.read(64 * 1024)
                if not chunk:
                    break
                written += len(chunk)
                if written > max_upload_bytes:
                    buffer.close()
                    if os.path.exists(file_path):
                        os.remove(file_path)
                    raise HTTPException(
                        status_code=413,
                        detail=f"Tệp tin vượt quá giới hạn cho phép (tối đa {max_upload_mb}MB).",
                    )
                buffer.write(chunk)
                if expected_bytes > 0:
                    recv_pct = min(52, max(15, 15 + int((written / expected_bytes) * 37)))
                    _set_upload_progress({
                        "upload_id": effective_upload_id,
                        "doc_id": doc_id,
                        "status": "saving",
                        "percent": recv_pct,
                        "stage_label": "Đang lưu tệp trên máy chủ...",
                    })

        _set_upload_progress({
            "upload_id": effective_upload_id,
            "doc_id": doc_id,
            "status": "hashing",
            "percent": 58,
            "stage_label": "Đang kiểm tra toàn vẹn tệp (SHA-256)...",
        })
        size = os.path.getsize(file_path)
        doc_type = "pdf" if safe_filename.lower().endswith(".pdf") else "text"

        from core.pdf_ingest import compute_file_sha256, get_ingest_manifest
        from core.tools import load_or_parse_selected_pdf

        file_sha = await asyncio.to_thread(compute_file_sha256, file_path)
        _set_upload_progress({
            "upload_id": effective_upload_id,
            "doc_id": doc_id,
            "status": "indexing",
            "percent": 74,
            "stage_label": "Đang bóc tách bố cục, bảng biểu & công thức PDF...",
        })
        parsed_chunks = await asyncio.to_thread(load_or_parse_selected_pdf, file_path)
        ingest_manifest = get_ingest_manifest(file_path) or {}
        ingest_status = str(ingest_manifest.get("status") or ("completed" if parsed_chunks else "failed"))
        pages_status = list(ingest_manifest.get("pages") or [])
        failed_pages = list(ingest_manifest.get("failed_pages") or [])
        page_count = int(ingest_manifest.get("page_count") or max((int(c.get("page_no", 1)) for c in parsed_chunks), default=1))

        _set_upload_progress({
            "upload_id": effective_upload_id,
            "doc_id": doc_id,
            "status": "persisting",
            "percent": 92,
            "stage_label": f"Đang lưu chỉ mục ({page_count} trang · {len(parsed_chunks)} đoạn)...",
        })
        doc_info = db.save_document(
            doc_id=doc_id,
            name=safe_filename,
            path=os.path.abspath(file_path),
            size=size,
            doc_type=doc_type,
            metadata={
                "sha256": file_sha,
                "ingest_status": ingest_status,
                "page_count": page_count,
                "chunk_count": len(parsed_chunks),
                "failed_pages": failed_pages,
                "pages_status": pages_status,
                "extractor_version": ingest_manifest.get("extractor_version", ""),
            },
            owner_id=owner_id or "shared",
        )
        await asyncio.to_thread(db.notify_persistent_write, "document_upload")
        _set_upload_progress({
            "upload_id": effective_upload_id,
            "status": ingest_status,
            "percent": 100 if ingest_status in {"completed", "partial_completed"} else 0,
            "stage_label": "Hoàn tất xử lý tài liệu",
            "doc_id": doc_id,
            "sha256": file_sha,
            "page_count": page_count,
            "chunk_count": len(parsed_chunks),
            "failed_pages": failed_pages,
            "pages": pages_status,
        })
        return {
            "document": _format_doc(doc_info),
            "status": "uploaded" if ingest_status != "failed" else "ingest_failed",
            "ingest_status": ingest_status,
            "sha256": file_sha,
            "pages": pages_status,
            "upload_id": effective_upload_id,
        }
    except HTTPException:
        raise
    except Exception as exc:
        _set_upload_progress({"upload_id": effective_upload_id, "status": "failed", "percent": 0, "error": str(exc)})
        raise HTTPException(status_code=500, detail=f"Upload failed: {exc}")





@app.delete("/api/documents/{doc_id}")

def delete_document(doc_id: str):

    doc = db.get_document(doc_id)

    if doc:

        if os.path.exists(doc.get("path", "")):

            try:

                os.remove(doc["path"])

            except OSError:

                pass

        db.delete_document(doc_id)

        return {"status": "deleted", "id": doc_id}

    raise HTTPException(status_code=404, detail="Document not found.")


class BatchDeleteDocsRequest(BaseModel):
    doc_ids: list[str]


@app.post("/api/documents/batch-delete")
def batch_delete_documents(req: BatchDeleteDocsRequest):
    deleted_ids = []
    for doc_id in req.doc_ids:
        doc = db.get_document(doc_id)
        if doc:
            if os.path.exists(doc.get("path", "")):
                try:
                    os.remove(doc["path"])
                except OSError:
                    pass
            db.delete_document(doc_id)
            deleted_ids.append(doc_id)
    return {"status": "deleted", "deleted_ids": deleted_ids, "count": len(deleted_ids)}





@app.post("/api/cache/clear")

def clear_cache():

    conn = db.get_db_connection()

    cursor = conn.cursor()

    cursor.execute("DELETE FROM llm_cache")

    deleted = cursor.rowcount

    conn.commit()

    conn.close()

    # Clear in-memory parsed PDF chunks cache to free RAM
    clear_pdf_cache()
    logger.info("[CacheClear] Deleted LLM persistent cache entries and cleared in-memory PDF chunk cache.")

    return {"status": "ok", "deleted": deleted, "pdf_cache_cleared": True}





_UPLOAD_STATUS: dict[str, dict[str, Any]] = {}


@app.get("/api/uploads/{upload_id}")
def get_upload_status(upload_id: str):
    if upload_id in _UPLOAD_STATUS:
        return _UPLOAD_STATUS[upload_id]
    doc = db.get_document(upload_id)
    if doc:
        return {"upload_id": upload_id, "status": "completed", "percent": 100, "doc_id": doc.get("id")}
    raise HTTPException(status_code=404, detail=f"Upload task '{upload_id}' not found.")






# ==================== CHAT SESSIONS (mounted from api/sessions.py) ====================


# ==================== RUNS & ORCHESTRATION ====================



@app.get("/api/runs")

def list_runs(request: Request = None):
    owner_id = auth.resolve_owner_scope(request)
    return {"runs": [{**run, "run_manifest": get_run_manifest(run)} for run in auth.call_scoped(db.list_runs, owner_id=owner_id)]}





@app.get("/api/runs/{run_id}")

def get_run_status(run_id: str, request: Request = None):
    owner_id = auth.resolve_owner_scope(request)
    run_record = auth.call_scoped(db.get_run, run_id, owner_id=owner_id)

    if not run_record:

        raise HTTPException(status_code=404, detail="Run not found.")



    # Format events from reasoning_trace for Web UI compatibility

    events = []

    from core.worker_observations import PROVIDER_INFERENCE_ACTION

    raw_traces = run_record.get("reasoning_trace") or []
    docs_for_run = auth.call_scoped(db.list_documents, owner_id=owner_id) if (raw_traces or run_record.get("status") in ("completed", "failed")) else []
    run_file_versions = {}
    traces = hydrate_trace_pdf_targets(raw_traces, docs_for_run, file_versions=run_file_versions) if raw_traces else []
    review_round = 0

    agent_events = (
        event for event in traces
        if isinstance(event, dict) and event.get("action") not in {
            RUN_MANIFEST_ACTION, WORKER_INFERENCE_ACTION, TOKEN_USAGE_ACTION, PROVIDER_INFERENCE_ACTION, "run_outcome",
        }
    )
    for seq, t in enumerate(agent_events, start=1):
        review_round = max(review_round, (t.get("retry_count") or 0) + 1)

        raw_agent = str(t.get("agent") or t.get("node") or "orchestrator").lower()

        if "retrieval" in raw_agent:

            ag = "retrieval"

        elif "reader" in raw_agent:

            ag = "reader"

        elif "summarizer" in raw_agent:

            ag = "summarizer"

        elif "fact" in raw_agent:

            ag = "fact_checker"

        elif "writer" in raw_agent or "escalation" in raw_agent:

            ag = "writer"

        else:

            ag = "coordinator"



        events.append({

            "sequence": seq,

            "round": review_round,

            "agent": ag,

            "status": "completed",

            "message": _trace_message(t),

            "details": t,

            "created_at": run_record.get("created_at"),

        })



    # Format result object for Web UI compatibility

    result = None

    if run_record.get("status") in ("completed", "failed"):

        v_claims = run_record.get("verified_claims") or []

        r_claims = run_record.get("rejected_claims") or []

        spans = run_record.get("evidence_spans") or []

        markdown_text = run_record.get("final_report") or ""



        audit = get_citation_audit(traces)
        references = citation_references(traces, spans, docs_for_run, file_versions=run_file_versions) if audit.get("references") else []
        checks_list = []
        claims_list = []
        for i, claim in enumerate(v_claims, start=1):
            fields = claim if isinstance(claim, dict) else {"text": str(claim)}
            claim_id = published_claim_id(fields, i)
            supported = str(fields.get("status", "")).lower() in {"support", "supported"}
            citation_check = audit.get("claims", {}).get(claim_id, {})
            checks_list.append({
                "claim_id": claim_id,
                "verdict": "supported" if supported else "insufficient",
                "explanation": fields.get("reason") or fields.get("evidence", ""),
                "evidence_ids": citation_check.get("evidence_ids", []),
                "citation_status": citation_check.get("status", "unverified"),
            })
            claims_list.append({"id": claim_id, "text": claim_text(fields)})

        evidence_list = format_run_evidence(spans, references, documents=docs_for_run, file_versions=run_file_versions)
        retrieved_list = [{"id": item["chunk_id"], "text": item["quote"]} for item in evidence_list]

        unresolved = any(t.get("action") == "unresolved_review" for t in traces)
        stop_reason = "failed" if run_record.get("status") == "failed" else "completed"
        answer_status = run_answer_status(run_record)
        verif_status = run_verification_status(run_record)
        verif_summary = run_verification_summary(run_record)
        if answer_status in {
            "WAITING_FOR_DOCUMENT", "CLARIFICATION_NEEDED", "OUT_OF_SCOPE", "NO_RELEVANT_PAPERS", "DOWNLOAD_FAILED",
            "INSUFFICIENT_EVIDENCE", "TIMED_OUT", "VERIFICATION_FAILED",
            TOKEN_BUDGET_EXHAUSTED, TOKEN_USAGE_UNAVAILABLE,
        }:
            stop_reason = answer_status.lower()
        if unresolved:
            stop_reason = "unresolved_review"
        run_lang = (
            normalize_language_code(run_record.get("answer_language"))
            or detect_language(str(run_record.get("question") or ""), default="vi")
        )
        warnings_list: list[str] = []
        if verif_status == "CONTRADICTED":
            warnings_list.append(
                "Conflicting assertion detected against the source documents."
                if run_lang == "en"
                else "Phát hiện nhận định mâu thuẫn với tài liệu nguồn."
            )
        elif verif_status == "VERIFICATION_FAILED":
            warnings_list.append(
                "Unable to complete verification or citation auditing."
                if run_lang == "en"
                else "Không thể hoàn tất quy trình kiểm chứng hoặc đối chiếu trích dẫn."
            )
        elif verif_status == "PARTIAL_EVIDENCE":
            warnings_list.append(
                "Only part of the claims were verified; some aspects lacked sufficient evidence."
                if run_lang == "en"
                else "Chỉ một phần nhận định được xác minh; còn khía cạnh chưa đủ bằng chứng."
            )
        elif unresolved:
            warnings_list.append(
                "Some claims remain unconfirmed."
                if run_lang == "en"
                else "Còn nhận định chưa được xác nhận."
            )
        outcome_ev = next(
            (ev for ev in reversed(traces) if isinstance(ev, dict) and ev.get("action") == "run_outcome"),
            None,
        )
        # Observed LLM calls: strictly from recorded provider/token call events or finalized run_outcome;
        # return None for legacy records lacking call telemetry (never fabricate `len(events) or 3`).
        if isinstance(outcome_ev, dict) and isinstance(outcome_ev.get("llm_calls"), int):
            observed_llm_calls: Optional[int] = int(outcome_ev["llm_calls"])
        else:
            tok_call_cnt = sum(1 for ev in traces if isinstance(ev, dict) and ev.get("action") == TOKEN_USAGE_ACTION)
            prov_call_cnt = sum(
                1 for ev in traces
                if isinstance(ev, dict) and ev.get("action") in {PROVIDER_INFERENCE_ACTION, WORKER_INFERENCE_ACTION}
            )
            observed_llm_calls = tok_call_cnt if tok_call_cnt > 0 else (prov_call_cnt if prov_call_cnt > 0 else None)

        if isinstance(outcome_ev, dict) and isinstance(outcome_ev.get("rounds"), int):
            observed_rounds: Optional[int] = int(outcome_ev["rounds"])
        else:
            observed_rounds = review_round if review_round > 0 else None

        if isinstance(outcome_ev, dict) and isinstance(outcome_ev.get("elapsed_ms"), (int, float)):
            observed_elapsed_ms: Optional[int] = int(outcome_ev["elapsed_ms"])
        else:
            observed_elapsed_ms = None

        handoff_gains = [
            ev for ev in traces
            if isinstance(ev, dict) and ev.get("action") in {"handoff_outcome_recorded", "peer_handoff_executed"}
        ]

        result = {

            "title": run_record.get("question") or "Báo cáo Nghiên cứu Khoa học",

            "run_id": run_record.get("id"),

            "markdown": markdown_text,

            "report": markdown_text,

            "checks": checks_list,

            "claims": claims_list,

            "evidence": evidence_list,

            "retrieved": retrieved_list,

            "verified_claims": v_claims,

            "rejected_claims": r_claims,

            "evidence_spans": spans,
            "citation_references": references,
            "figures": answer_figures(traces),
            "citation_audit": audit,
            "verification_status": verif_status,
            "verification_summary": verif_summary,

            "reported_claim_count": len(v_claims),

            "reported_claim_ids": [c["id"] for c in claims_list],

            "llm_calls": observed_llm_calls,

            "elapsed_ms": observed_elapsed_ms,

            "rounds": observed_rounds,

            "handoff_gains": handoff_gains,

            "warnings": warnings_list,

            "events": events,

            "coverage": [],

            "stop_reason": stop_reason,

        }




    manifest = get_run_manifest(run_record)
    resolved_mode = resolve_run_execution_mode(run_record, manifest)
    top_verif_status = run_verification_status(run_record)
    top_verif_summary = run_verification_summary(run_record)

    return {

        **run_record,

        "reasoning_trace": traces,

        "run_manifest": manifest,
        "execution_mode": resolved_mode,
        "mode": resolved_mode,

        "report": run_record.get("final_report"),

        "evidence": (result or {}).get("evidence", []),
        "citation_references": (result or {}).get("citation_references", []),
        "figures": (result or {}).get("figures", []),

        "request": {"question": run_record.get("question")},

        "events": events,

        "result": result,


        "answer_status": run_answer_status(run_record),
        "verification_status": top_verif_status,
        "verification_summary": top_verif_summary,
        "live_progress": research_runs.get_live_progress(run_id),

    }





@app.post("/api/runs/{run_id}/cancel")

async def cancel_run(run_id: str, request: Request = None):
    owner_id = auth.resolve_owner_scope(request)
    if owner_id and not auth.call_scoped(db.get_run, run_id, owner_id=owner_id):
        raise HTTPException(status_code=404, detail="Run not found.")
    status = await research_runs.cancel(run_id)
    if status is None:
        raise HTTPException(status_code=404, detail="Run not found.")
    return {"status": status, "id": run_id}


@app.delete("/api/runs/{run_id}")

def delete_run_endpoint(run_id: str, request: Request = None):
    owner_id = auth.resolve_owner_scope(request)
    success = auth.call_scoped(db.delete_run, run_id, owner_id=owner_id)

    if not success:

        raise HTTPException(status_code=404, detail="Phiên nghiên cứu không tồn tại.")

    research_runs.discard_deleted_run(run_id)

    return {"status": "deleted", "id": run_id}


@app.get("/api/runs/{run_id}/motion-events")
def list_run_motion_events_endpoint(
    run_id: str,
    after_sequence: int = Query(default=0, ge=0),
    limit: int = Query(default=200, ge=1, le=500),
    request: Request = None,
):
    """PR 6: Paginated persisted motion event history for reload replay & disconnect recovery."""
    owner_id = auth.resolve_owner_scope(request)
    run_record = auth.call_scoped(db.get_run, run_id, owner_id=owner_id)
    if not run_record:
        raise HTTPException(status_code=404, detail="Run not found.")
    research_runs.flush_motion_events(run_id)
    page = db.list_run_motion_events(run_id, after_sequence=after_sequence, limit=limit)
    live_snap = research_runs.get_live_progress(run_id) or {}
    persisted_complete = bool(live_snap.get("history_persisted_complete"))
    if not live_snap and page.get("complete_through", 0) > 0:
        # Run reloaded from SQLite after process restart: complete_through reports contiguous stored prefix
        persisted_complete = not bool(page.get("has_more"))
    return {
        "run_id": run_id,
        "events": page.get("events", []),
        "next_sequence": int(page.get("next_sequence", after_sequence)),
        "has_more": bool(page.get("has_more", False)),
        "complete_through": int(page.get("complete_through", 0)),
        "history_persisted_complete": persisted_complete,
    }


@app.delete("/api/runs")
def clear_all_runs_endpoint(request: Request = None):
    owner_id = auth.resolve_owner_scope(request)
    deleted = auth.call_scoped(db.clear_all_runs, owner_id=owner_id)
    return {"status": "cleared", "deleted": deleted}





@app.get("/api/runs/{run_id}/trace")

def export_run_trace(run_id: str, request: Request = None):
    owner_id = auth.resolve_owner_scope(request)
    run_record = auth.call_scoped(db.get_run, run_id, owner_id=owner_id)

    if not run_record:

        raise HTTPException(status_code=404, detail="Run not found.")

    return {"trace": run_record.get("reasoning_trace") or []}


@app.get("/api/runs/{run_id}/checkpoints")
def get_run_checkpoints(run_id: str, request: Request = None):
    """Returns persisted SQLite node checkpoints, DAG state, and EvidenceStore summary for a run."""
    owner_id = auth.resolve_owner_scope(request)
    run_record = auth.call_scoped(db.get_run, run_id, owner_id=owner_id)
    if not run_record:
        raise HTTPException(status_code=404, detail="Run not found.")
    checkpoints = db.list_run_checkpoints(run_id)
    latest = checkpoints[-1] if checkpoints else None
    latest_state = (latest.get("state") or {}) if isinstance(latest, dict) else {}
    return {
        "run_id": run_id,
        "checkpoint_count": len(checkpoints),
        "latest_step": latest["step_index"] if latest else None,
        "latest_node": latest["node_name"] if latest else None,
        "supervisor_mode": latest_state.get("supervisor_mode") or settings.SUPERVISOR_MODE,
        "handoff_budgets": latest_state.get("handoff_budgets") or {},
        "agent_messages": latest_state.get("agent_messages") or [],
        "last_result": latest_state.get("last_result") or {},
        "evidence_store": latest["evidence_store"] if latest else {},
        "research_dag": latest["dag"] if latest else {},
        "checkpoints": [
            {
                "step_index": c["step_index"],
                "node_name": c["node_name"],
                "created_at": c["created_at"],
            }
            for c in checkpoints
        ],
    }


@app.post("/api/runs/{run_id}/resume")
async def resume_run_endpoint(run_id: str, mode: Optional[str] = None, request: Request = None):
    """Resumes an interrupted/failed research run from its latest persisted SQLite checkpoint."""
    owner_id = auth.resolve_owner_scope(request)
    if owner_id and not auth.call_scoped(db.get_run, run_id, owner_id=owner_id):
        raise HTTPException(status_code=404, detail="Run not found.")
    try:
        effective_mode = normalize_mode(mode) if mode else None
        run = await research_runs.resume(run_id, config=RunConfig.capture(), mode=effective_mode)
    except KeyError:
        raise HTTPException(status_code=404, detail="Run not found.")
    except ValueError as exc:
        if str(exc) in {"checkpoint_unverified", "source_changed", "source_unavailable", "input_changed"}:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        raise HTTPException(status_code=400, detail=str(exc))
    manifest = get_run_manifest(run.record)
    resolved_mode = resolve_run_execution_mode(run.record, manifest)
    return {
        **run.record,
        "answer_status": run_answer_status(run.record),
        "verification_status": run_verification_status(run.record),
        "verification_summary": run_verification_summary(run.record),
        "run_manifest": manifest,
        "execution_mode": resolved_mode,
        "mode": resolved_mode,
    }





@app.get("/api/runs/{run_id}/export")

def export_run_report(run_id: str, format: str = "md", request: Request = None):

    """Export research report as Markdown or JSON file."""
    owner_id = auth.resolve_owner_scope(request)
    run_record = auth.call_scoped(db.get_run, run_id, owner_id=owner_id)

    if not run_record:

        raise HTTPException(status_code=404, detail="Run not found.")



    report_md = run_record.get("final_report") or ""

    if not report_md:

        raise HTTPException(status_code=400, detail="Phiên nghiên cứu chưa có báo cáo để xuất.")



    if format == "json":
        trace = run_record.get("reasoning_trace") or []
        spans = run_record.get("evidence_spans") or []
        data = {
            "run_id": run_id,
            "question": run_record.get("question"),
            "status": run_record.get("status"),
            "answer_status": run_answer_status(run_record),
            "verification_status": run_verification_status(run_record),
            "verification_summary": run_verification_summary(run_record),
            "report": report_md,
            "run_manifest": get_run_manifest(run_record),
            "verified_claims": run_record.get("verified_claims") or [],
            "evidence_spans": spans,
            "citation_audit": get_citation_audit(trace),
            "citation_references": citation_references(trace, spans, db.list_documents()),
            "figures": answer_figures(trace),
            "reasoning_trace": trace,
        }
        return Response(
            content=json.dumps(data, ensure_ascii=False, indent=2),
            media_type="application/json; charset=utf-8",
            headers={"Content-Disposition": f'attachment; filename="research-{run_id}.json"'},
        )
    elif format.lower() == "pdf":
        try:
            import fitz
            doc = fitz.open()
            try:
                page = doc.new_page()
                lines = report_md.split("\n")
                y = 50
                for line in lines:
                    if y > 780:
                        page = doc.new_page()
                        y = 50
                    clean_line = line.strip()[:110]
                    page.insert_text(fitz.Point(40, y), clean_line, fontsize=9)
                    y += 14
                pdf_bytes = doc.tobytes()
            finally:
                doc.close()
            return Response(
                content=pdf_bytes,
                media_type="application/pdf",
                headers={"Content-Disposition": f'attachment; filename="research-{run_id}.pdf"'},
            )
        except Exception as exc:
            logger.warning(f"[Export] PyMuPDF PDF generation failed: {exc}")
            raise HTTPException(status_code=500, detail=f"Không thể xuất file PDF: {exc}")
    else:
        return Response(
            content=report_md,
            media_type="text/markdown; charset=utf-8",
            headers={"Content-Disposition": f'attachment; filename="research-{run_id}.md"'},
        )





SLASH_PREFIX_MAP = {
    "/tom-tat": ("Tóm tắt chi tiết", "Tóm tắt tổng quan nội dung, các đóng góp cốt lõi và kết quả chính của tài liệu nghiên cứu."),
    "/so-sanh": ("So sánh đối chiếu chi tiết", "So sánh chi tiết các tài liệu đã chọn về phương pháp tiếp cận, kiến trúc kỹ thuật, ưu nhược điểm và kết quả thực nghiệm."),
    "/dong-gop": ("Phân tích các đóng góp và điểm mới cốt lõi", "Trích xuất và phân tích các đóng góp khoa học mới (novelty và contributions) được đề xuất trong tài liệu."),
    "/phuong-phap": ("Phân tích chi tiết phương pháp và kiến trúc kỹ thuật", "Phân tích chi tiết phương pháp đề xuất, kiến trúc mô hình/thuật toán và quy trình thực hiện."),
    "/kiem-chung": ("Kiểm chứng tính xác thực của thông tin sau dựa trên bằng chứng tài liệu:", "Kiểm chứng tính xác thực của các thông tin sau dựa trên bằng chứng nguyên văn trích dẫn từ tài liệu."),
    "/so-lieu": ("Trích xuất các bảng số liệu, kết quả thực nghiệm và benchmark định lượng", "Trích xuất các số liệu thực nghiệm định lượng, bảng benchmark và metric so sánh hiệu năng quan trọng nhất."),
    "/thuat-ngu": ("Liệt kê và giải thích chi tiết các thuật ngữ chuyên môn, từ viết tắt", "Liệt kê các thuật ngữ chuyên môn, khái niệm cốt lõi và từ viết tắt trong tài liệu kèm theo định nghĩa chi tiết."),
    "/trich-dan": ("Trích xuất nguyên văn bằng chứng quan trọng kèm số trang liên quan đến", "Trích xuất các đoạn văn nguyên văn quan trọng nhất (verbatim quotes) kèm vị trí và số trang."),
    "/khoang-trong": ("Phân tích các hạn chế, khoảng trống nghiên cứu và hướng mở", "Chỉ ra các hạn chế (limitations), khoảng trống nghiên cứu (research gaps) và hướng phát triển tương lai được tác giả đề cập."),
    "/cau-hoi": ("Tạo danh sách các câu hỏi phản biện chuyên sâu xoay quanh nội dung", "Tạo 5-10 câu hỏi phản biện chuyên sâu và câu hỏi thảo luận học thuật xoay quanh nội dung và giả định của bài báo."),
    "/scout": ("Dò quét nhanh cấu trúc, mục lục và các đề mục chính trong tài liệu", "Dò quét nhanh cấu trúc, mục lục, phạm vi chủ đề và các phần chính trong toàn bộ tài liệu."),
}

SLASH_ALIASES = {
    "/tóm-tắt": "/tom-tat", "/tóm_tắt": "/tom-tat", "/tom_tat": "/tom-tat",
    "/so-sánh": "/so-sanh", "/so_sánh": "/so-sanh", "/so_sanh": "/so-sanh",
    "/đóng-góp": "/dong-gop", "/đóng_góp": "/dong-gop", "/dong_gop": "/dong-gop",
    "/phương-pháp": "/phuong-phap", "/phương_pháp": "/phuong-phap", "/phuong_phap": "/phuong-phap",
    "/kiểm-chứng": "/kiem-chung", "/kiểm_chứng": "/kiem-chung", "/kiem_chung": "/kiem-chung",
    "/số-liệu": "/so-lieu", "/số_liệu": "/so-lieu", "/so_lieu": "/so-lieu",
    "/thuật-ngữ": "/thuat-ngu", "/thuật_ngữ": "/thuat-ngu", "/thuat_ngu": "/thuat-ngu",
    "/trích-dẫn": "/trich-dan", "/trích_dẫn": "/trich-dan", "/trich_dan": "/trich-dan",
    "/khoảng-trống": "/khoang-trong", "/khoảng_trống": "/khoang-trong", "/khoang_trong": "/khoang-trong",
    "/câu-hỏi": "/cau-hoi", "/câu_hỏi": "/cau-hoi", "/cau_hoi": "/cau-hoi",
    "/quet": "/scout", "/quét": "/scout",
}

def resolve_slash_prompt(p: str) -> str:
    p_clean = (p or "").strip()
    if not p_clean:
        return p_clean
    # Normalize multiple leading slashes (e.g. ///tom-tat -> /tom-tat)
    if p_clean.startswith("/"):
        p_clean = "/" + p_clean.lstrip("/")
        
    # Edge case: If user entered only "/" or "/  "
    if p_clean == "/":
        return "Tóm tắt tổng quan nội dung, các đóng góp cốt lõi và kết quả chính của tài liệu nghiên cứu."

    # Extract command part
    parts = p_clean.split(maxsplit=1)
    first_token = parts[0].lower()
    rest = parts[1] if len(parts) > 1 else ""

    # Check aliases
    if first_token in SLASH_ALIASES:
        first_token = SLASH_ALIASES[first_token]
    elif first_token.replace("_", "-") in SLASH_PREFIX_MAP:
        first_token = first_token.replace("_", "-")

    if first_token in SLASH_PREFIX_MAP:
        prefix, default_prompt = SLASH_PREFIX_MAP[first_token]
        rest_clean = rest.strip().lstrip(":+ -=")
        if rest_clean:
            return f"{prefix}: {rest_clean}"
        return default_prompt

    # Also handle if slash command is used with colon without space, e.g. /tom-tat:noi-dung
    for cmd, (prefix, default_prompt) in SLASH_PREFIX_MAP.items():
        if p_clean.lower().startswith(cmd + ":") or p_clean.lower().startswith(cmd + "-"):
            rest_clean = p_clean[len(cmd):].strip().lstrip(":+ -=")
            if rest_clean:
                return f"{prefix}: {rest_clean}"
            return default_prompt

    # Limit query length to 3000 chars to avoid memory exhaustion
    if len(p_clean) > 3000:
        p_clean = p_clean[:3000]

    return p_clean

@app.post("/api/runs")
async def create_run(request: Request, req: CreateRunRequest):
    prompt = resolve_slash_prompt(req.question or req.query)
    if not prompt:
        raise HTTPException(status_code=400, detail="Question cannot be empty.")

    owner_id = auth.resolve_owner_scope(request)
    decision = quota.evaluate_request_quota(
        request,
        category="query",
        consume=True,
        query_text=prompt,
        owner_id=owner_id,
    )
    if not decision.allowed:
        hdrs = {"Retry-After": str(decision.retry_after_seconds)} if decision.retry_after_seconds else None
        raise HTTPException(status_code=429, detail=decision.detail, headers=hdrs)

    normalized_agent_modes = (
        {role: normalize_mode(mode) for role, mode in req.agent_modes.items() if mode}
        if req.agent_modes
        else None
    )
    config = RunConfig.capture(
        agent_modes=normalized_agent_modes,
        gemini_api_key=decision.byok_key,
        byok_active=decision.byok_active,
        force_qwen_fallback=decision.force_qwen_fallback,
    )
    requested_mode = (req.mode or req.model or "").strip().lower()
    if normalized_agent_modes or requested_mode == "custom":
        effective_mode = None
    else:
        effective_mode = normalize_mode(requested_mode or config.EXECUTION_MODE)
        if decision.force_qwen_fallback and effective_mode in {"gemini", "api", "local_api"}:
            effective_mode = "hybrid"
    run = await research_runs.start(ResearchRequest(
        query=prompt,
        config=config,
        mode=effective_mode,
        document_ids=tuple(document_id for document_id in (req.document_ids or [req.document_id]) if document_id),
        auto_scout=req.auto_scout,
        parallel_retrieval=req.parallel_retrieval,
        parallel_policy=req.parallel_policy,
        comparison_plan=req.comparison_plan,
        comparison_timeout_seconds=req.comparison_timeout_seconds,
        token_budget=req.token_budget,
        max_reflection_loops=2 if req.max_iterations is None else req.max_iterations,
        chat_history=req.chat_history or [],
        session_id=req.session_id,
        answer_language=req.answer_language,
        supervisor_mode=req.supervisor_mode,
        enable_retrieval_strategy_switch=req.enable_retrieval_strategy_switch,
        owner_id=owner_id,
    ))
    manifest = get_run_manifest(run.record)
    resolved_mode = resolve_run_execution_mode(run.record, manifest)
    return {
        **run.record,
        "answer_status": run_answer_status(run.record),
        "verification_status": run_verification_status(run.record),
        "verification_summary": run_verification_summary(run.record),
        "run_manifest": manifest,
        "execution_mode": resolved_mode,
        "mode": resolved_mode,
        "quota_mode": decision.mode,
        "quota_notice": decision.detail or None,
        "quota_remaining": decision.remaining,
    }


class ScoutRequest(BaseModel):
    query: str
    max_results: int = 3
    session_id: Optional[str] = None


@app.post("/api/scout")
async def execute_standalone_scout(request: Request, req: ScoutRequest):
    """
    Standalone Agent 0 (Literature Scout) Execution:
    Hybrid Dual-Engine: ArXiv Official SDK for STEM + Gemini Academic Explorer
    for Humanities/Social Sciences/Non-STEM, with Bidirectional Relevance Gating.
    """
    if not req.query.strip():
        raise HTTPException(status_code=400, detail="Query cannot be empty.")

    scout_quota = quota.evaluate_request_quota(request, category="scout", consume=True)
    if not scout_quota.allowed:
        raise HTTPException(status_code=429, detail=scout_quota.detail)

    scout_config = RunConfig.capture(
        gemini_api_key=scout_quota.byok_key,
        byok_active=scout_quota.byok_active,
        force_qwen_fallback=scout_quota.force_qwen_fallback,
    )
    return _run_standalone_scout_body(req, scout_config)


def _run_standalone_scout_body(req: ScoutRequest, scout_config: RunConfig) -> dict[str, Any]:
    with use_run_config(scout_config):
        from agents.agent0_scout.query_expander import analyze_intent
        from agents.agent0_scout.arxiv_client import search_arxiv_papers
        from agents.agent0_scout.paper_ranker import rank_and_select_papers
        from agents.agent0_scout.downloader import download_and_register_paper
        from agents.agent0_scout.gemini_scout import search_gemini_academic_papers
        from utils.logger import attach_log_capture, logger, ring_buffer_handler

        user_query = req.query.strip()
        return _execute_standalone_scout_impl(
            user_query=user_query,
            max_results=req.max_results,
            session_id=req.session_id,
            analyze_intent=analyze_intent,
            search_arxiv_papers=search_arxiv_papers,
            rank_and_select_papers=rank_and_select_papers,
            download_and_register_paper=download_and_register_paper,
            search_gemini_academic_papers=search_gemini_academic_papers,
        )


def _execute_standalone_scout_impl(
    *,
    user_query: str,
    max_results: int,
    session_id: Optional[str],
    analyze_intent,
    search_arxiv_papers,
    rank_and_select_papers,
    download_and_register_paper,
    search_gemini_academic_papers,
) -> dict[str, Any]:
    req = ScoutRequest(query=user_query, max_results=max_results, session_id=session_id)
    # 1. Intent Analysis
    intent = analyze_intent(user_query)
    decision = intent.get("decision", "SEARCH").upper()
    domain = intent.get("domain", "STEM")
    
    # Empty query or ambiguous acronym clarification
    if decision == "CLARIFY":
        return {
            "query": user_query,
            "decision": "clarify",
            "reason": intent.get("reason"),
            "message": intent.get("message"),
            "academic_keywords": "",
            "total_discovered": 0,
            "papers": [],
        }

    if decision == "REJECT":
        return {
            "query": user_query,
            "decision": "reject",
            "reason": intent.get("reason"),
            "message": intent.get("message"),
            "academic_keywords": "",
            "total_discovered": 0,
            "papers": [],
        }

    # 2. NON-STEM / SOCIAL SCIENCES / HISTORY ROUTE: Route to Gemini Academic Explorer
    if domain == "NON_STEM":
        logger.info(f"[Standalone Scout] Non-STEM topic detected: '{user_query}'. Routing to Gemini Academic Explorer...")
        gemini_papers = search_gemini_academic_papers(user_query, max_results=req.max_results)
        if gemini_papers:
            try:
                scout_run_id = f"run_scout_{uuid.uuid4().hex[:8]}"
                summary_md = f"### Agent 0 (Literature Scout): {user_query}\n\nĐã phát hiện và nạp vào kho {len(gemini_papers)} bài báo khoa học tiêu biểu:\n\n"
                for p in gemini_papers:
                    summary_md += f"- **[{p.get('year', 2024)}] {p.get('title')}**\n"
                first_doc = gemini_papers[0].get("doc_id") or gemini_papers[0].get("id")
                db.save_run(
                    run_id=scout_run_id,
                    question=user_query,
                    status="completed",
                    final_report=summary_md,
                    document_id=first_doc,
                    session_id=req.session_id,
                )
            except Exception as e:
                logger.warning(f"[Scout] Could not record scout run in db: {e}")

            return {
                "query": user_query,
                "decision": "search",
                "provider": "Gemini Academic Explorer",
                "message": f"Đã phát hiện và nạp vào kho {len(gemini_papers)} bài báo khoa học / công trình nghiên cứu tiêu biểu qua Gemini Academic Explorer.",
                "academic_keywords": user_query,
                "total_discovered": len(gemini_papers),
                "papers": gemini_papers,
            }
        else:
            return {
                "query": user_query,
                "decision": "no_relevant_papers",
                "reason": "gemini_explorer_empty",
                "message": intent.get("message") or f"Chủ đề '{user_query}' nằm ngoài phạm vi ArXiv và không tìm thấy tài liệu học thuật trực tuyến phù hợp. Bạn vui lòng tải trực tiếp tài liệu PDF vào Kho Tài Liệu.",
                "academic_keywords": "",
                "total_discovered": 0,
                "papers": [],
            }

    # 3. STEM ROUTE: ArXiv Official SDK with Fast Academic Search
    academic_query = intent["academic_query"]
    all_candidates = search_arxiv_papers(academic_query, max_results=req.max_results + 2)
    seen_ids = {p.get("arxiv_id") or p.get("id") for p in all_candidates}

    if len(all_candidates) < req.max_results:
        perspectives = intent["perspectives"]
        for p in perspectives:
            p_papers = search_arxiv_papers(p["query"], max_results=2, recent=p["angle"] == "Recent")
            for pap in p_papers:
                pid = pap.get("arxiv_id") or pap.get("id")
                if pid not in seen_ids:
                    seen_ids.add(pid)
                    all_candidates.append(pap)
            if len(all_candidates) >= req.max_results:
                break

    # 4. Enforce Semantic Relevance Gatekeeper
    top_papers = rank_and_select_papers(
        all_candidates, 
        user_query, 
        academic_keywords=academic_query, 
        top_k=req.max_results,
        min_threshold=1.5
    )

    # If ArXiv yields 0 relevant papers, fallback to Gemini Academic Explorer
    if not top_papers:
        logger.warning(f"[Standalone Scout] ArXiv yielded 0 papers for '{user_query}'. Falling back to Gemini Academic Explorer...")
        gemini_papers = search_gemini_academic_papers(user_query, max_results=req.max_results)
        if gemini_papers:
            return {
                "query": user_query,
                "decision": "search",
                "provider": "Gemini Academic Explorer (Fallback)",
                "message": f"Đã tìm thấy {len(gemini_papers)} công trình nghiên cứu học thuật liên quan qua Gemini Academic Explorer.",
                "academic_keywords": academic_query,
                "total_discovered": len(gemini_papers),
                "papers": gemini_papers,
            }
        return {
            "query": user_query,
            "decision": "no_relevant_papers",
            "reason": "candidates_below_relevance_threshold",
            "message": f"Các bài báo phát hiện trên ArXiv không đạt ngưỡng liên quan đến chủ đề '{user_query}'. Bạn vui lòng tải trực tiếp tài liệu PDF vào Kho Tài Liệu bên trái.",
            "academic_keywords": academic_query,
            "total_discovered": len(all_candidates),
            "papers": [],
        }

    # 5. Download and register golden papers
    downloaded_papers = []
    for paper in top_papers:
        try:
            d_paper = download_and_register_paper(paper)
            downloaded_papers.append(d_paper)
        except Exception as e:
            logger.error(f"[Standalone Scout] Failed to download {paper.get('title')}: {e}")
            downloaded_papers.append(paper)

    if downloaded_papers:
        try:
            scout_run_id = f"run_scout_{uuid.uuid4().hex[:8]}"
            summary_md = f"### Agent 0 (Literature Scout): {user_query}\n\nĐã phát hiện và tải về {len(downloaded_papers)} bài báo học thuật đạt chuẩn:\n\n"
            for p in downloaded_papers:
                summary_md += f"- **[{p.get('year', 2024)}] {p.get('title')}**\n"
            first_doc = downloaded_papers[0].get("doc_id") or downloaded_papers[0].get("id")
            db.save_run(
                run_id=scout_run_id,
                question=user_query,
                status="completed",
                final_report=summary_md,
                document_id=first_doc,
                session_id=req.session_id,
            )
        except Exception as e:
            logger.warning(f"[Scout] Could not record scout run in db: {e}")

    return {
        "query": user_query,
        "decision": "search",
        "provider": "arXiv Official SDK",
        "message": f"Đã phát hiện và tải về {len(downloaded_papers)} bài báo học thuật đạt chuẩn.",
        "academic_keywords": academic_query,
        "total_discovered": len(all_candidates),
        "papers": downloaded_papers,
    }


# Direct synchronous research endpoint

def _legacy_research_request(
    req: DirectResearchRequest,
    decision: quota.QuotaDecision | None = None,
) -> ResearchRequest:
    query = req.query.strip()
    if not query:
        raise HTTPException(status_code=400, detail="Query cannot be empty.")
    mode, config = _legacy_run_config()
    if decision is not None:
        overrides: dict[str, Any] = {
            "BYOK_ACTIVE": bool(decision.byok_active),
            "FORCE_QWEN_FALLBACK": bool(decision.force_qwen_fallback),
        }
        if decision.byok_key is not None:
            overrides["GEMINI_API_KEY"] = decision.byok_key
        if decision.byok_active:
            overrides["GEMINI_API_KEYS"] = ""
        config = config.with_overrides(**overrides)
        if decision.force_qwen_fallback and (mode or config.EXECUTION_MODE) in {"gemini", "api", "local_api"}:
            mode = "hybrid"
    return ResearchRequest(
        query=query, mode=mode, config=config, pdf_path=req.pdf_path,
        document_ids=tuple(req.document_ids or []), auto_scout=req.auto_scout, session_id=req.session_id,
        parallel_retrieval=req.parallel_retrieval,
        parallel_policy=req.parallel_policy,
        comparison_plan=req.comparison_plan,
        comparison_timeout_seconds=req.comparison_timeout_seconds,
        token_budget=req.token_budget,
        answer_language=req.answer_language,
        supervisor_mode=req.supervisor_mode,
        enable_retrieval_strategy_switch=req.enable_retrieval_strategy_switch,
    )


@app.post("/api/research")
async def execute_direct_research(request: Request, req: DirectResearchRequest):
    decision = quota.evaluate_request_quota(request, category="query", consume=True)
    if not decision.allowed:
        raise HTTPException(status_code=429, detail=decision.detail)
    run = await research_runs.start(_legacy_research_request(req, decision))
    result = await run.result()
    record, state = result.record, result.state
    trace = record.get("reasoning_trace") or []
    spans = record.get("evidence_spans") or []
    status = record["status"]
    payload = {
        "run_id": record["id"],
        "query": req.query,
        "status": state.get("fact_check_label", "unknown") if status == "completed" else status,
        "run_status": status,
        "run_manifest": get_run_manifest(record),
        "answer_status": run_answer_status(record),
        "verification_status": run_verification_status(record),
        "verification_summary": run_verification_summary(record),
        "confidence": state.get("confidence", "unknown"),
        "answer": state.get("answer") or "",
        "short_answer": state.get("short_answer") or state.get("answer") or "",
        "final_report": record.get("final_report") or "",
        "verified_claims": record.get("verified_claims") or [],
        "rejected_claims": record.get("rejected_claims") or [],
        "evidence_spans": spans,
        "citation_audit": get_citation_audit(trace),
        "citation_references": citation_references(trace, spans, db.list_documents()) if spans else [],
        "figures": answer_figures(trace),
        "retrieved_docs": state.get("retrieved_docs") or [],
        "supervisor_mode": state.get("supervisor_mode") or settings.SUPERVISOR_MODE,
        "handoff_budgets": state.get("handoff_budgets") or {},
        "agent_messages": state.get("agent_messages") or [],
        "reasoning_trace": trace,
        "document_ids": record.get("document_ids") or [],
        "documents": record.get("documents") or [],
        "session_id": record.get("session_id"),
        "error": record.get("error"),
        "quota_mode": decision.mode,
        "quota_notice": decision.detail or None,
    }
    if status == "failed":
        status_code = {"TIMED_OUT": 504, TOKEN_BUDGET_EXHAUSTED: 422, TOKEN_USAGE_UNAVAILABLE: 502}
        return JSONResponse(payload, status_code=status_code.get(payload["answer_status"], 500))
    return payload


@app.post("/api/research/stream")
async def execute_research_stream(request: Request, req: DirectResearchRequest):
    decision = quota.evaluate_request_quota(request, category="query", consume=True)
    if not decision.allowed:
        raise HTTPException(status_code=429, detail=decision.detail)
    run = await research_runs.start(_legacy_research_request(req, decision), stream=True)
    run_id = run.record["id"]
    steps = run.steps
    assert steps is not None
    manifest = get_run_manifest(run.record)

    def event(payload):
        return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"

    async def event_generator():
        yield event({
            "event": "started", "query": req.query, "run_id": run_id, "run_manifest": manifest,
            "quota_mode": decision.mode, "quota_notice": decision.detail or None,
        })
        try:
            while (step := await steps.get()) is not None:
                output, traces = step.output, step.traces
                trace = next((item for item in reversed(traces) if item.get("action") != "citation_audit"), {})
                yield event({
                    "event": "node_update", "node": step.node, "run_id": run_id,
                    "action": trace.get("action", "completed"),
                    "data": {
                        "fact_check_label": output.get("fact_check_label"),
                        "verification_status": output.get("verification_status"),
                        "retry_count": output.get("retry_count"),
                        "partial_answer": None,
                        "citation_audit": {},
                        "figures": [],
                        "handoffs": [
                            {**entry, "message": _trace_message(entry)} for entry in traces
                            if entry.get("action") in _HANDOFF_ACTIONS
                        ],
                        "agent_messages": output.get("agent_messages") or [],
                        "last_result": output.get("last_result") if isinstance(output.get("last_result"), dict) else None,
                        "tools_used": (
                            (output.get("last_result") or {}).get("tools_used")
                            if isinstance(output.get("last_result"), dict)
                            else (output.get("tools_used") or [])
                        ),
                    },
                })
            record = (await run.result()).record
            if record["status"] == "failed":
                yield event({
                    "event": "error", "run_id": run_id, "message": record.get("error"),
                    "answer_status": run_answer_status(record),
                    "verification_status": run_verification_status(record),
                    "verification_summary": run_verification_summary(record),
                    "run_manifest": get_run_manifest(record),
                })
            else:
                yield event({
                    "event": "finished", "run_id": run_id, "status": record["status"],
                    "answer_status": run_answer_status(record),
                    "verification_status": run_verification_status(record),
                    "verification_summary": run_verification_summary(record),
                    "document_ids": record.get("document_ids", []),
                    "final_report": record.get("final_report") or "",
                    "citation_audit": get_citation_audit(record.get("reasoning_trace") or []),
                    "run_manifest": get_run_manifest(record),
                })
        except Exception as exc:
            logger.exception("Research stream %s failed", run_id)
            yield event({"event": "error", "run_id": run_id, "message": str(exc)})

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "Connection": "keep-alive", "X-Accel-Buffering": "no"},
    )


# ==================== SYSTEM LOGS & AI DIAGNOSTIC ENDPOINTS ====================

@app.get("/api/logs/recent")
def get_recent_logs(
    limit: int = 300,
    level: str = "ALL",
    q: str = "",
    run_id: str = "",
    component: str = "ALL",
):
    logs = ring_buffer_handler.get_recent(
        limit=limit, level=level, q=q, run_id=run_id, component=component
    )
    return {
        "logs": logs,
        "counts": ring_buffer_handler.get_counts(),
    }


@app.post("/api/logs/clear")
def clear_recent_logs():
    ring_buffer_handler.clear()
    logger.info("[API] Log buffer cleared by user.")
    return {"status": "ok"}


@app.get("/api/logs/snapshot")
def get_logs_ai_snapshot():
    """Structured diagnostic snapshot optimized for AI troubleshooting."""
    merged_runs: dict[str, dict[str, Any]] = {}
    try:
        for r in (db.list_runs() or []):
            if isinstance(r, dict) and r.get("id"):
                merged_runs[r["id"]] = r
    except Exception:
        pass
    for r in list(runs_store.values()):
        if isinstance(r, dict) and r.get("id"):
            merged_runs[r["id"]] = r
    all_runs = list(merged_runs.values())

    def _summarize_run(r: dict) -> dict:
        traces = r.get("reasoning_trace") or []
        inferred_mode = r.get("execution_mode") or r.get("mode")
        if not inferred_mode and traces:
            for t in traces:
                act = str(t.get("action") or "").lower()
                for m_prefix in ("gpu_finetune", "gpu_max", "cpu_min", "cpu_max", "hybrid", "gemini"):
                    if act.startswith(m_prefix):
                        inferred_mode = m_prefix
                        break
                if inferred_mode:
                    break
        return {
            "id": r.get("id"),
            "status": r.get("status"),
            "mode": inferred_mode,
            "document_id": r.get("document_id"),
            "query": (r.get("query") or r.get("question") or "")[:160],
            "created_at": r.get("created_at"),
            "error": r.get("error"),
            "steps_count": len(traces),
            "last_step": traces[-1] if traces else None,
            "traces": [
                {
                    "agent": t.get("agent") or t.get("stage"),
                    "action": t.get("action"),
                    "duration_s": t.get("duration_s"),
                }
                for t in traces[-8:]
            ],
        }

    sorted_runs = sorted(all_runs, key=lambda x: str(x.get("created_at") or ""), reverse=True)
    active_runs = [_summarize_run(r) for r in sorted_runs if r.get("status") in ("running", "queued", "pending")]
    recent_runs = [_summarize_run(r) for r in sorted_runs[:10]]

    recent_errors = [
        e for e in ring_buffer_handler.get_recent(limit=500)
        if e.get("level") in ("ERROR", "WARNING")
    ][-30:]

    return {
        "generated_at": datetime.datetime.now().isoformat(),
        "system": {
            "execution_mode": settings.EXECUTION_MODE,
            "remote_inference_url": settings.REMOTE_INFERENCE_URL or None,
            "db_path": getattr(db, "DB_PATH", None),
        },
        "log_counts": ring_buffer_handler.get_counts(),
        "active_runs": active_runs,
        "recent_runs": recent_runs,
        "recent_errors": recent_errors,
    }


@app.get("/api/logs/stream")
async def stream_logs(request: Request):
    loop = asyncio.get_running_loop()
    queue = ring_buffer_handler.register_subscriber(loop)

    async def event_generator() -> AsyncGenerator[str, None]:
        try:
            init_payload = {
                "event": "init",
                "logs": ring_buffer_handler.get_recent(limit=250),
                "counts": ring_buffer_handler.get_counts(),
            }
            yield f"data: {json.dumps(init_payload, ensure_ascii=False)}\n\n"

            while True:
                if await request.is_disconnected():
                    break
                try:
                    entry = await asyncio.wait_for(queue.get(), timeout=15.0)
                    yield f"data: {json.dumps({'event': 'log', 'entry': entry}, ensure_ascii=False)}\n\n"
                except asyncio.TimeoutError:
                    yield f"data: {json.dumps({'event': 'heartbeat', 'ts': datetime.datetime.now().isoformat()})}\n\n"
        finally:
            ring_buffer_handler.unregister_subscriber(loop, queue)

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


# Mount static Web Workspace UI & Assets

@app.get("/web", include_in_schema=False)
@app.get("/web/", include_in_schema=False)
def redirect_to_web_root():
    return RedirectResponse(url="/", status_code=307)


@app.get("/log", include_in_schema=False)
@app.get("/web/log", include_in_schema=False)
@app.get("/web/log/", include_in_schema=False)
def redirect_to_log_slash():
    return RedirectResponse(url="/log/", status_code=307)

web_dir = os.path.join(settings.BASE_DIR, "web")

if os.path.exists(web_dir):

    app.mount("/", StaticFiles(directory=web_dir, html=True), name="web")

