"""
Modal.com Serverless Full-Stack Web App Container (Container 3) for Research-Assist.

Hosts FastAPI + ResearchDesk Web UI (`src/api/app.py` + `src/web/`) on CPU (2 cores / 4 GB RAM)
with scale-to-zero (`min_containers=0`, `max_containers=1`, `scaledown_window=300`) and persistent
Modal Volume v2 storage (`/app_data`) for `workspace.db`, uploaded PDFs, indexes, artifacts, and
`feedback_queue.jsonl`.

Deploy:
    python -m modal deploy modal_deploy/modal_web.py
"""

from __future__ import annotations

import os
import sys
import threading
import time
from pathlib import Path

import modal

APP_NAME = os.getenv("MODAL_WEB_APP_NAME", "research-assist-web")
APP_DATA_VOLUME_NAME = os.getenv("MODAL_APP_DATA_VOLUME_NAME", "research-assist-app-data")
SECRET_NAME = os.getenv("MODAL_SECRET_NAME", "research-assist-secrets")
APP_DATA_MOUNT = "/app_data"
SCALEDOWN_SECONDS = int(os.getenv("MODAL_WEB_SCALEDOWN_SECONDS", "300"))

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"
REQ_FILE = REPO_ROOT / "requirements.txt"
REGISTRY_FILE = REPO_ROOT / "modal_deploy" / "model_registry.json"

app_data_volume = modal.Volume.from_name(
    APP_DATA_VOLUME_NAME,
    create_if_missing=True,
    version=2,
)

web_image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("tesseract-ocr", "tesseract-ocr-eng", "tesseract-ocr-vie")
    .pip_install_from_requirements(str(REQ_FILE))
    .env(
        {
            "PYTHONPATH": "/app/src:/app",
            "PYTHONUTF8": "1",
            "PYTHON_DOTENV_DISABLED": "1",
            "DATA_DIR": f"{APP_DATA_MOUNT}/data",
            "WORKSPACE_DB_PATH": f"{APP_DATA_MOUNT}/data/workspace.db",
            "INDEX_DIR": f"{APP_DATA_MOUNT}/data/index",
            "CORPUS_PATH": f"{APP_DATA_MOUNT}/data/corpus.jsonl",
            "UPLOAD_DIR": f"{APP_DATA_MOUNT}/uploads",
            "ARTIFACTS_DIR": f"{APP_DATA_MOUNT}/artifacts",
            "SQLITE_JOURNAL_MODE": "DELETE",
            "TRUST_PROXY_HEADERS": "true",
            "MODAL_SERVERLESS_MODE": "true",
            "EXECUTION_MODE": "hybrid",
            "HYBRID_PROVIDER_PROFILE": "gemini_first",
            "PLANNER_LLM_HIGH_COMPLEXITY_ONLY": "true",
            "MODAL_REMOTE_LAYOUT_ENABLED": "false",
            "FIGURE_VISION_PROVIDER": "auto",
            "FIGURE_OCR_LANGUAGE": "eng+vie",
            "DEFAULT_LLM_MODEL": "gemini-2.5-flash",
            "FALLBACK_LLM_MODEL": "gemini-2.5-flash-lite",
            "EMBEDDING_MODEL": "Qwen/Qwen3-Embedding-8B",
            "MODAL_EMBEDDING_MAX_TOKENS": "2048",
        }
    )
    .add_local_dir(
        str(SRC_DIR),
        remote_path="/app/src",
        ignore=[
            "**/__pycache__/**",
            "**/*.pyc",
            "data/**",
            "uploads/**",
            "artifacts/**",
            "tests/**",
            ".env",
        ],
    )
)
if REGISTRY_FILE.is_file():
    web_image = web_image.add_local_file(
        str(REGISTRY_FILE),
        remote_path="/app/modal_deploy/model_registry.json",
    )

app = modal.App(APP_NAME)


@app.cls(
    cpu=2.0,
    memory=4096,
    image=web_image,
    volumes={APP_DATA_MOUNT: app_data_volume},
    secrets=[modal.Secret.from_name(SECRET_NAME)],
    min_containers=0,
    max_containers=1,
    scaledown_window=SCALEDOWN_SECONDS,
    timeout=600,
)
@modal.concurrent(max_inputs=50)
class WebApp:
    @modal.enter()
    def startup(self):
        self._commit_lock = threading.Lock()
        self._last_commit_ts = 0.0

        try:
            app_data_volume.reload()
        except Exception as exc:
            print(f"[WebApp] Volume reload note: {exc}")

        for sub in ("data", "data/index", "uploads", "artifacts"):
            Path(APP_DATA_MOUNT, sub).mkdir(parents=True, exist_ok=True)

        for p in ("/app/src", "/app"):
            if p not in sys.path:
                sys.path.insert(0, p)

        from core import db

        db.init_db()
        db.register_persistence_hook(self._debounced_commit)
        print(f"[WebApp] Initialized persistent workspace at {db.DB_PATH} (journal={os.getenv('SQLITE_JOURNAL_MODE')})")

    def _debounced_commit(self, reason: str = "") -> None:
        """Persist writes to Modal Volume safely with a short debounce to avoid lock contention."""
        now = time.monotonic()
        with self._commit_lock:
            if reason not in {"document_upload", "run_finished", "user_feedback", "shutdown"} and (now - self._last_commit_ts) < 2.0:
                return
            try:
                from core import db

                db.checkpoint_and_flush()
                app_data_volume.commit()
                self._last_commit_ts = time.monotonic()
            except Exception as exc:
                print(f"[WebApp] Volume commit note ({reason}): {exc}")

    @modal.exit()
    def shutdown(self):
        self._debounced_commit("shutdown")
        print("[WebApp] Flushed SQLite & committed /app_data Volume before scale-down.")

    @modal.asgi_app(label=os.getenv("MODAL_WEB_LABEL", "researchdesk"))
    def web(self):
        for p in ("/app/src", "/app"):
            if p not in sys.path:
                sys.path.insert(0, p)

        from api.app import app as fastapi_app

        return fastapi_app
