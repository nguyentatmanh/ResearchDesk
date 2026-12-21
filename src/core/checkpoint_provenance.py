"""Input signatures are separate from idempotency keys and contain no credentials."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Mapping

from core.config import get_run_settings
from core.document_identity import canonical_path
from core.pdf_ingest import EXTRACTOR_VERSION


SCHEMA_VERSION = 2


def fingerprint(value: Any) -> str:
    data = json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), default=str)
    return hashlib.sha256(data.encode("utf-8")).hexdigest()


def config_identity(config=None, mode=None) -> dict:
    config = config or get_run_settings()
    keys = ("DEFAULT_LLM_MODEL", "FALLBACK_LLM_MODEL", "EMBEDDING_MODEL", "RERANKER_MODEL",
            "FIGURE_VISION_MODEL", "FIGURE_OCR_LANGUAGE", "FIGURE_VISION_PROVIDER",
            "LOCAL_CPU_MODEL", "OPENAI_MODEL", "DEEPSEEK_MODEL", "MAX_RETRIEVED_CHUNKS")
    return {
        "extractor_version": EXTRACTOR_VERSION,
        "models": {key: getattr(config, key, None) for key in keys},
        "modes": {role: mode or config.get_agent_mode(role)
                  for role in ("retrieval", "reader", "summarizer", "fact_checker", "writer")},
    }


def checkpoint_metadata(state: Mapping, config=None, mode=None) -> dict:
    scope = [{"id": s.get("id"), "path": canonical_path(s.get("path")),
              "sha256": s.get("sha256")} for s in state.get("document_scope") or []]
    dependencies = {k: v.get("input_fingerprint") for k, v in (state.get("committed_task_commits") or {}).items()
                    if isinstance(v, Mapping)}
    return {"schema_version": SCHEMA_VERSION, "manifest": scope,
            "input_fingerprint": fingerprint(state), "configuration": config_identity(config, mode),
            "dependencies": dependencies}


def verify_checkpoint(state: dict, metadata: dict, config, mode, *, sources=None) -> None:
    if not metadata or metadata.get("schema_version") != SCHEMA_VERSION:
        raise ValueError("checkpoint_unverified")
    expected = checkpoint_metadata(state, config, mode)
    if metadata != expected:
        raise ValueError("input_changed")
    manifest = expected["manifest"]
    if not manifest or any(not doc["path"] or not doc["id"] or not doc["sha256"] for doc in manifest):
        raise ValueError("checkpoint_unverified")
    if sources is not None:
        actual = checkpoint_metadata({"document_scope": sources}, config, mode)["manifest"]
        if actual != manifest:
            raise ValueError("source_unavailable" if len(actual) < len(manifest) else "source_changed")
    for doc in manifest:
        try:
            with Path(doc["path"]).open("rb") as stream:
                digest = hashlib.file_digest(stream, "sha256").hexdigest()
        except OSError as exc:
            raise ValueError("source_unavailable") from exc
        if digest != doc["sha256"]:
            raise ValueError("source_changed")
    by_path = {doc["path"]: doc["sha256"] for doc in manifest}
    for row in [*state.get("retrieved_docs", []), *state.get("source_units", []), *state.get("evidence_spans", [])]:
        sha = row.get("document_sha256")
        source = canonical_path(row.get("source_path"))
        if (source and source not in by_path) or (sha and sha not in ([by_path[source]] if source else by_path.values())):
            raise ValueError("source_changed")


def task_fingerprint(task, state: Mapping, config=None, mode=None) -> str:
    role_keys = {
        "reader": ("retrieved_docs",),
        "summarizer": ("source_units",),
        "fact_checker": ("source_units", "claims", "evidence_spans"),
        "writer": ("verified_claims", "rejected_claims", "evidence_spans"),
    }
    keys = ("query", "resolved_query", "pdf_paths", "document_scope", "retrieval_scope", "answer_language",
            *role_keys.get(task.role, ()))
    fields = ("role", "objective", "focus", "source_ids", "round_index", "dependencies",
              "depends_on_success", "depends_on_terminal")
    meta = {k: v for k, v in task.metadata.items() if k not in {"run_id", "source_run_id"}}
    return fingerprint([{key: state.get(key) for key in keys},
                        {key: getattr(task, key) for key in fields}, meta, config_identity(config, mode)])
