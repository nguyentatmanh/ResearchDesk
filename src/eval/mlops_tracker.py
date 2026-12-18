"""
Lightweight, Practical MLOps Experiment Tracker & Model Promotion Gate.

Persists structured benchmark & fine-tuning experiment runs to `src/eval/mlops_runs.jsonl`
(with optional transparent sync to MLflow when `MLFLOW_TRACKING_URI` is set and `mlflow` is installed),
and enforces strict promotion gates before any candidate model can replace production weights.
"""

from __future__ import annotations

import datetime
import json
import os
import uuid
from pathlib import Path
from typing import Any, Mapping

DEFAULT_RUNS_PATH = Path(__file__).resolve().parent / "mlops_runs.jsonl"


def log_experiment_run(
    run_name: str,
    metrics: Mapping[str, float | int | bool | None],
    *,
    params: Mapping[str, Any] | None = None,
    tags: Mapping[str, str] | None = None,
    runs_path: str | Path | None = None,
) -> dict[str, Any]:
    """Append a normalized experiment record to JSONL and optionally mirror to MLflow."""
    target = Path(runs_path) if runs_path is not None else DEFAULT_RUNS_PATH
    target.parent.mkdir(parents=True, exist_ok=True)

    clean_metrics: dict[str, Any] = {}
    for k, v in (metrics or {}).items():
        if v is None:
            continue
        if isinstance(v, bool):
            clean_metrics[str(k)] = v
        elif isinstance(v, (int, float)):
            clean_metrics[str(k)] = round(float(v), 6) if isinstance(v, float) else int(v)

    record = {
        "run_id": f"exp_{uuid.uuid4().hex[:10]}",
        "run_name": str(run_name or "unnamed_run").strip(),
        "timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "metrics": clean_metrics,
        "params": dict(params or {}),
        "tags": {str(k): str(v) for k, v in (tags or {}).items()},
    }

    with target.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, ensure_ascii=False) + "\n")

    if os.getenv("MLFLOW_TRACKING_URI", "").strip():
        try:
            import mlflow  # type: ignore

            mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "").strip())
            with mlflow.start_run(run_name=record["run_name"]):
                for pk, pv in record["params"].items():
                    mlflow.log_param(str(pk), str(pv)[:250])
                for mk, mv in clean_metrics.items():
                    if isinstance(mv, (int, float)) and not isinstance(mv, bool):
                        mlflow.log_metric(mk, float(mv))
                for tk, tv in record["tags"].items():
                    mlflow.set_tag(tk, tv)
        except Exception:
            pass

    return record


def load_experiment_runs(runs_path: str | Path | None = None) -> list[dict[str, Any]]:
    """Read logged experiment runs chronologically from JSONL."""
    target = Path(runs_path) if runs_path is not None else DEFAULT_RUNS_PATH
    if not target.is_file():
        return []
    out: list[dict[str, Any]] = []
    for line in target.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
            if isinstance(obj, dict):
                out.append(obj)
        except Exception:
            continue
    return out


def check_promotion_gate(
    candidate_metrics: Mapping[str, Any],
    baseline_metrics: Mapping[str, Any],
    *,
    primary_metric: str = "primary_score",
    max_primary_drop: float = 0.005,
    max_false_support_increase: float = 0.0,
) -> dict[str, Any]:
    """
    Evaluate whether a candidate model passes all mandatory promotion gates:
      1. M0 mechanism gate must be exact 60/60 good AND 60/60 bad traps caught.
      2. Zero regression on critical CONTRADICT -> SUPPORT inversions.
      3. `false_support_rate` must not increase beyond `max_false_support_increase`.
      4. `primary_metric` (e.g., Macro-F1 or NDCG@5) must not drop by more than `max_primary_drop`.
    """
    reasons: list[str] = []

    m0_good = int(candidate_metrics.get("m0_good_passed", 0) or 0)
    m0_bad = int(candidate_metrics.get("m0_bad_traps_caught", 0) or 0)
    if m0_good < 60 or m0_bad < 60:
        reasons.append(f"M0 gate failed ({m0_good}/60 good, {m0_bad}/60 bad traps; required 60/60).")

    cand_c2s = int(candidate_metrics.get("contradict_to_support", 0) or 0)
    base_c2s = int(baseline_metrics.get("contradict_to_support", 0) or 0)
    if cand_c2s > base_c2s:
        reasons.append(f"CONTRADICT -> SUPPORT regression: candidate={cand_c2s} > baseline={base_c2s}.")

    if "false_support_rate" in candidate_metrics and "false_support_rate" in baseline_metrics:
        cand_fs = float(candidate_metrics["false_support_rate"])
        base_fs = float(baseline_metrics["false_support_rate"])
        if cand_fs > base_fs + float(max_false_support_increase):
            reasons.append(
                f"false_support_rate increased: candidate={cand_fs:.4f} > baseline={base_fs:.4f}."
            )

    if primary_metric in candidate_metrics and primary_metric in baseline_metrics:
        cand_p = float(candidate_metrics[primary_metric])
        base_p = float(baseline_metrics[primary_metric])
        if cand_p < base_p - float(max_primary_drop):
            reasons.append(
                f"{primary_metric} regressed: candidate={cand_p:.4f} < baseline={base_p:.4f} - {max_primary_drop:.4f}."
            )

    return {
        "approved": len(reasons) == 0,
        "reasons": reasons,
        "primary_metric": primary_metric,
        "candidate": dict(candidate_metrics),
        "baseline": dict(baseline_metrics),
    }
