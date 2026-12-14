"""
Phase 4b: EvidenceUnit Confidence Calibration & Calibration Metrics (ECE / MCE / Brier Score).

Provides:
  1. Standard probability calibration diagnostics (`compute_brier_score`, `compute_ece`,
     `compute_calibration_summary`) with per-bin and per-extraction-method breakdowns.
  2. Structural & lexical quality feature extraction for EvidenceUnits (`extract_unit_quality_features`)
     so corrupted OCR, mojibake, missing PDF geometry, or low-precision fallbacks are penalized cleanly.
  3. Deterministic pure-Python Platt-scaled `EvidenceConfidenceCalibrator` with regularized
     log-loss fitting (`fit()`), idempotent `calibrate_unit()`, and before/after calibration
     evaluation (`evaluate_before_after()`), requiring zero external ML dependencies.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
import math
import re
from typing import Any, Mapping, Sequence


CALIBRATION_VERSION = "platt_signal_v1"

_VALID_CHAR_RE = re.compile(
    r"[A-Za-z0-9À-ỹΑ-Ωα-ω.,;:?!()%+\-*/=<>≤≥≠±×·'\"\[\]{}\\|/_@#&$^~°]",
    re.UNICODE,
)
_MOJIBAKE_RUN_RE = re.compile(r"(?:\ufffd|[^\w\sÀ-ỹΑ-Ωα-ω.,;:?!()%+\-*/=<>≤≥≠±×·'\"\[\]{}\\|/_@#&$^~°]{3,})")


def _clamp01(value: Any, default: float = 0.5) -> float:
    try:
        if value is None or isinstance(value, bool):
            return max(0.0, min(1.0, float(default)))
        v = float(value)
        if not math.isfinite(v):
            return max(0.0, min(1.0, float(default)))
        return max(0.0, min(1.0, v))
    except (TypeError, ValueError):
        return max(0.0, min(1.0, float(default)))


def _sigmoid(z: float) -> float:
    if z >= 0.0:
        ez = math.exp(-min(z, 60.0))
        return 1.0 / (1.0 + ez)
    ez = math.exp(max(z, -60.0))
    return ez / (1.0 + ez)


def _logit(p: float, eps: float = 1e-4) -> float:
    pc = max(eps, min(1.0 - eps, float(p)))
    return math.log(pc / (1.0 - pc))


def extraction_method_family(method: str | None) -> str:
    """Groups fine-grained `extraction_method` identifiers into canonical calibration families."""
    m = str(method or "").strip().lower()
    if m in {"native_text", "native_text_2col", "plain_text", "figure_caption", "figure_reference"}:
        return "native_text"
    if m.startswith("table_"):
        return "structured_table"
    if m.startswith("equation_"):
        return "equation"
    if m.startswith(("chart_", "diagram_")) or m in {"figure_embedded_text", "figure_geometry", "figure_vision"}:
        return "chart_diagram"
    return "ocr_and_fallback"


# =====================================================================
# 1. Exact Calibration Diagnostics (Brier Score, ECE, MCE)
# =====================================================================

def compute_brier_score(
    confidences: Sequence[float],
    outcomes: Sequence[float | int | bool],
) -> float:
    """Computes exact Brier Score: mean((p_i - y_i)^2) in [0.0, 1.0]. Lower is better."""
    n = min(len(confidences), len(outcomes))
    if n == 0:
        return 0.0
    total = 0.0
    for p_raw, y_raw in zip(confidences[:n], outcomes[:n]):
        p = _clamp01(p_raw, default=0.5)
        y = 1.0 if y_raw is True else (0.0 if y_raw is False else _clamp01(y_raw, default=0.0))
        diff = p - y
        total += diff * diff
    return round(total / float(n), 6)


def compute_ece(
    confidences: Sequence[float],
    outcomes: Sequence[float | int | bool],
    *,
    num_bins: int = 10,
) -> dict[str, Any]:
    """
    Computes Expected Calibration Error (ECE) and Maximum Calibration Error (MCE) using
    standard equal-width probability bins on [0.0, 1.0].
    """
    m_bins = max(2, int(num_bins or 10))
    n = min(len(confidences), len(outcomes))
    if n == 0:
        return {
            "n": 0,
            "num_bins": m_bins,
            "ece": 0.0,
            "mce": 0.0,
            "avg_confidence": 0.0,
            "empirical_accuracy": 0.0,
            "overconfidence_gap": 0.0,
            "bins": [],
        }

    buckets: list[list[tuple[float, float]]] = [[] for _ in range(m_bins)]
    p_sum = 0.0
    y_sum = 0.0
    for p_raw, y_raw in zip(confidences[:n], outcomes[:n]):
        p = _clamp01(p_raw, default=0.5)
        y = 1.0 if y_raw is True else (0.0 if y_raw is False else _clamp01(y_raw, default=0.0))
        idx = min(m_bins - 1, int(p * m_bins))
        buckets[idx].append((p, y))
        p_sum += p
        y_sum += y

    ece = 0.0
    mce = 0.0
    bin_rows: list[dict[str, Any]] = []
    width = 1.0 / float(m_bins)
    for b_idx, items in enumerate(buckets):
        low = round(b_idx * width, 4)
        high = round((b_idx + 1) * width, 4)
        cnt = len(items)
        if cnt == 0:
            continue
        avg_c = sum(p for p, _ in items) / float(cnt)
        emp_a = sum(y for _, y in items) / float(cnt)
        gap = abs(avg_c - emp_a)
        ece += (cnt / float(n)) * gap
        if gap > mce:
            mce = gap
        bin_rows.append({
            "bin_index": b_idx,
            "bin_low": low,
            "bin_high": high,
            "count": cnt,
            "avg_confidence": round(avg_c, 4),
            "empirical_accuracy": round(emp_a, 4),
            "abs_gap": round(gap, 4),
        })

    avg_conf = p_sum / float(n)
    emp_acc = y_sum / float(n)
    return {
        "n": n,
        "num_bins": m_bins,
        "ece": round(ece, 6),
        "mce": round(mce, 6),
        "avg_confidence": round(avg_conf, 4),
        "empirical_accuracy": round(emp_acc, 4),
        "overconfidence_gap": round(avg_conf - emp_acc, 4),
        "bins": bin_rows,
    }


def compute_calibration_summary(
    samples: Sequence[Mapping[str, Any]],
    *,
    num_bins: int = 10,
    conf_key: str = "confidence",
    outcome_key: str = "correct",
    method_key: str = "extraction_method",
) -> dict[str, Any]:
    """Computes global ECE, MCE, Brier Score, overconfidence gap, and per-method breakdown."""
    confs: list[float] = []
    outs: list[float] = []
    by_method: dict[str, tuple[list[float], list[float]]] = defaultdict(lambda: ([], []))

    for item in samples or ():
        if not isinstance(item, Mapping):
            continue
        if conf_key not in item or outcome_key not in item:
            continue
        p = _clamp01(item[conf_key], default=0.5)
        raw_y = item[outcome_key]
        y = 1.0 if raw_y is True else (0.0 if raw_y is False else _clamp01(raw_y, default=0.0))
        method = str(item.get(method_key) or "unknown").strip() or "unknown"
        confs.append(p)
        outs.append(y)
        by_method[method][0].append(p)
        by_method[method][1].append(y)

    ece_info = compute_ece(confs, outs, num_bins=num_bins)
    brier = compute_brier_score(confs, outs)

    method_rows: dict[str, dict[str, Any]] = {}
    for method in sorted(by_method):
        m_confs, m_outs = by_method[method]
        m_ece = compute_ece(m_confs, m_outs, num_bins=min(num_bins, max(2, len(m_confs))))
        method_rows[method] = {
            "n": len(m_confs),
            "avg_confidence": m_ece["avg_confidence"],
            "empirical_accuracy": m_ece["empirical_accuracy"],
            "overconfidence_gap": m_ece["overconfidence_gap"],
            "brier_score": compute_brier_score(m_confs, m_outs),
            "ece": m_ece["ece"],
        }

    return {
        "n": ece_info["n"],
        "num_bins": ece_info["num_bins"],
        "ece": ece_info["ece"],
        "mce": ece_info["mce"],
        "brier_score": brier,
        "avg_confidence": ece_info["avg_confidence"],
        "empirical_accuracy": ece_info["empirical_accuracy"],
        "overconfidence_gap": ece_info["overconfidence_gap"],
        "bins": ece_info["bins"],
        "by_extraction_method": method_rows,
    }


# =====================================================================
# 2. Structural & Lexical Quality Signals for EvidenceUnits
# =====================================================================

def _has_valid_bbox(raw_bbox: Any) -> bool:
    if not isinstance(raw_bbox, (list, tuple)) or len(raw_bbox) < 4:
        return False
    try:
        x0, y0, x1, y1 = (float(raw_bbox[0]), float(raw_bbox[1]), float(raw_bbox[2]), float(raw_bbox[3]))
    except (TypeError, ValueError):
        return False
    return x1 > x0 and y1 > y0


def extract_unit_quality_features(
    text: str,
    *,
    extraction_method: str = "native_text",
    unit_type: str = "text",
    bbox: Any = None,
) -> dict[str, float]:
    """
    Extracts deterministic extraction-fidelity signals from an EvidenceUnit without calling any model:
      - `lexical_cleanliness`: valid printable alphanumeric/Vietnamese/math ratio in [0, 1].
      - `mojibake_ratio`: fraction of replacement/corrupted glyph runs.
      - `has_bbox`: 1.0 when valid PDF geometry is present (always 1.0 for plain_text).
      - `density_score`: 1.0 for normal units; scaled down for ultra-short fragments.
      - `quality_penalty`: bounded reliability penalty in [0.0, 0.45]; strictly 0.0 for clean units.
    """
    clean = (text or "").strip()
    non_ws = [ch for ch in clean if not ch.isspace()]
    method_l = str(extraction_method or "native_text").strip().lower()
    utype_l = str(unit_type or "text").strip().lower()

    if not non_ws:
        return {
            "lexical_cleanliness": 0.0,
            "mojibake_ratio": 1.0,
            "has_bbox": 1.0 if (method_l == "plain_text" or _has_valid_bbox(bbox)) else 0.0,
            "density_score": 0.0,
            "quality_penalty": 0.45,
        }

    valid_chars = sum(1 for ch in non_ws if _VALID_CHAR_RE.match(ch))
    lexical_cleanliness = valid_chars / float(len(non_ws))
    mojibake_hits = sum(len(m.group(0)) for m in _MOJIBAKE_RUN_RE.finditer(clean))
    mojibake_ratio = min(1.0, mojibake_hits / float(len(non_ws)))

    has_bbox = 1.0 if (method_l == "plain_text" or _has_valid_bbox(bbox)) else 0.0
    if utype_l in {"equation", "table", "chart", "diagram"} or len(non_ws) >= 12:
        density_score = 1.0
    else:
        density_score = max(0.35, len(non_ws) / 12.0)

    penalty = 0.0
    if lexical_cleanliness < 0.85:
        penalty += min(0.30, (0.85 - lexical_cleanliness) * 0.70)
    if mojibake_ratio > 0.02:
        penalty += min(0.20, mojibake_ratio * 0.90)
    if density_score < 1.0:
        penalty += (1.0 - density_score) * 0.15
    if has_bbox < 1.0 and method_l not in {"plain_text", "figure_reference"}:
        # Missing PDF bounding box lowers provenance reliability moderately on PDF extractions
        penalty += 0.05

    return {
        "lexical_cleanliness": round(lexical_cleanliness, 4),
        "mojibake_ratio": round(mojibake_ratio, 4),
        "has_bbox": has_bbox,
        "density_score": round(density_score, 4),
        "quality_penalty": round(min(0.45, max(0.0, penalty)), 4),
    }


# =====================================================================
# 3. Deterministic Platt + Signal Confidence Calibrator
# =====================================================================

DEFAULT_FAMILY_PLATT_PARAMS: dict[str, tuple[float, float]] = {
    # Clean native text & vector tables keep high calibrated confidence (>= 0.90) with mild smoothing
    "native_text": (0.95, 0.0),
    "structured_table": (0.92, -0.08),
    "equation": (0.90, -0.10),
    # Axis-estimated charts & visual diagrams are mildly shrunk to counter heuristic overconfidence
    "chart_diagram": (0.88, -0.14),
    # OCR & raw fallback carry the largest overconfidence gap in real PDFs -> stronger damping
    "ocr_and_fallback": (0.82, -0.24),
}


@dataclass
class EvidenceConfidenceCalibrator:
    """
    Calibrates raw `EvidenceUnit.confidence` scores using per-family Platt scaling in log-odds space
    combined with deterministic extraction-fidelity penalties (`extract_unit_quality_features`).
    """

    global_params: tuple[float, float] = (0.92, -0.06)
    family_params: dict[str, tuple[float, float]] = field(
        default_factory=lambda: dict(DEFAULT_FAMILY_PLATT_PARAMS)
    )
    apply_quality_penalty: bool = True
    version: str = CALIBRATION_VERSION
    calibration_mode: str = "prior_heuristic"

    def predict(
        self,
        raw_confidence: float,
        extraction_method: str = "native_text",
        *,
        text: str = "",
        bbox: Any = None,
        unit_type: str = "text",
    ) -> float:
        """Returns calibrated confidence in [0.05, 0.99]."""
        p_raw = _clamp01(raw_confidence, default=0.85)
        fam = extraction_method_family(extraction_method)
        a, b = self.family_params.get(fam, self.global_params)
        p_platt = _sigmoid(a * _logit(p_raw) + b)

        penalty = 0.0
        if self.apply_quality_penalty and text is not None:
            feats = extract_unit_quality_features(
                text,
                extraction_method=extraction_method,
                unit_type=unit_type,
                bbox=bbox,
            )
            penalty = feats["quality_penalty"]

        calibrated = p_platt * (1.0 - penalty)
        return round(max(0.05, min(0.99, calibrated)), 4)

    def calibrate_unit(self, unit: Mapping[str, Any], *, inplace: bool = False) -> dict[str, Any]:
        """
        Idempotently calibrates an EvidenceUnit dict while preserving `metadata["raw_confidence"]`.
        Repeated calls calibrate from `raw_confidence`, never compounding shrinkage.
        """
        out = unit if (inplace and isinstance(unit, dict)) else dict(unit)
        meta = dict(out.get("metadata") or {}) if isinstance(out.get("metadata"), Mapping) else {}
        method = str(out.get("extraction_method") or meta.get("extraction_method") or "native_text")
        utype = str(out.get("unit_type") or "text")
        text = str(out.get("text") or out.get("content") or "")
        bbox = out.get("bbox")

        raw_conf = meta.get("raw_confidence")
        if raw_conf is None:
            raw_conf = out.get("confidence", 0.90)
        raw_val = round(_clamp01(raw_conf, default=0.90), 4)

        cal_val = self.predict(
            raw_val,
            method,
            text=text,
            bbox=bbox,
            unit_type=utype,
        )
        meta["raw_confidence"] = raw_val
        meta["confidence_calibration"] = self.version
        out["metadata"] = meta
        out["confidence"] = cal_val
        if isinstance(out.get("provenance"), list) and out["provenance"]:
            prov0 = out["provenance"][0]
            if isinstance(prov0, dict):
                prov0 = dict(prov0)
                prov0["confidence"] = cal_val
                out["provenance"] = [prov0, *out["provenance"][1:]]
        return out

    @staticmethod
    def _fit_platt_pair(
        logits: Sequence[float],
        outcomes: Sequence[float],
        *,
        init_a: float = 1.0,
        init_b: float = 0.0,
        lr: float = 0.25,
        steps: int = 300,
        l2: float = 1e-3,
    ) -> tuple[float, float]:
        """Pure-Python convex L2-regularized logistic regression in log-odds space."""
        n = min(len(logits), len(outcomes))
        if n == 0:
            return (round(init_a, 4), round(init_b, 4))
        a = float(init_a)
        b = float(init_b)
        inv_n = 1.0 / float(n)
        for step in range(max(1, int(steps))):
            grad_a = 0.0
            grad_b = 0.0
            for x, y in zip(logits[:n], outcomes[:n]):
                pred = _sigmoid(a * x + b)
                err = pred - y
                grad_a += err * x
                grad_b += err
            # Regularize gently toward identity (a=1, b=0) to avoid degenerate slopes on small sets
            grad_a = grad_a * inv_n + l2 * (a - 1.0)
            grad_b = grad_b * inv_n + l2 * b
            step_lr = lr / (1.0 + 0.005 * step)
            a = max(0.15, min(3.0, a - step_lr * grad_a))
            b = max(-4.0, min(4.0, b - step_lr * grad_b))
        return (round(a, 4), round(b, 4))

    @classmethod
    def fit(
        cls,
        samples: Sequence[Mapping[str, Any]],
        *,
        lr: float = 0.25,
        steps: int = 300,
        l2: float = 2e-3,
        per_family: bool = True,
        min_family_samples: int = 4,
        apply_quality_penalty: bool = True,
    ) -> "EvidenceConfidenceCalibrator":
        """
        Fits Platt calibration parameters `(a, b)` on labeled extraction samples containing:
          `confidence` (raw score in [0, 1]), `correct` (bool/0/1), `extraction_method`,
          and optionally `text`, `bbox`, `unit_type`.
        """
        all_logits: list[float] = []
        all_outcomes: list[float] = []
        by_family: dict[str, tuple[list[float], list[float]]] = defaultdict(lambda: ([], []))

        for item in samples or ():
            if not isinstance(item, Mapping):
                continue
            if "confidence" not in item or "correct" not in item:
                continue
            p_raw = _clamp01(item["confidence"], default=0.5)
            method = str(item.get("extraction_method") or "native_text")
            if apply_quality_penalty and item.get("text") is not None:
                feats = extract_unit_quality_features(
                    str(item.get("text") or ""),
                    extraction_method=method,
                    unit_type=str(item.get("unit_type") or "text"),
                    bbox=item.get("bbox"),
                )
                p_eff = max(1e-4, min(1.0 - 1e-4, p_raw * (1.0 - feats["quality_penalty"])))
            else:
                p_eff = p_raw
            x = _logit(p_eff)
            raw_y = item["correct"]
            y = 1.0 if raw_y is True else (0.0 if raw_y is False else _clamp01(raw_y, default=0.0))
            fam = extraction_method_family(method)
            all_logits.append(x)
            all_outcomes.append(y)
            by_family[fam][0].append(x)
            by_family[fam][1].append(y)

        global_ab = cls._fit_platt_pair(all_logits, all_outcomes, lr=lr, steps=steps, l2=l2)
        fam_params: dict[str, tuple[float, float]] = dict(DEFAULT_FAMILY_PLATT_PARAMS)
        if per_family:
            for fam, (f_logits, f_outs) in by_family.items():
                if len(f_logits) >= max(2, int(min_family_samples)):
                    fam_params[fam] = cls._fit_platt_pair(
                        f_logits,
                        f_outs,
                        init_a=global_ab[0],
                        init_b=global_ab[1],
                        lr=lr,
                        steps=steps,
                        l2=l2,
                    )
                else:
                    fam_params[fam] = global_ab

        return cls(
            global_params=global_ab,
            family_params=fam_params,
            apply_quality_penalty=apply_quality_penalty,
            version=f"{CALIBRATION_VERSION}_fitted",
            calibration_mode="fitted_ground_truth",
        )

    def evaluate_before_after(
        self,
        samples: Sequence[Mapping[str, Any]],
        *,
        num_bins: int = 10,
    ) -> dict[str, Any]:
        """Compares raw vs calibrated ECE, MCE, Brier Score, and overconfidence gap on labeled samples."""
        raw_rows: list[dict[str, Any]] = []
        cal_rows: list[dict[str, Any]] = []

        for item in samples or ():
            if not isinstance(item, Mapping):
                continue
            if "confidence" not in item or "correct" not in item:
                continue
            p_raw = _clamp01(item["confidence"], default=0.5)
            method = str(item.get("extraction_method") or "native_text")
            cal_p = self.predict(
                p_raw,
                method,
                text=str(item.get("text") or "") if "text" in item else "",
                bbox=item.get("bbox"),
                unit_type=str(item.get("unit_type") or "text"),
            )
            raw_rows.append({
                "confidence": p_raw,
                "correct": item["correct"],
                "extraction_method": method,
            })
            cal_rows.append({
                "confidence": cal_p,
                "correct": item["correct"],
                "extraction_method": method,
            })

        raw_sum = compute_calibration_summary(raw_rows, num_bins=num_bins)
        cal_sum = compute_calibration_summary(cal_rows, num_bins=num_bins)
        ece_red = round(raw_sum["ece"] - cal_sum["ece"], 6)
        brier_red = round(raw_sum["brier_score"] - cal_sum["brier_score"], 6)
        return {
            "n_samples": raw_sum["n"],
            "calibration_version": self.version,
            "raw_ece": raw_sum["ece"],
            "calibrated_ece": cal_sum["ece"],
            "ece_reduction": ece_red,
            "raw_brier_score": raw_sum["brier_score"],
            "calibrated_brier_score": cal_sum["brier_score"],
            "brier_reduction": brier_red,
            "raw_mce": raw_sum["mce"],
            "calibrated_mce": cal_sum["mce"],
            "overconfidence_gap_raw": raw_sum["overconfidence_gap"],
            "overconfidence_gap_calibrated": cal_sum["overconfidence_gap"],
            "raw": raw_sum,
            "calibrated": cal_sum,
        }


DEFAULT_CONFIDENCE_CALIBRATOR = EvidenceConfidenceCalibrator()


def calibrate_evidence_confidence(
    raw_confidence: float,
    extraction_method: str = "native_text",
    *,
    text: str = "",
    bbox: Any = None,
    unit_type: str = "text",
    calibrator: EvidenceConfidenceCalibrator | None = None,
) -> float:
    """Convenience entry point using `DEFAULT_CONFIDENCE_CALIBRATOR`."""
    cal = calibrator or DEFAULT_CONFIDENCE_CALIBRATOR
    return cal.predict(
        raw_confidence,
        extraction_method,
        text=text,
        bbox=bbox,
        unit_type=unit_type,
    )
