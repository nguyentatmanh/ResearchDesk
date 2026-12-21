"""
Structured Vector Chart Extractor for Academic PDFs (Bar Charts & Line Charts).

Offline, deterministic parser that detects vector L-frame plot axes, Y-axis numeric ticks,
X-axis category labels, legends, bar rectangles, and line-series polylines directly from
PyMuPDF vector drawings and text spans — excluding already-extracted table and diagram bboxes.

Crucially distinguishes:
  - `value_source = "printed_label"` (`extraction_method = "chart_vector_printed"`, confidence ~0.90):
    exact numeric labels printed above bars or data points.
  - `value_source = "axis_geometry"` (`extraction_method = "chart_vector_axis_est"`, confidence ~0.72):
    conservative linear interpolation from bar height / polyline Y-coordinate against calibrated Y-ticks.
"""

from __future__ import annotations

import math
import re
from typing import Any, Optional

import fitz

from core.pdf_ingest import EXTRACTOR_VERSION

_CHART_CAPTION_RE = re.compile(
    r"^\s*(?:Figure|Fig\.|Biểu\s+đồ|Đồ\s+thị|Chart|Graph|Plot|Hình)\s*[A-Z]?\d*(?:[.-]\d+)*\b",
    re.IGNORECASE,
)
_NUMERIC_TICK_RE = re.compile(r"^[−+-]?\d+(?:[.,]\d+)?%?$")
_PRINTED_VAL_RE = re.compile(r"^[−+-]?\d+(?:[.,]\d+)?\s*(?:%|ms|s|gb|mb|kb|x|k|m)?$", re.IGNORECASE)
_UNIT_PAREN_RE = re.compile(r"\(([^()]{1,18})\)")


def _rect_overlap(a: list[float], b: list[float]) -> float:
    ix0, iy0 = max(a[0], b[0]), max(a[1], b[1])
    ix1, iy1 = min(a[2], b[2]), min(a[3], b[3])
    if ix1 <= ix0 or iy1 <= iy0:
        return 0.0
    inter = (ix1 - ix0) * (iy1 - iy0)
    area_a = max((a[2] - a[0]) * (a[3] - a[1]), 1.0)
    area_b = max((b[2] - b[0]) * (b[3] - b[1]), 1.0)
    return inter / min(area_a, area_b)


def _parse_float(raw: str) -> Optional[float]:
    s = (raw or "").strip().replace("−", "-").replace(",", ".")
    m = re.match(r"^([+-]?\d+(?:\.\d+)?)", s)
    if not m:
        return None
    try:
        return float(m.group(1))
    except ValueError:
        return None


def _color_key(rgb: Any) -> Optional[tuple[int, int, int]]:
    if not isinstance(rgb, (list, tuple)) or len(rgb) < 3:
        return None
    try:
        r, g, b = (int(round(float(rgb[0]) * 255)), int(round(float(rgb[1]) * 255)), int(round(float(rgb[2]) * 255)))
    except (TypeError, ValueError):
        return None
    # Quantize slightly so minor PDF color space rounding merges cleanly
    return (r // 16 * 16, g // 16 * 16, b // 16 * 16)


def _is_non_white(rgb: Any) -> bool:
    ck = _color_key(rgb)
    if ck is None:
        return False
    return not (ck[0] >= 240 and ck[1] >= 240 and ck[2] >= 240)


def _is_chromatic(rgb: Any) -> bool:
    ck = _color_key(rgb)
    if ck is None:
        return False
    return (max(ck) - min(ck)) >= 24


def _collect_axis_segments(
    drawings: list[dict[str, Any]],
    derot: fitz.Matrix,
    excluded: list[list[float]],
) -> tuple[list[tuple[float, float, float]], list[tuple[float, float, float]]]:
    """Extracts candidate vertical (vx, y0, y1) and horizontal (x0, x1, hy) axis segments."""
    v_segs: list[tuple[float, float, float]] = []
    h_segs: list[tuple[float, float, float]] = []
    is_identity = (derot == fitz.Identity)
    for d in drawings:
        rect_raw = d.get("rect")
        if rect_raw is None:
            continue
        r = fitz.Rect(rect_raw) if is_identity else (fitz.Rect(rect_raw) * derot)
        box = [float(r.x0), float(r.y0), float(r.x1), float(r.y1)]
        w, h = box[2] - box[0], box[3] - box[1]
        # No line segment inside `d` can have dy >= 45 or dx >= 70 if its bounding box is smaller.
        if w < 70.0 and h < 45.0:
            continue
        if any(_rect_overlap(box, ex) >= 0.45 for ex in excluded):
            continue
        items = d.get("items") or []
        line_items = [it for it in items if it[0] == "l"]
        if line_items:
            for it in line_items:
                p1 = it[1] if is_identity else (it[1] * derot)
                p2 = it[2] if is_identity else (it[2] * derot)
                x1, y1 = float(p1.x), float(p1.y)
                x2, y2 = float(p2.x), float(p2.y)
                dx = abs(x2 - x1)
                dy = abs(y2 - y1)
                if dx <= 2.5 and dy >= 45.0:
                    vx = 0.5 * (x1 + x2)
                    v_segs.append((vx, min(y1, y2), max(y1, y2)))
                elif dy <= 2.5 and dx >= 70.0:
                    hy = 0.5 * (y1 + y2)
                    h_segs.append((min(x1, x2), max(x1, x2), hy))
        else:
            if w <= 3.5 and h >= 45.0:
                v_segs.append((0.5 * (box[0] + box[2]), box[1], box[3]))
            elif h <= 3.5 and w >= 70.0:
                h_segs.append((box[0], box[2], 0.5 * (box[1] + box[3])))
    return v_segs, h_segs


def _rect_iou(a: list[float], b: list[float]) -> float:
    ix0 = max(a[0], b[0])
    iy0 = max(a[1], b[1])
    ix1 = min(a[2], b[2])
    iy1 = min(a[3], b[3])
    if ix1 <= ix0 or iy1 <= iy0:
        return 0.0
    inter = (ix1 - ix0) * (iy1 - iy0)
    area_a = max((a[2] - a[0]) * (a[3] - a[1]), 1e-6)
    area_b = max((b[2] - b[0]) * (b[3] - b[1]), 1e-6)
    return inter / max(area_a + area_b - inter, 1e-6)


def _detect_axis_frames(
    v_segs: list[tuple[float, float, float]],
    h_segs: list[tuple[float, float, float]],
    *,
    page_w: float = 0.0,
    page_h: float = 0.0,
) -> list[dict[str, float]]:
    """Pairs perpendicular Y-axis and X-axis segments meeting near bottom-left origin `(vx, hy)`.

    Ignores full-page outer page border frames and deduplicates via IoU (never letting an
    enclosing outer container box suppress smaller inner plot frames).
    """
    raw_frames: list[dict[str, float]] = []
    for vx, vy0, vy1 in v_segs:
        for hx0, hx1, hy in h_segs:
            if abs(vx - hx0) <= 14.0 and abs(vy1 - hy) <= 14.0:
                pw = hx1 - vx
                ph = hy - vy0
                if pw >= 70.0 and ph >= 45.0:
                    # Reject outer page-border frames spanning almost the entire page
                    if page_w > 0 and page_h > 0 and pw >= page_w * 0.82 and ph >= page_h * 0.72:
                        continue
                    raw_frames.append({"x0": vx, "y0": vy0, "x1": hx1, "y1": hy})
    if not raw_frames:
        return []
    # Prefer tighter inner plot frames over giant enclosing container boxes; deduplicate only near-identical frames (IoU)
    raw_frames.sort(key=lambda f: (f["x1"] - f["x0"]) * (f["y1"] - f["y0"]))
    frames: list[dict[str, float]] = []
    for f in raw_frames:
        fb = [f["x0"], f["y0"], f["x1"], f["y1"]]
        if any(_rect_iou(fb, [ef["x0"], ef["y0"], ef["x1"], ef["y1"]]) >= 0.45 for ef in frames):
            continue
        frames.append(f)
    frames.sort(key=lambda f: (round(f["y0"], 1), f["x0"]))
    return frames


def _calibrate_y_axis(y_ticks: list[dict[str, Any]]) -> Optional[tuple[float, float]]:
    """
    Fits linear `value = slope * y + intercept` from Y-axis numeric ticks (PDF Y increases downward,
    so normally slope < 0). Returns `(slope, intercept)` if >= 2 monotonically ordered ticks exist.
    """
    valid = [t for t in y_ticks if t.get("num_val") is not None]
    if len(valid) < 2:
        return None
    valid.sort(key=lambda t: t["y_mid"])
    # Deduplicate same-y ticks
    dedup: list[dict[str, Any]] = []
    for t in valid:
        if dedup and abs(t["y_mid"] - dedup[-1]["y_mid"]) <= 3.0:
            continue
        dedup.append(t)
    if len(dedup) < 2:
        return None
    # Verify monotonic direction (top tick > bottom tick or strictly monotonic)
    vals = [float(t["num_val"]) for t in dedup]
    ys = [float(t["y_mid"]) for t in dedup]
    decreasing = all(vals[i] > vals[i + 1] for i in range(len(vals) - 1))
    increasing = all(vals[i] < vals[i + 1] for i in range(len(vals) - 1))
    if not (decreasing or increasing):
        return None
    # Simple OLS fit
    n = float(len(ys))
    mean_y = sum(ys) / n
    mean_v = sum(vals) / n
    denom = sum((y - mean_y) ** 2 for y in ys)
    if denom <= 1e-6:
        return None
    slope = sum((y - mean_y) * (v - mean_v) for y, v in zip(ys, vals)) / denom
    intercept = mean_v - slope * mean_y
    return slope, intercept


_YEAR_SERIES_RE = re.compile(r"^(?:19|20)\d{2}$")
_STANDALONE_UNIT_RE = re.compile(
    r"^(?:\$/[A-Za-z]+|cents/[A-Za-z]+|%|°[CF]|USD/[A-Za-z]+|MW|GW|kW|ms|s|Hz|MHz|GHz|GB|MB|kg|mg|tons?|bbl|gal)$",
    re.IGNORECASE,
)


def _extract_legend(
    drawings: list[dict[str, Any]],
    text_items: list[dict[str, Any]],
    frame: dict[str, float],
    derot: fitz.Matrix,
) -> dict[tuple[int, int, int], str]:
    """Maps legend swatch RGB color (including black line swatches in legend strip) -> series name."""
    fx0, fy0, fx1, fy1 = frame["x0"], frame["y0"], frame["x1"], frame["y1"]
    search_box = [fx0 - 20.0, fy0 - 45.0, fx1 + 140.0, fy1 + 48.0]
    swatches: list[tuple[list[float], tuple[int, int, int]]] = []
    for d in drawings:
        rect_raw = d.get("rect")
        if rect_raw is None:
            continue
        r = fitz.Rect(rect_raw) * derot
        b = [float(r.x0), float(r.y0), float(r.x1), float(r.y1)]
        w, h = b[2] - b[0], b[3] - b[1]
        is_line_swatch = (4.0 <= w <= 36.0 and 0.0 <= h <= 3.0)
        is_box_swatch = (4.0 <= w <= 24.0 and 1.0 <= h <= 14.0)
        if not (is_line_swatch or is_box_swatch):
            continue
        if b[0] < search_box[0] or b[2] > search_box[2] or b[1] < search_box[1] or b[3] > search_box[3]:
            continue
        # Exclude lines inside the plot body itself unless chromatic legend box inside corner
        outside_plot_strip = (b[1] > fy1 + 6.0) or (b[3] < fy0 - 4.0) or (b[0] > fx1 + 4.0)
        col = d.get("fill") if _is_chromatic(d.get("fill")) else d.get("color")
        if not _is_chromatic(col):
            # Allow non-white achromatic (e.g. black `(0,0,0)`) line swatches sitting cleanly in the legend strip
            if not (outside_plot_strip and is_line_swatch and _is_non_white(col)):
                continue
        ck = _color_key(col)
        if ck is not None:
            swatches.append((b, ck))

    legend_map: dict[tuple[int, int, int], str] = {}
    for sb, ck in swatches:
        if ck in legend_map:
            continue
        smid_y = 0.5 * (sb[1] + sb[3])
        best_lbl = ""
        best_dx = 36.0
        for ti in text_items:
            tb = ti["bbox"]
            tmid_y = 0.5 * (tb[1] + tb[3])
            dx = tb[0] - sb[2]
            if -2.0 <= dx <= best_dx and abs(tmid_y - smid_y) <= 9.0:
                txt = ti["text"].strip()
                is_valid_lbl = (
                    bool(txt)
                    and len(txt) <= 40
                    and not _CHART_CAPTION_RE.match(txt)
                    and (not _NUMERIC_TICK_RE.match(txt) or bool(_YEAR_SERIES_RE.match(txt)))
                )
                if is_valid_lbl:
                    best_dx = max(0.0, dx)
                    best_lbl = txt
        if best_lbl:
            legend_map[ck] = best_lbl
    return legend_map


def extract_page_charts_structured(
    page: fitz.Page,
    *,
    doc_title: str,
    doc_sha256: str,
    page_no: int,
    resolved: str,
    section_title: str,
    excluded_bboxes: Optional[list[list[float]]] = None,
) -> list[dict[str, Any]]:
    """
    Detects vector bar and line charts on `page` and emits structured `unit_type="chart"`
    chunks (`<= 512` tokens) with `chart_metadata`, `extraction_method`, and calibrated `confidence`.
    """
    if not hasattr(page, "get_drawings") or not hasattr(page, "get_text"):
        return []

    derot = getattr(page, "derotation_matrix", fitz.Identity)
    rotation = int(getattr(page, "rotation", 0) or 0)
    excluded = list(excluded_bboxes or [])

    try:
        drawings = page.get_drawings() or []
        raw_dict = page.get_text("dict", flags=fitz.TEXTFLAGS_DICT & ~fitz.TEXT_PRESERVE_IMAGES)
    except Exception:
        return []

    if not drawings:
        return []

    unrot_page = page.rect * derot
    v_segs, h_segs = _collect_axis_segments(drawings, derot, excluded)
    frames = _detect_axis_frames(
        v_segs,
        h_segs,
        page_w=float(unrot_page.width),
        page_h=float(unrot_page.height),
    )

    # Collect span-level / line-level text items in upright coordinates
    text_items: list[dict[str, Any]] = []
    for blk in raw_dict.get("blocks", []):
        if blk.get("type") != 0:
            continue
        for ln in blk.get("lines", []):
            # Keep individual spans if widely separated horizontally (e.g., X-axis ticks on one line!)
            spans = [sp for sp in ln.get("spans", []) if str(sp.get("text") or "").strip()]
            if not spans:
                continue
            groups: list[list[dict[str, Any]]] = [[spans[0]]]
            for sp in spans[1:]:
                prev_r = fitz.Rect(groups[-1][-1]["bbox"]) * derot
                cur_r = fitz.Rect(sp["bbox"]) * derot
                if (float(cur_r.x0) - float(prev_r.x1)) > 7.0:
                    groups.append([sp])
                else:
                    groups[-1].append(sp)
            for grp in groups:
                txt = re.sub(r"\s+", " ", "".join(str(s.get("text") or "") for s in grp)).strip()
                if not txt:
                    continue
                rects = [fitz.Rect(s["bbox"]) * derot for s in grp]
                box = [
                    round(min(float(r.x0) for r in rects), 2),
                    round(min(float(r.y0) for r in rects), 2),
                    round(max(float(r.x1) for r in rects), 2),
                    round(max(float(r.y1) for r in rects), 2),
                ]
                if any(_rect_overlap(box, ex) >= 0.55 for ex in excluded):
                    continue
                text_items.append({
                    "text": txt,
                    "bbox": box,
                    "x_mid": 0.5 * (box[0] + box[2]),
                    "y_mid": 0.5 * (box[1] + box[3]),
                })

    # Fallback for real-world Excel/USDA line charts that draw horizontal gridlines + Y-axis ticks
    # without a solid vertical Y-axis spine.
    if not frames and h_segs and text_items:
        frames = _detect_gridline_axis_frames(h_segs, text_items, excluded)
    if not frames:
        return []

    chart_chunks: list[dict[str, Any]] = []
    for f_idx, frame in enumerate(frames, start=1):
        fx0, fy0, fx1, fy1 = frame["x0"], frame["y0"], frame["x1"], frame["y1"]
        plot_w = max(fx1 - fx0, 1.0)
        plot_h = max(fy1 - fy0, 1.0)

        # 1. Y-axis numeric ticks
        y_ticks: list[dict[str, Any]] = []
        for ti in text_items:
            tb = ti["bbox"]
            if (fx0 - 58.0) <= tb[2] <= (fx0 + 6.0) and (fy0 - 12.0) <= ti["y_mid"] <= (fy1 + 12.0):
                if _NUMERIC_TICK_RE.match(ti["text"]):
                    y_ticks.append({
                        "label": ti["text"],
                        "num_val": _parse_float(ti["text"]),
                        "y_mid": ti["y_mid"],
                        "bbox": tb,
                    })
        y_cal = _calibrate_y_axis(y_ticks)

        # 2. X-axis category / numeric tick labels
        x_ticks: list[dict[str, Any]] = []
        for ti in text_items:
            tb = ti["bbox"]
            if (fy1 - 3.0) <= tb[1] <= (fy1 + 26.0) and (fx0 - 18.0) <= ti["x_mid"] <= (fx1 + 24.0):
                if not _CHART_CAPTION_RE.match(ti["text"]) and len(ti["text"]) <= 36:
                    x_ticks.append({
                        "label": ti["text"],
                        "x_mid": ti["x_mid"],
                        "bbox": tb,
                    })
        x_ticks.sort(key=lambda t: t["x_mid"])

        # 3. Axis titles, units, caption & legend
        y_axis_label = ""
        y_unit = ""
        # Check rotated/side Y-axis label closest to the left of Y-ticks first (e.g. "$/gal", "cents/lb", "$/cwt")
        side_y_cands: list[tuple[int, float, str]] = []
        for ti in text_items:
            tb = ti["bbox"]
            if (fx0 - 52.0) <= tb[0] and tb[2] <= (fx0 - 14.0) and (fy0 - 4.0) <= ti["y_mid"] <= (fy1 + 4.0):
                txt = ti["text"].strip()
                if txt and not _NUMERIC_TICK_RE.match(txt) and len(txt) <= 40:
                    is_unit = 0 if (_STANDALONE_UNIT_RE.match(txt) or _UNIT_PAREN_RE.search(txt)) else 1
                    side_y_cands.append((is_unit, fx0 - tb[2], txt))
        if side_y_cands:
            side_y_cands.sort(key=lambda item: (item[0], item[1]))
            y_axis_label = side_y_cands[0][2]
        if not y_axis_label:
            for ti in text_items:
                tb = ti["bbox"]
                if (fx0 - 52.0) <= tb[0] and tb[2] <= (fx0 + 25.0) and (fy0 - 30.0) <= tb[3] <= (fy0 + 4.0):
                    if not _NUMERIC_TICK_RE.match(ti["text"]) and not _CHART_CAPTION_RE.match(ti["text"]) and len(ti["text"]) <= 48:
                        y_axis_label = ti["text"]
                        break
        if y_axis_label:
            um = _UNIT_PAREN_RE.search(y_axis_label)
            if um:
                y_unit = um.group(1).strip()
            elif _STANDALONE_UNIT_RE.match(y_axis_label.strip()):
                y_unit = y_axis_label.strip()

        x_axis_label = ""
        for ti in text_items:
            tb = ti["bbox"]
            if (fy1 + 22.0) <= tb[1] <= (fy1 + 50.0) and (fx0 - 10.0) <= ti["x_mid"] <= (fx1 + 10.0):
                if not _CHART_CAPTION_RE.match(ti["text"]) and len(ti["text"]) <= 48:
                    x_axis_label = ti["text"]
                    break

        caption = ""
        best_cap_dist = 78.0
        for ti in text_items:
            if not _CHART_CAPTION_RE.match(ti["text"]):
                continue
            tb = ti["bbox"]
            if tb[2] < fx0 - 65.0 or tb[0] > fx1 + 65.0:
                continue
            d_above = fy0 - tb[3]
            d_below = tb[1] - fy1
            if -6.0 <= d_above <= best_cap_dist:
                best_cap_dist = max(0.0, d_above)
                caption = ti["text"]
            elif -6.0 <= d_below <= best_cap_dist:
                best_cap_dist = max(0.0, d_below)
                caption = ti["text"]
        # Fallback: standalone chart title centered directly above plot top (e.g. "Iowa Ethanol")
        if not caption:
            best_title_dist = 30.0
            for ti in text_items:
                txt = ti["text"].strip()
                tb = ti["bbox"]
                if not txt or len(txt) > 64 or _NUMERIC_TICK_RE.match(txt) or _STANDALONE_UNIT_RE.match(txt):
                    continue
                d_above = fy0 - tb[3]
                if 0.0 <= d_above <= best_title_dist and (fx0 - 25.0) <= ti["x_mid"] <= (fx1 + 25.0):
                    best_title_dist = d_above
                    caption = txt
        if not y_unit and caption:
            um = _UNIT_PAREN_RE.search(caption)
            if um:
                y_unit = um.group(1).strip()
        if not y_unit and any("%" in str(t.get("label") or "") for t in y_ticks):
            y_unit = "%"

        legend_map = _extract_legend(drawings, text_items, frame, derot)
        # Avoid mistaking legend labels directly below X-axis for x_axis_label
        if x_axis_label and x_axis_label in set(legend_map.values()):
            x_axis_label = ""

        # 4. Detect Bar Rectangles resting on X-axis baseline
        bars: list[dict[str, Any]] = []
        for d in drawings:
            rect_raw = d.get("rect")
            if rect_raw is None:
                continue
            if not _is_non_white(d.get("fill")):
                continue
            r = fitz.Rect(rect_raw) * derot
            bx0, by0, bx1, by1 = float(r.x0), float(r.y0), float(r.x1), float(r.y1)
            bw, bh = bx1 - bx0, by1 - by0
            if not (6.0 <= bw <= plot_w * 0.42 and bh >= 3.0):
                continue
            if bx0 < fx0 - 3.0 or bx1 > fx1 + 4.0 or by0 < fy0 - 6.0:
                continue
            if abs(by1 - fy1) > 8.0:
                continue
            # Exclude tiny legend swatches
            if bw <= 16.0 and bh <= 12.0 and by1 < fy1 - 6.0:
                continue
            ck = _color_key(d.get("fill"))
            bars.append({
                "bbox": [round(bx0, 2), round(by0, 2), round(bx1, 2), round(by1, 2)],
                "x_mid": 0.5 * (bx0 + bx1),
                "top_y": by0,
                "height": bh,
                "color_key": ck,
            })

        # Deduplicate stacked/outlined duplicate bar rectangles
        bars.sort(key=lambda b: (b["x_mid"], -b["height"]))
        uniq_bars: list[dict[str, Any]] = []
        for bar in bars:
            if any(_rect_overlap(bar["bbox"], ub["bbox"]) >= 0.75 for ub in uniq_bars):
                continue
            uniq_bars.append(bar)
        bars = uniq_bars

        series_out: list[dict[str, Any]] = []
        chart_type = ""
        value_source = ""

        if len(bars) >= 2:
            chart_type = "bar"
            # Candidate printed numeric labels inside plot area above/near bars
            used_val_idxs: set[int] = set()
            printed_hits = 0
            points_by_series: dict[str, list[dict[str, Any]]] = {}

            for b_i, bar in enumerate(bars):
                # Nearest X-axis tick/category label
                if x_ticks:
                    nearest_x = min(x_ticks, key=lambda xt: abs(xt["x_mid"] - bar["x_mid"]))
                    x_lbl = nearest_x["label"] if abs(nearest_x["x_mid"] - bar["x_mid"]) <= max(plot_w / max(len(x_ticks), 1), 45.0) else f"Bar {b_i + 1}"
                else:
                    x_lbl = f"Bar {b_i + 1}"

                # Match printed numeric value directly above or near bar top
                best_ti_idx = None
                best_dist = 24.0
                bw = bar["bbox"][2] - bar["bbox"][0]
                for ti_idx, ti in enumerate(text_items):
                    if ti_idx in used_val_idxs:
                        continue
                    if not _PRINTED_VAL_RE.match(ti["text"]):
                        continue
                    # Ignore Y-axis tick labels to the left of Y-axis
                    if ti["bbox"][2] <= fx0 + 4.0:
                        continue
                    if abs(ti["x_mid"] - bar["x_mid"]) <= max(bw * 0.95, 20.0):
                        dy = bar["top_y"] - ti["bbox"][3]
                        if -14.0 <= dy <= best_dist:
                            best_dist = max(0.0, dy)
                            best_ti_idx = ti_idx

                s_name = legend_map.get(bar["color_key"], "Series 1") if bar["color_key"] else "Series 1"
                if best_ti_idx is not None:
                    used_val_idxs.add(best_ti_idx)
                    raw_val = text_items[best_ti_idx]["text"].strip()
                    num_v = _parse_float(raw_val)
                    printed_hits += 1
                    points_by_series.setdefault(s_name, []).append({
                        "x": x_lbl,
                        "y": num_v if num_v is not None else raw_val,
                        "raw_label": raw_val,
                        "unit": y_unit,
                        "value_source": "printed_label",
                        "estimated": False,
                    })
                elif y_cal is not None:
                    slope, intercept = y_cal
                    est_v = round(slope * bar["top_y"] + intercept, 2)
                    points_by_series.setdefault(s_name, []).append({
                        "x": x_lbl,
                        "y": est_v,
                        "raw_label": f"~{est_v:g}",
                        "unit": y_unit,
                        "value_source": "axis_geometry",
                        "estimated": True,
                    })

            if points_by_series:
                all_pts = [pt for pts in points_by_series.values() for pt in pts]
                if all_pts:
                    value_source = "printed_label" if printed_hits >= max(1, len(all_pts) // 2) else "axis_geometry"
                    for s_name, pts in points_by_series.items():
                        series_out.append({"name": s_name, "points": pts})

        # 5. If not a bar chart, detect Line Chart polylines inside plot box
        if not series_out:
            is_identity = (derot == fitz.Identity)
            polylines: list[tuple[Optional[tuple[int, int, int]], list[tuple[float, float]]]] = []
            for d in drawings:
                rect_raw = d.get("rect")
                if rect_raw is not None:
                    dr = fitz.Rect(rect_raw) if is_identity else (fitz.Rect(rect_raw) * derot)
                    if dr.x1 < (fx0 - 4.0) or dr.x0 > (fx1 + 4.0) or dr.y1 < (fy0 - 4.0) or dr.y0 > (fy1 + 4.0):
                        continue
                    if (dr.x1 - dr.x0) < 12.0:
                        continue
                items = d.get("items") or []
                l_items = [it for it in items if it[0] == "l"]
                if not l_items:
                    continue
                # Exclude multi-segment horizontal/vertical gridline batches (e.g. Excel gray gridlines in one drawing)
                all_grid_like = all(
                    abs(float((it[1] if is_identity else it[1] * derot).y) - float((it[2] if is_identity else it[2] * derot).y)) <= 1.0
                    or abs(float((it[1] if is_identity else it[1] * derot).x) - float((it[2] if is_identity else it[2] * derot).x)) <= 1.0
                    for it in l_items
                )
                if all_grid_like:
                    continue
                # Downsample ultra-dense vector waveforms (e.g. 20k+ raw segments) since downstream
                # X-binning merges points within 4pt anyway (max ~150 bins across a full page).
                if len(l_items) > 1200:
                    stride = max(1, len(l_items) // 400)
                    l_items = l_items[::stride]
                pts: list[tuple[float, float]] = []
                for it in l_items:
                    p1 = it[1] if is_identity else (it[1] * derot)
                    p2 = it[2] if is_identity else (it[2] * derot)
                    for px, py in ((float(p1.x), float(p1.y)), (float(p2.x), float(p2.y))):
                        if (fx0 - 4.0) <= px <= (fx1 + 4.0) and (fy0 - 4.0) <= py <= (fy1 + 4.0):
                            if not pts or math.hypot(px - pts[-1][0], py - pts[-1][1]) >= 1.5:
                                pts.append((px, py))
                if len(pts) < 2:
                    continue
                xs = [p[0] for p in pts]
                ys = [p[1] for p in pts]
                # Exclude axes and pure horizontal/vertical gridlines
                if (max(xs) - min(xs)) < 12.0:
                    continue
                if abs(min(ys) - fy1) <= 3.0 and abs(max(ys) - fy1) <= 3.0:
                    continue
                if (max(ys) - min(ys)) <= 2.0 and (max(xs) - min(xs)) >= plot_w * 0.85:
                    continue
                ck = _color_key(d.get("color"))
                polylines.append((ck, pts))

            # Merge segments sharing the same chromatic color into one polyline series
            merged_by_color: dict[tuple[int, int, int] | None, list[tuple[float, float]]] = {}
            for ck, pts in polylines:
                merged_by_color.setdefault(ck, []).extend(pts)

            valid_series_polys: list[tuple[Optional[tuple[int, int, int]], list[tuple[float, float]]]] = []
            for ck, raw_pts in merged_by_color.items():
                raw_pts.sort(key=lambda p: p[0])
                uniq_pts: list[tuple[float, float]] = []
                for px, py in raw_pts:
                    if not uniq_pts or abs(px - uniq_pts[-1][0]) >= 4.0:
                        uniq_pts.append((px, py))
                min_span = max(14.0, plot_w * 0.10) if (ck in legend_map or (ck is not None and _is_chromatic((ck[0] / 255.0, ck[1] / 255.0, ck[2] / 255.0)))) else plot_w * 0.25
                if len(uniq_pts) >= 2 and (uniq_pts[-1][0] - uniq_pts[0][0]) >= min_span:
                    valid_series_polys.append((ck, uniq_pts))

            if valid_series_polys and (y_cal is not None or x_ticks):
                chart_type = "line"
                printed_hits = 0
                total_pts = 0
                for s_idx, (ck, pts) in enumerate(valid_series_polys, start=1):
                    s_name = legend_map.get(ck, f"Series {s_idx}") if ck else f"Series {s_idx}"
                    s_pts: list[dict[str, Any]] = []
                    for p_i, (px, py) in enumerate(pts):
                        if x_ticks:
                            nx = min(x_ticks, key=lambda xt: abs(xt["x_mid"] - px))
                            x_lbl = nx["label"] if abs(nx["x_mid"] - px) <= max(plot_w / max(len(x_ticks), 1), 38.0) else f"P{p_i + 1}"
                        else:
                            x_lbl = f"P{p_i + 1}"
                        # Check for printed data label near point
                        matched_lbl = None
                        for ti in text_items:
                            if ti["bbox"][2] <= fx0 + 4.0 or ti["bbox"][1] >= fy1 - 2.0:
                                continue
                            if _PRINTED_VAL_RE.match(ti["text"]) and math.hypot(ti["x_mid"] - px, ti["y_mid"] - py) <= 20.0:
                                matched_lbl = ti["text"].strip()
                                break
                        if matched_lbl is not None:
                            printed_hits += 1
                            total_pts += 1
                            nv = _parse_float(matched_lbl)
                            s_pts.append({
                                "x": x_lbl,
                                "y": nv if nv is not None else matched_lbl,
                                "raw_label": matched_lbl,
                                "unit": y_unit,
                                "value_source": "printed_label",
                                "estimated": False,
                            })
                        elif y_cal is not None:
                            slope, intercept = y_cal
                            est_v = round(slope * py + intercept, 2)
                            total_pts += 1
                            s_pts.append({
                                "x": x_lbl,
                                "y": est_v,
                                "raw_label": f"~{est_v:g}",
                                "unit": y_unit,
                                "value_source": "axis_geometry",
                                "estimated": True,
                            })
                    if s_pts:
                        series_out.append({"name": s_name, "points": s_pts})
                if series_out and total_pts > 0:
                    value_source = "printed_label" if printed_hits >= max(1, total_pts // 2) else "axis_geometry"

        if not series_out:
            continue

        ext_method = "chart_vector_printed" if value_source == "printed_label" else "chart_vector_axis_est"
        conf = 0.90 if value_source == "printed_label" else 0.72

        header_line = caption or f"Chart {f_idx} on Page {page_no}"
        axis_meta_parts = [f"Chart Type: {chart_type}"]
        if x_axis_label:
            axis_meta_parts.append(f"X-Axis: {x_axis_label}")
        if y_axis_label:
            axis_meta_parts.append(f"Y-Axis: {y_axis_label}")
        elif y_unit:
            axis_meta_parts.append(f"Unit: {y_unit}")
        axis_meta_parts.append(f"Value Source: {value_source}")
        meta_line = " | ".join(axis_meta_parts)

        data_lines: list[str] = []
        multi_series = len(series_out) > 1 or any(s["name"] != "Series 1" for s in series_out)
        for s in series_out:
            for pt in s["points"]:
                val_str = str(pt.get("raw_label") or pt.get("y"))
                if y_unit and y_unit.lower() not in val_str.lower():
                    val_str = f"{val_str} {y_unit}" if y_unit != "%" else f"{val_str}%"
                est_tag = " (axis-estimated)" if pt.get("estimated") else ""
                if multi_series:
                    data_lines.append(f"- {s['name']} | {pt['x']}: {val_str}{est_tag}")
                else:
                    data_lines.append(f"- {pt['x']}: {val_str}{est_tag}")

        body = "\n".join([header_line, meta_line, *data_lines]).strip()
        chart_bbox = [
            round(max(0.0, fx0 - 45.0), 2),
            round(max(0.0, fy0 - 20.0), 2),
            round(fx1 + 20.0, 2),
            round(fy1 + 32.0, 2),
        ]
        printed_points: list[dict[str, Any]] = []
        estimated_points: list[dict[str, Any]] = []
        for s in series_out:
            for pt in s["points"]:
                entry = {"series": s["name"], **pt}
                if pt.get("estimated"):
                    estimated_points.append(entry)
                else:
                    printed_points.append(entry)

        cid = f"{doc_title}_p{page_no}_chart{len(chart_chunks) + 1}"
        chart_chunks.append({
            "id": cid,
            "chunk_id": cid,
            "doc_id": doc_title,
            "document_sha256": doc_sha256,
            "title": doc_title,
            "page_no": page_no,
            "page": page_no,
            "page_rotation": rotation,
            "coordinate_space": "pdf_points_top_left",
            "extractor_version": EXTRACTOR_VERSION,
            "bbox": chart_bbox,
            "text": body,
            "raw_text": body,
            "normalized_text": body,
            "content": body,
            "sentences": [header_line, meta_line, *data_lines],
            "source_path": resolved,
            "is_selected_pdf": True,
            "unit_type": "chart",
            "extraction_method": ext_method,
            "confidence": conf,
            "needs_vision_verification": bool(value_source == "axis_geometry" or not printed_points),
            "section_title": section_title,
            "chart_metadata": {
                "chart_id": cid,
                "chart_type": chart_type,
                "extraction_method": ext_method,
                "confidence": conf,
                "value_source": value_source,
                "caption": caption,
                "x_axis_label": x_axis_label,
                "y_axis_label": y_axis_label,
                "y_unit": y_unit,
                "x_ticks": [t["label"] for t in x_ticks],
                "y_ticks": [t["label"] for t in y_ticks],
                "legend": list(legend_map.values()),
                "series": series_out,
                "printed_points": printed_points,
                "estimated_points": estimated_points,
                "needs_vision_verification": bool(value_source == "axis_geometry" or not printed_points),
                "plot_bbox": [round(fx0, 2), round(fy0, 2), round(fx1, 2), round(fy1, 2)],
            },
        })

    return chart_chunks


def _detect_gridline_axis_frames(
    h_segs: list[tuple[float, float, float]],
    text_items: list[dict[str, Any]],
    excluded: list[list[float]],
) -> list[dict[str, float]]:
    """
    Infers plot frames for real-world Excel / USDA / Matplotlib line charts that draw
    stacked horizontal gridlines + left-side numeric Y-ticks without a solid vertical Y-axis spine.
    """
    clusters: list[list[tuple[float, float, float]]] = []
    for hx0, hx1, hy in sorted(h_segs, key=lambda s: (round(s[0] / 8), s[2])):
        if (hx1 - hx0) < 90.0:
            continue
        placed = False
        for cl in clusters:
            ref_x0, ref_x1, _ = cl[0]
            if abs(hx0 - ref_x0) <= 12.0 and abs(hx1 - ref_x1) <= 12.0:
                cl.append((hx0, hx1, hy))
                placed = True
                break
        if not placed:
            clusters.append([(hx0, hx1, hy)])

    frames: list[dict[str, float]] = []
    for cl in clusters:
        if len(cl) < 3:
            continue
        cl.sort(key=lambda s: s[2])
        # Deduplicate nearly identical Y lines
        uniq: list[tuple[float, float, float]] = []
        for seg in cl:
            if not uniq or abs(seg[2] - uniq[-1][2]) >= 6.0:
                uniq.append(seg)
        if len(uniq) < 3:
            continue
        fx0 = min(s[0] for s in uniq)
        fx1 = max(s[1] for s in uniq)
        fy0 = uniq[0][2]
        fy1 = uniq[-1][2]
        if (fy1 - fy0) < 45.0 or (fx1 - fx0) < 90.0:
            continue
        fb = [fx0, fy0, fx1, fy1]
        if any(_rect_overlap(fb, ex) >= 0.45 for ex in excluded):
            continue
        # Require >= 2 aligned numeric Y-axis ticks along the left edge so tables are NEVER mistaken for charts
        left_num_ticks = [
            ti for ti in text_items
            if _NUMERIC_TICK_RE.match(ti["text"])
            and (fx0 - 58.0) <= ti["bbox"][2] <= (fx0 + 8.0)
            and (fy0 - 10.0) <= ti["y_mid"] <= (fy1 + 10.0)
        ]
        if len(left_num_ticks) < 2:
            continue
        if any(_rect_overlap(fb, [ef["x0"], ef["y0"], ef["x1"], ef["y1"]]) >= 0.45 for ef in frames):
            continue
        frames.append({"x0": fx0, "y0": fy0, "x1": fx1, "y1": fy1})
    frames.sort(key=lambda f: (round(f["y0"], 1), f["x0"]))
    return frames


def detect_unparsed_visual_regions(
    page: fitz.Page,
    *,
    doc_title: str,
    doc_sha256: str,
    page_no: int,
    resolved: str,
    section_title: str,
    parsed_tables: list[dict[str, Any]],
    parsed_diagrams: list[dict[str, Any]],
    parsed_charts: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """
    Page-level independent suspect visual region detector for Vision fallback.
    Solves the blind spot where a PDF contains real charts/plots (e.g. raster charts or complex
    multi-series vector charts) yet geometric extractors return 0 structured chart objects.
    Emits `unit_type="figure"`, `extraction_method="visual_region_unparsed"`, `confidence=0.35`,
    and `needs_vision_verification=True` with tight region bboxes so A2 Reader can invoke Vision.
    """
    if not hasattr(page, "get_drawings") or not hasattr(page, "get_text"):
        return []

    derot = getattr(page, "derotation_matrix", fitz.Identity)
    rotation = int(getattr(page, "rotation", 0) or 0)
    covered_boxes: list[list[float]] = []
    for group in (parsed_tables, parsed_diagrams, parsed_charts):
        for item in group or []:
            bx = item.get("bbox")
            if isinstance(bx, (list, tuple)) and len(bx) >= 4:
                covered_boxes.append([float(v) for v in bx[:4]])

    def _is_covered(box: list[float]) -> bool:
        return any(_rect_overlap(box, cb) >= 0.40 for cb in covered_boxes)

    suspect_boxes: list[tuple[list[float], str]] = []

    # 1. Uncovered large raster images (embedded chart PNG/JPEG/bitmap plots)
    try:
        for info in page.get_image_info(xrefs=True) or []:
            raw_b = info.get("bbox")
            if not raw_b or len(raw_b) < 4:
                continue
            r = fitz.Rect(raw_b) * derot
            box = [round(float(r.x0), 2), round(float(r.y0), 2), round(float(r.x1), 2), round(float(r.y1), 2)]
            w, h = box[2] - box[0], box[3] - box[1]
            if w >= 110.0 and h >= 70.0 and not _is_covered(box):
                suspect_boxes.append((box, "raster_figure_unparsed"))
    except Exception:
        pass

    # 2. Dense chromatic vector drawing clusters not explained by tables/diagrams/charts
    try:
        drawings = page.get_drawings() or []
        chromatic_rects: list[list[float]] = []
        for d in drawings:
            if not (_is_chromatic(d.get("color")) or _is_chromatic(d.get("fill"))):
                continue
            raw_r = d.get("rect")
            if raw_r is None:
                continue
            r = fitz.Rect(raw_r) * derot
            box = [float(r.x0), float(r.y0), float(r.x1), float(r.y1)]
            if (box[2] - box[0]) < 3.0 and (box[3] - box[1]) < 3.0:
                continue
            if _is_covered(box):
                continue
            chromatic_rects.append(box)

        # Merge spatially adjacent chromatic primitives into connected visual clusters
        clusters: list[tuple[list[float], int]] = []
        for cr in chromatic_rects:
            merged_idx = None
            for idx, (cb, cnt) in enumerate(clusters):
                if (
                    cr[0] <= cb[2] + 28.0
                    and cr[2] >= cb[0] - 28.0
                    and cr[1] <= cb[3] + 28.0
                    and cr[3] >= cb[1] - 28.0
                ):
                    cb[0] = min(cb[0], cr[0])
                    cb[1] = min(cb[1], cr[1])
                    cb[2] = max(cb[2], cr[2])
                    cb[3] = max(cb[3], cr[3])
                    clusters[idx] = (cb, cnt + 1)
                    merged_idx = idx
                    break
            if merged_idx is None:
                clusters.append(([cr[0], cr[1], cr[2], cr[3]], 1))

        for cb, cnt in clusters:
            w, h = cb[2] - cb[0], cb[3] - cb[1]
            if cnt >= 4 and w >= 100.0 and h >= 55.0:
                padded = [round(max(0.0, cb[0] - 24.0), 2), round(max(0.0, cb[1] - 18.0), 2), round(cb[2] + 18.0, 2), round(cb[3] + 22.0, 2)]
                if not _is_covered(padded) and not any(_rect_overlap(padded, sb) >= 0.45 for sb, _ in suspect_boxes):
                    suspect_boxes.append((padded, "vector_visual_cluster_unparsed"))
    except Exception:
        pass

    if not suspect_boxes:
        return []

    # Attach any nearby Figure/Chart/Graph caption text on the same page
    caption_lines: list[tuple[list[float], str]] = []
    try:
        for b in page.get_text("blocks") or []:
            if len(b) >= 7 and int(b[6]) == 0 and str(b[4]).strip():
                txt = " ".join(str(b[4]).split())
                if _CHART_CAPTION_RE.match(txt):
                    rb = fitz.Rect(b[:4]) * derot
                    caption_lines.append(([float(rb.x0), float(rb.y0), float(rb.x1), float(rb.y1)], txt[:240]))
    except Exception:
        pass

    out: list[dict[str, Any]] = []
    for idx, (box, reason) in enumerate(suspect_boxes[:4], start=1):
        near_cap = ""
        for cb, ctxt in caption_lines:
            if cb[2] >= box[0] - 40.0 and cb[0] <= box[2] + 40.0:
                if abs(cb[3] - box[1]) <= 65.0 or abs(cb[1] - box[3]) <= 65.0:
                    near_cap = ctxt
                    break
        desc = (
            f"{near_cap} [Unparsed visual chart/figure region on Page {page_no} — requires Vision verification]"
            if near_cap
            else f"[Unparsed visual chart/figure region {idx} on Page {page_no} — requires Vision verification]"
        )
        cid = f"{doc_title}_p{page_no}_visual_suspect{idx}"
        out.append({
            "id": cid,
            "chunk_id": cid,
            "doc_id": doc_title,
            "document_sha256": doc_sha256,
            "title": doc_title,
            "page_no": page_no,
            "page": page_no,
            "page_rotation": rotation,
            "coordinate_space": "pdf_points_top_left",
            "extractor_version": EXTRACTOR_VERSION,
            "bbox": box,
            "text": desc,
            "raw_text": desc,
            "normalized_text": desc,
            "content": desc,
            "sentences": [desc],
            "source_path": resolved,
            "is_selected_pdf": True,
            "unit_type": "figure",
            "extraction_method": "visual_region_unparsed",
            "confidence": 0.35,
            "needs_vision_verification": True,
            "section_title": section_title,
            "figure_metadata": {
                "extraction_method": "visual_region_unparsed",
                "confidence": 0.35,
                "reason": reason,
                "caption": near_cap,
                "needs_vision_verification": True,
            },
        })
    return out
