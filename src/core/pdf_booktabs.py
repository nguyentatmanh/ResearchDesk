"""
Booktabs LaTeX Table Extractor for Academic PDFs (arXiv / NeurIPS / ICML / ACL).

Academic LaTeX papers commonly render tables using `booktabs` (`\\toprule`, `\\midrule`,
`\\bottomrule`) with horizontal vector rules and ZERO vertical cell borders — often placed
side-by-side (e.g. Table 1 & Table 2 on page 6 of Lewis et al. RAG). Classic vector-grid
detectors miss these tables because no vertical grid lines exist, and layout detectors
frequently split or confuse adjacent prose blocks.

This module isolates booktabs rule groups by shared horizontal span `(x0, x1)`, clusters
words into rows without crossing horizontal rules, projects cell X-intervals into aligned
columns, and returns `(bbox, cleaned_rows)` compatible with `pdf_ingest.py`.
"""

from __future__ import annotations

import re
from typing import Any

import fitz


def _clean_booktabs_cell(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").replace("\n", " ")).strip()


def _extract_horizontal_and_vertical_rules(
    page: fitz.Page,
    derot: fitz.Matrix,
) -> tuple[list[tuple[float, float, float]], list[tuple[float, float, float]]]:
    """
    Returns:
      - h_rules: deduplicated `(x0, x1, y_mid)` for horizontal vector lines (`width >= 95 pt`, `height <= 3.5 pt`)
      - v_rules: `(x_mid, y0, y1)` for vertical vector lines (`height >= 20 pt`, `width <= 3.5 pt`)
    """
    try:
        drawings = page.get_drawings() or []
    except Exception:
        return [], []

    bounds = page.rect * derot
    page_h = max(float(bounds.height), 1.0)

    raw_h: list[tuple[float, float, float]] = []
    raw_v: list[tuple[float, float, float]] = []
    for d in drawings:
        rect = d.get("rect")
        if rect is None:
            continue
        r = fitz.Rect(rect) * derot
        w = float(r.width)
        h = float(r.height)
        if w >= 95.0 and h <= 3.5:
            y_mid = 0.5 * (float(r.y0) + float(r.y1))
            if 18.0 <= y_mid <= page_h - 18.0:
                raw_h.append((float(r.x0), float(r.x1), y_mid))
        elif h >= 20.0 and w <= 3.5:
            x_mid = 0.5 * (float(r.x0) + float(r.x1))
            raw_v.append((x_mid, float(r.y0), float(r.y1)))

    raw_h.sort(key=lambda item: (round(item[0], 1), round(item[2], 1)))
    dedup_h: list[tuple[float, float, float]] = []
    for x0, x1, y in raw_h:
        if any(
            abs(x0 - ox0) <= 3.0 and abs(x1 - ox1) <= 3.0 and abs(y - oy) <= 2.5
            for ox0, ox1, oy in dedup_h
        ):
            continue
        dedup_h.append((x0, x1, y))
    return dedup_h, raw_v


def _group_booktabs_rules(
    h_rules: list[tuple[float, float, float]],
    v_rules: list[tuple[float, float, float]],
) -> list[dict[str, Any]]:
    """Groups horizontal rules sharing the same horizontal span `(x0, x1)` within ±14 pt."""
    groups: list[list[tuple[float, float, float]]] = []
    for rule in h_rules:
        x0, x1, y = rule
        placed = False
        for grp in groups:
            gx0 = sum(r[0] for r in grp) / len(grp)
            gx1 = sum(r[1] for r in grp) / len(grp)
            if abs(x0 - gx0) <= 14.0 and abs(x1 - gx1) <= 14.0:
                grp.append(rule)
                placed = True
                break
        if not placed:
            groups.append([rule])

    valid_groups: list[dict[str, Any]] = []
    for grp in groups:
        if len(grp) < 3:
            continue
        grp_sorted = sorted(grp, key=lambda r: r[2])
        # Split vertically if two stacked booktabs tables share the exact same column width (>75pt empty gap)
        sub_groups: list[list[tuple[float, float, float]]] = [[grp_sorted[0]]]
        for r in grp_sorted[1:]:
            if r[2] - sub_groups[-1][-1][2] > 180.0:
                sub_groups.append([r])
            else:
                sub_groups[-1].append(r)

        for sg in sub_groups:
            if len(sg) < 3:
                continue
            rx0 = min(r[0] for r in sg)
            rx1 = max(r[1] for r in sg)
            ry0 = sg[0][2]
            ry1 = sg[-1][2]
            if (ry1 - ry0) < 22.0 or (rx1 - rx0) < 95.0:
                continue
            # Skip full vector grids that already contain >=2 tall vertical borders (handled by classic grid pass)
            tall_v = [
                vx for vx, vy0, vy1 in v_rules
                if (rx0 - 4.0) <= vx <= (rx1 + 4.0)
                and (min(vy1, ry1) - max(vy0, ry0)) >= 0.6 * (ry1 - ry0)
            ]
            if len(tall_v) >= 2:
                continue
            valid_groups.append({
                "x0": rx0,
                "x1": rx1,
                "y0": ry0,
                "y1": ry1,
                "rule_ys": [r[2] for r in sg],
            })
    return valid_groups


def _cluster_row_cells(row_words: list[tuple[float, float, float, float, str]], gap_threshold: float) -> list[tuple[float, float, str]]:
    """Merges adjacent words in a single visual row into cell spans separated by `gap_threshold`."""
    ordered = sorted(row_words, key=lambda w: w[0])
    cells: list[tuple[float, float, str]] = []
    cur_x0, cur_x1, cur_parts = ordered[0][0], ordered[0][2], [ordered[0][4]]
    for wx0, _wy0, wx1, _wy1, wtxt in ordered[1:]:
        if (wx0 - cur_x1) <= gap_threshold:
            cur_x1 = max(cur_x1, wx1)
            cur_parts.append(wtxt)
        else:
            cells.append((cur_x0, cur_x1, _clean_booktabs_cell(" ".join(cur_parts))))
            cur_x0, cur_x1, cur_parts = wx0, wx1, [wtxt]
    cells.append((cur_x0, cur_x1, _clean_booktabs_cell(" ".join(cur_parts))))
    return [c for c in cells if c[2]]


def _infer_column_bands(
    row_cell_lists: list[list[tuple[float, float, str]]],
    table_width: float,
) -> list[tuple[float, float]]:
    """Projects non-spanning cells onto X-axis to discover aligned column intervals."""
    intervals: list[tuple[float, float]] = []
    max_single_col_w = max(table_width * 0.58, 60.0)
    for row_cells in row_cell_lists:
        if len(row_cells) < 2:
            continue
        for cx0, cx1, _ in row_cells:
            if (cx1 - cx0) <= max_single_col_w:
                intervals.append((cx0, cx1))
    if not intervals:
        for row_cells in row_cell_lists:
            for cx0, cx1, _ in row_cells:
                intervals.append((cx0, cx1))
    if not intervals:
        return []

    intervals.sort(key=lambda ab: (ab[0], ab[1]))
    bands: list[list[float]] = [[intervals[0][0], intervals[0][1]]]
    for x0, x1 in intervals[1:]:
        # Merge overlapping intervals (require slight overlap or tiny <= 1.5pt touch)
        if x0 <= bands[-1][1] + 1.5:
            bands[-1][1] = max(bands[-1][1], x1)
        else:
            bands.append([x0, x1])
    return [(b[0], b[1]) for b in bands]


def _extract_partial_cmidrules(
    page: fitz.Page,
    derot: fitz.Matrix,
    regions: list[dict[str, Any]],
) -> None:
    """
    Attaches partial horizontal rules (`\\cmidrule`, width >= 22pt and narrower than full table width)
    to each booktabs region so multi-level super-headers propagate cleanly across all spanned columns.
    """
    if not regions:
        return
    try:
        drawings = page.get_drawings() or []
    except Exception:
        return

    partial_h: list[tuple[float, float, float]] = []
    for d in drawings:
        rect = d.get("rect")
        if rect is None:
            continue
        r = fitz.Rect(rect) * derot
        w, h = float(r.width), float(r.height)
        if w >= 22.0 and h <= 3.5:
            y_mid = 0.5 * (float(r.y0) + float(r.y1))
            partial_h.append((float(r.x0), float(r.x1), y_mid))

    for reg in regions:
        rx0, rx1, ry0, ry1 = reg["x0"], reg["x1"], reg["y0"], reg["y1"]
        full_w = rx1 - rx0
        reg_cmids: list[tuple[float, float, float]] = []
        for x0, x1, y in partial_h:
            if (rx0 - 5.0) <= x0 and x1 <= (rx1 + 5.0) and (ry0 + 2.5) < y < (ry1 - 2.5):
                if (x1 - x0) < full_w - 14.0:
                    if not any(abs(x0 - ox0) <= 3.0 and abs(x1 - ox1) <= 3.0 and abs(y - oy) <= 2.5 for ox0, ox1, oy in reg_cmids):
                        reg_cmids.append((x0, x1, y))
        reg_cmids.sort(key=lambda item: (round(item[2], 1), item[0]))
        reg["cmidrules"] = reg_cmids


def _reconstruct_table_from_region(
    words: list[tuple[float, float, float, float, str]],
    region: dict[str, Any],
) -> tuple[list[float], list[list[str]]] | None:
    rx0, rx1, ry0, ry1 = region["x0"], region["x1"], region["y0"], region["y1"]
    rule_ys: list[float] = region["rule_ys"]
    cmidrules: list[tuple[float, float, float]] = list(region.get("cmidrules") or [])
    all_rule_ys = sorted({*rule_ys, *(c[2] for c in cmidrules)})
    table_w = rx1 - rx0

    in_words = [
        w for w in words
        if (rx0 - 5.0) <= 0.5 * (w[0] + w[2]) <= (rx1 + 5.0)
        and (ry0 - 2.0) <= 0.5 * (w[1] + w[3]) <= (ry1 + 2.0)
    ]
    if len(in_words) < 4:
        return None

    in_words.sort(key=lambda w: (0.5 * (w[1] + w[3]), w[0]))

    # Group into visual rows without crossing any horizontal rule (including cmidrule)
    visual_rows: list[list[tuple[float, float, float, float, str]]] = []
    for w in in_words:
        wy_mid = 0.5 * (w[1] + w[3])
        if not visual_rows:
            visual_rows.append([w])
            continue
        prev_row = visual_rows[-1]
        prev_y = sum(0.5 * (pw[1] + pw[3]) for pw in prev_row) / len(prev_row)
        crossed_rule = any(min(prev_y, wy_mid) < ry < max(prev_y, wy_mid) for ry in all_rule_ys)
        if not crossed_rule and abs(wy_mid - prev_y) <= 4.2:
            prev_row.append(w)
        else:
            visual_rows.append([w])

    if len(visual_rows) < 2:
        return None

    # Adaptive intra-cell vs inter-column gap threshold (typical PDF space ~2.0-3.5pt, col gap >= 5.0pt)
    small_gaps: list[float] = []
    for r in visual_rows:
        sr = sorted(r, key=lambda w: w[0])
        for a, b in zip(sr, sr[1:]):
            g = b[0] - a[2]
            if 0.4 <= g <= 4.5:
                small_gaps.append(g)
    if small_gaps:
        small_gaps.sort()
        med_space = small_gaps[len(small_gaps) // 2]
        gap_thr = max(3.8, min(6.2, med_space * 1.75))
    else:
        gap_thr = 4.5

    row_y_mids = [
        sum(0.5 * (pw[1] + pw[3]) for pw in r) / len(r)
        for r in visual_rows
    ]
    row_cell_lists = [_cluster_row_cells(r, gap_thr) for r in visual_rows]
    paired_rows = [(y_m, rc) for y_m, rc in zip(row_y_mids, row_cell_lists) if rc]
    row_cell_lists = [rc for _, rc in paired_rows]
    row_y_mids = [y_m for y_m, _ in paired_rows]

    # Exclude super-header rows that sit directly above cmidrules when inferring leaf column bands
    leaf_rows_for_bands = [
        rc for y_m, rc in zip(row_y_mids, row_cell_lists)
        if not any(0.5 <= (cy - y_m) <= 15.0 for _, _, cy in cmidrules)
    ]
    bands = _infer_column_bands(leaf_rows_for_bands or row_cell_lists, table_w)
    if len(bands) < 2:
        return None

    first_midrule_y = rule_ys[1] if len(rule_ys) >= 2 else ry1
    matrix: list[list[str]] = []
    for row_idx, (row_y, row_cells) in enumerate(zip(row_y_mids, row_cell_lists)):
        row_out = [""] * len(bands)
        row_cmids = [c for c in cmidrules if 0.5 <= (c[2] - row_y) <= 15.0]
        is_header_zone = row_y < first_midrule_y
        for cx0, cx1, ctxt in row_cells:
            c_mid = 0.5 * (cx0 + cx1)
            # 1. If a cmidrule sits directly under this super-header cell, span every column band covered by the cmidrule
            matched_cmid = next(
                (
                    (mx0, mx1)
                    for mx0, mx1, _ in row_cmids
                    if (mx0 - 8.0) <= c_mid <= (mx1 + 8.0)
                ),
                None,
            )
            if matched_cmid is not None:
                mx0, mx1 = matched_cmid
                spanned_cols = [
                    idx for idx, (bx0, bx1) in enumerate(bands)
                    if (mx0 - 4.0) <= 0.5 * (bx0 + bx1) <= (mx1 + 4.0)
                    or max(0.0, min(mx1, bx1) - max(mx0, bx0)) >= 0.25 * max(bx1 - bx0, 1.0)
                ]
                if spanned_cols:
                    for col_i in spanned_cols:
                        row_out[col_i] = f"{row_out[col_i]} {ctxt}".strip() if row_out[col_i] else ctxt
                    continue

            # 2. If in multi-row header zone and wide cell bbox spans >=2 bands cleanly, propagate across those bands
            if is_header_zone and row_idx < 2 and len(row_cells) < len(bands):
                wide_cols = [
                    idx for idx, (bx0, bx1) in enumerate(bands)
                    if max(0.0, min(cx1, bx1) - max(cx0, bx0)) >= 0.25 * max(bx1 - bx0, 1.0)
                ]
                if len(wide_cols) >= 2:
                    for col_i in wide_cols:
                        row_out[col_i] = f"{row_out[col_i]} {ctxt}".strip() if row_out[col_i] else ctxt
                    continue

            # 3. Standard single-column assignment by maximum horizontal overlap / nearest midpoint
            best_idx = 0
            best_ov = -1.0
            for idx, (bx0, bx1) in enumerate(bands):
                ov = max(0.0, min(cx1, bx1) - max(cx0, bx0))
                if ov > best_ov:
                    best_ov = ov
                    best_idx = idx
            if best_ov <= 0.0:
                best_idx = min(
                    range(len(bands)),
                    key=lambda idx: abs(c_mid - 0.5 * (bands[idx][0] + bands[idx][1])),
                )
            row_out[best_idx] = f"{row_out[best_idx]} {ctxt}".strip() if row_out[best_idx] else ctxt
        if any(row_out):
            matrix.append(row_out)

    multi_cell_rows = sum(1 for r in matrix if sum(1 for c in r if c) >= 2)
    if len(matrix) < 2 or multi_cell_rows < 2:
        return None

    # Drop completely empty columns
    non_empty_cols = [c_i for c_i in range(len(bands)) if any(r[c_i] for r in matrix)]
    if len(non_empty_cols) < 2:
        return None
    compact_rows = [[r[c_i] for c_i in non_empty_cols] for r in matrix]

    bbox = [round(rx0, 2), round(ry0, 2), round(rx1, 2), round(ry1, 2)]
    return bbox, compact_rows


def extract_booktabs_tables_from_page(
    page: fitz.Page,
    derot: fitz.Matrix | None = None,
) -> list[tuple[list[float], list[list[str]]]]:
    """
    Detects and extracts LaTeX booktabs tables (horizontal rules only, no vertical grid borders,
    supporting multi-level \\cmidrule super-headers) on `page`, returning `[(bbox, rows), ...]`.
    """
    if not hasattr(page, "get_drawings") or not hasattr(page, "get_text"):
        return []
    mat = derot if derot is not None else getattr(page, "derotation_matrix", fitz.Identity)
    h_rules, v_rules = _extract_horizontal_and_vertical_rules(page, mat)
    if len(h_rules) < 3:
        return []
    regions = _group_booktabs_rules(h_rules, v_rules)
    if not regions:
        return []
    _extract_partial_cmidrules(page, mat, regions)

    try:
        raw_words = page.get_text("words") or []
    except Exception:
        return []

    words: list[tuple[float, float, float, float, str]] = []
    for item in raw_words:
        if len(item) < 5:
            continue
        txt = str(item[4] or "").strip()
        if not txt:
            continue
        wr = fitz.Rect(float(item[0]), float(item[1]), float(item[2]), float(item[3])) * mat
        words.append((float(wr.x0), float(wr.y0), float(wr.x1), float(wr.y1), txt))

    if not words:
        return []

    out: list[tuple[list[float], list[list[str]]]] = []
    for reg in regions:
        parsed = _reconstruct_table_from_region(words, reg)
        if parsed is not None:
            out.append(parsed)
    out.sort(key=lambda entry: (round(float(entry[0][1]), 1), float(entry[0][0])))
    return out
