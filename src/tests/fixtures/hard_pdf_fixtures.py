"""
Deterministic Hard PDF Fixture Generator for Document Intelligence Verification & Benchmarking.

Generates 5 canonical difficult scientific PDF archetypes purely via PyMuPDF (zero binary PDFs
committed to git, 100% reproducible across Windows/Linux/macOS):
  1. Scanned PDFs (pure raster scan, rotated 90°/270° scan, hybrid watermark+scan, bilingual VI/EN).
  2. 2-Column Academic PDF (header + Band 1 L/R + mid-page spanning banner + Band 2 L/R + wrapped hyphens).
  3. Multi-Level Header Tables (3-level colspan=3 bordered table + booktabs \\cmidrule table)
     & 3-Page Cross-Page Continuation Table (headerless + repeated multi-level header).
  4. Complex 2-Column Equations (stacked fraction `(1)` in left column & display equation `(2)`
     in right column at the exact same Y coordinate, with `where` variable definitions).
  5. Vector Charts & Branching Flowchart (printed-label bar chart, axis-estimated bar chart,
     multi-series line chart with legend, and box-and-arrow flowchart).
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Sequence

import fitz


def make_scanned_pdf_fixture(
    path: Path,
    text_lines: Sequence[str],
    *,
    rotation: int = 0,
    hybrid_watermark_header: str = "",
) -> Path:
    """Creates a scanned raster PDF (optionally rotated and/or with a digital watermark header)."""
    with fitz.open() as src:
        p = src.new_page(width=560, height=340)
        y = 75
        for ln in text_lines:
            p.insert_text((36, y), ln, fontsize=20, color=(0, 0, 0))
            y += 40
        png_bytes = p.get_pixmap(matrix=fitz.Matrix(2.0, 2.0), alpha=False).tobytes("png")

    with fitz.open() as doc:
        page = doc.new_page(width=560, height=340)
        # Cover >= 75% of page area with the raster scan image
        img_rect = fitz.Rect(10, 32 if hybrid_watermark_header else 0, 550, 336)
        page.insert_image(img_rect, stream=png_bytes)
        if hybrid_watermark_header:
            page.insert_text((28, 22), hybrid_watermark_header, fontsize=9, color=(0.3, 0.3, 0.3))
        if rotation:
            page.set_rotation(rotation)
        doc.save(str(path), no_new_id=True)
    return path


def make_two_column_academic_pdf_fixture(path: Path, *, rotation: int = 0) -> Path:
    """
    Creates a realistic 2-column academic page with:
      - Full-width title & abstract header
      - Band 1: Left column (`LEFT_B1_START` ... wrapped hyphen `evalua-\ntion` + `Hybrid-X`),
                Right column (`RIGHT_B1_START` ... `MMLU-Pro`)
      - Mid-page full-width spanning banner (`MID_SPAN_BANNER`)
      - Band 2: Left column (`LEFT_B2_START`), Right column (`RIGHT_B2_START`)
      - Isolated bottom page-number footer (`1`)
    """
    with fitz.open() as doc:
        page = doc.new_page(width=595, height=842)
        # Full-width Title & Abstract Header
        page.insert_textbox(
            fitz.Rect(48, 36, 547, 92),
            "HEADER_TITLE: Scalable Multi-Agent Document Intelligence\n"
            "Abstract: This study investigates two-column reading fidelity and compound entity preservation.",
            fontsize=10.5,
        )
        # Band 1: Left Column (y = 110..330)
        page.insert_textbox(
            fitz.Rect(48, 110, 282, 210),
            "LEFT_B1_PARA1: In the first left paragraph, we perform comprehensive evalua-\n"
            "tion of Hybrid-X under realistic multi-column publishing constraints.",
            fontsize=9.5,
        )
        page.insert_textbox(
            fitz.Rect(48, 222, 282, 320),
            "LEFT_B1_PARA2: Second left paragraph continues directly beneath the first left paragraph "
            "before the reader moves across to the right column.",
            fontsize=9.5,
        )
        # Band 1: Right Column (y = 110..330)
        page.insert_textbox(
            fitz.Rect(312, 110, 547, 210),
            "RIGHT_B1_PARA1: After finishing the upper left column, the upper right column reports "
            "MMLU-Pro benchmark gains using BGE-M3 dense retrieval.",
            fontsize=9.5,
        )
        page.insert_textbox(
            fitz.Rect(312, 222, 547, 320),
            "RIGHT_B1_PARA2: Second right paragraph completes the upper two-column band prior to "
            "the full-width mid-page banner.",
            fontsize=9.5,
        )
        # Mid-page full-width spanning block (y = 350..410)
        page.insert_textbox(
            fitz.Rect(48, 350, 547, 410),
            "MID_SPAN_BANNER: Full-width architectural overview separating upper and lower two-column bands "
            "across the entire academic page width.",
            fontsize=9.5,
        )
        # Band 2: Left Column (y = 435..650)
        page.insert_textbox(
            fitz.Rect(48, 435, 282, 535),
            "LEFT_B2_PARA1: Lower left paragraph begins only after the mid-page spanning banner.",
            fontsize=9.5,
        )
        page.insert_textbox(
            fitz.Rect(48, 545, 282, 645),
            "LEFT_B2_PARA2: Lower left second paragraph summarizes ablations cleanly.",
            fontsize=9.5,
        )
        # Band 2: Right Column (y = 435..650)
        page.insert_textbox(
            fitz.Rect(312, 435, 547, 535),
            "RIGHT_B2_PARA1: Lower right paragraph concludes the main experimental analysis.",
            fontsize=9.5,
        )
        page.insert_textbox(
            fitz.Rect(312, 545, 547, 645),
            "RIGHT_B2_PARA2: Final closing sentence of the two-column page.",
            fontsize=9.5,
        )
        # Isolated numeric page footer in bottom margin (y > 800)
        page.insert_text((294, 818), "1", fontsize=9)
        if rotation:
            page.set_rotation(rotation)
        doc.save(str(path), no_new_id=True)
    return path


def _draw_bordered_multilevel_table(
    page: fitz.Page,
    *,
    x0: float,
    y0: float,
    col_widths: Sequence[float],
    row_h: float,
    caption: str,
    header_specs: Sequence[Sequence[tuple[int, int, str]]],
    data_rows: Sequence[Sequence[str]],
) -> list[float]:
    """
    Draws a vector-bordered table supporting multi-level merged header cells `(start_col, span, text)`.
    """
    total_w = sum(col_widths)
    n_hdr = len(header_specs)
    n_rows = n_hdr + len(data_rows)
    total_h = row_h * n_rows

    if caption:
        page.insert_text((x0, max(20.0, y0 - 10.0)), caption, fontsize=10)

    col_xs = [x0]
    for cw in col_widths:
        col_xs.append(col_xs[-1] + cw)

    # Outer border + horizontal lines between all rows
    for r_i in range(n_rows + 1):
        y = y0 + r_i * row_h
        page.draw_line((x0, y), (x0 + total_w, y), color=(0, 0, 0), width=0.8)

    # Vertical borders for header rows (respecting merged colspan cells!)
    for r_i, specs in enumerate(header_specs):
        ry0 = y0 + r_i * row_h
        ry1 = ry0 + row_h
        page.draw_line((x0, ry0), (x0, ry1), color=(0, 0, 0), width=0.8)
        for start_c, span, txt in specs:
            cx0 = col_xs[start_c]
            cx1 = col_xs[start_c + span]
            page.draw_line((cx1, ry0), (cx1, ry1), color=(0, 0, 0), width=0.8)
            if txt:
                page.insert_textbox(
                    fitz.Rect(cx0 + 3.0, ry0 + 4.0, cx1 - 3.0, ry1 - 2.0),
                    txt,
                    fontsize=8.2,
                )

    # Vertical borders + text for data rows
    data_y0 = y0 + n_hdr * row_h
    for cx in col_xs:
        page.draw_line((cx, data_y0), (cx, y0 + total_h), color=(0, 0, 0), width=0.8)

    for d_i, row in enumerate(data_rows):
        ry0 = data_y0 + d_i * row_h
        ry1 = ry0 + row_h
        for c_i, val in enumerate(row):
            if val:
                page.insert_textbox(
                    fitz.Rect(col_xs[c_i] + 3.0, ry0 + 4.0, col_xs[c_i + 1] - 3.0, ry1 - 2.0),
                    val,
                    fontsize=8.2,
                )
    return [x0, y0, x0 + total_w, y0 + total_h]


def make_multilevel_header_table_pdf_fixture(path: Path) -> Path:
    """
    Creates a 2-page PDF containing:
      - Page 1: 3-level header bordered table with `colspan=3` (`Dataset A` across 3 columns)
                and `colspan=2` (`Dataset B` across 2 columns).
      - Page 2: LaTeX booktabs multi-level table with `\\toprule`, `\\cmidrule` over cols 2..4 & 5..6,
                `\\midrule`, and `\\bottomrule` (ZERO vertical lines!).
    """
    with fitz.open() as doc:
        # Page 1: 3-level bordered table with colspan=3 + colspan=2
        p1 = doc.new_page(width=640, height=600)
        _draw_bordered_multilevel_table(
            p1,
            x0=36.0,
            y0=70.0,
            col_widths=(112.0, 88.0, 88.0, 88.0, 88.0, 88.0),
            row_h=26.0,
            caption="Table 1: Three-Level Multi-Benchmark Evaluation",
            header_specs=[
                [(0, 1, "Model"), (1, 3, "Dataset A"), (4, 2, "Dataset B")],
                [(0, 1, ""), (1, 2, "Val"), (3, 1, "Test"), (4, 1, "Val"), (5, 1, "Test")],
                [(0, 1, ""), (1, 1, "Acc (%)"), (2, 1, "F1 (%)"), (3, 1, "Acc (%)"), (4, 1, "Acc (%)"), (5, 1, "F1 (%)")],
            ],
            data_rows=[
                ["Aurora-7B", "81.2", "79.5", "80.4", "88.1", "86.7"],
                ["Borealis-8B", "83.6", "82.1", "82.9", "90.4", "89.2"],
            ],
        )

        # Page 2: LaTeX Booktabs multi-level table with \cmidrule (zero vertical lines)
        p2 = doc.new_page(width=640, height=600)
        p2.insert_text((44, 62), "Table 2: Booktabs Multi-Level Ablation with Cmidrule", fontsize=10)
        # \toprule
        p2.draw_line((44, 72), (566, 72), width=1.1)
        # Row 0 super-headers centered above cmidrule spans
        p2.insert_text((50, 88), "System", fontsize=8.5)
        p2.insert_text((230, 88), "ScienceQA", fontsize=8.5)
        p2.insert_text((455, 88), "DocVQA", fontsize=8.5)
        # \cmidrule(lr){2-4} and \cmidrule(lr){5-6}
        p2.draw_line((158, 94), (392, 94), width=0.6)
        p2.draw_line((408, 94), (562, 94), width=0.6)
        # Row 1 sub-headers
        p2.insert_text((166, 108), "EM (%)", fontsize=8.5)
        p2.insert_text((248, 108), "F1 (%)", fontsize=8.5)
        p2.insert_text((328, 108), "Lat (ms)", fontsize=8.5)
        p2.insert_text((418, 108), "ANLS (%)", fontsize=8.5)
        p2.insert_text((500, 108), "Lat (ms)", fontsize=8.5)
        # \midrule
        p2.draw_line((44, 114), (566, 114), width=0.7)
        # Data rows
        for idx, vals in enumerate([
            ("Sparse-BM25", "71.4", "74.2", "11.2", "68.5", "12.0"),
            ("Hybrid-RRF", "84.9", "87.3", "18.6", "83.1", "19.4"),
        ]):
            y = 130 + idx * 18
            xs = (50, 166, 248, 328, 418, 500)
            for x, v in zip(xs, vals):
                p2.insert_text((x, y), v, fontsize=8.5)
        # \bottomrule
        p2.draw_line((44, 160), (566, 160), width=1.1)

        doc.save(str(path), no_new_id=True)
    return path


def make_crosspage_multilevel_table_pdf_fixture(path: Path) -> Path:
    """
    Creates a 3-page stitched table with multi-level headers:
      - Page 1: `Table 3: Long-Horizon Model Suite` with 2-level headers + 10 rows (M01..M10).
      - Page 2: Headerless continuation of 10 rows (M11..M20).
      - Page 3: `Table 3 (continued)` with repeated 2-level headers + 10 rows (M21..M30).
    """
    col_widths = (130.0, 100.0, 100.0, 100.0, 100.0)
    hdr_specs = [
        [(0, 1, "Model"), (1, 2, "Validation"), (3, 2, "Test")],
        [(0, 1, ""), (1, 1, "Acc (%)"), (2, 1, "Lat (ms)"), (3, 1, "Acc (%)"), (4, 1, "Lat (ms)")],
    ]

    def _rows(start: int, count: int) -> list[list[str]]:
        return [
            [
                f"Model-{i:02d}",
                f"{70.0 + i * 0.5:.1f}",
                f"{10.0 + i * 0.2:.1f}",
                f"{69.5 + i * 0.5:.1f}",
                f"{10.4 + i * 0.2:.1f}",
            ]
            for i in range(start, start + count)
        ]

    with fitz.open() as doc:
        p1 = doc.new_page(width=620, height=700)
        _draw_bordered_multilevel_table(
            p1, x0=44.0, y0=80.0, col_widths=col_widths, row_h=24.0,
            caption="Table 3: Long-Horizon Model Suite",
            header_specs=hdr_specs,
            data_rows=_rows(1, 10),
        )

        p2 = doc.new_page(width=620, height=700)
        _draw_bordered_multilevel_table(
            p2, x0=44.0, y0=60.0, col_widths=col_widths, row_h=24.0,
            caption="",
            header_specs=[],
            data_rows=_rows(11, 10),
        )

        p3 = doc.new_page(width=620, height=700)
        _draw_bordered_multilevel_table(
            p3, x0=44.0, y0=60.0, col_widths=col_widths, row_h=24.0,
            caption="Table 3 (continued): Long-Horizon Model Suite",
            header_specs=hdr_specs,
            data_rows=_rows(21, 10),
        )
        doc.save(str(path), no_new_id=True)
    return path


def make_two_column_equations_pdf_fixture(path: Path) -> Path:
    """
    Creates a 2-column academic page with two independent equations at the EXACT SAME Y band:
      - Left column: Stacked fraction `y = a / b (1)` + `where b != 0 is the scale factor.`
      - Right column: Display equation `L_total = alpha * x + beta (2)` + `where alpha > 0 controls weight.`
    """
    with fitz.open() as doc:
        page = doc.new_page(width=595, height=842)
        # Left column prose + Equation (1) stacked fraction at y=160..195 + variable def
        page.insert_text((48, 80), "2.1 Left Column Formulation", fontsize=11)
        page.insert_text((48, 108), "We normalize the score ratio as follows:", fontsize=9.5)
        page.insert_text((48, 128), "Each trial records the ratio cleanly:", fontsize=9.5)
        page.insert_text((80, 168), "y =", fontsize=11)
        page.insert_text((118, 159), "a", fontsize=11)
        page.draw_line((112, 164), (138, 164), color=(0, 0, 0), width=1.0)
        page.insert_text((118, 178), "b", fontsize=11)
        page.insert_text((248, 168), "(1)", fontsize=10)
        page.insert_text((48, 206), "where b != 0 is the scale factor.", fontsize=9.5)
        page.insert_text((48, 232), "Additional left column analysis follows.", fontsize=9.5)

        # Right column prose + Equation (2) at exact same y=160..195 + variable def
        page.insert_text((320, 80), "2.2 Right Column Loss Function", fontsize=11)
        page.insert_text((320, 108), "The total objective combines two terms:", fontsize=9.5)
        page.insert_text((320, 128), "We optimize the weighted objective below:", fontsize=9.5)
        page.insert_text((348, 168), "L_total = alpha * x + beta", fontsize=10.5)
        page.insert_text((520, 168), "(2)", fontsize=10)
        page.insert_text((320, 206), "where alpha > 0 controls weight.", fontsize=9.5)
        page.insert_text((320, 232), "Additional right column analysis follows.", fontsize=9.5)

        doc.save(str(path), no_new_id=True)
    return path


def _draw_arrow(page: fitz.Page, start: tuple[float, float], end: tuple[float, float], label: str = "") -> None:
    sx, sy = start
    ex, ey = end
    page.draw_line((sx, sy), (ex, ey), color=(0.1, 0.1, 0.1), width=1.2)
    dx, dy = ex - sx, ey - sy
    length = math.hypot(dx, dy) or 1.0
    ux, uy = dx / length, dy / length
    px, py = -uy, ux
    tip = (ex, ey)
    left = (ex - ux * 7.5 + px * 3.5, ey - uy * 7.5 + py * 3.5)
    right = (ex - ux * 7.5 - px * 3.5, ey - uy * 7.5 - py * 3.5)
    shape = page.new_shape()
    shape.draw_polyline([left, tip, right, left])
    shape.finish(color=(0.1, 0.1, 0.1), fill=(0.1, 0.1, 0.1), closePath=True)
    shape.commit()
    if label:
        page.insert_text((0.5 * (sx + ex) - 10, 0.5 * (sy + ey) - 6), label, fontsize=8.5)


def make_vector_charts_and_diagram_pdf_fixture(path: Path) -> Path:
    """
    Creates a 3-page PDF containing:
      - Page 1: Vector Bar Chart WITH printed value labels (`Figure 1: Engine p99 Latency (ms)`).
      - Page 2: Vector Bar Chart WITHOUT printed value labels (`Figure 2: Throughput Comparison (QPS)`),
                requiring Y-axis tick calibration (`0, 50, 100`).
      - Page 3: Vector 2-Series Line Chart with Legend (`Figure 3: Accuracy over Epochs (%)`)
                AND Vector Box-and-Arrow Branching Flowchart (`Figure 4: Verification Pipeline`).
    """
    with fitz.open() as doc:
        # Page 1: Bar Chart with printed values
        p1 = doc.new_page(width=595, height=500)
        p1.insert_text((70, 42), "Figure 1: Engine p99 Latency (ms)", fontsize=11)
        p1.insert_text((44, 72), "Latency (ms)", fontsize=9)
        # Axes L-frame: x0=95, y0=85, x1=475, y1=325 (plot height = 240 for 0..30 -> 8 pt per ms)
        p1.draw_line((95, 85), (95, 325), color=(0, 0, 0), width=1.2)
        p1.draw_line((95, 325), (475, 325), color=(0, 0, 0), width=1.2)
        for val, ty in [(30, 88), (20, 168), (10, 248), (0, 328)]:
            p1.insert_text((66, ty), str(val), fontsize=8.5)
        bar_specs_p1 = [
            ("Hybrid-X", 14.6, 135, (0.2, 0.5, 0.85)),
            ("Baseline-A", 24.2, 245, (0.85, 0.35, 0.25)),
            ("Baseline-B", 19.8, 355, (0.25, 0.7, 0.4)),
        ]
        for lbl, val, bx0, color in bar_specs_p1:
            bh = val * 8.0
            by0 = 325.0 - bh
            p1.draw_rect(fitz.Rect(bx0, by0, bx0 + 52, 325.0), color=(0.1, 0.1, 0.1), fill=color)
            p1.insert_text((bx0 + 10, by0 - 5), f"{val:.1f}", fontsize=9)
            p1.insert_text((bx0 + 4, 342), lbl, fontsize=9)

        # Page 2: Bar Chart WITHOUT printed labels (axis-estimated)
        p2 = doc.new_page(width=595, height=500)
        p2.insert_text((70, 42), "Figure 2: Throughput Comparison (QPS)", fontsize=11)
        p2.insert_text((44, 72), "Throughput (QPS)", fontsize=9)
        # Plot: y0=100 -> 100 QPS, y1=300 -> 0 QPS (2 pt per QPS)
        p2.draw_line((95, 100), (95, 300), color=(0, 0, 0), width=1.2)
        p2.draw_line((95, 300), (475, 300), color=(0, 0, 0), width=1.2)
        for val, ty in [(100, 103), (50, 203), (0, 303)]:
            p2.insert_text((62, ty), str(val), fontsize=8.5)
        for lbl, val, bx0 in [("Engine-A", 40.0, 140), ("Engine-B", 80.0, 255), ("Engine-C", 60.0, 370)]:
            by0 = 300.0 - val * 2.0
            p2.draw_rect(fitz.Rect(bx0, by0, bx0 + 50, 300.0), color=(0.1, 0.1, 0.1), fill=(0.25, 0.55, 0.8))
            p2.insert_text((bx0 + 2, 318), lbl, fontsize=9)

        # Page 3: Line Chart with Legend (top half) + Branching Flowchart (bottom half)
        p3 = doc.new_page(width=595, height=780)
        p3.insert_text((70, 38), "Figure 3: Accuracy over Epochs (%)", fontsize=11)
        p3.insert_text((44, 64), "Accuracy (%)", fontsize=9)
        # Plot: x0=95..455, y0=75 (100%) .. y1=275 (0%) -> 2 pt per %
        p3.draw_line((95, 75), (95, 275), color=(0, 0, 0), width=1.2)
        p3.draw_line((95, 275), (455, 275), color=(0, 0, 0), width=1.2)
        for val, ty in [(100, 78), (50, 178), (0, 278)]:
            p3.insert_text((62, ty), str(val), fontsize=8.5)
        epochs = [("E1", 145), ("E2", 265), ("E3", 385)]
        for elbl, ex in epochs:
            p3.insert_text((ex - 6, 292), elbl, fontsize=9)
        # Legend swatches
        p3.draw_rect(fitz.Rect(468, 90, 484, 98), color=(0.1, 0.35, 0.85), fill=(0.1, 0.35, 0.85))
        p3.insert_text((490, 98), "Aurora", fontsize=9)
        p3.draw_rect(fitz.Rect(468, 110, 484, 118), color=(0.85, 0.25, 0.2), fill=(0.85, 0.25, 0.2))
        p3.insert_text((490, 118), "Baseline", fontsize=9)
        # Aurora line: 70% -> 82% -> 94%
        aur_pts = [(145, 275 - 70 * 2), (265, 275 - 82 * 2), (385, 275 - 94 * 2)]
        sh1 = p3.new_shape()
        sh1.draw_polyline(aur_pts)
        sh1.finish(color=(0.1, 0.35, 0.85), width=1.8)
        sh1.commit()
        for (px, py), val in zip(aur_pts, ["70", "82", "94"]):
            p3.insert_text((px - 6, py - 6), val, fontsize=8.5)
        # Baseline line: 60% -> 66% -> 71%
        bas_pts = [(145, 275 - 60 * 2), (265, 275 - 66 * 2), (385, 275 - 71 * 2)]
        sh2 = p3.new_shape()
        sh2.draw_polyline(bas_pts)
        sh2.finish(color=(0.85, 0.25, 0.2), width=1.8)
        sh2.commit()
        for (px, py), val in zip(bas_pts, ["60", "66", "71"]):
            p3.insert_text((px - 6, py + 12), val, fontsize=8.5)

        # Bottom half: Vector Box-and-Arrow Flowchart
        p3.insert_text((70, 390), "Figure 4: Verification Pipeline", fontsize=11)
        boxes = [
            (fitz.Rect(70, 430, 170, 470), "Draft"),
            (fitz.Rect(240, 430, 350, 470), "Checker"),
            (fitz.Rect(430, 410, 530, 450), "Writer"),
            (fitz.Rect(430, 480, 530, 520), "Retrieval"),
        ]
        for rect, lbl in boxes:
            p3.draw_rect(rect, color=(0.1, 0.1, 0.1), width=1.0)
            p3.insert_text((rect.x0 + 18, rect.y0 + 24), lbl, fontsize=9.5)
        _draw_arrow(p3, (170, 450), (240, 450))
        _draw_arrow(p3, (350, 442), (430, 430), label="Pass")
        _draw_arrow(p3, (350, 460), (430, 500), label="Fail")

        doc.save(str(path), no_new_id=True)
    return path
