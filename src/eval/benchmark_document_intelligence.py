"""
Document Intelligence Extraction Benchmark (Offline, Deterministic).

Evaluates all 5 hard PDF fixture families and reports the canonical **Extraction** metrics:
  1. `two_col_order_accuracy`
  2. `multilevel_table_cell_f1`
  3. `cross_page_stitch_accuracy`
  4. `equation_recovery_rate`
  5. `chart_value_accuracy`
  6. `evidence_unit_schema_completeness`
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import tempfile
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
TESTS_DIR = ROOT / "tests"
if str(TESTS_DIR) not in sys.path:
    sys.path.insert(0, str(TESTS_DIR))

from core.confidence_calibration import (
    DEFAULT_CONFIDENCE_CALIBRATOR,
    extract_unit_quality_features,
)
from core.pdf_ingest import clear_ingest_caches
from core.state import normalize_evidence_unit
from core.tools import clear_pdf_cache, load_or_parse_selected_pdf
from fixtures.hard_pdf_fixtures import (
    make_crosspage_multilevel_table_pdf_fixture,
    make_multilevel_header_table_pdf_fixture,
    make_two_column_academic_pdf_fixture,
    make_two_column_equations_pdf_fixture,
    make_vector_charts_and_diagram_pdf_fixture,
)


def _canonical_table_id(logical_table_id: str | None, fallback_idx: int) -> str:
    raw = str(logical_table_id or "").strip()
    m = re.search(r"(ltab\d+)$", raw, flags=re.IGNORECASE)
    if m:
        return m.group(1).lower()
    return raw or f"ltab{fallback_idx + 1}"


def extract_table_cell_6tuples(
    table_chunks: list[dict[str, Any]],
    *,
    document_id: str,
) -> set[tuple[str, str, str, str, str, str]]:
    """Extract canonical 6-tuples: (document_id, table_id, row_header, column_header, value, unit)."""
    tuples: set[tuple[str, str, str, str, str, str]] = set()
    doc_key = str(document_id or "").strip()
    for idx, tc in enumerate(table_chunks):
        tm = tc.get("table_metadata") if isinstance(tc.get("table_metadata"), dict) else {}
        tid = _canonical_table_id(tm.get("logical_table_id") or tm.get("table_id"), idx)
        for cell in tm.get("cells") or []:
            if not isinstance(cell, dict):
                continue
            row_h = str(cell.get("row_header") or "").strip()
            col_h = str(cell.get("col_header") or cell.get("column_header") or "").strip()
            val = str(cell.get("value") or "").strip()
            unit = str(cell.get("unit") or "").strip()
            if not row_h and not val:
                continue
            tuples.add((doc_key, tid, row_h, col_h, val, unit))
    return tuples


def compute_table_cell_6tuple_metrics(
    found_tuples: set[tuple[str, str, str, str, str, str]],
    expected_tuples: set[tuple[str, str, str, str, str, str]],
) -> dict[str, float]:
    """Compute exact 6-tuple Precision, Recall, and F1 over (doc_id, table_id, row, col, val, unit)."""
    hits = len(found_tuples & expected_tuples)
    precision = hits / float(len(found_tuples)) if found_tuples else (1.0 if not expected_tuples else 0.0)
    recall = hits / float(len(expected_tuples)) if expected_tuples else 1.0
    f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    return {
        "hits": float(hits),
        "found_count": float(len(found_tuples)),
        "expected_count": float(len(expected_tuples)),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
    }


def _row_numeric_key(row: list[Any]) -> float | None:
    if not row:
        return None
    m = re.search(r"(\d+(?:\.\d+)?)", str(row[0]).strip())
    if not m:
        return None
    try:
        return float(m.group(1))
    except ValueError:
        return None


def compute_cross_page_stitch_accuracy(
    table_chunks: list[dict[str, Any]],
    *,
    expected_pages: list[int] | None = None,
    expected_row_count: int = 30,
    expected_rows: list[list[str]] | None = None,
    min_columns: int = 2,
) -> float:
    """
    Strictly score cross-page stitching:
      - Penalizes split `logical_table_id` across pages (`lid_factor`).
      - Verifies exact `spanned_pages == target_pages` (`page_factor`).
      - Verifies row coverage, absence of duplicates, multi-column value completeness
        (rejecting single-column / value-less tables), and exact row ordering (either against
        `expected_rows` across every column, or monotonic ascending row ordering when no
        explicit gold row matrix is supplied).
    """
    target_pages = list(expected_pages or [1, 2, 3])
    if not table_chunks:
        return 0.0
    ordered_chunks = sorted(table_chunks, key=lambda c: int(c.get("page_no") or c.get("page") or 0))
    lids = {
        str((c.get("table_metadata") or {}).get("logical_table_id") or "").strip()
        for c in ordered_chunks
    }
    lids.discard("")
    if not lids:
        return 0.0
    # Split logical_table_id across pages MUST be penalized even if all rows exist.
    lid_factor = 1.0 / float(len(lids))

    extracted_rows: list[list[str]] = [
        [str(cell).strip() for cell in r]
        for c in ordered_chunks
        for r in ((c.get("table_metadata") or {}).get("raw_data_rows") or [])
        if isinstance(r, (list, tuple)) and any(str(cell).strip() for cell in r)
    ]
    if not extracted_rows:
        return 0.0

    chunk_page_matches = sum(
        1
        for c in ordered_chunks
        if list((c.get("table_metadata") or {}).get("spanned_pages") or []) == target_pages
    )
    page_factor = chunk_page_matches / float(max(len(ordered_chunks), 1))

    if expected_rows:
        exp_norm = [[str(cell).strip() for cell in r] for r in expected_rows]
        exp_n = len(exp_norm)
        exact_pos_matches = sum(
            1
            for i in range(min(len(extracted_rows), exp_n))
            if extracted_rows[i] == exp_norm[i]
        )
        pos_accuracy = exact_pos_matches / float(max(exp_n, 1))
        duplicate_penalty = float(exp_n) / float(len(extracted_rows)) if len(extracted_rows) > exp_n else 1.0
        return round(lid_factor * page_factor * pos_accuracy * duplicate_penalty, 4)

    # Generic structural validation (no gold row list provided):
    row_keys = [r[0] for r in extracted_rows if r]
    unique_rows = set(row_keys)
    row_coverage = min(len(unique_rows), expected_row_count) / float(max(expected_row_count, 1))
    duplicate_penalty = (
        float(expected_row_count) / float(len(row_keys))
        if len(row_keys) > expected_row_count
        else 1.0
    )

    # Multi-column completeness: require >= min_columns non-empty cells per row (catches value-less tables)
    req_cols = max(1, int(min_columns))
    complete_col_rows = sum(
        1 for r in extracted_rows if sum(1 for cell in r if cell) >= req_cols
    )
    col_factor = complete_col_rows / float(max(len(extracted_rows), 1))

    # Row order validation: when row identifiers carry numeric indices, check ascending sequence
    num_keys = [_row_numeric_key(r) for r in extracted_rows]
    valid_pairs = [
        (num_keys[i], num_keys[i + 1])
        for i in range(len(num_keys) - 1)
        if num_keys[i] is not None and num_keys[i + 1] is not None
    ]
    if valid_pairs:
        ascending_pairs = sum(1 for a, b in valid_pairs if b > a)
        order_factor = ascending_pairs / float(len(valid_pairs))
    else:
        order_factor = 1.0

    return round(lid_factor * page_factor * row_coverage * duplicate_penalty * col_factor * order_factor, 4)


EXPECTED_CROSSPAGE_ROWS: list[list[str]] = [
    [
        f"Model-{i:02d}",
        f"{70.0 + 0.5 * i:.1f}",
        f"{10.0 + 0.2 * i:.1f}",
        f"{69.5 + 0.5 * i:.1f}",
        f"{10.4 + 0.2 * i:.1f}",
    ]
    for i in range(1, 31)
]


EXPECTED_MULTILEVEL_6TUPLES: set[tuple[str, str, str, str, str, str]] = {
    # Table 1 (ltab1): Aurora-7B & Borealis-8B across 5 hierarchical columns
    ("multilevel.pdf", "ltab1", "Aurora-7B", "Dataset A / Val / Acc (%)", "81.2", "%"),
    ("multilevel.pdf", "ltab1", "Aurora-7B", "Dataset A / Val / F1 (%)", "79.5", "%"),
    ("multilevel.pdf", "ltab1", "Aurora-7B", "Dataset A / Test / Acc (%)", "80.4", "%"),
    ("multilevel.pdf", "ltab1", "Aurora-7B", "Dataset B / Val / Acc (%)", "88.1", "%"),
    ("multilevel.pdf", "ltab1", "Aurora-7B", "Dataset B / Test / F1 (%)", "86.7", "%"),
    ("multilevel.pdf", "ltab1", "Borealis-8B", "Dataset A / Val / Acc (%)", "83.6", "%"),
    ("multilevel.pdf", "ltab1", "Borealis-8B", "Dataset A / Val / F1 (%)", "82.1", "%"),
    ("multilevel.pdf", "ltab1", "Borealis-8B", "Dataset A / Test / Acc (%)", "82.9", "%"),
    ("multilevel.pdf", "ltab1", "Borealis-8B", "Dataset B / Val / Acc (%)", "90.4", "%"),
    ("multilevel.pdf", "ltab1", "Borealis-8B", "Dataset B / Test / F1 (%)", "89.2", "%"),
    # Table 2 (ltab2): Sparse-BM25 & Hybrid-RRF across 5 hierarchical columns
    ("multilevel.pdf", "ltab2", "Sparse-BM25", "ScienceQA / EM (%)", "71.4", "%"),
    ("multilevel.pdf", "ltab2", "Sparse-BM25", "ScienceQA / F1 (%)", "74.2", "%"),
    ("multilevel.pdf", "ltab2", "Sparse-BM25", "ScienceQA / Lat (ms)", "11.2", "ms"),
    ("multilevel.pdf", "ltab2", "Sparse-BM25", "DocVQA / ANLS (%)", "68.5", "%"),
    ("multilevel.pdf", "ltab2", "Sparse-BM25", "DocVQA / Lat (ms)", "12.0", "ms"),
    ("multilevel.pdf", "ltab2", "Hybrid-RRF", "ScienceQA / EM (%)", "84.9", "%"),
    ("multilevel.pdf", "ltab2", "Hybrid-RRF", "ScienceQA / F1 (%)", "87.3", "%"),
    ("multilevel.pdf", "ltab2", "Hybrid-RRF", "ScienceQA / Lat (ms)", "18.6", "ms"),
    ("multilevel.pdf", "ltab2", "Hybrid-RRF", "DocVQA / ANLS (%)", "83.1", "%"),
    ("multilevel.pdf", "ltab2", "Hybrid-RRF", "DocVQA / Lat (ms)", "19.4", "ms"),
}


def run_document_intelligence_benchmark() -> dict[str, object]:
    clear_pdf_cache()
    clear_ingest_caches()
    all_units: list[dict[str, object]] = []

    with tempfile.TemporaryDirectory(prefix="marag_docintel_bench_") as td:
        base = Path(td)

        # 1. 2-Column Band-Aware Order + De-Hyphenation
        p_2col = make_two_column_academic_pdf_fixture(base / "two_col.pdf")
        c_2col = load_or_parse_selected_pdf(str(p_2col))
        all_units.extend(c_2col)
        txt_2col = " ".join(c["text"] for c in c_2col if c.get("unit_type") == "text")
        expected_order = [
            "HEADER_TITLE", "LEFT_B1_PARA1", "LEFT_B1_PARA2", "RIGHT_B1_PARA1", "RIGHT_B1_PARA2",
            "MID_SPAN_BANNER", "LEFT_B2_PARA1", "LEFT_B2_PARA2", "RIGHT_B2_PARA1", "RIGHT_B2_PARA2",
        ]
        pos = [txt_2col.find(m) for m in expected_order]
        in_order_pairs = sum(1 for i in range(len(pos) - 1) if pos[i] >= 0 and pos[i + 1] > pos[i])
        order_acc = in_order_pairs / float(len(expected_order) - 1)
        dehyphen_ok = ("evaluation" in txt_2col) and ("Hybrid-X" in txt_2col) and ("MMLU-Pro" in txt_2col)
        two_col_score = round(0.8 * order_acc + (0.2 if dehyphen_ok else 0.0), 4)

        # 2. Multi-Level Table Cell 6-Tuple Precision / Recall / F1
        # Evaluates (document_id, table_id, row_header, column_header, value, unit)
        p_ml = make_multilevel_header_table_pdf_fixture(base / "multilevel.pdf")
        c_ml = load_or_parse_selected_pdf(str(p_ml))
        all_units.extend(c_ml)
        t_ml = [c for c in c_ml if c.get("unit_type") == "table"]
        found_6tuples = extract_table_cell_6tuples(t_ml, document_id="multilevel.pdf")
        cell_6tuple_metrics = compute_table_cell_6tuple_metrics(found_6tuples, EXPECTED_MULTILEVEL_6TUPLES)
        multilevel_cell_precision = cell_6tuple_metrics["precision"]
        multilevel_cell_recall = cell_6tuple_metrics["recall"]
        multilevel_cell_f1 = cell_6tuple_metrics["f1"]

        # 3. Cross-Page 3-Page Stitching Accuracy (verifies exact logical_table_id, page span, order, & 5 columns)
        p_cp = make_crosspage_multilevel_table_pdf_fixture(base / "crosspage.pdf")
        c_cp = load_or_parse_selected_pdf(str(p_cp))
        all_units.extend(c_cp)
        t_cp = [c for c in c_cp if c.get("unit_type") == "table"]
        cross_page_acc = compute_cross_page_stitch_accuracy(
            t_cp,
            expected_pages=[1, 2, 3],
            expected_row_count=30,
            expected_rows=EXPECTED_CROSSPAGE_ROWS,
            min_columns=5,
        )

        # 4. 2-Column Equations Recovery (zero cross-column bleed)
        p_eq = make_two_column_equations_pdf_fixture(base / "equations.pdf")
        c_eq = load_or_parse_selected_pdf(str(p_eq))
        all_units.extend(c_eq)
        eqs = [c for c in c_eq if c.get("unit_type") == "equation"]
        eq1_ok = any(("(1)" in c.get("text", "") and ("a/b" in c.get("text", "") or "\\frac{a}{b}" in c.get("latex", "")) and "L_total" not in c.get("equation", "")) for c in eqs)
        eq2_ok = any(("(2)" in c.get("text", "") and "L_total" in c.get("equation", "") and "\\frac{a}{b}" not in c.get("latex", "")) for c in eqs)
        eq_recovery = round(((1 if eq1_ok else 0) + (1 if eq2_ok else 0)) / 2.0, 4)

        # 5. Vector Charts + Diagram Value Accuracy
        p_ch = make_vector_charts_and_diagram_pdf_fixture(base / "charts.pdf")
        c_ch = load_or_parse_selected_pdf(str(p_ch))
        all_units.extend(c_ch)
        charts = [c for c in c_ch if c.get("unit_type") == "chart"]
        diags = [c for c in c_ch if c.get("unit_type") == "diagram"]
        chart_checks = [
            any(c["page_no"] == 1 and "14.6" in c["text"] and c["extraction_method"] == "chart_vector_printed" for c in charts),
            any(c["page_no"] == 2 and c["extraction_method"] == "chart_vector_axis_est" and any(abs(float(pt["y"]) - 80.0) <= 2.5 for pt in c["chart_metadata"]["series"][0]["points"]) for c in charts),
            any(c["page_no"] == 3 and c["chart_metadata"]["chart_type"] == "line" and "Aurora" in c["text"] and "94" in c["text"] for c in charts),
            any(d["extraction_method"] == "diagram_vector_graph" and any(e["condition"] == "Pass" for e in d["diagram_metadata"]["edges"]) for d in diags),
        ]
        chart_acc = round(sum(1 for ok in chart_checks if ok) / float(len(chart_checks)), 4)

    # 6. EvidenceUnit Schema Completeness
    normalized = [normalize_evidence_unit(u) for u in all_units]
    complete = sum(
        1 for u in normalized
        if u.get("extraction_method")
        and isinstance(u.get("confidence"), float)
        and 0.0 <= u["confidence"] <= 1.0
        and u.get("bbox")
        and u.get("context_hash")
    )
    schema_completeness = round(complete / float(max(len(normalized), 1)), 4)

    # 7. EvidenceUnit Confidence Calibration Audit (ECE & Brier Score across clean + degraded fixtures)
    calibration_samples: list[dict[str, object]] = []
    for u in normalized:
        feats = extract_unit_quality_features(
            str(u.get("text") or ""),
            extraction_method=str(u.get("extraction_method") or "native_text"),
            unit_type=str(u.get("unit_type") or "text"),
            bbox=u.get("bbox"),
        )
        is_struct_ok = bool(
            u.get("extraction_method")
            and u.get("bbox")
            and u.get("context_hash")
            and feats["lexical_cleanliness"] >= 0.78
            and feats["mojibake_ratio"] <= 0.05
        )
        calibration_samples.append({
            "confidence": float(u.get("confidence", 0.90)),
            "correct": is_struct_ok,
            "extraction_method": str(u.get("extraction_method") or "native_text"),
            "text": str(u.get("text") or ""),
            "bbox": u.get("bbox"),
            "unit_type": str(u.get("unit_type") or "text"),
        })

    # Standardized deterministic degraded-extraction stress fixtures covering OCR noise,
    # axis-estimated chart errors, and missing-bbox raw fallbacks so ECE/Brier span [0.15, 0.98].
    degraded_stress_samples: list[dict[str, object]] = [
        {"confidence": 0.84, "correct": False, "extraction_method": "ocr_tesseract", "text": "T\ufffdble 2: \ufffd\ufffd\ufffd 8?.1% §§§§", "bbox": None, "unit_type": "ocr_scan"},
        {"confidence": 0.82, "correct": False, "extraction_method": "ocr_rapidocr", "text": "x\ufffd\ufffd###", "bbox": None, "unit_type": "ocr_scan"},
        {"confidence": 0.80, "correct": True, "extraction_method": "ocr_tesseract", "text": "Table 3 reports F1 score 86.4% on the validation split.", "bbox": [36.0, 120.0, 520.0, 180.0], "unit_type": "ocr_scan"},
        {"confidence": 0.78, "correct": False, "extraction_method": "ocr_fallback", "text": "\ufffd\ufffd\ufffd\ufffd 91.2", "bbox": None, "unit_type": "ocr_scan"},
        {"confidence": 0.74, "correct": False, "extraction_method": "chart_vector_axis_est", "text": "Chart axis estimate: y ~ 72.1", "bbox": [50.0, 100.0, 400.0, 300.0], "unit_type": "chart"},
        {"confidence": 0.72, "correct": True, "extraction_method": "chart_vector_axis_est", "text": "Bar chart axis estimate: Aurora 80.0 ms across batch sizes.", "bbox": [50.0, 100.0, 400.0, 300.0], "unit_type": "chart"},
        {"confidence": 0.70, "correct": False, "extraction_method": "raw_text_fallback", "text": "a b ?", "bbox": None, "unit_type": "text"},
        {"confidence": 0.65, "correct": False, "extraction_method": "raw_text_fallback", "text": "\ufffd\ufffd\ufffd garbled stream \ufffd\ufffd", "bbox": None, "unit_type": "text"},
    ]
    calibration_samples.extend(degraded_stress_samples)
    cal_eval = DEFAULT_CONFIDENCE_CALIBRATOR.evaluate_before_after(calibration_samples, num_bins=10)
    confidence_calibration = {
        "n_samples": cal_eval["n_samples"],
        "calibration_version": cal_eval["calibration_version"],
        "raw_ece": cal_eval["raw_ece"],
        "calibrated_ece": cal_eval["calibrated_ece"],
        "ece_reduction": cal_eval["ece_reduction"],
        "raw_brier_score": cal_eval["raw_brier_score"],
        "calibrated_brier_score": cal_eval["calibrated_brier_score"],
        "brier_reduction": cal_eval["brier_reduction"],
        "overconfidence_gap_raw": cal_eval["overconfidence_gap_raw"],
        "overconfidence_gap_calibrated": cal_eval["overconfidence_gap_calibrated"],
    }

    return {
        "two_col_order_accuracy": two_col_score,
        "multilevel_table_cell_precision": multilevel_cell_precision,
        "multilevel_table_cell_recall": multilevel_cell_recall,
        "multilevel_table_cell_f1": multilevel_cell_f1,
        "multilevel_table_cell_6tuple_detail": cell_6tuple_metrics,
        "cross_page_stitch_accuracy": cross_page_acc,
        "equation_recovery_rate": eq_recovery,
        "chart_and_diagram_accuracy": chart_acc,
        "evidence_unit_schema_completeness": schema_completeness,
        "total_extracted_units": len(normalized),
        "confidence_calibration": confidence_calibration,
    }


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="ResearchDesk Document Intelligence Extraction Benchmark")
    parser.add_argument("--output", default="", help="Optional JSON path to save benchmark metrics.")
    return parser.parse_args(argv)


if __name__ == "__main__":
    args = _parse_args()
    result = run_document_intelligence_benchmark()
    rendered = json.dumps(result, indent=2)
    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)
