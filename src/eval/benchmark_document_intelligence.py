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

import json
import sys
import tempfile
from pathlib import Path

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

        # 2. Multi-Level Table Cell Recall / F1 (3-level colspan=3 + booktabs cmidrule)
        p_ml = make_multilevel_header_table_pdf_fixture(base / "multilevel.pdf")
        c_ml = load_or_parse_selected_pdf(str(p_ml))
        all_units.extend(c_ml)
        t_ml = [c for c in c_ml if c.get("unit_type") == "table"]
        expected_cells = {
            ("Aurora-7B", "81.2"), ("Aurora-7B", "80.4"), ("Aurora-7B", "86.7"),
            ("Borealis-8B", "83.6"), ("Borealis-8B", "82.9"), ("Borealis-8B", "89.2"),
            ("Sparse-BM25", "71.4"), ("Sparse-BM25", "68.5"),
            ("Hybrid-RRF", "84.9"), ("Hybrid-RRF", "83.1"),
        }
        found_cells = {
            (cell["row_header"], cell["value"])
            for tc in t_ml
            for cell in (tc.get("table_metadata") or {}).get("cells", [])
        }
        cell_hits = len(expected_cells & found_cells)
        multilevel_cell_recall = round(cell_hits / float(len(expected_cells)), 4)

        # 3. Cross-Page 3-Page Stitching Accuracy
        p_cp = make_crosspage_multilevel_table_pdf_fixture(base / "crosspage.pdf")
        c_cp = load_or_parse_selected_pdf(str(p_cp))
        all_units.extend(c_cp)
        t_cp = [c for c in c_cp if c.get("unit_type") == "table"]
        lids = {c["table_metadata"]["logical_table_id"] for c in t_cp}
        rows_cp = [r[0] for c in t_cp for r in c["table_metadata"]["raw_data_rows"]]
        stitch_ok = (
            len(lids) == 1
            and all(c["table_metadata"]["spanned_pages"] == [1, 2, 3] for c in t_cp)
            and len(rows_cp) == 30
        )
        cross_page_acc = 1.0 if stitch_ok else round(len(rows_cp) / 30.0, 4)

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
        "multilevel_table_cell_recall": multilevel_cell_recall,
        "cross_page_stitch_accuracy": cross_page_acc,
        "equation_recovery_rate": eq_recovery,
        "chart_and_diagram_accuracy": chart_acc,
        "evidence_unit_schema_completeness": schema_completeness,
        "total_extracted_units": len(normalized),
        "confidence_calibration": confidence_calibration,
    }


if __name__ == "__main__":
    print(json.dumps(run_document_intelligence_benchmark(), indent=2))
