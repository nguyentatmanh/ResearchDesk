# -*- coding: utf-8 -*-
"""
Comprehensive Document Intelligence Verification Suite on Hard PDF Fixtures:
  1. Canonical `EvidenceUnit` (`extraction_method`, `confidence`) schema, `EvidenceStore` lineage,
     and API citation provenance propagation.
  2. 2-Column Band-Aware Academic Layout (mid-page spanning banner, rotation, wrapped-hyphen rejoin
     preserving `Hybrid-X`/`MMLU-Pro`/`BGE-M3`, footer stripping).
  3. Scanned & Hybrid-Scanned PDFs (watermark header + scan body, rotated scan, calibrated OCR
     confidence distinguishing clean vs garbled OCR, RapidOCR fallback with real line scores).
  4. Multi-Level Header Tables (3-level `colspan=3` bordered table, booktabs `\\cmidrule` table)
     and 3-Page Cross-Page Continuation Table (headerless + repeated multi-level header).
  5. Column-Aware 2D Equations (no cross-column bleed between left & right equations at same Y)
     and scanned-page math extraction.
  6. Vector Bar Charts (`printed_label` vs `axis_geometry`), Multi-Series Line Charts with Legend,
     Branching Flowcharts, chart retrieval boost, and 6-mode Reader parity (`cpu_min`, `cpu_max`,
     `gemini`, `gpu_finetune`, `gpu_max`, `hybrid`).
"""

from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import patch

_TESTS_DIR = str(Path(__file__).resolve().parent)
if _TESTS_DIR not in sys.path:
    sys.path.insert(0, _TESTS_DIR)

import fitz
import pytest

from agents.agent1_retrieval.tools.semantic_pipeline import boost_entities_tables_and_equations
from agents.agent2_reader.tools.pdf_parser import parse_pdf_document
from agents.agent2_reader.tools.reader_pipeline import build_source_units_from_docs
from core.evidence_store import EvidenceStore
from core.pdf_booktabs import extract_booktabs_tables_from_page
from core.pdf_charts import extract_page_charts_structured
from core.pdf_ingest import (
    MAX_TABLE_SHARD_TOKENS,
    calibrate_ocr_confidence,
    clear_ingest_caches,
    get_ingest_manifest,
    run_bilingual_ocr_on_png,
)
from core.state import EvidenceUnit, SourceUnit, normalize_evidence_unit
from core.tools import clear_pdf_cache, load_or_parse_selected_pdf
from fixtures.hard_pdf_fixtures import (
    make_crosspage_multilevel_table_pdf_fixture,
    make_multilevel_header_table_pdf_fixture,
    make_scanned_pdf_fixture,
    make_two_column_academic_pdf_fixture,
    make_two_column_equations_pdf_fixture,
    make_vector_charts_and_diagram_pdf_fixture,
)
from modes.cpu_max.reader import CPUMaxReaderAgent
from modes.cpu_min.reader import CPUMinReaderAgent
from modes.gemini.reader import GeminiReaderAgent
from modes.gpu_finetune.reader import GPUFinetuneReaderAgent
from modes.gpu_max.reader import GPUMaxReaderAgent
from modes.hybrid.reader import HybridReaderAgent


def _clear_all():
    clear_pdf_cache()
    clear_ingest_caches()


def test_evidence_unit_schema_normalization_and_lineage():
    assert EvidenceUnit is SourceUnit

    eu = EvidenceUnit(
        id="u_chart_1",
        text="Figure 1: Hybrid-X p99 latency is 14.6 ms.",
        doc_id="paper_a",
        page_no=2,
        bbox=[48.0, 60.0, 420.0, 290.0],
        unit_type="chart",
        extraction_method="chart_vector_printed",
        confidence=0.90,
    )
    d = eu.to_dict()
    assert d["extraction_method"] == "chart_vector_printed"
    assert d["confidence"] == pytest.approx(0.90)
    assert d["provenance"][0]["extraction_method"] == "chart_vector_printed"
    assert d["provenance"][0]["confidence"] == pytest.approx(0.90)

    # Legacy dict without explicit extraction_method/confidence gets clean inferred defaults
    norm_ocr = normalize_evidence_unit({
        "id": "u_ocr",
        "text": "Scanned text value 42.5%",
        "doc_id": "scan_doc",
        "page_no": 1,
        "unit_type": "ocr_scan",
        "ocr_engine": "tesseract:vie+eng",
        "ocr_confidence": 0.71,
    })
    assert norm_ocr["extraction_method"] == "ocr_tesseract"
    assert norm_ocr["confidence"] == pytest.approx(0.71)

    # Out-of-range confidence is clamped strictly to [0.0, 1.0]
    clamped = EvidenceUnit(id="u_c", text="x", confidence=1.8).to_dict()
    assert clamped["confidence"] == 1.0

    # EvidenceStore preserves extraction_method, confidence, lineage & extraction_quality
    store = EvidenceStore()
    store.add_source_units([d, norm_ocr])
    store.add_evidence_spans(
        [{"id": "sp1", "source_unit_id": "u_chart_1", "doc_id": "paper_a", "page_no": 2, "quote": "Hybrid-X p99 latency is 14.6 ms."}],
        [d, norm_ocr],
    )
    store.record_verification(
        [{"id": "c1", "text": "Hybrid-X p99 latency is 14.6 ms.", "evidence_ids": ["sp1"]}],
        [],
        [],
    )
    lineage = store.trace_claim_lineage("c1")
    assert lineage is not None and lineage["lineage_complete"] is True
    assert lineage["evidence_chain"][0]["extraction_method"] == "chart_vector_printed"
    assert lineage["evidence_chain"][0]["confidence"] == pytest.approx(0.90)
    eq = store.to_dict()["extraction_quality"]
    assert eq["total_units"] == 2
    assert eq["low_confidence_count"] == 1
    assert "u_ocr" in eq["low_confidence_unit_ids"]


def test_two_column_band_aware_reading_order_dehyphenation_and_rotation(tmp_path: Path):
    _clear_all()
    pdf_path = make_two_column_academic_pdf_fixture(tmp_path / "two_col_academic.pdf")
    chunks = load_or_parse_selected_pdf(str(pdf_path))
    text_chunks = [c for c in chunks if c.get("unit_type") == "text"]
    assert text_chunks
    assert all(c.get("extraction_method") == "native_text_2col" for c in text_chunks)
    assert all(0.9 <= float(c.get("confidence", 0)) <= 1.0 for c in text_chunks)

    full_text = " ".join(c["text"] for c in text_chunks)
    # Band-aware reading order: Header -> Left B1 -> Right B1 -> Mid Span -> Left B2 -> Right B2
    markers = [
        "HEADER_TITLE",
        "LEFT_B1_PARA1",
        "LEFT_B1_PARA2",
        "RIGHT_B1_PARA1",
        "RIGHT_B1_PARA2",
        "MID_SPAN_BANNER",
        "LEFT_B2_PARA1",
        "LEFT_B2_PARA2",
        "RIGHT_B2_PARA1",
        "RIGHT_B2_PARA2",
    ]
    positions = [full_text.find(m) for m in markers]
    assert all(pos >= 0 for pos in positions), f"Missing markers: {list(zip(markers, positions))}"
    assert positions == sorted(positions), f"Reading order scrambled: {list(zip(markers, positions))}"

    # Wrapped hyphen rejoined ('evalua-\ntion' -> 'evaluation') while compound identifiers preserved!
    assert "evaluation" in full_text
    assert "evalua- tion" not in full_text
    assert "Hybrid-X" in full_text
    assert "MMLU-Pro" in full_text
    assert "BGE-M3" in full_text

    # Also verify pdf_parser.parse_pdf_document preserves band-aware order & extraction_method
    _, parsed_units = parse_pdf_document(str(pdf_path))
    parsed_blob = " ".join(u.text for u in parsed_units)
    p_positions = [parsed_blob.find(m) for m in markers]
    assert p_positions == sorted(p_positions)
    assert all(u.extraction_method == "native_text_2col" for u in parsed_units)

    # Verify rotated 90-degree 2-column PDF still orders bands upright
    _clear_all()
    rot_pdf = make_two_column_academic_pdf_fixture(tmp_path / "two_col_rot90.pdf", rotation=90)
    rot_chunks = load_or_parse_selected_pdf(str(rot_pdf))
    rot_text = " ".join(c["text"] for c in rot_chunks if c.get("unit_type") == "text")
    rot_positions = [rot_text.find(m) for m in markers]
    assert all(pos >= 0 for pos in rot_positions)
    assert rot_positions == sorted(rot_positions)


def test_calibrated_ocr_hybrid_scan_and_rapidocr_fallback(tmp_path: Path):
    _clear_all()
    # 1. Calibrated OCR confidence distinguishes clean text vs garbled noise vs real RapidOCR line scores
    clean_conf = calibrate_ocr_confidence(
        "Table 4: Hybrid-X achieved 14.6 ms p99 latency under production load.",
        engine="tesseract:vie+eng",
    )
    garbled_conf = calibrate_ocr_confidence(
        "@@@ ### %%% ^^^ *** ~~~ |||",
        engine="tesseract:vie+eng",
    )
    rapid_low_conf = calibrate_ocr_confidence(
        "Aurora-7B accuracy 68.4%",
        engine="rapidocr",
        raw_scores=[0.52, 0.58],
    )
    assert clean_conf > 0.80
    assert garbled_conf < 0.45
    assert rapid_low_conf < clean_conf
    assert 0.55 <= rapid_low_conf <= 0.78

    # 2. RapidOCR fallback works when tesseract & Windows WinRT are unavailable
    png_sample = None
    scan_pdf = make_scanned_pdf_fixture(
        tmp_path / "hybrid_scan.pdf",
        ["Aurora-7B MMLU-Pro accuracy: 68.4%", "E = m * c^2 (1)"],
        hybrid_watermark_header="Journal of AI 2025 - Page 4",
    )
    with fitz.open(str(scan_pdf)) as doc:
        png_sample = doc[0].get_pixmap(dpi=150, alpha=False).tobytes("png")

    fake_rapid = {
        "engine": "rapidocr",
        "text": "Aurora-7B MMLU-Pro accuracy: 68.4%\nE = m * c^2 (1)",
        "lines": [
            {"text": "Aurora-7B MMLU-Pro accuracy: 68.4%", "bbox": [20.0, 40.0, 420.0, 75.0], "confidence": 0.91},
            {"text": "E = m * c^2 (1)", "bbox": [20.0, 90.0, 260.0, 120.0], "confidence": 0.84},
        ],
        "line_confidences": [0.91, 0.84],
        "width": 560,
        "height": 340,
    }
    with patch("core.pdf_ingest.shutil.which", return_value=None), patch(
        "core.pdf_ingest.subprocess.run", side_effect=OSError("WinRT unavailable in test")
    ), patch("core.figure_reader._recognize_rapidocr_detailed", return_value=fake_rapid):
        ocr_out = run_bilingual_ocr_on_png(png_sample)
        assert ocr_out["engine"] == "rapidocr"
        assert ocr_out["line_confidences"] == [0.91, 0.84]

        # 3. Hybrid scan (digital watermark header ~27 chars + >=55% raster image) MUST trigger Tier-1 OCR + scanned equation!
        _clear_all()
        chunks = load_or_parse_selected_pdf(str(scan_pdf))
        ocr_chunks = [c for c in chunks if c.get("unit_type") == "ocr_scan"]
        eq_chunks = [c for c in chunks if c.get("unit_type") == "equation"]
        assert len(ocr_chunks) == 1
        assert ocr_chunks[0]["extraction_method"] == "ocr_rapidocr"
        assert "68.4%" in ocr_chunks[0]["text"]
        assert 0.70 <= float(ocr_chunks[0]["confidence"]) <= 0.95
        assert len(eq_chunks) >= 1
        assert eq_chunks[0]["extraction_method"] == "equation_ocr_regex"
        assert float(eq_chunks[0]["confidence"]) <= float(ocr_chunks[0]["confidence"])


def test_multilevel_headers_colspan3_booktabs_cmidrule_and_crosspage_stitching(tmp_path: Path):
    _clear_all()
    ml_pdf = make_multilevel_header_table_pdf_fixture(tmp_path / "multilevel_tables.pdf")

    # 1. Booktabs \cmidrule multi-level table on Page 2
    with fitz.open(str(ml_pdf)) as doc:
        bt_entries = extract_booktabs_tables_from_page(doc[1])
    assert len(bt_entries) == 1
    bt_rows = bt_entries[0][1]
    assert len(bt_rows) >= 4
    # ScienceQA must span all 3 columns under its cmidrule (cols 1, 2, 3), DocVQA spans cols 4, 5!
    assert bt_rows[0][1] == "ScienceQA" and bt_rows[0][2] == "ScienceQA" and bt_rows[0][3] == "ScienceQA"
    assert bt_rows[0][4] == "DocVQA" and bt_rows[0][5] == "DocVQA"

    # 2. Full ingest of Page 1 (3-level colspan=3) & Page 2 (booktabs cmidrule)
    chunks = load_or_parse_selected_pdf(str(ml_pdf))
    t_p1 = [c for c in chunks if c.get("unit_type") == "table" and c.get("page_no") == 1]
    t_p2 = [c for c in chunks if c.get("unit_type") == "table" and c.get("page_no") == 2]
    assert len(t_p1) == 1
    assert len(t_p2) == 1

    # Verify Page 1 3-level header with colspan=3 NEVER misassigns col 3 to Dataset B!
    hdrs_p1 = t_p1[0]["table_metadata"]["headers"]
    assert len(hdrs_p1) == 6
    assert "Dataset A" in hdrs_p1[1] and "Val" in hdrs_p1[1] and "Acc" in hdrs_p1[1]
    assert "Dataset A" in hdrs_p1[2] and "Val" in hdrs_p1[2] and "F1" in hdrs_p1[2]
    assert "Dataset A" in hdrs_p1[3] and "Test" in hdrs_p1[3] and "Dataset B" not in hdrs_p1[3]
    assert "Dataset B" in hdrs_p1[4] and "Val" in hdrs_p1[4]
    assert "Dataset B" in hdrs_p1[5] and "Test" in hdrs_p1[5]
    assert t_p1[0]["extraction_method"] == "table_vector_grid"
    assert len(t_p1[0]["table_metadata"]["header_levels"]) == 3

    # Verify Page 2 booktabs table tagged as `table_booktabs` with intact multi-level headers
    assert t_p2[0]["extraction_method"] == "table_booktabs"
    hdrs_p2 = t_p2[0]["table_metadata"]["headers"]
    assert "ScienceQA" in hdrs_p2[1] and "ScienceQA" in hdrs_p2[3]
    assert "DocVQA" in hdrs_p2[4] and "DocVQA" in hdrs_p2[5]
    assert any(cell["row_header"] == "Hybrid-RRF" and cell["value"] == "84.9" for cell in t_p2[0]["table_metadata"]["cells"])

    # 3. 3-Page Cross-Page Continuation Table (Page 1 multi-level + Page 2 headerless + Page 3 repeated header)
    _clear_all()
    cp_pdf = make_crosspage_multilevel_table_pdf_fixture(tmp_path / "crosspage_3p.pdf")
    cp_chunks = load_or_parse_selected_pdf(str(cp_pdf))
    cp_tables = [c for c in cp_chunks if c.get("unit_type") == "table"]
    assert len(cp_tables) >= 3
    logical_ids = {c["table_metadata"]["logical_table_id"] for c in cp_tables}
    assert len(logical_ids) == 1, f"Expected 1 stitched logical table, got {logical_ids}"
    assert all(c["table_metadata"]["is_cross_page"] is True for c in cp_tables)
    assert all(c["table_metadata"]["spanned_pages"] == [1, 2, 3] for c in cp_tables)
    assert all(c["table_metadata"]["estimated_tokens"] <= MAX_TABLE_SHARD_TOKENS + 60 for c in cp_tables)
    # All 30 model rows (M01..M30) preserved with ZERO duplicated header rows!
    all_row_hdrs = [r[0] for c in cp_tables for r in c["table_metadata"]["raw_data_rows"]]
    assert len(all_row_hdrs) == 30
    assert "Model-01" in all_row_hdrs and "Model-15" in all_row_hdrs and "Model-30" in all_row_hdrs
    assert "Model" not in all_row_hdrs and "Validation" not in all_row_hdrs


def test_two_column_equations_do_not_bleed_across_columns(tmp_path: Path):
    _clear_all()
    eq_pdf = make_two_column_equations_pdf_fixture(tmp_path / "two_col_eq.pdf")
    chunks = load_or_parse_selected_pdf(str(eq_pdf))
    eq_chunks = [c for c in chunks if c.get("unit_type") == "equation"]
    assert len(eq_chunks) >= 2

    eq1 = next((c for c in eq_chunks if c.get("equation_number") == "(1)" or "(1)" in c.get("text", "")), None)
    eq2 = next((c for c in eq_chunks if c.get("equation_number") == "(2)" or "(2)" in c.get("text", "")), None)
    assert eq1 is not None and eq2 is not None

    # Left equation (1) must stay clean without absorbing right-column equation (2)
    assert "a/b" in eq1["text"] or "\\frac{a}{b}" in eq1.get("latex", "")
    assert "L_total" not in eq1["equation"]
    assert "b != 0" in " ".join(eq1.get("domain_constraints") or []) or "b != 0" in eq1["text"]
    assert eq1["extraction_method"] == "equation_2d_vector"
    assert float(eq1["confidence"]) >= 0.90

    # Right equation (2) must stay clean without absorbing left-column fraction
    assert "L_total" in eq2["equation"] and "alpha" in eq2["equation"]
    assert "\\frac{a}{b}" not in eq2.get("latex", "")
    assert eq2["extraction_method"] == "equation_2d_vector"


def test_vector_charts_printed_vs_axis_est_line_chart_and_diagram(tmp_path: Path):
    _clear_all()
    ch_pdf = make_vector_charts_and_diagram_pdf_fixture(tmp_path / "charts_and_diag.pdf")
    chunks = load_or_parse_selected_pdf(str(ch_pdf))

    charts = [c for c in chunks if c.get("unit_type") == "chart"]
    diagrams = [c for c in chunks if c.get("unit_type") == "diagram"]
    assert len(charts) == 3, f"Expected 3 structured charts, got {[(c['page_no'], c['id']) for c in charts]}"
    assert len(diagrams) == 1

    # Page 1: Bar chart with printed labels (high confidence)
    c1 = next(c for c in charts if c["page_no"] == 1)
    assert c1["extraction_method"] == "chart_vector_printed"
    assert c1["confidence"] >= 0.88
    assert c1["chart_metadata"]["chart_type"] == "bar"
    assert c1["chart_metadata"]["value_source"] == "printed_label"
    assert c1["chart_metadata"]["y_unit"] == "ms"
    assert "Hybrid-X" in c1["text"] and "14.6" in c1["text"] and "24.2" in c1["text"]

    # Page 2: Bar chart without printed labels (calibrated lower confidence, axis_geometry)
    c2 = next(c for c in charts if c["page_no"] == 2)
    assert c2["extraction_method"] == "chart_vector_axis_est"
    assert c2["confidence"] < c1["confidence"]
    assert c2["chart_metadata"]["value_source"] == "axis_geometry"
    pts_p2 = {pt["x"]: pt["y"] for pt in c2["chart_metadata"]["series"][0]["points"]}
    assert pts_p2["Engine-A"] == pytest.approx(40.0, abs=2.5)
    assert pts_p2["Engine-B"] == pytest.approx(80.0, abs=2.5)
    assert pts_p2["Engine-C"] == pytest.approx(60.0, abs=2.5)
    assert "(axis-estimated)" in c2["text"]

    # Page 3: Multi-series line chart with legend + branching flowchart
    c3 = next(c for c in charts if c["page_no"] == 3)
    assert c3["chart_metadata"]["chart_type"] == "line"
    series_names = {s["name"] for s in c3["chart_metadata"]["series"]}
    assert "Aurora" in series_names and "Baseline" in series_names
    assert "94" in c3["text"] and "71" in c3["text"]

    diag = diagrams[0]
    assert diag["extraction_method"] == "diagram_vector_graph"
    assert diag["confidence"] >= 0.88
    edge_pairs = {(e["source_label"], e["target_label"], e["condition"]) for e in diag["diagram_metadata"]["edges"]}
    assert ("Checker", "Writer", "Pass") in edge_pairs
    assert ("Checker", "Retrieval", "Fail") in edge_pairs

    # Verify ingest manifest tracks charts_count & extraction_methods
    manifest = get_ingest_manifest(str(ch_pdf))
    assert manifest is not None
    assert manifest["charts_count"] == 3
    assert manifest["diagrams_count"] == 1
    assert "chart_vector_printed" in manifest["extraction_methods"]

    # Verify retrieval boost prioritizes `unit_type="chart"` for Figure 1 chart queries!
    dummy_prose = {"id": "p_txt", "text": "We discuss latency across engines qualitatively.", "unit_type": "text"}
    boosted = boost_entities_tables_and_equations("What does Figure 1 chart show for Hybrid-X?", [dummy_prose, c1], ["Hybrid-X"], top_k=2)
    assert boosted[0]["id"] == c1["id"]


def test_all_6_mode_readers_emit_uniform_evidence_units_and_extraction_quality(tmp_path: Path):
    _clear_all()
    ch_pdf = make_vector_charts_and_diagram_pdf_fixture(tmp_path / "parity_6modes.pdf")
    chunks = load_or_parse_selected_pdf(str(ch_pdf))

    state = {
        "query": "What is the Hybrid-X p99 latency in Figure 1?",
        "pdf_path": str(ch_pdf),
        "pdf_paths": [str(ch_pdf)],
        "retrieved_docs": chunks[:8],
        "required_entities": ["Hybrid-X"],
    }

    readers = [
        ("cpu_min", CPUMinReaderAgent()),
        ("cpu_max", CPUMaxReaderAgent()),
        ("gemini", GeminiReaderAgent()),
        ("gpu_finetune", GPUFinetuneReaderAgent()),
        ("gpu_max", GPUMaxReaderAgent()),
        ("hybrid", HybridReaderAgent()),
    ]
    with patch("modes.hybrid.reader.probe_all_capabilities", return_value={"gpu_finetune": {"online": False}, "gemini": {"online": False}}):
        for mode_name, reader in readers:
            out = reader.run(state)
            units = out.get("source_units") or []
            assert units, f"Mode {mode_name} returned no source_units"
            for u in units:
                assert isinstance(u.get("extraction_method"), str) and u["extraction_method"], f"{mode_name}: missing extraction_method on {u.get('id')}"
                assert isinstance(u.get("confidence"), float) and 0.0 <= u["confidence"] <= 1.0, f"{mode_name}: bad confidence on {u.get('id')}"
            eq = (out.get("document_schema") or {}).get("extraction_quality")
            assert isinstance(eq, dict), f"{mode_name}: missing document_schema.extraction_quality"
            assert eq["total_units"] == len(units)
            assert eq["avg_confidence"] > 0.0
            assert "by_extraction_method" in eq and eq["by_extraction_method"]
