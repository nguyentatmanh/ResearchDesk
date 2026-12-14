"""Regression tests for booktabs LaTeX table extraction, ligature/thousands/polarity strict_metrics,
FastAPI lifespan migration (zero on_event warnings), standalone Kaggle QLoRA launcher, and 20-Q suite."""

from __future__ import annotations

import importlib
import warnings
from pathlib import Path

import fitz
import pytest

from core.pdf_booktabs import extract_booktabs_tables_from_page
from core.pdf_ingest import clear_ingest_caches
from core.tools import clear_pdf_cache, load_or_parse_selected_pdf
from eval.extended_ablation_suite import build_20_question_suite
from eval.metrics import evaluate_single_prediction
from eval.strict_metrics import compute_strict_groundedness, extract_numbers_and_years_strict
from eval.three_layer_evaluator import extract_quantities, normalize_pdf_ligatures


def _draw_side_by_side_booktabs_pdf(pdf_path: Path) -> None:
    with fitz.open() as doc:
        p = doc.new_page(width=612, height=792)
        # Left booktabs Table 1 (3 horizontal rules, ZERO vertical lines)
        p.insert_text((60, 82), "Table 1: Open-Domain QA Exact Match", fontsize=9)
        p.draw_line((60, 92), (285, 92), width=1.0)
        p.insert_text((64, 106), "Model", fontsize=8.5)
        p.insert_text((165, 106), "NQ", fontsize=8.5)
        p.insert_text((220, 106), "TQA", fontsize=8.5)
        p.draw_line((60, 112), (285, 112), width=0.6)
        p.insert_text((64, 126), "RAG-Token", fontsize=8.5)
        p.insert_text((165, 126), "44.1", fontsize=8.5)
        p.insert_text((220, 126), "55.2", fontsize=8.5)
        p.insert_text((64, 142), "RAG-Seq.", fontsize=8.5)
        p.insert_text((165, 142), "44.5", fontsize=8.5)
        p.insert_text((220, 142), "56.8", fontsize=8.5)
        p.draw_line((60, 150), (285, 150), width=1.0)

        # Right booktabs Table 2 (side-by-side, ZERO vertical lines)
        p.insert_text((320, 82), "Table 2: Generation Metrics", fontsize=9)
        p.draw_line((320, 92), (545, 92), width=1.0)
        p.insert_text((324, 106), "Model", fontsize=8.5)
        p.insert_text((425, 106), "BLEU-1", fontsize=8.5)
        p.insert_text((485, 106), "ROUGE-L", fontsize=8.5)
        p.draw_line((320, 112), (545, 112), width=0.6)
        p.insert_text((324, 126), "BART", fontsize=8.5)
        p.insert_text((425, 126), "38.2", fontsize=8.5)
        p.insert_text((485, 126), "41.6", fontsize=8.5)
        p.insert_text((324, 142), "RAG-Seq.", fontsize=8.5)
        p.insert_text((425, 142), "40.8", fontsize=8.5)
        p.insert_text((485, 142), "44.2", fontsize=8.5)
        p.draw_line((320, 150), (545, 150), width=1.0)
        doc.save(pdf_path, no_new_id=True)


def test_booktabs_latex_extractor_separates_side_by_side_tables_without_vertical_borders(tmp_path):
    clear_pdf_cache()
    clear_ingest_caches()
    pdf_path = tmp_path / "booktabs_rag.pdf"
    _draw_side_by_side_booktabs_pdf(pdf_path)

    with fitz.open(pdf_path) as doc:
        entries = extract_booktabs_tables_from_page(doc[0])
    assert len(entries) == 2
    t1_flat = " ".join(" ".join(r) for r in entries[0][1])
    t2_flat = " ".join(" ".join(r) for r in entries[1][1])
    assert "RAG-Seq." in t1_flat and "44.5" in t1_flat and "56.8" in t1_flat
    assert "BART" in t2_flat and "38.2" in t2_flat and "44.2" in t2_flat

    chunks = load_or_parse_selected_pdf(str(pdf_path))
    table_chunks = [c for c in chunks if c.get("unit_type") == "table"]
    assert len(table_chunks) >= 2
    assert any("RAG-Seq." in c["text"] and "44.5" in c["text"] for c in table_chunks)


def test_strict_groundedness_handles_ligatures_thousands_and_multipage_negations():
    assert normalize_pdf_ligatures("GPT-3 175B \ufb01ne-tuned with e\ufb00ective \ufb02ow") == "GPT-3 175B fine-tuned with effective flow"
    assert any(v == pytest.approx(10000.0) for v, _, _ in extract_quantities("reduces parameters by 10,000 times"))
    assert "10000" in extract_numbers_and_years_strict("reduces parameters by 10,000 times")

    # Multi-page context where another page contains unrelated negation ("does not", "cannot")
    multi_page_evidence = [
        {
            "id": "u1",
            "doc_id": "lora",
            "page_no": 1,
            "text": "Compared to GPT-3 175B \ufb01ne-tuned with Adam, LoRA can reduce the number of trainable parameters by 10,000 times and the GPU memory requirement by 3 times.",
        },
        {
            "id": "u2",
            "doc_id": "lora",
            "page_no": 2,
            "text": "Unlike adapter layers, this design does not introduce any additional inference latency and cannot degrade throughput.",
        },
    ]
    ans_en = "Compared to GPT-3 175B fine-tuned with Adam, LoRA reduces trainable parameters by 10,000 times and GPU memory by 3 times [1]."
    ans_vi = "So với GPT-3 175B tinh chỉnh bằng Adam, LoRA giảm 10.000 lần số tham số huấn luyện và 3 lần bộ nhớ GPU [1]."
    assert compute_strict_groundedness(ans_en, multi_page_evidence) == 1.0
    assert compute_strict_groundedness(ans_vi, multi_page_evidence) == 1.0

    # True polarity inversion on the supporting sentence must STILL score 0.0
    assert compute_strict_groundedness("Treatment works.", [{"text": "It is false that treatment works."}]) == 0.0
    # True numeric error must STILL score 0.0 (15 != 1.5, 1000 != 10000)
    assert compute_strict_groundedness("LoRA reduces trainable parameters by 1,000 times [1].", multi_page_evidence) == 0.0

    # evaluate_single_prediction gold_numbers accepts 10,000 <-> 10000 and ligature matching
    pred = evaluate_single_prediction(
        {"id": "q_lora", "category": "single_hop", "gold_numbers": ["10,000", "3"], "is_unanswerable": False},
        {"answer": ans_en, "source_units": multi_page_evidence},
        0.5,
    )
    assert pred["numeric_exactness"] == 1.0


def test_fastapi_apps_use_lifespan_without_on_event_deprecation_warnings(monkeypatch):
    from fastapi.testclient import TestClient

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", DeprecationWarning)
        app_mod = importlib.import_module("api.app")
        worker_mod = importlib.import_module("kaggle.kaggle_finetune_server")
        gw_mod = importlib.import_module("kaggle.kaggle_supervisor_gateway")
        assert app_mod.app.router.lifespan_context is not None
        assert worker_mod.app.router.lifespan_context is not None
        assert gw_mod.app.router.lifespan_context is not None
        assert "/api/sessions" in app_mod.app.openapi()["paths"]
        monkeypatch.setattr(app_mod.auth, "check_api_access", lambda _req: None)
        with TestClient(app_mod.app) as client:
            resp = client.get("/api/sessions")
            assert resp.status_code == 200 and "sessions" in resp.json()

    on_event_warns = [w for w in caught if "on_event is deprecated" in str(w.message)]
    assert on_event_warns == []


def test_standalone_kaggle_qlora_launcher_dataset_and_20q_suite(tmp_path):
    launcher = importlib.import_module("kaggle.train_qwen3_agent3_kaggle")
    ds_dir = tmp_path / "standalone_ds"
    manifest = launcher.build_standalone_qwen3_dataset(ds_dir, seed=42)
    assert manifest["contract_pass_rate"] == 1.0
    assert manifest["counts"]["generator_sft"] >= 19
    assert manifest["counts"]["generator_dpo"] >= 30
    assert manifest["counts"]["critic_sft"] >= 30

    questions = build_20_question_suite(tmp_path / "bench20")
    assert len(questions) == 20
    assert sum(1 for q in questions if q["is_unanswerable"]) == 4
    assert sum(1 for q in questions if q["language"] == "vi") == 7
    assert sum(1 for q in questions if q["language"] == "en") == 13
