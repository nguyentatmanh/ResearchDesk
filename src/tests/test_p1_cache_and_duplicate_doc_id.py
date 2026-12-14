"""Tests for Phase 2 (P1a): Parser cache key parameterization and duplicate-filename doc_id/chunk_id isolation."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import fitz  # PyMuPDF

MAIN_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if MAIN_DIR not in sys.path:
    sys.path.insert(0, MAIN_DIR)

from api.citations import citation_references, pin_citation_provenance
from core.citation_audit import get_citation_audit
from core.graph import build_research_rag_graph
from core.pdf_ingest import compute_file_sha256
from core.tools import clear_pdf_cache, load_or_parse_selected_pdf


def _make_pdf(path: Path, pages: list[str]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    doc = fitz.open()
    for text in pages:
        page = doc.new_page()
        page.insert_textbox(fitz.Rect(54, 54, 540, 780), text, fontsize=11)
    doc.save(str(path))
    doc.close()
    return str(path)


def test_cache_key_respects_chunk_size_without_manual_clear(tmp_path: Path):
    clear_pdf_cache()
    # Create a single page with ~10 distinct sentences (~110 words) so chunk_size=12 produces many chunks
    # and chunk_size=220 produces 1 chunk without clearing the cache in between.
    sentences = [
        f"Experiment iteration {i} evaluated synthetic benchmark accuracy at {80 + i * 0.3:.1f}% across validation folds."
        for i in range(1, 11)
    ]
    pdf = _make_pdf(tmp_path / "chunk_test.pdf", [" ".join(sentences)])

    small_chunks = load_or_parse_selected_pdf(pdf, chunk_size_words=12)
    large_chunks = load_or_parse_selected_pdf(pdf, chunk_size_words=220)

    assert len(small_chunks) > len(large_chunks)
    assert len(large_chunks) == 1
    assert len(small_chunks) >= 3


def test_duplicate_filename_pdfs_have_distinct_doc_ids_and_chunk_ids(tmp_path: Path):
    clear_pdf_cache()
    pdf_a = _make_pdf(
        tmp_path / "exp_a" / "results.pdf",
        ["AlphaNet achieves a BLEU score of 31.2 on WMT14 English-German."],
    )
    pdf_b = _make_pdf(
        tmp_path / "exp_b" / "results.pdf",
        ["BetaNet achieves an F1 score of 94.7% on CoNLL-2003 NER."],
    )

    chunks_a = load_or_parse_selected_pdf(pdf_a)
    chunks_b = load_or_parse_selected_pdf(pdf_b)

    assert chunks_a and chunks_b
    assert chunks_a[0]["doc_id"] != chunks_b[0]["doc_id"]
    assert chunks_a[0]["chunk_id"] != chunks_b[0]["chunk_id"]
    assert chunks_a[0]["title"] == "results"
    assert chunks_b[0]["title"] == "results"
    assert chunks_a[0]["document_sha256"] != chunks_b[0]["document_sha256"]


def test_uploaded_duplicate_filename_pdfs_route_retrieval_and_citations_independently(tmp_path: Path):
    clear_pdf_cache()
    pdf_a = _make_pdf(
        tmp_path / "doc_1111aaaa_results.pdf",
        [
            "Page 1 intro for Study A.",
            "On page 2, AlphaModel achieves a latency of 14.5 ms on CPU.",
        ],
    )
    pdf_b = _make_pdf(
        tmp_path / "doc_2222bbbb_results.pdf",
        [
            "Page 1 intro for Study B.",
            "Page 2 setup for Study B.",
            "On page 3, BetaModel achieves a throughput of 880 tokens/s on GPU.",
        ],
    )

    chunks_a = load_or_parse_selected_pdf(pdf_a)
    chunks_b = load_or_parse_selected_pdf(pdf_b)
    assert chunks_a[0]["doc_id"] == "doc_1111aaaa_results"
    assert chunks_b[0]["doc_id"] == "doc_2222bbbb_results"
    assert chunks_a[0]["title"] == "results"
    assert chunks_b[0]["title"] == "results"
    assert {c["chunk_id"] for c in chunks_a}.isdisjoint({c["chunk_id"] for c in chunks_b})

    catalog = [
        {
            "id": "doc_1111aaaa",
            "name": "results.pdf",
            "path": pdf_a,
            "sha256": compute_file_sha256(pdf_a),
            "catalogued": True,
        },
        {
            "id": "doc_2222bbbb",
            "name": "results.pdf",
            "path": pdf_b,
            "sha256": compute_file_sha256(pdf_b),
            "catalogued": True,
        },
    ]

    graph = build_research_rag_graph("cpu_min", supervisor_mode="hub", auto_scout=False)
    out = graph.invoke({
        "query": "What throughput does BetaModel achieve on GPU?",
        "pdf_path": pdf_a,
        "pdf_paths": [pdf_a, pdf_b],
        "max_reflection_loops": 0,
    })
    assert "880" in (out.get("final_report") or "")
    traces = out.get("reasoning_trace") or []
    spans = out.get("evidence_spans") or []
    pin_citation_provenance(traces, out, catalog)
    refs = citation_references(traces, spans, catalog)
    assert refs, f"Expected resolved citation references, audit={get_citation_audit(traces)}"
    assert any(r["document_id"] == "doc_2222bbbb" and r["page"] == 3 for r in refs)
    assert not any(r["document_id"] == "doc_1111aaaa" for r in refs)
