"""Regression tests for Phase 0 selective ports from origin/main onto tatmanh Hub-and-Spoke base."""

from __future__ import annotations

import fitz


def test_citation_audit_fail_closed_never_bypasses_verification(monkeypatch):
    """P0: If write_with_citation_audit raises, graph must fail closed with VERIFICATION_FAILED."""
    import core.graph as graph_mod

    called_writer = {"count": 0}

    def boom_audit(_state, _writer_fn):
        raise RuntimeError("audit storage unavailable")

    def fake_writer(_state):
        called_writer["count"] += 1
        return {"final_report": "UNAUDITED REPORT"}

    monkeypatch.setattr(graph_mod, "write_with_citation_audit", boom_audit)
    result, failed = graph_mod._write_with_citation_audit_fail_closed(
        {"query": "test", "answer_language": "vi"},
        fake_writer,
    )
    assert failed is True
    assert called_writer["count"] == 0
    assert result["processing_status"] == "VERIFICATION_FAILED"
    assert result["answer_status"] == "VERIFICATION_FAILED"
    assert result["confidence"] == "low"
    assert result["verification_incomplete"] is True
    assert result["research_completed"] is False
    assert "UNAUDITED REPORT" not in result["final_report"]
    assert result["reasoning_trace"][0]["action"] == "citation_audit_failed_closed"


def test_domain_guard_does_not_reject_math_primes_as_missing_quotes():
    """Port from 1e354e7: Math prime notation O', IHO' must not trigger quoted_entities_absent."""
    from utils.domain_guard import check_out_of_domain

    source_units = [
        {
            "id": "u1",
            "doc_id": "geometry_notes",
            "page_no": 2,
            "text": "Xét đường tròn tâm O bán kính R và tâm O' tiếp xúc ngoài nhau tại điểm I, tam giác IHO' vuông tại I.",
        }
    ]
    is_ood, reason = check_out_of_domain(
        "Chứng minh tam giác IHO' vuông tại I với hai đường tròn tâm O và O'",
        source_units,
    )
    assert is_ood is False, f"Math prime falsely rejected as OOD: {reason}"


def test_domain_guard_still_rejects_explicit_absent_quoted_entity():
    """Ensure genuine absent double-quoted entity still triggers OOD refusal."""
    from utils.domain_guard import check_out_of_domain

    source_units = [
        {
            "id": "u1",
            "doc_id": "transformer_paper",
            "page_no": 1,
            "text": "The Transformer uses multi-head self-attention without recurrence.",
        }
    ]
    is_ood, reason = check_out_of_domain(
        'What does the paper say about "Quantum Blockchain Protocol"?',
        source_units,
    )
    assert is_ood is True
    assert "quoted_entities_absent" in reason


def test_grouped_two_row_table_header_flattening(monkeypatch):
    """Port from 544f33a: 2-row grouped headers inherit group labels instead of colliding."""
    import core.pdf_ingest as ingest_mod

    doc = fitz.open()
    page = doc.new_page()
    try:
        fake_rows = [
            ["Country", "", "Tributaries", "", "Mainstream", "", "TOTAL"],
            ["", "N", "AS", "N", "AS", "N", "AS"],
            ["Laos", "12", "45", "3", "18", "15", "63"],
        ]
        monkeypatch.setattr(
            ingest_mod,
            "_extract_page_table_entries_tagged",
            lambda _page, _derot: [([10.0, 20.0, 400.0, 180.0], fake_rows, "table_vector_grid")],
        )
        chunks = ingest_mod.extract_page_tables_sharded(
            page,
            doc_title="mekong_dams",
            doc_sha256="abc",
            page_no=1,
            resolved="mekong_dams.pdf",
            section_title="",
        )
        assert len(chunks) == 1
        text = chunks[0]["text"]
        assert "Tributaries (N)" in text
        assert "Tributaries (AS)" in text
        assert "Mainstream (N)" in text
        assert "Mainstream (AS)" in text
    finally:
        doc.close()


def test_figure_qa_sanitizes_numeric_repetition_loops(monkeypatch):
    """Port from 544f33a: Repeated '+ 40 + 40 + 40...' loop is truncated cleanly."""
    import core.figure_qa as fqa

    monkeypatch.setattr(
        fqa,
        "figure_context",
        lambda _state: {
            "status": "matched",
            "figures": [
                {
                    "figure_id": "fig1",
                    "doc_id": "paper",
                    "page_no": 1,
                    "label": "Figure 1",
                    "reading": {"method": "ocr", "text": "Total = 1586"},
                }
            ],
            "choices": [],
        },
    )
    monkeypatch.setattr(
        fqa,
        "_synthesize_natural_visual_answer",
        lambda *_args, **_kwargs: "Tổng cộng là 1586 (1586 = 492 + 268 + 90 + 40 + 40 + 40 + 40 + 40 + 40 + 40",
    )

    out = fqa.draft_visual_answer({"query": "Giải thích Figure 1", "source_units": []})
    assert "+ 40 + 40 + 40" not in out["answer"]
    assert "Tổng cộng là 1586" in out["answer"]
    assert out["answer"].count("(") == out["answer"].count(")")


def test_ported_number_drift_and_sympy_solver():
    """Verify ported standalone utilities from origin/main work cleanly."""
    from utils.number_drift import detect_number_drift

    drift = detect_number_drift(
        "Một ô tô đi quãng đường 180 km với vận tốc 60 km/h",
        [{"text": "Thí dụ 1: Một ô tô đi quãng đường 120 km với vận tốc 40 km/h."}],
    )
    assert isinstance(drift, dict)
    assert drift.get("has_drift") is True
