"""
Regression tests covering the 5 real-world failure modes diagnosed across:
  1. Compound mixed-polarity Vietnamese sentences (false positive `polarity_mismatch`).
  2. Binary-verdict (`Có/Không` / `Yes/No`) tables in both multiline `SourceUnit` and flattened `EvidenceSpan`.
  3. Non-negation Vietnamese modifier `"dữ liệu chưa từng thấy"` (`unseen data`).
  4. `_split_evidence_segments()` shredding wrapped prose below a table (`bằng\n100%\ncho...`) & multi-row grouped tables.
  5. Cross-lingual VI->EN paraphrase containment in deterministic `_local_check()`.
  6. Explicit page-number retrieval (`trang 12`, `page 12`) with printed-page offset detection.
  7. OCR cache capacity (`> 32` pages), garbled-OCR detection, and Vision scanned-page transcription with cover-offset resolution.
"""

from __future__ import annotations

import fitz
import pytest

from agents.agent1_retrieval.tools.bm25 import SimpleBM25
from agents.agent1_retrieval.tools.fts5_search import SQLiteFTS5Searcher
from agents.agent1_retrieval.tools.hybrid_pipeline import (
    HybridRetrievalConfig,
    run_unified_hybrid_retrieval,
)
from agents.agent1_retrieval.tools.semantic_pipeline import (
    extract_explicit_page_targets,
    extract_searchable_figure_chunks,
    find_explicit_page_chunks,
)
from core.claim_semantics import check_sentence_entailment_guards, has_clause_negation
from core.figure_qa import add_vision_scanned_page_evidence
from core.pdf_ingest import _MAX_OCR_CACHE, is_garbled_ocr_text
from core.verifier import _local_check, check_entity_value_binding


# ---------------------------------------------------------------------------
# 1. Compound mixed-polarity sentences & binary-verdict tables
# ---------------------------------------------------------------------------

def test_compound_mixed_polarity_sentence_allows_true_and_catches_inverted():
    src = (
        "Kết quả kiểm định nhằm phát hiện sai sót của mô hình nghiên cứu trình bày trong Bảng 4 "
        "cho thấy các hệ số VIF cao nhất là 4,20 (trung bình 2,17), vậy có thể chấp nhận mô hình "
        "không có hiện tượng Đa cộng tuyến, tuy nhiên có hiện tượng phương sai sai số thay đổi, "
        "không có hiện tượng tự tương quan."
    )
    # True claims across all 3 clauses must PASS
    for true_claim in (
        "Mô hình 1 trình bày trong Bảng 4 có VIF cao nhất là 4,20 (trung bình 2,17), không có hiện tượng đa cộng tuyến.",
        "Kiểm định sai sót của Mô hình 1 cũng cho thấy mô hình có hiện tượng phương sai sai số thay đổi.",
        "Kết quả kiểm định sai sót của Mô hình 1 xác nhận mô hình không có hiện tượng tự tương quan.",
    ):
        ok, verdict, reason = check_sentence_entailment_guards(true_claim, src)
        assert ok is True, f"True claim wrongly rejected: {true_claim} -> {verdict}: {reason}"

    # Inverted claims across all 3 clauses must be CAUGHT as CONTRADICT
    for false_claim in (
        "Mô hình 1 có hiện tượng đa cộng tuyến với VIF 4,20.",
        "Mô hình 1 không có hiện tượng phương sai sai số thay đổi.",
        "Mô hình 1 có hiện tượng tự tương quan.",
    ):
        ok, verdict, _ = check_sentence_entailment_guards(false_claim, src)
        assert ok is False and verdict == "CONTRADICT", f"Inverted claim escaped: {false_claim}"


def test_binary_verdict_table_both_multiline_and_flattened_exact_row_polarity():
    multiline_src = (
        "Bảng 6: Kết quả kiểm định sai sót của Mô hình 2\n"
        "Sai sót\nKết quả kiểm định\nCó/Không\n"
        "Đa cộng tuyến\nVIF ≤ 4,13\n(Mean VIF = 2,05)\nKHÔNG\n"
        "Phương sai sai số thay đổi\nProb>chi2 = 0,0000\nCÓ\n"
        "Tự tương quan\nProb > F = 0,0000\nCÓ\n"
        "Nguồn: Kết quả phân tích từ STATA16.0"
    )
    flattened_src = (
        "Bảng 6: Kết quả kiểm định sai sót của Mô hình 2 Sai sót Kết quả kiểm định Có/Không "
        "Đa cộng tuyến VIF ≤ 4,13 (Mean VIF = 2,05) KHÔNG "
        "Phương sai sai số thay đổi Prob>chi2 = 0,0000 CÓ "
        "Tự tương quan Prob > F = 0,0000 CÓ"
    )
    true_claims = (
        "Kết quả kiểm định sai sót của Mô hình 2 cho thấy không có hiện tượng đa cộng tuyến với VIF <= 4,13 (Mean VIF = 2,05).",
        "Kết quả kiểm định phương sai sai số thay đổi của Mô hình 2 có Prob>chi2 = 0,0000 (có hiện tượng phương sai sai số thay đổi).",
        "Kết quả kiểm định tự tương quan của Mô hình 2 có Prob > F = 0,0000 (có hiện tượng tự tương quan).",
    )
    false_claims = (
        "Kết quả kiểm định sai sót của Mô hình 2 cho thấy có hiện tượng đa cộng tuyến với VIF <= 4,13 (Mean VIF = 2,05).",
        "Kết quả kiểm định phương sai sai số thay đổi của Mô hình 2 cho thấy không có hiện tượng phương sai sai số thay đổi (Prob>chi2 = 0,0000).",
        "Kết quả kiểm định tự tương quan của Mô hình 2 cho thấy không có hiện tượng tự tương quan (Prob > F = 0,0000).",
    )
    for src_name, src in (("multiline", multiline_src), ("flattened", flattened_src)):
        for tc in true_claims:
            ok, verdict, reason = check_sentence_entailment_guards(tc, src)
            assert ok is True, f"[{src_name}] True row claim failed: {tc} -> {verdict}: {reason}"
        for fc in false_claims:
            ok, verdict, _ = check_sentence_entailment_guards(fc, src)
            assert ok is False and verdict == "CONTRADICT", f"[{src_name}] Inverted row claim escaped: {fc}"


def test_unseen_data_modifier_not_treated_as_negation_while_matrix_negation_still_blocks():
    src = (
        "Chẳng hạn, trong khi phương pháp Mô hình tiền huấn luyện mang lại độ chính xác cao nhất "
        "là 95.20% trên dữ liệu tập kiểm thử, phương pháp Focal Loss lại chỉ đạt độ chính xác thấp "
        "là 59.23%, cho thấy sự chênh lệch trong khả năng tổng quát hóa của các phương pháp khác nhau "
        "đối với dữ liệu chưa từng thấy."
    )
    assert has_clause_negation(src) is False
    ok, _, _ = check_sentence_entailment_guards(
        "Phương pháp Mô hình tiền huấn luyện mang lại độ chính xác cao nhất là 95,20% trên dữ liệu tập kiểm thử.",
        src,
    )
    assert ok is True

    # Matrix negation must still be strictly blocked
    ok_m1, v_m1, _ = check_sentence_entailment_guards("Treatment works.", "It is false that treatment works.")
    assert ok_m1 is False and v_m1 == "CONTRADICT"
    ok_m2, v_m2, _ = check_sentence_entailment_guards(
        "Mô hình cải thiện độ chính xác.",
        "Sai khi nói rằng mô hình cải thiện độ chính xác.",
    )
    assert ok_m2 is False and v_m2 == "CONTRADICT"


# ---------------------------------------------------------------------------
# 2. _split_evidence_segments & bilingual paraphrase containment
# ---------------------------------------------------------------------------

def test_table_followed_by_wrapped_prose_does_not_shred_entity_value_binding():
    p8_chunk = (
        "METHOD\nEPOCH\nMETRIC\nMACRO AVG\nCAT\nDOG\n"
        "Transfer Learning\n10\nTrain\n"
        "Loss: 1,16%, Accuracy: 99,74% Precision\n99,05%\n99,21%\n99,88%\n"
        "Valid\nLoss: 13,39%, Accuracy: 95,20% Precision\n95,61%\n99,93%\n91,29%\n"
        "F1-score\n95,19%\n94,96%\n95,42% Kết quả thực nghiệm đã cho thấy hầu hết các\n"
        "phương pháp đều đạt hiệu suất cao trong giai đoạn\n"
        "huấn luyện, với độ chính xác thường đạt gần hoặc\n"
        "bằng\n100%\ncho\ncác\nphương\npháp\nnhư\nOver_SMOTE và Focal Loss. "
        "Chẳng hạn, phương pháp Focal Loss lại chỉ đạt độ chính xác thấp là 59.23%."
    )
    ok_prose, missing_prose = check_entity_value_binding(
        "Kết quả thực nghiệm cho thấy hầu hết các phương pháp đều đạt hiệu suất cao trong giai đoạn huấn luyện, "
        "với độ chính xác thường đạt gần hoặc bằng 100% cho các phương pháp như Over_SMOTE và Focal Loss.",
        p8_chunk,
    )
    assert ok_prose is True and missing_prose == []

    # Multi-row grouped Transfer Learning table row must keep Transfer Learning bound to Valid Loss 13,39% / 95,20%
    ok_group, missing_group = check_entity_value_binding(
        "Phương pháp Transfer Learning đạt kết quả kiểm thử (Valid) với Loss là 13,39% và độ chính xác 95,20%.",
        p8_chunk,
    )
    assert ok_group is True and missing_group == []


def test_bilingual_paraphrase_containment_supports_vi_claims_on_en_table_and_blocks_fabricated():
    p7_unit = {
        "id": "ctu_p7_c1",
        "doc_id": "ctu_doc",
        "page_no": 7,
        "unit_type": "text",
        "text": (
            "METHOD\nEPOCH\nMETRIC\nMACRO AVG\nCAT\nDOG\n"
            "Over_SMOTE\n50\nTrain\nLoss: 0,02%, Accuracy: 100%\n"
            "Valid\nLoss: 142,84%, Accuracy: 69,76% Precision\n71,09%\n"
            "Under_Clustering\n50\nValid\nLoss: 253,87%, Accuracy: 61,08%\n"
            "Under_Random\n50\nValid\nLoss: 136,97%, Accuracy: 64,33%"
        ),
    }
    for cl in (
        "Phương pháp Over_SMOTE đạt độ chính xác 69,76% trên tập xác thực.",
        "Phương pháp Under_Clustering đạt độ chính xác 61,08% trên tập xác thực.",
        "Phương pháp Under_Random đạt độ chính xác 64,33% trên tập xác thực.",
    ):
        res = _local_check({"id": "c", "text": cl, "evidence_ids": ["ctu_p7_c1"]}, [p7_unit])
        assert res["status"] == "SUPPORT", f"Expected SUPPORT for {cl}, got {res}"

        # Explicit non-existent `test` split must remain rejected (Vietnamese 2-split `tập kiểm thử` -> Valid is tested separately)
        wrong_split = cl.replace("tập xác thực", "tập test")
        assert _local_check({"id": "c", "text": wrong_split, "evidence_ids": ["ctu_p7_c1"]},
                            [p7_unit])["status"] == "NOT_ENOUGH_INFO"

    # Fabricated method name must still be rejected as CONTRADICT
    fab = _local_check(
        {"id": "fab", "text": "Phương pháp FakeNet đạt độ chính xác 69,76% trên tập xác thực.", "evidence_ids": ["ctu_p7_c1"]},
        [p7_unit],
    )
    assert fab["status"] == "CONTRADICT"


# ---------------------------------------------------------------------------
# 3. Explicit page-number retrieval & OCR cache / garbled-OCR / Vision reading
# ---------------------------------------------------------------------------

def test_explicit_page_targeting_isolates_target_page_and_cover_offset():
    assert extract_explicit_page_targets("giải giúp tôi bài 1 ý a trang 12") == {12}
    assert extract_explicit_page_targets("compare page 5 and page 6") == {5, 6}
    assert extract_explicit_page_targets("xem trang 12-14") == {12, 13, 14}

    pool = [
        {"id": "p4", "doc_id": "thtt", "page_no": 4, "unit_type": "equation", "text": "MA + MB = 12 + MB2"},
        {"id": "p12", "doc_id": "thtt", "page_no": 12, "unit_type": "ocr_scan", "text": "Câu 4. 1) Cho tam giác ABC cân tại A...\n10 TOÁN HỌC Số 572"},
        {"id": "p14", "doc_id": "thtt", "page_no": 14, "unit_type": "ocr_scan", "text": "Bài 1. Giải phương trình a) x^2 + 4/x^2 - 4(x - 2/x) - 9 = 0\n12 TOÁN HỌC Số 572"},
        {"id": "p44", "doc_id": "thtt", "page_no": 44, "unit_type": "ocr_scan", "text": "Bài 12. Tìm các số thực sao cho tồn tại tập X"},
        {"id": "p49", "doc_id": "thtt", "page_no": 49, "unit_type": "equation", "text": "Suy ra 12 + 6 = 18 cách lập"},
    ]
    fts = SQLiteFTS5Searcher()
    bm25 = SimpleBM25()
    fts.fit(pool)
    bm25.fit(pool)

    res = run_unified_hybrid_retrieval(
        query="giải giúp tôi bài 1 ý a trang 12",
        effective_query="giải giúp tôi bài 1 ý a trang 12",
        sub_queries=["giải giúp tôi bài 1 ý a trang 12"],
        required_entities=["1", "12"],
        active_fts=fts,
        active_bm25=bm25,
        active_pool=pool,
        pdf_paths=[],
        seen_chunks=[],
        retry_count=0,
        focused=False,
        http_client=None,  # type: ignore[arg-type]
        config=HybridRetrievalConfig(top_k=5, page_diverse=True),
    )
    returned_pages = {d["page_no"] for d in res.retrieved_docs}
    assert returned_pages == {12, 14}, f"Expected only PDF p12 & printed p12 (PDF p14), got {returned_pages}"


def test_garbled_ocr_detection_and_cache_capacity():
    assert _MAX_OCR_CACHE >= 512
    assert is_garbled_ocr_text(
        "VOik=3 ding thtK• (I) khöng xåyra 12. Åp dung båt ding thüc Bunyakovsky, s6cüatip c6 A42=12cåch"
    ) is True
    assert is_garbled_ocr_text(
        "Kết quả kiểm định nhằm phát hiện sai sót của mô hình nghiên cứu trình bày trong Bảng 4 cho thấy hệ số VIF."
    ) is False
    assert is_garbled_ocr_text(
        "The Transformer architecture relies entirely on an attention mechanism to draw global dependencies."
    ) is False


def test_vision_scanned_page_reading_resolves_printed_page_offset_and_skips_offline(tmp_path, monkeypatch):
    # Create a 15-page image-only (zero native text) PDF
    pdf_file = tmp_path / "scanned_math.pdf"
    doc = fitz.open()
    for _ in range(15):
        page = doc.new_page(width=200, height=280)
        page.draw_rect(fitz.Rect(10, 10, 190, 270), color=(0, 0, 0))
    doc.save(str(pdf_file))
    doc.close()

    base_state = {
        "query": "giải giúp tôi bài 1 ý a trang 12",
        "pdf_path": str(pdf_file),
        "pdf_paths": [str(pdf_file)],
        "source_units": [
            {
                "id": "scan_p12",
                "doc_id": "scanned_math",
                "page_no": 12,
                "unit_type": "ocr_scan",
                "source_path": str(pdf_file),
                "extraction_method": "ocr_windows_winrt",
                "confidence": 0.4,
                "text": "VOik=3 ding thtK• khöng xåyra 12 Åp dung båt ding thüc",
            }
        ],
        "document_schema": {},
    }
    base_update = {"source_units": list(base_state["source_units"]), "document_schema": {}, "reasoning_trace": []}

    # 1. Offline cpu_min mode must be a strict no-op
    offline_out = add_vision_scanned_page_evidence(base_state, base_update, mode="cpu_min")
    assert offline_out["source_units"][0]["id"] == "scan_p12"

    # 2. Vision-enabled mode transcribes PDF p12 (printed p10) -> auto-resolves offset +2 -> transcribes PDF p14 (printed p12)
    calls: list[int] = []
    monkeypatch.setattr("core.figure_qa._resolve_vision_provider", lambda cfg, mode: "gemini")

    def _fake_vision(png: bytes, question: str, mode: str = "hybrid"):
        if not calls:
            calls.append(12)
            return {"printed_page": "10", "transcription": "Câu 4. 1) Cho tam giác ABC cân tại A.", "engine": "gemini/test"}
        calls.append(14)
        return {
            "printed_page": "12",
            "transcription": "Bài 1. Giải phương trình a) $$(x^2 + \\frac{4}{x^2}) - 4(x - \\frac{2}{x}) - 9 = 0$$",
            "engine": "gemini/test",
        }

    monkeypatch.setattr("core.figure_qa.read_scanned_page_vision", _fake_vision)
    vis_out = add_vision_scanned_page_evidence(base_state, base_update, mode="hybrid")
    assert calls == [12, 14]
    ids = [u["id"] for u in vis_out["source_units"]]
    assert ids[0] == "vis_scan_scanned_math_p14"  # printed-page 12 match placed first!
    assert "vis_scan_scanned_math_p12" in ids
    assert "scan_p12" not in ids  # garbled WinRT unit replaced!
