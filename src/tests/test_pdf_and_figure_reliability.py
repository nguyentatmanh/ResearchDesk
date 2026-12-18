"""Regression tests for figure ID consistency, broken ToUnicode PDFs, verifier entity binding, and Gemini timeout cooldown."""

from __future__ import annotations

import fitz
import httpx

from agents.agent1_retrieval.tools.semantic_pipeline import (
    clear_figure_chunks_cache,
    extract_searchable_figure_chunks,
)
from core.evidence_store import EvidenceStore
from core.figure_qa import add_figure_evidence
from core.pdf_ingest import is_garbled_native_pdf_text
from core.verifier import check_entity_value_binding
from modes.cpu_max.fact_checker import _canonical_nli_label
from utils.llm_client import UnifiedLLMClient


def _make_figure_pdf(path):
    with fitz.open() as doc:
        page = doc.new_page(width=400, height=340)
        page.insert_text((24, 30), "We show the processing pipeline in Figure 1 below.")
        page.draw_rect((60, 60, 320, 170), color=(0, 0, 0), fill=(0.85, 0.9, 0.95), width=1.5)
        page.insert_text((90, 115), "Filter -> Binarize -> Decode")
        page.insert_text((60, 195), "Figure 1. Processing results of multiple QR codes.")
        doc.save(path)
    return str(path)


def test_figure_chunks_match_figure_qa_in_evidence_store(tmp_path):
    """Retrieval figure chunks and Reader figure_qa SourceUnits must never collide in EvidenceStore."""
    clear_figure_chunks_cache()
    pdf = _make_figure_pdf(tmp_path / "qr_pipeline.pdf")

    retrieval_chunks = extract_searchable_figure_chunks([pdf])
    caption_chunks = [c for c in retrieval_chunks if str(c.get("id", "")).endswith(":caption")]
    assert caption_chunks, "Expected searchable :caption chunk from figure PDF"
    assert caption_chunks[0].get("document_sha256"), "Searchable figure chunk must carry document_sha256"
    assert caption_chunks[0].get("extraction_method") == "figure_caption"
    assert caption_chunks[0].get("metadata", {}).get("figure_field") == "caption"

    store = EvidenceStore()
    store.add_source_units(retrieval_chunks)

    state = {"query": "What does Figure 1 show?", "pdf_path": pdf}
    reader_update = add_figure_evidence(state, {"source_units": []}, "hybrid")
    assert reader_update.get("source_units"), "Expected canonical figure_qa SourceUnits"

    # Must merge cleanly without raising ValueError("Conflicting source unit ID: ...:caption")
    store.add_source_units(reader_update["source_units"])
    assert caption_chunks[0]["id"] in store.sources


def test_garbled_native_pdf_text_detector_precision():
    """Detect Caesar-shifted ToUnicode and (cid:N) layers while never flagging normal EN/VI/math text."""
    caesar_shifted = (
        "5HFRJQLWLRQ RI 45 &RGH ZLWK 0RELOH 3KRQHV <XH /LX -X <DQJ 0LQJMXQ /LX "
        "6FKRRO RI ,QIRUPDWLRQ 6FLHQFH DQG (QJLQHHULQJ 8QLYHUVLW\\ RI -LQDQ &KLQD "
        "$EVWUDFW 4XLFN 5HVSRQVH &RGH KDV EHHQ ZLGHO\\ XVHG LQ WKH DXWRPDWLF LGHQWLILFDWLRQ ILHOGV."
    )
    cid_garbage = " ".join(f"(cid:{i})" for i in range(10, 35))
    normal_en = (
        "Algorithm 1: Adam, our proposed algorithm for stochastic optimization. "
        "Good default settings for the tested machine learning problems are alpha = 0.001, "
        "beta1 = 0.9, beta2 = 0.999 and epsilon = 1e-8."
    )
    normal_vi = (
        "Phương pháp tiếp cận Transfer Learning với mô hình ResNet-18 trên tập dữ liệu kiểm thử "
        "đạt độ chính xác 94.2% và F1-score 0.91 trong bài toán phân loại ảnh y khoa."
    )
    assert is_garbled_native_pdf_text(caesar_shifted) is True
    assert is_garbled_native_pdf_text(cid_garbage) is True
    assert is_garbled_native_pdf_text(normal_en) is False
    assert is_garbled_native_pdf_text(normal_vi) is False


def test_entity_value_binding_ignores_structural_algorithm_section_numbers():
    """'Algorithm 1: Adam' must not cause 'Adam ... alpha = 0.001' in a later sentence to be flagged CONTRADICT."""
    evidence = (
        "Published as a conference paper at ICLR 2015. "
        "Algorithm 1: Adam, our proposed algorithm for stochastic optimization. "
        "See section 2 for details [3]. "
        "Good default settings for the tested machine learning problems are alpha = 0.001, "
        "beta1 = 0.9, beta2 = 0.999 and epsilon = 10^-8."
    )
    ok, missing = check_entity_value_binding(
        r"For the proposed Adam algorithm, a good default setting for the stepsize is $\alpha = 0.001$.",
        evidence,
    )
    assert ok is True and not missing

    # Real swapped-metric trap must STILL be rejected!
    swap_ev = "Model Alpha achieved 83.2% accuracy on CIFAR-10. Model Beta achieved 92.4% accuracy on CIFAR-10."
    swap_ok, _ = check_entity_value_binding("Model Alpha achieved 92.4% accuracy on CIFAR-10.", swap_ev)
    assert swap_ok is False


def test_gemini_timeout_triggers_model_cooldown(monkeypatch):
    """A ReadTimeout on the primary Gemini model must put it into cooldown so the next call skips it."""
    client = UnifiedLLMClient()
    called_urls: list[str] = []

    class _FakeResp:
        status_code = 200

        def json(self):
            return {
                "modelVersion": "gemini-3-flash-preview",
                "candidates": [{"finishReason": "STOP", "content": {"parts": [{"text": "OK"}]}}],
            }

    def fake_post(url, **kwargs):
        called_urls.append(url)
        if "gemini-3.5-flash:" in url:
            raise httpx.ReadTimeout("The read operation timed out")
        return _FakeResp()

    monkeypatch.setattr(client, "_post_with_deadline", fake_post)
    monkeypatch.setattr("utils.llm_client.log_api_usage", lambda *a, **k: None)
    monkeypatch.setattr(client.settings, "DEFAULT_LLM_MODEL", "gemini-3.5-flash")
    monkeypatch.setattr(client.settings, "FALLBACK_LLM_MODEL", "gemini-3-flash-preview")

    assert client._call_gemini("first") == "OK"
    assert len(called_urls) == 2
    called_urls.clear()

    # Second call must skip timed-out gemini-3.5-flash immediately
    assert client._call_gemini("second") == "OK"
    assert len(called_urls) == 1
    assert "gemini-3-flash-preview" in called_urls[0]


def test_local_nli_label_normalization():
    assert _canonical_nli_label("SUPPORT") == "SUPPORT"
    assert _canonical_nli_label("entailment") == "SUPPORT"
    assert _canonical_nli_label("CONTRADICTION") == "CONTRADICT"
    assert _canonical_nli_label("neutral") == "NOT_ENOUGH_INFO"


def test_focused_premise_keeps_subject_sentence_for_anaphoric_quote():
    """When a quote omits the algorithm name introduced earlier in the chunk, keep that subject sentence."""
    from core.verifier import _extract_sentence_focused_premise

    chunk = (
        "Published as a conference paper at ICLR 2015. "
        "Algorithm 1: Adam, our proposed algorithm for stochastic optimization. "
        "See section 2 for details, and for a slightly more efficient order of computation. "
        "Good default settings for the tested machine learning problems are alpha = 0.001, "
        "beta1 = 0.9, beta2 = 0.999 and epsilon = 10^-8. "
        + ("Extra filler paragraph text discussing convergence rates and regret bounds. " * 8)
    )
    claim = "The recommended default hyperparameter settings for Adam are alpha = 0.001, beta1 = 0.9, beta2 = 0.999, and epsilon = 10^-8."
    quote = "Good default settings for the tested machine learning problems are alpha = 0.001, beta1 = 0.9, beta2 = 0.999 and epsilon = 10^-8."
    premise = _extract_sentence_focused_premise(claim, quote, chunk)
    assert "Adam" in premise
    assert "0.001" in premise


def test_normalize_math_for_nli_unifies_latex_and_unicode():
    """LaTeX claims and PDF Unicode math must normalize identically for the local NLI encoder."""
    from modes.cpu_max.fact_checker import _normalize_math_for_nli

    latex_claim = r"The defaults are $\alpha = 0.001$, $\beta_1 = 0.9$, $\beta_2 = 0.999$, and $\epsilon = 10^{-8}$."
    pdf_unicode = "The defaults are α = 0.001, β1 = 0.9, β2 = 0.999, and ϵ = 10−8."
    assert _normalize_math_for_nli(latex_claim) == _normalize_math_for_nli(pdf_unicode)

    # Vietnamese diacritics must stay intact while math combining hat on L̂ is normalized
    vi_claim = r"Số tham số $$|\Theta| = 2 \times \hat{L}_{LoRA} \times d_{model} \times r$$ giảm đáng kể."
    norm_vi = _normalize_math_for_nli(vi_claim)
    assert "Số tham số" in norm_vi
    assert "giảm đáng kể" in norm_vi
    assert "|Theta| = 2 x L_LoRA x d_model x r" in norm_vi


def test_focused_premise_attaches_symbol_definitions_from_same_chunk():
    """When a claim mentions 'stepsize' or 'exponential decay rate', attach matching Require lines from the same chunk."""
    from core.verifier import _extract_sentence_focused_premise

    chunk = (
        "Published as a conference paper at ICLR 2015.\n"
        "Algorithm 1: Adam, our proposed algorithm for stochastic optimization. "
        "Good default settings for the tested machine learning problems are α = 0.001, β1 = 0.9, β2 = 0.999 and ϵ = 10−8. "
        "All operations on vectors are element-wise. "
        "Require: α: Stepsize\n"
        "Require: β1, β2 ∈ [0, 1): Exponential decay rates for the moment estimates\n"
        "Require: f(θ): Stochastic objective function with parameters θ\n"
        "vt ← β2 · vt−1 + (1 − β2) · g2_t (Update biased second raw moment estimate)\n"
        + ("Additional unrelated convergence proof text. " * 10)
    )
    claim = "The proposed default value for the stepsize hyperparameter in Adam is alpha = 0.001."
    quote = "Good default settings for the tested machine learning problems are α = 0.001, β1 = 0.9, β2 = 0.999 and ϵ = 10−8."
    premise = _extract_sentence_focused_premise(claim, quote, chunk)
    assert "Adam" in premise
    assert "0.001" in premise
    assert "Stepsize" in premise


def test_double_negative_quality_preservation_not_polarity_mismatch():
    """'không ảnh hưởng tiêu cực đến hiệu suất' aligns with 'performs on-par or better in model quality'."""
    from core.claim_semantics import check_sentence_entailment_guards

    src = (
        "Compared to GPT-3 175B fine-tuned with Adam, LoRA can reduce the number of trainable parameters "
        "by 10,000 times and performs on-par or better than fine-tuning in model quality despite having "
        "fewer trainable parameters and no additional inference latency."
    )
    claim = (
        "Trên mô hình GPT-3 175B, LoRA có thể giảm số lượng tham số huấn luyện lên đến 10.000 lần "
        "mà không ảnh hưởng tiêu cực đến hiệu suất tác vụ."
    )
    ok, verdict, reason = check_sentence_entailment_guards(claim, src, qualitative_comparatives=False)
    assert ok is True, f"Expected aligned polarity, got {verdict}: {reason}"

    src_p9 = (
        "We focus our study on GPT-3 175B, where we achieved the largest reduction of trainable parameters "
        "(up to 10,000x) without adversely affecting task performances."
    )
    ok_p9, verdict_p9, reason_p9 = check_sentence_entailment_guards(claim, src_p9, qualitative_comparatives=False)
    assert ok_p9 is True, f"Expected aligned polarity on P9, got {verdict_p9}: {reason_p9}"

    # True contradiction must still be caught
    bad_claim = "Trên mô hình GPT-3 175B, LoRA không giảm số lượng tham số huấn luyện."
    ok_bad, verdict_bad, _ = check_sentence_entailment_guards(bad_claim, src, qualitative_comparatives=False)
    assert ok_bad is False and verdict_bad == "CONTRADICT"


def test_remote_tunnel_client_headers_and_strict_health_json(monkeypatch):
    """Client sends ngrok-skip-browser-warning on ngrok URLs and rejects HTML interstitial pages."""
    from types import SimpleNamespace
    from utils.llm_client import UnifiedLLMClient
    from api.app import _parse_remote_health_json

    client = UnifiedLLMClient()
    monkeypatch.setattr(client.settings, "REMOTE_INFERENCE_TOKEN", "tok123")
    monkeypatch.setattr(client.settings, "REMOTE_INFERENCE_URL", "https://abc.ngrok-free.app")
    hdrs = client._worker_headers()
    assert hdrs["Authorization"] == "Bearer tok123"
    assert hdrs["ngrok-skip-browser-warning"] == "true"

    monkeypatch.setattr(client.settings, "REMOTE_INFERENCE_URL", "https://worker.trycloudflare.com")
    hdrs_cf = client._worker_headers()
    assert hdrs_cf == {"Authorization": "Bearer tok123"}

    html_resp = SimpleNamespace(
        status_code=200,
        headers={"content-type": "text/html; charset=utf-8"},
        json=lambda: (_ for _ in ()).throw(ValueError("not json")),
    )
    ok_html, _, err_html = _parse_remote_health_json(html_resp)
    assert ok_html is False
    assert "HTML" in err_html

    json_resp = SimpleNamespace(
        status_code=200,
        headers={"content-type": "application/json"},
        json=lambda: {"status": "online", "gpu_count": 2, "active_mode": "gpu_finetune"},
    )
    ok_json, data_json, _ = _parse_remote_health_json(json_resp)
    assert ok_json is True and data_json["gpu_count"] == 2


def test_kaggle_tunnel_ssh_keeps_stdin_pipe_and_verifies_public_health(monkeypatch):
    """SSH fallback keeps stdin=PIPE open (preventing instant EOF exit) and verifies public /health JSON."""
    import io
    import json
    import shutil
    import subprocess
    import kaggle.run_kaggle as rk

    seen_stdin = []

    class FakeProc:
        def __init__(self):
            self.stdout = io.StringIO("Connect ready\nhttps://demo999.lhr.life\n")

        def poll(self):
            return None

        def terminate(self):
            pass

    def fake_popen(cmd, **kwargs):
        seen_stdin.append(kwargs.get("stdin"))
        return FakeProc()

    class FakeResp:
        status = 200

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def read(self):
            return json.dumps({"status": "online", "active_mode": "gpu_finetune"}).encode("utf-8")

    captured_hdrs = {}

    def fake_urlopen(req, timeout=6):
        captured_hdrs.update(dict(req.header_items()))
        return FakeResp()

    monkeypatch.setattr(shutil, "which", lambda name: "/usr/bin/ssh" if name == "ssh" else None)
    monkeypatch.setattr(subprocess, "Popen", fake_popen)
    monkeypatch.setattr(rk.urllib.request, "urlopen", fake_urlopen)

    url, proc = rk._open_ssh_fallback_tunnel(port=8000, verify_health=True)
    assert url == "https://demo999.lhr.life"
    assert proc is not None
    assert seen_stdin and seen_stdin[0] == subprocess.PIPE
    assert any(k.lower() == "ngrok-skip-browser-warning" for k in captured_hdrs)


def test_kaggle_ngrok_upgrades_http_to_https(monkeypatch):
    """_open_ngrok_fallback_tunnel upgrades http:// public URLs from pyngrok to https://."""
    import sys
    from types import SimpleNamespace
    import kaggle.run_kaggle as rk

    monkeypatch.setenv("NGROK_AUTHTOKEN", "fake-token")
    fake_ngrok = SimpleNamespace(
        set_auth_token=lambda tok: None,
        connect=lambda port, proto: SimpleNamespace(public_url="http://abc123.ngrok-free.app"),
    )
    monkeypatch.setitem(sys.modules, "pyngrok", SimpleNamespace(ngrok=fake_ngrok))
    url, _ = rk._open_ngrok_fallback_tunnel(port=8000, verify_health=False)
    assert url == "https://abc123.ngrok-free.app"


def test_vietnamese_imbalanced_terms_not_flagged_as_polarity_mismatch():
    """Compound Vietnamese terms like 'dữ liệu không cân đối' / 'không đồng đều' are adjectives, not negation."""
    from core.claim_semantics import check_sentence_entailment_guards

    src = (
        "Trong bài viết này, vấn đề dữ liệu mất cân bằng, một hiện tượng phổ biến trong các bài toán phân loại nhị phân, "
        "khi mà số lượng mẫu của một lớp nhỏ hơn đáng kể so với lớp còn lại được đề cập đến."
    )
    claim = (
        "Dữ liệu không cân đối là tình trạng tập dữ liệu có sự phân phối không đồng đều, "
        "với số lượng mẫu của một lớp nhỏ hơn đáng kể so với lớp còn lại."
    )
    ok, verdict, reason = check_sentence_entailment_guards(claim, src, qualitative_comparatives=False)
    assert ok is True, f"Expected aligned polarity, got {verdict}: {reason}"


def test_focused_premise_requires_numeric_alignment_and_preserves_adjacent_vietnamese_context():
    """Numeric claims must not be hijacked by an unrelated prose anchor lacking the claim's number."""
    from core.verifier import _extract_sentence_focused_premise

    chunk_num = (
        "Bộ dữ liệu UNSW-NB15 được tạo ra bằng công cụ IXIA PerfectStorm tại phòng thí nghiệm Cyber Range của UNSW Canberra. "
        "Tổng cộng có 2.540.044 bản ghi trong bốn tệp CSV, chia thành bộ huấn luyện (175.341 bản ghi) và bộ kiểm thử (82.332 bản ghi). "
        "Tập dữ liệu bao gồm normal (2.218.760), generic (215.481), exploits (44.525), fuzzers (24.246), dos (16.353)."
    )
    bad_anchor = "Bộ dữ liệu UNSW-NB15 được tạo ra bằng công cụ IXIA PerfectStorm tại phòng thí nghiệm Cyber Range của UNSW Canberra."
    claim_num = "Trong bộ dữ liệu UNSW-NB15, loại tấn công Fuzzers có tổng cộng 24.246 bản ghi."
    prem_num = _extract_sentence_focused_premise(claim_num, bad_anchor, chunk_num, max_chars=550)
    assert "24.246" in prem_num

    # Adjacent Vietnamese sentence carrying 'không hợp lệ' must be attached
    chunk_adj = (
        "DoS là loại tấn công làm gián đoạn hệ thống. "
        "Fuzzers Attack là một dạng tấn công mạng nhằm vào các hệ thống và máy chủ bằng cách sử dụng một lượng lớn dữ liệu ngẫu nhiên để làm tràn và gây sập hệ thống. "
        "Cuộc tấn công này liên quan đến việc tạo và gửi dữ liệu ngẫu nhiên hoặc dữ liệu không hợp lệ đến một ứng dụng hoặc hệ thống mục tiêu để tìm lỗ hổng. "
        + ("Thông tin bổ sung khác về các loại tấn công mạng không liên quan. " * 6)
    )
    claim_adj = "Fuzzers Attack là dạng tấn công mạng sử dụng lượng lớn dữ liệu ngẫu nhiên hoặc không hợp lệ để làm tràn và gây sập hệ thống."
    quote_adj = "Fuzzers Attack là một dạng tấn công mạng nhằm vào các hệ thống và máy chủ bằng cách sử dụng một lượng lớn dữ liệu ngẫu nhiên để làm tràn và gây sập hệ thống."
    prem_adj = _extract_sentence_focused_premise(claim_adj, quote_adj, chunk_adj, max_chars=550)
    assert "không hợp lệ" in prem_adj


def test_specialist_nli_downgrades_low_conf_contradict_without_qwen(monkeypatch):
    """Low-confidence encoder CONTRADICT (<0.55) without Qwen override downgrades safely to NOT_ENOUGH_INFO."""
    from types import SimpleNamespace
    from core.verifier import clear_specialist_nli_cache, specialist_nli

    clear_specialist_nli_cache()

    class _FakeClient:
        settings = SimpleNamespace(REMOTE_INFERENCE_URL="https://worker.invalid", REMOTE_TIMEOUT_SECONDS=20.0)

        def call_kaggle_specialist(self, *, endpoint, payload, **kw):
            return {
                "evaluations": [{
                    "claim": payload["claims"][0],
                    "verdict": "CONTRADICT",
                    "confidence": 0.39,
                    "reason": "BGE NLI Head: CONTRADICT (p=0.39)",
                }]
            }

    res = specialist_nli(
        [{"claim_id": "c1", "claim": "Fuzzers recall is 83% to 89%.", "evidence": "Fuzzers recall is 83% to 89%."}],
        _FakeClient(),
        finetuned=True,
        allow_qwen_escalation=False,
    )
    assert len(res) == 1
    assert res[0]["status"] == "NOT_ENOUGH_INFO"
    assert res[0]["confidence"] == 0.39
    clear_specialist_nli_cache()


def test_report_builder_surfaces_nli_confidence_and_safe_supplementary_notes():
    """Verified NLI confidence % appears in header; non-contradicted NLI NEI appears in supplementary notes; fabricated numbers stay withheld."""
    from agents.agent5_writer.components.report_builder import build_academic_report

    spans = [{
        "id": "ev_1",
        "source_unit_id": "u1",
        "doc_id": "paper_ctu",
        "page_no": 2,
        "quote": "Fuzzers Attack nhằm phát hiện lỗ hổng bảo mật trong hệ thống.",
    }]
    verified = [{
        "claim_id": "c1",
        "claim_text": "Mục tiêu của Fuzzers Attack là phát hiện lỗ hổng bảo mật trong hệ thống.",
        "status": "SUPPORT",
        "confidence": 0.92,
        "reason": "BGE NLI Head: SUPPORT (p=0.92)",
        "evidence_ids": ["ev_1"],
    }]
    rejected = [
        {
            "claim_id": "c2",
            "claim_text": "Fuzzers Attack gửi lượng lớn dữ liệu ngẫu nhiên để kiểm tra hệ thống.",
            "status": "NOT_ENOUGH_INFO",
            "confidence": 0.48,
            "reason": "BGE NLI Head: NOT_ENOUGH_INFO (p=0.48)",
        },
        {
            "claim_id": "c3",
            "claim_text": "Fuzzers đạt 999% độ chính xác trên tập thử nghiệm.",
            "status": "NOT_ENOUGH_INFO",
            "reason": "BGE NLI Head: NOT_ENOUGH_INFO (p=0.50)",
        },
        {
            "claim_id": "c4",
            "claim_text": "Fuzzers hoàn toàn không phải tấn công mạng.",
            "status": "CONTRADICT",
            "confidence": 0.94,
            "reason": "BGE NLI Head: CONTRADICT (p=0.94)",
        },
    ]
    md, data = build_academic_report(
        query="Fuzzers Attack là gì?",
        answer="",
        verified_claims=verified,
        rejected_claims=rejected,
        evidence_spans=spans,
        retrieved_docs=[{"id": "u1", "doc_id": "paper_ctu", "page_no": 2, "text": spans[0]["quote"]}],
    )
    acad = data["academic_report"]
    assert data["nli_confidence_mean"] == 0.92
    assert "`92%`" in acad
    assert "Thông tin bổ sung cần đối chiếu thêm" in acad
    assert "Fuzzers Attack gửi lượng lớn dữ liệu ngẫu nhiên" in acad
    # Fabricated number 999 and CONTRADICT claim MUST NEVER appear in academic_report
    assert "999%" not in acad
    assert "hoàn toàn không phải tấn công mạng" not in acad


def test_validate_support_handles_wrapped_vietnamese_prose_and_two_split_tables():
    """2-column PDF line wraps and Train/Valid-only tables must not falsely trigger missing_dataset_split,
    while genuine Validation vs Test split-swap traps remain strictly rejected."""
    from core.claim_semantics import validate_support

    wrapped_prose = (
        "Chẳng hạn, trong khi phương pháp Mô hình tiền huấn luyện\n"
        "mang lại độ chính xác cao nhất là 95.20% trên dữ\n"
        "liệu tập kiểm thử, phương pháp Focal Loss lại chỉ\n"
        "đạt độ chính xác thấp là 59.23%, cho thấy sự chênh lệch."
    )
    ok_fl, _, rsn_fl = validate_support(
        "Phương pháp Focal Loss đạt độ chính xác thấp là 59,23% trên tập kiểm thử.",
        wrapped_prose,
    )
    assert ok_fl is True, f"Expected wrapped prose to pass, got {rsn_fl}"

    two_split_table = (
        "Over_Aug\n50\nTrain\nLoss: 0,87%, Accuracy: 99,68%\n"
        "F1-score\n99,68%\n99,68%\n99,68%\n"
        "Valid\nLoss: 127,69%, Accuracy: 79,05%\n"
        "Precision\n82,04%\n91,91%\n91,91%\n"
        "F1-score\n78,49%\n75,18%\n75,18%"
    )
    ok_tbl, _, rsn_tbl = validate_support(
        "Phương pháp Over_Aug đạt độ chính xác 79,05% và F1-score 78,49% trên tập kiểm thử sau 50 epoch.",
        two_split_table,
    )
    assert ok_tbl is True, f"Expected 2-split Train/Valid table to pass, got {rsn_tbl}"

    # Split-swap trap when BOTH Validation and Test exist MUST still be caught
    both_splits = "Method A achieved 81% accuracy on the Validation set. Method A achieved 92% accuracy on the Test set."
    ok_swap, verdict_swap, _ = validate_support(
        "Method A achieved 92% accuracy on the Validation set.",
        both_splits,
    )
    assert ok_swap is False and verdict_swap == "CONTRADICT"


def test_local_nli_decimal_harmonization_and_tone_guard_preserves_traps():
    """Decimal comma/dot harmonization aligns '59,23%' with '59.23%' and tone neutralization
    only applies to neutral factual claims while rejecting evaluative/negation/number traps."""
    from modes.cpu_max.fact_checker import (
        _harmonize_nli_pair,
        _neutralize_evaluative_tone_for_nli,
    )

    p, h = _harmonize_nli_pair(
        "phương pháp Focal Loss lại chỉ đạt độ chính xác thấp là 59.23% trên dữ liệu tập kiểm thử.",
        "Phương pháp tiếp cận Loss với thuật toán Focal Loss đạt độ chính xác 59,23% trên tập kiểm thử.",
    )
    assert "59.23%" in p and "59.23%" in h and "59,23%" not in h

    cleaned = _neutralize_evaluative_tone_for_nli(p, h)
    assert cleaned is not None
    assert "59.23%" in cleaned
    assert "lại chỉ" not in cleaned.lower()

    # Evaluative flip trap MUST NOT be neutralized
    assert _neutralize_evaluative_tone_for_nli(
        p, "Phương pháp Focal Loss đạt độ chính xác cao nhất là 59.23% trên tập kiểm thử."
    ) is None
    # Polarity flip trap MUST NOT be neutralized
    assert _neutralize_evaluative_tone_for_nli(
        p, "Phương pháp Focal Loss không đạt độ chính xác 59.23% trên tập kiểm thử."
    ) is None
    # Wrong number trap MUST NOT be neutralized
    assert _neutralize_evaluative_tone_for_nli(
        p, "Phương pháp Focal Loss đạt độ chính xác 75.23% trên tập kiểm thử."
    ) is None


def test_cross_chunk_same_doc_co_anchoring_and_trap_rejection():
    """Same-document co-anchoring binds ResNet-18 (Abstract) + 10 epoch Valid (Table 1) via shared
    95.20%/95.19% numbers, while rejecting fabricated ResNet-50 or swapped Focal Loss 95.20%."""
    from core.verifier import review_claims

    u_abs = {
        "id": "u_p1",
        "doc_id": "ctu_paper",
        "page_no": 1,
        "text": (
            "Phương pháp tiếp cận Model qua việc áp dụng Transfer Learning với mô hình Resnet-18 "
            "cho kết quả F1-score là 95,19% và độ chính xác là 95,20%."
        ),
    }
    u_tbl = {
        "id": "u_p8",
        "doc_id": "ctu_paper",
        "page_no": 8,
        "text": (
            "Transfer Learning\n10\nTrain\nLoss: 1,16%, Accuracy: 99,74%\n"
            "Valid\nLoss: 13,39%, Accuracy: 95,20%\nF1-score\n95,19%\n"
            "phương pháp Focal Loss lại chỉ đạt độ chính xác thấp là 59.23% trên dữ liệu tập kiểm thử."
        ),
    }
    spans = [
        {"id": "ev_1", "source_unit_id": "u_p8", "doc_id": "ctu_paper", "page_no": 8, "quote": u_tbl["text"]},
        {"id": "ev_2", "source_unit_id": "u_p1", "doc_id": "ctu_paper", "page_no": 1, "quote": u_abs["text"]},
    ]

    def fake_support_nli(pairs):
        return [
            {"claim_id": p["claim_id"], "status": "SUPPORT", "quote": p["evidence"], "confidence": 0.85, "rationale": "ok"}
            for p in pairs
        ]

    # Genuine cross-chunk claim passes and cites BOTH u_p8 and u_p1
    good_state = {
        "query": "cho tôi kết quả thực nghiệm",
        "answer": "Transfer Learning với ResNet-18 đạt độ chính xác 95,20% và F1-score 95,19% trên tập kiểm thử sau 10 epoch.",
        "source_units": [u_abs, u_tbl],
        "evidence_spans": spans,
        "claims": [
            {
                "id": "claim_1",
                "text": "Phương pháp tiếp cận Model sử dụng Transfer Learning với kiến trúc ResNet-18 đạt độ chính xác 95,20% và F1-score 95,19% trên tập kiểm thử sau 10 epoch.",
                "evidence_ids": ["ev_1"],
            }
        ],
    }
    res_good = review_claims(good_state, fake_support_nli)
    assert len(res_good["verified_claims"]) == 1
    assert len(res_good["rejected_claims"]) == 0
    assert set(res_good["verified_claims"][0]["evidence_ids"]) >= {"ev_1", "ev_2"}

    # Fabricated architecture ResNet-50 MUST still be rejected even with fake SUPPORT NLI
    bad_state = {
        "query": "cho tôi kết quả thực nghiệm",
        "answer": "ResNet-50 đạt 95,20%.",
        "source_units": [u_abs, u_tbl],
        "evidence_spans": spans,
        "claims": [
            {
                "id": "claim_bad",
                "text": "Phương pháp tiếp cận Model sử dụng ResNet-50 đạt độ chính xác 95,20% trên tập kiểm thử sau 10 epoch.",
                "evidence_ids": ["ev_1"],
            }
        ],
    }
    res_bad = review_claims(bad_state, fake_support_nli)
    assert len(res_bad["verified_claims"]) == 0
    assert len(res_bad["rejected_claims"]) == 1


def test_trailing_table_split_and_transitive_coref_and_encoder_table_reconciliation():
    """PyMuPDF trailing split labels ('99,68% Valid'), transitive prose co-reference
    ('Transfer Learning với mô hình Resnet-18'), and small-encoder table reconciliation
    all pass genuine facts while keeping traps strictly rejected."""
    from core.claim_semantics import validate_support
    from core.verifier import check_entity_value_binding, review_claims

    # 1. Trailing split label attached to previous metric cell
    raw_tbl = (
        "Over_Aug\n50\nTrain\nLoss: 0,87%, Accuracy: 99,68% Precision\n99,68%\n"
        "99,68% F1-score\n99,68%\n99,68% Valid\n"
        "Loss: 127,69%, Accuracy: 79,05% Precision\n82,04%\n"
        "63,60% F1-score\n78,49%\n75,18%"
    )
    ok_oa, _, rsn_oa = validate_support(
        "Kỹ thuật Over_Aug đạt độ chính xác 79,05% và F1-score 78,49% trên tập kiểm thử sau 50 epoch.",
        raw_tbl,
    )
    assert ok_oa is True, f"Trailing Valid split failed: {rsn_oa}"

    # 2. Transitive co-reference: ResNet-18 linked to Transfer Learning in prose
    ev_coref = (
        "Transfer Learning\n10\nTrain\nLoss: 1,16%, Accuracy: 99,74%\n"
        "Valid\nLoss: 13,39%, Accuracy: 95,20%\nF1-score\n95,19%\n"
        "Phương pháp Transfer Learning với mô hình Resnet-18 nổi bật với độ chính xác đánh giá cao nhất."
    )
    ok_cr, miss_cr = check_entity_value_binding(
        "Phương pháp Transfer Learning với mô hình ResNet-18 sau 10 epoch đạt độ chính xác 95,20% và F1-score 95,19%.",
        ev_coref,
    )
    assert ok_cr is True, f"Transitive co-reference failed: {miss_cr}"

    # 3. Small encoder NLI false CONTRADICT on flattened table reconciled for neutral quantitative fact,
    #    while evaluative trap ('cao nhất') and wrong-number trap ('85,05%') remain strictly rejected.
    u_tbl = {"id": "u_t", "doc_id": "d1", "page_no": 6, "text": raw_tbl}
    sp_tbl = [{"id": "s1", "source_unit_id": "u_t", "doc_id": "d1", "page_no": 6, "quote": raw_tbl}]

    def fake_noisy_local_nli(pairs):
        return [
            {
                "claim_id": p["claim_id"],
                "status": "CONTRADICT",
                "quote": p["evidence"],
                "confidence": 0.81,
                "support_prob": 0.12,
                "rationale": "Local NLI (cuda:0): CONTRADICT (p=0.81)",
                "verifier_source": "local_nli_encoder",
            }
            for p in pairs
        ]

    res_ok = review_claims(
        {
            "query": "kết quả Over_Aug",
            "answer": "Over_Aug 79,05%.",
            "source_units": [u_tbl],
            "evidence_spans": sp_tbl,
            "claims": [{"id": "c1", "text": "Kỹ thuật Over_Aug đạt độ chính xác 79,05% và F1-score 78,49% trên tập kiểm thử sau 50 epoch.", "evidence_ids": ["s1"]}],
        },
        fake_noisy_local_nli,
    )
    assert len(res_ok["verified_claims"]) == 1 and len(res_ok["rejected_claims"]) == 0

    res_eval_trap = review_claims(
        {
            "query": "kết quả Over_Aug",
            "answer": "Over_Aug cao nhất.",
            "source_units": [u_tbl],
            "evidence_spans": sp_tbl,
            "claims": [{"id": "c2", "text": "Kỹ thuật Over_Aug đạt độ chính xác cao nhất là 79,05% trên tập kiểm thử.", "evidence_ids": ["s1"]}],
        },
        fake_noisy_local_nli,
    )
    assert len(res_eval_trap["verified_claims"]) == 0 and len(res_eval_trap["rejected_claims"]) == 1

    res_num_trap = review_claims(
        {
            "query": "kết quả Over_Aug",
            "answer": "Over_Aug 85,05%.",
            "source_units": [u_tbl],
            "evidence_spans": sp_tbl,
            "claims": [{"id": "c3", "text": "Kỹ thuật Over_Aug đạt độ chính xác 85,05% trên tập kiểm thử sau 50 epoch.", "evidence_ids": ["s1"]}],
        },
        fake_noisy_local_nli,
    )
    assert len(res_num_trap["verified_claims"]) == 0 and len(res_num_trap["rejected_claims"]) == 1
