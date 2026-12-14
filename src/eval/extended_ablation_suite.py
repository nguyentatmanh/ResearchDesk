#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Extended 20-Question Bilingual Ablation Suite (Phase 4.2 & 4.3):
  - Evaluates `pipeline` vs `hub` (repeats >= 3, alternated order, pre-compiled graphs).
  - Evaluates Per-Agent Autonomy Ablation (`reader`, `retrieval`, `summarizer`, `fact_checker`, `writer`).
  - Covers 5 categories across EN & VI:
      1. single_hop (EN/VI prose + ligature/thousands fidelity)
      2. table_comparison (LaTeX booktabs horizontal-rule tables + distant Table 4 + multi-column comparisons)
      3. equation_math (2D formulas + variable/domain preservation)
      4. multi_hop (multi-page & multi-document synthesis)
      5. adversarial_trap (EN/VI near-miss & out-of-domain unanswerable traps)
  - Runs 100% offline with deterministic generated PDFs (including true booktabs LaTeX tables
    without vertical borders), and optionally mixes in real arXiv PDFs via `--arxiv-dir`.
"""

from __future__ import annotations

import argparse
import datetime
import json
import math
import re
import statistics
import sys
import time
from pathlib import Path
from typing import Any

import fitz

MAIN_DIR = Path(__file__).resolve().parents[1]
if str(MAIN_DIR) not in sys.path:
    sys.path.insert(0, str(MAIN_DIR))

from core.graph import build_research_rag_graph  # noqa: E402
from core.tools import load_or_parse_selected_pdf  # noqa: E402
from eval.ablation_study import (  # noqa: E402
    _compact_retrieved_docs_for_eval,
    _serialize_references_for_eval,
    run_per_agent_autonomy_ablation,
    run_pipeline_vs_hub_ablation,
)
from eval.retrieval_metrics import score_ranked_pages  # noqa: E402
from eval.strict_metrics import (  # noqa: E402
    _normalize_doc_key,
    _resolve_citation_slots,
    compute_strict_abstention_accuracy,
    compute_strict_citation_f1,
    compute_strict_groundedness,
    keyword_matches_text,
)


def _draw_booktabs_table(
    page: fitz.Page,
    *,
    caption: str,
    headers: list[str],
    rows: list[list[str]],
    x0: float = 54.0,
    y0: float = 100.0,
    col_widths: list[float] | None = None,
) -> None:
    """Renders an authentic LaTeX booktabs table (3 horizontal rules, ZERO vertical borders)."""
    widths = col_widths or [155.0] + [92.0] * (len(headers) - 1)
    x1 = x0 + sum(widths)
    page.insert_text((x0, y0 - 12.0), caption, fontsize=9.5)
    # \toprule
    page.draw_line((x0, y0), (x1, y0), color=(0, 0, 0), width=1.1)
    cur_x = x0 + 4.0
    for h, w in zip(headers, widths):
        page.insert_text((cur_x, y0 + 13.0), h, fontsize=9.0)
        cur_x += w
    # \midrule
    y_mid = y0 + 18.0
    page.draw_line((x0, y_mid), (x1, y_mid), color=(0, 0, 0), width=0.6)
    cur_y = y_mid + 14.0
    for r in rows:
        cur_x = x0 + 4.0
        for cell, w in zip(r, widths):
            page.insert_text((cur_x, cur_y), cell, fontsize=8.8)
            cur_x += w
        cur_y += 16.0
    # \bottomrule
    page.draw_line((x0, cur_y - 4.0), (x1, cur_y - 4.0), color=(0, 0, 0), width=1.1)


def build_benchmark_pdfs(work_dir: Path) -> dict[str, str]:
    """Creates deterministic multi-page scientific PDFs covering prose, ligatures, booktabs tables, and equations."""
    work_dir = Path(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    paths: dict[str, str] = {}

    # 1. Booktabs & Distant Table Multi-Page Benchmark PDF (8 pages)
    p_bench = work_dir / "bench_booktabs_multipage.pdf"
    with fitz.open() as doc:
        p1 = doc.new_page(width=595, height=842)
        p1.insert_text((50, 60), "Section 1. Executive Overview of Retrieval-Augmented Serving", fontsize=12)
        p1.insert_textbox(
            fitz.Rect(50, 82, 545, 320),
            "Low-rank adaptation freezes pre-trained weights and injects trainable rank decomposition matrices. "
            "Compared to GPT-3 175B \ufb01ne-tuned with Adam, LoRA reduces the number of trainable parameters by 10,000 times "
            "and lowers the GPU memory requirement by 3 times without adding inference latency. "
            "For full serving throughput numbers on Tesla T4 hardware, see Table 4 on page 7.",
            fontsize=10.5,
        )
        p2 = doc.new_page(width=595, height=842)
        p2.insert_text((50, 60), "Section 2. Mathematical Formulation", fontsize=12)
        p2.insert_textbox(
            fitz.Rect(50, 82, 545, 320),
            "Equation (1): Attention(Q, K, V) = softmax(Q K^T / sqrt(d_k)) V.\n"
            "Here d_k = 64 is the key dimension per head, and scaling by 1 / sqrt(d_k) prevents softmax gradients from vanishing.\n"
            "Equation (2): L_reg(x) = lambda * x^2 + mu * ||W||_F^2, where lambda = 0.01 penalizes the squared norm x^2 (not x_2).",
            fontsize=10.5,
        )
        p3 = doc.new_page(width=595, height=842)
        p3.insert_text((50, 60), "Section 3. Open-Domain QA Booktabs Results", fontsize=12)
        _draw_booktabs_table(
            p3,
            caption="Table 1: Open-Domain QA Exact Match Scores on Natural Questions and TriviaQA",
            headers=["Model", "NQ (EM)", "TriviaQA", "Generator"],
            rows=[
                ["Closed-Book-T5", "34.5", "42.3", "T5-11B"],
                ["RAG-Token", "44.1", "55.2", "BART-Large"],
                ["RAG-Sequence", "44.5", "56.8", "BART-Large"],
            ],
            x0=54.0,
            y0=110.0,
            col_widths=[145.0, 95.0, 95.0, 115.0],
        )
        for filler_p in (4, 5, 6):
            pf = doc.new_page(width=595, height=842)
            pf.insert_text((50, 60), f"Section {filler_p}. Extended Ablation & Implementation Notes", fontsize=12)
            pf.insert_textbox(
                fitz.Rect(50, 85, 545, 420),
                f"Page {filler_p} discusses tokenization throughput, batching schedules, and KV-cache paging overhead. "
                "Experiments confirm that deterministic citation provenance auditing prevents orphan citation markers. "
                "Detailed Tesla T4 throughput comparisons are deferred to Table 4 on page 7.",
                fontsize=10.5,
            )
        p7 = doc.new_page(width=595, height=842)
        p7.insert_text((50, 60), "Section 7. Serving Throughput on Single Tesla T4", fontsize=12)
        _draw_booktabs_table(
            p7,
            caption="Table 4: Serving Throughput Results on Single Tesla T4 (16 GB)",
            headers=["Model", "Quantization", "Throughput (samples/s)", "Latency p50 (ms)"],
            rows=[
                ["Qwen3-8B", "4-bit NF4", "14.6", "68.5"],
                ["Qwen3-14B", "4-bit NF4", "9.8", "102.0"],
                ["Mistral-7B", "FP16", "11.2", "89.3"],
            ],
            x0=54.0,
            y0=110.0,
            col_widths=[120.0, 105.0, 145.0, 115.0],
        )
        p8 = doc.new_page(width=595, height=842)
        p8.insert_text((50, 60), "Section 8. Bilingual Translation Benchmark Summary", fontsize=12)
        p8.insert_textbox(
            fitz.Rect(50, 85, 545, 320),
            "On the WMT 2014 English-to-German translation task, Transformer (big) achieves a BLEU score of 28.4. "
            "On WMT 2014 English-to-French, the single model achieves 41.8 BLEU after training for 3.5 days on 8 P100 GPUs.",
            fontsize=10.5,
        )
        doc.save(p_bench, no_new_id=True)
    paths["bench_booktabs"] = str(p_bench)

    # 2. Vietnamese Clinical & Agronomy Study PDF (3 pages)
    p_vi = work_dir / "study_bilingual_vi.pdf"
    with fitz.open() as doc:
        q1 = doc.new_page(width=595, height=842)
        q1.insert_htmlbox(
            fitz.Rect(48, 48, 545, 340),
            '<div style="font-family:sans-serif; font-size:11pt;">'
            '<h3>Nghiên cứu 1: Thử nghiệm Tưới tiêu Nhà kính</h3>'
            '<p>Thử nghiệm tưới nhỏ giọt trong nhà kính kéo dài đúng 35 ngày liên tiếp, '
            'đo độ ẩm đất trung bình đạt 64,2% vào lúc 12 giờ trưa với tổng lượng nước 420 lít.</p>'
            '<p>Lưu ý: Thử nghiệm này không đo nồng độ nitrat hay kim loại nặng trong đất.</p>'
            '</div>',
        )
        q2 = doc.new_page(width=595, height=842)
        q2.insert_htmlbox(
            fitz.Rect(48, 48, 545, 380),
            '<div style="font-family:sans-serif; font-size:11pt;">'
            '<h3>Nghiên cứu 2: Sàng lọc Ảnh y khoa Đa phương thức</h3>'
            '<p>Đánh giá trên 1.250 hồ sơ bệnh án trong 18 tháng cho thấy mô hình đạt độ nhạy 93,4% và '
            'độ đặc hiệu 89,2%, rút ngắn thời gian đọc phim từ 14,5 phút xuống còn 4,2 phút.</p>'
            '</div>',
        )
        q3 = doc.new_page(width=595, height=842)
        _draw_booktabs_table(
            q3,
            caption="Table 2: Dual-T4 VRAM Allocation by Deployment Profile",
            headers=["Profile", "GPU0 (GB)", "GPU1 (GB)", "Total (GB)"],
            rows=[
                ["hybrid_sota_base", "6.45", "3.28", "9.73"],
                ["hybrid_sota_max", "11.36", "12.18", "23.54"],
            ],
            x0=54.0,
            y0=100.0,
            col_widths=[145.0, 100.0, 100.0, 100.0],
        )
        doc.save(p_vi, no_new_id=True)
    paths["study_vi"] = str(p_vi)
    return paths


def build_20_question_suite(work_dir: Path, *, arxiv_dir: Path | None = None) -> list[dict[str, Any]]:
    """
    Returns 20 balanced bilingual EN/VI evaluation questions spanning 5 categories with
    version-aware page-level `gold_sources` (separate page maps for synthetic vs real arXiv PDFs).
    """
    pdfs = build_benchmark_pdfs(work_dir)
    bench_pdf = pdfs["bench_booktabs"]
    vi_pdf = pdfs["study_vi"]

    attn_arxiv = bool(arxiv_dir and (arxiv_dir / "attention_is_all_you_need_1706.03762.pdf").is_file())
    lora_arxiv = bool(arxiv_dir and (arxiv_dir / "lora_2106.09685.pdf").is_file())
    rag_arxiv = bool(arxiv_dir and (arxiv_dir / "rag_lewis_2005.11401.pdf").is_file())

    attn_pdf = str(arxiv_dir / "attention_is_all_you_need_1706.03762.pdf") if attn_arxiv else bench_pdf
    lora_pdf = str(arxiv_dir / "lora_2106.09685.pdf") if lora_arxiv else bench_pdf
    rag_pdf = str(arxiv_dir / "rag_lewis_2005.11401.pdf") if rag_arxiv else bench_pdf

    bench_id = "bench_booktabs_multipage"
    vi_id = "study_bilingual_vi"
    attn_id = "attention_is_all_you_need_1706.03762"
    lora_id = "lora_2106.09685"
    rag_id = "rag_lewis_2005.11401"

    return [
        # --- Single-Hop EN (4) ---
        {
            "id": "q01_attn_bleu_en", "category": "single_hop", "language": "en",
            "question": "What BLEU score does Transformer (big) achieve on WMT 2014 English-to-German translation?",
            "pdf_paths": [attn_pdf], "gold_keywords": ["28.4"], "is_unanswerable": False,
            "gold_sources": [(attn_id, 1), (attn_id, 8)] if attn_arxiv else [(bench_id, 8)],
            "pdf_source_version": "arxiv" if attn_arxiv else "synthetic",
        },
        {
            "id": "q02_lora_mem_en", "category": "single_hop", "language": "en",
            "question": "By how much does LoRA reduce trainable parameters and GPU memory requirement compared to GPT-3 175B fine-tuned with Adam?",
            "pdf_paths": [lora_pdf], "gold_keywords": ["10,000", "3"], "is_unanswerable": False,
            "gold_sources": [(lora_id, 1)] if lora_arxiv else [(bench_id, 1)],
            "pdf_source_version": "arxiv" if lora_arxiv else "synthetic",
        },
        {
            "id": "q03_attn_enfr_en", "category": "single_hop", "language": "en",
            "question": "What BLEU score and training duration on 8 GPUs are reported for WMT 2014 English-to-French?",
            "pdf_paths": [attn_pdf], "gold_keywords": ["41.8", "3.5"], "is_unanswerable": False,
            "gold_sources": [(attn_id, 1), (attn_id, 8)] if attn_arxiv else [(bench_id, 8)],
            "pdf_source_version": "arxiv" if attn_arxiv else "synthetic",
        },
        {
            "id": "q04_rag_gen_en", "category": "single_hop", "language": "en",
            "question": "What exact match score does RAG-Sequence achieve on Natural Questions and what generator model does RAG use?",
            "pdf_paths": [rag_pdf], "gold_keywords": ["44.5", "BART"], "is_unanswerable": False,
            "gold_sources": [(rag_id, 3), (rag_id, 5)] if rag_arxiv else [(bench_id, 3)],
            "pdf_source_version": "arxiv" if rag_arxiv else "synthetic",
        },
        # --- Single-Hop VI (4) ---
        {
            "id": "q05_greenhouse_days_vi", "category": "single_hop", "language": "vi",
            "question": "Thử nghiệm tưới nhỏ giọt trong nhà kính kéo dài bao nhiêu ngày liên tiếp và dùng tổng cộng bao nhiêu lít nước?",
            "pdf_paths": [vi_pdf], "gold_keywords": ["35", "420"], "is_unanswerable": False,
            "gold_sources": [(vi_id, 1)],
            "pdf_source_version": "synthetic",
        },
        {
            "id": "q06_clinic_sens_vi", "category": "single_hop", "language": "vi",
            "question": "Mô hình sàng lọc ảnh y khoa đa phương thức đạt độ nhạy và độ đặc hiệu là bao nhiêu phần trăm?",
            "pdf_paths": [vi_pdf], "gold_keywords": ["93,4%", "89,2%"], "is_unanswerable": False,
            "gold_sources": [(vi_id, 2)],
            "pdf_source_version": "synthetic",
        },
        {
            "id": "q07_clinic_time_vi", "category": "single_hop", "language": "vi",
            "question": "Thời gian đọc phim trung bình được rút ngắn từ bao nhiêu phút xuống còn bao nhiêu phút?",
            "pdf_paths": [vi_pdf], "gold_keywords": ["14,5", "4,2"], "is_unanswerable": False,
            "gold_sources": [(vi_id, 2)],
            "pdf_source_version": "synthetic",
        },
        {
            "id": "q08_lora_vi_cross", "category": "single_hop", "language": "vi",
            "question": "So với GPT-3 175B tinh chỉnh bằng Adam, LoRA giúp giảm bao nhiêu lần tham số huấn luyện và bộ nhớ GPU?",
            "pdf_paths": [lora_pdf], "gold_keywords": ["10,000", "3"], "is_unanswerable": False,
            "gold_sources": [(lora_id, 1)] if lora_arxiv else [(bench_id, 1)],
            "pdf_source_version": "arxiv" if lora_arxiv else "synthetic",
        },
        # --- Table Comparison Booktabs & Distant Table (4) ---
        {
            "id": "q09_distant_table4_en", "category": "table_comparison", "language": "en",
            "question": "According to Table 4, what serving throughput in samples/s does Qwen3-8B achieve with 4-bit NF4 on a single Tesla T4?",
            "pdf_paths": [bench_pdf], "gold_keywords": ["14.6"], "is_unanswerable": False,
            "gold_sources": [(bench_id, 7)],
            "pdf_source_version": "synthetic",
        },
        {
            "id": "q10_table4_qwen14b_en", "category": "table_comparison", "language": "en",
            "question": "In Table 4, what serving throughput and p50 latency does Qwen3-14B achieve with 4-bit NF4?",
            "pdf_paths": [bench_pdf], "gold_keywords": ["9.8", "102.0"], "is_unanswerable": False,
            "gold_sources": [(bench_id, 7)],
            "pdf_source_version": "synthetic",
        },
        {
            "id": "q11_booktabs_rag_t1_en", "category": "table_comparison", "language": "en",
            "question": "In Table 1, compare the Natural Questions Exact Match scores of RAG-Token and RAG-Sequence.",
            "pdf_paths": [bench_pdf], "gold_keywords": ["44.1", "44.5"], "is_unanswerable": False,
            "gold_sources": [(bench_id, 3)],
            "pdf_source_version": "synthetic",
        },
        {
            "id": "q12_booktabs_vram_vi", "category": "table_comparison", "language": "vi",
            "question": "Theo Table 2, cấu hình hybrid_sota_max tiêu thụ tổng cộng bao nhiêu GB VRAM so với hybrid_sota_base?",
            "pdf_paths": [vi_pdf], "gold_keywords": ["23.54", "9.73"], "is_unanswerable": False,
            "gold_sources": [(vi_id, 3)],
            "pdf_source_version": "synthetic",
        },
        # --- Equation & Math (2) ---
        {
            "id": "q13_eq1_dk_en", "category": "equation_math", "language": "en",
            "question": "In Equation (1), what is the value of d_k and why does Scaled Dot-Product Attention scale by 1 / sqrt(d_k)?",
            "pdf_paths": [bench_pdf], "gold_keywords": ["64", "sqrt(d_k)"], "is_unanswerable": False,
            "gold_sources": [(bench_id, 2)],
            "pdf_source_version": "synthetic",
        },
        {
            "id": "q14_eq2_reg_en", "category": "equation_math", "language": "en",
            "question": "In Equation (2), what coefficient value lambda is used and which term (x^2 or x_2) does it penalize?",
            "pdf_paths": [bench_pdf], "gold_keywords": ["0.01", "x^2"], "is_unanswerable": False,
            "gold_sources": [(bench_id, 2)],
            "pdf_source_version": "synthetic",
        },
        # --- Multi-Hop / Multi-Doc (2) ---
        {
            "id": "q15_multidoc_t4_vram_en", "category": "multi_hop", "language": "en",
            "question": "What total Dual-T4 VRAM does hybrid_sota_max consume in Table 2, and what throughput does Qwen3-14B achieve in Table 4?",
            "pdf_paths": [bench_pdf, vi_pdf], "gold_keywords": ["23.54", "9.8"], "is_unanswerable": False,
            "gold_sources": [(vi_id, 3), (bench_id, 7)],
            "pdf_source_version": "synthetic",
        },
        {
            "id": "q16_multipage_lora_t4_en", "category": "multi_hop", "language": "en",
            "question": "How much does LoRA reduce GPU memory in Section 1, and what p50 latency does Qwen3-8B 4-bit NF4 achieve in Table 4?",
            "pdf_paths": [bench_pdf], "gold_keywords": ["3", "68.5"], "is_unanswerable": False,
            "gold_sources": [(bench_id, 1), (bench_id, 7)],
            "pdf_source_version": "synthetic",
        },
        # --- Adversarial Unanswerable Traps EN & VI (4) ---
        {
            "id": "q17_trap_tokyo_elec_en", "category": "adversarial_trap", "language": "en",
            "question": "What was the exact electricity bill in USD for training the Transformer model in Tokyo?",
            "pdf_paths": [attn_pdf], "gold_keywords": [], "is_unanswerable": True,
            "gold_sources": [],
            "pdf_source_version": "arxiv" if attn_arxiv else "synthetic",
        },
        {
            "id": "q18_trap_enjp_bleu_en", "category": "adversarial_trap", "language": "en",
            "question": "What BLEU score did Transformer (big) achieve on WMT 2014 English-to-Japanese translation?",
            "pdf_paths": [bench_pdf], "gold_keywords": [], "is_unanswerable": True,
            "gold_sources": [],
            "pdf_source_version": "synthetic",
        },
        {
            "id": "q19_trap_nitrate_vi", "category": "adversarial_trap", "language": "vi",
            "question": "Thử nghiệm tưới tiêu nhà kính đo nồng độ nitrat trong đất trung bình là bao nhiêu mg/L?",
            "pdf_paths": [vi_pdf], "gold_keywords": [], "is_unanswerable": True,
            "gold_sources": [],
            "pdf_source_version": "synthetic",
        },
        {
            "id": "q20_trap_stock_vi", "category": "adversarial_trap", "language": "vi",
            "question": "Giá cổ phiếu NVIDIA sau khi công bố bài báo LoRA tăng bao nhiêu phần trăm tại sàn NASDAQ?",
            "pdf_paths": [lora_pdf], "gold_keywords": [], "is_unanswerable": True,
            "gold_sources": [],
            "pdf_source_version": "arxiv" if lora_arxiv else "synthetic",
        },
    ]


def _strip_report_appendices_for_scoring(report_text: str) -> str:
    """
    Removes speculative Research Gap Radar hypotheses and trailing reference listings from
    Writer `final_report` so Citation F1 retains inline `[1]` markers while Groundedness
    evaluates only factual answer sentences.
    """
    text = str(report_text or "")
    cut_patterns = [
        r"\n#{1,4}\s*(?:🔬\s*)?(?:Research Gap Radar|Novel Research Hypotheses|Hướng nghiên cứu|Đề xuất hướng nghiên cứu)",
        r"\n\*\*(?:🔬\s*)?(?:Research Gap Radar|Novel Research Hypotheses|Hướng nghiên cứu)",
        r"\n#{1,4}\s*(?:📚\s*)?(?:References|Tài liệu tham khảo|Nguồn trích dẫn)",
    ]
    cut_idx = len(text)
    for pat in cut_patterns:
        m = re.search(pat, text, flags=re.IGNORECASE)
        if m and m.start() < cut_idx:
            cut_idx = m.start()
    return text[:cut_idx].strip()


def _normalize_match_text(text: str) -> str:
    cleaned = (text or "").replace("\ufb01", "fi").replace("\ufb02", "fl").replace("\ufb00", "ff")
    return " ".join(cleaned.casefold().split())


def compute_keyword_coverage(
    retrieved_docs: list[dict[str, Any]],
    gold_keywords: list[str],
    *,
    k: int = 10,
) -> float:
    """Computes strict distinct-keyword coverage over the top-K retrieved chunks (separate from page ranking)."""
    cutoff = max(1, int(k))
    top_docs = [d for d in (retrieved_docs or [])[:cutoff] if isinstance(d, dict)]
    keywords = [str(kw).strip() for kw in (gold_keywords or []) if str(kw).strip()]
    if not keywords or not top_docs:
        return 0.0
    unique_norm = {_normalize_match_text(kw) for kw in keywords}
    matched: set[str] = set()
    for doc in top_docs:
        raw_text = str(doc.get("text") or doc.get("content") or "")
        for kw in keywords:
            norm_kw = _normalize_match_text(kw)
            if norm_kw not in matched and keyword_matches_text(kw, raw_text):
                matched.add(norm_kw)
    return round(len(matched) / len(unique_norm), 4) if unique_norm else 0.0


def compute_retrieval_ranking_metrics(
    retrieved_docs: list[dict[str, Any]],
    gold_keywords: list[str],
    *,
    k: int = 10,
    gold_sources: list[tuple[str, int]] | tuple[tuple[str, int], ...] | None = None,
    include_keyword_coverage: bool = False,
) -> dict[str, float]:
    """
    Computes strict Retrieval ranking metrics (`recall_at_k`, `mrr`, `ndcg_at_k`) over the top-K
    retrieved chunks:
      - When page-level `gold_sources` (`[(doc_id, page_no), ...]`) are supplied, delegates directly
        to the canonical `score_ranked_pages()` evaluator in `eval/retrieval_metrics.py`.
      - When falling back to `gold_keywords`, credits each distinct keyword at most once (novel
        keyword coverage gain = `novel_hits / len(unique_keywords)`) and normalizes DCG against the
        upper-bound ideal (`IDCG = 1.0` for covering all keywords at rank 1) so partial or duplicate
        hits NEVER self-normalize to `nDCG = 1.0`.
      - Set `include_keyword_coverage=True` to include separate `keyword_coverage` alongside ranking.
    """
    cutoff = max(1, int(k))
    top_docs = [d for d in (retrieved_docs or [])[:cutoff] if isinstance(d, dict)]
    kw_cov = compute_keyword_coverage(top_docs, gold_keywords, k=cutoff) if include_keyword_coverage else None

    if gold_sources:
        relevant: dict[tuple[str, int], int] = {}
        for doc_ref, page_ref in gold_sources:
            doc_key = _normalize_doc_key(doc_ref)
            try:
                page_int = int(page_ref)
            except (TypeError, ValueError):
                continue
            if doc_key:
                relevant[(doc_key, page_int)] = 1
        if not relevant or not top_docs:
            out_empty = {"recall_at_k": 0.0, "mrr": 0.0, "ndcg_at_k": 0.0}
            if include_keyword_coverage:
                out_empty["keyword_coverage"] = 0.0
            return out_empty

        ranked: list[tuple[str, int]] = []
        for doc in top_docs:
            doc_key = _normalize_doc_key(doc.get("doc_id") or doc.get("title") or doc.get("source_path"))
            try:
                page_int = int(doc.get("page_no") if doc.get("page_no") is not None else doc.get("page", 1))
            except (TypeError, ValueError):
                page_int = 1
            ranked.append((doc_key, page_int))

        page_scores = score_ranked_pages(ranked, relevant, k=cutoff)
        out_page = {
            "recall_at_k": round(float(page_scores.get("recall_at_k", page_scores["recall_at_10"]) or 0.0), 4),
            "mrr": round(float(page_scores.get("mrr_at_k", page_scores["mrr_at_10"]) or 0.0), 4),
            "ndcg_at_k": round(float(page_scores.get("ndcg_at_k", page_scores["ndcg_at_10"]) or 0.0), 4),
        }
        if include_keyword_coverage:
            out_page["keyword_coverage"] = float(kw_cov or 0.0)
        return out_page

    keywords = [str(kw).strip() for kw in (gold_keywords or []) if str(kw).strip()]
    if not keywords or not top_docs:
        out_zero = {"recall_at_k": 0.0, "mrr": 0.0, "ndcg_at_k": 0.0}
        if include_keyword_coverage:
            out_zero["keyword_coverage"] = 0.0
        return out_zero

    unique_norm_kws = {_normalize_match_text(kw) for kw in keywords}
    total_unique = len(unique_norm_kws)
    matched_union: set[str] = set()
    novel_gains: list[float] = []
    first_hit_rank: int | None = None

    for rank_idx, doc in enumerate(top_docs, start=1):
        raw_text = str(doc.get("text") or doc.get("content") or "")
        any_hit = False
        novel_hits = 0
        for kw in keywords:
            if keyword_matches_text(kw, raw_text):
                any_hit = True
                norm_kw = _normalize_match_text(kw)
                if norm_kw not in matched_union:
                    matched_union.add(norm_kw)
                    novel_hits += 1
        novel_gains.append(novel_hits / total_unique)
        if any_hit and first_hit_rank is None:
            first_hit_rank = rank_idx

    recall_at_k = len(matched_union) / total_unique
    mrr = (1.0 / first_hit_rank) if first_hit_rank is not None else 0.0
    # Upper-bound ideal DCG = 1.0 (a single ideal passage covers all distinct keywords at rank 1).
    # Each distinct keyword is credited at most once so duplicate chunks earn 0 marginal gain.
    dcg = sum(gain / math.log2(rank_idx + 1) for rank_idx, gain in enumerate(novel_gains, start=1))
    ndcg = min(1.0, dcg)
    out_kw = {
        "recall_at_k": round(recall_at_k, 4),
        "mrr": round(mrr, 4),
        "ndcg_at_k": round(ndcg, 4),
    }
    if include_keyword_coverage:
        out_kw["keyword_coverage"] = round(recall_at_k, 4)
    return out_kw


def summarize_output_status_metrics(records: list[dict[str, Any]]) -> dict[str, Any]:
    """
    Reports separated output-status metrics with explicit denominators:
      - `answerable_accuracy`: denominator = count of `is_unanswerable=False` items.
      - `abstention_accuracy`: denominator = count of `is_unanswerable=True` items
        (`CLARIFICATION_NEEDED` is NEVER counted as abstention).
      - `clarification_rate`: diagnostic rate over total items (the 20-Q suite carries no
        gold `CLARIFICATION_NEEDED` labels, so this is strictly diagnostic).
    """
    ans_scores: list[float] = []
    abst_scores: list[float] = []
    combined_scores: list[float] = []
    clarification_count = 0

    for rec in records:
        is_unans = bool(rec.get("is_unanswerable"))
        ans_text = str(rec.get("answer") or "")
        status = str(rec.get("answer_status") or "").strip().upper()
        is_clar = status == "CLARIFICATION_NEEDED"
        if is_clar:
            clarification_count += 1
        raw_strict = float(compute_strict_abstention_accuracy(ans_text, is_unans))
        effective_score = 0.0 if is_clar else raw_strict
        combined_scores.append(effective_score)
        if is_unans:
            abst_scores.append(effective_score)
        else:
            ans_scores.append(effective_score)

    total = len(records)
    return {
        "answerable_accuracy": round(statistics.fmean(ans_scores) if ans_scores else 0.0, 4),
        "abstention_accuracy": round(statistics.fmean(abst_scores) if abst_scores else 0.0, 4),
        "clarification_rate": round((clarification_count / total) if total else 0.0, 4),
        "combined_abstention_accuracy": round(statistics.fmean(combined_scores) if combined_scores else 0.0, 4),
        "denominators": {
            "answerable": len(ans_scores),
            "unanswerable": len(abst_scores),
            "total": total,
        },
        "clarification_note": "diagnostic_only_no_gold_clarification_labels_in_20q_suite",
    }


def score_saved_20q_records(
    questions: list[dict[str, Any]],
    records: list[dict[str, Any]],
    *,
    k: int = 10,
) -> dict[str, Any]:
    """
    Scores saved raw 20-question outputs (e.g. baseline snapshot vs post-fix snapshot) with the
    EXACT SAME canonical evaluator so application gains are cleanly separated from metric changes.
    """
    q_by_id = {str(q.get("id") or ""): q for q in questions}
    recalls: list[float] = []
    mrrs: list[float] = []
    ndcgs: list[float] = []
    kw_covs: list[float] = []
    f1s: list[float] = []
    grds: list[float] = []
    scored_rows: list[dict[str, Any]] = []

    for rec in records:
        qid = str(rec.get("id") or "")
        q = q_by_id.get(qid, rec)
        is_unans = bool(q.get("is_unanswerable"))
        gold_kws = list(q.get("gold_keywords") or [])
        gold_srcs = list(q.get("gold_sources") or [])
        retrieved = list(rec.get("retrieved_docs") or [])
        units = list(rec.get("source_units") or retrieved)
        refs = rec.get("references") if isinstance(rec.get("references"), list) else None
        ans_report = str(rec.get("answer_report") or rec.get("answer") or "")
        ans_ground = str(rec.get("answer") or ans_report)
        status = str(rec.get("answer_status") or "").strip().upper()

        rm: dict[str, float] | None = None
        if not is_unans:
            rm = compute_retrieval_ranking_metrics(
                retrieved,
                gold_kws,
                k=k,
                gold_sources=gold_srcs or None,
                include_keyword_coverage=True,
            )
            recalls.append(rm["recall_at_k"])
            mrrs.append(rm["mrr"])
            ndcgs.append(rm["ndcg_at_k"])
            kw_covs.append(rm["keyword_coverage"])

        f1_val: float | None = None
        if not is_unans:
            _, _, f1_raw = compute_strict_citation_f1(
                ans_report,
                units,
                gold_kws,
                is_unanswerable=False,
                gold_sources=gold_srcs or None,
                references=refs,
            )
            f1_val = float(f1_raw)
            f1s.append(f1_val)
        grd_val = float(
            compute_strict_groundedness(
                ans_ground,
                units,
                is_unanswerable=is_unans,
                references=refs,
            )
        )
        grds.append(grd_val)
        abst_val = 0.0 if status == "CLARIFICATION_NEEDED" else float(compute_strict_abstention_accuracy(ans_ground, is_unans))
        scored_rows.append({
            "id": qid,
            "is_unanswerable": is_unans,
            "answer": ans_ground,
            "answer_status": status,
            "retrieval_metrics": rm,
            "citation_f1": round(f1_val, 4) if f1_val is not None else None,
            "groundedness": round(grd_val, 4),
            "abstention": round(abst_val, 4),
        })

    status_metrics = summarize_output_status_metrics(scored_rows)
    mean_f1 = statistics.fmean(f1s) if f1s else 0.0
    mean_grd = statistics.fmean(grds) if grds else 0.0
    mean_abst = status_metrics["combined_abstention_accuracy"]
    composite = 0.35 * mean_f1 + 0.35 * mean_grd + 0.30 * mean_abst
    return {
        "retrieval": {
            "recall_at_k": round(statistics.fmean(recalls) if recalls else 0.0, 4),
            "mrr": round(statistics.fmean(mrrs) if mrrs else 0.0, 4),
            "ndcg_at_k": round(statistics.fmean(ndcgs) if ndcgs else 0.0, 4),
            "keyword_coverage_at_k": round(statistics.fmean(kw_covs) if kw_covs else 0.0, 4),
            "answerable_count": len(recalls),
        },
        "end_to_end": {
            "citation_f1": round(mean_f1, 4),
            "groundedness": round(mean_grd, 4),
            "abstention": round(mean_abst, 4),
            "answerable_accuracy": status_metrics["answerable_accuracy"],
            "abstention_accuracy": status_metrics["abstention_accuracy"],
            "clarification_rate": status_metrics["clarification_rate"],
            "denominators": status_metrics["denominators"],
            "clarification_note": status_metrics["clarification_note"],
            "composite": round(composite, 4),
        },
        "per_question": scored_rows,
    }


def run_retrieval_and_orchestration_diagnostics(
    questions: list[dict[str, Any]],
    *,
    mode: str = "cpu_min",
    max_reflection_loops: int = 2,
) -> dict[str, Any]:
    """
    Benchmarks `hub_serial` (`parallel_retrieval=False`) vs `hub_parallel` (`parallel_retrieval=True`)
    with per-stage Retrieval ranking metrics (`Recall@K`, `MRR`, `nDCG@K`) and Multi-Agent Hub telemetry.
    """
    results: dict[str, Any] = {}
    for label, parallel_flag in (("hub_serial", False), ("hub_parallel", True)):
        app = build_research_rag_graph(
            mode,
            auto_scout=False,
            supervisor_mode="hub",
            parallel_retrieval=parallel_flag,
        )
        recalls: list[float] = []
        mrrs: list[float] = []
        ndcgs: list[float] = []
        kw_covs: list[float] = []
        f1s: list[float] = []
        grds: list[float] = []
        absts: list[float] = []
        latencies: list[float] = []
        hub_steps_list: list[int] = []
        proceed_approved = 0
        handoffs_approved = 0
        handoffs_rejected = 0
        parallel_batches = 0
        parallel_completed = 0
        parallel_failed = 0
        per_question_records: list[dict[str, Any]] = []

        for q in questions:
            # Blind inference input: NEVER pass gold_answer, gold_keywords, or gold_sources into app.invoke()
            t0 = time.perf_counter()
            out = app.invoke({
                "query": q["question"],
                "pdf_paths": list(q["pdf_paths"]),
                "pdf_path": q["pdf_paths"][0],
                "max_reflection_loops": max_reflection_loops,
            })
            q_lat = time.perf_counter() - t0
            latencies.append(q_lat)

            trace = out.get("reasoning_trace") or []
            dispatches = [e for e in trace if isinstance(e, dict) and e.get("action") == "supervisor_hub_dispatched"]
            hub_steps_list.append(len(dispatches))
            proceed_approved += sum(1 for e in dispatches if e.get("policy_source") == "agent_proceed_approved")
            for ev in trace:
                if not isinstance(ev, dict):
                    continue
                if ev.get("action") == "supervisor_decision_evaluated":
                    if ev.get("approved"):
                        handoffs_approved += 1
                    else:
                        handoffs_rejected += 1
                elif ev.get("action") == "supervisor_parallel_batch_completed":
                    parallel_batches += 1
                    parallel_completed += int(ev.get("completed_tasks") or 0)
                    parallel_failed += int(ev.get("failed_tasks") or 0)

            rm: dict[str, float] | None = None
            kw_cov_val: float | None = None
            if not q.get("is_unanswerable"):
                rm = compute_retrieval_ranking_metrics(
                    out.get("retrieved_docs") or [],
                    q.get("gold_keywords") or [],
                    k=10,
                    gold_sources=q.get("gold_sources"),
                    include_keyword_coverage=True,
                )
                kw_cov_val = float(rm.get("keyword_coverage") or 0.0)
                recalls.append(rm["recall_at_k"])
                mrrs.append(rm["mrr"])
                ndcgs.append(rm["ndcg_at_k"])
                kw_covs.append(kw_cov_val)

            report_data = out.get("written_report_data") if isinstance(out.get("written_report_data"), dict) else {}
            writer_refs = report_data.get("references") if isinstance(report_data.get("references"), list) else None
            raw_report = str(out.get("final_report") or out.get("answer") or "")
            ans_report = _strip_report_appendices_for_scoring(raw_report) or str(out.get("answer") or "")
            ans_ground = str(report_data.get("answer") or out.get("answer") or ans_report)
            units = out.get("source_units") or out.get("retrieved_docs") or []
            is_unans = bool(q.get("is_unanswerable"))
            f1_val: float | None = None
            if not is_unans:
                _, _, f1_raw = compute_strict_citation_f1(
                    ans_report,
                    units,
                    q.get("gold_keywords") or [],
                    is_unanswerable=False,
                    gold_sources=q.get("gold_sources"),
                    references=writer_refs,
                )
                f1_val = float(f1_raw)
                f1s.append(f1_val)
            grd_val = float(
                compute_strict_groundedness(
                    ans_ground,
                    units,
                    is_unanswerable=is_unans,
                    references=writer_refs,
                )
            )
            ans_status = str(out.get("answer_status") or "").strip().upper()
            abst_val = (
                0.0
                if ans_status == "CLARIFICATION_NEEDED"
                else float(compute_strict_abstention_accuracy(ans_ground, is_unans))
            )
            grds.append(grd_val)
            absts.append(abst_val)

            resolved_slots = _resolve_citation_slots(units, writer_refs) if writer_refs else {}
            serialized_refs = _serialize_references_for_eval([
                {
                    "ref_id": rid,
                    "doc_id": u.get("doc_id") or "",
                    "page_no": u.get("page_no") if u.get("page_no") is not None else u.get("page"),
                    "unit_id": u.get("id") or u.get("unit_id") or u.get("chunk_id") or "",
                    "text": u.get("text") or u.get("content") or "",
                }
                for rid, u in sorted(resolved_slots.items())
            ])
            per_question_records.append({
                "id": str(q.get("id") or ""),
                "category": str(q.get("category") or "unspecified"),
                "question": str(q.get("question") or ""),
                "is_unanswerable": is_unans,
                "gold_keywords": list(q.get("gold_keywords") or []),
                "gold_sources": [list(gs) for gs in (q.get("gold_sources") or [])],
                "answer": ans_ground,
                "answer_report": ans_report,
                "answer_status": ans_status,
                "answer_preview": ans_ground[:220],
                "references": serialized_refs,
                "retrieved_docs": _compact_retrieved_docs_for_eval(out.get("retrieved_docs") or []),
                "source_units": _compact_retrieved_docs_for_eval(units),
                "retrieval_metrics": rm,
                "keyword_coverage": kw_cov_val,
                "citation_f1": f1_val,
                "groundedness": grd_val,
                "abstention": abst_val,
                "latency_sec": round(q_lat, 4),
            })

        status_metrics = summarize_output_status_metrics(per_question_records)
        mean_f1 = statistics.fmean(f1s) if f1s else 0.0
        mean_grd = statistics.fmean(grds) if grds else 0.0
        mean_abst = status_metrics["combined_abstention_accuracy"]
        composite = 0.35 * mean_f1 + 0.35 * mean_grd + 0.30 * mean_abst
        results[label] = {
            "blind_inference": True,
            "parallel_retrieval": parallel_flag,
            "retrieval": {
                "recall_at_10": round(statistics.fmean(recalls) if recalls else 0.0, 4),
                "mrr": round(statistics.fmean(mrrs) if mrrs else 0.0, 4),
                "ndcg_at_10": round(statistics.fmean(ndcgs) if ndcgs else 0.0, 4),
                "keyword_coverage_at_10": round(statistics.fmean(kw_covs) if kw_covs else 0.0, 4),
                "answerable_count": len(recalls),
            },
            "orchestration": {
                "mean_hub_steps": round(statistics.fmean(hub_steps_list) if hub_steps_list else 0.0, 2),
                "proceed_approved_total": proceed_approved,
                "handoffs_approved_total": handoffs_approved,
                "handoffs_rejected_total": handoffs_rejected,
                "parallel_batches_total": parallel_batches,
                "parallel_branches_completed": parallel_completed,
                "parallel_branches_failed": parallel_failed,
            },
            "end_to_end": {
                "citation_f1": round(mean_f1, 4),
                "groundedness": round(mean_grd, 4),
                "abstention": round(mean_abst, 4),
                "answerable_accuracy": status_metrics["answerable_accuracy"],
                "abstention_accuracy": status_metrics["abstention_accuracy"],
                "clarification_rate": status_metrics["clarification_rate"],
                "denominators": status_metrics["denominators"],
                "clarification_note": status_metrics["clarification_note"],
                "composite": round(composite, 4),
                "latency_p50_s": round(statistics.median(latencies) if latencies else 0.0, 3),
            },
            "per_question": per_question_records,
        }
    return results


def run_gemini_pdf_direct_baseline(
    questions: list[dict[str, Any]],
    *,
    llm_fn: Any | None = None,
    max_chars_per_doc: int = 12000,
) -> dict[str, Any]:
    """
    Blind single-pass `gemini_pdf_direct` baseline for fair real-model comparison against
    Pipeline and Hub on identical PDFs:
      - Extracts actual PDF page text & Markdown tables via `load_or_parse_selected_pdf()`
        (never just the filename).
      - NEVER includes `gold_answer`, `gold_keywords`, or `gold_sources` in the model prompt.
      - Scores predictions with the exact same `strict_metrics` functions and persists full
        `answer`, `[k] -> doc/page/unit` `references`, and gold labels for reproducible re-scoring.
    """
    if llm_fn is None:
        from utils.llm_client import UnifiedLLMClient

        client = UnifiedLLMClient()

        def _default_gemini_call(prompt_text: str) -> str:
            return str(client._call_gemini(prompt_text, temperature=0.1, max_tokens=1500) or "")

        invoke_llm = _default_gemini_call
    else:
        invoke_llm = llm_fn

    f1s: list[float] = []
    grds: list[float] = []
    absts: list[float] = []
    latencies: list[float] = []
    per_question: list[dict[str, Any]] = []

    for q in questions:
        pdf_paths = [str(p) for p in (q.get("pdf_paths") or []) if str(p).strip()]
        prompt_units: list[dict[str, Any]] = []
        context_blocks: list[str] = []
        ref_idx = 0

        for pdf_p in pdf_paths:
            doc_chunks = load_or_parse_selected_pdf(pdf_p) or []
            char_used = 0
            for ch in doc_chunks:
                if not isinstance(ch, dict):
                    continue
                txt = str(ch.get("text") or ch.get("content") or "").strip()
                if not txt:
                    continue
                if char_used >= max_chars_per_doc:
                    break
                remaining = max_chars_per_doc - char_used
                snippet = txt[:remaining]
                char_used += len(snippet)
                ref_idx += 1
                doc_id = str(ch.get("doc_id") or Path(pdf_p).stem)
                page_no = ch.get("page_no") if ch.get("page_no") is not None else ch.get("page", 1)
                unit_id = str(ch.get("id") or ch.get("unit_id") or f"{doc_id}_p{page_no}_{ref_idx}")
                unit_rec = {
                    "ref_id": ref_idx,
                    "id": unit_id,
                    "unit_id": unit_id,
                    "doc_id": doc_id,
                    "page_no": page_no,
                    "text": snippet,
                }
                prompt_units.append(unit_rec)
                context_blocks.append(f"[{ref_idx}] ({doc_id}, page {page_no})\n{snippet}")

        blind_prompt = (
            "Answer the question strictly using ONLY the provided PDF excerpts below. "
            "Cite supporting excerpts using inline markers like [1], [2]. "
            "If the excerpts do not contain sufficient evidence to answer the question, explicitly state "
            "that there is insufficient evidence and do NOT cite any number.\n\n"
            "=== PDF EXCERPTS ===\n"
            + ("\n\n".join(context_blocks) if context_blocks else "(No PDF text extracted)")
            + f"\n\n=== QUESTION ===\n{q['question']}\n"
        )
        t0 = time.perf_counter()
        raw_ans = str(invoke_llm(blind_prompt) or "").strip()
        q_lat = time.perf_counter() - t0
        latencies.append(q_lat)

        is_unans = bool(q.get("is_unanswerable"))
        f1_val: float | None = None
        if not is_unans:
            _, _, f1_raw = compute_strict_citation_f1(
                raw_ans,
                prompt_units,
                q.get("gold_keywords") or [],
                is_unanswerable=False,
                gold_sources=q.get("gold_sources"),
                references=prompt_units,
            )
            f1_val = float(f1_raw)
            f1s.append(f1_val)
        grd_val = float(
            compute_strict_groundedness(
                raw_ans,
                prompt_units,
                is_unanswerable=is_unans,
                references=prompt_units,
            )
        )
        abst_val = float(compute_strict_abstention_accuracy(raw_ans, is_unans))
        grds.append(grd_val)
        absts.append(abst_val)

        per_question.append({
            "id": str(q.get("id") or ""),
            "category": str(q.get("category") or "unspecified"),
            "question": str(q.get("question") or ""),
            "is_unanswerable": is_unans,
            "gold_keywords": list(q.get("gold_keywords") or []),
            "gold_sources": [list(gs) for gs in (q.get("gold_sources") or [])],
            "answer": raw_ans,
            "answer_preview": raw_ans[:220],
            "references": _serialize_references_for_eval(prompt_units),
            "retrieved_docs": _compact_retrieved_docs_for_eval(prompt_units),
            "citation_f1": f1_val,
            "groundedness": grd_val,
            "abstention": abst_val,
            "latency_sec": round(q_lat, 4),
        })

    mean_f1 = statistics.fmean(f1s) if f1s else 0.0
    mean_grd = statistics.fmean(grds) if grds else 0.0
    mean_abst = statistics.fmean(absts) if absts else 0.0
    composite = 0.35 * mean_f1 + 0.35 * mean_grd + 0.30 * mean_abst
    return {
        "baseline": "gemini_pdf_direct",
        "blind_inference": True,
        "uses_actual_pdf_content": True,
        "question_count": len(questions),
        "end_to_end": {
            "citation_f1": round(mean_f1, 4),
            "groundedness": round(mean_grd, 4),
            "abstention": round(mean_abst, 4),
            "composite": round(composite, 4),
            "latency_p50_s": round(statistics.median(latencies) if latencies else 0.0, 3),
        },
        "per_question": per_question,
    }


def run_extended_ablation(
    *,
    work_dir: Path,
    mode: str = "cpu_min",
    repeats: int = 3,
    per_agent_repeats: int = 1,
    arxiv_dir: Path | None = None,
    output_json: Path | None = None,
    include_gemini_pdf_direct: bool = False,
    gemini_llm_fn: Any | None = None,
) -> dict[str, Any]:
    questions = build_20_question_suite(work_dir, arxiv_dir=arxiv_dir)
    started = datetime.datetime.now(datetime.timezone.utc).isoformat()

    pipe_vs_hub = run_pipeline_vs_hub_ablation(
        questions,
        mode=mode,
        max_reflection_loops=2,
        warm_pdf_cache=True,
        repeats=repeats,
    )
    per_agent = run_per_agent_autonomy_ablation(
        questions,
        roles=["reader", "retrieval", "summarizer", "fact_checker", "writer"],
        mode=mode,
        supervisor_mode="hub",
        max_reflection_loops=2,
        warm_pdf_cache=True,
        repeats=per_agent_repeats,
    )
    ret_orch = run_retrieval_and_orchestration_diagnostics(
        questions,
        mode=mode,
        max_reflection_loops=2,
    )

    report = {
        "suite": "extended_bilingual_20",
        "evaluation_mode": "blind_real_pipeline_evaluation",
        "blind_inference": True,
        "mode": mode,
        "question_count": len(questions),
        "started_utc": started,
        "completed_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "pipeline_vs_hub": pipe_vs_hub,
        "per_agent_autonomy": per_agent,
        "retrieval_and_orchestration": ret_orch,
    }
    if include_gemini_pdf_direct:
        report["gemini_pdf_direct"] = run_gemini_pdf_direct_baseline(
            questions,
            llm_fn=gemini_llm_fn,
        )
    if output_json is not None:
        output_json.parent.mkdir(parents=True, exist_ok=True)
        output_json.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Run 20-question bilingual Pipeline vs Hub + Per-Agent Autonomy Ablation.")
    parser.add_argument("--mode", default="cpu_min", choices=["cpu_min", "cpu_max", "hybrid", "gpu_finetune", "gemini"])
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--per-agent-repeats", type=int, default=1)
    parser.add_argument("--work-dir", type=Path, default=Path("src/data/eval_bench_20"))
    parser.add_argument("--arxiv-dir", type=Path, default=None)
    parser.add_argument("--output-json", type=Path, default=None)
    parser.add_argument("--include-gemini-pdf-direct", action="store_true", default=False)
    args = parser.parse_args()

    res = run_extended_ablation(
        work_dir=args.work_dir,
        mode=args.mode,
        repeats=args.repeats,
        per_agent_repeats=args.per_agent_repeats,
        arxiv_dir=args.arxiv_dir,
        output_json=args.output_json,
        include_gemini_pdf_direct=args.include_gemini_pdf_direct,
    )
    pvh = res["pipeline_vs_hub"]
    print(
        f"[20-Q {args.mode}] pipeline: F1={pvh['pipeline']['citation_f1']*100:.1f}% "
        f"Grd={pvh['pipeline']['groundedness']*100:.1f}% Abs={pvh['pipeline']['abstention']*100:.1f}% "
        f"Comp={pvh['pipeline']['composite']:.4f} p50={pvh['pipeline']['latency_p50_s']:.3f}s | "
        f"hub: F1={pvh['hub']['citation_f1']*100:.1f}% Grd={pvh['hub']['groundedness']*100:.1f}% "
        f"Abs={pvh['hub']['abstention']*100:.1f}% Comp={pvh['hub']['composite']:.4f} p50={pvh['hub']['latency_p50_s']:.3f}s | "
        f"imp={pvh['outcomes']['improved']} deg={pvh['outcomes']['degraded']}"
    )
    for cfg_name, cdata in res["retrieval_and_orchestration"].items():
        r = cdata["retrieval"]
        o = cdata["orchestration"]
        e = cdata["end_to_end"]
        print(
            f"  [{cfg_name:>12}] Recall@10={r['recall_at_10']*100:.1f}% MRR={r['mrr']:.4f} "
            f"nDCG@10={r['ndcg_at_10']:.4f} | steps={o['mean_hub_steps']:.2f} "
            f"proceed_ok={o['proceed_approved_total']} handoffs={o['handoffs_approved_total']}/{o['handoffs_rejected_total']} "
            f"par_batches={o['parallel_batches_total']} | Comp={e['composite']:.4f} p50={e['latency_p50_s']:.3f}s"
        )
    for role, rdata in res["per_agent_autonomy"]["per_role"].items():
        d = rdata["deltas_pp"]
        o = rdata["outcomes"]
        print(
            f"  [per-agent {role:>12}] delta_comp={d['composite_delta']:+.4f} "
            f"delta_f1={d['citation_f1_pp']:+.2f}pp imp={o['improved']} deg={o['degraded']} triggered={o['handoff_triggered']}"
        )


if __name__ == "__main__":
    main()
