"""
Interactive Zero-Cost Showcase Demo Builder for ResearchDesk.

Provides:
  1. A deterministic, publication-grade 3-page scientific reference PDF
     (`src/web/assets/demo/vaswani_2017_showcase.pdf`) generated via PyMuPDF (`fitz`)
     with crisp academic typography, vector Figure 1 diagram, display equations,
     and WMT 2014 benchmark table.
  2. Pixel-exact normalized bounding boxes (`[x0/W, y0/H, x1/W, y1/H]`) measured
     directly from the PDF geometry so PDF.js highlights, Agent Theatre cursors,
     and clickable report citations `[1]`-`[5]` align to the exact millimeter.
  3. A complete, read-only 18-event Multi-Agent Showcase payload (`GET /api/demo/showcase`)
     compatible with `motion-session.js`, `motion-playback.js`, `agent-motion.js`,
     and `motion-workspace.js` at $0 GPU cost and 0 LLM API calls.
"""

from __future__ import annotations

import hashlib
import os
from functools import lru_cache
from pathlib import Path
from typing import Any

import fitz

REPO_ROOT = Path(__file__).resolve().parents[2]
DEMO_ASSET_DIR = REPO_ROOT / "src" / "web" / "assets" / "demo"
DEMO_PDF_FILENAME = "Vaswani_2017_Attention_Is_All_You_Need_Showcase.pdf"
DEMO_PDF_PATH = DEMO_ASSET_DIR / "vaswani_2017_showcase.pdf"
DEMO_DOC_ID = "demo_vaswani_2017"
DEMO_SESSION_ID = "demo_showcase_session"
DEMO_RUN_ID = "demo_run_transformer_hybrid"


def _draw_figure1_vector(page: fitz.Page, x0: float, y0: float, w: float, h: float) -> None:
    """Draw a clean vector architectural diagram of Scaled Dot-Product & Multi-Head Attention."""
    # Outer light academic figure frame
    frame = fitz.Rect(x0, y0, x0 + w, y0 + h)
    page.draw_rect(frame, color=(0.78, 0.83, 0.90), fill=(0.975, 0.985, 1.0), width=0.8)

    # Left sub-diagram: Scaled Dot-Product Attention
    lx = x0 + 26
    lw = (w - 64) * 0.46
    page.insert_text((lx + 8, y0 + 18), "Scaled Dot-Product Attention", fontsize=8.5, fontname="hebo", color=(0.11, 0.23, 0.55))

    blocks_left = [
        ("MatMul (Q x K^T)", (0.86, 0.92, 1.0), (0.15, 0.39, 0.92)),
        ("Scale (1 / sqrt(d_k))", (0.93, 0.95, 1.0), (0.23, 0.51, 0.96)),
        ("SoftMax", (0.85, 0.97, 0.91), (0.06, 0.59, 0.42)),
        ("MatMul (Weights x V)", (0.99, 0.94, 0.84), (0.85, 0.47, 0.02)),
    ]
    bw = lw - 16
    bh = 20
    start_y = y0 + 28
    gap = 9
    for idx, (label, fill_c, stroke_c) in enumerate(blocks_left):
        by = start_y + idx * (bh + gap)
        rect = fitz.Rect(lx + 8, by, lx + 8 + bw, by + bh)
        page.draw_rect(rect, color=stroke_c, fill=fill_c, width=0.9)
        page.insert_textbox(rect + fitz.Rect(0, 4, 0, 0), label, fontsize=7.6, fontname="hebo", align=1, color=(0.08, 0.12, 0.22))
        if idx < len(blocks_left) - 1:
            mx = lx + 8 + bw / 2
            page.draw_line((mx, by + bh), (mx, by + bh + gap), color=(0.35, 0.45, 0.62), width=0.9)

    # Right sub-diagram: Multi-Head Attention (h = 8 parallel heads)
    rx = lx + lw + 18
    rw = (w - 64) * 0.54
    page.insert_text((rx + 18, y0 + 18), "Multi-Head Attention (h = 8 Parallel Heads)", fontsize=8.5, fontname="hebo", color=(0.11, 0.23, 0.55))

    # Linear projections row
    proj_y = y0 + 30
    proj_w = (rw - 24) / 3
    for j, name in enumerate(["Linear (V)", "Linear (K)", "Linear (Q)"]):
        px = rx + 6 + j * (proj_w + 6)
        r = fitz.Rect(px, proj_y, px + proj_w, proj_y + 18)
        page.draw_rect(r, color=(0.39, 0.45, 0.55), fill=(0.94, 0.96, 0.98), width=0.8)
        page.insert_textbox(r + fitz.Rect(0, 3.5, 0, 0), name, fontsize=7.2, fontname="hebo", align=1, color=(0.12, 0.16, 0.24))

    # Parallel attention stack box
    stack_r = fitz.Rect(rx + 12, y0 + 58, rx + rw - 12, y0 + 84)
    page.draw_rect(stack_r, color=(0.49, 0.23, 0.93), fill=(0.95, 0.92, 1.0), width=1.0)
    page.insert_textbox(stack_r + fitz.Rect(0, 6, 0, 0), "8x Parallel Scaled Dot-Product Heads (d_k = d_v = 64)", fontsize=7.5, fontname="hebo", align=1, color=(0.35, 0.13, 0.72))

    # Concat + Output Linear
    concat_r = fitz.Rect(rx + 28, y0 + 95, rx + rw - 28, y0 + 113)
    page.draw_rect(concat_r, color=(0.05, 0.58, 0.53), fill=(0.88, 0.98, 0.96), width=0.9)
    page.insert_textbox(concat_r + fitz.Rect(0, 4, 0, 0), "Concat -> Linear Output Projection (W^O)", fontsize=7.4, fontname="hebo", align=1, color=(0.04, 0.36, 0.33))

    mx_r = rx + rw / 2
    page.draw_line((mx_r, proj_y + 18), (mx_r, y0 + 58), color=(0.35, 0.45, 0.62), width=0.9)
    page.draw_line((mx_r, y0 + 84), (mx_r, y0 + 95), color=(0.35, 0.45, 0.62), width=0.9)

    page.insert_text(
        (x0 + 12, y0 + h - 8),
        "Figure 1: Scaled Dot-Product Attention (left) and Multi-Head Attention with h = 8 parallel subspaces (right).",
        fontsize=7.6,
        fontname="tiit",
        color=(0.30, 0.36, 0.46),
    )


def ensure_showcase_pdf(force_rebuild: bool = False) -> Path:
    """Create the deterministic 3-page academic showcase PDF if missing or rebuilt."""
    DEMO_ASSET_DIR.mkdir(parents=True, exist_ok=True)
    if DEMO_PDF_PATH.is_file() and not force_rebuild:
        return DEMO_PDF_PATH

    doc = fitz.open()
    W, H = 595.0, 842.0  # A4 portrait
    M = 52.0
    CW = W - 2 * M

    def add_header_footer(page: fitz.Page, page_num: int) -> None:
        page.insert_text(
            (M, 30),
            "RESEARCHDESK REFERENCE BRIEF  |  NEURIPS 2017 BENCHMARK STUDY",
            fontsize=7.4,
            fontname="helv",
            color=(0.45, 0.51, 0.60),
        )
        page.draw_line((M, 36), (W - M, 36), color=(0.85, 0.88, 0.93), width=0.6)
        page.draw_line((M, H - 38), (W - M, H - 38), color=(0.85, 0.88, 0.93), width=0.6)
        page.insert_text((M, H - 25), "Vaswani et al. (2017) - Attention Is All You Need (Interactive Showcase Edition)", fontsize=7.5, fontname="helv", color=(0.45, 0.51, 0.60))
        page.insert_text((W - M - 38, H - 25), f"Page {page_num} / 3", fontsize=7.5, fontname="hebo", color=(0.30, 0.38, 0.50))

    # ==================== PAGE 1: TITLE, ABSTRACT & ARCHITECTURE ====================
    p1 = doc.new_page(width=W, height=H)
    add_header_footer(p1, 1)

    p1.insert_textbox(
        fitz.Rect(M, 56, W - M, 108),
        "Attention Is All You Need",
        fontsize=21,
        fontname="tibo",
        align=1,
        color=(0.06, 0.11, 0.24),
    )
    p1.insert_textbox(
        fitz.Rect(M, 92, W - M, 134),
        "Ashish Vaswani, Noam Shazeer, Niki Parmar, Jakob Uszkoreit, Llion Jones,\nAidan N. Gomez, Lukasz Kaiser, Illia Polosukhin  (Google Brain & Google Research)",
        fontsize=9.5,
        fontname="tiro",
        align=1,
        color=(0.28, 0.34, 0.44),
    )

    # Abstract box (E1 exact target)
    abs_rect = fitz.Rect(M + 10, 144, W - M - 10, 268)
    p1.draw_rect(abs_rect, color=(0.82, 0.87, 0.94), fill=(0.97, 0.985, 1.0), width=0.7)
    p1.insert_text((M + 22, 162), "Abstract", fontsize=11, fontname="tibo", color=(0.10, 0.22, 0.52))
    p1.insert_textbox(
        fitz.Rect(M + 22, 170, W - M - 22, 262),
        "The dominant sequence transduction models are based on complex recurrent or convolutional neural networks "
        "that include an encoder and a decoder. We propose a new simple network architecture, the Transformer, "
        "based solely on attention mechanisms, dispensing with recurrence and convolutions entirely. Experiments on "
        "two machine translation tasks show these models to be superior in quality while being more parallelizable "
        "and requiring significantly less time to train.",
        fontsize=9.8,
        fontname="tiro",
        color=(0.10, 0.14, 0.22),
    )

    # Section 1
    p1.insert_text((M, 298), "1. Introduction and Motivation", fontsize=12.5, fontname="tibo", color=(0.08, 0.15, 0.32))
    p1.insert_textbox(
        fitz.Rect(M, 308, W - M, 440),
        "Recurrent neural networks, long short-term memory (LSTM), and gated recurrent units have been firmly "
        "established as state of the art approaches in sequence modeling and language modeling. Recurrent models "
        "typically factor computation along symbol positions of the input and output sequences, generating a "
        "sequence of hidden states h_t as a function of the previous hidden state h_{t-1} and input at position t. "
        "This inherently sequential nature precludes parallelization within training examples, which becomes "
        "critical at longer sequence lengths as memory constraints limit batching across examples.",
        fontsize=10.0,
        fontname="tiro",
        color=(0.12, 0.16, 0.24),
    )

    # Section 2
    p1.insert_text((M, 456), "2. Encoder-Decoder Architecture Overview", fontsize=12.5, fontname="tibo", color=(0.08, 0.15, 0.32))
    p1.insert_textbox(
        fitz.Rect(M, 468, W - M, 610),
        "The Transformer follows an overall encoder-decoder structure using stacked self-attention and point-wise "
        "fully connected layers. The encoder is composed of a stack of N = 6 identical layers, each with two "
        "sub-layers: a multi-head self-attention mechanism and a simple position-wise fully connected feed-forward "
        "network. We employ a residual connection around each of the two sub-layers, followed by layer normalization "
        "LayerNorm(x + Sublayer(x)). To facilitate these residual connections, all sub-layers and embedding layers "
        "produce outputs of dimension d_model = 512 (with inner feed-forward dimensionality d_ff = 2048).",
        fontsize=10.0,
        fontname="tiro",
        color=(0.12, 0.16, 0.24),
    )

    # Positional Encoding note
    p1.insert_text((M, 628), "2.1 Positional Encoding", fontsize=11.0, fontname="tibo", color=(0.12, 0.20, 0.38))
    p1.insert_textbox(
        fitz.Rect(M, 638, W - M, 750),
        "Since our model contains no recurrence and no convolution, in order for the model to make use of the order "
        "of the sequence, we inject information about the relative or absolute position of tokens using sine and "
        "cosine functions of different frequencies: PE(pos, 2i) = sin(pos / 10000^(2i / d_model)) and "
        "PE(pos, 2i+1) = cos(pos / 10000^(2i / d_model)). Sinusoidal encodings allow the model to extrapolate cleanly "
        "to sequence lengths longer than those encountered during training.",
        fontsize=10.0,
        fontname="tiro",
        color=(0.12, 0.16, 0.24),
    )

    # ==================== PAGE 2: ATTENTION EQUATIONS, FIGURE 1 & COMPLEXITY ====================
    p2 = doc.new_page(width=W, height=H)
    add_header_footer(p2, 2)

    p2.insert_text((M, 62), "3. Scaled Dot-Product and Multi-Head Attention", fontsize=12.5, fontname="tibo", color=(0.08, 0.15, 0.32))
    p2.insert_textbox(
        fitz.Rect(M, 74, W - M, 146),
        "An attention function maps a query and a set of key-value pairs to an output, where the query, keys, "
        "values, and output are all vectors. We compute the dot products of the query with all keys, divide each "
        "by sqrt(d_k), and apply a softmax function to obtain the weights on the values.",
        fontsize=10.0,
        fontname="tiro",
        color=(0.12, 0.16, 0.24),
    )

    # Equation (1) callout box (E2 exact target)
    eq1_rect = fitz.Rect(M + 14, 150, W - M - 14, 206)
    p2.draw_rect(eq1_rect, color=(0.76, 0.84, 0.96), fill=(0.965, 0.98, 1.0), width=0.8)
    p2.insert_textbox(
        fitz.Rect(M + 24, 160, W - M - 58, 198),
        "Attention(Q, K, V) = softmax( (Q K^T) / sqrt(d_k) ) V",
        fontsize=11.5,
        fontname="cobo",
        align=1,
        color=(0.07, 0.16, 0.42),
    )
    p2.insert_text((W - M - 40, 180), "(1)", fontsize=10.0, fontname="tiro", color=(0.25, 0.32, 0.45))

    p2.insert_textbox(
        fitz.Rect(M, 214, W - M, 274),
        "Scaling by 1 / sqrt(d_k) counteracts the effect that for large values of d_k, the dot products grow large "
        "in magnitude, pushing the softmax function into regions where it has extremely small gradients.",
        fontsize=9.8,
        fontname="tiro",
        color=(0.12, 0.16, 0.24),
    )

    # Figure 1 vector diagram
    _draw_figure1_vector(p2, M, 280, CW, 146)

    # Multi-Head Attention Equation (2) (E3 exact target)
    p2.insert_text((M, 450), "3.1 Multi-Head Attention Subspaces", fontsize=11.2, fontname="tibo", color=(0.10, 0.20, 0.42))
    eq2_rect = fitz.Rect(M + 14, 460, W - M - 14, 536)
    p2.draw_rect(eq2_rect, color=(0.82, 0.78, 0.96), fill=(0.975, 0.965, 1.0), width=0.8)
    p2.insert_textbox(
        fitz.Rect(M + 24, 469, W - M - 54, 530),
        "MultiHead(Q, K, V) = Concat(head_1, ..., head_h) W^O\nwhere  head_i = Attention(Q W_i^Q, K W_i^K, V W_i^V)\nwith  h = 8 parallel heads,  d_k = d_v = d_model / h = 64",
        fontsize=10.2,
        fontname="cobo",
        align=1,
        color=(0.24, 0.12, 0.52),
    )
    p2.insert_text((W - M - 40, 498), "(2)", fontsize=10.0, fontname="tiro", color=(0.25, 0.32, 0.45))

    # Complexity Table (E4 exact target)
    p2.insert_text((M, 562), "3.2 Computational Complexity per Layer (Self-Attention vs. Recurrence)", fontsize=11.2, fontname="tibo", color=(0.10, 0.20, 0.42))
    comp_rect = fitz.Rect(M, 574, W - M, 706)
    p2.draw_rect(comp_rect, color=(0.76, 0.81, 0.88), fill=(1.0, 1.0, 1.0), width=0.8)
    # Header row
    p2.draw_rect(fitz.Rect(M, 574, W - M, 598), color=(0.76, 0.81, 0.88), fill=(0.93, 0.95, 0.99), width=0.6)
    cols = [M + 10, M + 150, M + 275, M + 382]
    headers = ["Layer Type", "Complexity / Layer", "Sequential Ops", "Max Path Length"]
    for cx, ht in zip(cols, headers):
        p2.insert_text((cx, 590), ht, fontsize=8.8, fontname="hebo", color=(0.08, 0.16, 0.35))
    comp_rows = [
        ("Self-Attention", "O(n^2 . d)", "O(1)", "O(1)"),
        ("Recurrent (RNN/LSTM)", "O(n . d^2)", "O(n)", "O(n)"),
        ("Convolutional (kernel k)", "O(k . n . d^2)", "O(1)", "O(log_k(n))"),
        ("Self-Attention (restricted r)", "O(r . n . d)", "O(1)", "O(n / r)"),
    ]
    for r_idx, row in enumerate(comp_rows):
        ry = 598 + r_idx * 26
        if r_idx == 0:
            p2.draw_rect(fitz.Rect(M + 1, ry, W - M - 1, ry + 26), fill=(0.95, 0.98, 1.0), width=0)
        p2.draw_line((M, ry), (W - M, ry), color=(0.86, 0.89, 0.94), width=0.5)
        for cx, cell in zip(cols, row):
            fn = "hebo" if r_idx == 0 else "helv"
            p2.insert_text((cx, ry + 16), cell, fontsize=8.6, fontname=fn, color=(0.10, 0.14, 0.22))

    p2.insert_textbox(
        fitz.Rect(M, 714, W - M, 780),
        "Self-attention connects all positions with a constant O(1) number of sequentially executed operations, "
        "making it substantially faster than recurrent layers whenever sequence length n is smaller than "
        "representation dimensionality d (e.g., standard sentence pieces with d = 512).",
        fontsize=9.6,
        fontname="tiro",
        color=(0.14, 0.18, 0.26),
    )

    # ==================== PAGE 3: WMT 2014 BENCHMARKS TABLE 1 & CONCLUSION ====================
    p3 = doc.new_page(width=W, height=H)
    add_header_footer(p3, 3)

    p3.insert_text((M, 62), "4. Empirical Results on WMT 2014 Machine Translation", fontsize=12.5, fontname="tibo", color=(0.08, 0.15, 0.32))
    p3.insert_textbox(
        fitz.Rect(M, 74, W - M, 152),
        "On the WMT 2014 English-to-German translation task, the big Transformer model outperforms the best "
        "previously reported models (including ensembles) by more than 2.0 BLEU, establishing a new state-of-the-art "
        "BLEU score of 28.4. On WMT 2014 English-to-French, our big model achieves a BLEU score of 41.8 after "
        "training for 3.5 days on 8 NVIDIA P100 GPUs at a fraction of the training cost of prior architectures.",
        fontsize=10.0,
        fontname="tiro",
        color=(0.12, 0.16, 0.24),
    )

    # Table 1 Benchmark Comparison (E5 exact target)
    p3.insert_text((M, 174), "Table 1: WMT 2014 Translation Quality (BLEU) and Training Cost (FLOPs)", fontsize=10.2, fontname="hebo", color=(0.08, 0.16, 0.35))
    t1_rect = fitz.Rect(M, 184, W - M, 392)
    p3.draw_rect(t1_rect, color=(0.74, 0.80, 0.88), fill=(1.0, 1.0, 1.0), width=0.9)
    p3.draw_rect(fitz.Rect(M, 184, W - M, 210), color=(0.74, 0.80, 0.88), fill=(0.92, 0.95, 0.99), width=0.6)
    t_cols = [M + 10, M + 195, M + 282, M + 370]
    t_heads = ["Model Architecture", "EN-DE BLEU", "EN-FR BLEU", "Training Cost (EN-DE)"]
    for cx, ht in zip(t_cols, t_heads):
        p3.insert_text((cx, 201), ht, fontsize=8.8, fontname="hebo", color=(0.08, 0.16, 0.35))

    bench_rows = [
        ("ByteNet (Kalchbrenner et al.)", "23.75", "-", "-"),
        ("GNMT + RL (Wu et al.)", "24.6", "39.92", "2.3 x 10^19 FLOPs"),
        ("ConvS2S (Gehring et al.)", "25.16", "40.46", "9.6 x 10^18 FLOPs"),
        ("MoE (Shazeer et al.)", "26.03", "40.56", "2.0 x 10^19 FLOPs"),
        ("GNMT + RL Ensemble", "26.30", "41.16", "1.8 x 10^20 FLOPs"),
        ("Transformer (base model)", "27.3", "38.1", "3.3 x 10^18 FLOPs"),
        ("Transformer (big model)", "28.4", "41.8", "2.3 x 10^19 FLOPs (3.5d)"),
    ]
    for r_idx, row in enumerate(bench_rows):
        ry = 210 + r_idx * 26
        if r_idx == len(bench_rows) - 1:
            p3.draw_rect(fitz.Rect(M + 1, ry, W - M - 1, ry + 26), fill=(0.91, 0.96, 1.0), width=0)
        elif r_idx == len(bench_rows) - 2:
            p3.draw_rect(fitz.Rect(M + 1, ry, W - M - 1, ry + 26), fill=(0.965, 0.98, 1.0), width=0)
        p3.draw_line((M, ry), (W - M, ry), color=(0.86, 0.89, 0.94), width=0.5)
        for cx, cell in zip(t_cols, row):
            fn = "hebo" if r_idx == len(bench_rows) - 1 else "helv"
            clr = (0.09, 0.25, 0.65) if r_idx == len(bench_rows) - 1 else (0.12, 0.16, 0.24)
            p3.insert_text((cx, ry + 16), cell, fontsize=8.6, fontname=fn, color=clr)

    # Section 5 Conclusion
    p3.insert_text((M, 426), "5. Conclusion", fontsize=12.5, fontname="tibo", color=(0.08, 0.15, 0.32))
    p3.insert_textbox(
        fitz.Rect(M, 438, W - M, 558),
        "In this work, we presented the Transformer, the first sequence transduction model based entirely on "
        "attention, replacing the recurrent layers most commonly used in encoder-decoder architectures with "
        "multi-headed self-attention. For translation tasks, the Transformer can be trained significantly faster "
        "than architectures based on recurrent or convolutional layers, achieving 28.4 BLEU on WMT 2014 "
        "English-to-German and 41.8 BLEU on English-to-French while generalizing effectively to constituency parsing.",
        fontsize=10.0,
        fontname="tiro",
        color=(0.12, 0.16, 0.24),
    )

    p3.insert_text((M, 578), "Selected References", fontsize=11.0, fontname="tibo", color=(0.10, 0.18, 0.36))
    p3.insert_textbox(
        fitz.Rect(M, 590, W - M, 740),
        "[1] Dzmitry Bahdanau, Kyunghyun Cho, and Yoshua Bengio. Neural machine translation by jointly learning "
        "to align and translate. ICLR, 2015.\n\n"
        "[2] Jonas Gehring, Michael Auli, David Grangier, Denis Yarats, and Yann N. Dauphin. Convolutional sequence "
        "to sequence learning. ICML, 2017.\n\n"
        "[3] Yonghui Wu et al. Google's neural machine translation system: Bridging the gap between human and "
        "machine translation. arXiv:1609.08144, 2016.",
        fontsize=9.2,
        fontname="tiro",
        color=(0.25, 0.30, 0.40),
    )

    doc.save(str(DEMO_PDF_PATH), deflate=True)
    doc.close()
    return DEMO_PDF_PATH


def _measure_norm_bbox(
    page: fitz.Page,
    anchors: list[str],
    fallback_rect: tuple[float, float, float, float],
    clip_rect: tuple[float, float, float, float] | None = None,
) -> list[float]:
    """Find tight union bounding box for anchor phrases on a PDF page, normalized to [0, 1]."""
    pw = float(page.rect.width) or 595.0
    ph = float(page.rect.height) or 842.0
    clip = fitz.Rect(*clip_rect) if clip_rect else None
    rects: list[fitz.Rect] = []
    for phrase in anchors:
        found = page.search_for(phrase, clip=clip)
        if found:
            rects.extend(found)
    if rects:
        u = rects[0]
        for r in rects[1:]:
            u = u | r
        pad_x, pad_y = 6.0, 4.0
        return [
            round(max(0.0, (u.x0 - pad_x) / pw), 4),
            round(max(0.0, (u.y0 - pad_y) / ph), 4),
            round(min(1.0, (u.x1 + pad_x) / pw), 4),
            round(min(1.0, (u.y1 + pad_y) / ph), 4),
        ]
    x0, y0, x1, y1 = fallback_rect
    return [round(x0 / pw, 4), round(y0 / ph, 4), round(x1 / pw, 4), round(y1 / ph, 4)]


@lru_cache(maxsize=1)
def _inspect_showcase_pdf_geometry() -> dict[str, Any]:
    pdf_path = ensure_showcase_pdf()
    raw_bytes = pdf_path.read_bytes()
    sha256 = hashlib.sha256(raw_bytes).hexdigest()
    size_bytes = len(raw_bytes)

    doc = fitz.open(str(pdf_path))
    p1, p2, p3 = doc[0], doc[1], doc[2]
    page_count = len(doc)

    bboxes = {
        "E1": _measure_norm_bbox(
            p1,
            [
                "We propose a new simple network architecture, the Transformer",
                "based solely on attention mechanisms",
                "requiring significantly less time to train.",
            ],
            (74, 170, 520, 260),
            clip_rect=(60, 145, 535, 270),
        ),
        "E2": _measure_norm_bbox(
            p2,
            ["Attention(Q, K, V) = softmax( (Q K^T) / sqrt(d_k) ) V"],
            (66, 150, 529, 206),
            clip_rect=(55, 145, 540, 212),
        ),
        "E3": _measure_norm_bbox(
            p2,
            [
                "MultiHead(Q, K, V) = Concat(head_1, ..., head_h) W^O",
                "h = 8 parallel heads,  d_k = d_v = d_model / h = 64",
            ],
            (66, 460, 529, 536),
            clip_rect=(55, 455, 540, 542),
        ),
        "E4": _measure_norm_bbox(
            p2,
            ["Self-Attention", "O(n^2 . d)", "O(1)", "Recurrent (RNN/LSTM)", "O(n)"],
            (52, 598, 543, 654),
            clip_rect=(50, 595, 545, 656),
        ),
        "E5": _measure_norm_bbox(
            p3,
            ["Transformer (base model)", "27.3", "Transformer (big model)", "28.4", "41.8", "3.5d"],
            (52, 336, 543, 392),
            clip_rect=(50, 334, 545, 395),
        ),
    }
    doc.close()
    return {
        "path": str(pdf_path),
        "sha256": sha256,
        "size": size_bytes,
        "page_count": page_count,
        "bboxes": bboxes,
    }


def build_interactive_showcase_payload() -> dict[str, Any]:
    """
    Build the complete read-only Interactive Showcase Demo payload ($0 GPU, 0 API calls).
    Conforms strictly to `motion-session.js`, `motion-playback.js`, `agent-motion.js`,
    and `app.js` citation/highlight contracts.
    """
    geo = _inspect_showcase_pdf_geometry()
    sha = geo["sha256"]
    bb = geo["bboxes"]

    document_obj = {
        "id": DEMO_DOC_ID,
        "name": DEMO_PDF_FILENAME,
        "title": "Vaswani et al. (2017) — Attention Is All You Need",
        "size": geo["size"],
        "doc_type": "pdf",
        "page_count": geo["page_count"],
        "pages": geo["page_count"],
        "sha256": sha,
        "document_sha256": sha,
        "status": "indexed",
        "is_demo": True,
        "created_at": "2026-12-18T00:00:00Z",
    }

    evidence_items = [
        {
            "id": "E1",
            "evidence_id": "E1",
            "document_id": DEMO_DOC_ID,
            "catalog_id": DEMO_DOC_ID,
            "doc_id": DEMO_DOC_ID,
            "doc_name": DEMO_PDF_FILENAME,
            "filename": DEMO_PDF_FILENAME,
            "document_sha256": sha,
            "sha256": sha,
            "occurrence_id": "occ_demo_e1",
            "source_unit_id": "unit_demo_p1_abs",
            "page": 1,
            "page_no": 1,
            "unit_type": "text",
            "extraction_method": "text",
            "region_verified": True,
            "normalized_bbox": bb["E1"],
            "bbox": bb["E1"],
            "quote": (
                "We propose a new simple network architecture, the Transformer, based solely on attention mechanisms, "
                "dispensing with recurrence and convolutions entirely. Experiments on two machine translation tasks "
                "show these models to be superior in quality while being more parallelizable and requiring significantly less time to train."
            ),
            "verdict": "SUPPORTED",
            "verification_status": "SUPPORTED",
            "nli_score": 0.986,
            "is_cited": True,
            "role": "retrieval",
        },
        {
            "id": "E2",
            "evidence_id": "E2",
            "document_id": DEMO_DOC_ID,
            "catalog_id": DEMO_DOC_ID,
            "doc_id": DEMO_DOC_ID,
            "doc_name": DEMO_PDF_FILENAME,
            "filename": DEMO_PDF_FILENAME,
            "document_sha256": sha,
            "sha256": sha,
            "occurrence_id": "occ_demo_e2",
            "source_unit_id": "unit_demo_p2_eq1",
            "page": 2,
            "page_no": 2,
            "unit_type": "equation",
            "extraction_method": "vision",
            "region_verified": True,
            "normalized_bbox": bb["E2"],
            "bbox": bb["E2"],
            "quote": "$$\\mathrm{Attention}(Q, K, V) = \\mathrm{softmax}\\!\\left(\\frac{QK^\\top}{\\sqrt{d_k}}\\right)V$$",
            "verdict": "SUPPORTED",
            "verification_status": "SUPPORTED",
            "nli_score": 0.992,
            "is_cited": True,
            "role": "reader",
        },
        {
            "id": "E3",
            "evidence_id": "E3",
            "document_id": DEMO_DOC_ID,
            "catalog_id": DEMO_DOC_ID,
            "doc_id": DEMO_DOC_ID,
            "doc_name": DEMO_PDF_FILENAME,
            "filename": DEMO_PDF_FILENAME,
            "document_sha256": sha,
            "sha256": sha,
            "occurrence_id": "occ_demo_e3",
            "source_unit_id": "unit_demo_p2_eq2",
            "page": 2,
            "page_no": 2,
            "unit_type": "equation",
            "extraction_method": "vision",
            "region_verified": True,
            "normalized_bbox": bb["E3"],
            "bbox": bb["E3"],
            "quote": "$$\\mathrm{MultiHead}(Q,K,V) = \\mathrm{Concat}(\\mathrm{head}_1,\\dots,\\mathrm{head}_h)W^O,\\quad h=8,\\; d_k=d_v=64$$",
            "verdict": "SUPPORTED",
            "verification_status": "SUPPORTED",
            "nli_score": 0.989,
            "is_cited": True,
            "role": "reader",
        },
        {
            "id": "E4",
            "evidence_id": "E4",
            "document_id": DEMO_DOC_ID,
            "catalog_id": DEMO_DOC_ID,
            "doc_id": DEMO_DOC_ID,
            "doc_name": DEMO_PDF_FILENAME,
            "filename": DEMO_PDF_FILENAME,
            "document_sha256": sha,
            "sha256": sha,
            "occurrence_id": "occ_demo_e4",
            "source_unit_id": "unit_demo_p2_comp",
            "page": 2,
            "page_no": 2,
            "unit_type": "table",
            "extraction_method": "text",
            "region_verified": True,
            "normalized_bbox": bb["E4"],
            "bbox": bb["E4"],
            "quote": "Self-Attention: Complexity O(n^2 · d), Sequential Ops O(1), Max Path Length O(1) vs. Recurrent (RNN/LSTM): O(n · d^2), Sequential Ops O(n), Max Path Length O(n).",
            "verdict": "SUPPORTED",
            "verification_status": "SUPPORTED",
            "nli_score": 0.974,
            "is_cited": True,
            "role": "retrieval",
        },
        {
            "id": "E5",
            "evidence_id": "E5",
            "document_id": DEMO_DOC_ID,
            "catalog_id": DEMO_DOC_ID,
            "doc_id": DEMO_DOC_ID,
            "doc_name": DEMO_PDF_FILENAME,
            "filename": DEMO_PDF_FILENAME,
            "document_sha256": sha,
            "sha256": sha,
            "occurrence_id": "occ_demo_e5",
            "source_unit_id": "unit_demo_p3_table1",
            "page": 3,
            "page_no": 3,
            "unit_type": "table",
            "extraction_method": "vision",
            "region_verified": True,
            "normalized_bbox": bb["E5"],
            "bbox": bb["E5"],
            "quote": "Transformer (base model): 27.3 EN-DE BLEU / 38.1 EN-FR BLEU (3.3e18 FLOPs). Transformer (big model): 28.4 EN-DE BLEU / 41.8 EN-FR BLEU (2.3e19 FLOPs, 3.5 days on 8 P100 GPUs).",
            "verdict": "SUPPORTED",
            "verification_status": "SUPPORTED",
            "nli_score": 0.994,
            "is_cited": True,
            "role": "reader",
        },
    ]

    citation_references = {
        str(idx + 1): {
            "ref_id": idx + 1,
            "evidence_id": ev["evidence_id"],
            "document_id": DEMO_DOC_ID,
            "catalog_id": DEMO_DOC_ID,
            "filename": DEMO_PDF_FILENAME,
            "document_sha256": sha,
            "occurrence_id": ev["occurrence_id"],
            "source_unit_id": ev["source_unit_id"],
            "page": ev["page"],
            "quote": ev["quote"],
            "unit_type": ev["unit_type"],
            "extraction_method": ev["extraction_method"],
            "region_verified": True,
            "normalized_bbox": ev["normalized_bbox"],
            "bbox": ev["bbox"],
        }
        for idx, ev in enumerate(evidence_items)
    }

    question = (
        "Phân tích cơ chế Scaled Dot-Product Attention, Multi-Head Attention và "
        "đối chiếu kết quả thực nghiệm BLEU trên WMT 2014 của mô hình Transformer."
    )

    answer_md = (
        "## 1. Đột phá kiến trúc của Transformer\n\n"
        "Khác với các mô hình dịch máy chuỗi truyền thống dựa trên mạng hồi quy (RNN/LSTM) hay tích chập (CNN), "
        "**Transformer** loại bỏ hoàn toàn cấu trúc hồi quy và tích chập, dựa 100% vào cơ chế **Self-Attention** "
        "với 6 tầng Encoder–Decoder (`N = 6`, `d_model = 512`, `d_ff = 2048`), cho phép song song hóa triệt để và "
        "rút ngắn đáng kể thời gian huấn luyện [1].\n\n"
        "## 2. Cơ chế Scaled Dot-Product & Multi-Head Attention\n\n"
        "### 2.1 Scaled Dot-Product Attention\n"
        "Tại lõi tính toán, mỗi truy vấn $Q$ được lấy tích vô hướng với toàn bộ khóa $K$, chia cho hệ số chuẩn hóa "
        "$\\sqrt{d_k}$ trước khi qua hàm $\\mathrm{softmax}$ để nhân trọng số với giá trị $V$ [2]:\n\n"
        "$$\\mathrm{Attention}(Q, K, V) = \\mathrm{softmax}\\!\\left(\\frac{QK^\\top}{\\sqrt{d_k}}\\right)V$$\n\n"
        "Hệ số $\\frac{1}{\\sqrt{d_k}}$ giữ vai trò ổn định phương sai: khi $d_k$ lớn, tích vô hướng $QK^\\top$ dễ "
        "đẩy $\\mathrm{softmax}$ vào vùng bão hòa có đạo hàm cực nhỏ [2].\n\n"
        "### 2.2 Multi-Head Attention\n"
        "Thay vì thực hiện một phép chiếu đơn lẻ ở không gian $d_{\\text{model}} = 512$, Transformer chiếu tuyến tính "
        "$Q, K, V$ sang $h = 8$ không gian con độc lập với $d_k = d_v = d_{\\text{model}} / h = 64$, tính song song "
        "rồi ghép nối qua ma trận $W^O$ [3]:\n\n"
        "$$\\mathrm{MultiHead}(Q, K, V) = \\mathrm{Concat}(\\mathrm{head}_1, \\dots, \\mathrm{head}_h)W^O, "
        "\\quad \\mathrm{head}_i = \\mathrm{Attention}(QW_i^Q, KW_i^K, VW_i^V)$$\n\n"
        "## 3. Độ phức tạp tính toán & Kết quả WMT 2014\n\n"
        "So với mạng hồi quy đòi hỏi $O(n)$ bước tuần tự và độ dài đường truyền tối đa $O(n)$, **Self-Attention** "
        "chỉ cần $O(1)$ phép toán tuần tự và kết nối trực tiếp mọi cặp vị trí với độ dài đường đi $O(1)$, đạt chi phí "
        "$O(n^2 \\cdot d)$ mỗi tầng — nhanh hơn RNN ($O(n \\cdot d^2)$) khi độ dài câu $n < d$ [4].\n\n"
        "| Mô hình | WMT14 EN-DE (BLEU) | WMT14 EN-FR (BLEU) | Chi phí huấn luyện (EN-DE) |\n"
        "| :--- | :---: | :---: | :---: |\n"
        "| ByteNet | 23.75 | — | — |\n"
        "| GNMT + RL | 24.60 | 39.92 | $2.3 \\times 10^{19}$ FLOPs |\n"
        "| ConvS2S | 25.16 | 40.46 | $9.6 \\times 10^{18}$ FLOPs |\n"
        "| **Transformer (Base)** | **27.30** | **38.10** | $3.3 \\times 10^{18}$ FLOPs |\n"
        "| **Transformer (Big)** | **28.40** | **41.80** | **$2.3 \\times 10^{19}$ FLOPs (3.5 ngày / 8 P100)** |\n\n"
        "Trên tập chuẩn WMT 2014, **Transformer (Big)** lập kỷ lục mới **28.4 BLEU** (Anh–Đức, vượt toàn bộ mô hình "
        "trước đó kể cả ensemble hơn +2.0 BLEU) và **41.8 BLEU** (Anh–Pháp) chỉ sau 3.5 ngày huấn luyện trên 8 GPU P100 [5].\n\n"
        "## 4. Tóm tắt đối soát NLI (Cross-Family Verification)\n"
        "- **5/5 trích dẫn `[1]–[5]`** đã được đối chiếu khớp chính xác số trang & tọa độ bounding-box trên PDF gốc.\n"
        "- **Kiểm chứng 2 vòng (Cross-Family Escalation):** Fact-Checker (XLM-R Large XNLI FP16) phát hiện biên mờ "
        "ở bảng đa cột (Base `27.3` vs Big `28.4 BLEU`) ở Vòng 1 và tự động chuyển Vòng 2 cho **Qwen3-32B Judge** xác nhận chuẩn **28.4 / 41.8 BLEU** theo Bảng 1 trang 3 [5]."
    )

    t0 = "2026-12-18T11:30:00.000Z"
    def ts(sec: float) -> str:
        whole = int(sec)
        ms = int(round((sec - whole) * 1000))
        return f"2026-12-18T11:30:{whole:02d}.{ms:03d}Z"

    ev_by_id = {e["evidence_id"]: e for e in evidence_items}

    motion_events = [
        {
            "event_id": "demo_ev_01",
            "sequence": 1,
            "run_id": DEMO_RUN_ID,
            "task_id": "t_sup_plan",
            "role": "supervisor",
            "event_type": "run_started",
            "status": "running",
            "round_index": 0,
            "attempt": 1,
            "accepted": True,
            "timestamp": t0,
            "detail": "Supervisor phân rã truy vấn thành 3 nhánh: Kiến trúc lõi, Công thức Attention & Bảng BLEU WMT14.",
            "dispatched_tasks": [{"task_id": "t_scout_1", "role": "scout", "label": "Khảo sát phạm vi PDF"}],
            "next_role": "scout",
        },
        {
            "event_id": "demo_ev_02",
            "sequence": 2,
            "run_id": DEMO_RUN_ID,
            "task_id": "t_scout_1",
            "role": "scout",
            "event_type": "task_started",
            "status": "running",
            "round_index": 0,
            "attempt": 1,
            "accepted": True,
            "timestamp": ts(0.45),
            "detail": "Agent 0 (Scout) quét cấu trúc bài báo Vaswani et al. (2017) — 3 trang, 1 hình vẽ, 2 công thức, 2 bảng.",
        },
        {
            "event_id": "demo_ev_03",
            "sequence": 3,
            "run_id": DEMO_RUN_ID,
            "task_id": "t_scout_1",
            "role": "scout",
            "event_type": "task_completed",
            "status": "completed",
            "round_index": 0,
            "attempt": 1,
            "accepted": True,
            "timestamp": ts(0.95),
            "detail": "Scout chốt phạm vi tài liệu nguồn và chuyển giao cho cụm Retrieval (Qwen3-Embedding-8B + Reranker-4B LoRA).",
            "handoff": {"sender": "scout", "recipient": "retrieval", "accepted": True, "summary": "Scoped 3-page PDF"},
            "dispatched_tasks": [
                {"task_id": "t_ret_p1", "role": "retrieval", "label": "Truy hồi Trang 1 (Abstract)"},
                {"task_id": "t_ret_p2", "role": "retrieval", "label": "Truy hồi Trang 2–3 (Math & WMT14)"},
            ],
        },
        {
            "event_id": "demo_ev_04",
            "sequence": 4,
            "run_id": DEMO_RUN_ID,
            "task_id": "t_ret_p1",
            "role": "retrieval",
            "event_type": "task_started",
            "status": "running",
            "round_index": 0,
            "attempt": 1,
            "accepted": True,
            "timestamp": ts(1.35),
            "detail": "Retrieval (Qwen3-Embedding-8B 4096-d) quét song song Abstract trang 1 và mục Complexity trang 2.",
            "evidence_refs": [{**ev_by_id["E1"], "is_cited": False, "verdict": None}],
        },
        {
            "event_id": "demo_ev_05",
            "sequence": 5,
            "run_id": DEMO_RUN_ID,
            "task_id": "t_ret_p2",
            "role": "retrieval",
            "event_type": "task_started",
            "status": "running",
            "round_index": 0,
            "attempt": 1,
            "accepted": True,
            "timestamp": ts(1.75),
            "detail": "Qwen3-Reranker-4B LoRA BF16 xếp hạng lại các đoạn chứa công thức Scaled Dot-Product & bảng độ phức tạp.",
            "evidence_refs": [{**ev_by_id["E4"], "is_cited": False, "verdict": None}],
        },
        {
            "event_id": "demo_ev_06",
            "sequence": 6,
            "run_id": DEMO_RUN_ID,
            "task_id": "t_ret_p2",
            "role": "retrieval",
            "event_type": "task_completed",
            "status": "completed",
            "round_index": 0,
            "attempt": 1,
            "accepted": True,
            "timestamp": ts(2.25),
            "detail": "Retrieval hoàn tất truy hồi top-k chứng cứ (nDCG@5 = 0.93) và chuyển sang Reader OCR để bóc công thức & bảng.",
            "evidence_refs": [
                {**ev_by_id["E1"], "is_cited": False, "verdict": None},
                {**ev_by_id["E4"], "is_cited": False, "verdict": None},
            ],
            "handoff": {"sender": "retrieval", "recipient": "reader", "accepted": True, "summary": "2 candidate pages -> Reader"},
        },
        {
            "event_id": "demo_ev_07",
            "sequence": 7,
            "run_id": DEMO_RUN_ID,
            "task_id": "t_read_eq",
            "role": "reader",
            "event_type": "task_started",
            "status": "running",
            "round_index": 0,
            "attempt": 1,
            "accepted": True,
            "timestamp": ts(2.65),
            "detail": "Reader OCR định vị công thức toán (1) Scaled Dot-Product Attention & Hình 1 trên trang 2.",
            "evidence_refs": [{**ev_by_id["E2"], "is_cited": False, "verdict": None}],
        },
        {
            "event_id": "demo_ev_08",
            "sequence": 8,
            "run_id": DEMO_RUN_ID,
            "task_id": "t_read_eq",
            "role": "reader",
            "event_type": "task_completed",
            "status": "completed",
            "round_index": 0,
            "attempt": 1,
            "accepted": True,
            "timestamp": ts(3.2),
            "detail": "Reader trích xuất chính xác LaTeX của Equation (1) và Equation (2) Multi-Head Attention (h = 8, d_k = 64).",
            "evidence_refs": [
                {**ev_by_id["E2"], "is_cited": False, "verdict": None},
                {**ev_by_id["E3"], "is_cited": False, "verdict": None},
            ],
        },
        {
            "event_id": "demo_ev_09",
            "sequence": 9,
            "run_id": DEMO_RUN_ID,
            "task_id": "t_read_tbl",
            "role": "reader",
            "event_type": "task_completed",
            "status": "completed",
            "round_index": 0,
            "attempt": 1,
            "accepted": True,
            "timestamp": ts(3.7),
            "detail": "Reader bóc tách trọn vẹn Bảng 1 trang 3: Transformer Base (27.3 / 38.1) & Transformer Big (28.4 / 41.8 BLEU).",
            "evidence_refs": [{**ev_by_id["E5"], "is_cited": False, "verdict": None}],
            "handoff": {"sender": "reader", "recipient": "summarizer", "accepted": True, "summary": "Equations + Table 1 structured"},
        },
        {
            "event_id": "demo_ev_10",
            "sequence": 10,
            "run_id": DEMO_RUN_ID,
            "task_id": "t_sum_1",
            "role": "summarizer",
            "event_type": "task_started",
            "status": "running",
            "round_index": 0,
            "attempt": 1,
            "accepted": True,
            "timestamp": ts(4.1),
            "detail": "Summarizer (Gemini API) tổng hợp 5 luận điểm cốt lõi nối giữa công thức toán học, độ phức tạp O(1) và BLEU.",
        },
        {
            "event_id": "demo_ev_11",
            "sequence": 11,
            "run_id": DEMO_RUN_ID,
            "task_id": "t_sum_1",
            "role": "summarizer",
            "event_type": "task_completed",
            "status": "completed",
            "round_index": 0,
            "attempt": 1,
            "accepted": True,
            "timestamp": ts(4.6),
            "detail": "Summarizer chuyển 5 luận điểm sơ thảo sang Fact-Checker NLI để kiểm chứng chống ảo giác.",
            "handoff": {"sender": "summarizer", "recipient": "fact_checker", "accepted": True, "summary": "5 atomic claims for NLI"},
        },
        {
            "event_id": "demo_ev_12",
            "sequence": 12,
            "run_id": DEMO_RUN_ID,
            "task_id": "t_fc_r1",
            "role": "fact_checker",
            "event_type": "task_started",
            "status": "running",
            "round_index": 0,
            "attempt": 1,
            "accepted": True,
            "timestamp": ts(4.95),
            "detail": "Fact-Checker (XLM-R Large XNLI FP16 — Vòng 1) đối soát từng luận điểm với nguyên văn PDF gốc.",
        },
        {
            "event_id": "demo_ev_13",
            "sequence": 13,
            "run_id": DEMO_RUN_ID,
            "task_id": "t_fc_r1",
            "role": "fact_checker",
            "event_type": "verdict_emitted",
            "status": "running",
            "round_index": 0,
            "attempt": 1,
            "accepted": True,
            "timestamp": ts(5.3),
            "detail": "XLM-R NLI xác nhận 4/4 luận điểm kiến trúc, công thức (1)–(2) và độ phức tạp O(1) đạt SUPPORT (0.97–0.99).",
            "evidence_refs": [ev_by_id["E1"], ev_by_id["E2"], ev_by_id["E3"], ev_by_id["E4"]],
            "claim_verifications": [
                {"claim_id": "c1", "verdict": "SUPPORT", "evidence_results": [{"evidence_id": "E1", "verdict": "SUPPORT", "rationale": "Khớp nguyên văn Abstract trang 1 (0.986)."}]},
                {"claim_id": "c2", "verdict": "SUPPORT", "evidence_results": [{"evidence_id": "E2", "verdict": "SUPPORT", "rationale": "Khớp chính xác Công thức (1) trang 2 (0.992)."}]},
                {"claim_id": "c3", "verdict": "SUPPORT", "evidence_results": [{"evidence_id": "E3", "verdict": "SUPPORT", "rationale": "Khớp Công thức (2) Multi-Head h=8, d_k=64 (0.989)."}]},
                {"claim_id": "c4", "verdict": "SUPPORT", "evidence_results": [{"evidence_id": "E4", "verdict": "SUPPORT", "rationale": "Khớp bảng độ phức tạp O(n^2·d) & O(1) trang 2 (0.974)."}]},
            ],
        },
        {
            "event_id": "demo_ev_14",
            "sequence": 14,
            "run_id": DEMO_RUN_ID,
            "task_id": "t_fc_r1",
            "role": "fact_checker",
            "event_type": "verdict_emitted",
            "status": "running",
            "round_index": 0,
            "attempt": 1,
            "accepted": True,
            "timestamp": ts(5.65),
            "detail": "XLM-R NLI đánh dấu biên mờ (NOT_ENOUGH_INFO) giữa Base 27.3 vs Big 28.4 BLEU -> chuyển Vòng 2 cho Qwen3-32B Cross-Family Judge.",
            "evidence_refs": [{**ev_by_id["E5"], "verdict": "NOT_ENOUGH_INFO", "verification_status": "NOT_ENOUGH_INFO", "nli_score": 0.62}],
            "claim_verifications": [
                {"claim_id": "c5", "verdict": "NOT_ENOUGH_INFO", "evidence_results": [{"evidence_id": "E5", "verdict": "NOT_ENOUGH_INFO", "rationale": "Cần đối chiếu bảng đa cột (Base 27.3 vs Big 28.4 BLEU) qua Qwen3-32B Judge ở Vòng 2."}]},
            ],
        },
        {
            "event_id": "demo_ev_15",
            "sequence": 15,
            "run_id": DEMO_RUN_ID,
            "task_id": "t_fc_r2",
            "role": "fact_checker",
            "event_type": "task_completed",
            "status": "completed",
            "round_index": 1,
            "attempt": 1,
            "accepted": True,
            "timestamp": ts(6.05),
            "detail": "Vòng 2 Cross-Family (Qwen3-32B Judge) hiệu đính chuẩn: Transformer Big = 28.4 (EN-DE) & 41.8 (EN-FR) -> SUPPORT (0.994).",
            "evidence_refs": [ev_by_id["E5"]],
            "claim_verifications": [
                {"claim_id": "c5", "verdict": "SUPPORT", "evidence_results": [{"evidence_id": "E5", "verdict": "SUPPORT", "rationale": "Qwen3-32B xác nhận chuẩn Bảng 1 trang 3: Transformer Big = 28.4 EN-DE & 41.8 EN-FR BLEU."}]},
            ],
            "handoff": {"sender": "fact_checker", "recipient": "writer", "accepted": True, "summary": "5/5 claims grounded"},
        },
        {
            "event_id": "demo_ev_16",
            "sequence": 16,
            "run_id": DEMO_RUN_ID,
            "task_id": "t_write_1",
            "role": "writer",
            "event_type": "task_started",
            "status": "running",
            "round_index": 1,
            "attempt": 1,
            "accepted": True,
            "timestamp": ts(6.3),
            "detail": "Writer (Gemini API) biên soạn báo cáo học thuật chuẩn KaTeX/LaTeX kèm bảng đối chiếu & trích dẫn [1]–[5].",
        },
        {
            "event_id": "demo_ev_17",
            "sequence": 17,
            "run_id": DEMO_RUN_ID,
            "task_id": "t_write_1",
            "role": "writer",
            "event_type": "task_completed",
            "status": "completed",
            "round_index": 1,
            "attempt": 1,
            "accepted": True,
            "timestamp": ts(6.65),
            "detail": "Post-Writer Citation Audit xác nhận 5/5 chỉ số trích dẫn [1]–[5] ánh xạ chuẩn tới tọa độ trang PDF gốc.",
            "evidence_refs": evidence_items,
            "handoff": {"sender": "writer", "recipient": "supervisor", "accepted": True, "summary": "Report verified"},
        },
        {
            "event_id": "demo_ev_18",
            "sequence": 18,
            "run_id": DEMO_RUN_ID,
            "task_id": "t_sup_done",
            "role": "supervisor",
            "event_type": "run_completed",
            "status": "completed",
            "round_index": 1,
            "attempt": 1,
            "accepted": True,
            "timestamp": ts(6.85),
            "detail": "Hoàn tất quy trình 7 tác tử (2 vòng tự phản biện · 5/5 trích dẫn đối soát NLI · 0 ảo giác).",
            "evidence_refs": evidence_items,
        },
    ]

    reasoning_trace = [
        {"agent": "supervisor", "action": "plan_decomposed", "detail": "Phân rã 3 nhánh truy vấn học thuật: Kiến trúc, Toán học & Thực nghiệm WMT14.", "elapsed": 0.4},
        {"agent": "scout", "action": "scope_verified", "detail": "Tuyển chọn nguồn Vaswani_2017_Attention_Is_All_You_Need_Showcase.pdf (3 trang).", "elapsed": 0.9},
        {"agent": "retrieval", "action": "hybrid_retrieval_completed", "detail": "Qwen3-Embedding-8B + Qwen3-Reranker-4B LoRA BF16 truy hồi 5 đoạn chứng cứ chuẩn.", "elapsed": 2.2},
        {"agent": "reader", "action": "hybrid_reading_completed", "detail": "Bóc tách Equation (1), Equation (2) LaTeX & Bảng 1 WMT 2014 kèm bounding-box.", "elapsed": 3.7},
        {"agent": "summarizer", "action": "hybrid_summarization_completed", "detail": "Gemini API tổng hợp 5 luận điểm liên kết lý thuyết độ phức tạp & kết quả thực nghiệm.", "elapsed": 4.6},
        {"agent": "fact_checker", "action": "hybrid_fact_check_completed", "detail": "XLM-R Large XNLI FP16 + Qwen3-32B bắt lỗi số liệu nháp (27.3 -> 28.4 BLEU) ở Vòng 2.", "elapsed": 6.0},
        {"agent": "writer", "action": "hybrid_report_written", "detail": "Biên soạn báo cáo chuẩn KaTeX/LaTeX với 5/5 trích dẫn [1]–[5] khớp tọa độ PDF.", "elapsed": 6.8},
    ]

    verified_claims = [
        {"claim": "Transformer loại bỏ hoàn toàn RNN/CNN, dựa hoàn toàn trên cơ chế Self-Attention.", "verdict": "SUPPORTED", "score": 0.986, "evidence_id": "E1", "page": 1},
        {"claim": "Scaled Dot-Product Attention tính softmax(QK^T / sqrt(d_k)) V để tránh bão hòa gradient.", "verdict": "SUPPORTED", "score": 0.992, "evidence_id": "E2", "page": 2},
        {"claim": "Multi-Head Attention chạy song song h = 8 head với d_k = d_v = 64 rồi chiếu qua W^O.", "verdict": "SUPPORTED", "score": 0.989, "evidence_id": "E3", "page": 2},
        {"claim": "Self-Attention đạt O(1) bước tuần tự và độ dài đường đi O(1) so với O(n) của RNN.", "verdict": "SUPPORTED", "score": 0.974, "evidence_id": "E4", "page": 2},
        {"claim": "Transformer Big đạt 28.4 BLEU (WMT14 EN-DE) và 41.8 BLEU (EN-FR) trong 3.5 ngày trên 8 GPU P100.", "verdict": "SUPPORTED", "score": 0.994, "evidence_id": "E5", "page": 3},
    ]

    run_obj = {
        "id": DEMO_RUN_ID,
        "session_id": DEMO_SESSION_ID,
        "status": "completed",
        "execution_mode": "hybrid",
        "mode": "hybrid",
        "question": question,
        "answer": answer_md,
        "document_id": DEMO_DOC_ID,
        "document_ids": [DEMO_DOC_ID],
        "documents": [document_obj],
        "elapsed_seconds": 6.85,
        "created_at": t0,
        "completed_at": ts(6.85),
        "evidence": evidence_items,
        "evidence_spans": evidence_items,
        "citation_references": citation_references,
        "verified_claims": verified_claims,
        "reasoning_trace": reasoning_trace,
        "nli_summary": {"supported": 5, "contradicted": 0, "not_enough_info": 0, "total": 5, "confidence": 0.987},
        "is_demo": True,
        "live_progress": {
            "run_id": DEMO_RUN_ID,
            "status": "completed",
            "last_sequence": len(motion_events),
            "running_tasks": [],
            "documents": [document_obj],
            "motion_events": motion_events,
            "events": motion_events,
        },
        "result": {
            "answer": answer_md,
            "execution_mode": "hybrid",
            "evidence": evidence_items,
            "evidence_spans": evidence_items,
            "citation_references": citation_references,
            "verified_claims": verified_claims,
            "reasoning_trace": reasoning_trace,
        },
    }

    session_obj = {
        "id": DEMO_SESSION_ID,
        "title": "Demo Tương Tác: Transformer & WMT 2014 (Vaswani 2017)",
        "document_id": DEMO_DOC_ID,
        "created_at": t0,
        "updated_at": ts(6.85),
        "is_demo": True,
    }

    return {
        "status": "ok",
        "zero_cost": True,
        "document": document_obj,
        "session": session_obj,
        "run": run_obj,
    }
