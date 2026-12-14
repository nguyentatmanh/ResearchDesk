"""Deterministic PDF fixture generator for ResearchDesk Motion PR 0–PR 5 tests.

Generates two PDFs sharing identical display name ("Benchmark Study.pdf") in test metadata
but distinct catalog IDs (`doc_a`, `doc_b`):
  - `paper_a.pdf`: 3 pages. Page 2 contains a shared sentence identical to `paper_b.pdf` p.2,
    plus two distinct passages sharing the first 64 characters with different vertical regions.
  - `paper_b.pdf`: 7 pages. Page 2 contains the same shared sentence as `paper_a.pdf` p.2
    plus a unique sentence E2. Page 4 is rotated 90 degrees. Page 7 contains two-column text,
    a display equation block, and a vector figure box.

All text is synthetic and deterministic (zero personal data, zero secrets).
"""

from __future__ import annotations

from pathlib import Path
import fitz  # PyMuPDF


FIXTURE_DIR = Path(__file__).resolve().parents[1] / "fixtures" / "motion"
SHARED_P2_SENTENCE = "The observed latency improved by 24.5% under batch decoding."
SHARED_64_PREFIX = (
    "Evaluation of distributed pipeline throughput under controlled "
)
PAPER_A_PREFIX_PASSAGE_1 = (
    SHARED_64_PREFIX + "load yields 412 queries per second on node cluster Alpha."
)
PAPER_A_PREFIX_PASSAGE_2 = (
    SHARED_64_PREFIX + "load yields 198 queries per second on node cluster Beta."
)
PAPER_B_UNIQUE_P2 = (
    "Document B unique finding: memory footprint dropped to 1.42 GB at batch size 16."
)
PAPER_B_P7_EQUATION = "L(theta) = sum_{i=1}^{N} w_i * ||y_i - f(x_i; theta)||^2 + lambda * ||theta||_2"
PAPER_B_P7_COL1 = "Left column analysis confirms stable convergence after 120 epochs."
PAPER_B_P7_COL2 = "Right column validation reports 94.8% precision on the holdout split."


def generate_motion_test_pdfs(output_dir: Path | None = None) -> dict[str, Path]:
    out_dir = Path(output_dir) if output_dir else FIXTURE_DIR
    out_dir.mkdir(parents=True, exist_ok=True)

    # ---------------- Document A (3 pages) ----------------
    doc_a = fitz.open()
    p1 = doc_a.new_page(width=595, height=842)
    p1.insert_text((56, 72), "Benchmark Study — Corpus A (Synthetic Fixture)", fontsize=15)
    p1.insert_text((56, 110), "Page 1 Overview: Baseline indexing and cache warmup measurements.", fontsize=11)

    p2 = doc_a.new_page(width=595, height=842)
    p2.insert_text((56, 72), "Section 2. Comparative Throughput (Document A)", fontsize=13)
    p2.insert_text((56, 120), SHARED_P2_SENTENCE, fontsize=11)
    p2.insert_textbox(fitz.Rect(56, 175, 530, 235), PAPER_A_PREFIX_PASSAGE_1, fontsize=11)
    p2.insert_textbox(fitz.Rect(56, 285, 530, 345), PAPER_A_PREFIX_PASSAGE_2, fontsize=11)

    p3 = doc_a.new_page(width=595, height=842)
    p3.insert_text((56, 72), "Section 3. Summary Table (Document A)", fontsize=13)
    p3.insert_text((56, 115), "Final aggregate error rate remained below 0.8% across 5 seeds.", fontsize=11)

    path_a = out_dir / "paper_a.pdf"
    doc_a.save(path_a)
    doc_a.close()

    # ---------------- Document B (7 pages, rotated p4, equation + figure + 2-col on p7) ----------------
    doc_b = fitz.open()
    for page_idx in range(1, 8):
        page = doc_b.new_page(width=595, height=842)
        if page_idx == 1:
            page.insert_text((56, 72), "Benchmark Study — Corpus B (Synthetic Fixture)", fontsize=15)
            page.insert_text((56, 110), "Page 1 Introduction: Multi-stage verification protocol.", fontsize=11)
        elif page_idx == 2:
            page.insert_text((56, 72), "Section 2. Comparative Throughput (Document B)", fontsize=13)
            page.insert_text((56, 120), SHARED_P2_SENTENCE, fontsize=11)
            page.insert_textbox(fitz.Rect(56, 180, 530, 240), PAPER_B_UNIQUE_P2, fontsize=11)
        elif page_idx == 4:
            page.insert_text((56, 72), "Section 4. Rotated Landscape Appendix (90 deg)", fontsize=13)
            page.insert_text(
                (56, 140),
                "Rotated page anchor sentence: peak recall reached 96.1% at threshold 0.45.",
                fontsize=11,
            )
            page.set_rotation(90)
        elif page_idx == 7:
            page.insert_text((56, 68), "Section 7. Equations, Figures and Two-Column Findings", fontsize=13)
            # Two-column text blocks
            page.insert_textbox(fitz.Rect(56, 105, 280, 210), PAPER_B_P7_COL1, fontsize=10.5)
            page.insert_textbox(fitz.Rect(310, 105, 535, 210), PAPER_B_P7_COL2, fontsize=10.5)
            # Equation block (known bbox: [70, 250, 520, 310])
            eq_rect = fitz.Rect(70, 250, 520, 310)
            page.draw_rect(eq_rect, color=(0.2, 0.3, 0.6), width=0.8)
            page.insert_textbox(fitz.Rect(80, 265, 510, 302), PAPER_B_P7_EQUATION, fontsize=10.5)
            # Vector chart / figure block (known bbox: [90, 360, 490, 540])
            fig_rect = fitz.Rect(90, 360, 490, 540)
            page.draw_rect(fig_rect, color=(0.15, 0.45, 0.4), width=1.2)
            page.draw_rect(fitz.Rect(130, 460, 180, 520), color=(0.1, 0.4, 0.7), fill=(0.75, 0.87, 0.96))
            page.draw_rect(fitz.Rect(220, 420, 270, 520), color=(0.05, 0.55, 0.45), fill=(0.72, 0.93, 0.88))
            page.draw_rect(fitz.Rect(310, 395, 360, 520), color=(0.8, 0.45, 0.1), fill=(0.98, 0.88, 0.72))
            page.insert_text((105, 382), "Figure 7.1: Verification Accuracy Across Rounds", fontsize=10.5)
        else:
            page.insert_text((56, 72), f"Section {page_idx}. Supplementary Measurements (Document B)", fontsize=13)
            page.insert_text((56, 118), f"Synthetic benchmark page {page_idx} telemetry log.", fontsize=11)

    path_b = out_dir / "paper_b.pdf"
    doc_b.save(path_b)
    doc_b.close()

    return {"doc_a": path_a, "doc_b": path_b}


if __name__ == "__main__":
    paths = generate_motion_test_pdfs()
    for key, p in paths.items():
        print(f"{key}: {p} ({p.stat().st_size} bytes)")
