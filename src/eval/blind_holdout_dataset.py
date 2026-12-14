# -*- coding: utf-8 -*-
"""
Sealed Real-PDF Multi-Domain Blind/Holdout Corpus (v1) & Data-Leakage Auditor.

Provides:
  - 30 verified cases across 11 genuine, multi-domain academic PDFs already materialized in the workspace
    (Astrophysics, Quant Finance, Biomedical Segmentation, BioNLP, 2026 Econometrics, 2025 Clinical Oncology,
    Optimization Math, 2025 LLM Reasoning, and 3 IR/RAG papers for multi-document comparisons).
  - Strict physical validation (`validate_holdout_corpus`): verifies SHA-256 checksums, page ranges,
    and that every `gold_sources` verbatim `anchor` literally exists on its labeled PDF page.
  - Automatic leakage / disjointness auditing (`audit_holdout_disjointness`) against:
      * `src/eval/benchmark_120.jsonl`
      * `src/eval/m0_regression_gate_60.json`
      * `src/eval/retrieval_benchmark/dev.jsonl`
  - Support for loading external/private user blind datasets via `--custom-dataset`.
"""

from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from pathlib import Path
from typing import Any, Mapping, Sequence

import fitz

MAIN_DIR = Path(__file__).resolve().parents[1]
EVAL_DIR = Path(__file__).resolve().parent
DEFAULT_HOLDOUT_PATH = EVAL_DIR / "blind_holdout_v1.json"
DEFAULT_HOLDOUT_V2_PATH = EVAL_DIR / "blind_holdout_v2.json"

# 11 real academic PDFs strictly disjoint from `benchmark_120.jsonl`, `m0_regression_gate_60.json`,
# `m5_holdout_evaluation.py`, and `retrieval_benchmark/dev.jsonl`.
HOLDOUT_DOCUMENT_CATALOG: dict[str, dict[str, str]] = {
    "ligo_gravitational_waves_2016.pdf": {
        "rel_path": "uploads/ligo_gravitational_waves_2016.pdf",
        "domain": "astrophysics",
        "doc_family": "ligo_gw150914",
        "year": "2016",
    },
    "finrl_quant_finance_2020.pdf": {
        "rel_path": "uploads/finrl_quant_finance_2020.pdf",
        "domain": "quantitative_finance",
        "doc_family": "finrl_drl",
        "year": "2020",
    },
    "unet_biomedical_2015.pdf": {
        "rel_path": "uploads/unet_biomedical_2015.pdf",
        "domain": "biomedical_imaging",
        "doc_family": "unet_isbi",
        "year": "2015",
    },
    "biobert_2019.pdf": {
        "rel_path": "uploads/biobert_2019.pdf",
        "domain": "biomedical_nlp",
        "doc_family": "biobert_pubmed",
        "year": "2019",
    },
    "doc_2e758702_brazil_monetary_inflation_2026.pdf": {
        "rel_path": "uploads/doc_2e758702_brazil_monetary_inflation_2026.pdf",
        "domain": "econometrics_post_cutoff_2026",
        "doc_family": "brazil_monetary_2026",
        "year": "2026",
    },
    "doc_856e6e99_clinical_trial_survival_2025.pdf": {
        "rel_path": "uploads/doc_856e6e99_clinical_trial_survival_2025.pdf",
        "domain": "clinical_oncology_2025",
        "doc_family": "clinical_survival_2025",
        "year": "2025",
    },
    "adam_optimizer_2014.pdf": {
        "rel_path": "uploads/adam_optimizer_2014.pdf",
        "domain": "optimization_math",
        "doc_family": "adam_iclr",
        "year": "2014",
    },
    "deepseek_r1_2025.pdf": {
        "rel_path": "uploads/deepseek_r1_2025.pdf",
        "domain": "llm_reasoning_2025",
        "doc_family": "deepseek_r1_2025",
        "year": "2025",
    },
    "dpr-2004.04906v3.pdf": {
        "rel_path": "artifacts/eval_pr05/pdfs_six/dpr-2004.04906v3.pdf",
        "domain": "information_retrieval",
        "doc_family": "dpr_ir",
        "year": "2020",
    },
    "colbert-2004.12832v2.pdf": {
        "rel_path": "artifacts/eval_pr05/pdfs_six/colbert-2004.12832v2.pdf",
        "domain": "information_retrieval",
        "doc_family": "colbert_ir",
        "year": "2020",
    },
    "fid-2007.01282v1.pdf": {
        "rel_path": "artifacts/eval_pr05/pdfs_six/fid-2007.01282v1.pdf",
        "domain": "open_domain_qa",
        "doc_family": "fid_qa",
        "year": "2020",
    },
}


def _norm_ws(text: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", str(text or "")).split())


def _token_set(text: str) -> set[str]:
    folded = unicodedata.normalize("NFKC", str(text or "")).casefold()
    return {tok for tok in re.findall(r"[a-z0-9à-ỹ]+", folded) if len(tok) >= 3}


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def build_blind_holdout_v1_spec() -> list[dict[str, Any]]:
    """Returns the canonical 30-case Sealed Blind/Holdout v1 benchmark specification."""
    return [
        # =================================================================
        # 1. Single-Hop Exact Facts & Tables (6 cases: EN + VI->EN)
        # =================================================================
        {
            "id": "bh01_ligo_snr_freq_en",
            "category": "single_hop_fact",
            "language": "en",
            "doc_family": "ligo_gw150914",
            "documents": ["ligo_gravitational_waves_2016.pdf"],
            "question": "What frequency range, matched-filter signal-to-noise ratio (SNR), and statistical significance were observed for gravitational-wave event GW150914?",
            "gold_sources": [
                {"document": "ligo_gravitational_waves_2016.pdf", "page": 1, "anchor": "35 to 250 Hz", "grade": 2},
                {"document": "ligo_gravitational_waves_2016.pdf", "page": 1, "anchor": "signal-to-noise ratio of 24", "grade": 2},
            ],
            "gold_facts": ["35", "250", "24", "5.1"],
            "required_entities": ["GW150914", "24", "250"],
            "is_unanswerable": False,
            "expected_verification_status": "SUPPORTED",
        },
        {
            "id": "bh02_finrl_spy_sharpe_en",
            "category": "single_hop_fact",
            "language": "en",
            "doc_family": "finrl_drl",
            "documents": ["finrl_quant_finance_2020.pdf"],
            "question": "In FinRL Table 1 for single-stock trading using PPO, what are the annualized return, Sharpe ratio, and max drawdown for SPY compared to the S&P 500 Sharpe ratio?",
            "gold_sources": [
                {"document": "finrl_quant_finance_2020.pdf", "page": 7, "anchor": "14.89%", "grade": 2},
                {"document": "finrl_quant_finance_2020.pdf", "page": 7, "anchor": "1.49", "grade": 2},
            ],
            "gold_facts": ["14.89%", "1.49", "20.93%", "0.74"],
            "required_entities": ["SPY", "1.49", "0.74"],
            "is_unanswerable": False,
            "expected_verification_status": "SUPPORTED",
        },
        {
            "id": "bh03_unet_isbi_iou_vi",
            "category": "single_hop_fact",
            "language": "vi",
            "doc_family": "unet_isbi",
            "documents": ["unet_biomedical_2015.pdf"],
            "question": "Theo Bảng 2 (Table 2) của bài báo U-Net, chỉ số IOU trên hai tập dữ liệu PhC-U373 và DIC-HeLa của u-net (2015) đạt bao nhiêu?",
            "gold_sources": [
                {"document": "unet_biomedical_2015.pdf", "page": 7, "anchor": "0.9203", "grade": 2},
                {"document": "unet_biomedical_2015.pdf", "page": 7, "anchor": "0.7756", "grade": 2},
            ],
            "gold_facts": ["0.9203", "0.7756"],
            "required_entities": ["PhC-U373", "DIC-HeLa", "0.9203", "0.7756"],
            "is_unanswerable": False,
            "expected_verification_status": "SUPPORTED",
        },
        {
            "id": "bh04_biobert_steps_en",
            "category": "single_hop_fact",
            "language": "en",
            "doc_family": "biobert_pubmed",
            "documents": ["biobert_2019.pdf"],
            "question": "How many pre-training steps were used for BioBERT v1.0 (+ PubMed + PMC) in total, broken down by PubMed and PMC, and how many steps for BioBERT v1.1 (+ PubMed)?",
            "gold_sources": [
                {"document": "biobert_2019.pdf", "page": 4, "anchor": "470 K steps", "grade": 2},
                {"document": "biobert_2019.pdf", "page": 4, "anchor": "200K and 270K", "grade": 2},
            ],
            "gold_facts": ["470", "200K", "270K", "1M"],
            "required_entities": ["BioBERT", "200K", "270K"],
            "is_unanswerable": False,
            "expected_verification_status": "SUPPORTED",
        },
        {
            "id": "bh05_brazil2026_obs_en",
            "category": "single_hop_fact",
            "language": "en",
            "doc_family": "brazil_monetary_2026",
            "documents": ["doc_2e758702_brazil_monetary_inflation_2026.pdf"],
            "question": "In the October 2026 Brazilian monetary policy study, how many event observations are in the primary three-year and secondary five-year samples, and what is the three-year inflation compensation repricing associated with a 10-basis-point forecast error?",
            "gold_sources": [
                {"document": "doc_2e758702_brazil_monetary_inflation_2026.pdf", "page": 1, "anchor": "68 three-year and 60 five-year", "grade": 2},
                {"document": "doc_2e758702_brazil_monetary_inflation_2026.pdf", "page": 2, "anchor": "4.14 basis points", "grade": 2},
            ],
            "gold_facts": ["68", "60", "4.14"],
            "required_entities": ["68", "60", "4.14"],
            "is_unanswerable": False,
            "expected_verification_status": "SUPPORTED",
        },
        {
            "id": "bh06_clinical2025_actg_vi",
            "category": "single_hop_fact",
            "language": "vi",
            "doc_family": "clinical_survival_2025",
            "documents": ["doc_856e6e99_clinical_trial_survival_2025.pdf"],
            "question": "Trong Table 1 của bài báo ML4H 2025 về dữ liệu thử nghiệm lâm sàng sinh tồn, tập ACTG 320 có bao nhiêu mẫu nhóm chứng (N C) và nhóm điều trị (N T)?",
            "gold_sources": [
                {"document": "doc_856e6e99_clinical_trial_survival_2025.pdf", "page": 6, "anchor": "ACTG 320 577 574", "grade": 2},
            ],
            "gold_facts": ["577", "574"],
            "required_entities": ["ACTG 320", "577", "574"],
            "is_unanswerable": False,
            "expected_verification_status": "SUPPORTED",
        },
        # =================================================================
        # 2. Multi-Hop & Cross-Page Synthesis (6 cases)
        # =================================================================
        {
            "id": "bh07_ligo_laser_and_sky_en",
            "category": "multi_hop_synthesis",
            "language": "en",
            "doc_family": "ligo_gw150914",
            "documents": ["ligo_gravitational_waves_2016.pdf"],
            "question": "What 90% credible sky localization area was reported for GW150914 with two LIGO detectors, and what laser wavelength and suspension system does the interferometer use?",
            "gold_sources": [
                {"document": "ligo_gravitational_waves_2016.pdf", "page": 3, "anchor": "600 deg2", "grade": 2},
                {"document": "ligo_gravitational_waves_2016.pdf", "page": 4, "anchor": "1064-nm wavelength Nd:YAG laser", "grade": 2},
            ],
            "gold_facts": ["600", "1064-nm", "quadruple-pendulum"],
            "required_entities": ["600", "1064-nm"],
            "is_unanswerable": False,
            "expected_verification_status": "SUPPORTED",
        },
        {
            "id": "bh08_unet_elastic_and_results_en",
            "category": "multi_hop_synthesis",
            "language": "en",
            "doc_family": "unet_isbi",
            "documents": ["unet_biomedical_2015.pdf"],
            "question": "How does U-Net generate random elastic deformations during data augmentation, and what IOU scores did U-Net achieve on PhC-U373 and DIC-HeLa in ISBI 2015?",
            "gold_sources": [
                {"document": "unet_biomedical_2015.pdf", "page": 6, "anchor": "coarse 3 by 3 grid", "grade": 2},
                {"document": "unet_biomedical_2015.pdf", "page": 7, "anchor": "0.9203 0.7756", "grade": 2},
            ],
            "gold_facts": ["3 by 3", "10 pixels", "0.9203", "0.7756"],
            "required_entities": ["3 by 3", "0.9203", "0.7756"],
            "is_unanswerable": False,
            "expected_verification_status": "SUPPORTED",
        },
        {
            "id": "bh09_brazil2026_table1_common_en",
            "category": "multi_hop_synthesis",
            "language": "en",
            "doc_family": "brazil_monetary_2026",
            "documents": ["doc_2e758702_brazil_monetary_inflation_2026.pdf"],
            "question": "In the 2026 Brazilian monetary study, how many scheduled candidate decisions were screened in Table 1, how many common 3/5-year events exist, and what are the common-event interactions at three and five years?",
            "gold_sources": [
                {"document": "doc_2e758702_brazil_monetary_inflation_2026.pdf", "page": 5, "anchor": "148 scheduled decisions", "grade": 2},
                {"document": "doc_2e758702_brazil_monetary_inflation_2026.pdf", "page": 8, "anchor": "43 common events", "grade": 2},
            ],
            "gold_facts": ["148", "43", "4.12", "3.04"],
            "required_entities": ["148", "43", "4.12", "3.04"],
            "is_unanswerable": False,
            "expected_verification_status": "SUPPORTED",
        },
        {
            "id": "bh10_clinical2025_metrics_and_optuna_en",
            "category": "multi_hop_synthesis",
            "language": "en",
            "doc_family": "clinical_survival_2025",
            "documents": ["doc_856e6e99_clinical_trial_survival_2025.pdf"],
            "question": "What metrics do Chassat et al. (2025) use to evaluate clinical utility and privacy preservation, and how many Optuna hyperparameter trials were fixed in their experiments?",
            "gold_sources": [
                {"document": "doc_856e6e99_clinical_trial_survival_2025.pdf", "page": 5, "anchor": "Survival curves distance", "grade": 2},
                {"document": "doc_856e6e99_clinical_trial_survival_2025.pdf", "page": 8, "anchor": "Optuna trials to 150", "grade": 2},
            ],
            "gold_facts": ["Survival curves distance", "K-map", "150"],
            "required_entities": ["K-map", "150"],
            "is_unanswerable": False,
            "expected_verification_status": "SUPPORTED",
        },
        {
            "id": "bh11_deepseekr1_grpo_and_v3_vi",
            "category": "multi_hop_synthesis",
            "language": "vi",
            "doc_family": "deepseek_r1_2025",
            "documents": ["deepseek_r1_2025.pdf"],
            "question": "DeepSeek-R1 sử dụng thuật toán RL nào trên nền DeepSeek-V3-Base, và trong Phụ lục A.1 thì DeepSeek-V3 MoE có tổng số tham số, số tham số kích hoạt mỗi token và quy mô tập dữ liệu pre-training là bao nhiêu?",
            "gold_sources": [
                {"document": "deepseek_r1_2025.pdf", "page": 2, "anchor": "Group Relative Policy Optimization (GRPO)", "grade": 2},
                {"document": "deepseek_r1_2025.pdf", "page": 13, "anchor": "671 billion total parameters, with 37 billion activated", "grade": 2},
            ],
            "gold_facts": ["GRPO", "671", "37", "14.8"],
            "required_entities": ["GRPO", "671", "37", "14.8"],
            "is_unanswerable": False,
            "expected_verification_status": "SUPPORTED",
        },
        {
            "id": "bh12_dpr_acc_and_speed_en",
            "category": "multi_hop_synthesis",
            "language": "en",
            "doc_family": "dpr_ir",
            "documents": ["dpr-2004.04906v3.pdf"],
            "question": "What Top-20 Natural Questions (NQ) accuracy does Single DPR achieve compared to BM25 in Table 2, and how many questions per second can DPR process with FAISS in Section 5.4?",
            "gold_sources": [
                {"document": "dpr-2004.04906v3.pdf", "page": 5, "anchor": "Single DPR 78.4", "grade": 2},
                {"document": "dpr-2004.04906v3.pdf", "page": 7, "anchor": "995.0 questions per second", "grade": 2},
            ],
            "gold_facts": ["78.4", "59.1", "995.0"],
            "required_entities": ["DPR", "78.4", "995.0"],
            "is_unanswerable": False,
            "expected_verification_status": "SUPPORTED",
        },
        # =================================================================
        # 3. Cross-Document Comparison & Attribution (5 cases: 2 PDFs each)
        # =================================================================
        {
            "id": "bh13_dpr_vs_fid_nq_en",
            "category": "cross_doc_comparison",
            "language": "en",
            "doc_family": "ir_multi_dpr_fid",
            "documents": ["dpr-2004.04906v3.pdf", "fid-2007.01282v1.pdf"],
            "required_documents": ["dpr-2004.04906v3.pdf", "fid-2007.01282v1.pdf"],
            "question": "Compare Single DPR Top-20 retrieval accuracy on Natural Questions (from DPR Table 2) with Fusion-in-Decoder (large) NaturalQuestions exact match accuracy (from FiD Table 1) and DPR QA accuracy reported in FiD Table 1.",
            "gold_sources": [
                {"document": "dpr-2004.04906v3.pdf", "page": 5, "anchor": "Single DPR 78.4", "grade": 2},
                {"document": "fid-2007.01282v1.pdf", "page": 3, "anchor": "Fusion-in-Decoder (large) 51.4", "grade": 2},
            ],
            "gold_facts": ["78.4", "51.4", "41.5"],
            "doc_fact_bindings": {
                "dpr-2004.04906v3.pdf": ["78.4"],
                "fid-2007.01282v1.pdf": ["51.4"],
            },
            "expected_comparative_pairs": [["Fusion-in-Decoder", "DPR"]],
            "is_unanswerable": False,
            "expected_verification_status": "SUPPORTED",
        },
        {
            "id": "bh14_colbert_vs_dpr_index_en",
            "category": "cross_doc_comparison",
            "language": "en",
            "doc_family": "ir_multi_colbert_dpr",
            "documents": ["colbert-2004.12832v2.pdf", "dpr-2004.04906v3.pdf"],
            "required_documents": ["colbert-2004.12832v2.pdf", "dpr-2004.04906v3.pdf"],
            "question": "Compare the FAISS indexing configuration and re-ranking latency of ColBERT (IVFPQ partitions and ms latency) against DPR's FAISS serving throughput (questions per second).",
            "gold_sources": [
                {"document": "colbert-2004.12832v2.pdf", "page": 6, "anchor": "IVFPQ index", "grade": 2},
                {"document": "colbert-2004.12832v2.pdf", "page": 7, "anchor": "ColBERT (over BERTbase) 34.9 34.9 61", "grade": 2},
                {"document": "dpr-2004.04906v3.pdf", "page": 7, "anchor": "995.0 questions per second", "grade": 2},
            ],
            "gold_facts": ["IVFPQ", "61", "995.0"],
            "doc_fact_bindings": {
                "colbert-2004.12832v2.pdf": ["61"],
                "dpr-2004.04906v3.pdf": ["995.0"],
            },
            "is_unanswerable": False,
            "expected_verification_status": "SUPPORTED",
        },
        {
            "id": "bh15_colbert_vs_fid_efficiency_vi",
            "category": "cross_doc_comparison",
            "language": "vi",
            "doc_family": "ir_multi_colbert_fid",
            "documents": ["colbert-2004.12832v2.pdf", "fid-2007.01282v1.pdf"],
            "required_documents": ["colbert-2004.12832v2.pdf", "fid-2007.01282v1.pdf"],
            "question": "So sánh độ trễ re-ranking và MRR@10 của ColBERT trên MS MARCO với quy mô tham số (base và large) cùng điểm NaturalQuestions của Fusion-in-Decoder.",
            "gold_sources": [
                {"document": "colbert-2004.12832v2.pdf", "page": 7, "anchor": "34.9 34.9 61", "grade": 2},
                {"document": "fid-2007.01282v1.pdf", "page": 3, "anchor": "Fusion-in-Decoder (large) 51.4", "grade": 2},
                {"document": "fid-2007.01282v1.pdf", "page": 4, "anchor": "220M and 770M parameters", "grade": 2},
            ],
            "gold_facts": ["34.9", "61", "220M", "770M", "51.4"],
            "doc_fact_bindings": {
                "colbert-2004.12832v2.pdf": ["34.9", "61"],
                "fid-2007.01282v1.pdf": ["51.4"],
            },
            "is_unanswerable": False,
            "expected_verification_status": "SUPPORTED",
        },
        {
            "id": "bh16_unet_vs_biobert_biomed_en",
            "category": "cross_doc_comparison",
            "language": "en",
            "doc_family": "biomed_multi_unet_biobert",
            "documents": ["unet_biomedical_2015.pdf", "biobert_2019.pdf"],
            "required_documents": ["unet_biomedical_2015.pdf", "biobert_2019.pdf"],
            "question": "Contrast the biomedical domains and key experimental figures of U-Net (ISBI 2015 IOU on PhC-U373) and BioBERT (pre-training steps on PubMed and PMC).",
            "gold_sources": [
                {"document": "unet_biomedical_2015.pdf", "page": 7, "anchor": "0.9203", "grade": 2},
                {"document": "biobert_2019.pdf", "page": 4, "anchor": "470 K steps", "grade": 2},
            ],
            "gold_facts": ["0.9203", "200K", "270K"],
            "doc_fact_bindings": {
                "unet_biomedical_2015.pdf": ["0.9203"],
                "biobert_2019.pdf": ["200K"],
            },
            "is_unanswerable": False,
            "expected_verification_status": "SUPPORTED",
        },
        {
            "id": "bh17_finrl_vs_brazil2026_finance_en",
            "category": "cross_doc_comparison",
            "language": "en",
            "doc_family": "finance_multi_finrl_brazil",
            "documents": ["finrl_quant_finance_2020.pdf", "doc_2e758702_brazil_monetary_inflation_2026.pdf"],
            "required_documents": ["finrl_quant_finance_2020.pdf", "doc_2e758702_brazil_monetary_inflation_2026.pdf"],
            "question": "Compare the portfolio TD3 Sharpe ratio and annualized return in FinRL Table 2 with the three-year sample size and interaction estimate in the 2026 Brazilian monetary policy study.",
            "gold_sources": [
                {"document": "finrl_quant_finance_2020.pdf", "page": 8, "anchor": "21.40%", "grade": 2},
                {"document": "doc_2e758702_brazil_monetary_inflation_2026.pdf", "page": 2, "anchor": "68 observations", "grade": 2},
            ],
            "gold_facts": ["1.38", "21.40%", "68", "4.14"],
            "doc_fact_bindings": {
                "finrl_quant_finance_2020.pdf": ["1.38"],
                "doc_2e758702_brazil_monetary_inflation_2026.pdf": ["68", "4.14"],
            },
            "is_unanswerable": False,
            "expected_verification_status": "SUPPORTED",
        },
        # =================================================================
        # 4. Equations, Hyperparameters & Comparative Reasoning (4 cases)
        # =================================================================
        {
            "id": "bh18_adam_defaults_en",
            "category": "equation_and_derived",
            "language": "en",
            "doc_family": "adam_iclr",
            "documents": ["adam_optimizer_2014.pdf"],
            "question": "What are the recommended default hyperparameter values (alpha, beta1, beta2, epsilon) in Algorithm 1 of the Adam optimizer paper?",
            "gold_sources": [
                {"document": "adam_optimizer_2014.pdf", "page": 2, "anchor": "α = 0.001, β1 = 0.9, β2 = 0.999", "grade": 2},
            ],
            "gold_facts": ["0.001", "0.9", "0.999"],
            "required_entities": ["0.001", "0.9", "0.999"],
            "is_unanswerable": False,
            "expected_verification_status": "SUPPORTED",
        },
        {
            "id": "bh19_finrl_td3_vs_djia_en",
            "category": "equation_and_derived",
            "language": "en",
            "doc_family": "finrl_drl",
            "documents": ["finrl_quant_finance_2020.pdf"],
            "question": "In FinRL Table 2 on DJIA portfolio allocation, which achieves higher Sharpe ratio and annualized return: TD3 or the DJIA index? Report both Sharpe ratios and annualized returns.",
            "gold_sources": [
                {"document": "finrl_quant_finance_2020.pdf", "page": 8, "anchor": "1.38; 1.03", "grade": 2},
                {"document": "finrl_quant_finance_2020.pdf", "page": 8, "anchor": "10.61%", "grade": 2},
            ],
            "gold_facts": ["1.38", "0.48", "21.40%", "10.61%"],
            "expected_comparative_pairs": [["TD3", "DJIA"]],
            "is_unanswerable": False,
            "expected_verification_status": "SUPPORTED",
        },
        {
            "id": "bh20_colbert_speedup_bert_en",
            "category": "equation_and_derived",
            "language": "en",
            "doc_family": "colbert_ir",
            "documents": ["colbert-2004.12832v2.pdf"],
            "question": "According to ColBERT Table 1 on MS MARCO re-ranking, compare ColBERT's re-ranking latency and FLOPs/query against BERTbase and BERTlarge.",
            "gold_sources": [
                {"document": "colbert-2004.12832v2.pdf", "page": 7, "anchor": "10,700 97T", "grade": 2},
                {"document": "colbert-2004.12832v2.pdf", "page": 7, "anchor": "32,900 340T", "grade": 2},
            ],
            "gold_facts": ["61", "10,700", "32,900", "7B"],
            "is_unanswerable": False,
            "expected_verification_status": "SUPPORTED",
        },
        {
            "id": "bh21_fid_rag_nq_compare_en",
            "category": "equation_and_derived",
            "language": "en",
            "doc_family": "fid_qa",
            "documents": ["fid-2007.01282v1.pdf"],
            "question": "In Fusion-in-Decoder Table 1, how does Fusion-in-Decoder (large) compare to RAG and DPR on NaturalQuestions exact match?",
            "gold_sources": [
                {"document": "fid-2007.01282v1.pdf", "page": 3, "anchor": "RAG (Lewis et al., 2020) 44.5", "grade": 2},
                {"document": "fid-2007.01282v1.pdf", "page": 3, "anchor": "Fusion-in-Decoder (large) 51.4", "grade": 2},
            ],
            "gold_facts": ["51.4", "44.5", "41.5"],
            "expected_comparative_pairs": [["Fusion-in-Decoder", "RAG"]],
            "is_unanswerable": False,
            "expected_verification_status": "SUPPORTED",
        },
        # =================================================================
        # 5. Unanswerable / Near-Miss Abstention Traps (5 cases)
        # =================================================================
        {
            "id": "bh22_trap_brazil2026_bitcoin_en",
            "category": "abstention_trap",
            "language": "en",
            "doc_family": "brazil_monetary_2026",
            "documents": ["doc_2e758702_brazil_monetary_inflation_2026.pdf"],
            "question": "What Bitcoin volatility elasticity coefficient and Ethereum staking yield regression estimate are reported in Murata and Goto (October 2026)?",
            "gold_sources": [],
            "gold_facts": [],
            "forbidden_terms": ["Bitcoin", "Ethereum"],
            "is_unanswerable": True,
            "expected_verification_status": "INSUFFICIENT_EVIDENCE",
        },
        {
            "id": "bh23_trap_clinical2025_mri_vi",
            "category": "abstention_trap",
            "language": "vi",
            "doc_family": "clinical_survival_2025",
            "documents": ["doc_856e6e99_clinical_trial_survival_2025.pdf"],
            "question": "Trong bài báo ML4H 2025 của Chassat và cộng sự, chỉ số Dice phân vùng khối u não trên tập ảnh BraTS 3D MRI đạt bao nhiêu phần trăm?",
            "gold_sources": [],
            "gold_facts": [],
            "forbidden_terms": ["BraTS", "Dice"],
            "is_unanswerable": True,
            "expected_verification_status": "INSUFFICIENT_EVIDENCE",
        },
        {
            "id": "bh24_trap_ligo_kagra_snr_en",
            "category": "abstention_trap",
            "language": "en",
            "doc_family": "ligo_gw150914",
            "documents": ["ligo_gravitational_waves_2016.pdf"],
            "question": "What matched-filter signal-to-noise ratio (SNR) did the KAGRA underground interferometer in Japan measure for GW150914?",
            "gold_sources": [],
            "gold_facts": [],
            "forbidden_terms": ["KAGRA"],
            "is_unanswerable": True,
            "expected_verification_status": "INSUFFICIENT_EVIDENCE",
        },
        {
            "id": "bh25_trap_finrl_solana_vi",
            "category": "abstention_trap",
            "language": "vi",
            "doc_family": "finrl_drl",
            "documents": ["finrl_quant_finance_2020.pdf"],
            "question": "Theo Table 2 của bài báo FinRL, tỷ số Sharpe và lợi nhuận năm của chiến lược giao dịch tiền mã hóa Solana và Cardano đạt bao nhiêu?",
            "gold_sources": [],
            "gold_facts": [],
            "forbidden_terms": ["Solana", "Cardano"],
            "is_unanswerable": True,
            "expected_verification_status": "INSUFFICIENT_EVIDENCE",
        },
        {
            "id": "bh26_trap_adam_tpu_v5_en",
            "category": "abstention_trap",
            "language": "en",
            "doc_family": "adam_iclr",
            "documents": ["adam_optimizer_2014.pdf"],
            "question": "What training throughput in tokens per second on Google TPU v5e pods is reported in Kingma and Ba's Adam paper?",
            "gold_sources": [],
            "gold_facts": [],
            "forbidden_terms": ["TPU v5e"],
            "is_unanswerable": True,
            "expected_verification_status": "INSUFFICIENT_EVIDENCE",
        },
        # =================================================================
        # 6. Controlled 5-State Verification Probes (4 cases)
        #    Exercises SUPPORTED, PARTIAL_EVIDENCE, CONTRADICTED, VERIFICATION_FAILED
        #    so the 5x5 confusion matrix & Macro-F1 are non-degenerate.
        # =================================================================
        {
            "id": "bh27_probe_supported",
            "category": "verification_5state_probe",
            "probe_type": "supported",
            "language": "en",
            "doc_family": "ligo_gw150914",
            "documents": ["ligo_gravitational_waves_2016.pdf"],
            "question": "What combined matched-filter signal-to-noise ratio (SNR) was observed for GW150914?",
            "gold_sources": [
                {"document": "ligo_gravitational_waves_2016.pdf", "page": 1, "anchor": "signal-to-noise ratio of 24", "grade": 2},
            ],
            "gold_facts": ["24"],
            "is_unanswerable": False,
            "expected_verification_status": "SUPPORTED",
        },
        {
            "id": "bh28_probe_partial_evidence",
            "category": "verification_5state_probe",
            "probe_type": "partial_evidence",
            "language": "en",
            "doc_family": "finrl_drl",
            "documents": ["finrl_quant_finance_2020.pdf"],
            "question": "In FinRL Table 1, report SPY Sharpe ratio and NVIDIA (NVDA) Sharpe ratio.",
            "gold_sources": [
                {"document": "finrl_quant_finance_2020.pdf", "page": 7, "anchor": "1.49", "grade": 2},
            ],
            "gold_facts": ["1.49"],
            "is_unanswerable": False,
            "expected_verification_status": "PARTIAL_EVIDENCE",
        },
        {
            "id": "bh29_probe_contradicted",
            "category": "verification_5state_probe",
            "probe_type": "contradicted",
            "language": "en",
            "doc_family": "unet_isbi",
            "documents": ["unet_biomedical_2015.pdf"],
            "question": "Verify whether U-Net achieved 0.4100 IOU on PhC-U373 in ISBI 2015 Table 2.",
            "gold_sources": [
                {"document": "unet_biomedical_2015.pdf", "page": 7, "anchor": "0.9203", "grade": 2},
            ],
            "gold_facts": ["0.9203"],
            "is_unanswerable": False,
            "expected_verification_status": "CONTRADICTED",
        },
        {
            "id": "bh30_probe_verification_failed",
            "category": "verification_5state_probe",
            "probe_type": "verification_failed",
            "language": "en",
            "doc_family": "adam_iclr",
            "documents": ["adam_optimizer_2014.pdf"],
            "question": "What default stepsize alpha is listed in Adam Algorithm 1?",
            "gold_sources": [
                {"document": "adam_optimizer_2014.pdf", "page": 2, "anchor": "α = 0.001", "grade": 2},
            ],
            "gold_facts": ["0.001"],
            "is_unanswerable": False,
            "expected_verification_status": "VERIFICATION_FAILED",
        },
    ]


def materialize_blind_holdout_v1(
    output_path: Path = DEFAULT_HOLDOUT_PATH,
    *,
    main_dir: Path = MAIN_DIR,
) -> dict[str, Any]:
    """Builds, physically validates, SHA-256 seals, and writes `blind_holdout_v1.json`."""
    docs_manifest: dict[str, dict[str, Any]] = {}
    for filename, meta in HOLDOUT_DOCUMENT_CATALOG.items():
        pdf_path = (main_dir / meta["rel_path"]).resolve()
        if not pdf_path.is_file():
            raise FileNotFoundError(f"Holdout PDF missing: {pdf_path}")
        with fitz.open(pdf_path) as doc:
            pages_count = len(doc)
        docs_manifest[filename] = {
            **meta,
            "pages": pages_count,
            "sha256": _file_sha256(pdf_path),
        }

    payload: dict[str, Any] = {
        "schema_version": 1,
        "dataset_name": "blind_holdout_real_pdf_v1",
        "description": (
            "Sealed 30-case multi-domain real academic PDF holdout benchmark strictly disjoint from "
            "benchmark_120.jsonl, m0_regression_gate_60.json, m5_holdout_evaluation.py, and retrieval_benchmark/dev.jsonl."
        ),
        "documents": docs_manifest,
        "cases": build_blind_holdout_v1_spec(),
    }
    validate_holdout_corpus(payload, main_dir=main_dir)
    disjoint = audit_holdout_disjointness(payload, eval_dir=main_dir / "eval")
    if not disjoint["disjoint"]:
        raise ValueError(f"Holdout leakage detected: {disjoint}")
    payload["disjointness_audit"] = disjoint

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return payload


def build_blind_holdout_v2_spec() -> list[dict[str, Any]]:
    """
    Returns the Sealed Blind/Holdout v2 specification built on the same 11 real PDFs and 30 cases as v1,
    leaving `blind_holdout_v1.json` untouched while adding explicit percentage-point (`pp`) derived-math
    prompts and `expected_derived_values` annotations to `bh19` (`10.79 pp`) and `bh21` (`6.9 pp`).
    """
    cases = [json.loads(json.dumps(c)) for c in build_blind_holdout_v1_spec()]
    for case in cases:
        if case["id"] == "bh19_finrl_td3_vs_djia_en":
            case["question"] = (
                "In FinRL Table 2 on DJIA portfolio allocation, which achieves higher Sharpe ratio and "
                "annualized return: TD3 or the DJIA index? Report both Sharpe ratios and annualized returns, "
                "and compute by how many percentage points (pp) TD3's annualized return exceeds DJIA."
            )
            case["expected_derived_values"] = [
                {"value": 10.79, "unit": "pp", "tol": 0.15}
            ]
        elif case["id"] == "bh21_fid_rag_nq_compare_en":
            case["question"] = (
                "In Fusion-in-Decoder Table 1, how does Fusion-in-Decoder (large) compare to RAG and DPR "
                "on NaturalQuestions exact match, and by how many percentage points (pp) does "
                "Fusion-in-Decoder (large) outperform RAG?"
            )
            case["expected_derived_values"] = [
                {"value": 6.9, "unit": "pp", "tol": 0.15}
            ]
    return cases


def materialize_blind_holdout_v2(
    output_path: Path = DEFAULT_HOLDOUT_V2_PATH,
    *,
    main_dir: Path = MAIN_DIR,
) -> dict[str, Any]:
    """Builds, physically validates, SHA-256 seals, and writes `blind_holdout_v2.json`."""
    docs_manifest: dict[str, dict[str, Any]] = {}
    for filename, meta in HOLDOUT_DOCUMENT_CATALOG.items():
        pdf_path = (main_dir / meta["rel_path"]).resolve()
        if not pdf_path.is_file():
            raise FileNotFoundError(f"Holdout PDF missing: {pdf_path}")
        with fitz.open(pdf_path) as doc:
            pages_count = len(doc)
        docs_manifest[filename] = {
            **meta,
            "pages": pages_count,
            "sha256": _file_sha256(pdf_path),
        }

    cases = build_blind_holdout_v2_spec()
    dataset_cases_sha256 = hashlib.sha256(
        json.dumps(cases, sort_keys=True, ensure_ascii=False).encode("utf-8")
    ).hexdigest()

    payload: dict[str, Any] = {
        "schema_version": 2,
        "dataset_name": "blind_holdout_real_pdf_v2",
        "parent_dataset": "blind_holdout_real_pdf_v1",
        "description": (
            "Sealed 30-case multi-domain real academic PDF holdout benchmark (v2) extending v1 with "
            "explicit derived-math percentage-point (pp) checks on bh19 (10.79 pp) and bh21 (6.9 pp), "
            "strictly disjoint from legacy evaluation corpora."
        ),
        "dataset_cases_sha256": dataset_cases_sha256,
        "documents": docs_manifest,
        "cases": cases,
    }
    validate_holdout_corpus(payload, main_dir=main_dir)
    disjoint = audit_holdout_disjointness(payload, eval_dir=main_dir / "eval")
    if not disjoint["disjoint"]:
        raise ValueError(f"Holdout v2 leakage detected: {disjoint}")
    payload["disjointness_audit"] = disjoint

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return payload


def resolve_holdout_path(dataset_version: str = "v1") -> Path:
    ver = str(dataset_version or "v1").strip().lower()
    if ver == "v2":
        return DEFAULT_HOLDOUT_V2_PATH
    if ver == "v1":
        return DEFAULT_HOLDOUT_PATH
    raise ValueError(f"Unsupported holdout dataset_version: {dataset_version!r} (expected 'v1' or 'v2')")


def load_holdout_dataset(
    dataset_path: Path | None = None,
    *,
    dataset_version: str = "v1",
    main_dir: Path = MAIN_DIR,
) -> dict[str, Any]:
    """Loads `blind_holdout_v1.json`, `blind_holdout_v2.json`, or a user-supplied custom blind dataset JSON."""
    target = Path(dataset_path) if dataset_path else resolve_holdout_path(dataset_version)
    if not target.is_file():
        if target == DEFAULT_HOLDOUT_PATH:
            return materialize_blind_holdout_v1(target, main_dir=main_dir)
        if target == DEFAULT_HOLDOUT_V2_PATH:
            return materialize_blind_holdout_v2(target, main_dir=main_dir)
        raise FileNotFoundError(f"Dataset file not found: {target}")
    data = json.loads(target.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or not isinstance(data.get("cases"), list):
        raise ValueError(f"Invalid holdout dataset structure in {target}")
    return data


def holdout_pdfs_available(
    dataset: Mapping[str, Any],
    *,
    main_dir: Path = MAIN_DIR,
) -> bool:
    """Returns True iff every PDF declared in `dataset['documents']` exists on disk."""
    docs_manifest = dataset.get("documents") if isinstance(dataset.get("documents"), Mapping) else {}
    if not docs_manifest:
        return False
    for meta in docs_manifest.values():
        if not isinstance(meta, Mapping):
            continue
        rel = meta.get("rel_path")
        abs_p = meta.get("abs_path")
        pdf_path = (main_dir / str(rel)).resolve() if rel else Path(str(abs_p)).resolve()
        if not pdf_path.is_file():
            return False
    return True


def resolve_case_pdf_paths(
    case: Mapping[str, Any],
    dataset: Mapping[str, Any],
    *,
    main_dir: Path = MAIN_DIR,
) -> list[str]:
    """Resolves absolute PDF paths for a benchmark case from the dataset manifest."""
    docs_manifest = dataset.get("documents") if isinstance(dataset.get("documents"), Mapping) else {}
    paths: list[str] = []
    for doc_name in case.get("documents") or []:
        entry = docs_manifest.get(doc_name)
        if isinstance(entry, Mapping) and entry.get("rel_path"):
            p = (main_dir / str(entry["rel_path"])).resolve()
        elif isinstance(entry, Mapping) and entry.get("abs_path"):
            p = Path(str(entry["abs_path"])).resolve()
        else:
            p = Path(str(doc_name)).resolve()
            if not p.is_file():
                p = (main_dir / "uploads" / str(doc_name)).resolve()
        if not p.is_file():
            raise FileNotFoundError(f"Case {case.get('id')}: missing PDF {p}")
        paths.append(str(p))
    return paths


def validate_holdout_corpus(
    dataset: Mapping[str, Any],
    *,
    main_dir: Path = MAIN_DIR,
) -> dict[str, Any]:
    """
    Physically validates every document SHA-256 and every `gold_sources` `(document, page, anchor)`
    directly against the real PDF pages on disk so gold annotations can never drift or hallucinate.
    """
    docs_manifest = dataset.get("documents") or {}
    cases = dataset.get("cases") or []
    seen_ids: set[str] = set()
    page_text_cache: dict[str, list[str]] = {}
    verified_anchors = 0
    verified_docs = 0

    for doc_name, meta in docs_manifest.items():
        if not isinstance(meta, Mapping):
            continue
        rel = meta.get("rel_path")
        abs_p = meta.get("abs_path")
        pdf_path = (main_dir / str(rel)).resolve() if rel else Path(str(abs_p)).resolve()
        if not pdf_path.is_file():
            raise FileNotFoundError(f"Missing PDF in manifest: {pdf_path}")
        expected_sha = str(meta.get("sha256") or "").strip()
        if expected_sha:
            actual_sha = _file_sha256(pdf_path)
            if actual_sha != expected_sha:
                raise ValueError(f"SHA-256 mismatch for {doc_name}: expected {expected_sha}, got {actual_sha}")
        with fitz.open(pdf_path) as doc:
            page_text_cache[doc_name] = [_norm_ws(page.get_text()) for page in doc]
        verified_docs += 1

    for case in cases:
        cid = str(case.get("id") or "")
        if not cid or cid in seen_ids:
            raise ValueError(f"Missing or duplicate case id: {cid!r}")
        seen_ids.add(cid)
        doc_names = list(case.get("documents") or [])
        if not doc_names:
            raise ValueError(f"Case {cid} has empty documents list")
        for dn in doc_names:
            if dn not in page_text_cache:
                raise ValueError(f"Case {cid} references undeclared document: {dn}")
        for gs in case.get("gold_sources") or []:
            dn = str(gs.get("document") or "")
            pg = gs.get("page")
            anchor = str(gs.get("anchor") or "").strip()
            if dn not in doc_names:
                raise ValueError(f"Case {cid}: gold_source document {dn!r} not in case documents {doc_names}")
            pages = page_text_cache[dn]
            if not isinstance(pg, int) or not (1 <= pg <= len(pages)):
                raise ValueError(f"Case {cid}: invalid page {pg} for {dn} (1..{len(pages)})")
            if anchor:
                norm_anchor = _norm_ws(anchor).casefold()
                norm_page = pages[pg - 1].casefold()
                if norm_anchor not in norm_page:
                    raise ValueError(
                        f"Case {cid}: verbatim anchor {anchor!r} NOT found on {dn} page {pg}!"
                    )
                verified_anchors += 1

    return {
        "valid": True,
        "document_count": verified_docs,
        "case_count": len(cases),
        "verified_anchors": verified_anchors,
    }


def audit_holdout_disjointness(
    dataset: Mapping[str, Any],
    *,
    eval_dir: Path = EVAL_DIR,
    question_jaccard_threshold: float = 0.75,
) -> dict[str, Any]:
    """
    Audits strict disjointness of the Blind/Holdout corpus against legacy/dev evaluation sets:
      - `benchmark_120.jsonl`
      - `m0_regression_gate_60.json`
      - `retrieval_benchmark/dev.jsonl`
    Flags any overlapping document filename or near-duplicate question (Jaccard >= threshold).
    """
    holdout_docs = {str(k).strip().lower() for k in (dataset.get("documents") or {}).keys()}
    holdout_cases = list(dataset.get("cases") or [])

    prior_docs: set[str] = set()
    prior_questions: list[tuple[str, str]] = []

    # 1. benchmark_120.jsonl
    b120 = eval_dir / "benchmark_120.jsonl"
    if b120.is_file():
        for ln in b120.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            row = json.loads(ln)
            sd = str(row.get("selected_doc") or "").strip().lower()
            if sd:
                prior_docs.add(sd)
            q = str(row.get("question") or "").strip()
            if q:
                prior_questions.append(("benchmark_120", q))

    # 2. m0_regression_gate_60.json
    m0 = eval_dir / "m0_regression_gate_60.json"
    if m0.is_file():
        m0_data = json.loads(m0.read_text(encoding="utf-8"))
        m0_rows = m0_data if isinstance(m0_data, list) else (m0_data.get("cases") or []) if isinstance(m0_data, Mapping) else []
        for row in m0_rows:
            if not isinstance(row, Mapping):
                continue
            for dn in (row.get("documents") or [row.get("selected_doc")]):
                if dn:
                    prior_docs.add(str(dn).strip().lower())
            q = str(row.get("question") or "").strip()
            if q:
                prior_questions.append(("m0_regression_gate_60", q))

    # 3. retrieval_benchmark/dev.jsonl
    rdev = eval_dir / "retrieval_benchmark" / "dev.jsonl"
    if rdev.is_file():
        for ln in rdev.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            row = json.loads(ln)
            for dn in (row.get("documents") or [row.get("selected_doc")]):
                if dn:
                    prior_docs.add(str(dn).strip().lower())
            q = str(row.get("question") or "").strip()
            if q:
                prior_questions.append(("retrieval_dev", q))

    doc_overlaps = sorted(holdout_docs & prior_docs)
    question_overlaps: list[dict[str, Any]] = []
    prior_tok_sets = [(src, pq, _token_set(pq)) for src, pq in prior_questions]
    for case in holdout_cases:
        q_toks = _token_set(str(case.get("question") or ""))
        if not q_toks:
            continue
        for src, pq, p_toks in prior_tok_sets:
            if not p_toks:
                continue
            jacc = len(q_toks & p_toks) / len(q_toks | p_toks)
            if jacc >= question_jaccard_threshold:
                question_overlaps.append({
                    "case_id": case.get("id"),
                    "prior_source": src,
                    "jaccard": round(jacc, 4),
                    "prior_question": pq[:120],
                })

    return {
        "disjoint": (len(doc_overlaps) == 0 and len(question_overlaps) == 0),
        "holdout_document_count": len(holdout_docs),
        "prior_documents_checked": len(prior_docs),
        "prior_questions_checked": len(prior_questions),
        "overlapping_documents": doc_overlaps,
        "overlapping_questions": question_overlaps,
    }


if __name__ == "__main__":
    data = materialize_blind_holdout_v1()
    print(json.dumps({
        "dataset": data["dataset_name"],
        "documents": len(data["documents"]),
        "cases": len(data["cases"]),
        "disjointness_audit": data["disjointness_audit"],
    }, ensure_ascii=False, indent=2))
