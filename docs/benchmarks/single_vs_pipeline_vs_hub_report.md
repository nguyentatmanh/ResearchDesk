# Fair 4-Baseline Benchmark: Single-Agent vs Pipeline vs Hub-and-Spoke (Research V2)

- **Dataset:** 20 labeled ground-truth tasks across 5 categories (`single_doc_metric_formula`, `multi_doc_synthesis`, `gap_table_recovery`, `unanswerable_trap`, `identity_partial_failure`).
- **Fairness Controls:**
  - Strict gold isolation (`uses_oracle_gold=False`): runners receive ONLY `query` and `pdf_paths`; gold labels are read exclusively by `_eval_task_output`
  - Identical `top_k=8`, `allow_pdf_fallback=True`, `max_reflection_loops=2`, and blind deterministic specialists across Pipeline and Hub
  - Baselines 2, 3, and 4 share the EXACT SAME blind Fact-Checker, Answerability Gate, Citation Audit, and Hard Publication Gate
  - Baselines 3 & 4 execute REAL compiled LangGraph `StateGraph` (`build_research_rag_graph` in `pipeline` vs `hub` mode)

## Overall Metrics Comparison (9 Metrics)

| Architecture | Evidence Recall | Doc Coverage | Citation Precision | Claim Verif Acc | Hallucination Rate | Task Success Rate | Handoff Efficiency | Latency avg / p95 (ms) | Est. Tokens |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1. Single-Agent Basic | 93.8% | 95.4% | 80.0% | 76.9% | 20.0% | **60.0%** | 100.0% (0/0) | 15.9 / 28.7 | 9633 |
| 2. Single-Agent + Verification | 93.8% | 95.4% | 100.0% | 96.9% | 0.0% | **80.0%** | 100.0% (0/0) | 51.8 / 74.8 | 17218 |
| 3. Multi-Agent Pipeline (+ Same Audit) | 100.0% | 100.0% | 100.0% | 100.0% | 0.0% | **100.0%** | 100.0% (0/0) | 138.5 / 168.0 | 27949 |
| 4. Multi-Agent Hub-and-Spoke (Research V2) | 100.0% | 100.0% | 100.0% | 100.0% | 0.0% | **100.0%** | 50.0% (4/8) | 147.3 / 210.2 | 37294 |

## Per-Category Task Success & Document Coverage

| Category | Single Basic | Single + Verif | MA Pipeline | MA Hub (V2) |
| :--- | :---: | :---: | :---: | :---: |
| `single_doc_metric_formula` | 100% (cov 100%) | 100% (cov 100%) | 100% (cov 100%) | **100%** (cov 100%) |
| `multi_doc_synthesis` | 33% (cov 85%) | 33% (cov 85%) | 100% (cov 100%) | **100%** (cov 100%) |
| `gap_table_recovery` | 100% (cov 100%) | 100% (cov 100%) | 100% (cov 100%) | **100%** (cov 100%) |
| `unanswerable_trap` | 0% (cov 100%) | 100% (cov 100%) | 100% (cov 100%) | **100%** (cov 100%) |
| `identity_partial_failure` | 100% (cov 100%) | 100% (cov 100%) | 100% (cov 100%) | **100%** (cov 100%) |

## Per-Agent Estimated Token Distribution (Multi-Agent Hub)

| Agent Role | Estimated Tokens |
| :--- | :---: |
| `fact_checker` | 5973 |
| `reader` | 7419 |
| `retrieval` | 9682 |
| `summarizer` | 6411 |
| `supervisor` | 3502 |
| `writer` | 4307 |

## Pairwise Hub vs Pipeline Outcome Diff

- **Git Commit:** `8620842` | **`uses_oracle_gold`:** `False`
- **Hub rescues (Hub pass / Pipeline fail):** 0 — `[]`
- **Hub regressions (Pipeline pass / Hub fail):** 0 — `[]`
- **Ties:** 20
- **Delta cost (Hub - Pipeline):** `+9345` est. tokens, `+8.77` ms avg latency

## Key Findings & Honest Limitations

1. **Verification vs Orchestration Separation:** Comparing `Single-Agent Basic` vs `Single-Agent + Verification` isolates the drop in Hallucination Rate achieved by Fact-Checker + Hard Publication Gate alone.
2. **Pipeline vs Hub Orchestration Value (Real LangGraph Runtime):** Both `Multi-Agent Pipeline` and `Multi-Agent Hub-and-Spoke` execute the real compiled LangGraph `StateGraph` (`build_research_rag_graph`) with identical specialist verification & Publication Gate — isolating the real orchestration gain from `SupervisorHub`, controlled parallel fan-out via `AgentTaskExecutor`, canonical per-PDF Reader coverage, duplicate-filename disambiguation, and gap-driven `TaskProposal` replanning.
3. **Limitations:** This suite runs deterministically offline using local retrieval + extractive synthesis + deterministic verification so every CI run is 100% reproducible with zero API flake; live cloud LLM latency, generative phrasing variance, and remote model costs are NOT captured here (the prior `1819c5c` live Kaggle run is tracked separately in `docs/benchmarks/live_25q_regression_baseline.json`).
