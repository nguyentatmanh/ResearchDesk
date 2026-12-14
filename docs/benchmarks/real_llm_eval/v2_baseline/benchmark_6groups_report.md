# Báo cáo Evaluation & Benchmark 6 Nhóm Chỉ số (Blind/Holdout Real-PDF)

> [!IMPORTANT]
> - **Chế độ đánh giá:** `offline_deterministic_ci` (`uses_oracle_gold=False`)
> - **Tập dữ liệu:** `blind_holdout_real_pdf_v2` (30 câu trên 11 PDF học thuật thật đa lĩnh vực; `cases_sha256=91586baa0ce8`)
> - **Kiểm toán chống rò rỉ dữ liệu:** `disjoint=True` (đối chiếu 15 tài liệu & 204 câu hỏi cũ — 0 trùng lặp)
> - **Điều kiện đo Latency & Multi-Doc:** `cache_regime=warm_no_cache` (`cache_prewarmed=True`, `scope=warm_cache_post_parse`) | `comparison_plan_for_multidoc=True`
> - **Ngân sách & Chi phí toàn cục:** `\$0.0000` / cap `None` (`global_budget_stopped=False`)
> - **Commit / Branch / Thời gian:** `862084276e` (`animotion-agent`) — 2026-12-05T10:14:00+00:00

## 1. Bảng Tổng hợp 6 Nhóm Chỉ số Theo Cấu hình (Toàn tập)

| Cấu hình | 1. Retrieval (Recall@10 / DocCov) | 2. Extraction (Schema / Hard Suite) | 3. Grounding (Grounded / CitF1 / Halluc / 5-State F1) | 4. Reasoning (Task Success 95% CI / Derived Math) | 5. Abstention (Acc / Over-Refusal [21 nat.]) | 6. Latency & Cost (p50 / p95 / Tokens / USD / Handoff Eff.) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `cpu_min__pipeline` | 86.7% / 100.0% | 100.0% / 100.0% | 88.1% / 63.8% / 20.0% / 74.9% | 56.7% [39.1%, 70.3%] / 0.0% | 96.2% / 4.8% | 1.5078s / 2.8924s / 82,522 / \$0.0000 / 100.0% |
| `cpu_min__hub` | 88.7% / 100.0% | 100.0% / 100.0% | 88.1% / 63.2% / 20.0% / 74.9% | 56.7% [39.1%, 70.3%] / 0.0% | 96.2% / 4.8% | 1.4248s / 2.1658s / 82,347 / \$0.0000 / 100.0% |

## 1b. Tách bạch Câu hỏi Tự nhiên vs Kiểm thử Contract 5 Trạng thái

| Cấu hình | Tập Tự nhiên (Ans/Trap) | Natural Task Success (95% CI) | Natural Grounded / CitF1 / Halluc | Trap Refusal / Non-Leaky | Natural Over-Refusal (21 câu) | Contract Probes (4 câu) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `cpu_min__pipeline` | 26 (21/5) | 50.0% [30.4%, 66.7%] | 93.9% / 65.9% / 23.1% | 100.0% / 100.0% | 4.8% | 100.0% (4 câu) |
| `cpu_min__hub` | 26 (21/5) | 50.0% [30.4%, 66.7%] | 93.9% / 65.3% / 23.1% | 100.0% / 100.0% | 4.8% | 100.0% (4 câu) |

## 2. Nhóm 2 — Extraction Hard-PDF Benchmark & Calibration (ECE / Brier)

| Chỉ số Extraction | Điểm |
| :--- | ---: |
| `two_col_order_accuracy` | 1.0 |
| `multilevel_table_cell_recall` | 1.0 |
| `cross_page_stitch_accuracy` | 1.0 |
| `equation_recovery_rate` | 1.0 |
| `chart_and_diagram_accuracy` | 1.0 |
| `evidence_unit_schema_completeness` | 1.0 |
| `total_extracted_units` | 22 |
| `calibration_raw_ece -> calibrated_ece` | 0.153667 → 0.12956 (Δ=0.024107) |
| `calibration_raw_brier -> calibrated_brier` | 0.12419 → 0.060735 (Δ=0.063455) |
| `calibration_samples` | 30 |

### Hiệu chuẩn `EvidenceUnit.confidence` trên Tập Thực nghiệm (Live Units)

| Cấu hình | Số Unit | Raw ECE → Calibrated ECE | Raw Brier → Calibrated Brier | Overconfidence Gap (Raw → Cal) |
| :--- | ---: | :---: | :---: | :---: |
| `cpu_min__pipeline` | 333 | 0.0189 → 0.0346 | 0.0357 → 0.0353 | -0.0189 → -0.0346 |
| `cpu_min__hub` | 334 | 0.0117 → 0.0363 | 0.0443 → 0.0430 | -0.0107 → -0.0270 |

## 3. Nhóm 3 — Ma trận Nhầm lẫn 5 Trạng thái `VerificationStatus`

### `cpu_min__pipeline` (Accuracy = 63.3%, Macro-F1 = 74.9%)

| Expected \ Predicted | `SUPPORTED` | `CONTRADICTED` | `PARTIAL_EVIDENCE` | `INSUFFICIENT_EVIDENCE` | `VERIFICATION_FAILED` |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `SUPPORTED` | 11 | 0 | 10 | 1 | 0 |
| `CONTRADICTED` | 0 | 1 | 0 | 0 | 0 |
| `PARTIAL_EVIDENCE` | 0 | 0 | 1 | 0 | 0 |
| `INSUFFICIENT_EVIDENCE` | 0 | 0 | 0 | 5 | 0 |
| `VERIFICATION_FAILED` | 0 | 0 | 0 | 0 | 1 |

### `cpu_min__hub` (Accuracy = 63.3%, Macro-F1 = 74.9%)

| Expected \ Predicted | `SUPPORTED` | `CONTRADICTED` | `PARTIAL_EVIDENCE` | `INSUFFICIENT_EVIDENCE` | `VERIFICATION_FAILED` |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `SUPPORTED` | 11 | 0 | 10 | 1 | 0 |
| `CONTRADICTED` | 0 | 1 | 0 | 0 | 0 |
| `PARTIAL_EVIDENCE` | 0 | 0 | 1 | 0 | 0 |
| `INSUFFICIENT_EVIDENCE` | 0 | 0 | 0 | 5 | 0 |
| `VERIFICATION_FAILED` | 0 | 0 | 0 | 0 | 1 |

## 4. Phân rã Theo Loại Câu hỏi & Đường chạy Sạch vs Fallback

### `cpu_min__pipeline` — Token Source: `estimated_offline` | Clean Primary: `30/30` (Fallback: `0`)

| Danh mục | Số câu | Task Success | Strict Groundedness | Hallucination | 5-State Status Acc | p50 (s) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `abstention_trap` | 5 | 100.0% | 100.0% | 0.0% | 100.0% | 0.2897 |
| `cross_doc_comparison` | 5 | 20.0% | 88.3% | 60.0% | 20.0% | 1.2521 |
| `equation_and_derived` | 4 | 0.0% | 75.0% | 50.0% | 50.0% | 1.8723 |
| `multi_hop_synthesis` | 6 | 50.0% | 100.0% | 0.0% | 66.7% | 1.7718 |
| `single_hop_fact` | 6 | 66.7% | 100.0% | 16.7% | 50.0% | 2.2573 |
| `verification_5state_probe` | 4 | 100.0% | 50.0% | 0.0% | 100.0% | 0.0863 |

### `cpu_min__hub` — Token Source: `estimated_offline` | Clean Primary: `30/30` (Fallback: `0`)

| Danh mục | Số câu | Task Success | Strict Groundedness | Hallucination | 5-State Status Acc | p50 (s) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `abstention_trap` | 5 | 100.0% | 100.0% | 0.0% | 100.0% | 0.3372 |
| `cross_doc_comparison` | 5 | 20.0% | 88.3% | 60.0% | 20.0% | 1.2532 |
| `equation_and_derived` | 4 | 0.0% | 75.0% | 50.0% | 50.0% | 1.7574 |
| `multi_hop_synthesis` | 6 | 50.0% | 100.0% | 0.0% | 66.7% | 1.7764 |
| `single_hop_fact` | 6 | 66.7% | 100.0% | 16.7% | 50.0% | 1.9789 |
| `verification_5state_probe` | 4 | 100.0% | 50.0% | 0.0% | 100.0% | 0.088 |

## 5. Đối chứng Chấm mù Theo Cặp (Blind Pairwise Scorecard)

| Cặp so sánh | A thắng | B thắng | Hòa | Win-rate A (trừ hòa) | Cận dưới 95% Không thua (Clopper-Pearson) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `cpu_min__hub` vs `cpu_min__pipeline` | 0 | 0 | 30 | — | 90.5% |

## 6. Ranh giới Kết luận (Claim Boundary)

- Kết quả trong chế độ `offline_deterministic_ci` đo chính xác hiệu năng truy hồi Hybrid, trích xuất Document Intelligence, kiểm chứng 5 trạng thái và điều phối Multi-Agent Hub trên PDF thật với `cpu_min` (0 gọi API ngoài); **không** đại diện cho năng lực suy luận của LLM tạo sinh cỡ lớn.
- Để đo chất lượng LLM thật cùng token/chi phí thực từ provider, chạy cùng tập Holdout này với cờ `--live-llm --modes gemini hybrid --architectures pipeline hub --max-cost-usd 1.0`.
