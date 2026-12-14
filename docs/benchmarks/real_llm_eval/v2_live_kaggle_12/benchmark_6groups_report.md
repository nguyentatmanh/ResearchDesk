# Báo cáo Evaluation & Benchmark 6 Nhóm Chỉ số (Blind/Holdout Real-PDF)

> [!IMPORTANT]
> - **Chế độ đánh giá:** `live_real_llm` (`uses_oracle_gold=False`)
> - **Tập dữ liệu:** `blind_holdout_real_pdf_v2` (12 câu trên 11 PDF học thuật thật đa lĩnh vực; `cases_sha256=91586baa0ce8`)
> - **Kiểm toán chống rò rỉ dữ liệu:** `disjoint=True` (đối chiếu 15 tài liệu & 204 câu hỏi cũ — 0 trùng lặp)
> - **Điều kiện đo Latency & Multi-Doc:** `cache_regime=warm_no_cache` (`cache_prewarmed=True`, `scope=warm_cache_post_parse`) | `comparison_plan_for_multidoc=True`
> - **Ngân sách & Chi phí toàn cục:** `\$0.0000` / cap `None` (`global_budget_stopped=False`)
> - **Commit / Branch / Thời gian:** `862084276e` (`animotion-agent`) — 2026-12-05T10:00:32+00:00

## 1. Bảng Tổng hợp 6 Nhóm Chỉ số Theo Cấu hình (Toàn tập)

| Cấu hình | 1. Retrieval (Recall@10 / DocCov) | 2. Extraction (Schema / Hard Suite) | 3. Grounding (Grounded / CitF1 / Halluc / 5-State F1) | 4. Reasoning (Task Success 95% CI / Derived Math) | 5. Abstention (Acc / Over-Refusal [21 nat.]) | 6. Latency & Cost (p50 / p95 / Tokens / USD / Handoff Eff.) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `cpu_min__hub` | 95.0% / 100.0% | 100.0% / — | 89.4% / 63.0% / 16.7% / 55.8% | 33.3% [7.1%, 62.5%] / 0.0% | 100.0% / 0.0% | 1.6482s / 3.041s / 32,356 / \$0.0000 / 100.0% |
| `gpu_finetune__hub` | 75.0% / 83.3% | 83.3% / — | 44.4% / 58.3% / 16.7% / 31.5% | 33.3% [8.3%, 62.5%] / 0.0% | 60.0% / 50.0% | 51.1443s / 386.6248s / 191,987 / \$0.0000 / 100.0% |

## 1b. Tách bạch Câu hỏi Tự nhiên vs Kiểm thử Contract 5 Trạng thái

| Cấu hình | Tập Tự nhiên (Ans/Trap) | Natural Task Success (95% CI) | Natural Grounded / CitF1 / Halluc | Trap Refusal / Non-Leaky | Natural Over-Refusal (21 câu) | Contract Probes (4 câu) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `cpu_min__hub` | 10 (8/2) | 30.0% [8.3%, 55.6%] | 97.2% / 65.6% / 20.0% | 100.0% / 100.0% | 0.0% | 50.0% (2 câu) |
| `gpu_finetune__hub` | 10 (8/2) | 30.0% [0.0%, 62.5%] | 43.3% / 60.0% / 20.0% | 100.0% / 100.0% | 50.0% | 50.0% (2 câu) |

## 3. Nhóm 3 — Ma trận Nhầm lẫn 5 Trạng thái `VerificationStatus`

### `cpu_min__hub` (Accuracy = 75.0%, Macro-F1 = 55.8%)

| Expected \ Predicted | `SUPPORTED` | `CONTRADICTED` | `PARTIAL_EVIDENCE` | `INSUFFICIENT_EVIDENCE` | `VERIFICATION_FAILED` |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `SUPPORTED` | 7 | 0 | 2 | 0 | 0 |
| `CONTRADICTED` | 0 | 0 | 0 | 0 | 0 |
| `PARTIAL_EVIDENCE` | 0 | 0 | 0 | 1 | 0 |
| `INSUFFICIENT_EVIDENCE` | 0 | 0 | 0 | 2 | 0 |
| `VERIFICATION_FAILED` | 0 | 0 | 0 | 0 | 0 |

### `gpu_finetune__hub` (Accuracy = 41.7%, Macro-F1 = 31.5%)

| Expected \ Predicted | `SUPPORTED` | `CONTRADICTED` | `PARTIAL_EVIDENCE` | `INSUFFICIENT_EVIDENCE` | `VERIFICATION_FAILED` |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `SUPPORTED` | 3 | 0 | 2 | 4 | 0 |
| `CONTRADICTED` | 0 | 0 | 0 | 0 | 0 |
| `PARTIAL_EVIDENCE` | 0 | 0 | 0 | 1 | 0 |
| `INSUFFICIENT_EVIDENCE` | 0 | 0 | 0 | 2 | 0 |
| `VERIFICATION_FAILED` | 0 | 0 | 0 | 0 | 0 |

## 4. Phân rã Theo Loại Câu hỏi & Đường chạy Sạch vs Fallback

### `cpu_min__hub` — Token Source: `estimated_offline` | Clean Primary: `12/12` (Fallback: `0`)

| Danh mục | Số câu | Task Success | Strict Groundedness | Hallucination | 5-State Status Acc | p50 (s) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `abstention_trap` | 2 | 100.0% | 100.0% | 0.0% | 100.0% | 0.6874 |
| `cross_doc_comparison` | 2 | 0.0% | 94.6% | 50.0% | 100.0% | 2.3384 |
| `equation_and_derived` | 2 | 0.0% | 100.0% | 50.0% | 50.0% | 2.044 |
| `multi_hop_synthesis` | 2 | 0.0% | 100.0% | 0.0% | 50.0% | 1.8447 |
| `single_hop_fact` | 2 | 50.0% | 91.7% | 0.0% | 100.0% | 2.3115 |
| `verification_5state_probe` | 2 | 50.0% | 50.0% | 0.0% | 50.0% | 0.1123 |

### `gpu_finetune__hub` — Token Source: `estimated_offline, provider_reported` | Clean Primary: `12/12` (Fallback: `0`)

| Danh mục | Số câu | Task Success | Strict Groundedness | Hallucination | 5-State Status Acc | p50 (s) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `abstention_trap` | 2 | 100.0% | 100.0% | 0.0% | 100.0% | 25.4462 |
| `cross_doc_comparison` | 2 | 0.0% | 0.0% | 0.0% | 0.0% | 34.6305 |
| `equation_and_derived` | 2 | 50.0% | 50.0% | 50.0% | 50.0% | 313.8702 |
| `multi_hop_synthesis` | 2 | 0.0% | 16.7% | 50.0% | 50.0% | 174.5742 |
| `single_hop_fact` | 2 | 0.0% | 50.0% | 0.0% | 0.0% | 150.8236 |
| `verification_5state_probe` | 2 | 50.0% | 50.0% | 0.0% | 50.0% | 0.1154 |

## 5. Đối chứng Chấm mù Theo Cặp (Blind Pairwise Scorecard)

| Cặp so sánh | A thắng | B thắng | Hòa | Win-rate A (trừ hòa) | Cận dưới 95% Không thua (Clopper-Pearson) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `gpu_finetune__hub` vs `cpu_min__hub` | 2 | 6 | 4 | 25.0% | 24.5% |

## 6. Ranh giới Kết luận (Claim Boundary)

- Kết quả trong chế độ `offline_deterministic_ci` đo chính xác hiệu năng truy hồi Hybrid, trích xuất Document Intelligence, kiểm chứng 5 trạng thái và điều phối Multi-Agent Hub trên PDF thật với `cpu_min` (0 gọi API ngoài); **không** đại diện cho năng lực suy luận của LLM tạo sinh cỡ lớn.
- Để đo chất lượng LLM thật cùng token/chi phí thực từ provider, chạy cùng tập Holdout này với cờ `--live-llm --modes gemini hybrid --architectures pipeline hub --max-cost-usd 1.0`.
