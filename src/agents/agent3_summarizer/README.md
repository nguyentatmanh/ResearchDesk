# Agent 3 · Tổng hợp câu trả lời

Summarizer nhận `query`, `source_units` và ngôn ngữ trả lời. Agent soạn bản nháp, tách các nhận định và ghi lại đoạn nguồn tương ứng để [Fact Checker](../agent4_fact_checker/README.md) kiểm tra.

## Từ bằng chứng đến nhận định

| Đầu ra | Nội dung |
| --- | --- |
| `answer` | Bản nháp để trình bày cho người dùng sau khi kiểm chứng. |
| `claims` | Các nhận định riêng lẻ kèm mã bằng chứng trong `evidence_ids`. |
| `evidence_spans` | Đoạn trích có `id`, `quote`, `source_unit_id` và thông tin định vị nguồn. |
| `answer_status` | Trạng thái khi cần hỏi lại, từ chối hoặc báo thiếu bằng chứng. |

## Sinh bản nháp trên Modal

[Summarizer](../../modes/hybrid/summarizer.py) lấy thứ tự dịch vụ cho vai trò `generator` từ [bộ định tuyến](../../core/provider_router.py). Cấu hình Modal ưu tiên [Gemini](../../modes/gemini/summarizer.py) khi khả dụng. Nếu dịch vụ gặp lỗi hoặc chỉ trả đoạn trích, Summarizer có thể thử dịch vụ kế tiếp. Xem `generator_model_family` và `reasoning_trace` để xác định nguồn của bản nháp.

## Ví dụ với bảng số liệu

Trên cùng tập Test, nếu phương pháp A đạt 80% và B đạt 88%, B cao hơn A **8 điểm phần trăm**. Mức tăng tương đối so với A là **10%**. Với nhận định có tính toán, trường `derivation` lưu phép tính và các toán hạng để kiểm tra lại.

Khi một mô hình có số liệu Accuracy cho cả Validation và Test, câu hỏi thiếu tên tập có thể dẫn tới `CLARIFICATION_NEEDED`. Xem [quy tắc hỏi lại](../../core/answerability.py) và [cách ghép số liệu với cột](../../core/claim_semantics.py).

## Kiểm thử

```powershell
python -m pytest -q src/tests/test_researchdesk_integrity.py -k "delta or relative or split_question or equation"
```
