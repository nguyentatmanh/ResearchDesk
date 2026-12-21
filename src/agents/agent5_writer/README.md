# Agent 5 · Xuất báo cáo và trích dẫn

Writer dùng câu hỏi, bản nháp, kết quả kiểm chứng và thông tin nguồn để tạo `final_report` dạng Markdown cùng `written_report_data` cho ứng dụng. [Bộ dựng báo cáo](components/report_builder.py) xử lý phần trả lời, trạng thái kiểm chứng và danh mục tài liệu.

## Cách truy nguyên một trích dẫn

1. Tìm nhận định tương ứng trong `verified_claims` và đọc `evidence_ids`.
2. Tìm các mã đó trong `evidence_spans`. Dùng `source_unit_id` để mở đúng `source_units` và kiểm tra nội dung trích, tài liệu và trang.
3. Xem kết quả `citation_audit` trong `reasoning_trace`. [Bộ kiểm tra trích dẫn](../../core/citation_audit.py) đối chiếu phạm vi, định danh và nội dung nhận định trước khi xuất bản. Một mã bằng chứng trỏ đến nhiều nguồn có thể khiến nhận định bị loại.

## Khi báo cáo chỉ có thông báo trạng thái

| Trạng thái | Kiểm tra tiếp |
| --- | --- |
| `CLARIFICATION_NEEDED` | Xem các lựa chọn cần người dùng xác định, chẳng hạn tập Test hay Validation. |
| `NOT_FOUND_IN_DOCUMENT` | Đối chiếu tài liệu và trang được chọn với `retrieval_scope`. |
| `INSUFFICIENT_EVIDENCE` | Xem `evidence_gaps`, lý do bác bỏ và chất lượng trích xuất từ PDF. |

## Xác định dịch vụ đã tạo báo cáo

Trên Modal, [Writer](../../modes/hybrid/writer.py) chọn dịch vụ theo chính sách của vai trò `writer`. Khi cần, WebApp có thể dựng báo cáo tại chỗ từ các nhận định đã kiểm chứng. Xem `written_report_data.engine` để biết bước nào tạo báo cáo, rồi đối chiếu bản nháp `answer` với `final_report` và kết quả kiểm tra trích dẫn.

## Kiểm thử

```powershell
python -m pytest -q src/tests/test_writer_citations.py src/tests/test_citation_audit.py
```
