# Agent 2 · Đọc và định vị bằng chứng

Reader chuyển các đoạn trong `retrieved_docs` thành `source_units`. Mỗi đơn vị nguồn giúp [Summarizer](../agent3_summarizer/README.md) liên kết nhận định với văn bản, bảng hoặc hình cụ thể trong PDF.

## Dữ liệu cần kiểm tra

| Trường | Cách sử dụng |
| --- | --- |
| `id`, `text`, `unit_type` | Xác định đoạn gốc, nội dung và loại bằng chứng. |
| `doc_id`, `document_sha256`, `source_path` | Đối chiếu đúng tài liệu, đặc biệt khi hai PDF cùng tên. |
| `page_no`, `bbox`, `coordinate_space` | Định vị trang và vùng trích dẫn khi bộ trích xuất cung cấp tọa độ. |
| `document_schema` | Xem thông tin về tài liệu, các trang đã đọc và bảng còn thiếu khi bộ đọc cung cấp. |

[Reader pipeline](tools/reader_pipeline.py) chuẩn hóa và gộp các đoạn trùng. [Bộ trích xuất PDF](../../core/pdf_ingest.py) và [bộ đọc biểu đồ](../../core/pdf_charts.py) cung cấp nội dung có cấu trúc. Bằng chứng chỉ có số trang vẫn có thể dùng để dẫn trang. Muốn tô sáng chính xác cần thêm tọa độ hợp lệ.

## Khi câu trả lời thiếu một bảng

[WebApp trên Modal](../../../modal_deploy/modal_web.py) đặt `MODAL_REMOTE_LAYOUT_ENABLED=false` và `FIGURE_VISION_PROVIDER=auto`. [Reader](../../modes/hybrid/reader.py) có thể đọc PDF bằng PyMuPDF và yêu cầu Vision hỗ trợ khôi phục bảng khi cấu hình và dịch vụ cho phép.

Nếu đoạn văn chỉ dẫn tới Bảng 4, kiểm tra `document_schema.unresolved_table_references`, rồi tìm hàng và cột được hỏi trong `source_units`.

## Kiểm thử

```powershell
python -m pytest -q src/tests/test_comparison_reader.py src/tests/test_agent_contracts.py
```
