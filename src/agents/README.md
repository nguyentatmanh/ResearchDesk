# Các agent trong ResearchDesk

Khi người dùng chọn PDF hợp lệ, hệ thống có thể bắt đầu truy hồi ngay trên tài liệu đó. Khi cần tìm tài liệu mới, Scout tìm bài và chuyển đường dẫn PDF cho luồng xử lý. Supervisor điều phối các bước tiếp theo, có thể yêu cầu đọc thêm, sửa bản nháp hoặc kết thúc sớm.

| Agent | Công việc | Dữ liệu chuyển tiếp thường gặp |
| --- | --- | --- |
| [0 · Scout](agent0_scout/README.md) | Tìm, xếp hạng và tải bài báo | `pdf_paths`, `scout_decision` |
| [1 · Retrieval](agent1_retrieval/README.md) | Chọn đoạn liên quan trong phạm vi cho phép | `retrieved_docs`, `retrieval_scope` |
| [2 · Reader](agent2_reader/README.md) | Chuẩn hóa nội dung và vị trí nguồn | `source_units`, `document_schema` |
| [3 · Summarizer](agent3_summarizer/README.md) | Soạn câu trả lời và liên kết từng nhận định với bằng chứng | `answer`, `claims`, `evidence_spans` |
| [4 · Fact Checker](agent4_fact_checker/README.md) | Kiểm chứng từng nhận định, ghi lý do bác bỏ | `verified_claims`, `rejected_claims`, `evidence_gaps` |
| [5 · Writer](agent5_writer/README.md) | Xuất báo cáo và danh mục trích dẫn | `final_report`, `written_report_data` |

## Chạy ResearchDesk trên Modal

[WebApp](../../modal_deploy/modal_web.py) chạy giao diện và FastAPI trên CPU. Cấu hình triển khai đặt `EXECUTION_MODE=hybrid` và `HYBRID_PROVIDER_PROFILE=gemini_first`. [Bộ định tuyến](../core/provider_router.py) ưu tiên Gemini cho bước sinh câu trả lời khi dịch vụ khả dụng và chọn nguồn xử lý riêng cho từng vai trò.

[Dịch vụ GPU](../../modal_deploy/modal_server.py) gồm ba thành phần chạy trên NVIDIA L4. `EmbeddingWorker` tạo vector, `SpecialistGateway` xếp hạng lại các đoạn và kiểm chứng nhận định, còn `ReasoningWorker` chạy Qwen3-32B khi Gateway chuyển yêu cầu suy luận đến.

Để triển khai, [cấu hình Secret và chạy dịch vụ GPU trước WebApp](../../modal_deploy/README.md). Để xác định cấu hình của một lượt chạy cụ thể, xem `agent_modes` trong [run manifest](../api/run_manifest.py) và `reasoning_trace` để biết dịch vụ thực tế đã xử lý từng bước.

## Lần theo nguồn của câu trả lời

Trong [AgentState](../core/state.py), lần ngược từ `verified_claims` qua `evidence_ids` đến `evidence_spans`, rồi dùng `source_unit_id` để tìm đoạn gốc trong `source_units`.

## Chạy kiểm thử

Các lệnh trong bộ tài liệu này dùng PowerShell tại thư mục gốc repo, với môi trường Python của dự án đã kích hoạt. Dùng cơ sở dữ liệu tạm để kiểm thử.

```powershell
$env:PYTHON_DOTENV_DISABLED = '1'
$env:PYTHONPATH = 'src;.'
$env:WORKSPACE_DB_PATH = Join-Path $env:TEMP ("rd-" + [guid]::NewGuid() + "/workspace.db")
$env:INDEX_DIR = Join-Path (Split-Path $env:WORKSPACE_DB_PATH) 'index'
python -c "from core import db; db.init_db()"
python -m pytest -q src/tests/test_agent_contracts.py src/tests/test_agent_coordination.py
```
