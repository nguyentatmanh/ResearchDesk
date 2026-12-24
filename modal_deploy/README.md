# Triển khai ResearchDesk trên Modal

Dự án khai báo hai ứng dụng Modal. [modal_web.py](modal_web.py) chạy giao diện và FastAPI. [modal_server.py](modal_server.py) cung cấp ba dịch vụ GPU. Cấu hình mặc định của WebApp là `EXECUTION_MODE=hybrid` và `HYBRID_PROVIDER_PROFILE=gemini_first`. Xem [luồng xử lý của các agent](../src/agents/README.md).

| Thành phần | Tài nguyên | Công việc |
| --- | --- | --- |
| WebApp | CPU | Chạy API, điều phối agent và lưu dữ liệu trên Volume tại `/app_data`. |
| EmbeddingWorker | 1 × L4 | Tạo vector với Qwen3-Embedding-8B qua `/api/embed`. |
| SpecialistGateway | 1 × L4 | Xếp hạng lại, kiểm chứng bằng NLI và chuyển yêu cầu đến các worker. |
| ReasoningWorker | 1 × L4 | Chạy Qwen3-32B theo yêu cầu từ Gateway. |

Mỗi lớp khai báo `min_containers=0` và `max_containers=1`. Modal có thể khởi động từng lớp khi có yêu cầu. Thời gian khởi động và chi phí phụ thuộc vào dịch vụ được gọi.

## 1. Chuẩn bị

Chạy PowerShell từ thư mục gốc repo với môi trường Python của dự án. Đăng nhập Modal và chuẩn bị gói `research_specialist_weights.zip` cho [script tải trọng số](upload_weights.ps1).

```powershell
python -m pip install modal
python -m modal setup
.\modal_deploy\upload_weights.ps1
.\modal_deploy\setup_secrets.ps1
```

[setup_secrets.ps1](setup_secrets.ps1) tạo hoặc ghi đè Secret `research-assist-secrets` bằng `--force`. Lần đầu có thể để trống hai URL GPU. Giữ lại `REMOTE_INFERENCE_TOKEN` để dùng cùng một giá trị cho Gateway, WebApp và bài kiểm tra. Script mặc định cho phép truy cập công khai. Chọn `n` ở câu hỏi bỏ màn hình đăng nhập nếu cần đặt mật khẩu.

## 2. Triển khai GPU và kết nối WebApp

```powershell
python -m modal deploy modal_deploy/modal_server.py
```

Lấy URL do Modal cấp cho hai endpoint rồi chạy lại `setup_secrets.ps1` với các giá trị đã lưu.

| Biến | Giá trị |
| --- | --- |
| `REMOTE_INFERENCE_URL` | URL gốc của `SpecialistGateway.web`. |
| `REMOTE_EMBEDDING_URL` | URL gốc của `EmbeddingWorker.web` để gọi trực tiếp. Nếu bỏ trống, yêu cầu embedding đi qua Gateway. |
| `REMOTE_INFERENCE_TOKEN` | Token đã dùng khi triển khai GPU. Nếu đổi token, triển khai lại cả hai ứng dụng để đồng bộ. |

```powershell
.\modal_deploy\setup_secrets.ps1
python -m modal deploy modal_deploy/modal_web.py
```

Mở URL của `WebApp.web` mà lệnh thứ hai trả về. WebApp đọc cấu hình từ image và Secret trên Modal. Tệp `.env` của máy phát triển được loại khỏi image.

### Giới hạn embedding và cache tài liệu

API upload phân tích và lưu tài liệu. Khi bật chỉ mục vector SQLite, lần truy hồi dense đầu tiên tạo vector cho các đoạn còn thiếu trong phạm vi truy vấn. Những lần sau vẫn tạo vector cho câu hỏi và dùng lại các vector đoạn văn có khóa khớp. Trong trace của dense retrieval, `embedded_now` và `cache_hits` chỉ tính các đoạn văn. Khi đổi model, revision hoặc cấu hình xử lý, số đoạn cần tính lại có thể tăng.

Modal nhận tối đa 8192 ký tự mỗi chuỗi. Tokenizer xử lý tối đa 2048 token theo mặc định, bao gồm phần hướng dẫn cho câu hỏi. Header `X-Research-Truncated-Inputs` cho biết số chuỗi bị cắt do vượt giới hạn token trên worker. Khi gặp CUDA OOM, worker giảm số chuỗi xử lý cùng lúc và thử lại phần chưa hoàn thành. Nếu một chuỗi vẫn gây OOM, API trả lỗi 503. Reranker có giới hạn riêng là 4096 ký tự cho từng chuỗi.

## 3. Kiểm tra sau triển khai

[smoke_test.py](smoke_test.py) nhận URL Gateway và token từ dòng lệnh. Ví dụ sau dùng các biến đã được đặt trong phiên PowerShell hiện tại. Script tạo Secret trên Modal không tự xuất các biến này vào phiên local.

```powershell
python modal_deploy/smoke_test.py $env:REMOTE_INFERENCE_URL $env:REMOTE_INFERENCE_TOKEN --skip-generate
```

Thêm `--embedding-url $env:REMOTE_EMBEDDING_URL` để kiểm tra endpoint embedding riêng. Bỏ `--skip-generate` để thử sinh văn bản. Bài kiểm tra có thể khởi động các dịch vụ GPU.

## Quản lý ứng dụng

[Script quản lý](toggle_cloud.ps1) hỗ trợ xem trạng thái, dừng và khởi động lại ứng dụng. Chọn lệnh tương ứng với thao tác cần thực hiện.

| Thao tác | PowerShell |
| --- | --- |
| Xem trạng thái | `.\modal_deploy\toggle_cloud.ps1 status` |
| Dừng | `.\modal_deploy\toggle_cloud.ps1 stop` |
| Khởi động lại | `.\modal_deploy\toggle_cloud.ps1 start` |
