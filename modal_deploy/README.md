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

## Benchmark 60 câu qua WebApp

Giải nén bộ 60 câu vào thư mục gốc của repo để có `output/pdf/modal-60`, rồi chạy PowerShell tại thư mục gốc. Dán URL giao diện ResearchDesk của bản triển khai khi được hỏi. Nếu WebApp có mật khẩu, script hiện ô nhập ẩn. Với bản dùng token quản trị, script đọc `RESEARCHDESK_BENCHMARK_ADMIN_TOKEN` trong môi trường.

```powershell
.\.venv\Scripts\python.exe -X utf8 modal_deploy\benchmark_web.py --admin
```

Mặc định script gửi 3 câu A1–A3, tải PDF theo từng câu và dùng lại PDF có cùng SHA-256. Lượt `hybrid` trên bản triển khai có thể phát sinh phí GPU và Gemini. Xem `summary.csv` và `summary.json` sau 3 câu để kiểm tra model, token Gemini vào/ra (đầu ra gồm cả token suy luận) và thời gian từng câu. Đối chiếu chi phí GPU trên Modal và provider khi quyết định chạy tiếp.

Với WebApp triển khai ở chế độ public demo mặc định (giới hạn khách 10 câu Gemini và 5 lượt tải PDF mỗi ngày), hãy giữ `--admin` ngay từ lượt đầu và nhập `APP_ADMIN_TOKEN` khi được hỏi (hoặc đặt biến môi trường `RESEARCHDESK_BENCHMARK_ADMIN_TOKEN`). Nếu lỡ chạy quyền khách và chạm ngưỡng chuyển sang `qwen_fallback`, script sẽ hủy ngay lượt đó trước khi chạy xong và không ghi đè vào kết quả Gemini. Chế độ quản trị dùng hạn mức của tài khoản dịch vụ, có thể kết hợp với `--limit` và `--minutes` để chia nhỏ số lượt chạy.

```powershell
# Chạy toàn bộ tập. Các câu đã lưu trong cùng thư mục kết quả được bỏ qua.
.\.venv\Scripts\python.exe -X utf8 modal_deploy\benchmark_web.py --admin --batch all

# Chỉ chạy 48 câu mới, dừng gửi câu mới sau 30 phút.
.\.venv\Scripts\python.exe -X utf8 modal_deploy\benchmark_web.py --admin --batch new --minutes 30
```

`--limit 6` giới hạn tối đa 6 câu mới trong một lần gọi. `--minutes` kiểm tra trước khi gửi câu mới, nên câu đang chạy vẫn được chờ đến khi có kết quả. Chạy lại cùng lệnh với cùng URL để tiếp tục. Lưu thêm một bản bằng `--output` khi chủ động muốn đo lại từ đầu, chẳng hạn sau khi đổi phiên bản hoặc model.

`summary.csv` và từng tệp JSON được lưu trong `output/pdf/modal-60/results/`. `summary.json` tổng hợp trạng thái, độ trễ min/p50/p95/max, kết quả từ chối câu bẫy (`C1`, `C3`) và token Gemini vào/ra được báo. Tệp từng câu chứa câu trả lời đầy đủ, `verification_status`, nguồn trích và manifest. Cột `fact_hits` kiểm tra từ khóa, `abstained` kiểm tra phản hồi từ chối, và các cột `pages_*` đối chiếu tài liệu cùng trang trích dẫn. Đối chiếu đáp án gốc để chấm ý nghĩa và đúng vùng bằng chứng. Thời gian tính từ lúc gửi câu hỏi đến khi đọc được trạng thái cuối. Ô thời gian của câu phục hồi được để trống vì script đã bỏ lỡ thời điểm hoàn tất. Tệp `workspace.json` có thể chứa cookie của phiên khách, vì vậy chỉ chia sẻ báo cáo hoặc kết quả từng câu khi cần.

Thêm `--dry-run --batch all` để kiểm tra tệp và danh sách PDF ngay trên máy. Chế độ dry run dừng trước bước kết nối WebApp.

## Quản lý ứng dụng

[Script quản lý](toggle_cloud.ps1) hỗ trợ xem trạng thái, dừng và khởi động lại ứng dụng. Chọn lệnh tương ứng với thao tác cần thực hiện.

| Thao tác | PowerShell |
| --- | --- |
| Xem trạng thái | `.\modal_deploy\toggle_cloud.ps1 status` |
| Dừng | `.\modal_deploy\toggle_cloud.ps1 stop` |
| Khởi động lại | `.\modal_deploy\toggle_cloud.ps1 start` |
