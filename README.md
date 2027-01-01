<div align="center">

<img src="src/web/assets/icons/researchdesk-logo.svg" alt="ResearchDesk Logo" width="84" height="84" />

# ResearchDesk

**Hệ thống Trợ lý Nghiên cứu Khoa học Đa Tác Tử (Multi-Agent RAG) có Đối soát NLI Chống Ảo Giác & Trích Dẫn Khoanh Vùng Trực Tiếp Trên PDF Gốc**

[![CI Baseline](https://github.com/nguyentatmanh/ResearchDesk/actions/workflows/research-baseline.yml/badge.svg)](https://github.com/nguyentatmanh/ResearchDesk/actions/workflows/research-baseline.yml)
[![Docker GHCR](https://github.com/nguyentatmanh/ResearchDesk/actions/workflows/publish-docker.yml/badge.svg)](https://github.com/nguyentatmanh/ResearchDesk/pkgs/container/researchdesk)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-22C55E.svg)](LICENSE)
[![Live Demo](https://img.shields.io/badge/Live%20Demo-Modal%20Cloud-2563EB)](https://nguyentatmanh--researchdesk.us-east.modal.run)

[Dùng thử trực tuyến](https://nguyentatmanh--researchdesk.us-east.modal.run) · [Kiến trúc hệ thống](#architecture) · [Kết quả Benchmark](#benchmarks) · [Chạy nhanh](#quick-start) · [Triển khai Modal Cloud](#modal-deploy) · [Hạn chế & Khó khăn](#limitations)

</div>

---

## Tổng quan

**ResearchDesk** là nền tảng **Multi-Agent Scientific RAG** hoàn chỉnh xây dựng trên **LangGraph**, **FastAPI**, **PDF.js** và **Modal Serverless GPU**. Thay vì gọi LLM đơn lẻ dễ bịa số liệu, mọi nhận định, công thức toán học và bảng biểu trong câu trả lời đều đi qua **quy trình kiểm chứng NLI chéo khác họ mô hình (Cross-Family Verification)** và được neo trực tiếp tới **tọa độ bounding-box chính xác trên từng trang PDF gốc**.

### Tính năng nổi bật

- **Điều phối 7 tác tử Hub-and-Spoke (LangGraph):** `Supervisor` điều phối 6 tác tử chuyên biệt (`Scout`, `Retrieval`, `Reader`, `Summarizer`, `Fact-Checker`, `Writer`) với giao thức bàn giao có kiểu dữ liệu rõ ràng, giới hạn thử lại, truy hồi song song đa tài liệu và hậu kiểm trích dẫn xác định.
- **Kiểm chứng chống ảo giác 2 vòng khác họ mô hình:** Áp dụng quy tắc bất biến không tự chấm bài (`STRICT_LOCAL_ROLES`). Bản nháp do **Gemini API** tổng hợp được đối soát độc lập ở Vòng 1 bằng **XLM-RoBERTa-large-XNLI fine-tune (FP16)** và tự động gom batch chuyển Vòng 2 cho **Qwen3-32B** với các ca khó (dịch chéo Anh↔Việt, công thức toán, bảng nhiều cột).
- **Khoanh vùng trích dẫn PDF & Diễn hoạt Agent trực tiếp:** Bấm vào bất kỳ chỉ số trích dẫn `[1]–[N]` nào để nhảy thẳng tới đoạn văn, công thức hoặc bảng biểu được highlight chính xác trên trang PDF gốc; xem lại từng bước suy luận và kết luận NLI qua **Sơ đồ Agent (Motion Studio)** và **Diễn hoạt PDF (PDF Theatre)**.
- **Hạ tầng Modal Triple-L4 Zero-Idle-Burn:** Cả 3 container GPU NVIDIA L4 và WebApp CPU đều tự động tắt về `min_containers=0` (`0 USD` khi rảnh), kèm chế độ **Demo tương tác 0 đồng** (bài báo *Attention Is All You Need*, Vaswani et al., 2017) cho phép trải nghiệm ngay mà không tốn GPU hay API.
- **Giao diện đa thiết bị & Bảo vệ 6 lớp:** Giao diện Web PWA thuần HTML/CSS/JS tối ưu cho Desktop, iPad và Điện thoại; hỗ trợ Sáng/Tối, 4 hiệu ứng mùa, cô lập phiên người dùng bằng cookie HMAC ẩn danh (không cần đăng nhập), **BYOK (nhập Gemini API Key cá nhân)** và hệ thống chống spam/chống bào GPU 6 lớp.

---

<a id="architecture"></a>
## Kiến trúc hệ thống

```mermaid
flowchart TB
    User["Giao diện ResearchDesk Web PWA<br/>(Desktop · iPad · Mobile · PDF.js · Motion Studio)"]
    API["FastAPI Backend + SSE Stream<br/>(Cô lập phiên HMAC · Chống spam 6 lớp · BYOK · SQLite)"]
    Sup["Supervisor Hub & Bộ lập kế hoạch<br/>(LangGraph StateGraph)"]

    subgraph Agents["6 Tác tử Chuyên môn hóa"]
        A0["Agent 0: Scout<br/>Tìm bài báo ArXiv · OpenAlex"]
        A1["Agent 1: Retrieval<br/>BM25/FTS5 + Dense RRF"]
        A2["Agent 2: Reader<br/>PyMuPDF 2D + Vision chọn lọc"]
        A3["Agent 3: Summarizer<br/>Tổng hợp + Phê bình nội bộ"]
        A4["Agent 4: Fact-Checker<br/>Đối soát NLI 2 vòng khác họ"]
        A5["Agent 5: Writer<br/>Báo cáo KaTeX + Hậu kiểm trích dẫn"]
    end

    subgraph Cloud["Hạ tầng suy luận Hybrid (gemini_first)"]
        Gemini["Google Gemini API<br/>(Xoay vòng đa Key / BYOK · Vision)"]
        L4_1["Modal L4 #1: EmbeddingWorker<br/>Qwen3-Embedding-8B (BF16, 4096d)"]
        L4_2["Modal L4 #2: SpecialistGateway<br/>Qwen3-Reranker-4B LoRA (BF16)<br/>XLM-R Large XNLI (FP16)"]
        L4_3["Modal L4 #3: ReasoningWorker<br/>Qwen3-32B-bnb-4bit (Scale-to-Zero)"]
    end

    User <--> API
    API <--> Sup
    Sup <--> A0 & A1 & A2 & A3 & A4 & A5
    A1 --> L4_1 & L4_2
    A2 -. "Hình vẽ, Công thức & Bảng khó" .-> Gemini
    A3 & A5 --> Gemini
    A3 & A5 -. "Dự phòng khi hết quota" .-> L4_3
    A4 --> L4_2
    A4 -. "Trọng tài chéo Vòng 2" .-> L4_3
```

---

## Phân công Tác tử & Mô hình trong chế độ Hybrid (`gemini_first`)

| Tác tử | Động cơ chạy chính | Vai trò & Độ chính xác | Dự phòng / Cơ chế bảo vệ |
| :--- | :--- | :--- | :--- |
| **Supervisor / Planner** | Cục bộ xác định + Gemini API *(chỉ gọi cho câu phức tạp `HIGH` / ≥ 2 PDF)* | Phân rã truy vấn con & lập Research DAG | Tiết kiệm ~35–50% quota Gemini cho câu hỏi 1 tài liệu |
| **Agent 0 — Scout** | API công khai **ArXiv + OpenAlex** | Tự động tìm và nạp thêm bài báo học thuật (`Auto-Scout`) | Dự phòng qua Gemini Academic Explorer |
| **Agent 1 — Retrieval** | **Modal GPU L4 #1 & #2** (`STRICT_LOCAL_ROLES`) | `Qwen/Qwen3-Embedding-8B` (BF16, 4096 chiều) + `Qwen/Qwen3-Reranker-4B` LoRA (`07_reranker_qwen3`, BF16) | Hợp nhất SQLite FTS5 + BM25 + RRF trên CPU |
| **Agent 2 — Reader** | **PyMuPDF CPU** + **Gemini Vision chọn lọc** | Bóc tách chuẩn văn bản 2 cột/bảng thường trên CPU; gọi Vision *chỉ khi* cần đọc hình vẽ, công thức LaTeX, trang scan hoặc bảng bị lỗi | Lưu cache theo mã băm SHA-256 ảnh trang; dự phòng Tesseract OCR |
| **Agent 3 — Summarizer** | **Gemini API** *(cấu hình qua `DEFAULT_LLM_MODEL`, mặc định `gemini-2.5-flash` trên Modal WebApp / xoay vòng đa key)* | Tổng hợp ngữ cảnh dài kèm bộ phê bình nội bộ (`Inner Critic`) | Tự động chuyển sang `Qwen3-32B-bnb-4bit` trên Modal L4 #3 |
| **Agent 4 — Fact-Checker** | **Modal GPU L4 #2 & #3** (`STRICT_LOCAL_ROLES`, không dùng Gemini) | **Vòng 1:** `XLM-RoBERTa-large-XNLI` fine-tune (`04_agent4_fact_checker`, FP16)<br>**Vòng 2:** Trọng tài chéo `Qwen3-32B` (batch) cho Anh↔Việt, bảng biểu & toán học | Bộ kiểm tra xác định số liệu, ngày tháng và ràng buộc thực thể |
| **Agent 5 — Writer** | **Gemini API** + **Citation Audit trên CPU** | Biên soạn báo cáo Markdown/KaTeX chuẩn học thuật kèm `[1]–[N]` | Hậu kiểm nguyên văn ranh giới từ và tọa độ trang/bounding-box |

---

<a id="benchmarks"></a>
## Kết quả đánh giá & Benchmark có kiểm chứng

Toàn bộ chỉ số dưới đây được ghi nhận trực tiếp trong [`modal_deploy/model_registry.json`](modal_deploy/model_registry.json) và thư mục [`docs/benchmarks/`](docs/benchmarks/).

### Cụm mô hình chuyên biệt (Fine-Tuned trên tập Blind Holdout)

| Vai trò | Mô hình nền & Trọng số Fine-Tune | Định dạng | Chỉ số thực nghiệm |
| :--- | :--- | :---: | :--- |
| **Embedding** | `Qwen/Qwen3-Embedding-8B` (MRL 4096d) | `BF16 + SDPA` | Truy hồi ngữ nghĩa song ngữ Anh–Việt có chỉ dẫn truy vấn |
| **Reranker** | `Qwen/Qwen3-Reranker-4B` + LoRA `07_reranker_qwen3` | `BF16 + SDPA` | **nDCG@5 = `0.9292`** (ViQuAD `0.9874` · QASPER `0.8710`) |
| **Fact-Checker NLI** | `joeddav/xlm-roberta-large-xnli` (`04_agent4_fact_checker`) | `FP16` | **ViFact Macro-F1 = `0.9058`** · SciFact `0.6594` · **Cổng M0 `60/60` đạt & `60/60` bắt bẫy** · `0` lỗi `CONTRADICT → SUPPORT` |
| **Trọng tài chéo** | `unsloth/Qwen3-32B-bnb-4bit` | `NF4 + BF16 compute` | Thẩm định chéo Vòng 2 & dự phòng khi hết quota Gemini |

### Thực nghiệm End-to-End trên SciEGQA-Bench (60 câu · Hybrid)

Đánh giá trực tiếp trên **57 câu phân tầng cân bằng** trích từ bộ benchmark công khai **[SciEGQA-Bench](https://arxiv.org/abs/2511.15090)** (*ACM SIGKDD 2027 Datasets & Benchmarks Track*, 11 bài báo PDF khoa học đa lĩnh vực: `19 SPSR`, `19 SPMR`, `19 MPMR`) kết hợp **3 câu đối chứng tiếng Việt** (`2` câu không có đáp án chống bịa đặt, `1` câu so sánh đa tài liệu), chạy qua [`modal_deploy/benchmark_web.py`](modal_deploy/benchmark_web.py) ở chế độ `hybrid` (`gemini-3.5-flash-lite` + cụm 3 GPU L4 Modal):

| Chỉ số đánh giá | Kết quả | Ghi chú phân tích |
| :--- | :---: | :--- |
| **Hoàn thành kỹ thuật** | **`60/60` (`100%`)** | Không lỗi crash/timeout toàn lượt (`59,2` phút tổng) |
| **Fact Recall** *(khớp từ khóa tự động)* | **`64,6%`** (`84/130`) | `SPSR 71,1%` · `SPMR 72,1%` · `MPMR 45,9%` · Đa tài liệu `80,0%` (`4/5`) |
| **Khớp đủ từ khóa & đúng trang nguồn** | **`41,4%`** (`24/58`) | Gồm `13 SUPPORTED`, `8 PARTIAL_EVIDENCE`, `3 CONTRADICTED` *(nhánh Figure)* |
| **Citation F1** *(Recall / Precision)* | **`69,4%`** | Recall `65,4%` (`51/78`) · Precision `73,9%` (`51/69`) |
| **Từ chối câu không có đáp án** | **`2/2` (`100%`)** | Từ chối cứng trên câu có đáp án: `9/58` (`15,5%`) |
| **Độ trễ (`p50` / `p95`) & GPU nặng** | **`46,5s` / `122,2s`** | `Qwen3-32B` chỉ kích hoạt `27` lượt trên `17` câu (`100%` leo thang NLI/toán) |

> **Quy tắc chấm & điểm cần cải thiện:** Chỉ chấm trên **phần trả lời chính** (loại bỏ *Audit Ledger*, danh mục nguồn và nhận định bị bác bỏ); không cộng điểm khi hệ thống từ chối. Kết quả cho thấy hệ thống mạnh trên truy vấn 1 trang và đa phương thức cùng trang (`SPSR`/`SPMR`), nhưng còn yếu ở nhóm suy luận chéo nhiều trang ghép **Figure + Table** (`MPMR`: `15,8%` đủ đồng thời từ khóa và trang nguồn).

### Kiểm chứng cơ chế & hồi quy nội bộ

- **Cổng hồi quy cơ chế M0 (`src/eval/m0_regression_gate.py`):** Vượt qua `60/60` trích dẫn hợp lệ và chặn `60/60` câu bẫy đối kháng (`0` lỗi hạ cấp `CONTRADICT → SUPPORT`).
- **Bộ kiểm thử PDF khó (`docs/benchmarks/real_llm_eval/v2_baseline/benchmark_6groups_report.md`):** Đạt `100%` độ chính xác trên thứ tự đọc 2 cột, bóc tách ô bảng đa tầng tiêu đề, nối bảng qua trang, khôi phục công thức và đọc biểu đồ/sơ đồ (`EvidenceUnit` schema completeness = `1.0`).
- **Baseline hồi quy 25 câu thực tế (`docs/benchmarks/live_25q_regression_baseline.json`):** Đạt `25/25` câu hỏi (`0` ảo giác ghi nhận trên bộ Wave 16.5 + 6 lĩnh vực mới hoàn toàn gồm bài báo toán arXiv, bảng y sinh BioBERT, khảo sát IEEE, ung thư lâm sàng ML4H và tài liệu DeepMind GraphCast 102 trang).*

<sub>*Các chỉ số thực nghiệm trên bộ đánh giá cố định; không phải cam kết tuyệt đối 0% sai sót trên mọi bộ dữ liệu ngoài miền bất kỳ.</sub>

---

<a id="quick-start"></a>
## Hướng dẫn chạy nhanh

### Cách 1 — Trải nghiệm trực tuyến ngay (Demo 0 đồng)

Truy cập **[https://nguyentatmanh--researchdesk.us-east.modal.run](https://nguyentatmanh--researchdesk.us-east.modal.run)** và bấm **"Xem Demo tương tác (Miễn phí $0)"** để xem đầy đủ quy trình 7 Agent, kiểm chứng NLI 2 vòng và trích dẫn khoanh vùng trên PDF gốc mà không cần cấu hình hay API Key.

### Cách 2 — Chạy nhanh bằng Docker (GitHub Packages / GHCR)

```bash
docker run -d \
  --name researchdesk \
  -p 8000:8000 \
  -e GEMINI_API_KEY="your_gemini_api_key" \
  -e EXECUTION_MODE="gemini" \
  -e APP_DEV_MODE="true" \
  ghcr.io/nguyentatmanh/researchdesk:latest
```

> Với môi trường không phải `localhost`, bỏ `APP_DEV_MODE="true"` và thay bằng `-e APP_AUTH_PASSWORD="mat_khau_cua_ban"` (hoặc bật `-e APP_PUBLIC_DEMO_MODE="true"`).

Hoặc chạy bằng Docker Compose (tự gắn volume lưu SQLite và tài liệu PDF):

```bash
cp .env.example .env
# Điền GEMINI_API_KEY, đặt APP_DEV_MODE=true (hoặc APP_AUTH_PASSWORD)
# và bổ sung REMOTE_INFERENCE_URL nếu dùng cụm GPU Modal
docker compose up -d --build
```

Sau đó mở trình duyệt tại `http://localhost:8000`.

### Cách 3 — Chạy trực tiếp bằng Python trên máy cá nhân

**Yêu cầu:** Python `3.11+`, Tesseract OCR (`tesseract-ocr`, gói ngôn ngữ `eng` và `vie`), tùy chọn Node.js `20+` để chạy test giao diện Motion.

```bash
git clone https://github.com/nguyentatmanh/ResearchDesk.git
cd ResearchDesk

python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# Linux / macOS:
# source .venv/bin/activate

pip install --upgrade pip
pip install -r requirements.txt

cp .env.example .env
# Mở .env: điền GEMINI_API_KEY và đặt APP_DEV_MODE=true (cho localhost không mật khẩu)
# hoặc đặt APP_AUTH_PASSWORD để bật màn hình đăng nhập
python src/main.py --serve --port 8000
```

Chạy nhanh qua dòng lệnh (CLI):

```bash
python src/main.py --pdf path/to/paper.pdf --query "Tóm tắt đóng góp chính và số liệu Bảng 1" --mode hybrid
```

---

<a id="modal-deploy"></a>
## Triển khai Modal Serverless (Zero-Idle-Burn)

Hệ thống tách thành 2 ứng dụng độc lập trên Modal (`modal_deploy/modal_server.py` cho cụm 3 GPU L4 và `modal_deploy/modal_web.py` cho WebApp CPU kèm Volume v2 bền vững). Xem hướng dẫn chi tiết và cách chạy benchmark tự động tại [`modal_deploy/README.md`](modal_deploy/README.md):

```powershell
# 1. Tải gói trọng số fine-tune lên Modal Volume (multi-agent-rag-weights)
.\modal_deploy\upload_weights.ps1

# 2. Tạo Modal Secret ban đầu (Gemini keys, REMOTE_INFERENCE_TOKEN, cấu hình Hybrid)
.\modal_deploy\setup_secrets.ps1

# 3. Triển khai cụm GPU chuyên biệt (3 container L4, tự ngủ min_containers=0)
python -m modal deploy modal_deploy/modal_server.py

# 4. Cập nhật 2 URL GPU vừa cấp vào Secret rồi triển khai WebApp CPU (2 core / 4GB RAM + Volume v2)
.\modal_deploy\setup_secrets.ps1
python -m modal deploy modal_deploy/modal_web.py

# 5. (Tùy chọn) Kiểm tra nhanh toàn bộ endpoint GPU và dấu vân tay trọng số
python modal_deploy/smoke_test.py <MODAL_GATEWAY_URL> <REMOTE_INFERENCE_TOKEN> --skip-generate
```

Tạm tắt hoặc bật lại dịch vụ bất cứ lúc nào mà vẫn giữ nguyên dữ liệu trên Volume:

```powershell
.\modal_deploy\toggle_cloud.ps1 status  # Xem trạng thái ứng dụng
.\modal_deploy\toggle_cloud.ps1 stop    # Dừng dịch vụ ($0 khi không dùng)
.\modal_deploy\toggle_cloud.ps1 start   # Triển khai lại nhanh
```

---

## Kiểm thử & CI/CD

Mọi commit và pull request đều được kiểm tra tự động qua [`.github/workflows/research-baseline.yml`](.github/workflows/research-baseline.yml) và tự động đóng gói Docker image lên GHCR qua [`.github/workflows/publish-docker.yml`](.github/workflows/publish-docker.yml):

```bash
# Kiểm tra cú pháp Python toàn dự án
python -m compileall -q src kaggle modal_deploy

# Chạy bộ unit & contract tests (Linux/macOS — 1.180+ bài kiểm thử Python)
PYTHONPATH=src:. PYTHON_DOTENV_DISABLED=1 python -m pytest src/tests -q -m "not integration"

# Chạy kiểm thử hợp đồng diễn hoạt Motion UI V2 (Node.js)
node --test src/tests/motion/session.test.cjs src/tests/motion/playback.test.cjs
```

Trên Windows PowerShell, đặt biến môi trường trước khi chạy `pytest`:

```powershell
$env:PYTHONPATH = "src;."; $env:PYTHON_DOTENV_DISABLED = "1"
python -m pytest src/tests -q -m "not integration"
```

---

## Cấu trúc thư mục

```text
ResearchDesk/
├── .github/workflows/       # Workflow CI kiểm thử, đẩy Docker lên GHCR & deploy Modal
├── modal_deploy/            # Server GPU Triple-L4, WebApp CPU, benchmark_web.py, model_registry.json & script vận hành
├── kaggle/                  # Gateway & notebook huấn luyện/chạy worker trên Kaggle Dual T4
├── docs/benchmarks/         # Báo cáo đánh giá blind holdout, đối chứng 6 nhóm & baseline 25 câu
├── src/
│   ├── agents/              # 6 tác tử (scout, retrieval, reader, summarizer, fact_checker, writer)
│   ├── api/                 # FastAPI backend, cookie HMAC, chống spam 6 lớp, sessions & SSE stream
│   ├── core/                # LangGraph StateGraph, supervisor hub, verifier NLI, PDF ingest & Vision
│   ├── modes/               # 6 chế độ cô lập (hybrid, gemini, gpu_finetune, gpu_max, cpu_max, cpu_min)
│   ├── eval/                # Cổng hồi quy M0, strict metrics, theo dõi MLOps & xuất dữ liệu phản hồi
│   ├── utils/               # Client đa key Gemini/Modal, Domain Guard, SymPy solver, JSON repair & song ngữ
│   ├── web/                 # Giao diện ResearchDesk PWA thuần HTML/CSS/JS, PDF.js & Motion Studio V2
│   └── tests/               # 1.180+ kiểm thử Python và kiểm thử Motion UI xác định trên Node.js
├── Dockerfile               # Đóng gói container sản xuất (Python 3.11 + Tesseract Anh/Việt)
├── docker-compose.yml       # Cấu hình chạy trọn bộ cục bộ qua Docker Compose
└── requirements.txt         # Danh sách thư viện phụ thuộc
```

---

## Bảo mật, Cô lập phiên & Chống lạm dụng

- **Cô lập phiên không cần đăng nhập:** Mỗi trình duyệt tự động nhận một cookie ẩn danh `researchdesk_vid` ký HMAC (`HttpOnly`), tách biệt hoàn toàn lịch sử chat, tài liệu tải lên và phiên nghiên cứu của từng người dùng trong khi vẫn chia sẻ tài liệu mẫu chỉ đọc.
- **Bảo vệ 6 lớp chống spam & chống bào GPU (`src/api/quota.py`):** Giới hạn đa định danh băm SHA-256 có salt (IP + subnet `/24` hoặc `/64` + cookie phiên + `X-Device-Id`), giới hạn cứng số lượt fallback `Qwen3-32B`, chặn gửi dồn & gửi trùng trong 15 giây, giới hạn đồng thời, cooldown dùng chung cho `/api/remote/warmup` và cầu dao tổng theo ngày.
- **Bảo mật BYOK:** Gemini API Key cá nhân người dùng nhập (`X-Gemini-Api-Key`) chỉ lưu tại `localStorage` của trình duyệt và dùng tạm trên bộ nhớ từng request — không bao giờ ghi vào SQLite hay log máy chủ.
- **Bảo vệ API quản trị & chống SSRF:** Các endpoint thay đổi cấu hình hệ thống, xóa cache, chẩn đoán hoặc đổi URL GPU đều yêu cầu `APP_ADMIN_TOKEN`.

---

<a id="limitations"></a>
## Hạn chế & Khó khăn trong quá trình phát triển

Trong quá trình xây dựng, huấn luyện và triển khai thực tế, hệ thống đối mặt với một số thách thức kỹ thuật và giới hạn tài nguyên cần lưu ý:

- **Ràng buộc phần cứng khi Fine-tune (`LoRA` / `QLoRA` / `NLI`):**
  - Do giới hạn VRAM trên môi trường GPU phổ thông (Kaggle Dual T4 `2×16 GB` và Modal `L4 24 GB`), các mô hình phải lượng tử hóa 4-bit (`NF4` / `QLoRA`), giới hạn độ dài ngữ cảnh đầu vào và tách thành nhiều adapter chuyên biệt thay vì fine-tune toàn tham số trên mô hình cỡ lớn.
  - Mô hình NLI Vòng 1 (`XLM-RoBERTa-large`) đạt điểm cao trên tiếng Việt (`ViFact Macro-F1 = 0.9058`), nhưng độ bao phủ trên lập luận khoa học phức tạp tiếng Anh (`SciFact = 0.6594`) vẫn còn hạn chế — buộc hệ thống phải kết hợp thêm vòng trọng tài `Qwen3-32B` và bộ quy tắc đối soát số liệu/đơn vị xác định.
- **Giới hạn hạn mức & độ ổn định của Gemini API Key:**
  - Vì mỗi truy vấn đa tác tử cần trung bình **~4,7 lượt gọi Gemini thành công** (tổng hợp, đọc hình ảnh `figure_vision`, đọc công thức, viết báo cáo và vòng lặp sửa lỗi), API key cá nhân rất dễ chạm trần giới hạn request theo phút/ngày (**RPM/RPD**) khi chạy số lượng lớn — đòi hỏi cơ chế xoay vòng nhiều key, BYOK và fallback sang `Qwen3-32B`.
  - Độ ổn định phụ thuộc hạ tầng API bên ngoài: riêng lượt benchmark 60 câu ghi nhận **28 lỗi HTTP** phải thử lại (chủ yếu là `22` lỗi quá tải `503` từ phía Google và `2` lỗi `404` trên một số model fallback cho nhánh đọc ảnh).
- **Chi phí GPU Modal & độ trễ khởi động nguội (*Cold Start*):**
  - Kiến trúc `min_containers=0` (scale-to-zero) giúp không tốn tiền khi rảnh, nhưng đổi lại mỗi khi container GPU bị ngủ đông sẽ phát sinh thời gian nạp lại trọng số `4B–32B` từ Volume vào VRAM. Kết hợp với quy trình kiểm chứng nhiều bước, độ trễ trung vị ở mức `p50 = 46,5s` (`p95 = 122,2s`) — phù hợp cho tác vụ phân tích sâu hơn là hỏi-đáp tức thì dưới vài giây.
  - Chi phí ước tính tham khảo cho 1 lượt benchmark 60 câu vào khoảng `~1,5–2,3 USD` GPU Modal (3 container L4 trong ~59 phút) và `~0,33–0,35 USD` Gemini API *(cần đối chiếu hóa đơn billing thực tế)*. Do ràng buộc ngân sách GPU và hạn mức RPD, thực nghiệm hiện thực hiện trên mẫu phân tầng 60 câu thay vì toàn bộ 1.623 câu của `SciEGQA-Bench`.
- **Trích xuất bảng PDF phức tạp & suy luận đa trang (`MPMR`):**
  - Các bảng khoa học có ô gộp nhiều dòng, mất đường kẻ hoặc bị gộp thành một dòng khi bóc tách PDF vẫn có thể làm Fact Checker/Citation Audit từ chối nhầm ở các câu tính toán nhiều bước hoặc phủ định theo cột.
  - Nhóm câu hỏi cần ghép chéo **biểu đồ (Figure) ở một trang với bảng số liệu (Table) ở trang khác** (`MPMR`) hiện vẫn là điểm yếu lớn nhất (`15,8%` khớp đồng thời từ khóa và trang nguồn).
- **Phạm vi đánh giá hiện tại:**
  - Bộ benchmark 60 câu chạy qua FastAPI local nối cụm GPU Modal + Gemini (chưa đo trọn vẹn trên container WebApp Linux của Modal), và chỉ số `Fact Recall = 64,6%` mới là khớp từ khóa tự động trên phần trả lời chính — chưa thay thế hoàn toàn việc thẩm định ngữ nghĩa thủ công.

---

## Giấy phép & Tác giả

Dự án phát hành theo giấy phép **MIT License** — xem chi tiết tại [`LICENSE`](LICENSE).

Phát triển và duy trì bởi **[Nguyễn Tất Mạnh](https://github.com/nguyentatmanh)**.
