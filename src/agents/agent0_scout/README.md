# Agent 0 · Tìm bài báo

[ScoutAgent.run](node.py) nhận `query` và các đường dẫn `pdf_path` hoặc `pdf_paths`. Nếu mọi đường dẫn đã chọn đều là tệp hợp lệ, Scout chuyển chúng sang bước tiếp theo. Khi thiếu tài liệu và `auto_scout` tắt, Scout trả `WAITING_FOR_DOCUMENT`.

## Cách tìm và chọn bài

1. [Phân tích ý định](query_expander.py) quyết định tìm kiếm, hỏi lại hoặc từ chối. Hai trường hợp sau trả `CLARIFICATION_NEEDED` hoặc `OUT_OF_SCOPE`.
2. Với chủ đề ngoài STEM, Scout thử [OpenAlex](openalex_scout.py) rồi [Gemini](gemini_scout.py). Nhánh [arXiv](arxiv_client.py) tìm theo nhiều truy vấn và thử lại bằng truy vấn học thuật nếu danh sách rỗng.
3. [Bộ xếp hạng](paper_ranker.py) loại các bản ghi thiếu ID hoặc trùng ID. Scout giữ tối đa ba ứng viên arXiv có điểm từ 2,0 và [tải bài đứng đầu](downloader.py). Khi điểm bằng nhau, bài mới hơn được ưu tiên.
4. Nếu arXiv thiếu ứng viên đạt ngưỡng, Scout thử OpenAlex rồi Gemini. Kết quả thành công có `scout_decision=success` và đường dẫn đến PDF. Kiểm tra `NO_RELEVANT_PAPERS` khi thiếu ứng viên, `DOWNLOAD_FAILED` khi thiếu bản toàn văn.

## Điểm xếp hạng arXiv

Mặc định, mỗi từ khóa khớp tiêu đề được 3 điểm. Nếu từ đó chỉ khớp tóm tắt, bài được thêm 1 điểm. Bộ xếp hạng ưu tiên `academic_keywords` và dùng câu hỏi gốc khi chuỗi này trống. Ví dụ, với truy vấn `graph retrieval`, bài có cả hai từ trong tiêu đề được 6 điểm. Bài chỉ có cả hai từ trong tóm tắt được 2 điểm.

Khi đặt `ALLOW_ONLINE_EMBEDDING_DOWNLOAD=1`, Scout thử nạp `all-MiniLM-L6-v2` qua Sentence Transformers. Lần đầu có thể cần tải model. Khi mã hóa thành công, tổng điểm cộng thêm bốn lần độ tương đồng cosine. Bài có 0 từ khóa khớp cần độ tương đồng ít nhất 0,82. Nếu nạp hoặc mã hóa thất bại, thành phần ngữ nghĩa bằng 0.

Để kiểm tra một ứng viên, xem `match_count`, `semantic_similarity` và `relevance_score` trong kết quả của `rank_and_select_papers`.

## Kiểm thử

```powershell
python -m pytest -q src/tests/test_discovery_contract.py -k scout
```
