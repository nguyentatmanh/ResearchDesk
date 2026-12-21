# Agent 1 · Truy hồi tài liệu

[Retrieval](../../modes/hybrid/retrieval.py) nhận câu hỏi, các truy vấn con và phạm vi tài liệu đã chọn. Đầu ra chính là `retrieved_docs`, danh sách các đoạn đã xếp hạng để [Reader](../agent2_reader/README.md) xử lý.

## Phạm vi tài liệu

[RetrievalScope](../../core/retrieval_scope.py) giới hạn tài liệu và trang được phép sử dụng. Khi so sánh nhiều PDF, từng nhánh tìm trong tài liệu được giao. Các đoạn đã đọc trong `seen_chunks` cũng phải hợp lệ trong phạm vi hiện tại.

Ví dụ, khi hỏi trang 3 của tài liệu A, đoạn cùng số trang ở tài liệu B không đủ điều kiện. Trang vượt số trang của A dẫn đến `NOT_FOUND_IN_DOCUMENT`. Nếu trang tồn tại nhưng phần trích xuất thiếu bằng chứng, luồng có thể trả `INSUFFICIENT_EVIDENCE`.

## Truy hồi trên Modal

- [Hybrid pipeline](tools/hybrid_pipeline.py) kết hợp các danh sách kết quả tìm theo từ khóa bằng Reciprocal Rank Fusion. [FTS5](tools/fts5_search.py) và [BM25](tools/bm25.py) cung cấp các ứng viên.
- [Semantic pipeline](tools/semantic_pipeline.py) ưu tiên gọi `EmbeddingWorker` qua `REMOTE_EMBEDDING_URL`. Nếu để trống, yêu cầu đi qua `SpecialistGateway` tại `REMOTE_INFERENCE_URL`. [Chỉ mục vector](tools/vector_index.py) giúp tái sử dụng các vector đã lưu.
- [SpecialistGateway](../../../modal_deploy/modal_server.py) nhận các đoạn ứng viên qua `/api/rerank` và dùng Qwen3-Reranker-4B để xếp hạng lại khi bật rerank.
- Khi embedding lỗi, reranker vẫn có thể chấm các ứng viên tìm được bằng từ khóa. Xem trạng thái và lý do của từng bước trong `reasoning_trace`, nhất là khi worker trả HTTP 503.

## Kiểm thử

```powershell
python -m pytest -q src/tests/test_hybrid_retrieval_unification.py src/tests/test_remote_dense_retrieval.py
```
