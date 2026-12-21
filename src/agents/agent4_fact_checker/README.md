# Agent 4 · Kiểm chứng nhận định

Fact Checker đối chiếu từng nhận định trong `claims` với các đoạn trích và đơn vị nguồn. Khi điều tra một câu bị bác, bắt đầu từ `rejected_claims`, lấy lý do kiểm chứng và lần theo mã bằng chứng về đoạn gốc.

## Những gì được kiểm tra

- [Fact Checker](../../modes/hybrid/fact_checker.py) xét họ mô hình đã tạo bản nháp khi chọn bộ kiểm chứng. Trên Modal, [SpecialistGateway](../../../modal_deploy/modal_server.py) cung cấp `/api/factcheck` để đối chiếu nhận định với bằng chứng bằng mô hình NLI.
- [Bộ kiểm chứng](../../core/verifier.py) kiểm tra liên kết nguồn, số liệu, ngày tháng và tính nhất quán của nhận định.
- [Quy tắc ngữ nghĩa](../../core/claim_semantics.py) kiểm tra chủ thể, phủ định, chiều so sánh, đơn vị, tập dữ liệu và các phép tính được hỗ trợ. Ví dụ, số 87% ở cột Test Accuracy không chứng minh Test Recall cũng đạt 87%.
- [Kiểm tra khả năng trả lời](../../core/answerability.py) đối chiếu đại lượng được hỏi. Nếu người dùng hỏi công suất, một đoạn chỉ nêu độ trễ vẫn thiếu dữ liệu cần thiết.

## Đọc kết quả

`verified_claims` chứa các nhận định được chấp nhận. `rejected_claims` ghi những nhận định bị bác. `evidence_gaps` mô tả thông tin còn thiếu để Supervisor cân nhắc tìm lại. Xem `verification_summary` cùng [trạng thái kiểm chứng](../../core/schemas.py) của toàn câu trả lời.

| `verification_status` | Ý nghĩa |
| --- | --- |
| `SUPPORTED` | Bằng chứng hỗ trợ câu trả lời. |
| `PARTIAL_EVIDENCE` | Chỉ một phần nội dung có đủ bằng chứng. |
| `CONTRADICTED` | Bằng chứng mâu thuẫn với nhận định. |
| `INSUFFICIENT_EVIDENCE` | Chưa đủ bằng chứng để xác nhận. |
| `VERIFICATION_FAILED` | Bước kiểm chứng gặp lỗi. |

## Kiểm thử

```powershell
python -m pytest -q src/tests/test_verification_status_5state.py src/tests/test_researchdesk_integrity.py
```
