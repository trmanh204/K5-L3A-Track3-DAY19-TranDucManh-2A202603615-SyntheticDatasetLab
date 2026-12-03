# Team

LAB 19 · Dataset từ environment của bạn. Nhóm 1–3 người · 105 phút trong buổi · nộp 12:45–13:00.

Hai phần: **environment** (task + verifier) và **dataset** (sinh → chấm → lọc). Nộp ba thứ: code, dataset, README một trang. Cách chấm: [RUBRIC.md](RUBRIC.md).

## Thông tin nhóm

- Tên nhóm (`TenNhom`, không dấu, không khoảng trắng): `TranDucManh`
- Lớp: `L3A`
- Nơi nộp (repo, notebook hoặc thư mục; hình thức tự do, miễn người khác mở ra và hiểu được): `https://github.com/trmanh204/K5-L3A-Track3-DAY19-TranDucManh-2A202603615-SyntheticDatasetLab`
- Task nhóm chọn: **MiniShop SQL Sandbox** — truy vấn SQLite thương mại điện tử 4 bảng (10 template nghiệp vụ) có **Dual-Snapshot Verifier** (Public DB + Hidden Snapshot DB) và sandbox chỉ đọc.

## Thành viên

| STT | Họ và tên | MSSV | Vai |
| --: | --------- | ---- | --- |
|   1 | Trần Đức Mạnh | 2A202603615 | Environment, Verifier (v1/v2 + Red-team), Dataset & README |
|   2 |           |      |     |
|   3 |           |      |     |

## Cá nhân

## TranDucManh-2A202603615

### Phần việc phụ trách

Phụ trách toàn bộ Phần 1 và Phần 2 (nhóm 1 thành viên):
- Phần 1 (Environment + Verifier + Red-team): `src/env.py`, `src/verifier.py`, `tests/test_redteam.py`.
- Phần 2 (Pipeline sinh, lọc, kiểm toán dataset & báo cáo): `src/generate.py`, `src/verify_dataset.py`, `data/` (`raw_rollouts.jsonl`, `dataset_sft.jsonl`, `dataset_dpo.jsonl`, `rejected_samples.jsonl`, `stats.json`), `data/pilot/`, `README.md`.

### Đóng góp cụ thể

- **Task & Environment:** Xây dựng `SQLSandboxEnv` trên SQLite 4 bảng (`customers`, `products`, `orders`, `order_items`) với `reset(seed)` sinh tất định cả Public DB lẫn Hidden Snapshot DB và `reference_solution` đảm bảo 100% task giải được và phân biệt được 2 snapshot.
- **Verifier & Red-team:** Verifier v2 kiểm 3 lớp: (1) đúng 1 khối ```` ```sql ```` và đúng 1 câu lệnh, (2) sandbox chỉ đọc (`PRAGMA query_only = ON`, chặn DML/DDL, giới hạn 200.000 SQLite VM ops chống treo, kiểm tra SHA-256 trạng thái DB), (3) đối chiếu kết quả trên cả Public DB lẫn Hidden Snapshot DB có giữ đúng thứ tự `ORDER BY` và dung sai số thực `0.015`. Đã viết 6 nhóm ca red-team trong `tests/test_redteam.py`: 4 ca (hardcode hằng số public DB, `DELETE` trước `SELECT`, nhồi nhiều khối SQL, đảo `ORDER BY`) lọt qua v1 nhưng bị v2 chặn sạch; 2 ca bổ sung (DoS `WITH RECURSIVE` vô hạn, output rỗng/DDL) đều bị v2 chặn đúng mã lỗi.
- **Dataset:** Sau pilot 40 lượt (`data/pilot/`, 27.5% PASS), chạy chính thức 180 lượt (`seed 0..29`, `k = 6`, `qwen2.5:3b` Q4_K_M trên Ollama local, `temperature = 0.7`): đạt **43/180 PASS (23.9%)**, giữ **37 mẫu SFT** sau dedupe (loại 6 mẫu PASS trùng), tạo **34 cặp DPO** từ **13 task hỗn hợp**, và lưu toàn bộ **143 mẫu bị loại** kèm lý do (`105` lỗi cú pháp/runtime SQLite, `30` sai kết quả logic, `2` thiếu block SQL, `6` trùng lặp). Phần chưa làm: chưa fine-tune model và 2 template khó (`T07`, `T08`) đạt `0/18` PASS (đã ghi rõ trong `README.md`).
- **AI coding assistant:** Có sử dụng AI coding assistant (**Antigravity / Gemini**) hỗ trợ thiết kế, viết code và soạn tài liệu; toàn bộ test, sinh dữ liệu và kiểm toán số liệu được chạy thực tế trên máy cục bộ.

### Bằng chứng

- Code & test: `src/env.py`, `src/verifier.py`, `src/generate.py`, `src/verify_dataset.py`, `tests/test_redteam.py`.
- Dataset & thống kê: `data/raw_rollouts.jsonl`, `data/dataset_sft.jsonl`, `data/dataset_dpo.jsonl`, `data/rejected_samples.jsonl`, `data/stats.json`.
- Lệnh tái lập & kiểm toán offline (không cần Ollama, chạy < 2 giây):
  - `python -m unittest tests/test_redteam.py -v` (9/9 test PASS, gồm 100/100 reference solution và 6 nhóm red-team v1 vs v2).
  - `python -m src.verify_dataset --data-dir data` (chấm lại toàn bộ 180 lượt từ `raw_rollouts.jsonl`, khớp 100% mọi con số sinh/giữ/loại).
