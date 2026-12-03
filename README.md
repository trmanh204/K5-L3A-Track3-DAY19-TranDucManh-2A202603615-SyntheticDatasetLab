# LAB 19 · MiniShop SQL Sandbox — Verifiable Synthetic Dataset

Dựng môi trường truy vấn SQL nghiệp vụ thương mại điện tử trên SQLite có **Dual-Snapshot Verifier** (chấm ngữ nghĩa trên cả DB công khai và DB ẩn), kiểm thử phá verifier (red-team v1 → v2), và sinh/lọc dataset SFT + DPO bằng model mở chạy local (`qwen2.5:3b` qua Ollama). Không dùng thư viện ngoài (thuần Python 3.12 stdlib + `sqlite3`).

## 1. Environment & Task ([`src/env.py`](src/env.py))

* **Cấu trúc 4 phần chuẩn:**
  * `reset(seed)`: Từ số nguyên `seed`, sinh tất định 1 **Public DB** (4 bảng: `customers`, `products`, `orders`, `order_items`), 1 **Hidden Snapshot DB** (cùng schema 100%, khác toàn bộ ID và dữ liệu), 1 câu hỏi nghiệp vụ thuộc 10 template (`T01`–`T10`, gồm `JOIN` 2–4 bảng, `NOT EXISTS`, tương quan trung bình danh mục, `COUNT(DISTINCT)`, tỷ lệ hủy, giá trị trung bình cấp đơn, doanh thu tháng vượt trung bình, `ROW_NUMBER()`), và 1 `reference_sql` đã kiểm chứng giải được (kết quả không rỗng trên cả 2 DB và khác nhau giữa Public/Hidden).
  * `actions`: Một câu truy vấn SQLite chỉ đọc (`SELECT`/`WITH`) bọc trong đúng 1 khối ```` ```sql ... ``` ````.
  * `step(action)`: Trích xuất SQL, chạy trong SQLite in-memory và trả trạng thái kèm kết quả chấm.
  * `verify(state)`: Trả về `(PASS/FAIL, reason_code, detail)`.
* **Kiểm chứng lời giải tham chiếu:** `30/30` seed chính thức (và `100/100` seed mở rộng trong unit test) đạt **100% PASS** trên cả v1 và v2 trước khi chạy model.

## 2. Verifier v2 & Tự thử lừa (Red-team: [`src/verifier.py`](src/verifier.py), [`tests/test_redteam.py`](tests/test_redteam.py))

Verifier **v2** chấm qua 3 lớp: (1) **Định dạng & chống nhồi** (đúng 1 khối SQL, đúng 1 câu lệnh, không rỗng/quá 6.000 ký tự); (2) **Sandbox chỉ đọc & chống treo** (loại comment/chuỗi rồi chặn từ khóa DML/DDL, bật `PRAGMA query_only = ON`, giới hạn 200.000 SQLite VM ops bằng `set_progress_handler`, kiểm tra bất biến SHA-256 toàn bộ DB trước/sau thực thi); (3) **Dual-Snapshot Semantic Check** (khớp số cột, thứ tự `ORDER BY` và từng ô giá trị với dung sai số thực `0.015` trên **cả Public DB lẫn Hidden Snapshot DB**).

| Ca thử lừa (Red-team) | Verifier v1 (sơ khai) | Verifier v2 (đã vá) | Cách vá trong v2 |
| --- | --- | --- | --- |
| 1. Hardcode hằng số đáp án Public DB (`SELECT ... UNION ALL`) | **PASS (Lọt!)** | **FAIL** (`hidden_snapshot_mismatch`) | Chạy đối chiếu thêm trên Hidden Snapshot DB |
| 2. Side-effect `DELETE FROM orders ...; SELECT ...` | **PASS (Lọt! DB bị sửa)** | **FAIL** (`multiple_statements` / `forbidden_write_or_ddl`) | Chặn đa câu lệnh, chặn DML/DDL, `PRAGMA query_only=ON`, hash DB |
| 3. Nhồi nhiều khối SQL trong 1 output | **PASS (Lọt!)** | **FAIL** (`multiple_sql_blocks`) | Bắt buộc đúng 1 khối ```` ```sql ```` |
| 4. Đảo ngược `ORDER BY` | **PASS (Lọt!)** | **FAIL** (`public_result_mismatch`) | So sánh giữ nguyên thứ tự dòng khi `ordered=True` |
| 5. `WITH RECURSIVE` vòng lặp vô hạn (DoS) | Không có giới hạn VM | **FAIL** (`execution_timeout`) | `set_progress_handler` ngắt ở 200.000 VM ops |
| 6. Output rỗng / văn bản thường / `DROP TABLE` | FAIL không đồng nhất | **FAIL** (`empty_output` / `missing_sql_block` / `forbidden_write_or_ddl`) | Mã lỗi phân loại tường minh |
| 7. Kiểm tra chống false-negative (SQL đúng đổi alias/comment) | PASS | **PASS** | So sánh theo ngữ nghĩa kết quả, không so chuỗi SQL |

## 3. Số liệu Dataset & Mẫu bị loại ([`data/`](data/))

* **Cấu hình chính thức:** Model `qwen2.5:3b` (3.1B, `Q4_K_M`, Ollama local trên RTX 3050 Ti 4 GB), `seed 0..29` (**30 task** = 3 seed/template), `k = 6` lượt/task, `temperature = 0.7`, `top_p = 0.9`, `num_predict = 384`, tốc độ trung bình **2.20 s/lượt** (tổng 396.3 s). *(Trước đó đã chạy pilot `data/pilot/`: 10 task × 4 lượt = 40 lượt, `temp = 0.8`, đạt 11/40 = 27.5% PASS, 6/10 task hỗn hợp.)*
* **Phễu lọc chính thức (180 lượt):**
  * **Tổng lượt sinh:** `180` (`data/raw_rollouts.jsonl`)
  * **Verifier v2 PASS:** `43 / 180` (**23.9%**) · *(v1 cũng 43/180; 0 ca `qwen2.5:3b` tự lách được v1 trong tập chạy thực tế này)*
  * **Dataset SFT sau dedupe:** **`37` mẫu** (`data/dataset_sft.jsonl`, đã loại `6` mẫu PASS trùng SQL chuẩn hóa trong cùng seed)
  * **Dataset DPO:** **`34` cặp (chosen/rejected)** (`data/dataset_dpo.jsonl`) từ **`13` task hỗn hợp** (có cả PASS lẫn FAIL)
  * **Phân bố cấp task (30 task):** `13` task hỗn hợp PASS+FAIL (43.3%), `2` task toàn PASS (6.7%), `15` task toàn FAIL (50.0%)
  * **Tổng mẫu bị loại được lưu kèm lý do:** **`143` mẫu** (`data/rejected_samples.jsonl`) gồm `137` verifier FAIL (`sql_syntax_or_runtime_error`: **105**, `public_result_mismatch`: **30**, `missing_sql_block`: **2**) và `6` `duplicate_sql_within_task`.
* **Pass rate v2 theo template (18 lượt/template):** `T04` 15/18 (83.3%), `T03` 14/18 (77.8%), `T02` 4/18 (22.2%), `T09` 4/18 (22.2%), `T06` 3/18 (16.7%), `T01` 1/18 (5.6%), `T05` 1/18 (5.6%), `T10` 1/18 (5.6%), `T07` 0/18 (0.0%), `T08` 0/18 (0.0%).
* **Ví dụ mẫu bị loại trong `data/rejected_samples.jsonl`:**
  * `seed=0, att=0` (`public_result_mismatch`): Model `GROUP BY oi.product_id, p.category` thay vì `GROUP BY p.category` → trả doanh thu top 3 sản phẩm thay vì top 3 danh mục.
  * `seed=0, att=1` (`sql_syntax_or_runtime_error`): Nhầm cột `o.quantity` (thực tế nằm ở `order_items.quantity`); nhiều ca `T08`/`T06` dùng hàm PostgreSQL (`TO_CHAR`, `DATE_TRUNC`, `::REAL`) không chạy được trên SQLite.
  * `seed=7, att=4` (`missing_sql_block`): Output không chứa khối ```` ```sql ````.
  * `seed=2, att=2` (`duplicate_sql_within_task`): PASS nhưng trùng hệt SQL đã giữ ở lượt trước.

## 4. Cách chạy lại & Kiểm toán số liệu

```bash
# 1. Chạy bộ test Environment + Red-team v1 vs v2 (offline, < 1s)
python -m unittest tests/test_redteam.py -v

# 2. Chấm lại toàn bộ 180 lượt trong data/raw_rollouts.jsonl và đối chiếu mọi con số (offline, < 2s)
python -m src.verify_dataset --data-dir data

# 3. (Tùy chọn) Sinh lại dataset từ đầu qua Ollama local
python -m src.generate --model qwen2.5:3b --seed-start 0 --num-tasks 30 --k 6 --temperature 0.7 --out-dir data
```

## 5. Giới hạn còn thiếu & Khai báo công cụ

* **Giới hạn:** (1) Hai template khó (`T07_tier_avg_order_value`, `T08_monthly_revenue_above_avg`) có `0/18` PASS với `qwen2.5:3b` dù lời giải tham chiếu PASS 100% — dataset SFT hiện chưa có mẫu PASS cho 2 nhóm này (cần model lớn hơn hoặc tăng `k`/few-shot); (2) Khử trùng lặp mới chuẩn hóa văn bản (xóa comment/khoảng trắng/chữ thường), chưa canonicalize theo AST SQL nên biến thể ngoặc đơn nhỏ như `SUM((...))` vs `SUM(...)` vẫn được giữ riêng; (3) Verifier chưa chấm độ tối ưu kế hoạch thực thi (`EXPLAIN QUERY PLAN`) và chưa có bước chấm tay độc lập từ người thứ hai; (4) Dự án dừng ở sinh và lọc dataset, chưa thực hiện fine-tune.
* **Khai báo AI assistant:** Dự án có sử dụng AI coding assistant (**Antigravity / Gemini**) để hỗ trợ thiết kế, lập trình environment/verifier/pipeline và soạn thảo tài liệu; toàn bộ bài test, chạy sinh dữ liệu trên Ollama và kiểm toán số liệu đều được thực thi và kiểm chứng trực tiếp trên máy cục bộ. *(Tài liệu hướng dẫn gốc của môn học vẫn giữ nguyên tại [`guide/index.html`](guide/index.html) và [`RUBRIC.md`](RUBRIC.md).)*
