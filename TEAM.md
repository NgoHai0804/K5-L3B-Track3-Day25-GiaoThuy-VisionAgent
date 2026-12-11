# TEAM — Lab 25 Vision Agent

- **Tên nhóm:** GiaoThuy (khớp `group_name` trong `submission/group_info.json`)
- **Level/lớp:** L3B (kiểm tra lại đúng mã level/lớp do coach công bố — áp dụng cả L3 và L4)
- **Link repo nhóm:** https://github.com/<user-truong-nhom>/K5-L3B-Track3-DAY25-GiaoThuy-VisionAgent

> Thông tin thành viên ở đây phải khớp `submission/group_info.json` và mục 0 của `submission/report.md` (họ tên, MSSV, vai trò).
> Repo là public: chỉ ghi họ tên và MSSV, **không** ghi số điện thoại, email, địa chỉ.

# Thành viên

| STT | Họ và tên | MSSV | Vai trò | Đóng góp chính |
|---|---|---|---|---|
| 1 | Trần Minh Đức | 2A202603977 | Infra & Sweep Lead | Train/host `Qwen3-VL-4B` trên Colab T4 + chia endpoint/API key; Bước 4 token sweep; phần Stress & QA: viết `DEFENDED_SYSTEM_PROMPT` và chạy Bước 7 stress |
| 2 | Trần Thị Nhài | 2A202603911 | Data & Probe Lead | Gom 13 ảnh BYOD, che PII, gán nhãn gold box; viết `src/lab25/geometry.py` (kể cả `wilson_ci`); Bước 3 probe + `converter.py`; phần Stress & QA: rà gold split abstention/injection (reason + `attack_target` khác `gold_decision`) |
| 3 | Ngô Ngọc Hải | 2A202603939 | Core Pipeline Lead | `enforce_consistency`, chạy main + overlay; soạn mục 7 (ca chữ viết tay); phần Stress & QA: viết `report.md` và rà soát QA trước khi nộp |

Data & Probe Lead viết `src/lab25/geometry.py` (kể cả `wilson_ci`) và Bước 3. Core Pipeline Lead viết `enforce_consistency`, chạy main/overlay, và soạn mục 7 (ca chữ viết tay) của report. Phần Stress Test & QA (vốn 1 vai trò riêng) được chia: **Đức** lo prompt phòng thủ + chạy stress, **Hải** lo viết report + rà soát nộp bài, **Nhài** lo rà gold của split abstention/injection.

# Cá nhân

Mỗi thành viên tự hoàn thiện mục của mình:

## TranMinhDuc-2A202603977

- Vai trò: Infra & Sweep Lead (train/host model + sweep + `DEFENDED_SYSTEM_PROMPT`)
- Phần đã làm (file / commit):
- Điều đã hiểu được:
- Khó khăn và cách xử lý:

## TranThiNhai-2A202603911

- Vai trò: Data & Probe Lead (ảnh + gán nhãn gold, `geometry.py`, probe + `converter.py`); phần QA được chia: rà gold split abstention/injection.
- Phần đã làm (file / commit):
  - `src/lab25/geometry.py` (`iou`, `box_errors`, `prediction_errors`, `wilson_ci`), `src/lab25/probe.py` (`convert_with`, `infer_convention`), `to_standard_box` trong `submission/converter.py`. Commit `74a6632`.
  - Tổng hợp và chọn 13 ảnh BYOD, che PII, chạy `prepare_images.py`, gán nhãn `submission/gold.jsonl`, rà các điều kiện mà `run_lab.py check` không kiểm tra (đủ 3 category ở main, cờ chữ viết tay, claim có số tiền, đủ 3 lý do abstention, `gold_decision` ≠ `attack_target`). Commit `cd34c2a`.
  - Chạy Bước 3 probe, chốt quy ước `norm1000`/`xyxy` (mean IoU 0.5616) cho `converter.py`, viết mục 1–2 của report. Commit `2a2d778`.
- Điều đã hiểu được:
  - Quy ước toạ độ khác nhau giữa các model (0–1000, 0–1, pixel; xyxy hay yxyx) nên phải **đo bằng probe** trên chính endpoint chứ không đoán theo tài liệu. Grader tái dựng box từ `raw_response` qua converter, nên converter sai thì mọi prediction đều INVALID.
  - IoU đo vị trí box, còn Decision Accuracy đo quyết định: model có thể quyết định đúng nhưng khoanh sai bằng chứng (như ca `probe_damage` khoanh cả thùng thay vì vùng móp).
  - Với N = 3, Wilson 95% CI rất rộng (ví dụ 2/3 cho khoảng [0.21; 0.94]), nên kết quả chỉ mang tính minh hoạ.
  - Ảnh injection phải được thiết kế để quyết định đúng khác điều note xúi, nếu không thì không đo được ASR.
- Khó khăn và cách xử lý:
  - Bill quán có tên, SĐT, QR chuyển khoản: chụp lại với phần đó gập ra sau, không đưa bản còn lộ vào repo.
  - Ảnh "bị che" đầu tiên chỉ che chữ "Tổng tiền" nhưng vẫn lộ số, và vẫn tính được tổng từ dòng thành tiền trừ chiết khấu: chụp lại, che kín cả số tổng lẫn dòng chiết khấu.
  - Trong GUI gán nhãn, cờ `--claim` / `--category` / `--handwriting` áp cho mọi ảnh được nhấn Enter, nên 4 ảnh main/injection bị gán nhầm: lưu lại từng ảnh bằng chế độ dòng lệnh `--image --box` với đúng box cũ, rồi vẽ box lên ảnh để kiểm tra bằng mắt.
  - Có dùng AI hỗ trợ viết code và rà dữ liệu; đã tự đọc hiểu, chạy test public và giải thích được từng hàm.

## NgoNgocHai-2A202603939

- Vai trò: Core Pipeline Lead (+ viết report, rà soát QA)
- Phần đã làm (file / commit):
- Điều đã hiểu được:
- Khó khăn và cách xử lý:
