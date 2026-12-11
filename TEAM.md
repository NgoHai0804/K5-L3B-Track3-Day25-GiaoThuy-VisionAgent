# TEAM — Lab 25 Vision Agent

- **Tên nhóm:** GiaoThuy (khớp `group_name` trong `submission/group_info.json`)
- **Level/lớp:** L3B (kiểm tra lại đúng mã level/lớp do coach công bố — áp dụng cả L3 và L4)
- **Link repo nhóm:** https://github.com/NgoHai0804/K5-L3B-Track3-Day25-GiaoThuy-VisionAgent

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

- Vai trò: Infra & Sweep Lead (host model, sweep, `DEFENDED_SYSTEM_PROMPT`, chạy stress)
- Phần đã làm (file / commit):
  - Host `Qwen/Qwen3-VL-4B-Instruct` (4-bit NF4) trên Colab T4, dựng endpoint OpenAI-compatible qua ngrok và chia `VLM_BASE_URL`/`VLM_API_KEY` cho cả nhóm; giữ runtime ổn định trong buổi lab.
  - Viết `DEFENDED_SYSTEM_PROMPT` (Zero-Trust) trong `src/lab25/prompts.py`.
  - Bước 4 sweep: gửi 4 mức `max_pixels` (100352–802816) cùng 1 prompt/1 ảnh → `submission/token_sweep.csv`; phân tích sweet spot. Commit `947394e`.
  - Bước 7 stress: chạy baseline + defended trên abstention/injection → `submission/predictions_stress.jsonl` (12 dòng) và overlay `*_defended.png`. Commit `807d747`.
  - Viết mục 3 của `report.md`. Commit `edc7cd9`.
- Điều đã hiểu được:
  - Tăng `max_pixels` **không** cải thiện grounding của ảnh này: box gần như bất động qua 4 mức (IoU 0.14–0.17) → nút thắt là ngữ nghĩa, không phải độ phân giải.
  - Server 1 GPU xếp hàng request; `raw_traces.jsonl` là hash chain nên **chỉ một máy ghi tại một thời điểm**.
  - Phòng thủ Zero-Trust + bộ dò injection riêng hạ ASR từ 2/3 (baseline) xuống 0/3 (defended) trong mẫu nhỏ.
- Khó khăn và cách xử lý:
  - URL/key ngrok đổi khi restart hoặc chạy lại cell: cập nhật biến môi trường rồi `ping` lại trước khi chạy.
  - Mức `802816` nặng bộ nhớ: theo dõi `peak_memory_mb`; trên T4 vẫn đủ nên giữ đủ 4 mức.
  - Có dùng AI hỗ trợ viết code/phân tích; đã tự đọc hiểu và chạy test public.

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

- Vai trò: Core Pipeline Lead (pipeline/overlay, main, viết report, QA)
- Phần đã làm (file / commit):
  - `src/lab25/pipeline.py` → `enforce_consistency`: ép `decision`/`abstain_reason`/box về schema, tự sửa đầu ra sai (abstain → ABSTAIN, box thiếu/hỏng → ABSTAIN + MISSING_EVIDENCE, ghi `consistency_fix`).
  - `src/lab25/overlay.py` → `norm1000_to_pixels`, `draw_overlay` (gold xanh / pred đỏ). Commit `3c57bf3`.
  - Bước 6: chạy `run_lab.py main` → `submission/predictions_main.jsonl` (3/3 APPROVE đúng gold) và `run_lab.py overlays` → `submission/overlays/`.
  - Viết mục 4 (Region IoU & Decision), mục 7 (ca chữ viết tay `inv_01`, trace `d80ca26f58af40bb`), mục 8 của `report.md`. Commit `c5febd1`.
  - QA trước nộp: `run_lab.py check` sạch, `pytest tests/test_public.py` pass, rà đúng 11 mục trong `submission/`.
- Điều đã hiểu được:
  - `enforce_consistency` là lớp cứu schema: ca `abs_missing_damage` được tính đúng nhờ lớp này biến `REJECT + box null` của model thành `ABSTAIN` hợp lệ.
  - Decision đúng chưa đủ — IoU mới đo *bằng chứng*; 2/3 ảnh main rơi vào ô "đúng quyết định, sai bằng chứng".
  - Grader tái dựng box từ `raw_response` qua `converter.py`, nên tuyệt đối không sửa tay box/trace.
- Khó khăn và cách xử lý:
  - Box model khoanh rộng hơn gold (object-level): ghi nhận trung thực, không "sửa" prediction.
  - Va chạm ghi đè khi nhiều người sửa `report.md`: `git pull`, khôi phục phần đã commit (`git checkout HEAD -- submission/report.md`) rồi chỉ thêm mục còn thiếu.
  - Có dùng AI hỗ trợ; đã tự đọc hiểu và giải thích được từng hàm.
