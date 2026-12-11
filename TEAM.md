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

- Vai trò: Data & Probe Lead (ảnh + gán nhãn gold, `geometry.py`, probe + `converter.py`)
- Phần đã làm (file / commit):
- Điều đã hiểu được:
- Khó khăn và cách xử lý:

## NgoNgocHai-2A202603939

- Vai trò: Core Pipeline Lead (+ viết report, rà soát QA)
- Phần đã làm (file / commit):
- Điều đã hiểu được:
- Khó khăn và cách xử lý:
