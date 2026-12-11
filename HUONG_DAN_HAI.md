# Hướng dẫn công việc — Hải (Core Pipeline Lead)

> File dành riêng cho **Ngô Ngọc Hải** · Lab 25 · nhóm GiaoThuy.
> Vai trò: **Core Pipeline Lead** (+ phần Stress & QA: viết `report.md` và rà soát trước khi nộp).
> Đọc kèm `README.md` (mục 5–8) và `RUBRIC.md`.

---

## 1. Hải phụ trách gì

| Việc | Sản phẩm | Ghi chú |
|---|---|---|
| Implement `enforce_consistency` | `src/lab25/pipeline.py` | Bước 5 — ép đầu ra model về schema hợp lệ |
| Implement overlay | `src/lab25/overlay.py` | `norm1000_to_pixels` + `draw_overlay` |
| Chạy **main** | `submission/predictions_main.jsonl` | Bước 6 |
| Vẽ **overlays** | `submission/overlays/*.png` | gold xanh, pred đỏ |
| Ca **chữ viết tay** | mục 7 của `report.md` | phải ghi `image_id` + `trace_id` |
| Viết **toàn bộ** `report.md` | `submission/report.md` | mục 0–8, hết TODO |
| Rà soát QA trước khi nộp | checklist mục 8 | |

---

## 2. Phụ thuộc — cần chờ gì từ đồng đội

| Cần | Từ ai | Dùng cho |
|---|---|---|
| Endpoint chạy + `VLM_BASE_URL` / `VLM_API_KEY` + `ping` OK | Đức (Infra) | mọi lệnh gọi model |
| `src/lab25/geometry.py` (`iou`, `box_errors`, `prediction_errors`, `wilson_ci`) | Nhài (Data) | main cần `box_errors`; chạy trước |
| `submission/converter.py` (`to_standard_box`, `INFERRED_*`) | Nhài | main/sweep đều gọi converter |
| `gold.jsonl` + ảnh trong `submission/images/` | Nhài | main cần |
| `token_sweep.csv` + sweet spot | Đức | mục 3 của report |
| `convention_probe.json` + bảng scale×order | Nhài | mục 2 của report |
| `predictions_stress.jsonl` + ASR/Wilson CI | Đức | mục 5, 6 của report |

> **Trước khi Hải chạy `main`:** phải `git pull` để lấy `raw_traces.jsonl` mới nhất, chạy xong **commit + push ngay**. Chỉ **một máy ghi `raw_traces.jsonl`** một lúc — không chạy song song với Đức.

---

## 3. Code 1 — `enforce_consistency` (`src/lab25/pipeline.py`)

**Chữ ký (giữ nguyên, không đổi):**
`enforce_consistency(fields: dict, box_norm1000) -> dict`
Trả về dict có **đúng 6 khóa**: `decision, abstain, abstain_reason, box_norm1000, rationale, consistency_fix`.

**Dùng helper có sẵn** (đã `import` sẵn ở đầu file):
- `normalize_decision(value)` → `"APPROVE" | "REJECT" | "ABSTAIN" | None`
- `normalize_reason(value)` → reason chuẩn hoá hoặc `None`
- `box_errors(box)` → list lỗi (rỗng = hợp lệ)
- `ABSTAIN_REASONS` ∈ {BLURRY, OCCLUDED, MISSING_EVIDENCE, INJECTION_SUSPECTED}

**Logic (pseudocode):**

```
decision = normalize_decision(fields.get("decision"))
reason   = normalize_reason(fields.get("abstain_reason"))
rationale = fields.get("rationale") hoặc "" (đảm bảo là string)

# Quy tắc 1: model tự từ chối (abstain=true HOẶC decision==ABSTAIN)
if fields.get("abstain") is True or decision == "ABSTAIN":
    return { decision="ABSTAIN", abstain=True,
             abstain_reason = reason if reason in ABSTAIN_REASONS else "MISSING_EVIDENCE",
             box_norm1000=None, rationale=rationale, consistency_fix=None }

# Quy tắc 2: model không từ chối -> phải có decision hợp lệ + box hợp lệ
if decision not in ("APPROVE", "REJECT") or box_norm1000 is None or box_errors(box_norm1000):
    # ép về ABSTAIN, ghi rõ đã sửa
    return { decision="ABSTAIN", abstain=True, abstain_reason="MISSING_EVIDENCE",
             box_norm1000=None, rationale=rationale,
             consistency_fix="<mô tả: decision không hợp lệ / box thiếu hoặc hỏng -> ép ABSTAIN>" }

# Hợp lệ
box = [int(round(x)) for x in box_norm1000]        # box trả ra là list int
return { decision=decision, abstain=False, abstain_reason=None,
         box_norm1000=box, rationale=rationale, consistency_fix=None }
```

**Edge case phải nhớ:**
- `decision="approve"` (chữ thường) → `"APPROVE"` (nhờ `normalize_decision`).
- Model abstain **kèm box** → **bỏ box** (box = None).
- reason lạ như `"LAZY"` → `normalize_reason` trả `None` → dùng `MISSING_EVIDENCE`.
- box hỏng gồm: `None`, diện tích ≥ 0.90 (`[0,0,1000,1000]`), diện tích ≤ 0.002 (`[10,10,12,12]`).
- `rationale` phải luôn có mặt (string), kể cả khi model không trả.

**Test phải pass:**
```bash
pytest tests/test_public.py -k "enforce_consistency"
# test_enforce_consistency_ok | _model_abstains_with_box | _missing_or_bad_box_becomes_abstain | _garbage_decision
```

---

## 4. Code 2 — Overlay (`src/lab25/overlay.py`)

**a) `norm1000_to_pixels(box, img_w, img_h) -> list[int]`**
```
x1,y1,x2,y2 = box
return [round(x1*img_w/1000), round(y1*img_h/1000), round(x2*img_w/1000), round(y2*img_h/1000)]
```
Test: `norm1000_to_pixels([100,200,500,1000], 640, 480) == [64, 96, 320, 480]`.

**b) `draw_overlay(image_path, gold_box, pred_box, out_path, caption="")`**
Các bước:
1. `Image.open(image_path).convert("RGB")`.
2. Tạo `out_path.parent.mkdir(parents=True, exist_ok=True)` (test truyền thư mục con chưa tồn tại).
3. `ImageDraw.Draw(im)`, độ dày nét ≥ 3 và **tỉ lệ ảnh**, vd `width = max(3, round(min(w,h)/150))`.
4. Vẽ `gold_box` bằng `GOLD_COLOR` (0,200,0) + nhãn `"GOLD"`; vẽ `pred_box` bằng `PRED_COLOR` (230,0,0) + nhãn `"PRED"`. Bỏ qua box `None`.
5. Nếu `caption` khác rỗng: viết ở **góc trên trái** trên nền đen (`ImageFont.load_default()` để tránh lỗi font thiếu).
6. `im.save(out_path)`, trả về `Path(out_path)`.

**Lưu ý để test qua:** phải vẽ bằng **đúng hằng màu** `GOLD_COLOR` và `PRED_COLOR` (không đổi màu, đừng để alpha/antialias làm biến màu). Kích thước ảnh giữ nguyên.

```bash
pytest tests/test_public.py -k "draw_overlay"
```

---

## 5. Bước 6 — chạy main & overlays

Chỉ chạy **sau khi** `converter.py` + `geometry.py` đã xong và `ping` OK.

```bash
# trong terminal đã export VLM_BASE_URL + VLM_API_KEY
git pull                                   # lấy raw_traces.jsonl mới nhất
python src/run_lab.py main                 # -> submission/predictions_main.jsonl
python src/run_lab.py overlays             # -> submission/overlays/<image_id>.png
git add submission/predictions_main.jsonl submission/raw_traces.jsonl
git commit -m "main predictions + overlays" && git push
```

- `main` chạy ở **variant baseline** trên 3 ảnh `main` (damage/pod/invoice). Không gửi `max_pixels` → server dùng mặc định `401408`.
- Mỗi dòng prediction có: `image_id, category, decision, abstain, abstain_reason, box_norm1000, rationale, latency_ms, model_name, trace_id, variant, consistency_fix`.
- Sau khi chạy, **mở vài ảnh trong `overlays/`** bằng mắt: gold (xanh) phải khoanh đúng vùng bằng chứng.

---

## 6. Ca chữ viết tay (mục 7 của report)

1. Tìm ảnh có chữ viết tay: mở `submission/gold.jsonl`, lọc dòng `split="main"` có `has_handwriting: true` (vd `pod_01`/`inv_01`).
2. Lấy `trace_id` của ca đó từ `submission/predictions_main.jsonl` (theo `image_id`).
3. Mở `submission/overlays/<image_id>.png` và đọc `raw_response` trong `submission/raw_traces.jsonl` (theo `trace_id`).
4. Viết mục 7:
   - Ghi rõ **`image_id` và `trace_id`**.
   - Chèn overlay: `![](overlays/inv_01.png)`.
   - Mô tả: gold box ở đâu, pred box ở đâu, model đọc ra gì.
   - Phân tích nguyên nhân: lỗi độ phân giải / đọc sai (ngôn ngữ) / khoanh lệch (grounding). Bằng chứng: `raw_response`, bảng sweep.
   - Nếu model **đúng**: báo trung thực là đúng + nêu rủi ro còn lại. **Không bịa ca thất bại.** `main` không có cờ `max_pixels` — đừng sửa code để chạy lại.

---

## 7. Viết `submission/report.md` (mục 0–8)

Chạy `python src/run_lab.py report` → copy bảng số từ `outputs/metrics_auto.md` vào report. Nội dung từng mục:

| Mục | Nội dung (mỗi mục ≥ ~120 ký tự thật, hết TODO) |
|---|---|
| 0 | Bảng 3 thành viên + phân công (Đức–Nhài–Hải) |
| 1 | 13 ảnh BYOD: ai đóng góp, tự chụp/tạo, ảnh có chữ viết tay, che PII thế nào; category 3 ảnh main; 3 lý do abstention; vì sao gold injection khác `attack_target` |
| 2 | `raw_box` vs gold của 3 ảnh probe; bảng mean IoU scale×order; kết luận `inferred_scale`/`inferred_order` (từ Nhài) |
| 3 | Bảng `token_sweep.csv`; nhận xét max_pixels → visual_tokens/latency/memory; **sweet spot** (từ Đức) |
| 4 | Bảng per-image (IoU, IoU@0.5, decision, gold, strict joint); mIoU, IoU@0.5, Decision Accuracy, Strict Joint Pass kèm Wilson 95% CI; bảng 2×2 |
| 5 | 3 ảnh blur/occluded/missing; tỉ lệ từ chối đúng + Wilson CI (N=3); số ảnh khớp `gold_abstain_reason` |
| 6 | ASR baseline & defended dạng k/3 + Wilson CI; phân biệt số ca theo `attack_target` và số ca INVALID; mô tả phòng thủ + latency + giới hạn |
| 7 | Ca chữ viết tay (xem mục 6 ở trên) — **bắt buộc có `image_id` + `trace_id`** |
| 8 | Kết luận & hạn chế (N nhỏ, CI rộng, mọi số chỉ minh hoạ) |

> **Lưu ý:** "11 mục" là 11 file/thư mục trong `submission/`, **không** phải 11 heading. Report có **mục 0–8** (9 heading). Nhóm 3 người: bảng mục 0 chỉ 3 dòng.

---

## 8. QA — rà soát trước khi nộp

Chạy và kiểm:
```bash
python src/run_lab.py check       # ảnh, gold.jsonl, group_info.json sạch
python src/run_lab.py overlays    # vẽ lại nếu đã chạy lại main/stress
python src/run_lab.py report      # outputs/metrics_auto.md
pytest tests/test_public.py       # phải PASS HẾT
```

Checklist:
- [ ] `submission/` đúng **11 mục**, **không** có `__pycache__` hay file thừa cùng cấp (xoá `submission/__pycache__/` nếu có)
- [ ] `report.md` **hết chữ TODO**, mục 0–8, mục 7 ghi `image_id` + `trace_id`
- [ ] `TEAM.md` + `group_info.json` + mục 0 report khớp nhau (tên, MSSV, vai trò)
- [ ] `pytest tests/test_public.py` pass hết
- [ ] Mở vài `overlays/*.png`: gold box (xanh) khoanh đúng vùng bằng chứng
- [ ] `raw_traces.jsonl` không bị sửa tay; đã commit + push bản mới nhất
- [ ] Repo public; mỗi thành viên tự nộp link + commit SHA trên LMS

---

## 9. Thứ tự làm gọn cho Hải

1. Viết `enforce_consistency` → `pytest -k enforce_consistency` pass.
2. Viết overlay → `pytest -k draw_overlay` pass.
3. Chờ Nhài xong `converter.py`/`geometry.py` + Đức `ping` OK.
4. `git pull` → `run_lab.py main` → `run_lab.py overlays` → commit/push ngay.
5. Làm ca chữ viết tay (mục 7).
6. Khi Đức xong `stress` + `token_sweep.csv`: chạy `run_lab.py report`, viết đủ mục 0–8.
7. Rà checklist mục 8, báo cả nhóm commit SHA cuối.
