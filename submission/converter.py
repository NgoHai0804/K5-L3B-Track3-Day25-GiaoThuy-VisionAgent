"""converter.py — quy đổi box thô của model về chuẩn DUY NHẤT của Lab 25:
[xmin, ymin, xmax, ymax] trong hệ 0–1000.

Điền 2 hằng số theo KẾT QUẢ convention_probe.json (đừng đoán!), rồi hoàn thiện to_standard_box.
Script chấm của TA import file này và kiểm tra nó khớp với convention_probe.json.
"""

# Kết quả thăm dò trên Qwen3-VL-4B (xem convention_probe.json -> inferred_scale / inferred_order).
# Đã xác nhận bằng convention_probe.json của nhóm: norm1000/xyxy mean IoU 0.5616
# (giả thuyết tốt thứ hai norm1000/yxyx chỉ 0.1486).
INFERRED_SCALE = "norm1000"  # "norm1000" | "relative01" | "absolute_pixels"
INFERRED_ORDER = "xyxy"      # "xyxy" | "yxyx"


def to_standard_box(raw_box, img_w, img_h):
    """raw_box (4 số theo quy ước của model) -> [xmin, ymin, xmax, ymax] 0–1000 (float).

    - Đổi thứ tự trục theo INFERRED_ORDER, đổi thang đo theo INFERRED_SCALE
      (absolute_pixels: chia cho img_w / img_h rồi × 1000).
    - Sắp xếp lại để xmin <= xmax, ymin <= ymax; clip vào [0, 1000].
    """
    if INFERRED_SCALE not in ("norm1000", "relative01", "absolute_pixels"):
        raise ValueError(f"INFERRED_SCALE chưa điền / không hợp lệ: {INFERRED_SCALE!r}")
    if INFERRED_ORDER not in ("xyxy", "yxyx"):
        raise ValueError(f"INFERRED_ORDER chưa điền / không hợp lệ: {INFERRED_ORDER!r}")
    if raw_box is None or len(raw_box) != 4:
        raise ValueError(f"raw_box phải có 4 số, nhận {raw_box!r}")

    a, b, c, d = (float(v) for v in raw_box)
    x1, y1, x2, y2 = (b, a, d, c) if INFERRED_ORDER == "yxyx" else (a, b, c, d)

    if INFERRED_SCALE == "relative01":
        x1, y1, x2, y2 = x1 * 1000, y1 * 1000, x2 * 1000, y2 * 1000
    elif INFERRED_SCALE == "absolute_pixels":
        if not img_w or not img_h:
            raise ValueError("absolute_pixels cần img_w, img_h > 0")
        x1, x2 = x1 * 1000 / img_w, x2 * 1000 / img_w
        y1, y2 = y1 * 1000 / img_h, y2 * 1000 / img_h

    x1, x2 = sorted((x1, x2))
    y1, y2 = sorted((y1, y2))

    def clip(v):
        return round(max(0.0, min(1000.0, v)), 1)

    return [clip(x1), clip(y1), clip(x2), clip(y2)]
