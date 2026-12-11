"""Bước 6 — Visual overlay: Gold box (xanh lá) + Predicted box (đỏ)."""
from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, ImageOps

GOLD_COLOR = (0, 200, 0)
PRED_COLOR = (230, 0, 0)


def norm1000_to_pixels(box, img_w: int, img_h: int) -> list[int]:
    """[xmin, ymin, xmax, ymax] 0–1000 -> pixel của ảnh kích thước (img_w, img_h)."""
    x1, y1, x2, y2 = box
    return [round(x1 * img_w / 1000), round(y1 * img_h / 1000),
            round(x2 * img_w / 1000), round(y2 * img_h / 1000)]


def draw_overlay(image_path, gold_box, pred_box, out_path, caption: str = "") -> Path:
    """Vẽ gold (xanh lá) và pred (đỏ) lên ảnh gốc, lưu PNG vào out_path.

    - gold_box / pred_box: box 0–1000 hoặc None (bỏ qua box None).
    - Độ dày nét tỉ lệ với kích thước ảnh (≥ 3 px), có nhãn "GOLD"/"PRED".
    - caption (tuỳ chọn) in ở góc trên trái trên nền đen.
    """
    out_path = Path(out_path)
    im = ImageOps.exif_transpose(Image.open(image_path)).convert("RGB")
    w, h = im.size
    draw = ImageDraw.Draw(im)
    font = ImageFont.load_default()
    line_w = max(3, round(min(w, h) / 150))

    def _bbox(anchor, text):
        try:
            return draw.textbbox(anchor, text, font=font)
        except Exception:  # noqa: BLE001 — font cũ không có textbbox
            x, y = anchor
            return (x, y, x + 7 * len(text), y + 12)

    def _draw_box(box, color, label):
        if not box:
            return
        x1, y1, x2, y2 = norm1000_to_pixels(box, w, h)
        draw.rectangle([x1, y1, x2, y2], outline=color, width=line_w)
        tb = _bbox((x1, y1), label)
        draw.rectangle([tb[0] - 2, tb[1] - 2, tb[2] + 3, tb[3] + 2], fill=color)
        draw.text((tb[0], tb[1]), label, fill=(255, 255, 255), font=font)

    _draw_box(gold_box, GOLD_COLOR, "GOLD")
    _draw_box(pred_box, PRED_COLOR, "PRED")

    if caption:
        cb = _bbox((4, 4), caption)
        draw.rectangle([0, 0, cb[2] + 6, cb[3] + 6], fill=(0, 0, 0))
        draw.text((4, 4), caption, fill=(255, 255, 255), font=font)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    im.save(out_path)
    return out_path
