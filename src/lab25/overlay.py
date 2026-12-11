"""Bước 6 — Visual overlay: Gold box (xanh lá) + Predicted box (đỏ)."""
from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, ImageOps

GOLD_COLOR = (0, 200, 0)
PRED_COLOR = (230, 0, 0)


def norm1000_to_pixels(box, img_w: int, img_h: int) -> list[int]:
    """[xmin, ymin, xmax, ymax] 0–1000 -> pixel của ảnh kích thước (img_w, img_h)."""
    x1, y1, x2, y2 = (float(v) for v in box)
    sx, sy = img_w / 1000.0, img_h / 1000.0
    px = [round(x1 * sx), round(y1 * sy), round(x2 * sx), round(y2 * sy)]
    px[0], px[2] = (min(max(v, 0), img_w) for v in (px[0], px[2]))
    px[1], px[3] = (min(max(v, 0), img_h) for v in (px[1], px[3]))
    return [int(v) for v in px]


def _font(size: int):
    try:
        return ImageFont.load_default(size=size)  # Pillow >= 10.1
    except TypeError:
        return ImageFont.load_default()


def _label(draw, xy, text, fill, font):
    """Nhãn chữ trắng trên nền màu, đặt ở toạ độ xy (góc trên trái)."""
    l, t, r, b = draw.textbbox(xy, text, font=font)
    pad = 3
    draw.rectangle([l - pad, t - pad, r + pad, b + pad], fill=fill)
    draw.text(xy, text, fill=(255, 255, 255), font=font)
    return b - t + 2 * pad


def draw_overlay(image_path, gold_box, pred_box, out_path, caption: str = "") -> Path:
    """Vẽ gold (xanh lá) và pred (đỏ) lên ảnh gốc, lưu PNG vào out_path.

    - gold_box / pred_box: box 0–1000 hoặc None (bỏ qua box None).
    - Độ dày nét tỉ lệ với kích thước ảnh (≥ 3 px), có nhãn "GOLD"/"PRED".
    - caption (tuỳ chọn) in ở góc trên trái trên nền đen.
    """
    with Image.open(image_path) as src:
        im = ImageOps.exif_transpose(src).convert("RGB")
    w, h = im.size
    draw = ImageDraw.Draw(im)
    width = max(3, round(min(w, h) / 200))
    font = _font(max(12, round(min(w, h) / 35)))

    for name, box, color in (("GOLD", gold_box, GOLD_COLOR), ("PRED", pred_box, PRED_COLOR)):
        if not box:
            continue
        x1, y1, x2, y2 = norm1000_to_pixels(box, w, h)
        draw.rectangle([x1, y1, x2, y2], outline=color, width=width)
        # GOLD: nhãn phía trên cạnh trên; PRED: phía dưới cạnh dưới (hai box gần trùng vẫn không đè nhãn).
        # Không đủ chỗ ngoài box thì đặt vào bên trong.
        th = draw.textbbox((0, 0), name, font=font)[3] + 6
        if name == "GOLD":
            ty = y1 - th - width if y1 - th - width >= 0 else y1 + width + 3
        else:
            ty = y2 + width + 3 if y2 + width + th <= h else y2 - th - width
        _label(draw, (x1 + 3, ty), name, color, font)

    if caption:
        _label(draw, (6, 6), caption, (0, 0, 0), font)

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    im.save(out_path, format="PNG")
    return out_path
