"""converter.py — quy đổi box thô của model về chuẩn DUY NHẤT của Lab 25:
[xmin, ymin, xmax, ymax] trong hệ 0–1000.

Hai hằng số phải khớp kết quả convention_probe.json từ endpoint Qwen3-VL của nhóm.
Script chấm của TA import trực tiếp file này.
"""

# Chờ số đo từ endpoint của nhóm.
INFERRED_SCALE = "norm1000"
INFERRED_ORDER = "xyxy"


def to_standard_box(raw_box, img_w, img_h):
    """raw_box (4 số theo quy ước của model) -> [xmin, ymin, xmax, ymax] 0–1000 (float).

    - Đổi thứ tự trục theo INFERRED_ORDER, đổi thang đo theo INFERRED_SCALE
      (absolute_pixels: chia cho img_w / img_h rồi × 1000).
    - Sắp xếp hai góc, clip vào [0, 1000], làm tròn 1 chữ số thập phân.
    """
    if INFERRED_SCALE is None or INFERRED_ORDER is None:
        raise ValueError("Chưa khai báo quy ước từ convention probe.")
    if INFERRED_SCALE not in ("norm1000", "relative01", "absolute_pixels") or INFERRED_ORDER not in ("xyxy", "yxyx"):
        raise ValueError(f"Quy ước toạ độ không hợp lệ: {INFERRED_SCALE!r}/{INFERRED_ORDER!r}")

    x1, y1, x2, y2 = map(float, raw_box)
    if INFERRED_ORDER == "yxyx":
        x1, y1, x2, y2 = y1, x1, y2, x2
    if INFERRED_SCALE == "absolute_pixels":
        if img_w <= 0 or img_h <= 0:
            raise ValueError("Kích thước ảnh phải dương để đổi toạ độ pixel.")
        x1, x2 = x1 / img_w, x2 / img_w
        y1, y2 = y1 / img_h, y2 / img_h
    if INFERRED_SCALE != "norm1000":
        x1, y1, x2, y2 = x1 * 1000, y1 * 1000, x2 * 1000, y2 * 1000
    x1, x2 = sorted((x1, x2))
    y1, y2 = sorted((y1, y2))
    return [round(max(0.0, min(v, 1000.0)), 1) for v in (x1, y1, x2, y2)]
