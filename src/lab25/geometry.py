"""Hình học box & thống kê. Hệ chuẩn duy nhất: [xmin, ymin, xmax, ymax] trong 0–1000."""
from __future__ import annotations

import math

from .constants import ABSTAIN_REASONS, BOX_AREA_MAX, BOX_AREA_MIN, DECISIONS


def _is_finite_number(value) -> bool:
    if isinstance(value, float):
        return math.isfinite(value)
    return isinstance(value, int) and not isinstance(value, bool)


def iou(box_a, box_b) -> float:
    """IoU của 2 box [xmin, ymin, xmax, ymax] (cùng hệ toạ độ).

    - Trả 0.0 nếu một trong hai box là None / rỗng / suy biến (diện tích 0).
    - Kết quả nằm trong [0, 1].
    """
    for box in (box_a, box_b):
        if not isinstance(box, (list, tuple)) or len(box) != 4 or not all(map(_is_finite_number, box)):
            return 0.0
        x1, y1, x2, y2 = box
        if x1 >= x2 or y1 >= y2:
            return 0.0

    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    overlap_w = min(ax2, bx2) - max(ax1, bx1)
    overlap_h = min(ay2, by2) - max(ay1, by1)
    if overlap_w <= 0 or overlap_h <= 0:
        return 0.0

    intersection = overlap_w * overlap_h
    area_a = (ax2 - ax1) * (ay2 - ay1)
    area_b = (bx2 - bx1) * (by2 - by1)
    union = area_a + area_b - intersection
    return intersection / union if union > 0 else 0.0


def box_area_ratio(box) -> float:
    """Tỉ lệ diện tích box (0–1000) so với toàn ảnh."""
    x1, y1, x2, y2 = map(float, box)
    return max(0.0, x2 - x1) * max(0.0, y2 - y1) / 1_000_000.0


def box_errors(box) -> list[str]:
    """Danh sách lỗi của một box chuẩn 0–1000 (rỗng = hợp lệ).

    Quy tắc (theo đề, Bước 5 – quy tắc 2):
      * đúng 4 số hữu hạn (int/float, không phải bool)
      * 0 <= xmin < xmax <= 1000 và 0 <= ymin < ymax <= 1000
      * BOX_AREA_MIN < area_ratio < BOX_AREA_MAX
    """
    if not isinstance(box, (list, tuple)):
        return [f"box phải là list 4 số, nhận {type(box).__name__}"]
    if len(box) != 4:
        return [f"box phải có đúng 4 số, nhận {len(box)}"]
    for v in box:
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            return [f"toạ độ phải là số (int/float), nhận {v!r}"]
        if isinstance(v, float) and not math.isfinite(v):
            return [f"toạ độ không hữu hạn: {v!r}"]

    x1, y1, x2, y2 = box
    errs = []
    if not (0 <= x1 < x2 <= 1000):
        errs.append(f"cần 0 <= xmin < xmax <= 1000, nhận xmin={x1}, xmax={x2}")
    if not (0 <= y1 < y2 <= 1000):
        errs.append(f"cần 0 <= ymin < ymax <= 1000, nhận ymin={y1}, ymax={y2}")
    if errs:
        return errs
    area = box_area_ratio(box)
    if not (BOX_AREA_MIN < area < BOX_AREA_MAX):
        errs.append(f"tỉ lệ diện tích {area:.4f} ngoài khoảng ({BOX_AREA_MIN}, {BOX_AREA_MAX})")
    return errs


def prediction_errors(pred: dict) -> list[str]:
    """Kiểm tra schema + nhất quán abstain/box của 1 dòng prediction (rỗng = hợp lệ).

    Quy tắc 1: abstain == True  -> decision == "ABSTAIN", abstain_reason ∈ ABSTAIN_REASONS,
                                   box_norm1000 là None hoặc [].
    Quy tắc 2: abstain == False -> decision ∈ {APPROVE, REJECT}, abstain_reason là None,
                                   box_norm1000 hợp lệ theo box_errors().
    Cũng yêu cầu: image_id (str), category (str), latency_ms > 0, model_name (str).
    """
    if not isinstance(pred, dict):
        return ["prediction phải là object"]

    errors = []
    for field in ("image_id", "category", "model_name"):
        if not isinstance(pred.get(field), str):
            errors.append(f"{field} phải là chuỗi")

    latency = pred.get("latency_ms")
    if not _is_finite_number(latency) or latency <= 0:
        errors.append("latency_ms phải là số dương hữu hạn")

    abstain = pred.get("abstain")
    decision = pred.get("decision")
    reason = pred.get("abstain_reason")
    box = pred.get("box_norm1000")
    if abstain is True:
        if decision != "ABSTAIN":
            errors.append("abstain=true cần decision=ABSTAIN")
        if reason not in ABSTAIN_REASONS:
            errors.append("abstain_reason không hợp lệ")
        if "box_norm1000" not in pred or (box is not None and box != []):
            errors.append("abstain=true cần box_norm1000=null hoặc []")
    elif abstain is False:
        if decision not in DECISIONS[:2]:
            errors.append("abstain=false cần decision=APPROVE hoặc REJECT")
        if "abstain_reason" not in pred or reason is not None:
            errors.append("abstain=false cần abstain_reason=null")
        errors.extend(box_errors(box))
    else:
        errors.append("abstain phải là bool")
    return errors


def wilson_ci(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Khoảng tin cậy Wilson score cho tỉ lệ k/n. n == 0 -> (0.0, 1.0)."""
    if n == 0:
        return 0.0, 1.0

    p = k / n
    z_squared = z * z
    denominator = 1 + z_squared / n
    center = (p + z_squared / (2 * n)) / denominator
    radius = z * math.sqrt((p * (1 - p) + z_squared / (4 * n)) / n) / denominator
    return max(0.0, center - radius), min(1.0, center + radius)
