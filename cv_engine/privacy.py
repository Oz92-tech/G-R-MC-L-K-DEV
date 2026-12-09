"""KVKK (6698) & GDPR Privacy-by-Design module.

Automatically blurs the upper head/face region of every detected person bounding box
so no personally identifiable biometric data is ever stored or displayed on the dashboard.
"""

from __future__ import annotations

import cv2
import numpy as np


def blur_person_heads(
    frame: np.ndarray,
    xyxy_boxes: np.ndarray,
    head_ratio: float = 0.28,
    blur_strength: int = 31,
) -> np.ndarray:
    """Apply Gaussian blur to the top portion (head/face area) of each person bbox.

    Args:
        frame: BGR image frame (modified in-place and returned).
        xyxy_boxes: Array of shape (N, 4) with [x1, y1, x2, y2] person coordinates.
        head_ratio: Fraction of bounding box height treated as head/face zone.
        blur_strength: Odd kernel size for GaussianBlur.

    Returns:
        Frame with anonymized head/face regions.
    """
    if xyxy_boxes is None or len(xyxy_boxes) == 0:
        return frame

    h_img, w_img = frame.shape[:2]
    k = blur_strength if blur_strength % 2 == 1 else blur_strength + 1

    for box in xyxy_boxes:
        x1, y1, x2, y2 = [round(v) for v in box[:4]]
        x1 = max(0, min(w_img - 1, x1))
        x2 = max(0, min(w_img, x2))
        y1 = max(0, min(h_img - 1, y1))
        y2 = max(0, min(h_img, y2))

        bw = x2 - x1
        bh = y2 - y1
        if bw < 8 or bh < 12:
            continue

        head_y2 = min(y2, y1 + max(10, int(bh * head_ratio)))
        roi = frame[y1:head_y2, x1:x2]
        if roi.size == 0:
            continue

        # Scale kernel dynamically so small boxes still blur cleanly
        dyn_k = min(k, max(9, (min(roi.shape[0], roi.shape[1]) // 2) * 2 + 1))
        if dyn_k % 2 == 0:
            dyn_k += 1
        frame[y1:head_y2, x1:x2] = cv2.GaussianBlur(roi, (dyn_k, dyn_k), 0)

    return frame
