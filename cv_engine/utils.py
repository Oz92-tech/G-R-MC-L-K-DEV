"""Shared pure-CV utility helpers (color conversion, safe numeric parsing, even frame resizing)."""

from __future__ import annotations

import math
from typing import Any

import cv2
import numpy as np


def hex_to_bgr(color_hex: str) -> tuple[int, int, int]:
    """Convert '#RRGGBB' hex string to OpenCV BGR tuple."""
    h = color_hex.lstrip("#")
    if len(h) != 6:
        return (200, 180, 80)
    return (int(h[4:6], 16), int(h[2:4], 16), int(h[0:2], 16))


def positive_finite_float(value: Any, default: float) -> float:
    """Return value as float if finite and positive (and not bool), else default."""
    if isinstance(value, bool):
        return default
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return default
    if not math.isfinite(parsed) or parsed <= 0.0:
        return default
    return parsed


def resize_frame_even(
    frame: np.ndarray,
    max_width: int = 960,
    target_size: tuple[int, int] | None = None,
) -> tuple[np.ndarray, int, int]:
    """Resize BGR frame to even dimensions (<= max_width), or to an explicit (w, h)."""
    if target_size is not None:
        tw, th = target_size
        resized = cv2.resize(frame, (tw, th), interpolation=cv2.INTER_AREA)
        return resized, tw, th

    h, w = frame.shape[:2]
    target_w = min(w, max_width)
    target_w -= target_w % 2
    target_w = max(2, target_w)
    target_h = max(2, round(h * (target_w / float(w))))
    target_h -= target_h % 2
    if w == target_w and h == target_h:
        return frame, target_w, target_h
    resized = cv2.resize(frame, (target_w, target_h), interpolation=cv2.INTER_AREA)
    return resized, target_w, target_h
