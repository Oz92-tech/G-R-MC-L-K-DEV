"""Fast geometric human filter and CUDA/CPU device selection (zero extra models)."""

from __future__ import annotations

import logging
from collections.abc import Sequence

import numpy as np
import torch

logger = logging.getLogger("retail_vision.human_filter")

PERSON_CLASS_ID = 0
ANIMAL_CLASS_IDS = {14, 15, 16, 17, 18, 19, 20, 21, 22, 23}
FURNITURE_BAG_CLASS_IDS = {24, 26, 28, 56}

_DEVICE_CACHE: str | None = None


def get_best_device() -> str:
    global _DEVICE_CACHE
    if _DEVICE_CACHE is None:
        if torch.cuda.is_available():
            _DEVICE_CACHE = "cuda:0"
            logger.info("GPU aktif: %s", torch.cuda.get_device_name(0))
        else:
            _DEVICE_CACHE = "cpu"
    return _DEVICE_CACHE


def get_default_rfdetr_variant() -> str:
    return "medium" if get_best_device().startswith("cuda") else "nano"


def get_default_imgsz() -> int:
    return 960 if get_best_device().startswith("cuda") else 640


def box_iou_and_containment(
    a: Sequence[float], b: Sequence[float]
) -> tuple[float, float]:
    """Return (IoU(a, b), intersection_area / area(a))."""
    ix1 = max(float(a[0]), float(b[0]))
    iy1 = max(float(a[1]), float(b[1]))
    ix2 = min(float(a[2]), float(b[2]))
    iy2 = min(float(a[3]), float(b[3]))
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0.0:
        return 0.0, 0.0
    area_a = max(1e-6, (float(a[2]) - float(a[0])) * (float(a[3]) - float(a[1])))
    area_b = max(1e-6, (float(b[2]) - float(b[0])) * (float(b[3]) - float(b[1])))
    return inter / max(1e-6, area_a + area_b - inter), inter / area_a


def suppress_non_human_conflicts(
    person_xyxy: np.ndarray,
    person_conf: np.ndarray,
    competitor_xyxy: np.ndarray,
    competitor_cls: np.ndarray,
    competitor_conf: np.ndarray,
    frame_shape: tuple[int, int],
    min_person_conf: float = 0.35,
) -> tuple[np.ndarray, int]:
    """Filter animal/bag/chair false positives and degenerate boxes using COCO classes."""
    n = len(person_xyxy)
    if n == 0:
        return np.zeros((0,), dtype=bool), 0

    h_img, w_img = frame_shape
    # Allow smaller/partially occluded children & distant queue shoppers (0.045% of frame area).
    min_box_area = float(max(1, h_img * w_img)) * 0.00045
    keep = np.ones((n,), dtype=bool)

    for i in range(n):
        box = person_xyxy[i]
        p_conf = float(person_conf[i])
        bw = max(1.0, float(box[2] - box[0]))
        bh = max(1.0, float(box[3] - box[1]))
        if p_conf < min_person_conf or (bw * bh) < min_box_area:
            keep[i] = False
            continue
        if (bw / bh) > 2.15 and p_conf < 0.78:
            keep[i] = False
            continue
        if len(competitor_xyxy) > 0:
            keep[i] = not _conflicts_with_competitor(
                box, p_conf, competitor_xyxy, competitor_cls, competitor_conf
            )

    return keep, int(n - np.sum(keep))


def _conflicts_with_competitor(
    box: np.ndarray,
    p_conf: float,
    comp_xyxy: np.ndarray,
    comp_cls: np.ndarray,
    comp_conf: np.ndarray,
) -> bool:
    for c_box, c_cls, c_cf in zip(comp_xyxy, comp_cls, comp_conf):
        cid = int(c_cls)
        iou, contain = box_iou_and_containment(box, c_box)
        if cid in ANIMAL_CLASS_IDS:
            if (iou >= 0.30 or contain >= 0.45) and (
                p_conf < float(c_cf) + 0.25 or p_conf < 0.72
            ):
                return True
        elif cid in FURNITURE_BAG_CLASS_IDS and (
            contain >= 0.72 and p_conf < 0.55 and float(c_cf) >= 0.35
        ):
            return True
    return False
