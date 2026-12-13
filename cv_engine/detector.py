"""Apache-2.0 RF-DETR object detector with thread-safe caching and COCO-80 ID normalization."""

from __future__ import annotations

import logging
import threading
from dataclasses import dataclass

import cv2
import numpy as np
import torch
from rfdetr import RFDETRInference, RFDETRMedium, RFDETRNano, RFDETRSmall
from rfdetr.assets.coco_classes import COCO_CLASSES

from cv_engine.human_filter import get_best_device

logger = logging.getLogger("retail_vision.detector")


@dataclass(frozen=True)
class _VariantSpec:
    model_cls: type[RFDETRNano | RFDETRSmall | RFDETRMedium]
    label: str


_VARIANT_SPECS: dict[str, _VariantSpec] = {
    "nano": _VariantSpec(RFDETRNano, "RF-DETR-Nano (Apache-2.0)"),
    "small": _VariantSpec(RFDETRSmall, "RF-DETR-Small (Apache-2.0)"),
    "medium": _VariantSpec(RFDETRMedium, "RF-DETR-Medium (Apache-2.0)"),
}


def _build_coco91_to_coco80_lut() -> np.ndarray:
    """Map RF-DETR's 1-indexed COCO category IDs (with gaps, 1..90) to contiguous 0..79 IDs."""
    sorted_raw_ids = sorted(COCO_CLASSES)
    lut = np.full(sorted_raw_ids[-1] + 1, -1, dtype=np.int32)
    for coco0_id, raw_id in enumerate(sorted_raw_ids):
        lut[raw_id] = coco0_id
    return lut


_COCO91_TO_COCO80 = _build_coco91_to_coco80_lut()
_PREDICTOR_CACHE: dict[tuple[str, str], RFDETRInference] = {}
_PREDICTOR_LOCKS: dict[tuple[str, str], threading.Lock] = {}
_CACHE_LOCK = threading.Lock()


def _load_predictor(variant: str, device: str) -> tuple[RFDETRInference, threading.Lock]:
    cache_key = (variant, device)
    with _CACHE_LOCK:
        cached = _PREDICTOR_CACHE.get(cache_key)
        if cached is not None:
            return cached, _PREDICTOR_LOCKS[cache_key]

        spec = _VARIANT_SPECS[variant]
        dtype = torch.float16 if device.startswith("cuda") else torch.float32
        logger.info("Loading %s on %s (%s)", spec.label, device, dtype)
        base_model = spec.model_cls(device=device)
        # compile=False avoids process-wide CUDA graph cache flushes in serving threads and 30s+ JIT trace stalls.
        predictor = base_model.inference(compile=False, dtype=dtype)
        del base_model
        if device.startswith("cuda"):
            torch.cuda.empty_cache()

        infer_lock = threading.Lock()
        _PREDICTOR_CACHE[cache_key] = predictor
        _PREDICTOR_LOCKS[cache_key] = infer_lock
        return predictor, infer_lock


def _map_raw_class_ids(raw_ids: np.ndarray) -> np.ndarray:
    # Boundary cases: empty array -> empty int32; out-of-range or gap COCO ID -> -1 (never person=0).
    ids_i64 = np.asarray(raw_ids, dtype=np.int64)
    mapped = np.full(len(ids_i64), -1, dtype=np.int32)
    in_bounds = (ids_i64 >= 0) & (ids_i64 < len(_COCO91_TO_COCO80))
    mapped[in_bounds] = _COCO91_TO_COCO80[ids_i64[in_bounds]]
    return mapped


class RFDetrDetector:
    """Thread-safe RF-DETR wrapper returning OpenCV-friendly arrays with 0-indexed COCO IDs."""

    def __init__(self, variant: str = "small", device: str | None = None) -> None:
        normalized = variant.strip().lower()
        if normalized not in _VARIANT_SPECS:
            supported = ", ".join(sorted(_VARIANT_SPECS))
            raise ValueError(
                f"Unsupported RF-DETR variant {variant!r}; expected one of: {supported}"
            )
        self._variant = normalized
        self._device = device if device is not None else get_best_device()
        self._predictor, self._infer_lock = _load_predictor(self._variant, self._device)

    @property
    def model_label(self) -> str:
        return _VARIANT_SPECS[self._variant].label

    def detect(
        self, frame_bgr: np.ndarray, threshold: float = 0.25
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Run inference on a BGR frame and return (xyxy_f32, conf_f32, coco0_cls_i32)."""
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        with self._infer_lock:
            detections = self._predictor.predict(
                frame_rgb, threshold=threshold, include_source_image=False
            )
        if (
            len(detections) == 0
            or detections.confidence is None
            or detections.class_id is None
        ):
            return (
                np.empty((0, 4), dtype=np.float32),
                np.empty((0,), dtype=np.float32),
                np.empty((0,), dtype=np.int32),
            )
        return (
            np.asarray(detections.xyxy, dtype=np.float32),
            np.asarray(detections.confidence, dtype=np.float32),
            _map_raw_class_ids(detections.class_id),
        )

    def detect_with_regional_sahi(
        self,
        frame_bgr: np.ndarray,
        threshold: float = 0.25,
        roi_norm: tuple[float, float, float, float] | None = None,
        nms_iou: float = 0.45,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Full-frame RF-DETR + Regional SAHI zoomed pass on dense queue/table ROI.

        Recovers small, distant, or partially occluded short shoppers/children without
        full-grid tiling overhead (SAHI, Akyon et al. ICIP 2022).
        """
        xyxy, conf, cls = self.detect(frame_bgr, threshold=threshold)
        if roi_norm is None:
            return xyxy, conf, cls

        h, w = frame_bgr.shape[:2]
        x1 = max(0, min(w - 32, int(round(roi_norm[0] * w))))
        y1 = max(0, min(h - 32, int(round(roi_norm[1] * h))))
        x2 = max(x1 + 32, min(w, int(round(roi_norm[2] * w))))
        y2 = max(y1 + 32, min(h, int(round(roi_norm[3] * h))))
        if (x2 - x1) < 64 or (y2 - y1) < 64 or ((x2 - x1) >= w - 8 and (y2 - y1) >= h - 8):
            return xyxy, conf, cls

        crop = frame_bgr[y1:y2, x1:x2]
        c_xyxy, c_conf, c_cls = self.detect(crop, threshold=max(0.18, threshold - 0.03))
        if len(c_xyxy) == 0:
            return xyxy, conf, cls

        c_xyxy = c_xyxy.copy()
        c_xyxy[:, [0, 2]] += float(x1)
        c_xyxy[:, [1, 3]] += float(y1)
        # Keep only person detections (class 0) from regional zoom so furniture/bags are never duplicated.
        p_mask = c_cls == 0
        if not np.any(p_mask):
            return xyxy, conf, cls

        c_xyxy, c_conf, c_cls = c_xyxy[p_mask], c_conf[p_mask], c_cls[p_mask]
        if len(xyxy) == 0:
            return c_xyxy, c_conf, c_cls

        all_xyxy = np.vstack([xyxy, c_xyxy])
        all_conf = np.concatenate([conf, c_conf])
        all_cls = np.concatenate([cls, c_cls])

        # Class-aware Weighted Boxes Fusion (WBF, Solovyev et al., arXiv:1910.13302):
        # Blends overlapping full-frame + Regional SAHI boxes by confidence weight instead of
        # greedy suppression, reducing frame-to-frame box jitter at ROI boundaries.
        order = np.argsort(-all_conf)
        clusters_boxes: list[list[np.ndarray]] = []
        clusters_confs: list[list[float]] = []
        clusters_cls: list[int] = []
        clusters_rep: list[np.ndarray] = []

        for idx in order:
            box_i = all_xyxy[idx]
            conf_i = float(all_conf[idx])
            cls_i = int(all_cls[idx])
            area_i = max(1e-6, float(box_i[2] - box_i[0]) * float(box_i[3] - box_i[1]))

            best_c = -1
            best_iou = 0.0
            for c_idx, rep in enumerate(clusters_rep):
                if clusters_cls[c_idx] != cls_i:
                    continue
                ix1 = max(float(box_i[0]), float(rep[0]))
                iy1 = max(float(box_i[1]), float(rep[1]))
                ix2 = min(float(box_i[2]), float(rep[2]))
                iy2 = min(float(box_i[3]), float(rep[3]))
                inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
                if inter <= 0.0:
                    continue
                area_r = max(1e-6, float(rep[2] - rep[0]) * float(rep[3] - rep[1]))
                iou = inter / max(1e-6, area_i + area_r - inter)
                contain_i = inter / area_i
                if (iou >= nms_iou or contain_i >= 0.80) and iou >= best_iou:
                    best_iou = iou
                    best_c = c_idx

            if best_c >= 0:
                clusters_boxes[best_c].append(box_i)
                clusters_confs[best_c].append(conf_i)
                w_arr = np.asarray(clusters_confs[best_c], dtype=np.float32)[:, None]
                b_arr = np.asarray(clusters_boxes[best_c], dtype=np.float32)
                clusters_rep[best_c] = (b_arr * w_arr).sum(axis=0) / max(1e-6, float(w_arr.sum()))
            else:
                clusters_boxes.append([box_i])
                clusters_confs.append([conf_i])
                clusters_cls.append(cls_i)
                clusters_rep.append(box_i.copy())

        fused_xyxy = np.asarray(clusters_rep, dtype=np.float32)
        fused_conf = np.asarray([max(cs) for cs in clusters_confs], dtype=np.float32)
        fused_cls = np.asarray(clusters_cls, dtype=np.int32)
        return fused_xyxy, fused_conf, fused_cls
