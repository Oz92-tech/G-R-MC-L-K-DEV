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
