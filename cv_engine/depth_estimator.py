"""Monocular 3D Relative Depth Estimator using Depth Anything V2 Small (Apache-2.0).

Reference:
    Yang et al. (2024), "Depth Anything V2", arXiv:2406.09414.
    Checkpoint: `depth-anything/Depth-Anything-V2-Small-hf` (24.8M params, Apache-2.0).

Used for:
1. Separating vertically overlapping cafe tables in 3D depth space Z(u, v).
2. Blocking false market queue links across physical shelves/depth jumps |Z_a - Z_b|.
"""

from __future__ import annotations

import logging
import threading

import cv2
import numpy as np
import torch

from cv_engine.human_filter import get_best_device

logger = logging.getLogger("retail_vision.depth")

_MODEL_ID = "depth-anything/Depth-Anything-V2-Small-hf"
_CACHE_LOCK = threading.Lock()
_INFER_LOCK = threading.Lock()
_DEPTH_CACHE: dict[str, tuple[object, object]] = {}


def _load_depth_model(device: str) -> tuple[object, object]:
    with _CACHE_LOCK:
        cached = _DEPTH_CACHE.get(device)
        if cached is not None:
            return cached
        from transformers import AutoImageProcessor, AutoModelForDepthEstimation

        logger.info("Loading Depth Anything V2 Small (Apache-2.0) on %s", device)
        processor = AutoImageProcessor.from_pretrained(_MODEL_ID)
        model = AutoModelForDepthEstimation.from_pretrained(_MODEL_ID)
        model.to(device).eval()
        _DEPTH_CACHE[device] = (processor, model)
        return processor, model


class DepthEstimator:
    """Thread-safe GPU FP16 (with CPU fallback) monocular relative depth wrapper."""

    def __init__(self, device: str | None = None) -> None:
        self.device = device if device is not None else get_best_device()
        self._processor, self._model = _load_depth_model(self.device)

    def predict_depth_map(self, frame_bgr: np.ndarray, *, max_side: int = 518) -> np.ndarray:
        """Return a float32 relative disparity/depth map normalized to [0.0 (far) .. 1.0 (near)]."""
        h0, w0 = frame_bgr.shape[:2]
        scale = min(1.0, float(max_side) / float(max(w0, h0)))
        if scale < 0.99:
            rw, rh = max(64, round(w0 * scale)), max(64, round(h0 * scale))
            work = cv2.resize(frame_bgr, (rw, rh), interpolation=cv2.INTER_AREA)
        else:
            work = frame_bgr

        rgb = cv2.cvtColor(work, cv2.COLOR_BGR2RGB)
        inputs = self._processor(images=rgb, return_tensors="pt")
        inputs = {k: v.to(self.device) for k, v in inputs.items()}

        with _INFER_LOCK, torch.inference_mode():
            use_amp = self.device.startswith("cuda")
            with torch.amp.autocast("cuda", enabled=use_amp):
                outputs = self._model(**inputs)
                pred = outputs.predicted_depth  # shape (1, H', W')

        pred_up = (
            torch.nn.functional.interpolate(
                pred.unsqueeze(1).float(),
                size=(h0, w0),
                mode="bilinear",
                align_corners=False,
            )
            .squeeze()
            .detach()
            .cpu()
            .numpy()
            .astype(np.float32)
        )
        # Robust 2nd..98th percentile normalization keeps depth stable across bright doorway glare.
        lo = float(np.percentile(pred_up, 2))
        hi = float(np.percentile(pred_up, 98))
        span = max(1e-5, hi - lo)
        return np.clip((pred_up - lo) / span, 0.0, 1.0).astype(np.float32)


def sample_box_depth(depth_map: np.ndarray, box: np.ndarray) -> float:
    """Sample robust median relative depth over a person's central torso/hip core."""
    h, w = depth_map.shape[:2]
    x1, y1, x2, y2 = (float(box[0]), float(box[1]), float(box[2]), float(box[3]))
    bw = max(4.0, x2 - x1)
    bh = max(4.0, y2 - y1)
    cx1 = max(0, min(w - 1, int(round(x1 + 0.28 * bw))))
    cx2 = max(cx1 + 1, min(w, int(round(x2 - 0.28 * bw))))
    cy1 = max(0, min(h - 1, int(round(y1 + 0.25 * bh))))
    cy2 = max(cy1 + 1, min(h, int(round(y1 + 0.72 * bh))))
    patch = depth_map[cy1:cy2, cx1:cx2]
    if patch.size == 0:
        return 0.5
    return float(np.median(patch))


def sample_polygon_depth(depth_map: np.ndarray, poly_px: np.ndarray) -> float:
    """Sample robust median relative depth inside a table/region polygon."""
    h, w = depth_map.shape[:2]
    if poly_px is None or len(poly_px) < 3:
        return 0.5
    mask = np.zeros((h, w), dtype=np.uint8)
    cv2.fillPoly(mask, [poly_px.astype(np.int32)], 1)
    vals = depth_map[mask > 0]
    if vals.size == 0:
        return 0.5
    return float(np.median(vals))
