"""Single-shot SAM 2.1 Tiny (Apache-2.0) cafe table contour refiner.

Runs ONCE per camera during auto-zone discovery on the median background frame,
refining rectangular RF-DETR table boxes into perspective-accurate 4..8 vertex
polygons with strict non-overlap and quality-fallback guarantees, then frees GPU VRAM.
"""

from __future__ import annotations

import logging
from typing import Any

import cv2
import numpy as np
import torch

from cv_engine.human_filter import get_best_device

logger = logging.getLogger("retail_vision.sam2_zones")

_SAM2_MODEL_ID = "facebook/sam2.1-hiera-tiny"


def _simplify_mask_to_polygon(
    mask_u8: np.ndarray,
    box_px: tuple[float, float, float, float],
    frame_w: int,
    frame_h: int,
) -> list[list[float]] | None:
    """Convert a binary uint8 mask into a clean 4..8 vertex normalized polygon."""
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    closed = cv2.morphologyEx(mask_u8, cv2.MORPH_CLOSE, kernel)
    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    largest = max(contours, key=cv2.contourArea)
    area = float(cv2.contourArea(largest))
    x1, y1, x2, y2 = box_px
    box_area = max(1.0, (x2 - x1) * (y2 - y1))
    ratio = area / box_area
    if ratio < 0.55 or ratio > 1.25:
        return None
    mx_pts = largest.reshape(-1, 2)
    mask_w = float(mx_pts[:, 0].max() - mx_pts[:, 0].min())
    mask_h = float(mx_pts[:, 1].max() - mx_pts[:, 1].min())
    if mask_w < 0.85 * max(1.0, x2 - x1) or mask_h < 0.72 * max(1.0, y2 - y1):
        return None

    # Use convex hull of the table mask and expand slightly (10%) toward seating edges
    # while clamping strictly inside the non-overlapping seating box.
    hull = cv2.convexHull(largest)
    hull_pts = hull.reshape(-1, 2).astype(np.float32)
    centroid = hull_pts.mean(axis=0, keepdims=True)
    hull_expanded = (centroid + 1.12 * (hull_pts - centroid)).astype(np.float32)
    peri = float(cv2.arcLength(hull_expanded.reshape(-1, 1, 2), True))
    if peri < 12.0:
        return None

    approx = None
    for eps_frac in (0.025, 0.032, 0.042, 0.055, 0.018):
        cand = cv2.approxPolyDP(hull_expanded.reshape(-1, 1, 2), eps_frac * peri, True)
        if 4 <= len(cand) <= 8:
            approx = cand
            break
    if approx is None:
        return None

    # Clamp vertices strictly inside the non-overlapping table+seating box (+2% margin)
    bw = max(4.0, x2 - x1)
    bh = max(4.0, y2 - y1)
    mx, my = 0.02 * bw, 0.02 * bh
    cx1, cy1 = max(0.0, x1 - mx), max(0.0, y1 - my)
    cx2, cy2 = min(float(frame_w - 1), x2 + mx), min(float(frame_h - 1), y2 + my)

    pts_norm: list[list[float]] = []
    for p in approx.reshape(-1, 2):
        px = max(cx1, min(cx2, float(p[0])))
        py = max(cy1, min(cy2, float(p[1])))
        pts_norm.append([round(px / float(frame_w), 4), round(py / float(frame_h), 4)])
    return pts_norm if len(pts_norm) >= 4 else None


def refine_cafe_table_polygons_with_sam2(
    median_bg_bgr: np.ndarray,
    zones: list[dict[str, Any]],
    *,
    device: str | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Refine table zone polygons using one-shot SAM 2.1 Tiny box prompts, with safe fallback."""
    table_indices = [
        idx for idx, z in enumerate(zones) if str(z.get("zone_type", "")).lower() == "table"
    ]
    if not table_indices or median_bg_bgr is None or median_bg_bgr.size == 0:
        return zones, {"sam2_attempted": 0, "sam2_refined": 0}

    dev = device if device is not None else get_best_device()
    h, w = median_bg_bgr.shape[:2]

    # Build pixel boxes from existing non-overlapping table polygons
    boxes_px: list[tuple[float, float, float, float]] = []
    valid_indices: list[int] = []
    for idx in table_indices:
        poly = zones[idx].get("polygon") or []
        if len(poly) < 3:
            continue
        xs = [float(p[0]) * w for p in poly]
        ys = [float(p[1]) * h for p in poly]
        x1, y1, x2, y2 = min(xs), min(ys), max(xs), max(ys)
        if (x2 - x1) < 16.0 or (y2 - y1) < 16.0:
            continue
        boxes_px.append((x1, y1, x2, y2))
        valid_indices.append(idx)

    if not boxes_px:
        return zones, {"sam2_attempted": 0, "sam2_refined": 0}

    sam_model = None
    sam_proc = None
    refined_count = 0
    out_zones = [dict(z) for z in zones]

    try:
        from PIL import Image
        from transformers import Sam2Model, Sam2Processor

        logger.info("Running one-shot SAM 2.1 Tiny table refinement for %d tables on %s", len(boxes_px), dev)
        sam_proc = Sam2Processor.from_pretrained(_SAM2_MODEL_ID)
        sam_model = Sam2Model.from_pretrained(_SAM2_MODEL_ID).to(dev).eval()

        img_rgb = Image.fromarray(cv2.cvtColor(median_bg_bgr, cv2.COLOR_BGR2RGB))
        input_boxes = [[[b[0], b[1], b[2], b[3]] for b in boxes_px]]
        inputs = sam_proc(images=img_rgb, input_boxes=input_boxes, return_tensors="pt").to(dev)

        with torch.inference_mode():
            outputs = sam_model(**inputs)

        masks_t = sam_proc.post_process_masks(outputs.pred_masks.cpu(), inputs["original_sizes"])[0]
        iou_scores = outputs.iou_scores.cpu().numpy()[0]  # shape (num_tables, 3)

        occupied_union = np.zeros((h, w), dtype=np.uint8)
        for k, (z_idx, box_px) in enumerate(zip(valid_indices, boxes_px)):
            cand_scores = iou_scores[k]
            best_m = int(np.argmax(cand_scores))
            best_iou = float(cand_scores[best_m])
            if best_iou < 0.45:
                continue

            raw_mask = (masks_t[k, best_m].numpy() > 0).astype(np.uint8)
            # Subtract any already-accepted table mask to guarantee zero overlap
            clean_mask = np.where(occupied_union > 0, 0, raw_mask).astype(np.uint8)
            poly_norm = _simplify_mask_to_polygon(clean_mask, box_px, w, h)
            if poly_norm is None:
                continue

            # Ensure mask IoU with original non-overlapping box is healthy (>= 0.35)
            box_mask = np.zeros((h, w), dtype=np.uint8)
            cv2.rectangle(
                box_mask,
                (int(round(box_px[0])), int(round(box_px[1]))),
                (int(round(box_px[2])), int(round(box_px[3]))),
                1,
                -1,
            )
            inter = int(np.logical_and(clean_mask > 0, box_mask > 0).sum())
            union = int(np.logical_or(clean_mask > 0, box_mask > 0).sum())
            box_iou = float(inter) / float(max(1, union))
            if box_iou < 0.35:
                continue

            out_zones[z_idx]["polygon"] = poly_norm
            poly_px = np.array([[int(round(p[0] * w)), int(round(p[1] * h))] for p in poly_norm], dtype=np.int32)
            cv2.fillPoly(occupied_union, [poly_px], 1)
            refined_count += 1
    except Exception as exc:
        logger.warning("SAM 2.1 table refinement skipped (%s); keeping clean rectangles", exc)
    finally:
        # Immediately release VRAM so live video inference has 0 MB SAM overhead
        del sam_model, sam_proc
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    return out_zones, {"sam2_attempted": len(boxes_px), "sam2_refined": refined_count}
