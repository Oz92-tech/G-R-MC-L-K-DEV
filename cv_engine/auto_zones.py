"""V3 Zero-extra-model Auto-Zone Discovery using median background + existing RF-DETR detector."""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from cv_engine.detector import RFDetrDetector
from cv_engine.human_filter import PERSON_CLASS_ID, box_iou_and_containment
from cv_engine.pipeline_core import DEFAULT_CAFE_ZONES, DEFAULT_ZONES


def _validate_zone_dict(raw: dict[str, Any]) -> dict[str, Any]:
    """Validate zone dict via backend.schemas when installed, or lightweight edge validator."""
    try:
        from backend.schemas import ZoneConfig

        return ZoneConfig.model_validate(raw).model_dump()
    except ImportError:
        poly = raw.get("polygon") or []
        if len(poly) < 3 or not raw.get("id") or not raw.get("name"):
            raise ValueError("Invalid zone dict")
        return dict(raw)


def _validate_door_line_dict(raw: dict[str, Any]) -> dict[str, Any]:
    """Validate door line dict via backend.schemas when installed, or lightweight edge validator."""
    try:
        from backend.schemas import DoorLineConfig

        return DoorLineConfig.model_validate(raw).model_dump()
    except ImportError:
        if len(raw.get("start") or []) != 2 or len(raw.get("end") or []) != 2:
            raise ValueError("Invalid door line dict")
        return dict(raw)

_CHAIR_CLASS_ID = 56
_COUCH_CLASS_ID = 57
_DINING_TABLE_CLASS_ID = 60

_TABLE_PALETTE = (
    "#10b981",
    "#06b6d4",
    "#3b82f6",
    "#f59e0b",
    "#ec4899",
    "#14b8a6",
    "#6366f1",
    "#84cc16",
    "#f97316",
    "#0ea5e9",
    "#a855f7",
    "#22c55e",
)

_MAX_AUTO_TABLES = 12
_GRID_COLS = 12
_GRID_ROWS = 8


def build_median_background(frames: Sequence[np.ndarray]) -> np.ndarray:
    """Compute a clean static background frame via pixel-wise temporal median."""
    if not frames:
        raise ValueError("Median arka plan icin en az 1 kare gereklidir.")
    if len(frames) == 1:
        return np.asarray(frames[0], dtype=np.uint8).copy()
    stack = np.stack([np.asarray(f, dtype=np.uint8) for f in frames], axis=0)
    return np.median(stack, axis=0).astype(np.uint8)


def _enhance_calibration_frame(frame_bgr: np.ndarray) -> np.ndarray:
    """Convert BGR->LAB, apply CLAHE on L channel, convert LAB->BGR."""
    lab = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    l_enhanced = clahe.apply(l)
    lab_enhanced = cv2.merge([l_enhanced, a, b])
    return cv2.cvtColor(lab_enhanced, cv2.COLOR_LAB2BGR)


def _vote_persistent_boxes(
    frame_boxes: Sequence[list[np.ndarray]],
    frame_confs: Sequence[list[float]],
    min_votes: int = 2,
    iou_thresh: float = 0.30,
) -> tuple[list[np.ndarray], list[float]]:
    """Greedily cluster boxes across distinct frames by IoU >= iou_thresh.
    Keep clusters seen in >= min_votes distinct frames.
    Return median [x1,y1,x2,y2] and median conf for each cluster.
    """
    clusters: list[dict] = []  # each: {boxes, confs, frames: set[int]}

    for fi, (f_boxes, f_confs) in enumerate(zip(frame_boxes, frame_confs)):
        for bi, box in enumerate(f_boxes):
            box_arr = np.asarray(box, dtype=np.float32)
            conf = float(f_confs[bi]) if bi < len(f_confs) and f_confs[bi] is not None else 0.5
            placed = False
            for cl in clusters:
                rep = np.median(np.vstack(cl["boxes"]), axis=0).astype(np.float32)
                iou, _ = box_iou_and_containment(box_arr, rep)
                if iou >= iou_thresh:
                    cl["boxes"].append(box_arr)
                    cl["confs"].append(conf)
                    cl["frames"].add(fi)
                    placed = True
                    break
            if not placed:
                clusters.append({"boxes": [box_arr], "confs": [conf], "frames": {fi}})

    out_boxes: list[np.ndarray] = []
    out_confs: list[float] = []
    for cl in clusters:
        if len(cl["frames"]) >= min_votes:
            arr = np.vstack(cl["boxes"])
            out_boxes.append(np.median(arr, axis=0).astype(np.float32))
            out_confs.append(float(np.median(np.asarray(cl["confs"], dtype=np.float32))))
    return (out_boxes, out_confs)


def _clamp(val: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, val))


def _box_to_norm_polygon(
    box: Sequence[float],
    frame_w: int,
    frame_h: int,
    pad_frac: float = 0.12,
    min_side_norm: float = 0.055,
    pad_x: float | None = None,
    pad_y: float | None = None,
) -> list[list[float]] | None:
    x1, y1, x2, y2 = (float(box[0]), float(box[1]), float(box[2]), float(box[3]))
    if x2 <= x1 or y2 <= y1:
        return None
    bw = x2 - x1
    bh = y2 - y1
    eff_px = pad_frac if pad_x is None else pad_x
    eff_py = pad_frac if pad_y is None else pad_y
    px1 = (x1 - bw * eff_px) / float(frame_w)
    py1 = (y1 - bh * eff_py) / float(frame_h)
    px2 = (x2 + bw * eff_px) / float(frame_w)
    py2 = (y2 + bh * eff_py) / float(frame_h)

    nx1 = _clamp(px1, 0.02, 0.98)
    ny1 = _clamp(py1, 0.02, 0.98)
    nx2 = _clamp(px2, 0.02, 0.98)
    ny2 = _clamp(py2, 0.02, 0.98)

    if (nx2 - nx1) < min_side_norm:
        cx = 0.5 * (nx1 + nx2)
        nx1 = _clamp(cx - 0.5 * min_side_norm, 0.02, 0.98 - min_side_norm)
        nx2 = _clamp(nx1 + min_side_norm, 0.02 + min_side_norm, 0.98)
    if (ny2 - ny1) < min_side_norm:
        cy = 0.5 * (ny1 + ny2)
        ny1 = _clamp(cy - 0.5 * min_side_norm, 0.02, 0.98 - min_side_norm)
        ny2 = _clamp(ny1 + min_side_norm, 0.02 + min_side_norm, 0.98)

    area = (nx2 - nx1) * (ny2 - ny1)
    if area <= 0.002:
        return None
    rx1, ry1 = round(nx1, 4), round(ny1, 4)
    rx2, ry2 = round(nx2, 4), round(ny2, 4)
    return [[rx1, ry1], [rx2, ry1], [rx2, ry2], [rx1, ry2]]


def _nms_boxes(
    boxes: Sequence[np.ndarray],
    confs: Sequence[float],
    iou_thresh: float = 0.45,
) -> list[np.ndarray]:
    if not boxes:
        return []
    order = sorted(range(len(boxes)), key=lambda i: float(confs[i]), reverse=True)
    kept: list[np.ndarray] = []
    for idx in order:
        cand = np.asarray(boxes[idx], dtype=np.float32)
        if any(box_iou_and_containment(cand, prev)[0] > iou_thresh for prev in kept):
            continue
        kept.append(cand)
    return kept


def _cluster_unassigned_chairs(
    chair_boxes: Sequence[np.ndarray],
    table_boxes: Sequence[np.ndarray],
) -> list[np.ndarray]:
    unassigned: list[np.ndarray] = []
    for ch in chair_boxes:
        cx = 0.5 * float(ch[0] + ch[2])
        cy = 0.5 * float(ch[1] + ch[3])
        overlaps_table = any(
            box_iou_and_containment(ch, tb)[0] >= 0.15
            or (float(tb[0]) <= cx <= float(tb[2]) and float(tb[1]) <= cy <= float(tb[3]))
            for tb in table_boxes
        )
        if not overlaps_table:
            unassigned.append(np.asarray(ch, dtype=np.float32))

    n = len(unassigned)
    if n == 0:
        return []

    visited = [False] * n
    groups: list[np.ndarray] = []
    for i in range(n):
        if visited[i]:
            continue
        visited[i] = True
        q: deque[int] = deque([i])
        comp: list[np.ndarray] = []
        while q:
            u = q.popleft()
            bu = unassigned[u]
            comp.append(bu)
            ux = 0.5 * float(bu[0] + bu[2])
            uy = 0.5 * float(bu[1] + bu[3])
            uw = max(12.0, float(bu[2] - bu[0]))
            for v in range(n):
                if visited[v]:
                    continue
                bv = unassigned[v]
                vx = 0.5 * float(bv[0] + bv[2])
                vy = 0.5 * float(bv[1] + bv[3])
                vw = max(12.0, float(bv[2] - bv[0]))
                if math.hypot(ux - vx, uy - vy) <= 1.5 * max(uw, vw):
                    visited[v] = True
                    q.append(v)
        if len(comp) >= 2:
            arr = np.vstack(comp)
            groups.append(
                np.array(
                    [
                        float(np.min(arr[:, 0])),
                        float(np.min(arr[:, 1])),
                        float(np.max(arr[:, 2])),
                        float(np.max(arr[:, 3])),
                    ],
                    dtype=np.float32,
                )
            )
    return groups


def _expand_tables_with_chairs(
    tables: Sequence[np.ndarray],
    chair_boxes: Sequence[np.ndarray],
) -> list[tuple[np.ndarray, bool]]:
    """Assign each nearby chair to its single nearest table and expand table boxes into seating unions."""
    if not tables:
        return []
    assigned_chairs: list[list[np.ndarray]] = [[] for _ in tables]

    for ch in chair_boxes:
        cx = 0.5 * float(ch[0] + ch[2])
        cy = 0.5 * float(ch[1] + ch[3])
        best_idx = -1
        best_key: tuple[float, float] = (1e18, 1e18)
        for idx, tb in enumerate(tables):
            tx1, ty1, tx2, ty2 = (float(tb[0]), float(tb[1]), float(tb[2]), float(tb[3]))
            tw = max(1.0, tx2 - tx1)
            th = max(1.0, ty2 - ty1)
            h_gap = max(0.0, tx1 - cx, cx - tx2)
            v_gap = max(0.0, ty1 - cy, cy - ty2)
            if h_gap <= max(0.75 * tw, 40.0) and v_gap <= max(0.65 * th, 35.0):
                tcx = 0.5 * (tx1 + tx2)
                tcy = 0.5 * (ty1 + ty2)
                key = (math.hypot(h_gap, v_gap), math.hypot(cx - tcx, cy - tcy))
                if key < best_key:
                    best_key = key
                    best_idx = idx
        if best_idx >= 0:
            assigned_chairs[best_idx].append(np.asarray(ch, dtype=np.float32))

    expanded: list[tuple[np.ndarray, bool]] = []
    for idx, (tb, chairs) in enumerate(zip(tables, assigned_chairs)):
        tx1, ty1, tx2, ty2 = (float(tb[0]), float(tb[1]), float(tb[2]), float(tb[3]))
        if not chairs:
            expanded.append((np.asarray(tb, dtype=np.float32), False))
            continue
        tw = max(1.0, tx2 - tx1)
        th = max(1.0, ty2 - ty1)
        ux1 = min(tx1, *(float(c[0]) for c in chairs))
        uy1 = min(ty1, *(float(c[1]) for c in chairs))
        ux2 = max(tx2, *(float(c[2]) for c in chairs))
        uy2 = max(ty2, *(float(c[3]) for c in chairs))

        # Prevent vertical expansion from swallowing neighboring tables in aisle perspective.
        min_y1 = ty1 - 0.15 * th
        max_y2 = ty2 + 0.18 * th
        for j, other in enumerate(tables):
            if j == idx:
                continue
            ox1, oy1, ox2, oy2 = (float(other[0]), float(other[1]), float(other[2]), float(other[3]))
            horiz_overlap = min(tx2, ox2) - max(tx1, ox1)
            if horiz_overlap > 0.25 * min(tw, max(1.0, ox2 - ox1)):
                if oy2 <= ty1 + 0.25 * th:
                    min_y1 = max(min_y1, oy2 - 4.0)
                elif oy1 >= ty2 - 0.25 * th:
                    max_y2 = min(max_y2, oy1 + 4.0)

        clamped = np.array(
            [
                max(tx1 - 0.55 * tw, ux1),
                max(min_y1, uy1),
                min(tx2 + 0.55 * tw, ux2),
                min(max_y2, uy2),
            ],
            dtype=np.float32,
        )
        expanded.append((clamped, True))
    return expanded


def _find_static_staff_candidates(
    bg_persons: Sequence[np.ndarray],
    bg_person_confs: Sequence[float],
    sample_person_frames: Sequence[np.ndarray],
    min_persistence: float = 0.50,
) -> list[tuple[np.ndarray, float, float, float]]:
    """Return NMS-deduped static person candidates as (box, conf, persistence, pos_std_norm)."""
    if not bg_persons:
        return []
    n_samples = len(sample_person_frames)
    raw_cands: list[tuple[np.ndarray, float, float, float]] = []

    for box, conf in zip(bg_persons, bg_person_confs):
        box_arr = np.asarray(box, dtype=np.float32)
        if n_samples == 0:
            raw_cands.append((box_arr, float(conf), 1.0, 0.0))
            continue

        bx = 0.5 * float(box_arr[0] + box_arr[2])
        by = 0.5 * float(box_arr[1] + box_arr[3])
        scale = max(24.0, float(box_arr[2] - box_arr[0]), float(box_arr[3] - box_arr[1]))
        matched_pts: list[tuple[float, float]] = []
        for frame_boxes in sample_person_frames:
            if len(frame_boxes) == 0:
                continue
            best_pt: tuple[float, float] | None = None
            best_dist = 1e18
            for fb in frame_boxes:
                fx = 0.5 * float(fb[0] + fb[2])
                fy = 0.5 * float(fb[1] + fb[3])
                dist = math.hypot(bx - fx, by - fy)
                if (dist <= 0.60 * scale or box_iou_and_containment(box_arr, fb)[0] >= 0.25) and (
                    dist < best_dist
                ):
                    best_dist = dist
                    best_pt = (fx, fy)
            if best_pt is not None:
                matched_pts.append(best_pt)

        persistence = len(matched_pts) / float(n_samples)
        if persistence >= min_persistence:
            if len(matched_pts) >= 2:
                xs = [p[0] for p in matched_pts]
                ys = [p[1] for p in matched_pts]
                pos_std_norm = math.hypot(float(np.std(xs)), float(np.std(ys))) / scale
            else:
                pos_std_norm = 0.0
            raw_cands.append((box_arr, float(conf), persistence, pos_std_norm))

    raw_cands.sort(key=lambda item: (item[2], item[1]), reverse=True)
    kept: list[tuple[np.ndarray, float, float, float]] = []
    for cand in raw_cands:
        if any(box_iou_and_containment(cand[0], prev[0])[0] > 0.40 for prev in kept):
            continue
        kept.append(cand)
    return kept


def _dist_to_norm_rect(x: float, y: float, rect: tuple[float, float, float, float]) -> float:
    dx = max(0.0, rect[0] - x, x - rect[2])
    dy = max(0.0, rect[1] - y, y - rect[3])
    return math.hypot(dx, dy)


def _find_stationary_norm_points(
    sample_person_frames: Sequence[np.ndarray],
    frame_w: int,
    frame_h: int,
) -> list[tuple[float, float]]:
    n_samples = len(sample_person_frames)
    if n_samples < 3:
        return []
    fw = float(max(1, frame_w))
    fh = float(max(1, frame_h))
    per_frame_centers: list[list[tuple[float, float]]] = [
        [
            ((0.5 * float(b[0] + b[2])) / fw, (0.5 * float(b[1] + b[3])) / fh)
            for b in frame_boxes
        ]
        for frame_boxes in sample_person_frames
    ]
    min_static_frames = max(2, math.ceil(0.55 * n_samples))
    stationary: list[tuple[float, float]] = []
    for centers in per_frame_centers:
        for cx, cy in centers:
            if any(math.hypot(cx - sx, cy - sy) <= 0.06 for sx, sy in stationary):
                continue
            hits = sum(
                1
                for f_centers in per_frame_centers
                if any(math.hypot(cx - fx, cy - fy) <= 0.06 for fx, fy in f_centers)
            )
            if hits >= min_static_frames:
                stationary.append((cx, cy))
    return stationary


def _propose_door_line(
    sample_person_frames: Sequence[np.ndarray],
    frame_w: int,
    frame_h: int,
    bg_persons: Sequence[np.ndarray] = (),
    table_polygons: Sequence[Sequence[Sequence[float]]] = (),
) -> dict[str, Any] | None:
    n_samples = len(sample_person_frames)
    if n_samples < 2:
        return None
    fw = float(max(1, frame_w))
    fh = float(max(1, frame_h))

    bg_info = [
        ((0.5 * float(b[0] + b[2])) / fw, (0.5 * float(b[1] + b[3])) / fh, b)
        for b in bg_persons
    ]
    table_rects = [
        (
            min(float(pt[0]) for pt in poly),
            min(float(pt[1]) for pt in poly),
            max(float(pt[0]) for pt in poly),
            max(float(pt[1]) for pt in poly),
        )
        for poly in table_polygons
        if len(poly) >= 3
    ]
    stationary_pts = _find_stationary_norm_points(sample_person_frames, frame_w, frame_h)

    edge_frames: dict[str, list[list[float]]] = {
        "left": [[] for _ in range(n_samples)],
        "right": [[] for _ in range(n_samples)],
        "top": [[] for _ in range(n_samples)],
        "bottom": [[] for _ in range(n_samples)],
    }
    for f_idx, frame_boxes in enumerate(sample_person_frames):
        for box in frame_boxes:
            nx = (0.5 * float(box[0] + box[2])) / fw
            ncy = (0.5 * float(box[1] + box[3])) / fh
            ny = float(box[3]) / fh

            near_bg = any(
                math.hypot(nx - bx, ncy - by) <= 0.12
                or box_iou_and_containment(box, bbox)[0] >= 0.25
                for bx, by, bbox in bg_info
            )
            if near_bg:
                continue
            near_table = any(
                _dist_to_norm_rect(nx, ncy, rect) <= 0.12
                or _dist_to_norm_rect(nx, ny, rect) <= 0.12
                for rect in table_rects
            )
            if near_table:
                continue
            near_static = any(math.hypot(nx - sx, ncy - sy) <= 0.12 for sx, sy in stationary_pts)
            if near_static:
                continue

            if nx <= 0.15:
                edge_frames["left"][f_idx].append(_clamp(ny, 0.05, 0.95))
            if nx >= 0.85:
                edge_frames["right"][f_idx].append(_clamp(ny, 0.05, 0.95))
            if ny <= 0.15 or ncy <= 0.15:
                edge_frames["top"][f_idx].append(_clamp(nx, 0.05, 0.95))
            if ny >= 0.85:
                edge_frames["bottom"][f_idx].append(_clamp(nx, 0.05, 0.95))

    min_hits = max(2, n_samples // 4)
    best_edge: str | None = None
    best_score: tuple[int, int] = (0, 0)
    best_vals: list[float] = []

    for edge, f_lists in edge_frames.items():
        vals = [c for fl in f_lists for c in fl]
        if len(vals) < min_hits:
            continue
        transitions = 0
        for i in range(1, n_samples):
            prev_fl, curr_fl = f_lists[i - 1], f_lists[i]
            if (
                len(prev_fl) != len(curr_fl)
                or (
                    prev_fl
                    and curr_fl
                    and abs(float(np.mean(curr_fl)) - float(np.mean(prev_fl))) >= 0.08
                )
            ):
                transitions += 1
        if transitions < 2:
            continue
        score = (transitions, len(vals))
        if score > best_score:
            best_score = score
            best_edge = edge
            best_vals = vals

    if best_edge is None or not best_vals:
        return None

    arr = np.asarray(best_vals, dtype=np.float32)
    lo = float(np.percentile(arr, 10)) - 0.08
    hi = float(np.percentile(arr, 90)) + 0.08
    if (hi - lo) < 0.25:
        mid = 0.5 * (lo + hi)
        lo, hi = mid - 0.15, mid + 0.15
    lo = round(_clamp(lo, 0.06, 0.70), 4)
    hi = round(_clamp(hi, lo + 0.20, 0.94), 4)

    if best_edge == "bottom":
        raw = {
            "enabled": True,
            "name": "Otomatik Giris Cizgisi",
            "start": [lo, 0.88],
            "end": [hi, 0.88],
            "in_direction": "left",
            "color_hex": "#f59e0b",
        }
    elif best_edge == "top":
        raw = {
            "enabled": True,
            "name": "Otomatik Giris Cizgisi",
            "start": [lo, 0.12],
            "end": [hi, 0.12],
            "in_direction": "right",
            "color_hex": "#f59e0b",
        }
    elif best_edge == "left":
        raw = {
            "enabled": True,
            "name": "Otomatik Giris Cizgisi",
            "start": [0.12, lo],
            "end": [0.12, hi],
            "in_direction": "left",
            "color_hex": "#f59e0b",
        }
    else:
        raw = {
            "enabled": True,
            "name": "Otomatik Giris Cizgisi",
            "start": [0.88, lo],
            "end": [0.88, hi],
            "in_direction": "right",
            "color_hex": "#f59e0b",
        }

    return _validate_door_line_dict(raw)


def _is_standing_cafe_staff(
    sbox: np.ndarray,
    persistence: float,
    furniture_boxes: Sequence[np.ndarray],
) -> bool:
    """Strictly require standing posture, high persistence, and clear separation from seating furniture."""
    if persistence < 0.65:
        return False
    bw = max(1.0, float(sbox[2] - sbox[0]))
    bh = max(1.0, float(sbox[3] - sbox[1]))
    if (bh / bw) < 1.55:
        return False
    scx = 0.5 * float(sbox[0] + sbox[2])
    scy = 0.5 * float(sbox[1] + sbox[3])
    for fbox in furniture_boxes:
        iou, cont = box_iou_and_containment(sbox, fbox)
        if iou > 0.03 or cont > 0.15:
            return False
        fcx = 0.5 * float(fbox[0] + fbox[2])
        fcy = 0.5 * float(fbox[1] + fbox[3])
        fw = max(1.0, float(fbox[2] - fbox[0]))
        fh = max(1.0, float(fbox[3] - fbox[1]))
        if math.hypot(scx - fcx, scy - fcy) <= 0.85 * max(fw, fh):
            return False
    return True


def _propose_cafe_zones(
    *,
    frame_w: int,
    frame_h: int,
    bg_xyxy: np.ndarray,
    bg_conf: np.ndarray,
    bg_cls: np.ndarray,
    sample_person_frames: Sequence[np.ndarray],
) -> tuple[list[dict[str, Any]], int, int, int, str]:
    # Treat dining tables as primary table anchors; couches/banquettes act as seating companions
    # (just like chairs) so a wall bench next to a table does not become a fake separate table!
    table_mask = bg_cls == _DINING_TABLE_CLASS_ID
    couch_mask = bg_cls == _COUCH_CLASS_ID
    chair_mask = bg_cls == _CHAIR_CLASS_ID
    person_mask = bg_cls == PERSON_CLASS_ID

    raw_tables = [bg_xyxy[i] for i in np.where(table_mask)[0]]
    raw_table_confs = [float(bg_conf[i]) for i in np.where(table_mask)[0]]
    couch_boxes = [bg_xyxy[i] for i in np.where(couch_mask)[0]]
    couch_confs = [float(bg_conf[i]) for i in np.where(couch_mask)[0]]
    chair_boxes = [bg_xyxy[i] for i in np.where(chair_mask)[0]] + couch_boxes
    if not raw_tables and couch_boxes:
        raw_tables = couch_boxes
        raw_table_confs = couch_confs
    bg_persons = [bg_xyxy[i] for i in np.where(person_mask)[0]]
    bg_person_confs = [float(bg_conf[i]) for i in np.where(person_mask)[0]]

    tables = _nms_boxes(raw_tables, raw_table_confs, iou_thresh=0.68)
    if len(tables) < 2 and chair_boxes:
        chair_groups = _cluster_unassigned_chairs(chair_boxes, tables)
        if chair_groups:
            merged = list(tables) + chair_groups
            merged_confs = [0.9] * len(tables) + [0.6] * len(chair_groups)
            tables = _nms_boxes(merged, merged_confs, iou_thresh=0.68)

    row_band = max(1.0, 0.18 * float(frame_h))
    tables.sort(
        key=lambda b: (
            int((0.5 * float(b[1] + b[3])) // row_band),
            0.5 * float(b[0] + b[2]),
        )
    )
    tables = tables[:_MAX_AUTO_TABLES]
    expanded_tables = _expand_tables_with_chairs(tables, chair_boxes)

    # Partition overlapping adjacent tables along their dominant separation axis (X or Y)
    # so vertically stacked perspective tables or side-by-side tables do not overlap.
    padded_boxes: list[np.ndarray] = []
    for seating_box, has_chairs in expanded_tables:
        x1, y1, x2, y2 = (float(seating_box[0]), float(seating_box[1]), float(seating_box[2]), float(seating_box[3]))
        bw = max(1.0, x2 - x1)
        bh = max(1.0, y2 - y1)
        px = (0.08 if has_chairs else 0.18) * bw
        py = (0.06 if has_chairs else 0.14) * bh
        padded_boxes.append(
            np.array(
                [
                    max(0.0, x1 - px),
                    max(0.0, y1 - py),
                    min(float(frame_w), x2 + px),
                    min(float(frame_h), y2 + py),
                ],
                dtype=np.float32,
            )
        )

    gap_px = 4.0
    for i in range(len(padded_boxes)):
        for j in range(i + 1, len(padded_boxes)):
            a, b = padded_boxes[i], padded_boxes[j]
            ix = min(float(a[2]), float(b[2])) - max(float(a[0]), float(b[0]))
            iy = min(float(a[3]), float(b[3])) - max(float(a[1]), float(b[1]))
            if ix <= 0.0 or iy <= 0.0:
                continue
            acx, acy = 0.5 * float(a[0] + a[2]), 0.5 * float(a[1] + a[3])
            bcx, bcy = 0.5 * float(b[0] + b[2]), 0.5 * float(b[1] + b[3])
            if abs(bcy - acy) >= abs(bcx - acx):
                top, bot = (a, b) if acy <= bcy else (b, a)
                mid_y = 0.5 * (float(top[3]) + float(bot[1]))
                if mid_y - gap_px > float(top[1]) + 14.0 and mid_y + gap_px < float(bot[3]) - 14.0:
                    top[3] = mid_y - gap_px
                    bot[1] = mid_y + gap_px
            else:
                lft, rgt = (a, b) if acx <= bcx else (b, a)
                mid_x = 0.5 * (float(lft[2]) + float(rgt[0]))
                if mid_x - gap_px > float(lft[0]) + 14.0 and mid_x + gap_px < float(rgt[2]) - 14.0:
                    lft[2] = mid_x - gap_px
                    rgt[0] = mid_x + gap_px

    zones: list[dict[str, Any]] = []
    for idx, pbox in enumerate(padded_boxes, start=1):
        poly = _box_to_norm_polygon(pbox, frame_w, frame_h, pad_x=0.0, pad_y=0.0)
        if poly is None:
            continue
        zones.append(
            {
                "id": f"auto_table_{idx}",
                "name": f"Masa {idx}",
                "category": "Otomatik Masa",
                "zone_type": "table",
                "color_hex": _TABLE_PALETTE[(idx - 1) % len(_TABLE_PALETTE)],
                "capacity_alert": 6,
                "polygon": poly,
            }
        )

    furniture_boxes = list(tables) + [eb for eb, _ in expanded_tables] + list(chair_boxes)
    staff_cands = _find_static_staff_candidates(
        bg_persons, bg_person_confs, sample_person_frames, min_persistence=0.65
    )
    staff_boxes = [
        sbox
        for sbox, _conf, persistence, _pos_var in staff_cands
        if _is_standing_cafe_staff(sbox, persistence, furniture_boxes)
    ]
    for s_idx, sbox in enumerate(staff_boxes[:2], start=1):
        poly = _box_to_norm_polygon(sbox, frame_w, frame_h, pad_frac=0.12)
        if poly is None:
            continue
        zones.append(
            {
                "id": "auto_staff_bar" if s_idx == 1 else f"auto_staff_bar_{s_idx}",
                "name": "Bar / Personel" if s_idx == 1 else f"Bar / Personel {s_idx}",
                "category": "Personel",
                "zone_type": "exclusion",
                "color_hex": "#8b5cf6",
                "capacity_alert": 0,
                "polygon": poly,
            }
        )

    tables_found = sum(1 for z in zones if z["zone_type"] == "table")
    static_staff_found = sum(1 for z in zones if z["zone_type"] == "exclusion")

    if tables_found == 0:
        fallback = [dict(z) for z in DEFAULT_CAFE_ZONES]
        zones = fallback + [z for z in zones if z["zone_type"] == "exclusion"]
        summary = (
            "Otomatik masa tespit edilemedi; varsayilan kafe bolgelerine geri donuldu"
            + (f" ({static_staff_found} personel dislama alani eklendi)." if static_staff_found else ".")
        )
    else:
        summary = (
            f"Otomatik kesif: {tables_found} masa"
            + (f" ve {static_staff_found} bar/personel dislama alani" if static_staff_found else "")
            + " onerildi."
        )

    return zones, tables_found, len(chair_boxes), static_staff_found, summary


def _select_best_market_cashier(
    staff_cands: Sequence[tuple[np.ndarray, float, float, float]],
    sample_person_frames: Sequence[np.ndarray],
) -> np.ndarray | None:
    if not staff_cands:
        return None
    high_persist = [c for c in staff_cands if c[2] >= 0.60]
    pool = high_persist if high_persist else list(staff_cands)
    n_samples = max(1, len(sample_person_frames))

    best_box: np.ndarray | None = None
    best_score = -1e9
    for sbox, conf, persistence, pos_std_norm in pool:
        sx = 0.5 * float(sbox[0] + sbox[2])
        sy = 0.5 * float(sbox[1] + sbox[3])
        sw = max(20.0, float(sbox[2] - sbox[0]))
        nearby_traffic = 0.0
        for frame_boxes in sample_person_frames:
            for fb in frame_boxes:
                if box_iou_and_containment(sbox, fb)[0] >= 0.25:
                    continue
                fx = 0.5 * float(fb[0] + fb[2])
                fy = 0.5 * float(fb[1] + fb[3])
                dist = math.hypot(fx - sx, fy - sy)
                if 1.5 * sw <= dist <= 3.0 * sw:
                    nearby_traffic += 1.0
                elif 1.0 * sw <= dist <= 3.8 * sw:
                    nearby_traffic += 0.35

        stability = max(0.0, 1.0 - 2.0 * pos_std_norm)
        traffic_bonus = min(1.0, nearby_traffic / max(2.0, 0.5 * n_samples))
        score = persistence * 1.2 + stability * 0.8 + traffic_bonus * 1.0 + 0.2 * conf
        if score > best_score:
            best_score = score
            best_box = sbox
    return best_box


def _propose_market_zones(
    *,
    frame_w: int,
    frame_h: int,
    bg_xyxy: np.ndarray,
    bg_conf: np.ndarray,
    bg_cls: np.ndarray,
    sample_person_frames: Sequence[np.ndarray],
) -> tuple[list[dict[str, Any]], list[float] | None, int, str]:
    person_mask = bg_cls == PERSON_CLASS_ID
    bg_persons = [bg_xyxy[i] for i in np.where(person_mask)[0]]
    bg_person_confs = [float(bg_conf[i]) for i in np.where(person_mask)[0]]

    grid = np.zeros((_GRID_ROWS, _GRID_COLS), dtype=np.float32)
    all_detections: list[tuple[np.ndarray, int]] = []

    for f_idx, frame_boxes in enumerate(sample_person_frames):
        for box in frame_boxes:
            cx = (0.5 * float(box[0] + box[2])) / float(frame_w)
            cy = (0.5 * float(box[1] + box[3])) / float(frame_h)
            col = min(_GRID_COLS - 1, max(0, int(cx * _GRID_COLS)))
            row = min(_GRID_ROWS - 1, max(0, int(cy * _GRID_ROWS)))
            grid[row, col] += 1.0
            all_detections.append((np.asarray(box, dtype=np.float32), f_idx))

    bg_weight = max(2.0, 0.5 * float(len(sample_person_frames)))
    for box in bg_persons:
        cx = (0.5 * float(box[0] + box[2])) / float(frame_w)
        cy = (0.5 * float(box[1] + box[3])) / float(frame_h)
        col = min(_GRID_COLS - 1, max(0, int(cx * _GRID_COLS)))
        row = min(_GRID_ROWS - 1, max(0, int(cy * _GRID_ROWS)))
        grid[row, col] += bg_weight

    staff_cands = _find_static_staff_candidates(
        bg_persons, bg_person_confs, sample_person_frames, min_persistence=0.50
    )
    cashier_box = _select_best_market_cashier(staff_cands, sample_person_frames)

    if cashier_box is None and float(grid.max()) > 0.0:
        peak_flat = int(np.argmax(grid))
        peak_r, peak_c = divmod(peak_flat, _GRID_COLS)
        cluster_boxes: list[np.ndarray] = []
        cluster_frames: set[int] = set()
        for box, f_idx in all_detections:
            cx = (0.5 * float(box[0] + box[2])) / float(frame_w)
            cy = (0.5 * float(box[1] + box[3])) / float(frame_h)
            col = min(_GRID_COLS - 1, max(0, int(cx * _GRID_COLS)))
            row = min(_GRID_ROWS - 1, max(0, int(cy * _GRID_ROWS)))
            if abs(row - peak_r) <= 1 and abs(col - peak_c) <= 1:
                cluster_boxes.append(box)
                cluster_frames.add(f_idx)
        n_samples = max(1, len(sample_person_frames))
        if cluster_boxes and (len(cluster_frames) / float(n_samples)) >= 0.45:
            arr = np.vstack(cluster_boxes)
            cashier_box = np.median(arr, axis=0).astype(np.float32)

    if cashier_box is None:
        fallback = [dict(z) for z in DEFAULT_ZONES]
        return (
            fallback,
            None,
            0,
            "Sabit kasa/personel kumelenmesi bulunamadi; varsayilan market bolgelerine geri donuldu.",
        )

    excl_poly = _box_to_norm_polygon(cashier_box, frame_w, frame_h, pad_frac=0.16)
    if excl_poly is None:
        fallback = [dict(z) for z in DEFAULT_ZONES]
        return fallback, None, 0, "Gecerli kasa bolgesi uretilemedi; varsayilan bolgelere donuldu."

    # Extend bottom edge slightly downward so standing cashier footpoints remain cleanly excluded.
    ext_y2 = round(_clamp(excl_poly[2][1] + 0.12, excl_poly[0][1] + 0.08, 0.98), 4)
    excl_poly[2][1] = ext_y2
    excl_poly[3][1] = ext_y2

    nx1 = excl_poly[0][0]
    ny1 = excl_poly[0][1]
    nx2 = excl_poly[2][0]
    ny2 = excl_poly[2][1]
    cx_norm = 0.5 * (nx1 + nx2)
    cy_norm = 0.5 * (ny1 + ny2)

    if cx_norm < 0.45:
        ax = _clamp(nx2 + 0.05, 0.05, 0.95)
        ay = _clamp(cy_norm, 0.05, 0.95)
        floor_x1, floor_x2 = _clamp(nx2 + 0.02, 0.15, 0.65), 0.96
    elif cx_norm > 0.55:
        ax = _clamp(nx1 - 0.05, 0.05, 0.95)
        ay = _clamp(cy_norm, 0.05, 0.95)
        floor_x1, floor_x2 = 0.04, _clamp(nx1 - 0.02, 0.35, 0.85)
    elif cy_norm < 0.50:
        ax = _clamp(cx_norm, 0.05, 0.95)
        ay = _clamp(ny2 + 0.05, 0.05, 0.95)
        floor_x1, floor_x2 = 0.04, 0.96
    else:
        ax = _clamp(cx_norm, 0.05, 0.95)
        ay = _clamp(ny1 - 0.05, 0.05, 0.95)
        floor_x1, floor_x2 = 0.04, 0.96

    checkout_anchor = [round(ax, 4), round(ay, 4)]
    floor_poly = [
        [round(floor_x1, 4), 0.14],
        [round(floor_x2, 4), 0.14],
        [round(floor_x2, 4), 0.94],
        [round(floor_x1, 4), 0.94],
    ]

    zones = [
        {
            "id": "auto_market_floor",
            "name": "Musteri / Reyon Alani",
            "category": "Reyon & Kuyruk",
            "zone_type": "market",
            "color_hex": "#10b981",
            "capacity_alert": 4,
            "polygon": floor_poly,
        },
        {
            "id": "auto_checkout_staff",
            "name": "Kasa / Personel Alani",
            "category": "Kasa Personeli",
            "zone_type": "exclusion",
            "color_hex": "#8b5cf6",
            "capacity_alert": 0,
            "polygon": excl_poly,
        },
    ]
    summary = (
        f"Otomatik market kesfi: kasa noktasi ({checkout_anchor[0]:.2f}, {checkout_anchor[1]:.2f}), "
        "kasa personel dislama alani ve musteri reyon bolgesi onerildi."
    )
    return zones, checkout_anchor, 1, summary


def propose_zones_from_detections(
    *,
    mode: str,
    frame_w: int,
    frame_h: int,
    bg_xyxy: np.ndarray,
    bg_conf: np.ndarray,
    bg_cls: np.ndarray,
    sample_person_frames: Sequence[np.ndarray],
    sampled_frames: int = 0,
) -> dict[str, Any]:
    """Deterministic pure-NumPy zone & anchor proposal from RF-DETR background/sample detections."""
    norm_mode = "cafe" if str(mode).strip().lower() == "cafe" else "market"
    xyxy = np.asarray(bg_xyxy, dtype=np.float32).reshape((-1, 4)) if len(bg_xyxy) > 0 else np.zeros((0, 4), dtype=np.float32)
    conf = np.asarray(bg_conf, dtype=np.float32).reshape((-1,)) if len(bg_conf) > 0 else np.zeros((0,), dtype=np.float32)
    cls_arr = np.asarray(bg_cls, dtype=np.int32).reshape((-1,)) if len(bg_cls) > 0 else np.zeros((0,), dtype=np.int32)

    if norm_mode == "cafe":
        raw_zones, tables_found, chairs_found, static_staff_found, summary = _propose_cafe_zones(
            frame_w=frame_w,
            frame_h=frame_h,
            bg_xyxy=xyxy,
            bg_conf=conf,
            bg_cls=cls_arr,
            sample_person_frames=sample_person_frames,
        )
        checkout_anchor: list[float] | None = None
    else:
        raw_zones, checkout_anchor, static_staff_found, summary = _propose_market_zones(
            frame_w=frame_w,
            frame_h=frame_h,
            bg_xyxy=xyxy,
            bg_conf=conf,
            bg_cls=cls_arr,
            sample_person_frames=sample_person_frames,
        )
        tables_found = 0
        chairs_found = int(np.sum(cls_arr == _CHAIR_CLASS_ID))

    validated_zones: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for z in raw_zones:
        try:
            valid = _validate_zone_dict(z)
        except ValueError:
            continue
        if valid["id"] not in seen_ids:
            seen_ids.add(valid["id"])
            validated_zones.append(valid)

    if not any(z["zone_type"] != "exclusion" for z in validated_zones):
        defaults = DEFAULT_CAFE_ZONES if norm_mode == "cafe" else DEFAULT_ZONES
        validated_zones = [_validate_zone_dict(z) for z in defaults]
        summary = "Gecerli otomatik bolge uretilemedi; varsayilan bolgelere geri donuldu."

    bg_persons = [xyxy[i] for i in np.where(cls_arr == PERSON_CLASS_ID)[0]]
    table_polys = [z["polygon"] for z in validated_zones if z["zone_type"] == "table"]
    door_line = _propose_door_line(
        sample_person_frames,
        frame_w,
        frame_h,
        bg_persons=bg_persons,
        table_polygons=table_polys,
    )

    return {
        "mode": norm_mode,
        "zones": validated_zones,
        "door_line": door_line,
        "checkout_anchor": checkout_anchor,
        "stats": {
            "sampled_frames": int(sampled_frames or len(sample_person_frames)),
            "tables_found": tables_found,
            "chairs_found": chairs_found,
            "static_staff_found": static_staff_found,
        },
        "summary": summary,
    }


def _sample_video_frames(video_path: Path | str, max_samples: int) -> list[np.ndarray]:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Video acilamadi: {video_path}")
    frames: list[np.ndarray] = []
    try:
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        target_count = max(1, int(max_samples))
        if total > 0:
            indices = sorted(
                {
                    round(float(x))
                    for x in np.linspace(0, max(0, total - 1), num=min(total, target_count))
                }
            )
            for idx in indices:
                cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
                ok, frame = cap.read()
                if ok and frame is not None and frame.size > 0:
                    frames.append(frame)
        else:
            while len(frames) < target_count:
                ok, frame = cap.read()
                if not ok or frame is None or frame.size == 0:
                    break
                frames.append(frame)
    finally:
        cap.release()

    if not frames:
        raise RuntimeError(f"Videodan kare okunamadi: {video_path}")

    h0, w0 = frames[0].shape[:2]
    target_w = min(w0, 960)
    target_h = round(h0 * (target_w / float(w0)))
    target_w -= target_w % 2
    target_h -= target_h % 2
    if (w0, h0) == (target_w, target_h):
        return frames
    return [
        cv2.resize(f, (target_w, target_h), interpolation=cv2.INTER_AREA)
        for f in frames
    ]


def discover_from_frames(
    frames: Sequence[np.ndarray],
    mode: str = "cafe",
    rfdetr_variant: str = "small",
    allow_default_fallback: bool = True,
) -> dict[str, Any]:
    """Discover zones from a sequence of BGR calibration frames.

    Resizes valid frames to max width 960 (even dims). Uses RF-DETR on
    enhanced median background + up to 8 evenly-spaced enhanced frames,
    votes persistent boxes, and proposes zones. Handles default-fallback
    logic when real discovery fails.
    """
    # Resize valid BGR frames to a uniform max width 960 (even dims)
    # so np.stack in build_median_background never crashes if browser capture changes resolution.
    resized: list[np.ndarray] = []
    ref_size: tuple[int, int] | None = None
    for f in frames:
        if f is None or f.size == 0:
            continue
        if ref_size is None:
            h, w = f.shape[:2]
            target_w = min(w, 960)
            target_w -= target_w % 2
            target_h = max(2, round(h * (target_w / float(w))))
            target_h -= target_h % 2
            ref_size = (target_w, target_h)
        resized.append(cv2.resize(f, ref_size, interpolation=cv2.INTER_AREA))

    if not resized:
        return {
            "calibrated": False,
            "mode": mode,
            "zones": [],
            "door_line": None,
            "checkout_anchor": None,
            "stats": {"sampled_frames": 0, "tables_found": 0, "chairs_found": 0, "static_staff_found": 0},
            "summary": "Kalibrasyon icin gecerli kare bulunamadi.",
        }

    # Build median background
    median_bg = build_median_background(resized)

    detector = RFDetrDetector(variant=rfdetr_variant)

    # Run on enhanced median background (threshold=0.25)
    bg_enhanced = _enhance_calibration_frame(median_bg)
    bg_xyxy, bg_conf, bg_cls = detector.detect(bg_enhanced, threshold=0.25)

    # Run single pass on up to 8 evenly spaced enhanced frames (for temporal voting + person motion)
    n_sample = min(8, len(resized))
    sample_indices = sorted({round(float(x)) for x in np.linspace(0, len(resized) - 1, num=n_sample)})
    table_frame_boxes: list[list[np.ndarray]] = []
    table_frame_confs: list[list[float]] = []
    couch_frame_boxes: list[list[np.ndarray]] = []
    couch_frame_confs: list[list[float]] = []
    chair_frame_boxes: list[list[np.ndarray]] = []
    chair_frame_confs: list[list[float]] = []
    sample_person_frames: list[np.ndarray] = []

    bg_t_mask = (bg_cls == _DINING_TABLE_CLASS_ID) & (bg_conf >= 0.34)
    bg_co_mask = bg_cls == _COUCH_CLASS_ID
    bg_c_mask = bg_cls == _CHAIR_CLASS_ID
    if len(resized) > 1:
        table_frame_boxes.append([bg_xyxy[i] for i in np.where(bg_t_mask)[0]])
        table_frame_confs.append([float(bg_conf[i]) for i in np.where(bg_t_mask)[0]])
        couch_frame_boxes.append([bg_xyxy[i] for i in np.where(bg_co_mask)[0]])
        couch_frame_confs.append([float(bg_conf[i]) for i in np.where(bg_co_mask)[0]])
        chair_frame_boxes.append([bg_xyxy[i] for i in np.where(bg_c_mask)[0]])
        chair_frame_confs.append([float(bg_conf[i]) for i in np.where(bg_c_mask)[0]])

    for si in sample_indices:
        f_enhanced = _enhance_calibration_frame(resized[si])
        xyxy, cf, cls_arr = detector.detect(f_enhanced, threshold=0.25)
        t_idx = np.where((cls_arr == _DINING_TABLE_CLASS_ID) & (cf >= 0.34))[0]
        co_idx = np.where(cls_arr == _COUCH_CLASS_ID)[0]
        c_idx = np.where(cls_arr == _CHAIR_CLASS_ID)[0]
        p_idx = np.where((cls_arr == PERSON_CLASS_ID) & (cf >= 0.30))[0]
        table_frame_boxes.append([xyxy[i] for i in t_idx])
        table_frame_confs.append([float(cf[i]) for i in t_idx])
        couch_frame_boxes.append([xyxy[i] for i in co_idx])
        couch_frame_confs.append([float(cf[i]) for i in co_idx])
        chair_frame_boxes.append([xyxy[i] for i in c_idx])
        chair_frame_confs.append([float(cf[i]) for i in c_idx])
        sample_person_frames.append(
            np.asarray(xyxy[p_idx], dtype=np.float32)
            if len(p_idx) > 0
            else np.zeros((0, 4), dtype=np.float32)
        )

    min_v = 2 if len(table_frame_boxes) >= 2 else 1
    min_v_table = max(3, len(table_frame_boxes) // 3) if len(table_frame_boxes) >= 6 else min_v
    voted_tables, voted_table_confs = _vote_persistent_boxes(
        table_frame_boxes, table_frame_confs, min_votes=min_v_table, iou_thresh=0.30
    )
    # Filter tiny split table shards (< 0.8% of frame area) that cause double-counted back tables
    min_table_area = 0.008 * float(resized[0].shape[0] * resized[0].shape[1])
    filtered_t: list[tuple[np.ndarray, float]] = [
        (b, c)
        for b, c in zip(voted_tables, voted_table_confs)
        if float(max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])) >= min_table_area
    ]
    voted_tables = [x[0] for x in filtered_t]
    voted_table_confs = [x[1] for x in filtered_t]
    voted_couches, voted_couch_confs = _vote_persistent_boxes(
        couch_frame_boxes, couch_frame_confs, min_votes=min_v, iou_thresh=0.30
    )
    voted_chairs, voted_chair_confs = _vote_persistent_boxes(
        chair_frame_boxes, chair_frame_confs, min_votes=min_v, iou_thresh=0.30
    )

    # Keep static median-BG persons + temporally voted tables/couches/chairs (eliminates single-frame noise)
    bg_p_idx = np.where(bg_cls == PERSON_CLASS_ID)[0]
    merged_boxes: list[np.ndarray] = [bg_xyxy[i] for i in bg_p_idx]
    merged_confs: list[float] = [float(bg_conf[i]) for i in bg_p_idx]
    merged_cls: list[int] = [PERSON_CLASS_ID] * len(bg_p_idx)
    for b, c in zip(voted_tables, voted_table_confs):
        merged_boxes.append(b)
        merged_confs.append(c)
        merged_cls.append(_DINING_TABLE_CLASS_ID)
    for b, c in zip(voted_couches, voted_couch_confs):
        merged_boxes.append(b)
        merged_confs.append(c)
        merged_cls.append(_COUCH_CLASS_ID)
    for b, c in zip(voted_chairs, voted_chair_confs):
        merged_boxes.append(b)
        merged_confs.append(c)
        merged_cls.append(_CHAIR_CLASS_ID)

    m_xyxy = np.vstack(merged_boxes).astype(np.float32) if merged_boxes else np.zeros((0, 4), dtype=np.float32)
    m_conf = np.asarray(merged_confs, dtype=np.float32) if merged_confs else np.zeros((0,), dtype=np.float32)
    m_cls = np.asarray(merged_cls, dtype=np.int32) if merged_cls else np.zeros((0,), dtype=np.int32)

    res = propose_zones_from_detections(
        mode=mode,
        frame_w=resized[0].shape[1],
        frame_h=resized[0].shape[0],
        bg_xyxy=m_xyxy,
        bg_conf=m_conf,
        bg_cls=m_cls,
        sample_person_frames=sample_person_frames,
        sampled_frames=len(resized),
    )

    # Single-shot SAM 2.1 Tiny table contour refinement (cafe mode only, 0 MB VRAM during live run)
    if mode.strip().lower() == "cafe" and res.get("zones"):
        try:
            from cv_engine.sam2_zones import refine_cafe_table_polygons_with_sam2

            refined_zones, sam2_stats = refine_cafe_table_polygons_with_sam2(
                median_bg, res["zones"]
            )
            res["zones"] = refined_zones
            res.setdefault("stats", {}).update(sam2_stats)
        except Exception:
            pass

    # Check real discovery
    real_discovery = False
    if mode.strip().lower() == "cafe":
        real_discovery = res.get("stats", {}).get("tables_found", 0) > 0
    else:
        real_discovery = res.get("checkout_anchor") is not None

    if not allow_default_fallback and not real_discovery:
        return {
            "calibrated": False,
            "mode": mode,
            "zones": [],
            "door_line": None,
            "checkout_anchor": None,
            "stats": res.get("stats", {"sampled_frames": 0, "tables_found": 0, "chairs_found": 0, "static_staff_found": 0}),
            "summary": "Canli akista yeterli masa/kasa gorunmedi; 5 sn daha akis toplayip tekrar deneyin veya elle cizin.",
        }

    return {**res, "calibrated": True}


def discover_camera_zones(
    video_path: Path | str,
    mode: str = "cafe",
    rfdetr_variant: str = "small",
    max_samples: int = 24,
) -> dict[str, Any]:
    """Discover table/exclusion/market zones, door line, and checkout anchor from a camera video.

    Reads frames via cv2.VideoCapture and delegates to discover_from_frames
    so existing behavior stays 100 % compatible.
    """
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return {
            "calibrated": False,
            "mode": mode,
            "zones": [],
            "door_line": None,
            "checkout_anchor": None,
            "stats": {"sampled_frames": 0, "tables_found": 0, "chairs_found": 0, "static_staff_found": 0},
            "summary": "Kalibrasyon icin gecerli kare bulunamadi.",
            "video_error": True,
        }

    frames: list[np.ndarray] = []
    try:
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        target_count = max(1, max_samples)
        if total > 0:
            indices = sorted(
                {round(float(x)) for x in np.linspace(0, max(0, total - 1), num=min(total, target_count))}
            )
            for idx in indices:
                cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
                ok, frame = cap.read()
                if ok and frame is not None and frame.size > 0:
                    frames.append(frame)
        else:
            while len(frames) < target_count:
                ok, frame = cap.read()
                if not ok or frame is None or frame.size == 0:
                    break
                frames.append(frame)
    finally:
        cap.release()

    if not frames:
        return {
            "calibrated": False,
            "mode": mode,
            "zones": [],
            "door_line": None,
            "checkout_anchor": None,
            "stats": {"sampled_frames": 0, "tables_found": 0, "chairs_found": 0, "static_staff_found": 0},
            "summary": "Kalibrasyon icin gecerli kare bulunamadi.",
        }

    return discover_from_frames(frames, mode=mode, rfdetr_variant=rfdetr_variant, allow_default_fallback=True)
