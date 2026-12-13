"""V3 Apache-2.0 CV pipeline core: RF-DETR + HeadTrack ByteTrack + Dynamic Queue + Clean HUD + KVKK Blur."""

from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import supervision as sv
from trackers import ByteTrackTracker

from cv_engine.cafe_mode import (
    CONFIRM_MIN_FRAMES,
    CafeModeTracker,
    format_timestamp_mmss,
    normalize_zone_type,
)
from cv_engine.depth_estimator import DepthEstimator, sample_box_depth, sample_polygon_depth
from cv_engine.detector import RFDetrDetector
from cv_engine.dynamic_queue import DynamicQueueTracker
from cv_engine.human_filter import (
    ANIMAL_CLASS_IDS,
    FURNITURE_BAG_CLASS_IDS,
    PERSON_CLASS_ID,
    box_iou_and_containment,
    get_best_device,
    get_default_rfdetr_variant,
    suppress_non_human_conflicts,
)
from cv_engine.line_counter import DoorLineCounter
from cv_engine.pose_estimator import PoseEstimator, PoseObservation, draw_pose_skeleton
from cv_engine.privacy import blur_person_heads
from cv_engine.reid_tracker import ReIDTrackStabilizer
from cv_engine.self_learning import SelfLearningEngine

PROJECT_ROOT = Path(__file__).resolve().parent.parent

_VALID_RFDETR_VARIANTS = frozenset({"nano", "small", "medium"})
_TABLE_EMPTY_BGR = (129, 185, 16)
_TABLE_OCCUPIED_BGR = (212, 182, 6)
_TABLE_SERVICE_BGR = (68, 68, 239)
_TABLE_CLEANING_BGR = (11, 158, 245)

DEFAULT_ZONES = [
    {
        "id": "zone_left",
        "name": "Sol Reyon / Vitrin Alani",
        "category": "Reyon A",
        "zone_type": "market",
        "color_hex": "#10b981",
        "capacity_alert": 4,
        "polygon": [[0.03, 0.18], [0.48, 0.18], [0.48, 0.90], [0.03, 0.90]],
    },
    {
        "id": "zone_right",
        "name": "Sag Reyon / Kasa Kuyrugu",
        "category": "Reyon B & Kasa",
        "zone_type": "market",
        "color_hex": "#3b82f6",
        "capacity_alert": 4,
        "polygon": [[0.52, 0.18], [0.97, 0.18], [0.97, 0.90], [0.52, 0.90]],
    },
]

DEFAULT_CAFE_ZONES = [
    {
        "id": "table_1",
        "name": "Masa 1 (Sol Salon)",
        "category": "Sicak Icecek & Tatli",
        "zone_type": "table",
        "color_hex": "#10b981",
        "capacity_alert": 6,
        "polygon": [[0.03, 0.15], [0.48, 0.15], [0.48, 0.92], [0.03, 0.92]],
    },
    {
        "id": "table_2",
        "name": "Masa 2 (Sag Salon)",
        "category": "Soguk Icecek",
        "zone_type": "table",
        "color_hex": "#06b6d4",
        "capacity_alert": 6,
        "polygon": [[0.52, 0.15], [0.97, 0.15], [0.97, 0.92], [0.52, 0.92]],
    },
]


from cv_engine.pos_fusion import (
    _recommended_staff_for_visitors,
    build_pos_fusion_and_hourly,
    load_pos_profile,
)
from cv_engine.utils import hex_to_bgr


def _resolve_rfdetr_variant(
    settings: dict[str, Any] | None, model_name: str | None
) -> str:
    if settings and isinstance(settings.get("rfdetr_variant"), str):
        cand = settings["rfdetr_variant"].strip().lower()
        if cand in _VALID_RFDETR_VARIANTS:
            return cand
    if isinstance(model_name, str):
        cand = model_name.strip().lower()
        if cand in _VALID_RFDETR_VARIANTS:
            return cand
    return get_default_rfdetr_variant()


def _resolve_conf_threshold(settings: dict[str, Any] | None, fallback: float) -> float:
    if settings is None or "conf_threshold" not in settings:
        return fallback
    raw = settings["conf_threshold"]
    if isinstance(raw, bool) or raw is None:
        return fallback
    try:
        val = float(raw)
    except (TypeError, ValueError):
        return fallback
    return val if math.isfinite(val) and 0.05 <= val <= 0.99 else fallback


def _resolve_hud_mode(settings: dict[str, Any] | None, fallback: str = "clean") -> str:
    if settings and isinstance(settings.get("hud_mode"), str):
        cand = settings["hud_mode"].strip().lower()
        if cand in ("clean", "debug"):
            return cand
    return fallback


def _resolve_tracking_anchor(settings: dict[str, Any] | None, fallback: str = "head") -> str:
    if settings and isinstance(settings.get("tracking_anchor"), str):
        cand = settings["tracking_anchor"].strip().lower()
        if cand in ("head", "body"):
            return cand
    return fallback


def _body_to_head_boxes(body_xyxy: np.ndarray) -> np.ndarray:
    """Derive tight head-shoulder anchor boxes from full-body detections to prevent crowd occlusion overlap."""
    if len(body_xyxy) == 0:
        return np.zeros((0, 4), dtype=np.float32)
    arr = np.asarray(body_xyxy, dtype=np.float32)
    bw = np.maximum(4.0, arr[:, 2] - arr[:, 0])
    bh = np.maximum(8.0, arr[:, 3] - arr[:, 1])
    cx = 0.5 * (arr[:, 0] + arr[:, 2])
    hw = np.maximum(6.0, np.minimum(bw * 0.50, bh * 0.28))
    hh = np.maximum(8.0, bh * 0.24)
    out = np.empty((len(arr), 4), dtype=np.float32)
    out[:, 0] = cx - 0.5 * hw
    out[:, 1] = arr[:, 1]
    out[:, 2] = cx + 0.5 * hw
    out[:, 3] = arr[:, 1] + hh
    return out


def _body_to_track_boxes(body_xyxy: np.ndarray) -> np.ndarray:
    """Derive head-shoulder/upper-body boxes for stable ByteTrack IoU without leg occlusion."""
    if len(body_xyxy) == 0:
        return np.zeros((0, 4), dtype=np.float32)
    arr = np.asarray(body_xyxy, dtype=np.float32)
    bw = np.maximum(8.0, arr[:, 2] - arr[:, 0])
    bh = np.maximum(12.0, arr[:, 3] - arr[:, 1])
    cx = 0.5 * (arr[:, 0] + arr[:, 2])
    tw = np.maximum(24.0, bw * 0.68)
    th = np.maximum(28.0, bh * 0.48)
    out = np.empty((len(arr), 4), dtype=np.float32)
    out[:, 0] = cx - 0.5 * tw
    out[:, 1] = arr[:, 1]
    out[:, 2] = cx + 0.5 * tw
    out[:, 3] = arr[:, 1] + th
    return out


def _match_tracked_heads_to_bodies(
    tracked_heads: np.ndarray,
    det_heads: np.ndarray,
    det_bodies: np.ndarray,
    frame_shape: tuple[int, int] | None = None,
    width_ratio: float = 0.45,
    height_ratio: float = 0.24,
) -> np.ndarray:
    """Greedy 1-to-1 IoU + center-distance match from Kalman-tracked heads/upper-bodies back to full-body boxes."""
    n_t = len(tracked_heads)
    if n_t == 0:
        return np.zeros((0, 4), dtype=np.float32)

    n_d = min(len(det_heads), len(det_bodies))
    pairs: list[tuple[int, float, float, int, int]] = []
    for i in range(n_t):
        th = tracked_heads[i]
        tcx = 0.5 * float(th[0] + th[2])
        tcy = 0.5 * float(th[1] + th[3])
        thh = max(8.0, float(th[3] - th[1]))
        for j in range(n_d):
            dh = det_heads[j]
            iou, _ = box_iou_and_containment(th, dh)
            dcx = 0.5 * float(dh[0] + dh[2])
            dcy = 0.5 * float(dh[1] + dh[3])
            dhh = max(8.0, float(dh[3] - dh[1]))
            d_norm = math.hypot(tcx - dcx, tcy - dcy) / max(8.0, 0.5 * (thh + dhh))
            if iou > 0.05:
                pairs.append((1, iou, -d_norm, i, j))
            elif d_norm <= 1.25:
                pairs.append((0, -d_norm, 0.0, i, j))

    pairs.sort(key=lambda item: (item[0], item[1], item[2]), reverse=True)
    matched_idx: dict[int, int] = {}
    used_d: set[int] = set()
    for _tier, _s1, _s2, i, j in pairs:
        if i in matched_idx or j in used_d:
            continue
        matched_idx[i] = j
        used_d.add(j)

    out = np.empty((n_t, 4), dtype=np.float32)
    for i in range(n_t):
        if i in matched_idx:
            out[i] = det_bodies[matched_idx[i]]
            continue
        th = tracked_heads[i]
        hw = max(6.0, float(th[2] - th[0]))
        hh = max(8.0, float(th[3] - th[1]))
        cx = 0.5 * float(th[0] + th[2])
        bw = hw / max(0.1, width_ratio)
        bh = hh / max(0.1, height_ratio)
        bx1, by1 = cx - 0.5 * bw, float(th[1])
        bx2, by2 = cx + 0.5 * bw, float(th[1]) + bh
        if frame_shape is not None:
            fh, fw = float(frame_shape[0]), float(frame_shape[1])
            bx1 = max(0.0, min(fw - 1.0, bx1))
            by1 = max(0.0, min(fh - 1.0, by1))
            bx2 = max(bx1 + 2.0, min(fw, bx2))
            by2 = max(by1 + 2.0, min(fh, by2))
        out[i] = (bx1, by1, bx2, by2)
    return out


def _table_visual_style(
    status: str, needs_service: bool, name: str, timer: str
) -> tuple[tuple[int, int, int], str]:
    if status == "needs_cleaning":
        return _TABLE_CLEANING_BGR, f"{name} [TEMIZLENMELI]"
    if status == "occupied" and needs_service:
        return _TABLE_SERVICE_BGR, f"{name} | {timer} [SERVIS!]"
    if status == "occupied":
        return _TABLE_OCCUPIED_BGR, f"{name} | {timer} [DOLU]"
    return _TABLE_EMPTY_BGR, f"{name} [BOS]"


def _format_overlay_status(status: str, needs_service: bool, timer: str) -> str:
    if status == "needs_cleaning":
        return "TEMIZLE"
    if status == "occupied" and needs_service:
        return f"{timer} SERVIS!"
    if status == "occupied":
        return f"{timer} DOLU"
    return "BOS"


def _short_table_label(zone_cfg: dict[str, Any], index: int) -> str:
    name = str(zone_cfg.get("name") or f"M{index + 1}").strip()
    if len(name) <= 9:
        return name
    parts = name.split()
    if len(parts) >= 2 and parts[0].lower().startswith("masa"):
        return f"M{parts[1]}"[:9]
    return f"M{index + 1}"


def write_heatmap_png(bg: np.ndarray, heat_accum: np.ndarray, out_path: Path) -> None:
    """Render and persist high-contrast footpoint heatmap overlay PNG."""
    blurred = cv2.GaussianBlur(heat_accum, (41, 41), 0)
    if blurred.max() > 0:
        norm = np.uint8(255 * (blurred / blurred.max()))
        colored = cv2.applyColorMap(norm, cv2.COLORMAP_JET)
        mask = (norm > 18).astype(np.float32)[..., None] * 0.62
        overlay = np.uint8(bg * (1.0 - mask) + colored * mask)
    else:
        overlay = bg
    cv2.imwrite(str(out_path), overlay)


# POS fusion functions (load_pos_profile, build_pos_fusion_and_hourly) are imported from cv_engine.pos_fusion.


def create_human_tracker(eff_fps: float) -> ByteTrackTracker:
    """Instantiate Apache-2.0 ByteTrackTracker with FPS-scaled occlusion buffer."""
    fps = max(1.0, eff_fps)
    return ByteTrackTracker(
        lost_track_buffer=max(45, round(20.0 * fps)),
        frame_rate=fps,
        track_activation_threshold=0.30,
        minimum_consecutive_frames=1,
        minimum_iou_threshold=0.06,
        high_conf_det_threshold=0.50,
    )


def _blank_cafe_summary() -> dict[str, Any]:
    return {
        "enabled": True,
        "customer_count": 0,
        "excluded_count": 0,
        "tables_total": 0,
        "tables_occupied": 0,
        "tables_empty": 0,
        "tables_needs_cleaning": 0,
        "tables_needs_service": 0,
        "total_turnovers": 0,
        "table_occupancy_pct": 0.0,
        "turnovers_per_hour": 0.0,
        "seat_hours_used": 0.0,
        "revpash_try": None,
        "next_free_table": None,
        "tables": [],
        "customer_sessions": [],
        "queue_analytics": {
            "total_visitors": 0,
            "total_engaged": 0,
            "total_transit": 0,
            "overall_engagement_rate_pct": 0.0,
            "avg_wait_sec": 0.0,
            "max_wait_sec": 0.0,
            "total_abandoned": 0,
            "overall_abandonment_rate_pct": 0.0,
            "zones": [],
        },
    }


def _blank_dynamic_queue_summary() -> dict[str, Any]:
    return {
        "enabled": True,
        "mode": "auto_dbscan",
        "peak_queue_length": 0,
        "avg_queue_length": 0.0,
        "current_queue_length": 0,
        "avg_wait_sec": 0.0,
        "max_wait_sec": 0.0,
        "abandoned_count": 0,
        "checkout_anchor": None,
        "queue_distance_norm": 0.9,
        "alerts_triggered": 0,
        "recommended_open_checkouts": 1,
        "bottleneck_alert": False,
        "bottleneck_message": "Kasa akisi dengeli (1 kasa yeterli).",
        "active_chains_norm": [],
    }


@dataclass(slots=True)
class PipelineConfig:
    """Configuration DTO for a single offline or live V3 CV processing session."""

    camera_id: str
    camera_name: str
    zones_cfg: list[dict[str, Any]]
    mode: str = "market"
    door_line: dict[str, Any] | None = None
    eff_fps: float = 12.0
    model_name: str | None = None
    conf_threshold: float = 0.35
    kvkk_blur: bool = True
    draw_sv_heatmap: bool = False
    draw_hud_overlay: bool = True
    settings: dict[str, Any] | None = None


@dataclass(slots=True)
class FrameStepResult:
    """Per-frame CV output returned to offline video writer or live MJPEG publisher."""

    annotated_frame: np.ndarray
    current_people: int
    zone_counts: dict[str, int]
    filtered_non_humans_step: int
    door_entries: int
    door_exits: int
    excluded_now: int
    tables_needs_cleaning: int = 0
    tables_needs_service: int = 0
    queue_abandoned: int = 0
    dynamic_queue_count: int = 0
    footpoints_norm: list[list[float]] | None = None
    head_boxes_norm: list[list[float]] | None = None
    table_statuses: dict[str, str] | None = None
    seated_count: int = 0
    standing_count: int = 0


class FramePipelineSession:
    """Single shared V3 CV processor (RF-DETR + HeadTrack ByteTrack + Dynamic Queue)."""

    def __init__(self, config: PipelineConfig) -> None:
        self.cfg = config
        self.device = get_best_device()
        self.settings: dict[str, Any] = dict(config.settings) if config.settings else {}
        self.rfdetr_variant = _resolve_rfdetr_variant(self.settings, config.model_name)
        self.conf_threshold = _resolve_conf_threshold(self.settings, config.conf_threshold)
        self.hud_mode = _resolve_hud_mode(self.settings, "clean")
        self.tracking_anchor = _resolve_tracking_anchor(self.settings, "head")
        self.sec_per_step = 1.0 / max(0.5, config.eff_fps)

        self.detector = RFDetrDetector(variant=self.rfdetr_variant, device=self.device)
        self.pose_enabled = bool(self.settings.get("pose_enabled", True))
        self.sahi_enabled = bool(self.settings.get("sahi_enabled", True))
        self.depth_enabled = bool(self.settings.get("depth_enabled", True))
        self._pose_estimator: PoseEstimator | None = None
        if self.pose_enabled:
            try:
                self._pose_estimator = PoseEstimator(device=self.device)
            except Exception:
                self._pose_estimator = None
        self._depth_estimator: DepthEstimator | None = None
        if self.depth_enabled:
            try:
                self._depth_estimator = DepthEstimator(device=self.device)
            except Exception:
                self._depth_estimator = None
        self._pose_cache: dict[int, PoseObservation] = {}
        self._depth_cache: dict[int, float] = {}
        self._table_depths: dict[str, float] = {}
        self._last_depth_map: np.ndarray | None = None
        self._reid = ReIDTrackStabilizer(
            max_lost_frames=max(30, round(6.0 * max(1.0, config.eff_fps)))
        )
        # Lightweight Static Ghost / Mannequin / Reflection Suppressor (<0.4 ms CPU)
        self._ghost_history: dict[int, list[tuple[float, float]]] = defaultdict(list)
        self._suppressed_ghost_ids: set[int] = set()
        self.self_learner = SelfLearningEngine(
            camera_id=config.camera_id,
            memory=self.settings.get("_camera_memory") if isinstance(self.settings.get("_camera_memory"), dict) else None,
        )
        self.tracker = create_human_tracker(config.eff_fps)
        self._heatmap_annotator = (
            sv.HeatMapAnnotator(
                position=sv.Position.BOTTOM_CENTER, opacity=0.45, radius=28, kernel_size=25
            )
            if config.draw_sv_heatmap
            else None
        )

        self._competitor_list = sorted(ANIMAL_CLASS_IDS | FURNITURE_BAG_CLASS_IDS)

        self.zones_cfg: list[dict[str, Any]] = [dict(z) for z in config.zones_cfg]
        self.door_line_cfg: dict[str, Any] | None = (
            dict(config.door_line) if config.door_line else None
        )
        self.polygon_zones: list[tuple[dict[str, Any], sv.PolygonZone, np.ndarray]] = []
        self.raw_polys: list[tuple[str, np.ndarray]] = []
        self.zone_tracker: CafeModeTracker | None = None
        self.door_counter: DoorLineCounter | None = None
        self.dynamic_queue: DynamicQueueTracker | None = None

        self.target_w = 960
        self.target_h = 540
        self._initialized_dims = False
        self.heatmap_bg: np.ndarray | None = None
        self.heat_accum: np.ndarray | None = None
        self._init_counters()

    def _init_counters(self) -> None:
        self.track_frame_counts: dict[int, int] = defaultdict(int)
        self.zone_track_frames: dict[str, dict[int, int]] = {
            z["id"]: defaultdict(int) for z in self.zones_cfg
        }
        self.zone_peak_occ: dict[str, int] = {z["id"]: 0 for z in self.zones_cfg}
        self.zone_occ_sum: dict[str, int] = {z["id"]: 0 for z in self.zones_cfg}
        self.real_hourly_tracks: dict[str, set[int]] = defaultdict(set)
        self.timeline: list[dict[str, Any]] = []
        self.alerts: list[dict[str, Any]] = []
        self._alert_triggered_zones: set[str] = set()
        self.peak_occupancy = 0
        self.filtered_non_humans = 0
        self.processed_frames = 0

    def _ensure_initialized(self, width: int, height: int) -> None:
        if self._initialized_dims:
            return
        self.target_w = min(width, 960)
        scale = self.target_w / float(width)
        self.target_h = round(height * scale)
        self.target_w -= self.target_w % 2
        self.target_h -= self.target_h % 2
        self.heat_accum = np.zeros((self.target_h, self.target_w), dtype=np.float32)
        self._rebuild_polygons()
        self.zone_tracker = CafeModeTracker(
            zones_cfg=self.zones_cfg,
            zone_polygons=self.raw_polys,
            sec_per_step=self.sec_per_step,
            confirm_min_frames=CONFIRM_MIN_FRAMES,
            settings=self.settings,
            frame_size=(self.target_w, self.target_h),
        )
        self.door_counter = DoorLineCounter(
            door_line_cfg=self.door_line_cfg,
            frame_w=self.target_w,
            frame_h=self.target_h,
        )
        self.dynamic_queue = DynamicQueueTracker(
            frame_w=self.target_w,
            frame_h=self.target_h,
            sec_per_step=self.sec_per_step,
            settings=self.settings,
        )
        self._initialized_dims = True

    def _rebuild_polygons(self) -> None:
        self.polygon_zones = []
        self.raw_polys = []
        for z in self.zones_cfg:
            pts = np.array(
                [
                    [int(p[0] * self.target_w), int(p[1] * self.target_h)]
                    for p in z["polygon"]
                ],
                dtype=np.int32,
            )
            pzone = sv.PolygonZone(
                polygon=pts, triggering_anchors=[sv.Position.BOTTOM_CENTER]
            )
            self.polygon_zones.append((z, pzone, pts))
            self.raw_polys.append((z["id"], pts))

    def reload_zones(
        self,
        zones_cfg: list[dict[str, Any]],
        door_line: dict[str, Any] | None = None,
    ) -> None:
        """Hot-reload polygon zones and door line mid-stream without restarting."""
        self.zones_cfg = [dict(z) for z in zones_cfg]
        self.door_line_cfg = dict(door_line) if door_line else None
        for z in self.zones_cfg:
            zid = z["id"]
            self.zone_track_frames.setdefault(zid, defaultdict(int))
            self.zone_peak_occ.setdefault(zid, 0)
            self.zone_occ_sum.setdefault(zid, 0)
        if self._initialized_dims:
            self._rebuild_polygons()
            self._table_depths.clear()
            if self.zone_tracker is not None:
                self.zone_tracker.update_zones(self.zones_cfg, self.raw_polys)
            if self.door_counter is not None:
                self.door_counter.configure(self.door_line_cfg)

    def reload_settings(self, settings: dict[str, Any]) -> None:
        """Hot-reload detector variant, confidence threshold, HUD, anchor, and analytics settings."""
        self.settings.update(settings)
        self.conf_threshold = _resolve_conf_threshold(settings, self.conf_threshold)
        self.hud_mode = _resolve_hud_mode(settings, self.hud_mode)
        new_anchor = _resolve_tracking_anchor(settings, self.tracking_anchor)
        if new_anchor != self.tracking_anchor:
            self.tracking_anchor = new_anchor
            self.tracker = create_human_tracker(self.cfg.eff_fps)
        raw_variant = settings.get("rfdetr_variant")
        if isinstance(raw_variant, str):
            norm_variant = raw_variant.strip().lower()
            if norm_variant in _VALID_RFDETR_VARIANTS and norm_variant != self.rfdetr_variant:
                self.detector = RFDetrDetector(variant=norm_variant, device=self.device)
                self.rfdetr_variant = norm_variant
        if self.zone_tracker is not None:
            self.zone_tracker.update_settings(settings)
        if self.dynamic_queue is not None:
            self.dynamic_queue.update_settings(settings)

    def mark_table_cleaned(self, table_id: str) -> bool:
        """Mark a table as cleaned in the live zone tracker."""
        if self.zone_tracker is None:
            return False
        return self.zone_tracker.mark_table_cleaned(table_id)

    def reset_for_loop(self) -> None:
        """Reset tracker, door line, zone analytics, dynamic queue, and counters when video wraps."""
        self.tracker = create_human_tracker(self.cfg.eff_fps)
        self._reid.reset()
        self._ghost_history.clear()
        self._suppressed_ghost_ids.clear()
        self._pose_cache.clear()
        self._depth_cache.clear()
        self._table_depths.clear()
        self._last_depth_map = None
        self.heatmap_bg = None
        if self._initialized_dims:
            self.heat_accum = np.zeros((self.target_h, self.target_w), dtype=np.float32)
            self.zone_tracker = CafeModeTracker(
                zones_cfg=self.zones_cfg,
                zone_polygons=self.raw_polys,
                sec_per_step=self.sec_per_step,
                confirm_min_frames=CONFIRM_MIN_FRAMES,
                settings=self.settings,
                frame_size=(self.target_w, self.target_h),
            )
            if self.door_counter is not None:
                self.door_counter.reset()
            if self.dynamic_queue is not None:
                self.dynamic_queue.reset()
        self._init_counters()

    def process_frame(
        self,
        frame_bgr: np.ndarray,
        frame_idx: int,
        *,
        hud_title: str | None = None,
        track_real_hour: bool = False,
        timeline_label: str | None = None,
        record_timeline: bool = True,
        instant_mode: bool = False,
    ) -> FrameStepResult:
        """Execute RF-DETR (+ Regional SAHI) -> Pose -> HeadTrack ByteTrack -> zones/queue -> Clean HUD."""
        h0, w0 = frame_bgr.shape[:2]
        self._ensure_initialized(w0, h0)
        assert (
            self.zone_tracker is not None
            and self.door_counter is not None
            and self.dynamic_queue is not None
        )

        frame = (
            cv2.resize(frame_bgr, (self.target_w, self.target_h), interpolation=cv2.INTER_AREA)
            if (w0, h0) != (self.target_w, self.target_h)
            else frame_bgr
        )

        tracked_xyxy, tracked_head_xyxy, raw_track_ids, rejected_step = self._detect_and_track(
            frame, instant_mode=instant_mode
        )
        self.filtered_non_humans += rejected_step

        # Run Depth Anything V2 Small on instant frames, frame 0, or every 4th video/live frame.
        depth_map: np.ndarray | None = self._last_depth_map
        if self._depth_estimator is not None and (
            instant_mode or frame_idx == 0 or depth_map is None or (frame_idx % 4 == 0)
        ):
            try:
                depth_map = self._depth_estimator.estimate(frame)
                self._last_depth_map = depth_map
            except Exception:
                depth_map = self._last_depth_map

        # Precompute static 3D depth for every table polygon once per layout.
        if depth_map is not None and not self._table_depths and self.raw_polys:
            for zid, poly_pts in self.raw_polys:
                self._table_depths[zid] = sample_polygon_depth(depth_map, poly_pts)

        # Sample per-box 3D depth before ReID stabilization so occlusion matching is depth-gated.
        box_depths: list[float] | None = None
        if depth_map is not None and len(tracked_xyxy) > 0:
            box_depths = [sample_box_depth(depth_map, b) for b in tracked_xyxy]

        # Stabilize track IDs: reconciles Frame-0 provisional IDs (900001+) & recovers occluded IDs.
        if instant_mode or len(tracked_xyxy) == 0:
            track_ids = raw_track_ids
        else:
            is_prov = bool(len(raw_track_ids) > 0 and int(raw_track_ids[0]) >= 900000)
            track_ids = self._reid.stabilize(
                frame,
                frame_idx,
                tracked_xyxy,
                raw_track_ids,
                depths=box_depths,
                is_provisional=is_prov,
            )

        depths_by_tid: dict[int, float] = {}
        if len(track_ids) > 0:
            for idx_t, raw_tid in enumerate(track_ids):
                tid_i = int(raw_tid)
                if box_depths is not None:
                    self._depth_cache[tid_i] = box_depths[idx_t]
                    depths_by_tid[tid_i] = box_depths[idx_t]
                elif tid_i in self._depth_cache:
                    depths_by_tid[tid_i] = self._depth_cache[tid_i]

        # Run RTMPose-m (or KeypointRCNN fallback) on instant frames, frame 0, or every 2nd frame.
        poses_by_tid: dict[int, PoseObservation] = {}
        if self._pose_estimator is not None and len(tracked_xyxy) > 0:
            pose_stride = 1 if len(tracked_xyxy) <= 5 else 2
            if instant_mode or frame_idx == 0 or (frame_idx % pose_stride == 0):
                try:
                    obs_list = self._pose_estimator.estimate_for_boxes(frame, tracked_xyxy)
                    for raw_tid, obs in zip(track_ids, obs_list):
                        tid_i = int(raw_tid)
                        if obs is not None:
                            self._pose_cache[tid_i] = obs
                except Exception:
                    pass
            for raw_tid in track_ids:
                tid_i = int(raw_tid)
                cached_pose = self._pose_cache.get(tid_i)
                if cached_pose is not None:
                    poses_by_tid[tid_i] = cached_pose

        t_sec = round(frame_idx * self.sec_per_step, 1)
        zone_info = self.zone_tracker.update(
            frame_idx,
            tracked_xyxy,
            track_ids,
            poses_by_tid=poses_by_tid,
            depths_by_tid=depths_by_tid,
            table_depths=self._table_depths,
            instant_mode=instant_mode or (frame_idx == 0),
        )
        excluded_ids: set[int] = zone_info["excluded_ids"]

        door_info = self.door_counter.update(tracked_xyxy, track_ids, excluded_ids, t_sec)

        cust_mask = np.array([int(t) not in excluded_ids for t in track_ids], dtype=bool)
        # Static Ghost / Mannequin / Reflection Suppressor: filter completely frozen non-table/non-queue tracks
        if not instant_mode and len(track_ids) > 0:
            table_assigned_tids: set[int] = set()
            for tids_list in (zone_info.get("table_customer_ids") or {}).values():
                table_assigned_tids.update(int(x) for x in tids_list)
            for idx_g, (box_g, raw_tid_g) in enumerate(zip(tracked_xyxy, track_ids)):
                tid_g = int(raw_tid_g)
                if not cust_mask[idx_g] or tid_g in table_assigned_tids:
                    self._ghost_history.pop(tid_g, None)
                    self._suppressed_ghost_ids.discard(tid_g)
                    continue
                hist = self._ghost_history[tid_g]
                hist.append((0.5 * float(box_g[0] + box_g[2]), 0.5 * float(box_g[1] + box_g[3])))
                if len(hist) > 60:
                    del hist[:-60]
                if len(hist) >= 45:
                    pts_arr = np.asarray(hist[-45:], dtype=np.float32)
                    motion_std = float(np.hypot(pts_arr[:, 0].std(), pts_arr[:, 1].std()))
                    if motion_std < 1.4:
                        self._suppressed_ghost_ids.add(tid_g)
                        # Level 1 Self-Learning: persist static reflection/mannequin location
                        self.self_learner.record_static_fp(
                            float(pts_arr[-1, 0]) / max(1.0, float(self.target_w)),
                            float(pts_arr[-1, 1]) / max(1.0, float(self.target_h)),
                        )
                    elif motion_std > 3.5:
                        self._suppressed_ghost_ids.discard(tid_g)
                # Suppress persistently learned static false positives immediately
                cx_n = (0.5 * float(box_g[0] + box_g[2])) / max(1.0, float(self.target_w))
                cy_n = (0.5 * float(box_g[1] + box_g[3])) / max(1.0, float(self.target_h))
                if tid_g in self._suppressed_ghost_ids or self.self_learner.is_known_static_fp(cx_n, cy_n):
                    cust_mask[idx_g] = False
        # Level 3 Self-Learning: automatic roaming waiter/staff behavior detection
        if not instant_mode and self.cfg.mode == "cafe" and len(track_ids) > 0:
            table_polys_only = [
                (z["id"], pts)
                for z, _pz, pts in self.polygon_zones
                if normalize_zone_type(z.get("zone_type")) == "table"
            ]
            auto_staff = self.self_learner.update_staff_behavior(
                track_ids, tracked_xyxy, poses_by_tid, table_polys_only
            )
            if auto_staff:
                for idx_s, raw_tid_s in enumerate(track_ids):
                    if int(raw_tid_s) in auto_staff:
                        cust_mask[idx_s] = False
        # Level 2 Self-Learning: KVKK head-blurred hard-example active learning collector
        if not instant_mode and len(tracked_xyxy) > 0:
            self.self_learner.maybe_collect_hard_example(
                frame, frame_idx, tracked_xyxy, None, poses_by_tid, track_ids
            )
        cust_xyxy = tracked_xyxy[cust_mask] if len(tracked_xyxy) > 0 else tracked_xyxy
        cust_head_xyxy = (
            tracked_head_xyxy[cust_mask] if len(tracked_head_xyxy) > 0 else tracked_head_xyxy
        )
        cust_ids = track_ids[cust_mask] if len(track_ids) > 0 else track_ids

        # In cafe mode, never cluster seated table guests into a supermarket queue unless a checkout anchor is set.
        if self.cfg.mode == "cafe" and self.dynamic_queue.checkout_anchor is None:
            dq_info = {
                "enabled": False,
                "mode": "disabled",
                "active_queue_count": 0,
                "chains": [],
                "queued_ids": set(),
                "wait_sec_by_id": {},
                "avg_wait_sec": 0.0,
                "max_wait_sec": 0.0,
                "abandoned_count": 0,
                "alert_active": False,
                "checkout_anchor_px": None,
            }
        else:
            dq_info = self.dynamic_queue.update(
                frame_idx,
                cust_xyxy,
                cust_head_xyxy,
                cust_ids,
                poses_by_tid=poses_by_tid,
                depths_by_tid=depths_by_tid,
                instant_mode=instant_mode or (frame_idx == 0),
            )

        zone_counts = self._update_metrics_and_zones(
            frame,
            cust_xyxy,
            cust_ids,
            frame_idx,
            track_real_hour,
            table_customer_ids=zone_info.get("table_customer_ids"),
            all_xyxy=tracked_xyxy,
        )
        annotated = self._render_hud(
            frame,
            tracked_xyxy,
            tracked_head_xyxy,
            track_ids,
            cust_xyxy,
            zone_info,
            zone_counts,
            dq_info,
            hud_title,
            poses_by_tid=poses_by_tid,
        )

        seated_cnt = sum(
            1 for raw_tid in cust_ids
            if poses_by_tid.get(int(raw_tid)) is not None and poses_by_tid[int(raw_tid)].posture == "seated"
        )
        standing_cnt = sum(
            1 for raw_tid in cust_ids
            if poses_by_tid.get(int(raw_tid)) is not None and poses_by_tid[int(raw_tid)].posture == "standing"
        )

        curr_customers = len(cust_xyxy)
        if record_timeline:
            self.timeline.append(
                {
                    "sec": t_sec,
                    "label": timeline_label or f"{int(t_sec)}s",
                    "total_people": curr_customers,
                    "zones": zone_counts,
                }
            )
            if len(self.timeline) > 1000:
                del self.timeline[:-1000]
        self.processed_frames += 1

        fw_f = max(1.0, float(self.target_w))
        fh_f = max(1.0, float(self.target_h))
        fp_norm = [
            [
                round(max(0.0, min(1.0, float((b[0] + b[2]) * 0.5) / fw_f)), 3),
                round(max(0.0, min(1.0, float(b[3]) / fh_f)), 3),
            ]
            for b in cust_xyxy
        ]
        hb_norm = [
            [
                round(max(0.0, min(1.0, float(b[0]) / fw_f)), 3),
                round(max(0.0, min(1.0, float(b[1]) / fh_f)), 3),
                round(max(0.0, min(1.0, float(b[2]) / fw_f)), 3),
                round(max(0.0, min(1.0, float(b[3]) / fh_f)), 3),
            ]
            for b in tracked_head_xyxy
        ]

        return FrameStepResult(
            annotated_frame=annotated,
            current_people=curr_customers,
            zone_counts=zone_counts,
            filtered_non_humans_step=rejected_step,
            door_entries=door_info["entries"],
            door_exits=door_info["exits"],
            excluded_now=len(excluded_ids),
            tables_needs_cleaning=int(zone_info.get("tables_needs_cleaning", 0)),
            tables_needs_service=int(zone_info.get("tables_needs_service", 0)),
            queue_abandoned=int(zone_info.get("queue_abandoned", 0)),
            dynamic_queue_count=int(dq_info.get("active_queue_count", 0)),
            footpoints_norm=fp_norm,
            head_boxes_norm=hb_norm,
            table_statuses=dict(zone_info.get("table_statuses") or {}),
            seated_count=seated_cnt,
            standing_count=standing_cnt,
        )

    def _compute_sahi_roi(self) -> tuple[float, float, float, float] | None:
        """Compute targeted Regional SAHI crop for dense queue or back-row tables."""
        if not self.sahi_enabled:
            return None
        if self.cfg.mode == "market":
            anchor = self.dynamic_queue.checkout_anchor if self.dynamic_queue is not None else None
            if anchor is not None:
                ax, ay = float(anchor[0]), float(anchor[1])
                return (
                    max(0.0, ax - 0.22),
                    max(0.0, ay - 0.42),
                    min(1.0, ax + 0.36),
                    min(1.0, ay + 0.24),
                )
            return (0.0, 0.0, 0.62, 0.65)
        # Cafe mode: zoom into the upper/mid seating cluster where distant seated people are smallest.
        table_pts = [
            pt
            for z in self.zones_cfg
            if normalize_zone_type(z.get("zone_type")) == "table"
            for pt in (z.get("polygon") or [])
            if isinstance(pt, (list, tuple)) and len(pt) == 2
        ]
        if table_pts:
            xs = [float(p[0]) for p in table_pts]
            ys = [float(p[1]) for p in table_pts]
            return (
                max(0.0, min(xs) - 0.08),
                max(0.0, min(ys) - 0.08),
                min(1.0, max(xs) + 0.08),
                min(1.0, min(max(ys) + 0.05, min(ys) + 0.62)),
            )
        return None

    def _detect_and_track(
        self, frame: np.ndarray, *, instant_mode: bool = False
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
        empty = (
            np.zeros((0, 4), dtype=np.float32),
            np.zeros((0, 4), dtype=np.float32),
            np.zeros((0,), dtype=int),
            0,
        )
        sahi_roi = self._compute_sahi_roi()
        xyxy_all, conf_all, cls_all = self.detector.detect_with_regional_sahi(
            frame,
            threshold=min(0.22, self.conf_threshold),
            roi_norm=sahi_roi,
        )
        if len(xyxy_all) == 0:
            if not instant_mode:
                self.tracker.update(sv.Detections.empty())
            return empty

        person_idx = np.where(cls_all == PERSON_CLASS_ID)[0]
        if len(person_idx) == 0:
            if not instant_mode:
                self.tracker.update(sv.Detections.empty())
            return empty

        comp_idx = np.where(np.isin(cls_all, self._competitor_list))[0]
        keep_geo, rej_geo = suppress_non_human_conflicts(
            person_xyxy=xyxy_all[person_idx],
            person_conf=conf_all[person_idx],
            competitor_xyxy=xyxy_all[comp_idx],
            competitor_cls=cls_all[comp_idx],
            competitor_conf=conf_all[comp_idx],
            frame_shape=(self.target_h, self.target_w),
            min_person_conf=self.conf_threshold,
        )
        verified_idx = person_idx[keep_geo]
        empty_rej = (
            np.zeros((0, 4), dtype=np.float32),
            np.zeros((0, 4), dtype=np.float32),
            np.zeros((0,), dtype=int),
            rej_geo,
        )
        if len(verified_idx) == 0:
            if not instant_mode:
                self.tracker.update(sv.Detections.empty())
            return empty_rej

        det_bodies = np.asarray(xyxy_all[verified_idx], dtype=np.float32)
        det_confs = conf_all[verified_idx]
        det_cls = cls_all[verified_idx]

        # Single-frame / instant photo mode bypasses multi-frame tracker warmup completely.
        if instant_mode:
            det_heads = _body_to_head_boxes(det_bodies)
            inst_ids = np.arange(1, len(det_bodies) + 1, dtype=int)
            return det_bodies, det_heads, inst_ids, rej_geo

        if self.tracking_anchor == "head":
            det_track_boxes = _body_to_track_boxes(det_bodies)
            sv_in = sv.Detections(xyxy=det_track_boxes, confidence=det_confs, class_id=det_cls)
            tracked = self.tracker.update(sv_in)
            if tracked.tracker_id is not None and len(tracked) > 0:
                valid_mask = tracked.tracker_id >= 0
                if np.any(valid_mask):
                    tracked_upper = np.asarray(tracked.xyxy[valid_mask], dtype=np.float32)
                    tracked_bodies = _match_tracked_heads_to_bodies(
                        tracked_upper,
                        det_track_boxes,
                        det_bodies,
                        frame_shape=(self.target_h, self.target_w),
                        width_ratio=0.68,
                        height_ratio=0.48,
                    )
                    tracked_heads = _body_to_head_boxes(tracked_bodies)
                    return (
                        tracked_bodies,
                        tracked_heads,
                        np.asarray(tracked.tracker_id[valid_mask], dtype=int),
                        rej_geo,
                    )
            # Zero-lag Frame-0 fallback: never drop verified detections while ByteTrack initializes IDs.
            det_heads = _body_to_head_boxes(det_bodies)
            return det_bodies, det_heads, np.arange(900001, 900001 + len(det_bodies), dtype=int), rej_geo

        sv_in = sv.Detections(xyxy=det_bodies, confidence=det_confs, class_id=det_cls)
        tracked = self.tracker.update(sv_in)
        if tracked.tracker_id is not None and len(tracked) > 0:
            valid_mask = tracked.tracker_id >= 0
            if np.any(valid_mask):
                tracked_bodies = np.asarray(tracked.xyxy[valid_mask], dtype=np.float32)
                tracked_heads = _body_to_head_boxes(tracked_bodies)
                return (
                    tracked_bodies,
                    tracked_heads,
                    np.asarray(tracked.tracker_id[valid_mask], dtype=int),
                    rej_geo,
                )

        det_heads = _body_to_head_boxes(det_bodies)
        return det_bodies, det_heads, np.arange(900001, 900001 + len(det_bodies), dtype=int), rej_geo

    def _update_metrics_and_zones(
        self,
        frame: np.ndarray,
        cust_xyxy: np.ndarray,
        cust_ids: np.ndarray,
        frame_idx: int,
        track_real_hour: bool,
        table_customer_ids: dict[str, list[int]] | None = None,
        all_xyxy: np.ndarray | None = None,
    ) -> dict[str, int]:
        if self.heatmap_bg is None:
            blur_boxes = all_xyxy if all_xyxy is not None else cust_xyxy
            self.heatmap_bg = (
                blur_person_heads(frame.copy(), blur_boxes)
                if self.cfg.kvkk_blur and len(blur_boxes) > 0
                else frame.copy()
            )

        curr_customers = len(cust_xyxy)
        self.peak_occupancy = max(self.peak_occupancy, curr_customers)
        hr_bucket = datetime.now().strftime("%H:00") if track_real_hour else ""
        for tid in cust_ids:
            tid_i = int(tid)
            self.track_frame_counts[tid_i] += 1
            if track_real_hour:
                self.real_hourly_tracks[hr_bucket].add(tid_i)

        if self.heat_accum is not None and curr_customers > 0:
            for box in cust_xyxy:
                cx = round((box[0] + box[2]) * 0.5)
                cy = round(box[3])
                if 0 <= cx < self.target_w and 0 <= cy < self.target_h:
                    cv2.circle(self.heat_accum, (cx, cy), 22, 1.0, -1)

        sv_dets = (
            sv.Detections(xyxy=cust_xyxy, tracker_id=cust_ids)
            if curr_customers > 0
            else sv.Detections.empty()
        )
        zone_counts: dict[str, int] = {}
        for z_cfg, pzone, _pts in self.polygon_zones:
            zid = z_cfg["id"]
            ztype = normalize_zone_type(z_cfg.get("zone_type"))
            if ztype == "exclusion":
                zone_counts[zid] = 0
                continue
            if ztype == "table" and table_customer_ids is not None and zid in table_customer_ids:
                present_tids = table_customer_ids[zid]
                z_count = len(present_tids)
                for tid_i in present_tids:
                    self.zone_track_frames[zid][int(tid_i)] += 1
            else:
                in_mask = (
                    pzone.trigger(detections=sv_dets)
                    if curr_customers > 0
                    else np.zeros((0,), dtype=bool)
                )
                z_count = int(np.sum(in_mask))
                for inside, tid in zip(in_mask, cust_ids):
                    if inside:
                        self.zone_track_frames[zid][int(tid)] += 1
            zone_counts[zid] = z_count
            self.zone_peak_occ[zid] = max(self.zone_peak_occ[zid], z_count)
            self.zone_occ_sum[zid] += z_count

            cap_limit = int(z_cfg.get("capacity_alert", 4))
            if cap_limit > 0 and z_count >= cap_limit and zid not in self._alert_triggered_zones:
                self._alert_triggered_zones.add(zid)
                t_sec = round(frame_idx * self.sec_per_step, 1)
                self.alerts.append(
                    {
                        "severity": "high",
                        "category": "Yogunluk / Kuyruk",
                        "title": f"{z_cfg['name']} kapasite esigini asti ({z_count} musteri)",
                        "detail": (
                            f"Kaydin {t_sec}. saniyesinde anlik {z_count} musteri tespit edildi. "
                            "Kasa veya servis destegi onerilir."
                        ),
                        "timestamp_label": format_timestamp_mmss(t_sec),
                    }
                )
        return zone_counts

    def _render_hud(
        self,
        frame: np.ndarray,
        tracked_xyxy: np.ndarray,
        tracked_head_xyxy: np.ndarray,
        track_ids: np.ndarray,
        cust_xyxy: np.ndarray,
        zone_info: dict[str, Any],
        zone_counts: dict[str, int],
        dq_info: dict[str, Any],
        hud_title: str | None,
        *,
        poses_by_tid: dict[int, PoseObservation] | None = None,
    ) -> np.ndarray:
        assert (
            self.zone_tracker is not None
            and self.door_counter is not None
            and self.dynamic_queue is not None
        )
        clean_mode = self.hud_mode != "debug"
        annotated = frame.copy()
        if self.cfg.kvkk_blur and len(tracked_xyxy) > 0:
            annotated = blur_person_heads(annotated, tracked_xyxy)

        if self._heatmap_annotator is not None and len(cust_xyxy) > 0:
            annotated = self._heatmap_annotator.annotate(
                scene=annotated, detections=sv.Detections(xyxy=cust_xyxy)
            )

        if self.cfg.draw_hud_overlay:
            self._draw_polygons(annotated, zone_info, zone_counts, clean_mode=clean_mode)
        self.door_counter.draw_hud(annotated)
        self._draw_person_boxes(
            annotated,
            tracked_xyxy,
            tracked_head_xyxy,
            track_ids,
            zone_info,
            dq_info,
            clean_mode=clean_mode,
            poses_by_tid=poses_by_tid,
        )
        if self.cfg.draw_hud_overlay:
            self.dynamic_queue.draw_hud(annotated, dq_info, clean_mode=clean_mode)
            self._draw_table_status_overlay(annotated, zone_info)
            self._draw_banner(annotated, len(cust_xyxy), zone_info, dq_info, hud_title)
        return annotated

    def _draw_polygons(
        self,
        annotated: np.ndarray,
        zone_info: dict[str, Any],
        zone_counts: dict[str, int],
        *,
        clean_mode: bool = True,
    ) -> None:
        table_statuses: dict[str, str] = zone_info.get("table_statuses", {})
        table_timers: dict[str, str] = zone_info.get("table_timers", {})
        table_needs_service: dict[str, bool] = zone_info.get("table_needs_service", {})
        table_customer_counts: dict[str, int] = zone_info.get("table_customer_counts", {})
        table_idx = 0

        for z_cfg, _pz, pts in self.polygon_zones:
            zid = z_cfg["id"]
            ztype = normalize_zone_type(z_cfg.get("zone_type"))
            is_alert = False
            status = "empty"
            needs_srv = False
            timer = "00:00"
            if ztype == "table":
                status = table_statuses.get(zid, "empty")
                needs_srv = bool(table_needs_service.get(zid, False))
                timer = table_timers.get(zid, "00:00")
                bgr, z_label = _table_visual_style(status, needs_srv, z_cfg["name"], timer)
                is_alert = needs_srv or status == "needs_cleaning"
                alpha = (0.18 if is_alert else 0.08) if clean_mode else (0.24 if is_alert else 0.16)
            else:
                bgr = hex_to_bgr(z_cfg["color_hex"])
                alpha = 0.08 if clean_mode else (0.18 if ztype == "exclusion" else 0.14)
                z_label = (
                    f"{z_cfg['name']} [DISLANDI]"
                    if ztype == "exclusion"
                    else f"{z_cfg['name']}: {zone_counts.get(zid, 0)} musteri"
                )

            thickness = (2 if is_alert else 1) if clean_mode else 2
            overlay = annotated.copy()
            cv2.fillPoly(overlay, [pts], bgr)
            cv2.addWeighted(overlay, alpha, annotated, 1.0 - alpha, 0, dst=annotated)
            cv2.polylines(annotated, [pts], isClosed=True, color=bgr, thickness=thickness, lineType=cv2.LINE_AA)

            if clean_mode and ztype == "table":
                self._draw_table_clean_pill(
                    annotated,
                    z_cfg,
                    table_idx,
                    pts,
                    status=status,
                    needs_srv=needs_srv,
                    timer=timer,
                    guests=int(table_customer_counts.get(zid, 0)),
                    border_bgr=bgr,
                )
                table_idx += 1
                continue
            if ztype == "table":
                table_idx += 1

            font_scale = 0.40 if clean_mode else 0.44
            (tw, th), _ = cv2.getTextSize(z_label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 1)
            if clean_mode and ztype in ("exclusion", "market"):
                anchor_x = int(pts[:, 0].min()) + 6 if ztype == "exclusion" else int(pts[:, 0].max()) - tw - 12
                anchor_y = int(pts[:, 1].max()) - 8
            else:
                anchor_x = int(pts[0][0]) + 8
                anchor_y = int(pts[0][1]) + 22
            pos = (
                max(8, min(self.target_w - tw - 12, anchor_x)),
                max(52, min(self.target_h - 10, anchor_y)),
            )
            cv2.rectangle(
                annotated,
                (pos[0] - 5, pos[1] - th - 5),
                (pos[0] + tw + 5, pos[1] + 5),
                (15, 23, 42),
                -1,
            )
            cv2.putText(
                annotated,
                z_label,
                pos,
                cv2.FONT_HERSHEY_SIMPLEX,
                font_scale,
                (248, 250, 252),
                1,
                cv2.LINE_AA,
            )

    def _draw_table_clean_pill(
        self,
        annotated: np.ndarray,
        z_cfg: dict[str, Any],
        table_idx: int,
        pts: np.ndarray,
        *,
        status: str,
        needs_srv: bool,
        timer: str,
        guests: int,
        border_bgr: tuple[int, int, int],
    ) -> None:
        raw_name = str(z_cfg.get("name") or "").strip()
        short_lbl = raw_name if (raw_name and len(raw_name) <= 10) else _short_table_label(z_cfg, table_idx)
        if status == "empty":
            pill_txt = f"{short_lbl} BOS"
            dot_bgr = _TABLE_EMPTY_BGR
            txt_bgr = (241, 245, 249)
        elif status == "needs_cleaning":
            pill_txt = f"{short_lbl} | TEMIZLE"
            dot_bgr = _TABLE_CLEANING_BGR
            txt_bgr = _TABLE_CLEANING_BGR
        elif needs_srv:
            pill_txt = f"{short_lbl} | {timer} SERVIS!"
            dot_bgr = _TABLE_SERVICE_BGR
            txt_bgr = (120, 120, 255)
        else:
            pill_txt = f"{short_lbl} | {guests} Kisi | {timer}" if guests > 0 else f"{short_lbl} | {timer}"
            dot_bgr = _TABLE_OCCUPIED_BGR
            txt_bgr = (248, 250, 252)

        font_scale = 0.40
        (tw, th), _ = cv2.getTextSize(pill_txt, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 1)
        pill_w = tw + 26
        pill_h = th + 10
        x0 = max(6, min(self.target_w - pill_w - 6, int(pts[0][0]) + 6))
        y0 = max(40, min(self.target_h - pill_h - 6, int(pts[0][1]) + 6))
        cv2.rectangle(annotated, (x0, y0), (x0 + pill_w, y0 + pill_h), (15, 23, 42), -1)
        cv2.rectangle(annotated, (x0, y0), (x0 + pill_w, y0 + pill_h), border_bgr, 1, cv2.LINE_AA)
        cv2.circle(annotated, (x0 + 10, y0 + pill_h // 2), 4, dot_bgr, -1, cv2.LINE_AA)
        cv2.putText(
            annotated,
            pill_txt,
            (x0 + 19, y0 + th + 5),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            txt_bgr,
            1,
            cv2.LINE_AA,
        )

    def _draw_table_status_overlay(
        self, annotated: np.ndarray, zone_info: dict[str, Any]
    ) -> None:
        table_zones = [
            z for z in self.zones_cfg if normalize_zone_type(z.get("zone_type")) == "table"
        ]
        if not table_zones or self.target_w < 320:
            return
        max_rows = min(8, len(table_zones), max(0, (self.target_h - 84) // 20))
        if max_rows <= 0:
            return

        table_statuses: dict[str, str] = zone_info.get("table_statuses", {})
        table_timers: dict[str, str] = zone_info.get("table_timers", {})
        table_needs_service: dict[str, bool] = zone_info.get("table_needs_service", {})

        x0, y0 = 10, 42
        panel_w = min(214, self.target_w - 20)
        panel_h = 26 + max_rows * 20
        x1, y1 = x0 + panel_w, min(self.target_h - 8, y0 + panel_h)

        roi = annotated[y0:y1, x0:x1]
        bg = np.full_like(roi, (15, 23, 42))
        cv2.addWeighted(bg, 0.78, roi, 0.22, 0, dst=roi)
        cv2.rectangle(annotated, (x0, y0), (x1, y1), (71, 85, 105), 1)
        cv2.putText(
            annotated,
            "MASA DURUMU",
            (x0 + 10, y0 + 17),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.40,
            (148, 163, 184),
            1,
            cv2.LINE_AA,
        )

        for idx, z_cfg in enumerate(table_zones[:max_rows]):
            zid = z_cfg["id"]
            status = table_statuses.get(zid, "empty")
            needs_srv = bool(table_needs_service.get(zid, False))
            timer = table_timers.get(zid, "00:00")
            short_name = _short_table_label(z_cfg, idx)
            bgr, _ = _table_visual_style(status, needs_srv, short_name, timer)
            right_txt = _format_overlay_status(status, needs_srv, timer)

            ry = y0 + 36 + idx * 20
            cv2.circle(annotated, (x0 + 12, ry - 4), 4, bgr, -1)
            cv2.putText(
                annotated,
                f"{short_name:<9} {right_txt}",
                (x0 + 22, ry),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.40,
                bgr if (needs_srv or status == "needs_cleaning") else (241, 245, 249),
                1,
                cv2.LINE_AA,
            )

    def _draw_person_boxes(
        self,
        annotated: np.ndarray,
        tracked_xyxy: np.ndarray,
        tracked_head_xyxy: np.ndarray,
        track_ids: np.ndarray,
        zone_info: dict[str, Any],
        dq_info: dict[str, Any],
        *,
        clean_mode: bool = True,
        poses_by_tid: dict[int, PoseObservation] | None = None,
    ) -> None:
        assert self.zone_tracker is not None
        excluded_ids: set[int] = zone_info.get("excluded_ids", set())
        dwells: dict[int, str] = zone_info.get("person_dwell_labels", {})
        queued_ids: set[int] = dq_info.get("queued_ids", set())

        for box, head_box, raw_tid in zip(tracked_xyxy, tracked_head_xyxy, track_ids):
            tid = int(raw_tid)
            x1, y1, x2, y2 = (int(v) for v in box)
            hx = round(0.5 * float(head_box[0] + head_box[2]))
            hy = round(0.5 * float(head_box[1] + head_box[3]))
            pose = poses_by_tid.get(tid) if poses_by_tid else None

            if clean_mode:
                if tid in excluded_ids:
                    cv2.rectangle(annotated, (x1, y1), (x2, y2), (168, 85, 247), 1, cv2.LINE_AA)
                    cv2.circle(annotated, (hx, hy), 4, (168, 85, 247), -1, cv2.LINE_AA)
                    continue
                in_q = tid in queued_ids
                is_seated = bool(
                    self.cfg.mode == "cafe"
                    and pose is not None
                    and pose.posture == "seated"
                )
                if in_q:
                    box_bgr = (22, 115, 249)  # Orange for queue
                    tag = "Kuyruk"
                elif is_seated:
                    box_bgr = (16, 185, 129)  # Emerald for seated cafe customer
                    tag = "Oturan"
                else:
                    box_bgr = (56, 189, 248)  # Sky for active customer
                    tag = "Musteri"
                # Sleek live detection box + optional COCO-17 skeleton overlay
                cv2.rectangle(annotated, (x1, y1), (x2, y2), box_bgr, 1, cv2.LINE_AA)
                if pose is not None:
                    draw_pose_skeleton(annotated, pose, color_bgr=box_bgr)
                bw = max(12, x2 - x1)
                foot_x = round(0.5 * (x1 + x2))
                cv2.ellipse(
                    annotated,
                    (foot_x, y2),
                    (max(8, round(bw * 0.22)), max(3, round(bw * 0.08))),
                    0,
                    0,
                    360,
                    box_bgr,
                    1,
                    cv2.LINE_AA,
                )
                # Compact posture/role tag above head
                (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.34, 1)
                tx = max(4, min(self.target_w - tw - 8, x1))
                ty = max(42, y1 - 4)
                cv2.rectangle(annotated, (tx - 2, ty - th - 3), (tx + tw + 4, ty + 2), (15, 23, 42), -1)
                cv2.putText(annotated, tag, (tx + 1, ty - 1), cv2.FONT_HERSHEY_SIMPLEX, 0.34, box_bgr, 1, cv2.LINE_AA)
                continue

            if tid in excluded_ids:
                box_bgr = (148, 163, 184)
                tag = "Bar/Personel (Dislandi)"
                thickness = 1
            else:
                disp = self.zone_tracker.get_display_label(tid)
                if disp == "Takip...":
                    box_bgr = (148, 163, 184)
                    tag = disp
                else:
                    box_bgr = (80, 220, 100)
                    dwell_txt = dwells.get(tid, "")
                    tag = f"{disp} | {dwell_txt}" if dwell_txt else disp
                thickness = 2

            cv2.rectangle(annotated, (x1, y1), (x2, y2), box_bgr, thickness)
            hx1, hy1, hx2, hy2 = (int(v) for v in head_box)
            cv2.rectangle(annotated, (hx1, hy1), (hx2, hy2), (212, 182, 6), 1)
            tag_top = max(35, y1 - 22)
            cv2.rectangle(
                annotated,
                (x1, tag_top),
                (x1 + len(tag) * 8 + 10, tag_top + 22),
                (15, 23, 42),
                -1,
            )
            cv2.putText(
                annotated,
                tag,
                (x1 + 5, tag_top + 16),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                box_bgr,
                1,
                cv2.LINE_AA,
            )

    def _draw_banner(
        self,
        annotated: np.ndarray,
        curr_customers: int,
        zone_info: dict[str, Any],
        dq_info: dict[str, Any],
        hud_title: str | None,
    ) -> None:
        assert self.zone_tracker is not None and self.door_counter is not None
        cv2.rectangle(annotated, (0, 0), (self.target_w, 34), (15, 23, 42), -1)
        if hud_title is None:
            table_statuses: dict[str, str] = zone_info.get("table_statuses", {})
            dq_enabled = bool(dq_info.get("enabled", False))
            dq_cnt = int(dq_info.get("active_queue_count", 0))
            dq_avg = float(dq_info.get("avg_wait_sec", 0.0))
            if table_statuses:
                occ = sum(1 for st in table_statuses.values() if st == "occupied")
                tot = len(table_statuses)
                cln = int(zone_info.get("tables_needs_cleaning", 0))
                srv = int(zone_info.get("tables_needs_service", 0))
                mid_txt = f"Masa: {occ}/{tot} Dolu - {cln} Temizle - {srv} Servis"
                if dq_enabled and dq_cnt > 0:
                    mid_txt += f" | Kuyruk: {dq_cnt}"
            elif dq_enabled:
                mid_txt = (
                    f"Anlik: {curr_customers} | "
                    f"Kuyruk: {dq_cnt} (Ort {format_timestamp_mmss(dq_avg)})"
                )
            else:
                confirmed = len(self.zone_tracker.confirmed_customer_ids())
                mid_txt = f"Anlik: {curr_customers} | Musteri: {confirmed}"
            door_txt = f"Giren: {self.door_counter.entries} Cikan: {self.door_counter.exits}"
            hud_title = f"RETAIL VISION V3 | {mid_txt} | {door_txt} | KVKK"
        scale = 0.42 if self.target_w >= 860 else 0.36
        cv2.putText(
            annotated,
            hud_title,
            (10, 22),
            cv2.FONT_HERSHEY_SIMPLEX,
            scale,
            (226, 232, 240),
            1,
            cv2.LINE_AA,
        )

    def build_payload(
        self,
        *,
        source_video: str,
        annotated_video: str,
        heatmap_path: Path,
        source_frames: int | None = None,
        extra_alerts: list[dict[str, Any]] | None = None,
        merge_real_hours: bool = False,
        timeline_limit: int | None = None,
        pos_transactions: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        """Assemble unified V2 analytics JSON payload and save heatmap PNG."""
        if self.heatmap_bg is not None and self.heat_accum is not None:
            write_heatmap_png(self.heatmap_bg, self.heat_accum, heatmap_path)

        door_sum = (
            self.door_counter.summary()
            if self.door_counter is not None
            else {
                "enabled": False,
                "name": "Giris Kapisi",
                "entries": 0,
                "exits": 0,
                "net_inside": 0,
            }
        )

        confirmed_customers = (
            self.zone_tracker.confirmed_customer_ids() if self.zone_tracker is not None else []
        )
        unique_visitors = len(confirmed_customers)
        avg_dwell_sec = (
            round(
                sum(self.track_frame_counts[tid] * self.sec_per_step for tid in confirmed_customers)
                / max(1, unique_visitors),
                1,
            )
            if unique_visitors > 0
            else 0.0
        )

        zone_stats = self._build_zone_stats()
        non_excl_zones = [
            z for z in zone_stats if normalize_zone_type(z.get("zone_type")) != "exclusion"
        ]
        hottest = (
            max(non_excl_zones, key=lambda z: (z["unique_visitors"], z["avg_dwell_sec"]))
            if non_excl_zones
            else None
        )

        if pos_transactions is None:
            try:
                from backend import database as _backend_db

                pos_txs = _backend_db.query_pos_transactions(camera_id=self.cfg.camera_id)
            except ImportError:
                pos_txs = []
        else:
            pos_txs = pos_transactions
        hourly_proj, ranking, funnel, pos_source = build_pos_fusion_and_hourly(
            zone_stats=zone_stats,
            unique_visitors=unique_visitors,
            avg_dwell_sec=avg_dwell_sec,
            pos_profile=load_pos_profile(),
            pos_transactions=pos_txs,
            door_entries=door_sum["entries"] if door_sum["enabled"] else 0,
        )
        if merge_real_hours and self.real_hourly_tracks:
            hourly_proj = self._merge_real_hourly(hourly_proj, avg_dwell_sec)

        pos_revenue_try = (
            sum(float(tx["total_try"]) for tx in pos_txs) if pos_source == "csv" else None
        )
        cafe_sum = (
            self.zone_tracker.build_summary(
                total_frames=self.processed_frames,
                pos_revenue_try=pos_revenue_try,
                pos_source=pos_source,
            )
            if self.zone_tracker is not None
            else _blank_cafe_summary()
        )

        dq_summary = (
            self.dynamic_queue.build_summary()
            if self.dynamic_queue is not None
            else _blank_dynamic_queue_summary()
        )

        alerts_out = list(self.alerts)
        if self.zone_tracker is not None and self.zone_tracker.alerts:
            alerts_out.extend(self.zone_tracker.alerts)
        if self.dynamic_queue is not None and self.dynamic_queue.alerts:
            alerts_out.extend(self.dynamic_queue.alerts)
        if extra_alerts:
            alerts_out.extend(extra_alerts)

        tracker_label = (
            "ByteTrack-HeadTrack" if self.tracking_anchor == "head" else "ByteTrack"
        )
        tl_out = self.timeline[-timeline_limit:] if timeline_limit else list(self.timeline)
        return {
            "camera_id": self.cfg.camera_id,
            "name": self.cfg.camera_name,
            "mode": self.cfg.mode,
            "pos_source": pos_source,
            "source_video": source_video,
            "annotated_video": annotated_video,
            "heatmap_image": f"/media/{heatmap_path.name}",
            "kvkk_anonymized": self.cfg.kvkk_blur,
            "updated_at": datetime.now(UTC).isoformat(),
            "video_meta": {
                "width": self.target_w,
                "height": self.target_h,
                "fps": round(self.cfg.eff_fps, 2),
                "source_frames": (
                    source_frames if source_frames is not None else self.processed_frames
                ),
                "processed_frames": self.processed_frames,
                "duration_sec": round(self.processed_frames * self.sec_per_step, 1),
                "model": f"{self.detector.model_label} + {tracker_label} ({self.device})",
                "device": self.device,
                "filtered_non_humans": self.filtered_non_humans,
            },
            "kpis": {
                "unique_visitors": unique_visitors,
                "peak_occupancy": self.peak_occupancy,
                "avg_dwell_sec": avg_dwell_sec,
                "hottest_zone": hottest["name"] if hottest else "-",
                "peak_hour": funnel["peak_hour"],
                "conversion_rate_pct": funnel["conversion_rate_pct"],
                "door_entries": door_sum["entries"],
                "door_exits": door_sum["exits"],
                "net_inside": door_sum["net_inside"],
                "excluded_count": cafe_sum["excluded_count"],
            },
            "door_counter": door_sum,
            "dynamic_queue": dq_summary,
            "zones": zone_stats,
            "timeline": tl_out,
            "hourly_projection": hourly_proj,
            "consumption_ranking": ranking,
            "funnel": funnel,
            "detected_items": [],
            "cafe_analytics": cafe_sum,
            "alerts": alerts_out,
        }

    def _build_zone_stats(self) -> list[dict[str, Any]]:
        excluded_set = (
            set(self.zone_tracker.confirmed_excluded_ids())
            if self.zone_tracker is not None
            else set()
        )
        stats: list[dict[str, Any]] = []
        for z_cfg in self.zones_cfg:
            zid = z_cfg["id"]
            ztype = normalize_zone_type(z_cfg.get("zone_type"))
            zt = (
                {}
                if ztype == "exclusion"
                else {
                    tid: cnt
                    for tid, cnt in self.zone_track_frames[zid].items()
                    if cnt >= CONFIRM_MIN_FRAMES and tid not in excluded_set
                }
            )
            dv = [cnt * self.sec_per_step for cnt in zt.values()]
            stats.append(
                {
                    "id": zid,
                    "name": z_cfg["name"],
                    "category": z_cfg["category"],
                    "zone_type": ztype,
                    "color_hex": z_cfg["color_hex"],
                    "unique_visitors": len(zt),
                    "peak_occupancy": 0 if ztype == "exclusion" else self.zone_peak_occ[zid],
                    "avg_occupancy": (
                        0.0
                        if ztype == "exclusion"
                        else round(self.zone_occ_sum[zid] / max(1, self.processed_frames), 2)
                    ),
                    "avg_dwell_sec": round(sum(dv) / len(dv), 1) if dv else 0.0,
                    "max_dwell_sec": round(max(dv), 1) if dv else 0.0,
                    "polygon": list(z_cfg.get("polygon") or []),
                }
            )
        return stats

    def _merge_real_hourly(
        self, hourly_proj: list[dict[str, Any]], avg_dwell_sec: float
    ) -> list[dict[str, Any]]:
        hr_map = {h["hour"]: dict(h) for h in hourly_proj}
        for hr, tids in self.real_hourly_tracks.items():
            if hr in hr_map:
                visitors = max(len(tids), hr_map[hr]["visitors"])
                hr_map[hr]["visitors"] = visitors
                hr_map[hr]["recommended_staff"] = _recommended_staff_for_visitors(visitors)
            else:
                visitors = len(tids)
                hr_map[hr] = {
                    "hour": hr,
                    "visitors": visitors,
                    "orders": 0,
                    "avg_dwell_sec": avg_dwell_sec,
                    "revenue_try": 0.0,
                    "recommended_staff": _recommended_staff_for_visitors(visitors),
                }
        return [hr_map[k] for k in sorted(hr_map.keys())]
