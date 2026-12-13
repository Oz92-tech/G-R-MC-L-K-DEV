"""V2 zone analytics: Bar/Staff exclusion, 3-state table lifecycle, service/cleaning alerts, queue & browsing."""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import cv2
import numpy as np

CONFIRM_MIN_FRAMES = 1
STAFF_TABLE_PROXIMITY_PX = 25.0
CUSTOMER_SERVICE_PROXIMITY_PX = 35.0
QUEUE_UNSEEN_ABANDON_SEC = 2.0
SPEED_EMA_PREV_WEIGHT = 0.6
SPEED_EMA_CURR_WEIGHT = 0.4
HEAT_GRID_W = 160
HEAT_GRID_H = 90
HEAT_OCCUPY_THRESH = 0.42
HEAT_VACATE_THRESH = 0.22

_LEGACY_TYPE_MAP = {
    "staff": "exclusion",
    "checkout": "market",
    "entrance": "market",
}


def normalize_zone_type(zone_type: str | None) -> str:
    """Map zone types to canonical types: table, exclusion, or market."""
    raw = str(zone_type or "market").strip().lower()
    mapped = _LEGACY_TYPE_MAP.get(raw, raw)
    return mapped if mapped in ("table", "exclusion", "market") else "market"


def format_duration_tr(seconds: float) -> str:
    """Format duration cleanly for HUD & dashboard (e.g. '42 sn', '12 dk 05 sn', '1 sa 15 dk')."""
    total = max(0, round(seconds))
    if total < 60:
        return f"{total} sn"
    mins, secs = divmod(total, 60)
    if mins < 60:
        return f"{mins} dk {secs:02d} sn" if secs > 0 else f"{mins} dk"
    hours, rem_mins = divmod(mins, 60)
    return f"{hours} sa {rem_mins} dk" if rem_mins > 0 else f"{hours} sa"


def format_timestamp_mmss(seconds: float) -> str:
    """Format elapsed seconds as MM:SS."""
    total = max(0, int(seconds))
    mins, secs = divmod(total, 60)
    return f"{mins:02d}:{secs:02d}"


def _positive_finite_float(raw: Any, fallback: float) -> float:
    if isinstance(raw, bool) or raw is None:
        return fallback
    try:
        val = float(raw)
    except (TypeError, ValueError):
        return fallback
    return val if math.isfinite(val) and val > 0.0 else fallback


def _match_customers_to_tables(
    active_customers: Sequence[tuple[int, np.ndarray, float | None]],
    table_zone_ids: Sequence[str],
    zone_polygons: dict[str, np.ndarray],
    browse_max_speed_norm: float,
    prev_table_by_track: dict[int, str] | None = None,
    poses_by_tid: dict[int, Any] | None = None,
    depths_by_tid: dict[int, float] | None = None,
    table_depths: dict[str, float] | None = None,
) -> dict[str, list[int]]:
    """Assign each slow/seated customer exclusively to one best-matching table.

    Fuses 17-keypoint Pose hip anchor, signed interior polygon distance, Depth Anything V2
    3D depth consistency (`|Z_person - Z_table|`), standing-walker rejection, and temporal
    table-lock hysteresis to eliminate cross-table spillover and passerby false positives.
    """
    assigned: dict[str, list[int]] = {tz_id: [] for tz_id in table_zone_ids}
    if not active_customers or not table_zone_ids:
        return assigned

    max_seat_speed = max(0.12, browse_max_speed_norm * 1.4)
    poly_meta: list[tuple[str, np.ndarray, np.ndarray, bool, float, float, float, float, float, float, float]] = []
    for tz_id in table_zone_ids:
        poly = zone_polygons.get(tz_id)
        if poly is None or len(poly) < 3:
            continue
        rx, ry, rw, rh = cv2.boundingRect(poly)
        px1, py1, px2, py2 = float(rx), float(ry), float(rx + rw), float(ry + rh)
        poly_f32 = poly.reshape((-1, 2)).astype(np.float32)
        is_convex = bool(cv2.isContourConvex(poly))
        poly_scale = max(12.0, min(float(rw), float(rh)))
        poly_meta.append(
            (tz_id, poly, poly_f32, is_convex, px1, py1, px2, py2, px1 + 0.5 * rw, py1 + 0.5 * rh, poly_scale)
        )

    for tid, box, ema_speed in active_customers:
        pose = poses_by_tid.get(tid) if poses_by_tid else None
        posture = getattr(pose, "posture", None) if pose is not None else None
        is_pose_seated = posture == "seated"
        # Reject walking/standing passersby crossing a table polygon in perspective
        if posture == "standing" and ema_speed is not None and ema_speed > 0.055:
            continue
        if not is_pose_seated and ema_speed is not None and ema_speed > max_seat_speed:
            continue
        p_depth = depths_by_tid.get(tid) if depths_by_tid else None
        x1, y1, x2, y2 = (float(box[0]), float(box[1]), float(box[2]), float(box[3]))
        bw = max(1.0, x2 - x1)
        bh = max(1.0, y2 - y1)
        person_area = bw * bh
        cx = 0.5 * (x1 + x2)
        pose_torso = getattr(pose, "torso_pt", None) if pose is not None else None
        pose_hands = getattr(pose, "hands_pt", None) if pose is not None else None
        torso = (float(pose_torso[0]), float(pose_torso[1])) if pose_torso is not None else (cx, y1 + 0.40 * bh)
        # Upper-body/elbow-wrist table interaction anchor prevents oblique leg/hip overhang into foreground table!
        if pose_hands is not None:
            interact_pt = (0.55 * float(pose_hands[0]) + 0.45 * torso[0], 0.55 * float(pose_hands[1]) + 0.45 * torso[1])
        else:
            interact_pt = torso
        pose_hip = getattr(pose, "hip_pt", None) if pose is not None else None
        seat_core = (float(pose_hip[0]), float(pose_hip[1])) if pose_hip is not None else (cx, y1 + 0.56 * bh)
        pose_foot = getattr(pose, "foot_pt", None) if pose is not None else None
        foot = (float(pose_foot[0]), float(pose_foot[1])) if pose_foot is not None else (cx, y2 - 0.04 * bh)
        # Restrict box overlap check to upper 68% of seated person so dangling legs don't inflate foreground table IoU
        eff_y2 = (y1 + 0.68 * bh) if is_pose_seated else y2
        eff_area = max(1.0, bw * max(1.0, eff_y2 - y1))
        box_poly = np.array([[x1, y1], [x2, y1], [x2, eff_y2], [x1, eff_y2]], dtype=np.float32)
        prev_tz = prev_table_by_track.get(tid) if prev_table_by_track else None

        best_tz: str | None = None
        best_score = -1e18
        for tz_id, poly, poly_f32, is_convex, px1, py1, px2, py2, pcx, pcy, poly_scale in poly_meta:
            t_depth = table_depths.get(tz_id) if table_depths else None
            depth_pen = 0.0
            if p_depth is not None and t_depth is not None:
                depth_diff = abs(p_depth - t_depth)
                # Strict 3D depth plane gating separates stacked front/back tables cleanly
                if depth_diff > 0.16:
                    continue
                depth_pen = 1.65 * depth_diff

            inter_dist = float(cv2.pointPolygonTest(poly, interact_pt, True))
            inter_inside = inter_dist >= 0.0
            torso_inside = cv2.pointPolygonTest(poly, torso, False) >= 0
            core_dist = float(cv2.pointPolygonTest(poly, seat_core, True))
            core_inside = core_dist >= 0.0
            foot_inside = (not is_pose_seated) and (cv2.pointPolygonTest(poly, foot, False) >= 0)

            ix1 = max(x1, px1)
            iy1 = max(y1, py1)
            ix2 = min(x2, px2)
            iy2 = min(eff_y2, py2)
            aabb_inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
            if aabb_inter > 0.0:
                if is_convex:
                    inter_area, _ = cv2.intersectConvexConvex(box_poly, poly_f32)
                    overlap_ratio = float(inter_area) / eff_area
                else:
                    overlap_ratio = aabb_inter / eff_area
            else:
                overlap_ratio = 0.0

            eligible = (
                inter_inside
                or torso_inside
                or (core_inside and overlap_ratio >= 0.24)
                or (foot_inside and overlap_ratio >= 0.30)
                or (overlap_ratio >= 0.42 and inter_dist >= -0.15 * poly_scale)
            )
            if eligible:
                primary_dist = inter_dist if is_pose_seated else core_dist
                norm_depth = max(-0.5, min(1.0, primary_dist / poly_scale))
                if is_pose_seated:
                    # Seated guests belong to the table at their hands/torso, NOT their dangling feet/knees
                    anchor_score = (1.15 if inter_inside else 0.0) + (0.45 if torso_inside else 0.0) + (0.25 if core_inside else 0.0)
                else:
                    anchor_score = (0.85 if core_inside else 0.0) + (0.45 if inter_inside else 0.0) + (0.20 if foot_inside else 0.0)
                ref_y = interact_pt[1] if is_pose_seated else seat_core[1]
                center_dist_norm = math.hypot(interact_pt[0] - pcx, ref_y - pcy) / max(24.0, poly_scale)
                lock_bonus = 0.30 if prev_tz == tz_id else 0.0
                score = (
                    anchor_score
                    + 0.85 * norm_depth
                    + 0.55 * overlap_ratio
                    - 0.24 * center_dist_norm
                    - depth_pen
                    + lock_bonus
                )
                if score > best_score:
                    best_score = score
                    best_tz = tz_id

        if best_tz is not None:
            assigned[best_tz].append(tid)

    return assigned


@dataclass(slots=True)
class _TableState:
    status: str = "empty"
    current_customers: int = 0
    peak_customers: int = 0
    occ_streak: int = 0
    empty_streak: int = 0
    turnover_count: int = 0
    occupied_frames: int = 0
    current_session_sec: float = 0.0
    waiter_wait_sec: float = 0.0
    service_visited: bool = False
    needs_service: bool = False
    service_alert_sent: bool = False
    cleaning_alert_sent: bool = False
    cleaning_staff_visited: bool = False
    heat_score: float = 0.0
    customer_frames: dict[int, int] = field(default_factory=lambda: defaultdict(int))


@dataclass(slots=True)
class _MarketZoneState:
    frames: dict[int, int] = field(default_factory=lambda: defaultdict(int))
    slow_frames: dict[int, int] = field(default_factory=lambda: defaultdict(int))
    curr_streak: dict[int, int] = field(default_factory=lambda: defaultdict(int))
    max_streak: dict[int, int] = field(default_factory=lambda: defaultdict(int))
    last_seen_frame: dict[int, int] = field(default_factory=dict)
    moved_away: set[int] = field(default_factory=set)
    wait_alert_triggered: bool = False
    wait_alerted_tracks: set[int] = field(default_factory=set)


class CafeModeTracker:
    """Tracks exclusion polygons, 3-state table lifecycle, service/cleaning alerts, and queue/browsing analytics."""

    # Clean-code parameter-count exception: preserves backward-compatible keyword args for unit tests
    # while supporting a single `settings` dict from AnalyticsSettings; revisit once callers pass settings only.
    def __init__(
        self,
        zones_cfg: Sequence[dict[str, Any]],
        zone_polygons: Sequence[tuple[str, np.ndarray]],
        sec_per_step: float,
        exclusion_ratio_threshold: float = 0.50,
        exclusion_min_frames: int = 3,
        occupy_debounce_sec: float = 2.0,
        vacate_debounce_sec: float = 3.0,
        confirm_min_frames: int = CONFIRM_MIN_FRAMES,
        service_wait_alert_sec: float = 300.0,
        min_session_for_clean_sec: float = 60.0,
        queue_wait_alert_sec: float = 120.0,
        queue_abandon_min_sec: float = 20.0,
        browse_min_sec: float = 4.0,
        browse_max_speed_norm: float = 0.08,
        expected_table_dwell_sec: float = 1800.0,
        settings: dict[str, Any] | None = None,
        frame_size: tuple[int, int] = (960, 540),
    ) -> None:
        self.sec_per_step = max(1e-3, sec_per_step)
        self.frame_w = max(1, int(frame_size[0]))
        self.frame_h = max(1, int(frame_size[1]))
        self.exclusion_ratio_threshold = exclusion_ratio_threshold
        self.exclusion_min_frames = max(1, exclusion_min_frames)
        self.confirm_min_frames = max(1, confirm_min_frames)

        self.occupy_debounce_sec = occupy_debounce_sec
        self.vacate_debounce_sec = vacate_debounce_sec
        self.occupy_debounce_frames = max(1, round(occupy_debounce_sec / self.sec_per_step))
        self.vacate_debounce_frames = max(1, round(vacate_debounce_sec / self.sec_per_step))
        self.service_wait_alert_sec = service_wait_alert_sec
        self.min_session_for_clean_sec = min_session_for_clean_sec
        self.queue_wait_alert_sec = queue_wait_alert_sec
        self.queue_abandon_min_sec = queue_abandon_min_sec
        self.browse_min_sec = browse_min_sec
        self.browse_max_speed_norm = browse_max_speed_norm
        self.expected_table_dwell_sec = expected_table_dwell_sec

        if settings:
            self.update_settings(settings)

        self.zone_meta: dict[str, dict[str, Any]] = {}
        self.zone_polygons: dict[str, np.ndarray] = {}
        self.exclusion_zone_ids: list[str] = []
        self.table_zone_ids: list[str] = []
        self.market_zone_ids: list[str] = []

        self._track_total_frames: dict[int, int] = defaultdict(int)
        self._track_exclusion_frames: dict[int, int] = defaultdict(int)
        self._track_in_exclusion_now: set[int] = set()
        self._confirmed_excluded_ids: set[int] = set()
        self._track_last_seen_frame: dict[int, int] = {}
        self._track_last_zone: dict[int, str] = {}
        self._track_zone_frames: dict[int, dict[str, int]] = defaultdict(
            lambda: defaultdict(int)
        )
        self._track_prev_pos: dict[int, tuple[float, float, int]] = {}
        self._track_ema_speed: dict[int, float] = {}
        self._track_reached_service: set[int] = set()

        self._customer_display_index: dict[int, int] = {}
        self._next_customer_idx = 1

        self._table_states: dict[str, _TableState] = {}
        self._table_heat_masks: dict[str, np.ndarray] = {}
        self._heat_grid = np.zeros((HEAT_GRID_H, HEAT_GRID_W), dtype=np.float32)
        self._track_table_lock: dict[int, str] = {}
        self._market_states: dict[str, _MarketZoneState] = {}
        self.alerts: list[dict[str, Any]] = []
        self._last_frame_idx = 0
        self._processed_steps = 0

        self.update_zones(zones_cfg, zone_polygons)

    def update_settings(self, settings: dict[str, Any]) -> None:
        """Hot-reload operational alert, debounce, and browsing thresholds live."""
        self.service_wait_alert_sec = _positive_finite_float(
            settings.get("service_wait_alert_sec"), self.service_wait_alert_sec
        )
        self.min_session_for_clean_sec = _positive_finite_float(
            settings.get("min_session_for_clean_sec"), self.min_session_for_clean_sec
        )
        self.occupy_debounce_sec = _positive_finite_float(
            settings.get("occupy_debounce_sec"), self.occupy_debounce_sec
        )
        self.vacate_debounce_sec = _positive_finite_float(
            settings.get("vacate_debounce_sec"), self.vacate_debounce_sec
        )
        self.occupy_debounce_frames = max(1, round(self.occupy_debounce_sec / self.sec_per_step))
        self.vacate_debounce_frames = max(1, round(self.vacate_debounce_sec / self.sec_per_step))
        self.queue_wait_alert_sec = _positive_finite_float(
            settings.get("queue_wait_alert_sec"), self.queue_wait_alert_sec
        )
        self.queue_abandon_min_sec = _positive_finite_float(
            settings.get("queue_abandon_min_sec"), self.queue_abandon_min_sec
        )
        self.browse_min_sec = _positive_finite_float(
            settings.get("browse_min_sec"), self.browse_min_sec
        )
        self.browse_max_speed_norm = _positive_finite_float(
            settings.get("browse_max_speed_norm"), self.browse_max_speed_norm
        )
        self.expected_table_dwell_sec = _positive_finite_float(
            settings.get("expected_table_dwell_sec"), self.expected_table_dwell_sec
        )

    def update_zones(
        self,
        zones_cfg: Sequence[dict[str, Any]],
        zone_polygons: Sequence[tuple[str, np.ndarray]],
    ) -> None:
        """Apply or hot-reload zone polygons while keeping accumulated session stats."""
        self.zone_meta = {z["id"]: dict(z) for z in zones_cfg}
        self.zone_polygons = dict(zone_polygons)
        self.exclusion_zone_ids = [
            z["id"]
            for z in zones_cfg
            if normalize_zone_type(z.get("zone_type")) == "exclusion"
        ]
        self.table_zone_ids = [
            z["id"]
            for z in zones_cfg
            if normalize_zone_type(z.get("zone_type")) == "table"
        ]
        self.market_zone_ids = [
            z["id"]
            for z in zones_cfg
            if normalize_zone_type(z.get("zone_type")) == "market"
        ]
        for tz_id in self.table_zone_ids:
            self._table_states.setdefault(tz_id, _TableState())
        for mz_id in self.market_zone_ids:
            self._market_states.setdefault(mz_id, _MarketZoneState())
        self._rebuild_table_heat_masks()

    def _rebuild_table_heat_masks(self) -> None:
        self._table_heat_masks.clear()
        sx = float(HEAT_GRID_W) / float(self.frame_w)
        sy = float(HEAT_GRID_H) / float(self.frame_h)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        for tz_id in self.table_zone_ids:
            poly = self.zone_polygons.get(tz_id)
            if poly is None or len(poly) < 3:
                continue
            scaled = np.round(
                np.column_stack(
                    [
                        np.clip(poly[:, 0] * sx, 0, HEAT_GRID_W - 1),
                        np.clip(poly[:, 1] * sy, 0, HEAT_GRID_H - 1),
                    ]
                )
            ).astype(np.int32)
            mask = np.zeros((HEAT_GRID_H, HEAT_GRID_W), dtype=np.uint8)
            cv2.fillPoly(mask, [scaled], 1)
            mask = cv2.dilate(mask, kernel, iterations=1)
            self._table_heat_masks[tz_id] = mask > 0

    def _update_occupancy_heatmap(
        self,
        active_customers: Sequence[tuple[int, np.ndarray, float | None]],
        table_customer_ids: dict[str, list[int]] | None = None,
    ) -> dict[str, float]:
        if not self.table_zone_ids:
            return {}
        tau_up = max(0.15, self.occupy_debounce_sec / 0.65)
        tau_down = max(0.15, self.vacate_debounce_sec / 1.60)
        alpha_up = 1.0 - math.exp(-self.sec_per_step / tau_up)
        alpha_down = 1.0 - math.exp(-self.sec_per_step / tau_down)

        # Isolated per-table exponential heat: eliminates cross-table heat bleed between adjacent tables.
        if table_customer_ids is not None:
            scores: dict[str, float] = {}
            for tz_id in self.table_zone_ids:
                prev_heat = self._table_states[tz_id].heat_score if tz_id in self._table_states else 0.0
                target = 1.0 if len(table_customer_ids.get(tz_id, ())) > 0 else 0.0
                if target > prev_heat:
                    next_heat = prev_heat + alpha_up * (target - prev_heat)
                else:
                    next_heat = prev_heat - alpha_down * (prev_heat - target)
                scores[tz_id] = float(max(0.0, min(1.0, next_heat)))
            return scores

        step_presence = np.zeros((HEAT_GRID_H, HEAT_GRID_W), dtype=np.float32)
        fast_limit = max(0.14, self.browse_max_speed_norm * 1.8)
        sx = float(HEAT_GRID_W) / float(self.frame_w)
        sy = float(HEAT_GRID_H) / float(self.frame_h)

        for _tid, box, ema_speed in active_customers:
            if ema_speed is not None and ema_speed > fast_limit:
                continue
            x1, y1, x2, y2 = (float(box[0]), float(box[1]), float(box[2]), float(box[3]))
            bw = max(8.0, x2 - x1)
            bh = max(12.0, y2 - y1)
            cx = round(0.5 * (x1 + x2) * sx)
            cy = round((y1 + 0.32 * bh) * sy)
            rx = max(2, round(0.45 * bw * sx))
            ry = max(2, round(0.32 * bh * sy))
            cv2.ellipse(step_presence, (cx, cy), (rx, ry), 0.0, 0.0, 360.0, 1.0, -1)

        if float(step_presence.max()) > 0.0:
            step_presence = cv2.GaussianBlur(step_presence, (5, 5), 0)
            np.clip(step_presence * 1.35, 0.0, 1.0, out=step_presence)

        warming = step_presence > self._heat_grid
        self._heat_grid = np.where(
            warming,
            self._heat_grid + alpha_up * (step_presence - self._heat_grid),
            self._heat_grid - alpha_down * (self._heat_grid - step_presence),
        ).astype(np.float32)

        scores = {}
        for tz_id in self.table_zone_ids:
            mask = self._table_heat_masks.get(tz_id)
            if mask is None or not np.any(mask):
                scores[tz_id] = 0.0
                continue
            vals = self._heat_grid[mask]
            top_k = max(4, min(len(vals), round(len(vals) * 0.15)))
            top_vals = np.partition(vals, len(vals) - top_k)[-top_k:]
            scores[tz_id] = float(np.mean(top_vals))
        return scores

    def mark_table_cleaned(self, table_id: str) -> bool:
        """Reset a table state back to empty and clear cleaning/service flags."""
        state = self._table_states.get(table_id)
        if state is None:
            return False
        state.status = "empty"
        state.occ_streak = 0
        state.empty_streak = 0
        state.current_session_sec = 0.0
        state.waiter_wait_sec = 0.0
        state.service_visited = False
        state.needs_service = False
        state.service_alert_sent = False
        state.cleaning_alert_sent = False
        state.cleaning_staff_visited = False
        state.heat_score = 0.0
        mask = self._table_heat_masks.get(table_id)
        if mask is not None:
            self._heat_grid[mask] = 0.0
        return True

    def is_excluded(self, track_id: int) -> bool:
        """Return True if person is inside bar/staff exclusion zone or spent >=50% lifetime there."""
        if track_id in self._confirmed_excluded_ids or track_id in self._track_in_exclusion_now:
            return True
        total = self._track_total_frames.get(track_id, 0)
        if total <= 0:
            return False
        excl = self._track_exclusion_frames.get(track_id, 0)
        if excl >= self.exclusion_min_frames and (excl / float(total)) >= self.exclusion_ratio_threshold:
            self._confirmed_excluded_ids.add(track_id)
            self._customer_display_index.pop(track_id, None)
            return True
        return False

    def get_customer_label(self, track_id: int) -> str | None:
        """Assign contiguous Musteri #1..N only to confirmed non-excluded customers."""
        if self.is_excluded(track_id):
            return None
        if self._track_total_frames.get(track_id, 0) < self.confirm_min_frames:
            return None
        idx = self._customer_display_index.get(track_id)
        if idx is None:
            idx = self._next_customer_idx
            self._next_customer_idx += 1
            self._customer_display_index[track_id] = idx
        return f"Musteri #{idx}"

    def get_display_label(self, track_id: int) -> str:
        """Return stable HUD label: Dislandi, Musteri #N, or Takip... while unconfirmed."""
        if self.is_excluded(track_id):
            return "Dislandi (Bar/Personel)"
        return self.get_customer_label(track_id) or "Takip..."

    def update(
        self,
        frame_idx: int,
        person_xyxy: np.ndarray,
        tracker_ids: np.ndarray,
        *,
        poses_by_tid: dict[int, Any] | None = None,
        depths_by_tid: dict[int, float] | None = None,
        table_depths: dict[str, float] | None = None,
        instant_mode: bool = False,
    ) -> dict[str, Any]:
        """Update exclusion flags, 3-state table lifecycle, queue metrics, and customer labels for one frame."""
        self._last_frame_idx = frame_idx
        self._processed_steps += 1
        self._track_in_exclusion_now.clear()
        t_sec = round(frame_idx * self.sec_per_step, 1)

        excluded_now: set[int] = set()
        excluded_points: list[tuple[float, float]] = []
        person_dwell_labels: dict[int, str] = {}
        active_customers: list[tuple[int, float, float]] = []
        active_customer_boxes: list[tuple[int, np.ndarray, float | None]] = []
        track_speeds: dict[int, float | None] = {}

        for box, raw_tid in zip(person_xyxy, tracker_ids):
            tid = int(raw_tid)
            cx = float((box[0] + box[2]) * 0.5)
            cy = float(box[3])
            torso_y = float(box[1] + 0.5 * max(1.0, float(box[3]) - float(box[1])))

            self._track_total_frames[tid] += 1
            self._track_last_seen_frame[tid] = frame_idx

            if self._point_in_any(cx, cy, self.exclusion_zone_ids) or self._point_in_any(
                cx, torso_y, self.exclusion_zone_ids
            ):
                self._track_in_exclusion_now.add(tid)
                self._track_exclusion_frames[tid] += 1

            if self.is_excluded(tid):
                excluded_now.add(tid)
                excluded_points.append((cx, cy))
                continue

            self.get_customer_label(tid)
            person_dwell_labels[tid] = format_duration_tr(
                self._track_total_frames[tid] * self.sec_per_step
            )
            ema_speed = self._update_track_speed(tid, cx, cy, frame_idx)
            track_speeds[tid] = ema_speed
            if self._point_near_any(cx, cy, self.exclusion_zone_ids, CUSTOMER_SERVICE_PROXIMITY_PX):
                self._track_reached_service.add(tid)
            active_customers.append((tid, cx, cy))
            active_customer_boxes.append((tid, np.asarray(box, dtype=np.float32), ema_speed))

        self._step_market_zones(active_customers, track_speeds, t_sec)
        table_statuses, table_timers, table_needs_service, table_customer_ids = self._step_tables(
            active_customer_boxes,
            excluded_points,
            t_sec,
            poses_by_tid=poses_by_tid,
            depths_by_tid=depths_by_tid,
            table_depths=table_depths,
            instant_mode=instant_mode,
        )

        needs_cleaning_cnt = sum(1 for st in table_statuses.values() if st == "needs_cleaning")
        needs_service_cnt = sum(1 for flag in table_needs_service.values() if flag)
        queue_abandoned = self._count_total_abandoned()

        return {
            "excluded_ids": excluded_now,
            "person_dwell_labels": person_dwell_labels,
            "table_statuses": table_statuses,
            "table_timers": table_timers,
            "table_needs_service": table_needs_service,
            "table_customer_ids": table_customer_ids,
            "table_customer_counts": {
                tz_id: self._table_states[tz_id].current_customers
                for tz_id in self.table_zone_ids
            },
            "tables_needs_cleaning": needs_cleaning_cnt,
            "tables_needs_service": needs_service_cnt,
            "queue_abandoned": queue_abandoned,
        }

    def _update_track_speed(
        self, tid: int, cx: float, cy: float, frame_idx: int
    ) -> float | None:
        # Boundary case: first frame has no prior position, so return None until frame 2.
        prev = self._track_prev_pos.get(tid)
        self._track_prev_pos[tid] = (cx, cy, frame_idx)
        if prev is None:
            return None
        prev_cx, prev_cy, prev_f = prev
        dt = max(self.sec_per_step, (frame_idx - prev_f) * self.sec_per_step)
        curr_speed = math.hypot((cx - prev_cx) / self.frame_w, (cy - prev_cy) / self.frame_h) / dt
        prev_ema = self._track_ema_speed.get(tid)
        ema = (
            curr_speed
            if prev_ema is None
            else (SPEED_EMA_PREV_WEIGHT * prev_ema + SPEED_EMA_CURR_WEIGHT * curr_speed)
        )
        self._track_ema_speed[tid] = ema
        return ema

    def _point_in_any(self, cx: float, cy: float, zone_ids: Sequence[str]) -> bool:
        for zid in zone_ids:
            poly = self.zone_polygons.get(zid)
            if poly is not None and cv2.pointPolygonTest(poly, (cx, cy), False) >= 0:
                return True
        return False

    def _point_near_any(
        self, cx: float, cy: float, zone_ids: Sequence[str], radius_px: float
    ) -> bool:
        for zid in zone_ids:
            poly = self.zone_polygons.get(zid)
            if poly is not None and cv2.pointPolygonTest(poly, (cx, cy), True) >= -radius_px:
                return True
        return False

    def _step_market_zones(
        self,
        active_customers: list[tuple[int, float, float]],
        track_speeds: dict[int, float | None],
        t_sec: float,
    ) -> None:
        for zid in self.market_zone_ids:
            poly = self.zone_polygons.get(zid)
            if poly is None:
                continue
            mstate = self._market_states[zid]
            present_tids: set[int] = set()

            for tid, cx, cy in active_customers:
                if cv2.pointPolygonTest(poly, (cx, cy), False) < 0:
                    if mstate.frames.get(tid, 0) > 0:
                        mstate.moved_away.add(tid)
                    continue
                present_tids.add(tid)
                mstate.moved_away.discard(tid)
                self._record_market_dwell(zid, tid, track_speeds.get(tid), t_sec)

            for tid in list(mstate.curr_streak):
                if tid not in present_tids:
                    mstate.curr_streak[tid] = 0

    def _record_market_dwell(
        self,
        zid: str,
        tid: int,
        ema_speed: float | None,
        t_sec: float,
    ) -> None:
        mstate = self._market_states[zid]
        z_name = self.zone_meta[zid].get("name", zid)
        mstate.frames[tid] += 1
        mstate.last_seen_frame[tid] = self._last_frame_idx
        self._track_zone_frames[tid][zid] += 1
        self._track_last_zone[tid] = z_name

        streak = mstate.curr_streak[tid] + 1
        mstate.curr_streak[tid] = streak
        mstate.max_streak[tid] = max(mstate.max_streak[tid], streak)

        if ema_speed is not None and ema_speed <= self.browse_max_speed_norm:
            # Credit frame 1 retroactively when stationary from frame 1 to frame 2.
            bonus = 1 if (mstate.frames[tid] == 2 and mstate.slow_frames[tid] == 0) else 0
            mstate.slow_frames[tid] += 1 + bonus

        wait_sec = mstate.frames[tid] * self.sec_per_step
        if wait_sec >= self.queue_wait_alert_sec:
            mstate.wait_alert_triggered = True
            if tid not in mstate.wait_alerted_tracks:
                mstate.wait_alerted_tracks.add(tid)
                self._append_alert(
                    severity="high",
                    category="Kuyruk Bekleme",
                    title=f"{z_name} kuyruk bekleme esigini asti",
                    detail=(
                        f"Bir musteri {z_name} bolgesinde {format_duration_tr(wait_sec)} "
                        f"bekledi (esik: {format_duration_tr(self.queue_wait_alert_sec)})."
                    ),
                    t_sec=t_sec,
                )

    def _step_tables(
        self,
        active_customers: Sequence[tuple[int, np.ndarray, float | None]],
        excluded_points: list[tuple[float, float]],
        t_sec: float,
        *,
        poses_by_tid: dict[int, Any] | None = None,
        depths_by_tid: dict[int, float] | None = None,
        table_depths: dict[str, float] | None = None,
        instant_mode: bool = False,
    ) -> tuple[dict[str, str], dict[str, str], dict[str, bool], dict[str, list[int]]]:
        statuses: dict[str, str] = {}
        timers: dict[str, str] = {}
        needs_service: dict[str, bool] = {}
        table_customer_ids = _match_customers_to_tables(
            active_customers,
            self.table_zone_ids,
            self.zone_polygons,
            self.browse_max_speed_norm,
            prev_table_by_track=self._track_table_lock,
            poses_by_tid=poses_by_tid,
            depths_by_tid=depths_by_tid,
            table_depths=table_depths,
        )
        for tz_id, cids in table_customer_ids.items():
            for cid in cids:
                self._track_table_lock[cid] = tz_id
        heat_scores = self._update_occupancy_heatmap(active_customers, table_customer_ids=table_customer_ids)

        for tz_id in self.table_zone_ids:
            poly = self.zone_polygons[tz_id]
            t_name = self.zone_meta[tz_id].get("name", tz_id)
            state = self._table_states[tz_id]
            here = table_customer_ids.get(tz_id, [])
            c_count = len(here)
            state.current_customers = c_count
            state.peak_customers = max(state.peak_customers, c_count)
            state.heat_score = heat_scores.get(tz_id, 0.0)
            has_pose_seated = bool(
                poses_by_tid
                and any(getattr(poses_by_tid.get(cid), "posture", None) == "seated" for cid in here)
            )
            for cid in here:
                state.customer_frames[cid] += 1
                self._track_zone_frames[cid][tz_id] += 1
                self._track_last_zone[cid] = t_name
                self._track_reached_service.add(cid)

            staff_near = any(
                cv2.pointPolygonTest(poly, (sx, sy), True) >= -STAFF_TABLE_PROXIMITY_PX
                for sx, sy in excluded_points
            )
            # 2-stage smart occupancy: Frame-0/single-image occupies immediately; continuous video
            # requires >=2 consecutive seated frames (or full debounce) so passersby never trip empty tables.
            fast_seated_confirm = has_pose_seated and state.occ_streak >= 1
            self._advance_table_state(
                state,
                t_name,
                staff_near,
                t_sec,
                instant_occupy=(instant_mode or fast_seated_confirm) and c_count > 0,
            )

            statuses[tz_id] = state.status
            timers[tz_id] = (
                format_timestamp_mmss(state.current_session_sec)
                if state.status == "occupied"
                else "00:00"
            )
            needs_service[tz_id] = state.needs_service

        return statuses, timers, needs_service, table_customer_ids

    def _advance_table_state(
        self,
        state: _TableState,
        table_name: str,
        staff_near: bool,
        t_sec: float,
        *,
        instant_occupy: bool = False,
    ) -> None:
        heat_occupied = state.heat_score >= HEAT_OCCUPY_THRESH
        if state.current_customers > 0 or heat_occupied:
            self._handle_table_with_customers(
                state,
                table_name,
                staff_near,
                t_sec,
                force_occupy=(heat_occupied or instant_occupy),
            )
            return
        self._handle_table_without_customers(state, table_name, staff_near, t_sec)

    def _handle_table_with_customers(
        self,
        state: _TableState,
        table_name: str,
        staff_near: bool,
        t_sec: float,
        *,
        force_occupy: bool = False,
    ) -> None:
        state.occ_streak += 1
        state.empty_streak = 0
        if state.status != "occupied" and (
            state.occ_streak >= self.occupy_debounce_frames or force_occupy
        ):
            state.status = "occupied"
            state.turnover_count += 1
            prior = max(0, state.occ_streak - 1)
            state.occupied_frames += prior
            state.current_session_sec = prior * self.sec_per_step
            state.service_visited = False
            state.waiter_wait_sec = 0.0
            state.needs_service = False
            state.service_alert_sent = False
            state.cleaning_alert_sent = False
            state.cleaning_staff_visited = False

        if state.status == "occupied":
            state.occupied_frames += 1
            state.current_session_sec += self.sec_per_step
            self._update_service_wait(state, table_name, staff_near, t_sec)

    def _handle_table_without_customers(
        self, state: _TableState, table_name: str, staff_near: bool, t_sec: float
    ) -> None:
        heat_warm = state.heat_score >= HEAT_VACATE_THRESH
        # Gentle decay while table remains warm prevents 1-frame flickers from wiping occ_streak.
        state.occ_streak = max(0, state.occ_streak - 1) if heat_warm else 0
        if state.status == "occupied":
            state.empty_streak += 1
            if state.empty_streak >= self.vacate_debounce_frames and not heat_warm:
                self._close_table_session(state, table_name, t_sec)
            else:
                self._update_service_wait(state, table_name, staff_near, t_sec)
        elif state.status == "needs_cleaning":
            if staff_near:
                state.cleaning_staff_visited = True
            elif state.cleaning_staff_visited:
                state.status = "empty"
                state.cleaning_staff_visited = False
                state.cleaning_alert_sent = False

    def _update_service_wait(
        self, state: _TableState, table_name: str, staff_near: bool, t_sec: float
    ) -> None:
        if staff_near:
            state.service_visited = True
            state.needs_service = False
            return
        if state.service_visited:
            return
        state.waiter_wait_sec += self.sec_per_step
        if state.waiter_wait_sec >= self.service_wait_alert_sec:
            state.needs_service = True
            if not state.service_alert_sent:
                state.service_alert_sent = True
                self._append_alert(
                    severity="high",
                    category="Servis Bekleme",
                    title=f"{table_name} servis bekliyor ({format_duration_tr(state.waiter_wait_sec)})",
                    detail=(
                        f"{table_name} oturumu basladigindan beri personel ziyareti algilanmadi; "
                        "garson yonlendirmesi onerilir."
                    ),
                    t_sec=t_sec,
                )

    def _close_table_session(self, state: _TableState, table_name: str, t_sec: float) -> None:
        session_sec = state.current_session_sec
        if session_sec >= self.min_session_for_clean_sec:
            state.status = "needs_cleaning"
            state.cleaning_staff_visited = False
            if not state.cleaning_alert_sent:
                state.cleaning_alert_sent = True
                self._append_alert(
                    severity="medium",
                    category="Masa Temizligi",
                    title=f"{table_name} temizlenmeyi bekliyor",
                    detail=(
                        f"{table_name} ({format_duration_tr(session_sec)} kullanim sonrasi) bosaldi; "
                        "temizlik ve masa hazirligi onerilir."
                    ),
                    t_sec=t_sec,
                )
        else:
            state.status = "empty"

        state.empty_streak = 0
        state.current_session_sec = 0.0
        state.waiter_wait_sec = 0.0
        state.needs_service = False
        state.service_visited = False
        state.service_alert_sent = False

    def _append_alert(
        self,
        *,
        severity: str,
        category: str,
        title: str,
        detail: str,
        t_sec: float,
    ) -> None:
        self.alerts.append(
            {
                "severity": severity,
                "category": category,
                "title": title,
                "detail": detail,
                "timestamp_label": format_timestamp_mmss(t_sec),
            }
        )

    def _count_total_abandoned(self) -> int:
        total = 0
        for zid in self.market_zone_ids:
            mstate = self._market_states[zid]
            for tid, frames in mstate.frames.items():
                if frames < self.confirm_min_frames or self.is_excluded(tid):
                    continue
                if self._is_track_abandoned(mstate, tid, frames):
                    total += 1
        return total

    def _is_track_abandoned(
        self, mstate: _MarketZoneState, tid: int, zone_frames: int
    ) -> bool:
        if tid in self._track_reached_service or zone_frames < self.confirm_min_frames:
            return False
        waited_sec = mstate.slow_frames.get(tid, 0) * self.sec_per_step
        if waited_sec < self.queue_abandon_min_sec:
            return False
        last_seen = mstate.last_seen_frame.get(tid, self._last_frame_idx)
        unseen_sec = (self._last_frame_idx - last_seen) * self.sec_per_step
        return unseen_sec >= QUEUE_UNSEEN_ABANDON_SEC or (tid in mstate.moved_away)

    def confirmed_customer_ids(self) -> list[int]:
        """Return confirmed track IDs that are not excluded by bar/staff zones."""
        return sorted(
            tid
            for tid, cnt in self._track_total_frames.items()
            if cnt >= self.confirm_min_frames and not self.is_excluded(tid)
        )

    def confirmed_excluded_ids(self) -> list[int]:
        """Return confirmed track IDs classified as excluded (bar/staff)."""
        return sorted(
            tid
            for tid, cnt in self._track_total_frames.items()
            if cnt >= self.confirm_min_frames and self.is_excluded(tid)
        )

    def build_summary(
        self,
        total_frames: int = 0,
        pos_revenue_try: float | None = None,
        pos_source: str = "mock",
    ) -> dict[str, Any]:
        """Build V2 table occupancy/lifecycle, real-POS RevPASH, queue/browsing, and customer sessions."""
        customer_ids = self.confirmed_customer_ids()
        excluded_ids = self.confirmed_excluded_ids()

        cust_ordered = sorted(
            customer_ids, key=lambda tid: self._customer_display_index.get(tid, 10**9)
        )
        self._customer_display_index = {tid: i + 1 for i, tid in enumerate(cust_ordered)}
        self._next_customer_idx = len(cust_ordered) + 1

        total_steps = max(1, total_frames if total_frames > 0 else self._processed_steps)
        tables_out, counts = self._summarize_tables(total_steps)
        customer_sessions = self._summarize_customers(cust_ordered)
        queue_analytics = self._summarize_queue_zones()

        tables_total = len(tables_out)
        table_occ_pct = (
            round(sum(t["occupancy_pct"] for t in tables_out) / tables_total, 1)
            if tables_total > 0
            else 0.0
        )
        elapsed_hours = (total_steps * self.sec_per_step) / 3600.0
        turnovers_per_hour = (
            round(counts["total_turnovers"] / elapsed_hours, 2)
            if elapsed_hours > 0.0 and counts["total_turnovers"] > 0
            else 0.0
        )
        total_occ_frames = sum(
            self._table_states[tz_id].occupied_frames for tz_id in self.table_zone_ids
        )
        seat_hours_used = round((total_occ_frames * self.sec_per_step) / 3600.0, 4)

        revpash_try: float | None = None
        if pos_source == "csv" and pos_revenue_try is not None and tables_total > 0:
            available_seat_hours = tables_total * max(1.0, elapsed_hours)
            revpash_try = round(float(pos_revenue_try) / available_seat_hours, 2)

        return {
            "enabled": True,
            "customer_count": len(cust_ordered),
            "excluded_count": len(excluded_ids),
            "tables_total": tables_total,
            "tables_occupied": counts["occupied"],
            "tables_empty": counts["empty"],
            "tables_needs_cleaning": counts["needs_cleaning"],
            "tables_needs_service": counts["needs_service"],
            "total_turnovers": counts["total_turnovers"],
            "table_occupancy_pct": table_occ_pct,
            "turnovers_per_hour": turnovers_per_hour,
            "seat_hours_used": seat_hours_used,
            "revpash_try": revpash_try,
            "next_free_table": self._compute_next_free_table(tables_out),
            "tables": tables_out,
            "customer_sessions": customer_sessions,
            "queue_analytics": queue_analytics,
        }

    @staticmethod
    def _compute_next_free_table(tables_out: Sequence[dict[str, Any]]) -> dict[str, Any] | None:
        if not tables_out:
            return None

        def _priority_key(table: dict[str, Any]) -> tuple[int, int, float]:
            st = table["status"]
            if st == "empty":
                return (0, 0, 0.0)
            if st == "needs_cleaning":
                return (1, int(table["eta_sec"]), -float(table["current_session_sec"]))
            return (2, int(table["eta_sec"]), -float(table["current_session_sec"]))

        best = min(tables_out, key=_priority_key)
        if best["status"] == "empty":
            reason = "Simdi bos, hemen oturulabilir"
        elif best["status"] == "needs_cleaning":
            reason = "Temizlenince ilk hazir olacak masa"
        else:
            reason = "Oturma suresine gore ilk bosalmasi beklenen masa"
        return {
            "table_id": best["table_id"],
            "name": best["name"],
            "status": best["status"],
            "eta_sec": best["eta_sec"],
            "eta_label": best["eta_label"],
            "reason": reason,
        }

    def _summarize_tables(
        self, total_steps: int
    ) -> tuple[list[dict[str, Any]], dict[str, int]]:
        tables_out: list[dict[str, Any]] = []
        counts = {
            "occupied": 0,
            "empty": 0,
            "needs_cleaning": 0,
            "needs_service": 0,
            "total_turnovers": 0,
        }
        table_confirmed: dict[str, tuple[dict[int, int], list[float]]] = {}
        all_seated_dwells: list[float] = []
        for tz_id in self.table_zone_ids:
            state = self._table_states[tz_id]
            confirmed_tracks = {
                tid: cnt
                for tid, cnt in state.customer_frames.items()
                if cnt >= self.confirm_min_frames and not self.is_excluded(tid)
            }
            dwell_vals = [cnt * self.sec_per_step for cnt in confirmed_tracks.values()]
            table_confirmed[tz_id] = (confirmed_tracks, dwell_vals)
            all_seated_dwells.extend(d for d in dwell_vals if d >= 15.0)

        effective_expected_dwell = (
            0.5 * self.expected_table_dwell_sec
            + 0.5 * (sum(all_seated_dwells) / len(all_seated_dwells))
            if len(all_seated_dwells) >= 2
            else self.expected_table_dwell_sec
        )

        for tz_id in self.table_zone_ids:
            meta = self.zone_meta[tz_id]
            state = self._table_states[tz_id]
            confirmed_tracks, dwell_vals = table_confirmed[tz_id]
            avg_dwell = round(sum(dwell_vals) / len(dwell_vals), 1) if dwell_vals else 0.0
            occ_pct = round(min(100.0, (state.occupied_frames / float(total_steps)) * 100.0), 1)

            if state.status == "occupied":
                counts["occupied"] += 1
                eta_sec = max(60, round(effective_expected_dwell - state.current_session_sec))
                eta_label = f"~{format_duration_tr(eta_sec)}"
            elif state.status == "needs_cleaning":
                counts["needs_cleaning"] += 1
                eta_sec = 120
                eta_label = "~2 dk (Temizle)"
            else:
                counts["empty"] += 1
                eta_sec = 0
                eta_label = "Simdi Hazir"
            if state.needs_service:
                counts["needs_service"] += 1
            counts["total_turnovers"] += state.turnover_count

            tables_out.append(
                {
                    "table_id": tz_id,
                    "name": meta.get("name", tz_id),
                    "status": state.status,
                    "current_customers": state.current_customers,
                    "occupant_count": state.peak_customers,
                    "customer_count": len(confirmed_tracks),
                    "avg_dwell_sec": avg_dwell,
                    "turnover_count": state.turnover_count,
                    "current_session_sec": round(state.current_session_sec, 1),
                    "current_session_formatted": format_timestamp_mmss(state.current_session_sec),
                    "waiter_wait_sec": round(state.waiter_wait_sec, 1),
                    "needs_service": state.needs_service,
                    "service_visited": state.service_visited,
                    "occupancy_pct": occ_pct,
                    "heat_pct": round(state.heat_score * 100.0, 1),
                    "eta_sec": eta_sec,
                    "eta_label": eta_label,
                    "polygon": list(meta.get("polygon") or []),
                }
            )
        return tables_out, counts

    def _summarize_single_queue_zone(
        self, zid: str
    ) -> tuple[dict[str, Any], list[float]]:
        mstate = self._market_states[zid]
        z_name = self.zone_meta[zid].get("name", zid)
        z_waits: list[float] = []
        z_engaged = z_transit = z_abandoned = 0

        for tid, frames in mstate.frames.items():
            if frames < self.confirm_min_frames or self.is_excluded(tid):
                continue
            z_waits.append(frames * self.sec_per_step)
            slow_sec = mstate.slow_frames.get(tid, 0) * self.sec_per_step
            if slow_sec >= self.browse_min_sec:
                z_engaged += 1
            else:
                z_transit += 1
            if self._is_track_abandoned(mstate, tid, frames):
                z_abandoned += 1

        z_total = z_engaged + z_transit
        row = {
            "zone_id": zid,
            "name": z_name,
            "total_visitors": z_total,
            "engaged_visitors": z_engaged,
            "transit_visitors": z_transit,
            "engagement_rate_pct": round((z_engaged / z_total) * 100.0, 1) if z_total > 0 else 0.0,
            "avg_wait_sec": round(sum(z_waits) / len(z_waits), 1) if z_waits else 0.0,
            "max_wait_sec": round(max(z_waits), 1) if z_waits else 0.0,
            "abandoned_count": z_abandoned,
            "abandonment_rate_pct": round((z_abandoned / z_total) * 100.0, 1)
            if z_total > 0
            else 0.0,
            "wait_alert_triggered": mstate.wait_alert_triggered,
        }
        return row, z_waits

    def _summarize_queue_zones(self) -> dict[str, Any]:
        zones_out: list[dict[str, Any]] = []
        all_waits: list[float] = []
        tot_visitors = tot_engaged = tot_transit = tot_abandoned = 0

        for zid in self.market_zone_ids:
            row, z_waits = self._summarize_single_queue_zone(zid)
            zones_out.append(row)
            all_waits.extend(z_waits)
            tot_visitors += row["total_visitors"]
            tot_engaged += row["engaged_visitors"]
            tot_transit += row["transit_visitors"]
            tot_abandoned += row["abandoned_count"]

        return {
            "total_visitors": tot_visitors,
            "total_engaged": tot_engaged,
            "total_transit": tot_transit,
            "overall_engagement_rate_pct": round((tot_engaged / tot_visitors) * 100.0, 1)
            if tot_visitors > 0
            else 0.0,
            "avg_wait_sec": round(sum(all_waits) / len(all_waits), 1) if all_waits else 0.0,
            "max_wait_sec": round(max(all_waits), 1) if all_waits else 0.0,
            "total_abandoned": tot_abandoned,
            "overall_abandonment_rate_pct": round((tot_abandoned / tot_visitors) * 100.0, 1)
            if tot_visitors > 0
            else 0.0,
            "zones": zones_out,
        }

    def _summarize_customers(self, customer_ids: list[int]) -> list[dict[str, Any]]:
        sessions: list[dict[str, Any]] = []
        for cid in customer_ids:
            dwell_sec = round(self._track_total_frames[cid] * self.sec_per_step, 1)
            z_frames = self._track_zone_frames.get(cid, {})
            if z_frames:
                top_zid = max(z_frames.items(), key=lambda kv: kv[1])[0]
                primary_zone = self.zone_meta.get(top_zid, {}).get("name", top_zid)
            else:
                primary_zone = self._track_last_zone.get(cid, "Genel Salon")
            still_present = (
                self._last_frame_idx - self._track_last_seen_frame.get(cid, -99)
            ) <= 3
            sessions.append(
                {
                    "track_id": cid,
                    "label": self.get_customer_label(cid) or f"Musteri #{cid}",
                    "zone_name": primary_zone,
                    "dwell_sec": dwell_sec,
                    "dwell_formatted": format_duration_tr(dwell_sec),
                    "status": "oturuyor" if still_present else "ayrildi",
                }
            )
        sessions.sort(key=lambda c: c["dwell_sec"], reverse=True)
        return sessions
