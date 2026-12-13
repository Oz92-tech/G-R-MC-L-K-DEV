"""V3 Polygon-free Dynamic Queue Tracker (Pure NumPy + OpenCV, perspective-scaled DBSCAN & Anchor Chaining)."""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np

from cv_engine.cafe_mode import format_duration_tr, format_timestamp_mmss

_SPEED_EMA_PREV = 0.55
_SPEED_EMA_CURR = 0.45
_MAX_QUEUE_INST_SPEED_BH = 0.45
_ANCHOR_SEED_DIST_BH = 1.50
_ANCHOR_FALLBACK_DIST_BH = 1.80
_HEAD_OF_LINE_SERVED_SEC = 3.0

_QUEUE_ORANGE_BGR = (22, 115, 249)
_QUEUE_ALERT_BGR = (68, 68, 239)
_ANCHOR_AMBER_BGR = (11, 158, 245)
_SLATE_DARK_BGR = (15, 23, 42)
_TEXT_LIGHT_BGR = (248, 250, 252)


def _positive_finite_float(
    raw: Any, fallback: float, *, min_val: float = 0.0, max_val: float = 1e6
) -> float:
    if isinstance(raw, bool) or raw is None:
        return fallback
    try:
        val = float(raw)
    except (TypeError, ValueError):
        return fallback
    if math.isfinite(val) and min_val < val <= max_val:
        return val
    return fallback


def _parse_anchor(raw: Any) -> list[float] | None:
    if raw is None:
        return None
    if not isinstance(raw, (list, tuple)) or len(raw) != 2:
        return None
    if isinstance(raw[0], bool) or isinstance(raw[1], bool):
        return None
    try:
        x, y = float(raw[0]), float(raw[1])
    except (TypeError, ValueError):
        return None
    if not (math.isfinite(x) and math.isfinite(y)):
        return None
    if not (0.0 <= x <= 1.0 and 0.0 <= y <= 1.0):
        return None
    return [round(x, 6), round(y, 6)]


def _parse_homography_quad(raw: Any) -> list[list[float]] | None:
    if not isinstance(raw, (list, tuple)) or len(raw) != 4:
        return None
    pts: list[list[float]] = []
    for item in raw:
        p = _parse_anchor(item)
        if p is None:
            return None
        pts.append(p)
    return pts


def _project_point_h(H: np.ndarray, x: float, y: float) -> tuple[float, float] | None:
    vec = H @ np.array([x, y, 1.0], dtype=np.float64)
    w = float(vec[2])
    if abs(w) < 1e-6:
        return None
    return (float(vec[0] / w), float(vec[1] / w))


@dataclass(slots=True)
class _TrackQueueState:
    prev_hx: float
    prev_hy: float
    prev_frame: int
    last_seen_frame: int
    last_in_queue_frame: int = -1
    ema_speed_bh: float | None = None
    slow_sec: float = 0.0
    queue_wait_sec: float = 0.0
    head_of_line_sec: float = 0.0
    last_queue_rank: int = -1
    ever_in_queue: bool = False
    abandoned_counted: bool = False
    alert_sent: bool = False


@dataclass(slots=True)
class _QueueCandidate:
    tid: int
    hx: float
    hy: float
    gx: float
    gy: float
    hr: int
    bh: float
    scale_h: float
    slow_sec: float
    queue_wait_sec: float
    bev_pt: tuple[float, float] | None = None
    depth: float | None = None


def _pair_dist_norm(a: _QueueCandidate, b: _QueueCandidate) -> float:
    """Height-invariant 3D-depth-gated perspective distance between two queue candidates.

    1. Blocks false links across physical shelves/aisles when Depth Anything V2 relative
       depth differs by > 0.19 (`|Z_a - Z_b| > 0.19`).
    2. Uses 4-point BEV ground-plane distance when homography is calibrated.
    3. Otherwise normalizes min(ground-plane, compressed upper-body) by scene depth `scale_h`.
    """
    if a.depth is not None and b.depth is not None and abs(a.depth - b.depth) > 0.19:
        return math.inf
    if a.bev_pt is not None and b.bev_pt is not None:
        return math.hypot(a.bev_pt[0] - b.bev_pt[0], a.bev_pt[1] - b.bev_pt[1]) / 0.28
    ref_h = max(28.0, 0.5 * (a.scale_h + b.scale_h))
    ground_dist = math.hypot(a.gx - b.gx, a.gy - b.gy)
    upper_dist = math.hypot(a.hx - b.hx, 0.55 * (a.hy - b.hy))
    return min(ground_dist, upper_dist) / ref_h


def _build_adj_matrix(
    candidates: list[_QueueCandidate], eps_norm: float
) -> tuple[np.ndarray, list[list[int]]]:
    n = len(candidates)
    dist_mat = np.full((n, n), np.inf, dtype=np.float32)
    adj: list[list[int]] = [[] for _ in range(n)]
    for i in range(n):
        dist_mat[i, i] = 0.0
        for j in range(i + 1, n):
            d = _pair_dist_norm(candidates[i], candidates[j])
            dist_mat[i, j] = d
            dist_mat[j, i] = d
            if d <= eps_norm:
                adj[i].append(j)
                adj[j].append(i)
    return dist_mat, adj


def _order_greedy_polyline(
    indices: list[int],
    start_idx: int,
    dist_mat: np.ndarray,
    tie_key: dict[int, float] | None = None,
) -> list[int]:
    remaining = set(indices)
    remaining.discard(start_idx)
    ordered = [start_idx]
    curr = start_idx
    while remaining:
        nxt = min(
            remaining,
            key=lambda idx: (
                float(dist_mat[curr, idx]),
                tie_key[idx] if tie_key is not None else 0.0,
                idx,
            ),
        )
        ordered.append(nxt)
        remaining.remove(nxt)
        curr = nxt
    return ordered


def _draw_pill(
    frame: np.ndarray,
    text: str,
    x: int,
    y: int,
    *,
    frame_w: int,
    frame_h: int,
    border_bgr: tuple[int, int, int] | None = None,
    text_bgr: tuple[int, int, int] = _TEXT_LIGHT_BGR,
    font_scale: float = 0.40,
) -> None:
    (tw, th), baseline = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 1)
    pad_x, pad_y = 6, 4
    w_box = tw + 2 * pad_x
    h_box = th + baseline + 2 * pad_y
    x0 = max(6, min(frame_w - w_box - 6, x))
    y0 = max(38, min(frame_h - h_box - 6, y))
    x1, y1 = x0 + w_box, y0 + h_box

    roi = frame[y0:y1, x0:x1]
    if roi.size > 0:
        bg = np.full_like(roi, _SLATE_DARK_BGR)
        cv2.addWeighted(bg, 0.80, roi, 0.20, 0, dst=roi)
    if border_bgr is not None:
        cv2.rectangle(frame, (x0, y0), (x1, y1), border_bgr, 1, cv2.LINE_AA)
    cv2.putText(
        frame,
        text,
        (x0 + pad_x, y0 + pad_y + th),
        cv2.FONT_HERSHEY_SIMPLEX,
        font_scale,
        text_bgr,
        1,
        cv2.LINE_AA,
    )


class DynamicQueueTracker:
    """Tracks queues of arbitrary shape/direction without polygons via perspective-scaled geometry."""

    def __init__(
        self,
        frame_w: int,
        frame_h: int,
        sec_per_step: float,
        settings: dict[str, Any] | None = None,
    ) -> None:
        self.frame_w = max(1, int(frame_w))
        self.frame_h = max(1, int(frame_h))
        self.sec_per_step = max(1e-3, float(sec_per_step))

        self.dynamic_queue_enabled: bool = True
        self.queue_distance_norm: float = 0.95
        self.checkout_anchor: list[float] | None = None
        self.homography_quad: list[list[float]] | None = None
        self._homography_mat: np.ndarray | None = None
        self.queue_wait_alert_sec: float = 120.0
        self.queue_abandon_min_sec: float = 20.0
        self.browse_min_sec: float = 4.0
        self.browse_max_speed_norm: float = 0.08
        self.vacate_debounce_sec: float = 3.0

        self._tracks: dict[int, _TrackQueueState] = {}
        self.alerts: list[dict[str, Any]] = []
        self._abandoned_count = 0
        self._alerts_triggered = 0
        self._peak_queue_length = 0
        self._queue_length_sum = 0
        self._current_queue_length = 0
        self._steps = 0
        self._last_chains_norm: list[list[list[float]]] = []
        self._peak_chains_norm: list[list[list[float]]] = []
        # Perspective depth-scale bins + standing-person auto-homography samples
        self._height_bands: list[list[float]] = [[], [], []]
        self._standing_samples: list[tuple[float, float]] = []
        self._auto_homography_mat: np.ndarray | None = None
        self.auto_homography_active: bool = False

        if settings:
            self.update_settings(settings)

    def update_settings(self, settings: dict[str, Any]) -> None:
        """Hot-reload dynamic queue parameters and optional checkout anchor live."""
        if "dynamic_queue_enabled" in settings and isinstance(
            settings["dynamic_queue_enabled"], bool
        ):
            self.dynamic_queue_enabled = settings["dynamic_queue_enabled"]
        self.queue_distance_norm = _positive_finite_float(
            settings.get("queue_distance_norm"),
            self.queue_distance_norm,
            min_val=0.20,
            max_val=4.0,
        )
        if "checkout_anchor" in settings:
            raw_anchor = settings["checkout_anchor"]
            if raw_anchor is None:
                self.checkout_anchor = None
            else:
                parsed = _parse_anchor(raw_anchor)
                if parsed is not None:
                    self.checkout_anchor = parsed
        if "homography_quad" in settings:
            raw_quad = settings["homography_quad"]
            if raw_quad is None:
                self.homography_quad = None
                self._homography_mat = None
            else:
                parsed_q = _parse_homography_quad(raw_quad)
                if parsed_q is not None:
                    self.homography_quad = parsed_q
                    src = np.array(
                        [[p[0] * self.frame_w, p[1] * self.frame_h] for p in parsed_q],
                        dtype=np.float32,
                    )
                    dst = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]], dtype=np.float32)
                    try:
                        self._homography_mat = cv2.getPerspectiveTransform(src, dst)
                    except cv2.error:
                        self._homography_mat = None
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
            settings.get("browse_max_speed_norm"),
            self.browse_max_speed_norm,
            min_val=0.005,
            max_val=1.0,
        )
        self.vacate_debounce_sec = _positive_finite_float(
            settings.get("vacate_debounce_sec"), self.vacate_debounce_sec
        )

    def reset(self) -> None:
        """Clear all accumulated track states, queue metrics, and alerts."""
        self._tracks.clear()
        self.alerts.clear()
        self._abandoned_count = 0
        self._alerts_triggered = 0
        self._peak_queue_length = 0
        self._queue_length_sum = 0
        self._current_queue_length = 0
        self._steps = 0
        self._last_chains_norm: list[list[list[float]]] = []
        self._peak_chains_norm: list[list[list[float]]] = []
        self._height_bands = [[], [], []]

    def _record_perspective_height(self, gy: float, bh: float) -> None:
        if bh < 20.0:
            return
        y_norm = max(0.0, min(0.999, gy / float(self.frame_h)))
        band = int(y_norm * 3.0)
        buf = self._height_bands[band]
        buf.append(bh)
        if len(buf) > 120:
            del buf[:-120]

    def _update_auto_homography(self, gy: float, bh: float, bw: float, posture: str | None) -> None:
        """Self-calibrate a ground-plane Bird's-Eye View homography from standing adult heights."""
        if self._homography_mat is not None:
            return  # Respect explicit manual 4-point homography
        if posture == "seated" or (posture is None and (bh / max(1.0, bw)) < 1.55):
            return
        y_norm = max(0.05, min(0.98, gy / float(self.frame_h)))
        self._standing_samples.append((y_norm, bh))
        if len(self._standing_samples) > 160:
            del self._standing_samples[:-160]
        if len(self._standing_samples) < 12 or (len(self._standing_samples) % 8 != 0):
            return
        arr = np.asarray(self._standing_samples, dtype=np.float32)
        ys, hs = arr[:, 0], arr[:, 1]
        if float(ys.max() - ys.min()) < 0.22:
            return
        # Fit linear height-vs-y perspective model: H(y) = slope * y + intercept
        y_mean, h_mean = float(ys.mean()), float(hs.mean())
        denom = float(((ys - y_mean) ** 2).sum())
        if denom < 1e-4:
            return
        slope = float(((ys - y_mean) * (hs - h_mean)).sum()) / denom
        if slope <= 15.0:
            return  # Require physically plausible positive depth slope (closer = taller)
        intercept = h_mean - slope * y_mean
        h_top = max(24.0, intercept + slope * 0.20)
        h_bot = max(h_top * 1.15, intercept + slope * 0.90)
        shrink = max(0.35, min(0.88, h_top / h_bot))
        # Build symmetric perspective trapezoid matching the learned foreshortening ratio
        cx = 0.5 * float(self.frame_w)
        half_bot = 0.44 * float(self.frame_w)
        half_top = half_bot * shrink
        src = np.array(
            [
                [cx - half_top, 0.20 * self.frame_h],
                [cx + half_top, 0.20 * self.frame_h],
                [cx + half_bot, 0.90 * self.frame_h],
                [cx - half_bot, 0.90 * self.frame_h],
            ],
            dtype=np.float32,
        )
        dst = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]], dtype=np.float32)
        self._auto_homography_mat = cv2.getPerspectiveTransform(src, dst)
        self.auto_homography_active = True

    def _expected_height_at_y(self, gy: float, own_bh: float) -> float:
        """Estimate expected standing adult pixel height H_exp(y) at image row `gy`."""
        y_norm = max(0.0, min(1.0, gy / float(self.frame_h)))
        # Physically grounded CCTV prior: closer people near bottom appear taller than far people near top.
        prior_h = float(self.frame_h) * (0.14 + 0.24 * y_norm)

        anchors: list[tuple[float, float]] = []
        band_centers = (1.0 / 6.0, 0.5, 5.0 / 6.0)
        for yc, buf in zip(band_centers, self._height_bands):
            if len(buf) >= 4:
                # 75th percentile tracks unoccluded adult reference height in that depth band.
                anchors.append((yc, float(np.percentile(buf, 75))))

        if len(anchors) >= 2:
            y0, h0 = anchors[0]
            y1, h1 = anchors[-1]
            slope = max(0.0, (h1 - h0) / max(0.15, y1 - y0))
            est = h0 + slope * (y_norm - y0)
        elif len(anchors) == 1:
            yc, hc = anchors[0]
            est = hc * ((0.14 + 0.24 * y_norm) / (0.14 + 0.24 * yc))
        else:
            est = prior_h

        est = max(28.0, min(float(self.frame_h) * 0.72, est))
        # Clamp individual scale_h so short/occluded shoppers get lifted to depth-consistent scale
        # while taller-than-average foreground adults are never under-scaled.
        return max(own_bh, 0.85 * est)

    @property
    def active_mode(self) -> str:
        if not self.dynamic_queue_enabled:
            return "disabled"
        return "anchor_chain" if self.checkout_anchor is not None else "auto_dbscan"

    def _effective_min_dwell_sec(self) -> float:
        return max(self.sec_per_step, min(self.browse_min_sec, 0.8))

    def _effective_max_speed_bh(self) -> float:
        return min(_MAX_QUEUE_INST_SPEED_BH, max(0.30, self.browse_max_speed_norm * 4.5))

    def _anchor_px(self) -> tuple[int, int] | None:
        if self.checkout_anchor is None:
            return None
        return (
            round(self.checkout_anchor[0] * self.frame_w),
            round(self.checkout_anchor[1] * self.frame_h),
        )

    def update(
        self,
        frame_idx: int,
        cust_xyxy: np.ndarray,
        cust_head_xyxy: np.ndarray,
        cust_ids: np.ndarray,
        *,
        poses_by_tid: dict[int, Any] | None = None,
        depths_by_tid: dict[int, float] | None = None,
        instant_mode: bool = False,
    ) -> dict[str, Any]:
        """Advance dynamic queue clustering, wait timers, abandonment, and alerts for one step."""
        mode = self.active_mode
        anchor_px = self._anchor_px()
        if not self.dynamic_queue_enabled:
            return {
                "enabled": False,
                "mode": "disabled",
                "active_queue_count": 0,
                "chains": [],
                "queued_ids": set(),
                "wait_sec_by_id": {},
                "avg_wait_sec": 0.0,
                "max_wait_sec": 0.0,
                "abandoned_count": self._abandoned_count,
                "alert_active": False,
                "checkout_anchor_px": anchor_px,
            }

        self._steps += 1
        candidates = self._update_candidates(
            frame_idx,
            cust_xyxy,
            cust_head_xyxy,
            cust_ids,
            poses_by_tid=poses_by_tid,
            depths_by_tid=depths_by_tid,
            instant_mode=instant_mode,
        )
        raw_chains = (
            self._cluster_anchor_chain(candidates, anchor_px)
            if anchor_px is not None
            else self._cluster_auto_dbscan(candidates)
        )

        chains_out: list[list[dict[str, Any]]] = []
        queued_ids: set[int] = set()
        wait_sec_by_id: dict[int, float] = {}
        alert_active = False

        for chain in raw_chains:
            chain_nodes: list[dict[str, Any]] = []
            for rank, cand in enumerate(chain):
                st = self._tracks[cand.tid]
                st.ever_in_queue = True
                st.queue_wait_sec += self.sec_per_step
                st.last_in_queue_frame = frame_idx
                st.last_queue_rank = rank
                if rank == 0:
                    st.head_of_line_sec += self.sec_per_step

                node_alert = st.queue_wait_sec >= self.queue_wait_alert_sec
                if node_alert:
                    alert_active = True
                    if not st.alert_sent:
                        st.alert_sent = True
                        self._alerts_triggered += 1
                        self.alerts.append(
                            {
                                "severity": "high",
                                "category": "Dinamik Kuyruk",
                                "title": (
                                    f"Kuyruk bekleme esigi asildi "
                                    f"({format_duration_tr(st.queue_wait_sec)})"
                                ),
                                "detail": (
                                    f"Dinamik kuyrukta bir musteri "
                                    f"{format_duration_tr(st.queue_wait_sec)} bekledi "
                                    f"(esik: {format_duration_tr(self.queue_wait_alert_sec)})."
                                ),
                                "timestamp_label": format_timestamp_mmss(
                                    frame_idx * self.sec_per_step
                                ),
                            }
                        )

                queued_ids.add(cand.tid)
                wait_sec_by_id[cand.tid] = round(st.queue_wait_sec, 1)
                chain_nodes.append(
                    {
                        "tid": cand.tid,
                        "hx": round(cand.hx),
                        "hy": round(cand.hy),
                        "hr": cand.hr,
                        "wait_sec": round(st.queue_wait_sec, 1),
                        "alert": node_alert,
                    }
                )
            if chain_nodes:
                chains_out.append(chain_nodes)

        self._check_abandonments(frame_idx, queued_ids)

        active_count = len(queued_ids)
        self._current_queue_length = active_count
        self._peak_queue_length = max(self._peak_queue_length, active_count)
        self._queue_length_sum += active_count

        norm_chains = [
            [
                [
                    round(float(n["hx"]) / float(self.frame_w), 4),
                    round(float(n["hy"]) / float(self.frame_h), 4),
                ]
                for n in ch
            ]
            for ch in chains_out
            if ch
        ]
        self._last_chains_norm = norm_chains
        if active_count > 0 and active_count >= self._peak_queue_length and norm_chains:
            self._peak_chains_norm = norm_chains

        active_waits = list(wait_sec_by_id.values())
        avg_wait = round(sum(active_waits) / len(active_waits), 1) if active_waits else 0.0
        max_wait = round(max(active_waits), 1) if active_waits else 0.0

        return {
            "enabled": True,
            "mode": mode,
            "active_queue_count": active_count,
            "chains": chains_out,
            "queued_ids": queued_ids,
            "wait_sec_by_id": wait_sec_by_id,
            "avg_wait_sec": avg_wait,
            "max_wait_sec": max_wait,
            "abandoned_count": self._abandoned_count,
            "alert_active": alert_active,
            "checkout_anchor_px": anchor_px,
        }

    def _update_candidates(
        self,
        frame_idx: int,
        cust_xyxy: np.ndarray,
        cust_head_xyxy: np.ndarray,
        cust_ids: np.ndarray,
        *,
        poses_by_tid: dict[int, Any] | None = None,
        depths_by_tid: dict[int, float] | None = None,
        instant_mode: bool = False,
    ) -> list[_QueueCandidate]:
        min_dwell = 0.0 if instant_mode else self._effective_min_dwell_sec()
        max_speed_bh = self._effective_max_speed_bh()
        candidates: list[_QueueCandidate] = []

        for body_box, head_box, raw_tid in zip(cust_xyxy, cust_head_xyxy, cust_ids):
            tid = int(raw_tid)
            bh = max(24.0, float(body_box[3] - body_box[1]))
            hx = 0.5 * float(head_box[0] + head_box[2])
            hy = 0.5 * float(head_box[1] + head_box[3])
            pose = poses_by_tid.get(tid) if poses_by_tid else None
            pose_foot = getattr(pose, "foot_pt", None) if pose is not None else None
            if pose_foot is not None:
                gx, gy = float(pose_foot[0]), float(pose_foot[1])
            else:
                gx = 0.5 * float(body_box[0] + body_box[2])
                gy = float(body_box[3]) - 0.08 * bh
            hr = max(8, round(0.5 * max(float(head_box[2] - head_box[0]), float(head_box[3] - head_box[1]))))
            bw = max(8.0, float(body_box[2] - body_box[0]))
            posture = getattr(pose, "posture", None) if pose is not None else None
            self._record_perspective_height(gy, bh)
            self._update_auto_homography(gy, bh, bw, posture)
            scale_h = self._expected_height_at_y(gy, bh)
            # Only apply metric Bird's-Eye View homography when user provides an explicit 4-point quad;
            # auto-homography refines perspective depth scaling without distorting top-edge checkout queues.
            bev_pt = (
                _project_point_h(self._homography_mat, gx, gy)
                if self._homography_mat is not None
                else None
            )
            p_depth = depths_by_tid.get(tid) if depths_by_tid else None

            st = self._tracks.get(tid)
            if st is None:
                st = _TrackQueueState(
                    prev_hx=gx,
                    prev_hy=gy,
                    prev_frame=frame_idx,
                    last_seen_frame=frame_idx,
                    slow_sec=self.sec_per_step if instant_mode else 0.0,
                )
                self._tracks[tid] = st
                if instant_mode:
                    candidates.append(
                        _QueueCandidate(
                            tid=tid,
                            hx=hx,
                            hy=hy,
                            gx=gx,
                            gy=gy,
                            hr=hr,
                            bh=bh,
                            scale_h=scale_h,
                            slow_sec=st.slow_sec,
                            queue_wait_sec=st.queue_wait_sec,
                            bev_pt=bev_pt,
                            depth=p_depth,
                        )
                    )
                continue

            dt = max(self.sec_per_step, (frame_idx - st.prev_frame) * self.sec_per_step)
            dx_g = gx - st.prev_hx
            dy_g = gy - st.prev_hy
            step_px = math.hypot(dx_g, dy_g)
            inst_speed_bh = step_px / (scale_h * dt)
            # Queue Flow-Direction Vector: reject shoppers actively walking AWAY from the checkout anchor
            moving_away = False
            if self.checkout_anchor is not None and inst_speed_bh >= 0.22 and step_px >= 4.0:
                ax_px = float(self.checkout_anchor[0]) * self.frame_w
                ay_px = float(self.checkout_anchor[1]) * self.frame_h
                to_ax = ax_px - st.prev_hx
                to_ay = ay_px - st.prev_hy
                to_norm = math.hypot(to_ax, to_ay)
                if to_norm >= 12.0:
                    cos_to_anchor = (dx_g * to_ax + dy_g * to_ay) / (step_px * to_norm)
                    if cos_to_anchor < -0.35:
                        moving_away = True
            was_first_step = st.ema_speed_bh is None
            ema = (
                inst_speed_bh
                if st.ema_speed_bh is None
                else (_SPEED_EMA_PREV * st.ema_speed_bh + _SPEED_EMA_CURR * inst_speed_bh)
            )
            st.ema_speed_bh = ema
            st.prev_hx = gx
            st.prev_hy = gy
            st.prev_frame = frame_idx
            st.last_seen_frame = frame_idx

            is_slow = (not moving_away) and inst_speed_bh <= _MAX_QUEUE_INST_SPEED_BH and ema <= max_speed_bh
            if is_slow:
                bonus = self.sec_per_step if was_first_step else 0.0
                st.slow_sec += self.sec_per_step + bonus
            elif inst_speed_bh > 0.55:
                st.slow_sec = 0.0
            else:
                st.slow_sec = max(0.0, st.slow_sec - self.sec_per_step)

            if (is_slow and st.slow_sec >= min_dwell) or instant_mode:
                candidates.append(
                    _QueueCandidate(
                        tid=tid,
                        hx=hx,
                        hy=hy,
                        gx=gx,
                        gy=gy,
                        hr=hr,
                        bh=bh,
                        scale_h=scale_h,
                        slow_sec=st.slow_sec,
                        queue_wait_sec=st.queue_wait_sec,
                        bev_pt=bev_pt,
                        depth=p_depth,
                    )
                )

        return candidates

    def _cluster_anchor_chain(
        self,
        candidates: list[_QueueCandidate],
        anchor_px: tuple[int, int],
    ) -> list[list[_QueueCandidate]]:
        if not candidates:
            return []

        ax, ay = float(anchor_px[0]), float(anchor_px[1])
        anchor_bev = (
            _project_point_h(self._homography_mat, ax, ay)
            if self._homography_mat is not None
            else None
        )
        anchor_dists = []
        for c in candidates:
            if anchor_bev is not None and c.bev_pt is not None:
                anchor_dists.append(
                    math.hypot(c.bev_pt[0] - anchor_bev[0], c.bev_pt[1] - anchor_bev[1]) / 0.28
                )
            else:
                anchor_dists.append(
                    min(math.hypot(c.gx - ax, c.gy - ay), math.hypot(c.hx - ax, c.hy - ay))
                    / max(28.0, c.scale_h)
                )
        seeds = [i for i, d in enumerate(anchor_dists) if d <= _ANCHOR_SEED_DIST_BH]
        if not seeds:
            nearest_idx = min(range(len(candidates)), key=lambda i: anchor_dists[i])
            if anchor_dists[nearest_idx] <= _ANCHOR_FALLBACK_DIST_BH:
                seeds = [nearest_idx]
        if not seeds:
            return []

        # Directional Queue Corridor Pruning:
        # Cap maximum reach from checkout anchor (~3.2 body-heights) and prevent distant aisle jumps.
        max_anchor_reach = max(3.0, self.queue_distance_norm * 3.4)
        dist_mat, adj = _build_adj_matrix(candidates, self.queue_distance_norm)
        visited: set[int] = set(seeds)
        q: deque[int] = deque(seeds)
        while q:
            u = q.popleft()
            for v in adj[u]:
                if v not in visited and anchor_dists[v] <= max_anchor_reach:
                    visited.add(v)
                    q.append(v)

        head_idx = min(visited, key=lambda i: (anchor_dists[i], -candidates[i].queue_wait_sec))
        tie_key = {i: anchor_dists[i] for i in visited}
        raw_ordered = _order_greedy_polyline(list(visited), head_idx, dist_mat, tie_key)

        # Prune any trailing jump whose direct step exceeds 1.15 * queue_distance_norm or U-turns >115 deg
        pruned: list[int] = [raw_ordered[0]]
        for idx in raw_ordered[1:]:
            prev_i = pruned[-1]
            step_d = float(dist_mat[prev_i, idx])
            if step_d > self.queue_distance_norm * 1.15:
                continue
            if len(pruned) >= 2 and step_d > 0.65:
                p0, p1, p2 = candidates[pruned[-2]], candidates[prev_i], candidates[idx]
                v1x, v1y = p1.gx - p0.gx, p1.gy - p0.gy
                v2x, v2y = p2.gx - p1.gx, p2.gy - p1.gy
                n1, n2 = math.hypot(v1x, v1y), math.hypot(v2x, v2y)
                if n1 > 8.0 and n2 > 8.0:
                    cos_a = (v1x * v2x + v1y * v2y) / (n1 * n2)
                    if cos_a < -0.42:
                        continue
            pruned.append(idx)

        return [[candidates[i] for i in pruned]]

    def _cluster_auto_dbscan(
        self, candidates: list[_QueueCandidate]
    ) -> list[list[_QueueCandidate]]:
        n = len(candidates)
        if n < 2:
            return []

        dist_mat, adj = _build_adj_matrix(candidates, self.queue_distance_norm)
        visited = [False] * n
        clusters: list[list[int]] = []

        for i in range(n):
            if visited[i] or not adj[i]:
                continue
            comp: list[int] = []
            q: deque[int] = deque([i])
            visited[i] = True
            while q:
                u = q.popleft()
                comp.append(u)
                for v in adj[u]:
                    if not visited[v]:
                        visited[v] = True
                        q.append(v)
            if len(comp) >= 2:
                clusters.append(comp)

        chains: list[list[_QueueCandidate]] = []
        for comp in clusters:
            min_deg = min(len(adj[i]) for i in comp)
            endpoints = [i for i in comp if len(adj[i]) == min_deg]
            start_idx = max(
                endpoints,
                key=lambda i: (
                    candidates[i].queue_wait_sec,
                    candidates[i].slow_sec,
                    candidates[i].hy,
                    -candidates[i].hx,
                ),
            )
            ordered = _order_greedy_polyline(comp, start_idx, dist_mat)
            chains.append([candidates[i] for i in ordered])

        chains.sort(
            key=lambda ch: (len(ch), max(c.queue_wait_sec for c in ch)),
            reverse=True,
        )
        return chains

    def _check_abandonments(self, frame_idx: int, queued_ids: set[int]) -> None:
        unseen_limit = max(3.0, self.vacate_debounce_sec)
        for tid, st in self._tracks.items():
            if st.abandoned_counted or not st.ever_in_queue or tid in queued_ids:
                continue
            if st.last_in_queue_frame < 0:
                continue
            out_sec = (frame_idx - st.last_in_queue_frame) * self.sec_per_step
            if out_sec < unseen_limit:
                continue
            if st.queue_wait_sec >= self.queue_abandon_min_sec and (
                st.head_of_line_sec < _HEAD_OF_LINE_SERVED_SEC or st.last_queue_rank > 0
            ):
                st.abandoned_counted = True
                self._abandoned_count += 1

    def draw_hud(
        self,
        frame: np.ndarray,
        step_info: dict[str, Any],
        clean_mode: bool = True,
    ) -> None:
        """Render clean checkout pin, queue polylines, head rings, wait pills, and chain badge."""
        if not step_info.get("enabled", False):
            return

        anchor_px = step_info.get("checkout_anchor_px")
        if anchor_px is not None:
            ax, ay = int(anchor_px[0]), int(anchor_px[1])
            cv2.circle(frame, (ax, ay), 9, _ANCHOR_AMBER_BGR, 1, cv2.LINE_AA)
            cv2.circle(frame, (ax, ay), 4, _ANCHOR_AMBER_BGR, -1, cv2.LINE_AA)
            _draw_pill(
                frame,
                "KASA",
                ax + 12,
                ay - 10,
                frame_w=self.frame_w,
                frame_h=self.frame_h,
                border_bgr=_ANCHOR_AMBER_BGR,
                text_bgr=_ANCHOR_AMBER_BGR,
                font_scale=0.38,
            )

        chains: list[list[dict[str, Any]]] = step_info.get("chains", [])
        for chain in chains:
            if not chain:
                continue
            chain_alert = any(bool(n.get("alert")) for n in chain)
            line_bgr = _QUEUE_ALERT_BGR if chain_alert else _QUEUE_ORANGE_BGR

            if len(chain) >= 2:
                pts = np.array(
                    [[int(n["hx"]), int(n["hy"])] for n in chain],
                    dtype=np.int32,
                )
                cv2.polylines(
                    frame, [pts], isClosed=False, color=line_bgr, thickness=2, lineType=cv2.LINE_AA
                )

            for idx, node in enumerate(chain):
                hx, hy = int(node["hx"]), int(node["hy"])
                raw_hr = int(node.get("hr", 10))
                r = max(7, min(14, raw_hr // 2)) if clean_mode else max(10, raw_hr)
                node_bgr = _QUEUE_ALERT_BGR if node.get("alert") else _QUEUE_ORANGE_BGR
                cv2.circle(frame, (hx, hy), r, node_bgr, 2, cv2.LINE_AA)
                if clean_mode:
                    cv2.circle(frame, (hx, hy), 3, node_bgr, -1, cv2.LINE_AA)
                wait_sec = float(node.get("wait_sec", 0.0))
                if (not clean_mode) or idx == 0 or wait_sec >= 5.0:
                    wait_txt = format_timestamp_mmss(wait_sec)
                    pill_txt = wait_txt if clean_mode else f"#{node['tid']} {wait_txt}"
                    _draw_pill(
                        frame,
                        pill_txt,
                        hx - 18,
                        hy - r - 20,
                        frame_w=self.frame_w,
                        frame_h=self.frame_h,
                        border_bgr=node_bgr,
                        text_bgr=_TEXT_LIGHT_BGR,
                        font_scale=0.35,
                    )

            head = chain[0]
            avg_w = sum(float(n.get("wait_sec", 0.0)) for n in chain) / len(chain)
            badge_txt = f"KUYRUK: {len(chain)} kisi | Ort {format_timestamp_mmss(avg_w)}"
            head_r = max(7, min(14, int(head.get("hr", 10)) // 2)) if clean_mode else max(10, int(head.get("hr", 10)))
            _draw_pill(
                frame,
                badge_txt,
                int(head["hx"]) - 30,
                int(head["hy"]) - head_r - 44,
                frame_w=self.frame_w,
                frame_h=self.frame_h,
                border_bgr=line_bgr,
                text_bgr=line_bgr,
                font_scale=0.40,
            )

    def build_summary(self) -> dict[str, Any]:
        """Return JSON-serializable summary of dynamic queue analytics for API & reports."""
        waits = [
            st.queue_wait_sec
            for st in self._tracks.values()
            if st.ever_in_queue and st.queue_wait_sec > 0.0
        ]
        avg_q_len = (
            round(self._queue_length_sum / float(self._steps), 2) if self._steps > 0 else 0.0
        )
        max_w = round(max(waits), 1) if waits else 0.0
        if self._peak_queue_length >= 8 or max_w >= self.queue_wait_alert_sec * 1.8:
            rec_checkouts = 3
        elif self._peak_queue_length >= 4 or max_w >= self.queue_wait_alert_sec:
            rec_checkouts = 2
        else:
            rec_checkouts = 1
        bottleneck = rec_checkouts >= 2
        bottleneck_msg = (
            f"Darbogaz uyarisi: {rec_checkouts}. Kasayi Acin! (Maks kuyruk: {self._peak_queue_length} kisi)"
            if bottleneck
            else "Kasa akisi dengeli (1 kasa yeterli)."
        )
        return {
            "enabled": self.dynamic_queue_enabled,
            "mode": self.active_mode,
            "peak_queue_length": self._peak_queue_length,
            "avg_queue_length": avg_q_len,
            "current_queue_length": self._current_queue_length,
            "avg_wait_sec": round(sum(waits) / len(waits), 1) if waits else 0.0,
            "max_wait_sec": max_w,
            "abandoned_count": self._abandoned_count,
            "checkout_anchor": (
                list(self.checkout_anchor) if self.checkout_anchor is not None else None
            ),
            "queue_distance_norm": round(self.queue_distance_norm, 3),
            "alerts_triggered": self._alerts_triggered,
            "recommended_open_checkouts": rec_checkouts,
            "bottleneck_alert": bottleneck,
            "bottleneck_message": bottleneck_msg,
            "active_chains_norm": (
                self._last_chains_norm if self._last_chains_norm else self._peak_chains_norm
            ),
        }
