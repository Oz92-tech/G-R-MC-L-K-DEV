"""Deterministic 2-point oriented Door Line Crossing counter (In / Out / Net)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np


@dataclass(slots=True)
class _AnchorTrail:
    last_pt: tuple[float, float]
    last_nonzero_pt: tuple[float, float]
    last_nonzero_side: float


@dataclass(slots=True)
class _TrackAnchorState:
    upper: _AnchorTrail
    head: _AnchorTrail
    foot: _AnchorTrail
    seen_frames: int
    last_cross_sec: float
    last_cross_side: float


def _signed_left_side(
    start: tuple[float, float],
    end: tuple[float, float],
    pt: tuple[float, float],
) -> float:
    """Positive on the left-hand normal (dy, -dx) of start->end in image coords (+y down)."""
    dx = end[0] - start[0]
    dy = end[1] - start[1]
    return dy * (pt[0] - start[0]) - dx * (pt[1] - start[1])


def _segments_intersect(
    a: tuple[float, float],
    b: tuple[float, float],
    c: tuple[float, float],
    d: tuple[float, float],
) -> bool:
    """Return True if closed segment a-b intersects closed segment c-d."""
    eps = 1e-6
    if (
        max(a[0], b[0]) + eps < min(c[0], d[0])
        or max(c[0], d[0]) + eps < min(a[0], b[0])
        or max(a[1], b[1]) + eps < min(c[1], d[1])
        or max(c[1], d[1]) + eps < min(a[1], b[1])
    ):
        return False

    o1 = _signed_left_side(a, b, c)
    o2 = _signed_left_side(a, b, d)
    o3 = _signed_left_side(c, d, a)
    o4 = _signed_left_side(c, d, b)
    return (o1 * o2 <= eps) and (o3 * o4 <= eps)


def _hex_to_bgr(hex_color: str) -> tuple[int, int, int]:
    h = hex_color.lstrip("#")
    return (int(h[4:6], 16), int(h[2:4], 16), int(h[0:2], 16))


class DoorLineCounter:
    """Counts customer entries and exits across a calibrated 2-point door line."""

    def __init__(
        self,
        door_line_cfg: dict[str, Any] | None,
        frame_w: int,
        frame_h: int,
        cooldown_sec: float = 1.4,
        min_confirm_frames: int = 2,
    ) -> None:
        self.frame_w = max(1, frame_w)
        self.frame_h = max(1, frame_h)
        self.cooldown_sec = max(0.2, cooldown_sec)
        self.min_confirm_frames = max(1, min_confirm_frames)

        self.enabled = False
        self.name = "Giris Kapisi"
        self.in_direction = "left"
        self.color_hex = "#f59e0b"
        self.start_px: tuple[float, float] = (0.0, 0.0)
        self.end_px: tuple[float, float] = (0.0, 0.0)
        self._ext_start_px: tuple[float, float] = (0.0, 0.0)
        self._ext_end_px: tuple[float, float] = (0.0, 0.0)

        self.entries = 0
        self.exits = 0
        self._states: dict[int, _TrackAnchorState] = {}
        self.configure(door_line_cfg)

    def configure(self, door_line_cfg: dict[str, Any] | None) -> None:
        """Apply or hot-reload normalized door line coordinates without losing totals."""
        if not door_line_cfg or not door_line_cfg.get("enabled", True):
            self.enabled = False
            self._states.clear()
            return
        start = door_line_cfg.get("start")
        end = door_line_cfg.get("end")
        if not start or not end or len(start) != 2 or len(end) != 2:
            self.enabled = False
            return

        self.enabled = True
        self.name = str(door_line_cfg.get("name") or "Giris Kapisi")
        self.in_direction = (
            "right" if door_line_cfg.get("in_direction") == "right" else "left"
        )
        self.color_hex = str(door_line_cfg.get("color_hex") or "#f59e0b")
        self.start_px = (float(start[0]) * self.frame_w, float(start[1]) * self.frame_h)
        self.end_px = (float(end[0]) * self.frame_w, float(end[1]) * self.frame_h)
        dx = self.end_px[0] - self.start_px[0]
        dy = self.end_px[1] - self.start_px[1]
        # Extend effective segment by 20% at both ends so doorframe/edge crossings are not clipped.
        self._ext_start_px = (self.start_px[0] - 0.20 * dx, self.start_px[1] - 0.20 * dy)
        self._ext_end_px = (self.end_px[0] + 0.20 * dx, self.end_px[1] + 0.20 * dy)
        self._line_len_px = max(1.0, math.hypot(dx, dy))
        self._states.clear()

    def reset(self) -> None:
        self.entries = 0
        self.exits = 0
        self._states.clear()

    def _anchor_crossed(
        self,
        trail: _AnchorTrail,
        curr_pt: tuple[float, float],
        curr_side: float,
        eps: float,
    ) -> bool:
        prev_side = trail.last_nonzero_side
        return (
            abs(prev_side) > eps
            and abs(curr_side) > eps
            and (prev_side * curr_side) < 0.0
            and _segments_intersect(
                trail.last_nonzero_pt, curr_pt, self._ext_start_px, self._ext_end_px
            )
        )

    def update(
        self,
        person_xyxy: np.ndarray,
        tracker_ids: np.ndarray,
        excluded_ids: set[int],
        t_sec: float,
    ) -> dict[str, Any]:
        """Advance crossing state for all non-excluded tracks on the current frame."""
        if not self.enabled or len(person_xyxy) == 0:
            return self.summary()

        # Deadband of 2.5 px perpendicular to the door line prevents single-pixel jitter double-counts.
        eps = 2.5 * getattr(self, "_line_len_px", 1.0)
        for box, raw_tid in zip(person_xyxy, tracker_ids):
            tid = int(raw_tid)
            if tid in excluded_ids:
                self._states.pop(tid, None)
                continue

            cx = float((box[0] + box[2]) * 0.5)
            bh = max(1.0, float(box[3]) - float(box[1]))
            head_pt = (cx, float(box[1]) + 0.18 * bh)
            upper_pt = (cx, float(box[1]) + 0.45 * bh)
            foot_pt = (cx, float(box[3]) - 0.04 * bh)
            head_side = _signed_left_side(self.start_px, self.end_px, head_pt)
            upper_side = _signed_left_side(self.start_px, self.end_px, upper_pt)
            foot_side = _signed_left_side(self.start_px, self.end_px, foot_pt)
            state = self._states.get(tid)

            if state is None:
                self._states[tid] = _TrackAnchorState(
                    upper=_AnchorTrail(
                        last_pt=upper_pt,
                        last_nonzero_pt=upper_pt,
                        last_nonzero_side=upper_side if abs(upper_side) > eps else 0.0,
                    ),
                    head=_AnchorTrail(
                        last_pt=head_pt,
                        last_nonzero_pt=head_pt,
                        last_nonzero_side=head_side if abs(head_side) > eps else 0.0,
                    ),
                    foot=_AnchorTrail(
                        last_pt=foot_pt,
                        last_nonzero_pt=foot_pt,
                        last_nonzero_side=foot_side if abs(foot_side) > eps else 0.0,
                    ),
                    seen_frames=1,
                    last_cross_sec=-999.0,
                    last_cross_side=0.0,
                )
                continue

            state.seen_frames += 1
            in_cooldown = (t_sec - state.last_cross_sec) < self.cooldown_sec
            can_cross = (not in_cooldown) and (state.seen_frames >= self.min_confirm_frames)

            crossed_side: float | None = None
            crossed_prev: float = 0.0
            # Check torso (upper), head (occlusion-robust for children/doorframes), then foot.
            for trail, pt, side in (
                (state.upper, upper_pt, upper_side),
                (state.head, head_pt, head_side),
                (state.foot, foot_pt, foot_side),
            ):
                if (
                    can_cross
                    and (state.last_cross_side == 0.0 or (state.last_cross_side * side) < 0.0)
                    and self._anchor_crossed(trail, pt, side, eps)
                ):
                    crossed_prev = trail.last_nonzero_side
                    crossed_side = side
                    break

            if crossed_side is not None:
                entered_left = crossed_prev < 0.0 < crossed_side
                is_entry = (
                    entered_left if self.in_direction == "left" else (not entered_left)
                )
                if is_entry:
                    self.entries += 1
                else:
                    self.exits += 1
                state.last_cross_sec = t_sec
                state.last_cross_side = 1.0 if crossed_side > 0.0 else -1.0
                for trail, pt, side in (
                    (state.upper, upper_pt, upper_side),
                    (state.head, head_pt, head_side),
                    (state.foot, foot_pt, foot_side),
                ):
                    trail.last_nonzero_side = side if abs(side) > eps else crossed_side
                    trail.last_nonzero_pt = pt
            elif not in_cooldown:
                for trail, pt, side in (
                    (state.upper, upper_pt, upper_side),
                    (state.head, head_pt, head_side),
                    (state.foot, foot_pt, foot_side),
                ):
                    if abs(side) > eps:
                        trail.last_nonzero_side = side
                        trail.last_nonzero_pt = pt

            state.upper.last_pt = upper_pt
            state.head.last_pt = head_pt
            state.foot.last_pt = foot_pt

        return self.summary()

    def draw_hud(self, frame: np.ndarray) -> None:
        """Draw door line, directional IN arrow, and live In/Out counter onto frame."""
        if not self.enabled:
            return
        p1 = (round(self.start_px[0]), round(self.start_px[1]))
        p2 = (round(self.end_px[0]), round(self.end_px[1]))
        bgr = _hex_to_bgr(self.color_hex)
        cv2.line(frame, p1, p2, bgr, 3, cv2.LINE_AA)
        cv2.circle(frame, p1, 5, (255, 255, 255), -1)
        cv2.circle(frame, p2, 5, (255, 255, 255), -1)

        dx = self.end_px[0] - self.start_px[0]
        dy = self.end_px[1] - self.start_px[1]
        length = max(1.0, math.hypot(dx, dy))
        nx, ny = dy / length, -dx / length
        if self.in_direction == "right":
            nx, ny = -nx, -ny

        mx = round((self.start_px[0] + self.end_px[0]) * 0.5)
        my = round((self.start_px[1] + self.end_px[1]) * 0.5)
        tip = (round(mx + nx * 28.0), round(my + ny * 28.0))
        cv2.arrowedLine(frame, (mx, my), tip, (80, 220, 100), 2, cv2.LINE_AA, tipLength=0.35)

        label = f"{self.name} | Giren: {self.entries} | Cikan: {self.exits}"
        (tw, th), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.46, 1)
        lx = max(8, min(self.frame_w - tw - 12, mx - tw // 2))
        ly = max(56, min(self.frame_h - baseline - 8, my - 12))
        cv2.rectangle(
            frame,
            (lx - 6, ly - th - 5),
            (lx + tw + 6, ly + baseline + 4),
            (15, 23, 42),
            -1,
        )
        cv2.putText(
            frame,
            label,
            (lx, ly),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.46,
            (251, 191, 36),
            1,
            cv2.LINE_AA,
        )

    def summary(self) -> dict[str, Any]:
        return {
            "enabled": self.enabled,
            "name": self.name,
            "entries": self.entries,
            "exits": self.exits,
            "net_inside": max(0, self.entries - self.exits),
        }
