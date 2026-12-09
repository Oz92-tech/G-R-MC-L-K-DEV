"""Unit tests for V3 Lean CV upgrades:
- DynamicQueueTracker (auto_dbscan curved queue, anchor_chain L-shape, perspective scaling, abandonment & alert, HUD)
- Auto-zone discovery (median background, cafe tables + chairs + static staff, market checkout anchor + exclusion + door line)
- Head-anchor tracking box derivation and 1-to-1 head-to-body matching under heavy crowd overlap
"""

from __future__ import annotations

import numpy as np
import pytest
from pydantic import ValidationError

from backend.schemas import (
    AnalyticsSettings,
    DoorLineConfig,
    UpdateZonesRequest,
    ZoneConfig,
)
from cv_engine.auto_zones import build_median_background, propose_zones_from_detections
from cv_engine.cafe_mode import CafeModeTracker
from cv_engine.dynamic_queue import DynamicQueueTracker
from cv_engine.line_counter import DoorLineCounter
from cv_engine.pipeline_core import (
    _body_to_head_boxes,
    _body_to_track_boxes,
    _match_tracked_heads_to_bodies,
)


def _person_box_from_head(hx: float, hy: float, bh: float, bw_ratio: float = 0.36) -> list[float]:
    """Build a synthetic [x1, y1, x2, y2] body box whose head center sits at (hx, hy)."""
    bw = bh * bw_ratio
    hh = max(8.0, bh * 0.24)
    y1 = hy - 0.5 * hh
    return [hx - 0.5 * bw, y1, hx + 0.5 * bw, y1 + bh]


def test_dynamic_queue_auto_dbscan_curves_right_and_ignores_walkers():
    tracker = DynamicQueueTracker(
        frame_w=960,
        frame_h=540,
        sec_per_step=1.0,
        settings={
            "dynamic_queue_enabled": True,
            "queue_distance_norm": 0.90,
            "checkout_anchor": None,
            "browse_min_sec": 3.0,
            "browse_max_speed_norm": 0.08,
        },
    )

    # 4 slow people curving to the right (bh=160 -> spacing ~110px -> d_norm ~= 0.69 <= 0.90)
    queue_heads = [
        (220.0, 260.0),
        (220.0, 155.0),
        (320.0, 130.0),
        (425.0, 130.0),
    ]
    queue_ids = [10, 11, 12, 13]

    step_info = {}
    for f in range(6):
        bodies = [
            _person_box_from_head(hx + (f % 2) * 2.0, hy, bh=160.0)
            for hx, hy in queue_heads
        ]
        # 2 brisk walkers passing by quickly (120px/s -> 0.75 body-heights/sec > 0.45)
        w1_x = 120.0 + f * 125.0
        w2_x = 850.0 - f * 130.0
        bodies.append(_person_box_from_head(w1_x, 380.0, bh=160.0))
        bodies.append(_person_box_from_head(w2_x, 100.0, bh=160.0))

        body_arr = np.asarray(bodies, dtype=np.float32)
        head_arr = _body_to_head_boxes(body_arr)
        id_arr = np.asarray([*queue_ids, 90, 91], dtype=int)
        step_info = tracker.update(f, body_arr, head_arr, id_arr)

    assert step_info["mode"] == "auto_dbscan"
    assert step_info["active_queue_count"] == 4
    assert step_info["queued_ids"] == {10, 11, 12, 13}
    assert 90 not in step_info["queued_ids"]
    assert 91 not in step_info["queued_ids"]
    assert len(step_info["chains"]) == 1
    assert len(step_info["chains"][0]) == 4

    # Draw HUD in both clean and debug mode without errors
    canvas = np.zeros((540, 960, 3), dtype=np.uint8)
    tracker.draw_hud(canvas, step_info, clean_mode=True)
    tracker.draw_hud(canvas, step_info, clean_mode=False)
    assert int(canvas.sum()) > 0


def test_dynamic_queue_anchor_chain_follows_L_shape_queue():
    tracker = DynamicQueueTracker(
        frame_w=1000,
        frame_h=600,
        sec_per_step=1.0,
        settings={
            "dynamic_queue_enabled": True,
            "queue_distance_norm": 0.90,
            "checkout_anchor": [0.20, 0.50],  # pixel (200, 300)
            "browse_min_sec": 2.0,
        },
    )

    # 3 slow people forming an L-shape bending right from checkout anchor (200, 300)
    # bh=150 -> person 1 near anchor (240, 300), person 2 down-back (240, 410), person 3 right (355, 410)
    # Pair distances: d(1,2)=110/150=0.73, d(2,3)=115/150=0.77; plus 1 distant bystander at (820, 200)
    l_heads = [
        (240.0, 300.0),  # tid 1 (head at checkout)
        (240.0, 410.0),  # tid 2 (middle bend)
        (355.0, 410.0),  # tid 3 (tail bending right)
        (820.0, 200.0),  # tid 99 (isolated bystander far from queue)
    ]
    tids = np.array([1, 2, 3, 99], dtype=int)

    step_info = {}
    for f in range(5):
        body_arr = np.asarray(
            [_person_box_from_head(hx, hy, bh=150.0) for hx, hy in l_heads],
            dtype=np.float32,
        )
        head_arr = _body_to_head_boxes(body_arr)
        step_info = tracker.update(f, body_arr, head_arr, tids)

    assert step_info["mode"] == "anchor_chain"
    assert step_info["checkout_anchor_px"] == (200, 300)
    assert step_info["active_queue_count"] == 3
    assert len(step_info["chains"]) == 1
    ordered_tids = [node["tid"] for node in step_info["chains"][0]]
    assert ordered_tids == [1, 2, 3]
    assert 99 not in step_info["queued_ids"]


def test_dynamic_queue_perspective_scaling():
    tracker = DynamicQueueTracker(
        frame_w=960,
        frame_h=540,
        sec_per_step=1.0,
        settings={
            "queue_distance_norm": 0.90,
            "checkout_anchor": None,
            "browse_min_sec": 2.0,
        },
    )

    # Foreground pair: height=200px, 160px apart -> d_norm = 160 / 200 = 0.80 <= 0.90
    # Background pair: height=70px, 56px apart -> d_norm = 56 / 70 = 0.80 <= 0.90
    # Far apart from each other so they form 2 distinct perspective-consistent chains
    bodies = np.asarray(
        [
            _person_box_from_head(200.0, 340.0, bh=200.0),
            _person_box_from_head(360.0, 340.0, bh=200.0),
            _person_box_from_head(700.0, 120.0, bh=70.0),
            _person_box_from_head(756.0, 120.0, bh=70.0),
        ],
        dtype=np.float32,
    )
    heads = _body_to_head_boxes(bodies)
    tids = np.array([1, 2, 3, 4], dtype=int)

    step_info = {}
    for f in range(4):
        step_info = tracker.update(f, bodies, heads, tids)

    assert step_info["active_queue_count"] == 4
    assert len(step_info["chains"]) == 2
    cluster_sets = [frozenset(n["tid"] for n in ch) for ch in step_info["chains"]]
    assert frozenset({1, 2}) in cluster_sets
    assert frozenset({3, 4}) in cluster_sets


def test_dynamic_queue_abandonment_and_alert():
    tracker = DynamicQueueTracker(
        frame_w=1000,
        frame_h=600,
        sec_per_step=1.0,
        settings={
            "checkout_anchor": [0.20, 0.50],
            "queue_distance_norm": 0.90,
            "browse_min_sec": 2.0,
            "queue_abandon_min_sec": 4.0,
            "queue_wait_alert_sec": 6.0,
            "vacate_debounce_sec": 3.0,
        },
    )

    # Person 1 sits at head-of-line (rank 0), Person 2 sits at tail (rank 1)
    p1_box = _person_box_from_head(230.0, 300.0, bh=150.0)
    p2_box = _person_box_from_head(340.0, 300.0, bh=150.0)

    # Frames 0..7 (8 frames): slow_sec locks in at f=1 (2s), queued from f=1..7 -> 7s wait!
    # Both exceed queue_abandon_min_sec=4s and queue_wait_alert_sec=6s.
    step_info = {}
    for f in range(8):
        bodies = np.asarray([p1_box, p2_box], dtype=np.float32)
        heads = _body_to_head_boxes(bodies)
        step_info = tracker.update(f, bodies, heads, np.array([1, 2], dtype=int))

    assert step_info["alert_active"] is True
    assert len(tracker.alerts) >= 1
    assert tracker.alerts[0]["category"] == "Dinamik Kuyruk"

    # Both leave after frame 7:
    # - Person 1 was rank 0 for 7s (>= 3s) -> served, NOT abandoned!
    # - Person 2 was rank 1 (tail) for 7s (>= 4s) and never rank 0 -> ABANDONED!
    empty_b = np.zeros((0, 4), dtype=np.float32)
    empty_id = np.zeros((0,), dtype=int)
    for f in range(8, 13):
        step_info = tracker.update(f, empty_b, empty_b, empty_id)

    assert step_info["abandoned_count"] == 1
    summary = tracker.build_summary()
    assert summary["abandoned_count"] == 1
    assert summary["peak_queue_length"] == 2
    assert summary["alerts_triggered"] >= 1
    assert summary["max_wait_sec"] >= 6.0


def test_auto_zones_cafe_tables_and_staff_proposal():
    # Verify median background removes transient foreground noise
    bg_clean = np.full((120, 160, 3), 80, dtype=np.uint8)
    noisy = bg_clean.copy()
    noisy[20:60, 20:60] = 250
    med = build_median_background([bg_clean, bg_clean, noisy])
    assert int(med[40, 40, 0]) == 80

    # Synthetic median_bg detections: 3 dining tables (60) + 6 chairs (56) + 1 static staff person (0)
    bg_xyxy = np.asarray(
        [
            [120.0, 200.0, 260.0, 310.0],  # table 1
            [400.0, 200.0, 540.0, 310.0],  # table 2
            [680.0, 200.0, 820.0, 310.0],  # table 3
            [100.0, 220.0, 140.0, 290.0],  # chair 1
            [240.0, 220.0, 280.0, 290.0],  # chair 2
            [380.0, 220.0, 420.0, 290.0],  # chair 3
            [520.0, 220.0, 560.0, 290.0],  # chair 4
            [660.0, 220.0, 700.0, 290.0],  # chair 5
            [800.0, 220.0, 840.0, 290.0],  # chair 6
            [40.0, 50.0, 110.0, 170.0],    # persistent bar staff
        ],
        dtype=np.float32,
    )
    bg_conf = np.array([0.88, 0.85, 0.84, 0.7, 0.7, 0.7, 0.7, 0.7, 0.7, 0.82], dtype=np.float32)
    bg_cls = np.array([60, 60, 60, 56, 56, 56, 56, 56, 56, 0], dtype=np.int32)

    # Bar staff stays in same spot in 8/10 sampled frames; customers enter from bottom border
    sample_person_frames = []
    for f in range(10):
        boxes = [[42.0, 52.0, 108.0, 168.0]] if f < 8 else []
        if f in (1, 3, 5, 7):
            boxes.append([440.0, 390.0, 510.0, 525.0])  # bottom border entry
        sample_person_frames.append(
            np.asarray(boxes, dtype=np.float32) if boxes else np.zeros((0, 4), dtype=np.float32)
        )

    res = propose_zones_from_detections(
        mode="cafe",
        frame_w=960,
        frame_h=540,
        bg_xyxy=bg_xyxy,
        bg_conf=bg_conf,
        bg_cls=bg_cls,
        sample_person_frames=sample_person_frames,
        sampled_frames=20,
    )

    assert res["mode"] == "cafe"
    assert res["checkout_anchor"] is None
    assert res["stats"]["tables_found"] == 3
    assert res["stats"]["chairs_found"] == 6
    assert res["stats"]["static_staff_found"] == 1

    tables = [z for z in res["zones"] if z["zone_type"] == "table"]
    exclusions = [z for z in res["zones"] if z["zone_type"] == "exclusion"]
    assert len(tables) == 3
    assert len(exclusions) == 1

    # Strict Pydantic schema validation (must pass UpdateZonesRequest cleanly)
    req = UpdateZonesRequest(
        zones=[ZoneConfig.model_validate(z) for z in res["zones"]],
        mode="cafe",
        door_line=DoorLineConfig.model_validate(res["door_line"]) if res["door_line"] else None,
    )
    assert len(req.zones) == 4
    assert res["door_line"] is not None


def test_auto_zones_market_checkout_anchor_and_exclusion():
    # Persistent cashier on left side of frame + moving customers in aisle on right
    cashier_box = np.array([[60.0, 210.0, 150.0, 390.0]], dtype=np.float32)
    bg_conf = np.array([0.85], dtype=np.float32)
    bg_cls = np.array([0], dtype=np.int32)

    sample_person_frames = []
    for f in range(10):
        cust_x = 320.0 + f * 50.0
        sample_person_frames.append(
            np.asarray(
                [
                    [62.0, 212.0, 148.0, 388.0],  # persistent cashier
                    [cust_x, 240.0, cust_x + 70.0, 440.0],  # moving shopper
                ],
                dtype=np.float32,
            )
        )

    res = propose_zones_from_detections(
        mode="market",
        frame_w=960,
        frame_h=540,
        bg_xyxy=cashier_box,
        bg_conf=bg_conf,
        bg_cls=bg_cls,
        sample_person_frames=sample_person_frames,
        sampled_frames=16,
    )

    assert res["mode"] == "market"
    assert res["checkout_anchor"] is not None
    ax, ay = res["checkout_anchor"]
    # Cashier is on the left (~0.06..0.16), so customer-facing anchor must shift to the right of cashier
    assert 0.16 <= ax <= 0.40
    assert 0.30 <= ay <= 0.80

    exclusions = [z for z in res["zones"] if z["zone_type"] == "exclusion"]
    markets = [z for z in res["zones"] if z["zone_type"] == "market"]
    assert len(exclusions) == 1
    assert len(markets) == 1

    req = UpdateZonesRequest(
        zones=[ZoneConfig.model_validate(z) for z in res["zones"]],
        mode="market",
    )
    assert len(req.zones) == 2


def test_head_anchor_matching_reduces_overlap():
    # Two closely standing people whose full-body boxes overlap heavily (>45% IoU),
    # while their head-shoulder boxes are clearly separated!
    det_bodies = np.asarray(
        [
            [200.0, 120.0, 310.0, 400.0],  # Person A (front-left)
            [245.0, 100.0, 355.0, 380.0],  # Person B (standing closely behind-right)
        ],
        dtype=np.float32,
    )
    det_heads = _body_to_head_boxes(det_bodies)
    assert det_heads.shape == (2, 4)

    # Verify head boxes are significantly smaller and do not heavily overlap like body boxes
    body_ix = max(0.0, min(det_bodies[0, 2], det_bodies[1, 2]) - max(det_bodies[0, 0], det_bodies[1, 0]))
    body_iy = max(0.0, min(det_bodies[0, 3], det_bodies[1, 3]) - max(det_bodies[0, 1], det_bodies[1, 1]))
    body_inter = body_ix * body_iy

    head_ix = max(0.0, min(det_heads[0, 2], det_heads[1, 2]) - max(det_heads[0, 0], det_heads[1, 0]))
    head_iy = max(0.0, min(det_heads[0, 3], det_heads[1, 3]) - max(det_heads[0, 1], det_heads[1, 1]))
    head_inter = head_ix * head_iy
    assert head_inter < body_inter * 0.15

    # Simulate Kalman-predicted tracked heads in reversed order with slight jitter (+2px)
    tracked_heads = np.asarray(
        [
            det_heads[1] + np.array([2.0, -1.0, 2.0, -1.0], dtype=np.float32),
            det_heads[0] + np.array([-2.0, 1.0, -2.0, 1.0], dtype=np.float32),
        ],
        dtype=np.float32,
    )
    matched_bodies = _match_tracked_heads_to_bodies(
        tracked_heads, det_heads, det_bodies, frame_shape=(540, 960)
    )
    assert matched_bodies.shape == (2, 4)
    np.testing.assert_allclose(matched_bodies[0], det_bodies[1])
    np.testing.assert_allclose(matched_bodies[1], det_bodies[0])

    # Unmatched tracked head falls back cleanly to proportional body reconstruction
    lone_head = np.array([[600.0, 100.0, 650.0, 148.0]], dtype=np.float32)
    reconstructed = _match_tracked_heads_to_bodies(
        lone_head, np.zeros((0, 4), dtype=np.float32), np.zeros((0, 4), dtype=np.float32), frame_shape=(540, 960)
    )
    assert reconstructed.shape == (1, 4)
    assert reconstructed[0, 3] > reconstructed[0, 1] + 150.0

    # Upper-body tracking boxes stay wide/tall enough for stable ByteTrack IoU across motion
    track_boxes = _body_to_track_boxes(det_bodies)
    assert track_boxes.shape == (2, 4)
    assert float(track_boxes[0, 2] - track_boxes[0, 0]) >= 60.0
    assert float(track_boxes[0, 3] - track_boxes[0, 1]) >= 120.0


def test_auto_zones_cafe_merges_chairs_and_never_marks_seated_customer_as_staff():
    # Two adjacent tables with flanking chairs + a seated customer staying still at Table 1
    bg_xyxy = np.asarray(
        [
            [200.0, 220.0, 300.0, 310.0],  # Table 1 (tw=100, th=90)
            [520.0, 220.0, 620.0, 310.0],  # Table 2
            [140.0, 230.0, 195.0, 315.0],  # Chair left of Table 1
            [305.0, 230.0, 360.0, 315.0],  # Chair right of Table 1
            [460.0, 230.0, 515.0, 315.0],  # Chair left of Table 2
            [145.0, 195.0, 215.0, 310.0],  # Seated customer on Table 1's left chair (aspect=1.64, overlaps chair!)
            [525.0, 200.0, 610.0, 305.0],  # Seated customer hunched over Table 2 (aspect=1.24)
        ],
        dtype=np.float32,
    )
    bg_conf = np.array([0.88, 0.86, 0.72, 0.72, 0.70, 0.85, 0.82], dtype=np.float32)
    bg_cls = np.array([60, 60, 56, 56, 56, 0, 0], dtype=np.int32)

    # Both seated customers stay still in 10/10 frames
    sample_person_frames = [
        np.asarray([[146.0, 196.0, 214.0, 309.0], [526.0, 201.0, 609.0, 304.0]], dtype=np.float32)
        for _ in range(10)
    ]

    res = propose_zones_from_detections(
        mode="cafe",
        frame_w=960,
        frame_h=540,
        bg_xyxy=bg_xyxy,
        bg_conf=bg_conf,
        bg_cls=bg_cls,
        sample_person_frames=sample_person_frames,
        sampled_frames=20,
    )

    tables = [z for z in res["zones"] if z["zone_type"] == "table"]
    exclusions = [z for z in res["zones"] if z["zone_type"] == "exclusion"]
    assert len(tables) == 2
    # ZERO false Bar/Personel exclusion zones over seated customers!
    assert len(exclusions) == 0
    assert res["stats"]["static_staff_found"] == 0

    # Table 1 polygon must have expanded outward to include its left & right chairs (140..360 -> norm ~0.14..0.38)
    t1_xs = [pt[0] for pt in tables[0]["polygon"]]
    t2_xs = [pt[0] for pt in tables[1]["polygon"]]
    assert min(t1_xs) <= 155.0 / 960.0
    assert max(t1_xs) >= 350.0 / 960.0
    # Neighboring tables remain cleanly separated
    assert max(t1_xs) < min(t2_xs)


def test_table_occupancy_detects_seated_customer_whose_feet_are_outside_table_top():
    zones_cfg = [
        {
            "id": "table_1",
            "name": "Masa 1",
            "category": "Masa",
            "zone_type": "table",
            "color_hex": "#10b981",
            "capacity_alert": 4,
            "polygon": [[0.20, 0.30], [0.42, 0.30], [0.42, 0.56], [0.20, 0.56]],
        },
        {
            "id": "table_2",
            "name": "Masa 2",
            "category": "Masa",
            "zone_type": "table",
            "color_hex": "#06b6d4",
            "capacity_alert": 4,
            "polygon": [[0.46, 0.30], [0.68, 0.30], [0.68, 0.56], [0.46, 0.56]],
        },
    ]
    w, h = 1000, 600
    polys = [
        (z["id"], np.array([[int(p[0] * w), int(p[1] * h)] for p in z["polygon"]], dtype=np.int32))
        for z in zones_cfg
    ]
    tracker = CafeModeTracker(
        zones_cfg=zones_cfg,
        zone_polygons=polys,
        sec_per_step=1.0,
        occupy_debounce_sec=2.0,
        vacate_debounce_sec=3.0,
        frame_size=(w, h),
    )

    # Table 1 spans x=[200..420], y=[180..336].
    # Seated customer #10 has torso inside Table 1 (cx=310, torso_y=290), but feet hang OUTSIDE at y2=420!
    seated_box = [270.0, 160.0, 350.0, 420.0]
    # Fast passerby #20 sprints across Table 2 at 220px/s (0.22 norm/s > 0.14) -> must NOT occupy Table 2!
    for f in range(4):
        passer_x = 420.0 + f * 220.0
        boxes = np.asarray([seated_box, [passer_x, 180.0, passer_x + 60.0, 380.0]], dtype=np.float32)
        tids = np.array([10, 20], dtype=int)
        tracker.update(f, boxes, tids)

    summary = tracker.build_summary(total_frames=4)
    t1 = next(t for t in summary["tables"] if t["table_id"] == "table_1")
    t2 = next(t for t in summary["tables"] if t["table_id"] == "table_2")
    assert t1["status"] == "occupied"
    assert t1["current_customers"] == 1
    assert t2["status"] == "empty"
    assert t2["current_customers"] == 0


def test_door_line_counts_upper_body_crossing_and_line_touch_recovery():
    # Horizontal line at y=480 (0.8 * 600), from x=150 to x=850; left normal points UP (into room)
    cfg = {
        "enabled": True,
        "name": "Giris Kapisi",
        "start": [0.15, 0.80],
        "end": [0.85, 0.80],
        "in_direction": "left",
        "color_hex": "#f59e0b",
    }
    counter = DoorLineCounter(cfg, frame_w=1000, frame_h=600, cooldown_sec=2.0, min_confirm_frames=2)

    # Case 1: Person enters from bottom edge with clipped feet (y2 stays at 595 > 480!),
    # while upper-body anchor (y1 + 0.45 * bh) crosses UP from 505 -> 442!
    counter.update(np.array([[460, 430, 540, 595]], dtype=np.float32), np.array([1]), set(), t_sec=0.0)
    counter.update(np.array([[460, 320, 540, 595]], dtype=np.float32), np.array([1]), set(), t_sec=0.5)
    assert counter.entries == 1 and counter.exits == 0

    # Case 2: Track 2 lands EXACTLY ON the door line (upper_y == 480.0) on frame 2, then emerges above on frame 3
    # Frame 1: upper_y = 420 + 0.45*200 = 510 (below line)
    # Frame 2: upper_y = 390 + 0.45*200 = 480 (ON line!)
    # Frame 3: upper_y = 340 + 0.45*200 = 430 (above line!)
    counter.update(np.array([[280, 420, 360, 620]], dtype=np.float32), np.array([2]), set(), t_sec=1.0)
    counter.update(np.array([[280, 390, 360, 590]], dtype=np.float32), np.array([2]), set(), t_sec=1.5)
    counter.update(np.array([[280, 340, 360, 540]], dtype=np.float32), np.array([2]), set(), t_sec=2.0)
    assert counter.entries == 2 and counter.exits == 0

    # Case 3: Grazing doorpost within 12% endpoint tolerance (x=115, line starts at x=150, ext_start=66)
    counter.update(np.array([[85, 430, 145, 595]], dtype=np.float32), np.array([3]), set(), t_sec=3.0)
    counter.update(np.array([[85, 320, 145, 595]], dtype=np.float32), np.array([3]), set(), t_sec=3.5)
    assert counter.entries == 3 and counter.exits == 0


def test_auto_zones_door_line_skips_stationary_seated_border():
    # Fixed cafe view where seated patrons sit near the bottom & left borders across all frames
    # with NO genuine doorway motion -> door_line MUST be None!
    bg_xyxy = np.asarray(
        [
            [360.0, 370.0, 520.0, 470.0],  # Table near bottom
            [40.0, 240.0, 150.0, 340.0],   # Table near left border
        ],
        dtype=np.float32,
    )
    bg_conf = np.array([0.88, 0.85], dtype=np.float32)
    bg_cls = np.array([60, 60], dtype=np.int32)

    # Seated customers remain stationary at bottom border (y2=520) and left border (cx=85) for 10/10 frames
    sample_person_frames = [
        np.asarray(
            [
                [395.0, 385.0, 475.0, 520.0],  # seated at bottom table
                [50.0, 260.0, 120.0, 390.0],   # seated at left table
                [760.0, 395.0, 830.0, 525.0],  # stationary seated person near bottom border even without table
            ],
            dtype=np.float32,
        )
        for _ in range(10)
    ]

    res = propose_zones_from_detections(
        mode="cafe",
        frame_w=960,
        frame_h=540,
        bg_xyxy=bg_xyxy,
        bg_conf=bg_conf,
        bg_cls=bg_cls,
        sample_person_frames=sample_person_frames,
        sampled_frames=20,
    )

    assert res["stats"]["tables_found"] == 2
    assert res["door_line"] is None


def test_decaying_table_heatmap_survives_flickering_and_cools_on_vacate():
    zones_cfg = [
        {
            "id": "table_heat",
            "name": "Masa Isı",
            "category": "Oturma",
            "zone_type": "table",
            "color_hex": "#10b981",
            "capacity_alert": 6,
            "polygon": [[0.40, 0.30], [0.65, 0.30], [0.65, 0.55], [0.40, 0.55]],
        }
    ]
    poly = np.array([[384, 162], [624, 162], [624, 297], [384, 297]], dtype=np.int32)
    tracker = CafeModeTracker(
        zones_cfg=zones_cfg,
        zone_polygons=[("table_heat", poly)],
        sec_per_step=0.25,
        occupy_debounce_sec=1.5,
        vacate_debounce_sec=1.5,
        min_session_for_clean_sec=60.0,
        frame_size=(960, 540),
    )

    # Seated patron flickers: 3 frames visible, 1 frame missed (would reset occ_streak=0 before!)
    seated = np.array([[420.0, 150.0, 500.0, 290.0]], dtype=np.float32)
    empty = np.zeros((0, 4), dtype=np.float32)
    for f in range(16):
        if f % 4 == 3:
            tracker.update(f, empty, np.zeros((0,), dtype=int))
        else:
            tracker.update(f, seated, np.array([7 + (f // 4)]))  # even ID resets!
        if f == 14:
            # On visible frame after flickering, peak heat crosses occupy threshold
            assert tracker.build_summary(total_frames=15)["tables"][0]["heat_pct"] >= 42.0

    s_occ = tracker.build_summary(total_frames=16)
    t = s_occ["tables"][0]
    assert t["status"] == "occupied"
    # Even right after a missed frame (f=15), hysteresis keeps heat above vacate threshold
    assert t["heat_pct"] >= 22.0

    # Customer leaves completely for > vacate_debounce_sec -> cools cleanly to empty
    for f in range(16, 28):
        tracker.update(f, empty, np.zeros((0,), dtype=int))

    s_empty = tracker.build_summary(total_frames=28)
    assert s_empty["tables"][0]["status"] == "empty"
    assert s_empty["tables"][0]["heat_pct"] < 22.0


def test_decaying_table_heatmap_single_patron_large_table_and_ignores_passerby():
    zones_cfg = [
        {
            "id": "table_big",
            "name": "Buyuk Masa",
            "category": "Oturma",
            "zone_type": "table",
            "color_hex": "#10b981",
            "capacity_alert": 6,
            "polygon": [[0.10, 0.20], [0.55, 0.20], [0.55, 0.65], [0.10, 0.65]],
        },
        {
            "id": "table_pass",
            "name": "Koridor Masa",
            "category": "Oturma",
            "zone_type": "table",
            "color_hex": "#06b6d4",
            "capacity_alert": 4,
            "polygon": [[0.65, 0.20], [0.90, 0.20], [0.90, 0.60], [0.65, 0.60]],
        },
    ]
    polys = [
        ("table_big", np.array([[96, 108], [528, 108], [528, 351], [96, 351]], dtype=np.int32)),
        ("table_pass", np.array([[624, 108], [864, 108], [864, 324], [624, 324]], dtype=np.int32)),
    ]
    tracker = CafeModeTracker(
        zones_cfg=zones_cfg,
        zone_polygons=polys,
        sec_per_step=0.25,
        occupy_debounce_sec=1.5,
        vacate_debounce_sec=2.0,
        frame_size=(960, 540),
    )

    # Single customer sits at the corner rim of large table_big while a brisk waiter runs across table_pass
    for f in range(12):
        boxes = [[105.0, 120.0, 185.0, 270.0]]  # 1 corner patron on huge 6-seat table
        ids = [101]
        if f < 4:
            wx = 620.0 + f * 95.0  # brisk walker (~0.40 norm/sec)
            boxes.append([wx, 140.0, wx + 70.0, 310.0])
            ids.append(202)
        tracker.update(f, np.array(boxes, dtype=np.float32), np.array(ids))

    summary = tracker.build_summary(total_frames=12)
    by_id = {t["table_id"]: t for t in summary["tables"]}
    assert by_id["table_big"]["status"] == "occupied"
    assert by_id["table_pass"]["status"] == "empty"


def test_next_free_table_eta_priority_empty_cleaning_occupied():
    zones_cfg = [
        {
            "id": "table_1",
            "name": "Masa 1",
            "category": "Oturma",
            "zone_type": "table",
            "color_hex": "#10b981",
            "capacity_alert": 4,
            "polygon": [[0.10, 0.25], [0.38, 0.25], [0.38, 0.58], [0.10, 0.58]],
        },
        {
            "id": "table_2",
            "name": "Masa 2",
            "category": "Oturma",
            "zone_type": "table",
            "color_hex": "#06b6d4",
            "capacity_alert": 4,
            "polygon": [[0.55, 0.25], [0.83, 0.25], [0.83, 0.58], [0.55, 0.58]],
        },
    ]
    w, h = 1000, 600
    polys = [
        (z["id"], np.array([[int(p[0] * w), int(p[1] * h)] for p in z["polygon"]], dtype=np.int32))
        for z in zones_cfg
    ]
    tracker = CafeModeTracker(
        zones_cfg=zones_cfg,
        zone_polygons=polys,
        sec_per_step=1.0,
        occupy_debounce_sec=2.0,
        vacate_debounce_sec=2.0,
        min_session_for_clean_sec=60.0,
        settings={"expected_table_dwell_sec": 1800.0},
        frame_size=(w, h),
    )

    p1 = [180.0, 170.0, 270.0, 340.0]  # seated at Table 1
    p2 = [630.0, 170.0, 720.0, 340.0]  # seated at Table 2
    step_out = {}
    for f in range(4):
        step_out = tracker.update(
            f,
            np.asarray([p1, p2], dtype=np.float32),
            np.array([10, 20], dtype=int),
        )
    assert step_out["table_customer_counts"] == {"table_1": 1, "table_2": 1}

    # Case A: All occupied — Table 1 seated 20 min (1200s), Table 2 seated 5 min (300s)
    tracker._table_states["table_1"].current_session_sec = 1200.0
    tracker._table_states["table_2"].current_session_sec = 300.0
    summary_a = tracker.build_summary(total_frames=4)
    by_id_a = {t["table_id"]: t for t in summary_a["tables"]}
    for tbl in summary_a["tables"]:
        assert "eta_sec" in tbl
        assert "eta_label" in tbl
        assert tbl["polygon"]
    assert by_id_a["table_1"]["eta_sec"] == 600
    assert by_id_a["table_2"]["eta_sec"] == 1500
    assert summary_a["next_free_table"] is not None
    assert summary_a["next_free_table"]["table_id"] == "table_1"
    assert summary_a["next_free_table"]["status"] == "occupied"
    assert summary_a["next_free_table"]["eta_sec"] < by_id_a["table_2"]["eta_sec"]

    # Case B: Table 2 vacates after 5 min session -> enters needs_cleaning -> wins over occupied Table 1
    for f in range(4, 14):
        step_out = tracker.update(
            f,
            np.asarray([p1], dtype=np.float32),
            np.array([10], dtype=int),
        )
    assert step_out["table_customer_counts"] == {"table_1": 1, "table_2": 0}
    summary_b = tracker.build_summary(total_frames=14)
    by_id_b = {t["table_id"]: t for t in summary_b["tables"]}
    assert by_id_b["table_2"]["status"] == "needs_cleaning"
    assert by_id_b["table_2"]["eta_sec"] == 120
    assert by_id_b["table_2"]["eta_label"] == "~2 dk (Temizle)"
    assert summary_b["next_free_table"] is not None
    assert summary_b["next_free_table"]["table_id"] == "table_2"
    assert summary_b["next_free_table"]["status"] == "needs_cleaning"
    assert summary_b["next_free_table"]["eta_sec"] == 120
    assert summary_b["next_free_table"]["eta_label"] == "~2 dk (Temizle)"

    # Case C: Table 2 cleaned -> becomes empty -> wins with eta_sec == 0, "Simdi Hazir"
    assert tracker.mark_table_cleaned("table_2") is True
    summary_c = tracker.build_summary(total_frames=14)
    by_id_c = {t["table_id"]: t for t in summary_c["tables"]}
    assert by_id_c["table_2"]["status"] == "empty"
    assert by_id_c["table_2"]["eta_sec"] == 0
    assert by_id_c["table_2"]["eta_label"] == "Simdi Hazir"
    assert summary_c["next_free_table"] is not None
    assert summary_c["next_free_table"]["table_id"] == "table_2"
    assert summary_c["next_free_table"]["status"] == "empty"
    assert summary_c["next_free_table"]["eta_sec"] == 0
    assert summary_c["next_free_table"]["eta_label"] == "Simdi Hazir"


def test_expected_table_dwell_sec_schema_validation():
    default_cfg = AnalyticsSettings()
    assert default_cfg.expected_table_dwell_sec == 1800.0

    custom_cfg = AnalyticsSettings(expected_table_dwell_sec=60.0)
    assert custom_cfg.expected_table_dwell_sec == 60.0

    with pytest.raises(ValidationError):
        AnalyticsSettings(expected_table_dwell_sec=True)  # type: ignore[arg-type]

    with pytest.raises(ValidationError):
        AnalyticsSettings(expected_table_dwell_sec=False)  # type: ignore[arg-type]

    with pytest.raises(ValidationError):
        AnalyticsSettings(expected_table_dwell_sec=10.0)

    with pytest.raises(ValidationError):
        AnalyticsSettings(expected_table_dwell_sec=20000.0)
