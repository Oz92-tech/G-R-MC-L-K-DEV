"""Unit & integration tests for V1 Lean CV core:
- DoorLineCounter (In/Out crossing, flip direction, cooldown anti-jitter, exclusion bypass)
- Exclusion polygons (bar/staff excluded even after leaving bar)
- Table polygons (occupancy, dwell time, debounced turnover counter)
- Sequential customer IDs without jumps
- Geometric non-human suppression (zero extra models)
- Real SQLite POS CSV fusion
"""

from __future__ import annotations

import numpy as np

from cv_engine.analyzer import build_pos_fusion_and_hourly, load_pos_profile
from cv_engine.cafe_mode import CafeModeTracker
from cv_engine.human_filter import suppress_non_human_conflicts
from cv_engine.line_counter import DoorLineCounter


def _make_v1_zones():
    zones_cfg = [
        {
            "id": "bar_exclusion",
            "name": "Kahve Bari (Dislama)",
            "category": "Bar",
            "zone_type": "exclusion",
            "color_hex": "#8b5cf6",
            "capacity_alert": 0,
            "polygon": [[0.0, 0.0], [0.3, 0.0], [0.3, 1.0], [0.0, 1.0]],
        },
        {
            "id": "table_1",
            "name": "Masa 1",
            "category": "Masa",
            "zone_type": "table",
            "color_hex": "#10b981",
            "capacity_alert": 4,
            "polygon": [[0.35, 0.1], [0.65, 0.1], [0.65, 0.9], [0.35, 0.9]],
        },
        {
            "id": "table_2",
            "name": "Masa 2",
            "category": "Masa",
            "zone_type": "table",
            "color_hex": "#06b6d4",
            "capacity_alert": 4,
            "polygon": [[0.7, 0.1], [0.98, 0.1], [0.98, 0.9], [0.7, 0.9]],
        },
    ]
    w, h = 1000, 600
    polys = [
        (
            z["id"],
            np.array([[int(p[0] * w), int(p[1] * h)] for p in z["polygon"]], dtype=np.int32),
        )
        for z in zones_cfg
    ]
    return zones_cfg, polys


def test_door_line_counter_entries_exits_cooldown_and_exclusion():
    # Horizontal line at y=480 (0.8 * 600), from x=100 to x=900; left normal points UP (into room)
    cfg = {
        "enabled": True,
        "name": "Ana Kapi",
        "start": [0.1, 0.8],
        "end": [0.9, 0.8],
        "in_direction": "left",
        "color_hex": "#f59e0b",
    }
    counter = DoorLineCounter(cfg, frame_w=1000, frame_h=600, cooldown_sec=2.0, min_confirm_frames=2)

    # Track 10 walks UP from y2=540 -> y2=440 -> ENTRY #1
    counter.update(np.array([[450, 340, 550, 540]], dtype=np.float32), np.array([10]), set(), t_sec=0.0)
    counter.update(np.array([[450, 240, 550, 440]], dtype=np.float32), np.array([10]), set(), t_sec=0.5)
    assert counter.entries == 1 and counter.exits == 0

    # Threshold jitter within cooldown (0.8s < 2.0s) must NOT double-count
    counter.update(np.array([[450, 340, 550, 540]], dtype=np.float32), np.array([10]), set(), t_sec=0.8)
    assert counter.entries == 1 and counter.exits == 0

    # After cooldown expires (t=3.5s), Track 10 walks DOWN from y2=440 -> y2=540 -> EXIT #1
    counter.update(np.array([[450, 240, 550, 440]], dtype=np.float32), np.array([10]), set(), t_sec=3.0)
    counter.update(np.array([[450, 340, 550, 540]], dtype=np.float32), np.array([10]), set(), t_sec=3.5)
    assert counter.entries == 1 and counter.exits == 1
    assert counter.summary()["net_inside"] == 0

    # Excluded staff track (ID 99) crossing the door line is NEVER counted
    counter.update(np.array([[450, 340, 550, 540]], dtype=np.float32), np.array([99]), {99}, t_sec=4.0)
    counter.update(np.array([[450, 240, 550, 440]], dtype=np.float32), np.array([99]), {99}, t_sec=4.5)
    assert counter.entries == 1 and counter.exits == 1

    # Flipping direction to 'right' treats DOWN crossing as entry
    counter.configure({**cfg, "in_direction": "right"})
    counter.reset()
    counter.update(np.array([[450, 240, 550, 440]], dtype=np.float32), np.array([20]), set(), t_sec=5.0)
    counter.update(np.array([[450, 340, 550, 540]], dtype=np.float32), np.array([20]), set(), t_sec=5.5)
    assert counter.entries == 1 and counter.exits == 0


def test_exclusion_polygon_excludes_bar_staff_even_after_leaving_bar():
    zones_cfg, polys = _make_v1_zones()
    tracker = CafeModeTracker(
        zones_cfg=zones_cfg,
        zone_polygons=polys,
        sec_per_step=0.5,
        exclusion_ratio_threshold=0.50,
        exclusion_min_frames=3,
    )
    bar_box = [100.0, 200.0, 200.0, 400.0]
    table1_box = [450.0, 200.0, 550.0, 400.0]

    # Track #1 spends 4 frames inside bar_exclusion -> locked as excluded
    for f in range(4):
        info = tracker.update(f, np.array([bar_box, table1_box]), np.array([1, 2]))
        assert 1 in info["excluded_ids"]
        assert 2 not in info["excluded_ids"]

    # Track #1 walks over to table_1 to serve coffee -> MUST stay excluded, never counted as customer!
    for f in range(4, 7):
        info = tracker.update(f, np.array([table1_box, table1_box]), np.array([1, 2]))
        assert 1 in info["excluded_ids"]

    summary = tracker.build_summary()
    assert summary["customer_count"] == 1
    assert summary["excluded_count"] == 1
    assert [cs["label"] for cs in summary["customer_sessions"]] == ["Musteri #1"]


def test_table_polygon_occupancy_dwell_and_debounced_turnover():
    zones_cfg, polys = _make_v1_zones()
    tracker = CafeModeTracker(
        zones_cfg=zones_cfg,
        zone_polygons=polys,
        sec_per_step=1.0,
        occupy_debounce_sec=2.0,
        vacate_debounce_sec=3.0,
    )
    t1_box = [450.0, 200.0, 550.0, 400.0]
    empty_boxes = np.zeros((0, 4), dtype=np.float32)
    empty_ids = np.zeros((0,), dtype=int)

    # Group 1 sits at table_1 for 3 frames -> turnover #1
    for f in range(3):
        tracker.update(f, np.array([t1_box]), np.array([10]))
    # Brief 1-frame occlusion (less than 3s vacate debounce) -> MUST NOT end session
    tracker.update(3, empty_boxes, empty_ids)
    tracker.update(4, np.array([t1_box]), np.array([10]))
    assert tracker.build_summary()["tables"][0]["turnover_count"] == 1

    # Table stays empty for 3 consecutive seconds -> session closes
    for f in range(5, 8):
        tracker.update(f, empty_boxes, empty_ids)

    # Group 2 sits at table_1 for 3 frames -> turnover #2
    for f in range(8, 11):
        tracker.update(f, np.array([t1_box]), np.array([20]))

    summary = tracker.build_summary()
    t1 = next(t for t in summary["tables"] if t["table_id"] == "table_1")
    assert t1["status"] == "occupied"
    assert t1["current_customers"] == 1
    assert t1["customer_count"] == 2
    assert t1["turnover_count"] == 2
    assert t1["avg_dwell_sec"] == 3.5
    assert summary["total_turnovers"] == 2


def test_sequential_customer_ids_no_jumps():
    zones_cfg, polys = _make_v1_zones()
    tracker = CafeModeTracker(
        zones_cfg=zones_cfg,
        zone_polygons=polys,
        sec_per_step=0.5,
    )
    boxes = np.array(
        [
            [100.0, 200.0, 200.0, 400.0],  # raw 1 -> bar_exclusion
            [420.0, 200.0, 500.0, 400.0],  # raw 43 -> customer
            [520.0, 200.0, 600.0, 400.0],  # raw 48 -> customer
            [780.0, 200.0, 860.0, 400.0],  # raw 50 -> customer
        ]
    )
    for f in range(4):
        if f == 0:
            all_boxes = np.vstack([boxes, [[600.0, 200.0, 660.0, 380.0]]])
            tids = np.array([1, 43, 48, 50, 99])
        else:
            all_boxes = boxes
            tids = np.array([1, 43, 48, 50])
        tracker.update(f, all_boxes, tids)

    assert tracker.get_display_label(99) == "Takip..."
    assert tracker.get_customer_label(99) is None
    assert tracker.is_excluded(1) is True
    assert [
        tracker.get_customer_label(43),
        tracker.get_customer_label(48),
        tracker.get_customer_label(50),
    ] == ["Musteri #1", "Musteri #2", "Musteri #3"]

    summary = tracker.build_summary()
    assert summary["customer_count"] == 3
    assert summary["excluded_count"] == 1
    assert sorted(cs["label"] for cs in summary["customer_sessions"]) == [
        "Musteri #1",
        "Musteri #2",
        "Musteri #3",
    ]


def test_dog_and_horizontal_animal_suppressed_not_customer():
    person_boxes = np.array([
        [100.0, 300.0, 210.0, 410.0],  # dog mistaken as person
        [400.0, 120.0, 490.0, 380.0],  # real upright human
        [600.0, 360.0, 820.0, 450.0],  # horizontal box (aspect 2.44)
    ])
    person_confs = np.array([0.48, 0.85, 0.52])
    comp_boxes = np.array([[95.0, 295.0, 215.0, 415.0]])
    comp_cls = np.array([16])  # COCO dog
    comp_confs = np.array([0.62])

    keep, rejected = suppress_non_human_conflicts(
        person_xyxy=person_boxes,
        person_conf=person_confs,
        competitor_xyxy=comp_boxes,
        competitor_cls=comp_cls,
        competitor_conf=comp_confs,
        frame_shape=(540, 960),
        min_person_conf=0.35,
    )
    assert rejected == 2
    assert list(keep) == [False, True, False]


def test_real_pos_db_fusion_in_analyzer():
    zone_stats = [
        {
            "id": "table_1",
            "name": "Masa 1",
            "category": "Sicak Icecek & Tatli",
            "zone_type": "table",
            "unique_visitors": 10,
            "avg_dwell_sec": 15.0,
        },
        {
            "id": "bar_exclusion",
            "name": "Kahve Bari",
            "category": "Bar",
            "zone_type": "exclusion",
            "unique_visitors": 0,
            "avg_dwell_sec": 0.0,
        },
    ]
    txs = [
        {
            "id": 1,
            "order_id": "ORD-1",
            "hour_bucket": "10:00",
            "product": "Iced Latte",
            "category": "Sicak Icecek & Tatli",
            "zone_id": "table_1",
            "quantity": 4,
            "total_try": 600.0,
        },
    ]
    hourly, ranking, funnel, pos_source = build_pos_fusion_and_hourly(
        zone_stats=zone_stats,
        unique_visitors=10,
        avg_dwell_sec=15.0,
        pos_profile=load_pos_profile(),
        pos_transactions=txs,
        door_entries=12,
    )
    assert pos_source == "csv"
    assert any(h["hour"] == "10:00" and h["orders"] == 1 and h["revenue_try"] == 600.0 for h in hourly)
    assert len(ranking) == 1 and ranking[0]["zone_id"] == "table_1"
    assert ranking[0]["estimated_units_sold"] == 4
    assert "Iced Latte" in ranking[0]["top_products"]
    assert funnel["purchased"] == 1


def test_v2_table_3state_lifecycle_service_alert_and_cleaning():
    zones_cfg, polys = _make_v1_zones()
    tracker = CafeModeTracker(
        zones_cfg=zones_cfg,
        zone_polygons=polys,
        sec_per_step=1.0,
        settings={
            "service_wait_alert_sec": 4.0,
            "min_session_for_clean_sec": 3.0,
            "occupy_debounce_sec": 2.0,
            "vacate_debounce_sec": 2.0,
        },
    )
    bar_box = [100.0, 200.0, 200.0, 400.0]
    t1_box = [450.0, 200.0, 550.0, 400.0]

    # Staff #1 registers in bar (3 frames) while customer #10 sits at table_1
    for f in range(6):
        tracker.update(f, np.array([bar_box, t1_box]), np.array([1, 10]))

    # Customer #10 waited >= 4s without waiter -> needs_service alert fired!
    s_wait = tracker.build_summary(total_frames=6)
    t1 = next(t for t in s_wait["tables"] if t["table_id"] == "table_1")
    assert t1["status"] == "occupied"
    assert t1["needs_service"] is True
    assert s_wait["tables_needs_service"] == 1
    assert any(a["category"] == "Servis Bekleme" for a in tracker.alerts)

    # Bar staff #1 walks up to table_1 -> service_visited becomes True, needs_service clears!
    tracker.update(6, np.array([t1_box, t1_box]), np.array([1, 10]))
    s_served = tracker.build_summary(total_frames=7)
    t1_served = next(t for t in s_served["tables"] if t["table_id"] == "table_1")
    assert t1_served["service_visited"] is True
    assert t1_served["needs_service"] is False

    # Customer leaves for 2 frames (>= vacate_debounce_sec) -> yellow needs_cleaning!
    for f in range(7, 10):
        tracker.update(f, np.array([bar_box]), np.array([1]))
    s_clean = tracker.build_summary(total_frames=10)
    t1_clean = next(t for t in s_clean["tables"] if t["table_id"] == "table_1")
    assert t1_clean["status"] == "needs_cleaning"
    assert s_clean["tables_needs_cleaning"] == 1
    assert any(a["category"] == "Masa Temizligi" for a in tracker.alerts)

    # Manual mark_table_cleaned resets table to empty
    assert tracker.mark_table_cleaned("table_1") is True
    s_done = tracker.build_summary(total_frames=10)
    t1_done = next(t for t in s_done["tables"] if t["table_id"] == "table_1")
    assert t1_done["status"] == "empty"
    assert s_done["tables_needs_cleaning"] == 0


def test_v2_queue_abandonment_transit_vs_engaged_and_pos_only_revpash():
    zones_cfg = [
        {
            "id": "bar_excl",
            "name": "Bar",
            "category": "Bar",
            "zone_type": "exclusion",
            "color_hex": "#8b5cf6",
            "capacity_alert": 0,
            "polygon": [[0.0, 0.0], [0.2, 0.0], [0.2, 0.9], [0.0, 0.9]],
        },
        {
            "id": "queue_1",
            "name": "Kasa Kuyrugu",
            "category": "Kuyruk",
            "zone_type": "market",
            "color_hex": "#3b82f6",
            "capacity_alert": 4,
            "polygon": [[0.3, 0.1], [0.7, 0.1], [0.7, 0.9], [0.3, 0.9]],
        },
        {
            "id": "table_1",
            "name": "Masa 1",
            "category": "Masa",
            "zone_type": "table",
            "color_hex": "#10b981",
            "capacity_alert": 4,
            "polygon": [[0.75, 0.1], [0.98, 0.1], [0.98, 0.9], [0.75, 0.9]],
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
        frame_size=(w, h),
        settings={
            "queue_wait_alert_sec": 5.0,
            "queue_abandon_min_sec": 4.0,
            "browse_min_sec": 3.0,
            "browse_max_speed_norm": 0.08,
        },
    )

    # Customer #10 stands still in queue_1 for 6s then leaves WITHOUT reaching bar/table -> engaged + abandoned!
    q_still = [480.0, 200.0, 540.0, 400.0]
    for f in range(6):
        # Customer #20 walks fast across queue_1 (110px/s = 0.11 norm speed > 0.08) -> transit!
        fast_x = 310.0 + f * 110.0
        if f < 4:
            boxes = np.array([q_still, [fast_x, 200.0, fast_x + 50.0, 400.0]])
            tids = np.array([10, 20])
        else:
            boxes = np.array([q_still])
            tids = np.array([10])
        tracker.update(f, boxes, tids)

    # Both leave scene for 3s so abandonment finalizes
    for f in range(6, 9):
        tracker.update(f, np.zeros((0, 4), dtype=np.float32), np.zeros((0,), dtype=int))

    # Mock POS must return revpash_try=None (no fake revenue)
    s_mock = tracker.build_summary(total_frames=9, pos_revenue_try=1500.0, pos_source="mock")
    assert s_mock["revpash_try"] is None

    # Real CSV POS computes RevPASH cleanly
    s_csv = tracker.build_summary(total_frames=9, pos_revenue_try=1500.0, pos_source="csv")
    assert s_csv["revpash_try"] is not None and s_csv["revpash_try"] > 0

    qa = s_csv["queue_analytics"]
    assert qa["total_engaged"] >= 1
    assert qa["total_transit"] >= 1
    assert qa["total_abandoned"] == 1
    assert qa["zones"][0]["wait_alert_triggered"] is True
