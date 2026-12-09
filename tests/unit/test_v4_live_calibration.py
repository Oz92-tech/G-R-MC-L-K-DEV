"""Unit tests for V4 live multi-frame calibration and dense-table separation."""

from __future__ import annotations

import numpy as np
from fastapi.testclient import TestClient

from backend.app import app
from backend.live_manager import live_manager
from cv_engine.auto_zones import (
    _vote_persistent_boxes,
    discover_from_frames,
    propose_zones_from_detections,
)


def test_vote_persistent_boxes_filters_noise_and_keeps_consistent_tables():
    """5 frames: 1 real table in 4/5 frames with +/-4px jitter + 1 single-frame noise box."""
    frame_boxes = [
        [np.array([100.0, 100.0, 200.0, 200.0], dtype=np.float32)],
        [np.array([104.0, 104.0, 204.0, 204.0], dtype=np.float32)],
        [np.array([96.0, 96.0, 196.0, 196.0], dtype=np.float32)],
        [np.array([100.0, 100.0, 200.0, 200.0], dtype=np.float32)],
        [np.array([300.0, 300.0, 350.0, 350.0], dtype=np.float32)],
    ]
    frame_confs = [[0.85], [0.80], [0.78], [0.82], [0.90]]

    voted_boxes, voted_confs = _vote_persistent_boxes(
        frame_boxes, frame_confs, min_votes=2, iou_thresh=0.30
    )
    assert len(voted_boxes) == 1
    assert len(voted_confs) == 1
    np.testing.assert_allclose(voted_boxes[0], [100.0, 100.0, 200.0, 200.0], atol=1.0)


def test_dense_tables_stay_separate_zones():
    """Two closely packed cafe tables with raw IoU ~0.50 (between 0.45 and 0.68) stay 2 separate zones."""
    # Intersection: 67x100 = 6700; Union: 10000 + 10000 - 6700 = 13300 -> IoU = 0.504
    bg_xyxy = np.asarray(
        [
            [200.0, 200.0, 300.0, 300.0],
            [233.0, 200.0, 333.0, 300.0],
        ],
        dtype=np.float32,
    )
    bg_conf = np.array([0.88, 0.84], dtype=np.float32)
    bg_cls = np.array([60, 60], dtype=np.int32)

    res = propose_zones_from_detections(
        mode="cafe",
        frame_w=960,
        frame_h=540,
        bg_xyxy=bg_xyxy,
        bg_conf=bg_conf,
        bg_cls=bg_cls,
        sample_person_frames=[],
        sampled_frames=8,
    )
    tables = [z for z in res["zones"] if z["zone_type"] == "table"]
    assert len(tables) == 2


def test_discover_from_frames_no_fallback_returns_uncalibrated_when_empty(monkeypatch):
    """When no real tables are detected and allow_default_fallback=False, return calibrated=False & empty zones."""
    import cv_engine.auto_zones as az

    class _EmptyDetector:
        def __init__(self, variant: str = "small") -> None:
            self.variant = variant

        def detect(self, frame: np.ndarray, threshold: float = 0.25):
            return (
                np.zeros((0, 4), dtype=np.float32),
                np.zeros((0,), dtype=np.float32),
                np.zeros((0,), dtype=np.int32),
            )

    monkeypatch.setattr(az, "RFDetrDetector", _EmptyDetector)
    frames = [np.zeros((360, 640, 3), dtype=np.uint8) for _ in range(4)]

    res = discover_from_frames(frames, mode="cafe", allow_default_fallback=False)
    assert res["calibrated"] is False
    assert res["zones"] == []


def test_live_auto_calibrate_endpoint_idle_409_and_active_hot_reload(monkeypatch):
    """POST /api/v1/live/auto-calibrate returns 409 when idle and 200 when active."""
    client = TestClient(app)
    live_manager.stop()

    res_idle = client.post("/api/v1/live/auto-calibrate", json={"mode": "cafe"})
    assert res_idle.status_code == 409

    fake_result = {
        "calibrated": True,
        "camera_id": "live_test",
        "mode": "cafe",
        "buffer_frames": 12,
        "zones": [],
        "door_line": None,
        "checkout_anchor": None,
        "stats": {"sampled_frames": 12, "tables_found": 3, "chairs_found": 6, "static_staff_found": 0},
        "summary": "Otomatik kesif: 3 masa onerildi.",
    }
    monkeypatch.setattr(
        live_manager, "auto_calibrate_live", lambda mode=None, persist=True: fake_result
    )
    res_ok = client.post("/api/v1/live/auto-calibrate", json={"mode": "cafe", "persist": True})
    assert res_ok.status_code == 200
    assert res_ok.json()["calibrated"] is True
    assert res_ok.json()["stats"]["tables_found"] == 3
