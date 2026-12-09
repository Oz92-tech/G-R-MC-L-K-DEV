"""Unit tests for V4 Market bottleneck analytics and optional Telegram notifier."""

from __future__ import annotations

import urllib.request

import numpy as np

from backend.notifier import reset_notifier_cache, send_telegram_alert_async
from backend.schemas import AnalyticsSettings
from cv_engine.dynamic_queue import DynamicQueueTracker


def test_dynamic_queue_bottleneck_and_recommended_checkouts():
    tracker = DynamicQueueTracker(
        frame_w=960,
        frame_h=540,
        sec_per_step=0.5,
        settings={
            "dynamic_queue_enabled": True,
            "queue_distance_norm": 1.1,
            "checkout_anchor": [0.20, 0.50],
            "browse_min_sec": 1.0,
            "queue_wait_alert_sec": 60.0,
        },
    )
    # 4 stationary customers lined up from checkout anchor (x=192, y=270) curving rightward
    bodies = np.asarray(
        [
            [180.0, 220.0, 240.0, 380.0],
            [250.0, 220.0, 310.0, 380.0],
            [320.0, 230.0, 380.0, 390.0],
            [390.0, 245.0, 450.0, 405.0],
        ],
        dtype=np.float32,
    )
    heads = np.asarray(
        [
            [195.0, 220.0, 225.0, 255.0],
            [265.0, 220.0, 295.0, 255.0],
            [335.0, 230.0, 365.0, 265.0],
            [405.0, 245.0, 435.0, 280.0],
        ],
        dtype=np.float32,
    )
    ids = np.array([1, 2, 3, 4], dtype=int)
    for f in range(6):
        tracker.update(f, bodies, heads, ids)

    summary = tracker.build_summary()
    assert summary["peak_queue_length"] == 4
    assert summary["recommended_open_checkouts"] == 2
    assert summary["bottleneck_alert"] is True
    assert "2. Kasayi Acin" in summary["bottleneck_message"]
    assert len(summary["active_chains_norm"]) == 1
    assert len(summary["active_chains_norm"][0]) == 4


def test_telegram_notifier_skips_empty_and_deduplicates_without_network(monkeypatch):
    reset_notifier_cache()
    calls: list[str] = []

    class _DummyResp:
        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

    def _fake_urlopen(req, timeout=5.0):
        calls.append(req.full_url)
        return _DummyResp()

    monkeypatch.setattr(urllib.request, "urlopen", _fake_urlopen)

    assert send_telegram_alert_async("", "123", "test") is False
    assert send_telegram_alert_async("tok", "", "test") is False
    assert send_telegram_alert_async("tok", "123", "") is False

    assert send_telegram_alert_async("fake_tok", "12345", "Masa 1 servis!", dedupe_key="cam1:m1") is True
    assert send_telegram_alert_async("fake_tok", "12345", "Masa 1 servis!", dedupe_key="cam1:m1") is False
    # Give daemon thread a tiny tick if needed, then verify <= 1 call
    import time
    time.sleep(0.05)
    assert len(calls) == 1
    assert "sendMessage" in calls[0]


def test_telegram_settings_schema_defaults():
    cfg = AnalyticsSettings()
    assert cfg.telegram_enabled is False
    assert cfg.telegram_bot_token == ""
    assert cfg.telegram_chat_id == ""
