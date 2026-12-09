"""F4 — Cafe Mode CV, Staff/Customer Distinction, Alerts & YOLO-World E2E tests (Tier 1 & Tier 2)."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest

from tests.e2e.fixtures.media_gen import make_cafe_scene_mp4, make_empty_room_mp4

pytestmark = [pytest.mark.f4]


def _pick_cafe_video(project_root: Path, fallback_tmp: Path) -> Path:
    raw_dir = project_root / "data" / "raw"
    if raw_dir.exists():
        cafe_clips = sorted(raw_dir.glob("*cafe*.mp4"))
        if cafe_clips:
            return cafe_clips[0]
        aisle = raw_dir / "store-aisle-detection.mp4"
        if aisle.exists():
            return aisle
    return make_cafe_scene_mp4(fallback_tmp / "cafe_fallback.mp4", frames=30)


# ---------------------------------------------------------------------------
# Tier 1 — Happy Path (5 tests)
# ---------------------------------------------------------------------------


@pytest.mark.tier1
def test_f4_t1_01_cafe_mode_returns_structured_cafe_analytics(
    api_client: httpx.Client,
    tmp_path: Path,
) -> None:
    clip = make_cafe_scene_mp4(tmp_path / "cafe_struct.mp4", frames=30)
    zones = [
        {
            "id": "table_1",
            "name": "Masa 1",
            "category": "Oturma Alani",
            "zone_type": "table",
            "color_hex": "#8b5cf6",
            "capacity_alert": 4,
            "polygon": [[0.35, 0.15], [0.68, 0.15], [0.68, 0.85], [0.35, 0.85]],
        },
        {
            "id": "staff_bar",
            "name": "Barista Tezgahi",
            "category": "Personel",
            "zone_type": "staff",
            "color_hex": "#ef4444",
            "capacity_alert": 2,
            "polygon": [[0.03, 0.10], [0.33, 0.10], [0.33, 0.88], [0.03, 0.88]],
        },
    ]
    with clip.open("rb") as fh:
        resp = api_client.post(
            "/api/v1/analyze",
            files={"file": (clip.name, fh, "video/mp4")},
            data={
                "camera_name": "E2E Kafe Yapi Testi",
                "mode": "cafe",
                "zones_json": json.dumps(zones),
            },
        )
    assert resp.status_code == 200, resp.text
    payload = resp.json()
    assert payload["mode"] == "cafe"
    cafe = payload.get("cafe_analytics")
    assert isinstance(cafe, dict), "Missing cafe_analytics in mode='cafe'"
    assert cafe.get("enabled") is True
    for key in (
        "staff_count",
        "customer_count",
        "tables_total",
        "tables_occupied",
        "tables_empty",
        "tables_uncollected",
        "uncollected_alerts_count",
        "tables",
        "yolo_world",
    ):
        assert key in cafe, f"Missing cafe_analytics.{key}"


@pytest.mark.tier1
def test_f4_t1_02_cafe_table_occupancy_fields_and_counts_consistent(
    api_client: httpx.Client,
    project_root: Path,
    tmp_path: Path,
) -> None:
    clip = _pick_cafe_video(project_root, tmp_path)
    zones = [
        {
            "id": "masa_a",
            "name": "Masa A",
            "category": "Kafe Masa",
            "zone_type": "table",
            "color_hex": "#8b5cf6",
            "capacity_alert": 4,
            "polygon": [[0.04, 0.15], [0.48, 0.15], [0.48, 0.90], [0.04, 0.90]],
        },
        {
            "id": "masa_b",
            "name": "Masa B",
            "category": "Kafe Masa",
            "zone_type": "table",
            "color_hex": "#06b6d4",
            "capacity_alert": 4,
            "polygon": [[0.52, 0.15], [0.96, 0.15], [0.96, 0.90], [0.52, 0.90]],
        },
    ]
    with clip.open("rb") as fh:
        resp = api_client.post(
            "/api/v1/analyze",
            files={"file": (clip.name, fh, "video/mp4")},
            data={
                "camera_name": "E2E Masa Doluluk",
                "mode": "cafe",
                "zones_json": json.dumps(zones),
            },
        )
    assert resp.status_code == 200, resp.text
    cafe = resp.json()["cafe_analytics"]
    assert cafe["tables_total"] == 2
    assert cafe["tables_occupied"] + cafe["tables_empty"] + cafe["tables_uncollected"] == cafe["tables_total"]
    assert len(cafe["tables"]) == 2
    for tbl in cafe["tables"]:
        assert tbl["status"] in ("occupied", "empty", "uncollected")
        for k in (
            "table_id",
            "name",
            "status",
            "occupant_count",
            "customer_count",
            "staff_present",
            "avg_dwell_sec",
            "detected_items",
            "needs_cleaning",
        ):
            assert k in tbl, f"Missing table field {k}"


@pytest.mark.tier1
def test_f4_t1_03_staff_zone_isolates_staff_from_customer_count(
    api_client: httpx.Client,
    project_root: Path,
    tmp_path: Path,
) -> None:
    clip = _pick_cafe_video(project_root, tmp_path)
    # Entire frame covered by staff_zone + 1 table -> people inside staff_zone must not inflate customer_count
    zones = [
        {
            "id": "staff_full",
            "name": "Personel Alani",
            "category": "Personel",
            "zone_type": "staff",
            "color_hex": "#ef4444",
            "capacity_alert": 3,
            "polygon": [[0.01, 0.01], [0.99, 0.01], [0.99, 0.99], [0.01, 0.99]],
        },
        {
            "id": "masa_1",
            "name": "Masa 1",
            "category": "Masa",
            "zone_type": "table",
            "color_hex": "#8b5cf6",
            "capacity_alert": 4,
            "polygon": [[0.60, 0.60], [0.95, 0.60], [0.95, 0.95], [0.60, 0.95]],
        },
    ]
    with clip.open("rb") as fh:
        resp = api_client.post(
            "/api/v1/analyze",
            files={"file": (clip.name, fh, "video/mp4")},
            data={
                "camera_name": "E2E Staff Isolation",
                "mode": "cafe",
                "zones_json": json.dumps(zones),
            },
        )
    assert resp.status_code == 200, resp.text
    cafe = resp.json()["cafe_analytics"]
    assert isinstance(cafe["staff_count"], int) and cafe["staff_count"] >= 0
    assert isinstance(cafe["customer_count"], int) and cafe["customer_count"] >= 0
    # When entire frame is marked as staff_zone, detected persons inside should register as staff rather than customers
    if resp.json()["kpis"]["unique_visitors"] > 0 or cafe["staff_count"] > 0:
        assert cafe["staff_count"] >= 1


@pytest.mark.tier1
def test_f4_t1_04_uncollected_table_emits_toplanmamis_masa_alert(
    api_client: httpx.Client,
    project_root: Path,
    tmp_path: Path,
) -> None:
    # store-aisle-detection.mp4 contains persistent tableware (bowl across 300+ frames) with person absent
    clip = _pick_cafe_video(project_root, tmp_path)
    zones = [
        {
            "id": "uncollected_table_zone",
            "name": "Masa 1 — Pencere Kenari",
            "category": "Kafe Masa",
            "zone_type": "table",
            "color_hex": "#8b5cf6",
            "capacity_alert": 4,
            "polygon": [[0.02, 0.02], [0.98, 0.02], [0.98, 0.98], [0.02, 0.98]],
        }
    ]
    with clip.open("rb") as fh:
        resp = api_client.post(
            "/api/v1/analyze",
            files={"file": (clip.name, fh, "video/mp4")},
            data={
                "camera_name": "E2E Toplanmamis Masa",
                "mode": "cafe",
                "zones_json": json.dumps(zones),
            },
        )
    assert resp.status_code == 200, resp.text
    payload = resp.json()
    cafe = payload["cafe_analytics"]
    assert cafe["tables_uncollected"] >= 1
    assert cafe["uncollected_alerts_count"] >= 1
    assert any(t["status"] == "uncollected" and t["needs_cleaning"] is True for t in cafe["tables"])
    assert any(a.get("category") == "Toplanmamis Masa" for a in payload.get("alerts", []))


@pytest.mark.tier1
def test_f4_t1_05_yolo_world_text_prompts_invocation(
    api_client: httpx.Client,
    project_root: Path,
    tmp_path: Path,
) -> None:
    clip = _pick_cafe_video(project_root, tmp_path)
    prompts = "iced coffee, pastry, ceramic mug"
    with clip.open("rb") as fh:
        resp = api_client.post(
            "/api/v1/analyze",
            files={"file": (clip.name, fh, "video/mp4")},
            data={
                "camera_name": "E2E YOLO-World Test",
                "mode": "cafe",
                "text_prompts": prompts,
            },
        )
    assert resp.status_code == 200, resp.text
    payload = resp.json()
    yw = payload["cafe_analytics"]["yolo_world"]
    assert yw["enabled"] is True
    assert "world" in str(yw.get("model", "")).lower()
    assert set(yw.get("prompts", [])) >= {"iced coffee", "pastry", "ceramic mug"}
    assert isinstance(yw.get("detections"), list)


# ---------------------------------------------------------------------------
# Tier 2 — Negative, Boundary & Edge Cases (5 tests)
# ---------------------------------------------------------------------------


@pytest.mark.tier2
def test_f4_t2_01_market_mode_disables_cafe_analytics_and_alerts(
    api_client: httpx.Client,
    tmp_path: Path,
) -> None:
    clip = make_cafe_scene_mp4(tmp_path / "market_check.mp4", frames=15)
    with clip.open("rb") as fh:
        resp = api_client.post(
            "/api/v1/analyze",
            files={"file": (clip.name, fh, "video/mp4")},
            data={"camera_name": "E2E Market Mode Check", "mode": "market"},
        )
    assert resp.status_code == 200, resp.text
    payload = resp.json()
    cafe = payload.get("cafe_analytics")
    assert cafe is None or cafe.get("enabled") is False
    assert not any(a.get("category") == "Toplanmamis Masa" for a in payload.get("alerts", []))


@pytest.mark.tier2
def test_f4_t2_02_empty_room_cafe_mode_produces_zero_occupancy_and_alerts(
    api_client: httpx.Client,
    tmp_path: Path,
) -> None:
    clip = make_empty_room_mp4(tmp_path / "empty_room.mp4", frames=15)
    zones = [
        {
            "id": "empty_tbl",
            "name": "Bos Masa",
            "category": "Masa",
            "zone_type": "table",
            "color_hex": "#8b5cf6",
            "capacity_alert": 4,
            "polygon": [[0.1, 0.1], [0.9, 0.1], [0.9, 0.9], [0.1, 0.9]],
        }
    ]
    with clip.open("rb") as fh:
        resp = api_client.post(
            "/api/v1/analyze",
            files={"file": (clip.name, fh, "video/mp4")},
            data={
                "camera_name": "E2E Empty Cafe",
                "mode": "cafe",
                "zones_json": json.dumps(zones),
            },
        )
    assert resp.status_code == 200, resp.text
    payload = resp.json()
    cafe = payload["cafe_analytics"]
    assert cafe["tables_occupied"] == 0
    assert cafe["tables_uncollected"] == 0
    assert cafe["uncollected_alerts_count"] == 0
    assert not any(a.get("category") == "Toplanmamis Masa" for a in payload.get("alerts", []))


@pytest.mark.tier2
def test_f4_t2_03_cafe_mode_rejects_invalid_or_overlong_text_prompts(
    api_client: httpx.Client,
    tmp_path: Path,
) -> None:
    clip = make_empty_room_mp4(tmp_path / "prompts_edge.mp4", frames=10)
    # Whitespace-only or empty JSON list / excessively long prompts must either fail cleanly with 4xx or sanitize safely without 500
    huge_prompts = ", ".join(f"item_{i}" for i in range(100))
    for bad_prompts in ("   ,   ,  ", huge_prompts):
        with clip.open("rb") as fh:
            resp = api_client.post(
                "/api/v1/analyze",
                files={"file": (clip.name, fh, "video/mp4")},
                data={
                    "camera_name": "E2E Prompt Validation",
                    "mode": "cafe",
                    "text_prompts": bad_prompts,
                },
            )
        assert resp.status_code in (400, 422), f"Expected 4xx on invalid text_prompts '{bad_prompts[:30]}', got {resp.status_code}"


@pytest.mark.tier2
def test_f4_t2_04_cafe_mode_with_zero_table_zones_handles_gracefully(
    api_client: httpx.Client,
    tmp_path: Path,
) -> None:
    clip = make_cafe_scene_mp4(tmp_path / "no_tables.mp4", frames=15)
    zones = [
        {
            "id": "only_staff",
            "name": "Sadece Kasa",
            "category": "Personel",
            "zone_type": "staff",
            "color_hex": "#ef4444",
            "capacity_alert": 2,
            "polygon": [[0.1, 0.1], [0.5, 0.1], [0.5, 0.8], [0.1, 0.8]],
        }
    ]
    with clip.open("rb") as fh:
        resp = api_client.post(
            "/api/v1/analyze",
            files={"file": (clip.name, fh, "video/mp4")},
            data={
                "camera_name": "E2E No Table Zones",
                "mode": "cafe",
                "zones_json": json.dumps(zones),
            },
        )
    assert resp.status_code == 200, resp.text
    cafe = resp.json()["cafe_analytics"]
    assert cafe["tables_total"] == 0
    assert cafe["tables"] == []
    assert cafe["uncollected_alerts_count"] == 0


@pytest.mark.tier2
def test_f4_t2_05_transient_single_frame_absence_does_not_false_alert(
    api_client: httpx.Client,
    tmp_path: Path,
) -> None:
    # Person present until the final frame (1 frame without person) -> debounce must prevent false uncollected alert
    clip = make_cafe_scene_mp4(tmp_path / "transient_leave.mp4", frames=12, person_leaves_at_frame=11)
    zones = [
        {
            "id": "tbl_debounce",
            "name": "Debounce Masa",
            "category": "Masa",
            "zone_type": "table",
            "color_hex": "#8b5cf6",
            "capacity_alert": 4,
            "polygon": [[0.35, 0.15], [0.68, 0.15], [0.68, 0.85], [0.35, 0.85]],
        }
    ]
    with clip.open("rb") as fh:
        resp = api_client.post(
            "/api/v1/analyze",
            files={"file": (clip.name, fh, "video/mp4")},
            data={
                "camera_name": "E2E Debounce Check",
                "mode": "cafe",
                "zones_json": json.dumps(zones),
            },
        )
    assert resp.status_code == 200, resp.text
    payload = resp.json()
    assert payload["cafe_analytics"]["uncollected_alerts_count"] == 0
    assert not any(a.get("category") == "Toplanmamis Masa" for a in payload.get("alerts", []))
