"""Tier 3 — Pairwise Cross-Feature Combination E2E tests (8 combinations)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Callable, Dict

import httpx
import pytest

from tests.e2e.fixtures.csv_gen import (
    make_full_turkish_pos_csv,
    make_invalid_quantity_row2_csv,
    make_market_pos_csv,
    write_csv_bytes,
)
from tests.e2e.fixtures.media_gen import make_cafe_scene_mp4

pytestmark = [pytest.mark.tier3]


@pytest.mark.f2
@pytest.mark.f5
def test_t3_01_zone_edit_then_reanalyze_updates_combined_report(
    fresh_api_client: httpx.Client,
) -> None:
    zones = [
        {
            "id": "t3_promo_zone",
            "name": "T3 Promosyon Reyonu",
            "category": "Kampanya",
            "zone_type": "market",
            "color_hex": "#ec4899",
            "capacity_alert": 3,
            "polygon": [[0.05, 0.10], [0.95, 0.10], [0.95, 0.90], [0.05, 0.90]],
        }
    ]
    assert fresh_api_client.put("/api/v1/cameras/store_aisle/zones", json={"zones": zones}).status_code == 200
    assert fresh_api_client.post("/api/v1/cameras/store_aisle/reanalyze").status_code == 200

    cam = fresh_api_client.get("/api/v1/cameras/store_aisle").json()
    assert [z["id"] for z in cam["zones"]] == ["t3_promo_zone"]

    rep = fresh_api_client.get("/api/v1/reports/combined", params={"camera_id": "store_aisle"}).json()
    zone_ids = [zc.get("zone_id") for zc in rep.get("zone_conversion", [])]
    assert "t3_promo_zone" in zone_ids


@pytest.mark.f2
@pytest.mark.f3
@pytest.mark.f5
def test_t3_02_pos_csv_upload_then_reanalyze_fuses_into_combined_report(
    fresh_api_client: httpx.Client,
) -> None:
    up = fresh_api_client.post(
        "/api/v1/pos/upload",
        files={"file": ("t3_pos.csv", make_full_turkish_pos_csv(), "text/csv")},
        data={"camera_id": "store_aisle"},
    )
    assert up.status_code == 201
    re = fresh_api_client.post("/api/v1/cameras/store_aisle/reanalyze")
    assert re.status_code == 200
    assert re.json().get("pos_source") == "csv"

    rep = fresh_api_client.get("/api/v1/reports/combined", params={"camera_id": "store_aisle"}).json()
    assert rep["pos_source"] == "csv"


@pytest.mark.f2
@pytest.mark.f4
def test_t3_03_market_upload_switched_to_cafe_zones_and_reanalyzed(
    fresh_api_client: httpx.Client,
    tmp_path: Path,
) -> None:
    clip = make_cafe_scene_mp4(tmp_path / "t3_switch_mode.mp4", frames=20)
    with clip.open("rb") as fh:
        up = fresh_api_client.post(
            "/api/v1/analyze",
            files={"file": (clip.name, fh, "video/mp4")},
            data={"camera_name": "T3 Mode Switch", "mode": "market"},
        )
    assert up.status_code == 200
    cam_id = up.json()["camera_id"]
    assert up.json().get("cafe_analytics") is None or up.json()["cafe_analytics"].get("enabled") is False

    cafe_zones = [
        {
            "id": "t3_masa_1",
            "name": "T3 Masa 1",
            "category": "Masa",
            "zone_type": "table",
            "color_hex": "#8b5cf6",
            "capacity_alert": 4,
            "polygon": [[0.35, 0.15], [0.68, 0.15], [0.68, 0.85], [0.35, 0.85]],
        },
        {
            "id": "t3_staff_1",
            "name": "T3 Barista",
            "category": "Personel",
            "zone_type": "staff",
            "color_hex": "#ef4444",
            "capacity_alert": 2,
            "polygon": [[0.03, 0.10], [0.33, 0.10], [0.33, 0.88], [0.03, 0.88]],
        },
    ]
    assert (
        fresh_api_client.put(
            f"/api/v1/cameras/{cam_id}/zones",
            json={"mode": "cafe", "zones": cafe_zones},
        ).status_code
        == 200
    )
    re = fresh_api_client.post(f"/api/v1/cameras/{cam_id}/reanalyze", json={"mode": "cafe"})
    assert re.status_code == 200
    re_data = re.json()
    assert re_data["mode"] == "cafe"
    assert re_data["cafe_analytics"]["enabled"] is True
    assert re_data["cafe_analytics"]["tables_total"] == 1


@pytest.mark.f1
@pytest.mark.f2
@pytest.mark.f6
def test_t3_04_nextjs_polygon_save_coexists_with_legacy_index_ui(
    api_base_url: str,
    ui_base_url: str,
    api_client: httpx.Client,
    run_playwright_scenario: Callable[..., Dict],
) -> None:
    zone_name = "T3 Ortak Reyon"
    saas_res = run_playwright_scenario(
        "saas_polygon_draw_save_reload",
        ui_url=ui_base_url,
        zone_name=zone_name,
    )
    assert saas_res["data"]["saved"] is True
    assert saas_res["data"]["persisted_after_reload"] is True

    # Legacy frontend/index.html must continue loading cleanly without JS errors
    legacy_res = run_playwright_scenario("legacy_index", api_url=api_base_url)
    assert not legacy_res["console_errors"]
    assert not legacy_res["page_errors"]
    assert legacy_res["data"]["options_count"] >= 2

    # Clean up baseline zones via reset so shared session stays tidy
    api_client.post("/api/v1/cameras/grocery_main/zones/reset")


@pytest.mark.f3
@pytest.mark.f5
@pytest.mark.f6
def test_t3_05_nextjs_pos_upload_updates_backend_uploads_and_combined_charts(
    ui_base_url: str,
    api_client: httpx.Client,
    tmp_path: Path,
    run_playwright_scenario: Callable[..., Dict],
) -> None:
    csv_path = write_csv_bytes(tmp_path / "t3_ui_pos.csv", make_market_pos_csv())
    res = run_playwright_scenario(
        "saas_mode_switch_and_pos_upload",
        ui_url=ui_base_url,
        csv_path=csv_path,
    )
    assert res["data"]["csv_uploaded"] is True
    uploads = api_client.get("/api/v1/pos/uploads").json()["uploads"]
    assert any(u["filename"] == "t3_ui_pos.csv" for u in uploads)

    rep = api_client.get("/api/v1/reports/combined").json()
    assert rep["pos_source"] == "csv"


@pytest.mark.f3
@pytest.mark.f5
def test_t3_06_failed_csv_then_valid_csv_keeps_combined_report_pure(
    fresh_api_client: httpx.Client,
) -> None:
    bad = fresh_api_client.post(
        "/api/v1/pos/upload",
        files={"file": ("bad_row2.csv", make_invalid_quantity_row2_csv(), "text/csv")},
    )
    assert bad.status_code in (400, 422)
    assert fresh_api_client.get("/api/v1/reports/combined").json()["pos_source"] == "mock"

    good = fresh_api_client.post(
        "/api/v1/pos/upload",
        files={"file": ("valid_after_bad.csv", make_market_pos_csv(), "text/csv")},
    )
    assert good.status_code == 201
    summary = fresh_api_client.get("/api/v1/pos/summary").json()
    assert summary["source"] == "csv"
    assert summary["total_units"] == 10
    assert abs(summary["total_revenue_try"] - 585.0) < 0.01


@pytest.mark.f1
@pytest.mark.f2
@pytest.mark.f4
def test_t3_07_inline_zones_and_prompts_then_snapshot_and_zone_reset(
    fresh_api_client: httpx.Client,
    tmp_path: Path,
) -> None:
    clip = make_cafe_scene_mp4(tmp_path / "t3_inline.mp4", frames=15)
    inline_zones = [
        {
            "id": "inline_tbl",
            "name": "Inline Masa",
            "category": "Masa",
            "zone_type": "table",
            "color_hex": "#8b5cf6",
            "capacity_alert": 4,
            "polygon": [[0.2, 0.2], [0.8, 0.2], [0.8, 0.8], [0.2, 0.8]],
        }
    ]
    with clip.open("rb") as fh:
        up = fresh_api_client.post(
            "/api/v1/analyze",
            files={"file": (clip.name, fh, "video/mp4")},
            data={
                "camera_name": "T3 Inline Cam",
                "mode": "cafe",
                "zones_json": json.dumps(inline_zones),
                "text_prompts": "coffee cup, croissant",
            },
        )
    assert up.status_code == 200, up.text
    payload = up.json()
    cam_id = payload["camera_id"]

    snap = fresh_api_client.get(f"/api/v1/cameras/{cam_id}/snapshot")
    assert snap.status_code == 200 and snap.content[:3] == b"\xff\xd8\xff"

    reset = fresh_api_client.post(f"/api/v1/cameras/{cam_id}/zones/reset")
    assert reset.status_code == 200
    assert fresh_api_client.get(payload["annotated_video"]).status_code == 200


@pytest.mark.f2
@pytest.mark.f6
def test_t3_08_invalid_put_zones_does_not_corrupt_nextjs_reload(
    api_client: httpx.Client,
    ui_base_url: str,
    run_playwright_scenario: Callable[..., Dict],
) -> None:
    valid_before = api_client.get("/api/v1/cameras/grocery_main/zones").json()["zones"]

    bad_put = api_client.put(
        "/api/v1/cameras/grocery_main/zones",
        json={
            "zones": [
                {
                    "id": "corrupt_zone",
                    "name": "Kirik",
                    "category": "Test",
                    "zone_type": "market",
                    "color_hex": "#10b981",
                    "capacity_alert": 2,
                    "polygon": [[0.1, 0.1], [0.9, 0.9]],  # invalid < 3 points
                }
            ]
        },
    )
    assert bad_put.status_code in (400, 422)
    assert api_client.get("/api/v1/cameras/grocery_main/zones").json()["zones"] == valid_before

    ui_res = run_playwright_scenario("saas_dashboard_and_recharts", ui_url=ui_base_url)
    assert not ui_res["page_errors"]
    assert ui_res["data"]["surface_count"] >= 1
