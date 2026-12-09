"""Tier 4 — Real-World End-to-End Application Scenarios (6 scenarios)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Callable, Dict

import httpx
import pytest

from tests.e2e.fixtures.csv_gen import (
    make_full_turkish_pos_csv,
    make_missing_column_csv,
    write_csv_bytes,
)
from tests.e2e.fixtures.media_gen import make_dummy_txt, make_valid_mp4

pytestmark = [pytest.mark.tier4]


@pytest.mark.f1
@pytest.mark.f2
@pytest.mark.f6
def test_t4_s01_market_store_owner_onboarding_flow(
    api_base_url: str,
    ui_base_url: str,
    api_client: httpx.Client,
    run_playwright_scenario: Callable[..., Dict],
) -> None:
    """Scenario 1: Market dashboard -> draw & save 'Test Reyon' -> reload persistence -> reanalyze -> legacy /."""
    dash = run_playwright_scenario("saas_dashboard_and_recharts", ui_url=ui_base_url)
    assert not dash["console_errors"] and not dash["page_errors"]
    assert dash["data"]["surface_count"] >= 1

    poly = run_playwright_scenario(
        "saas_polygon_draw_save_reload",
        ui_url=ui_base_url,
        zone_name="Test Reyon",
    )
    assert poly["data"]["saved"] is True
    assert poly["data"]["persisted_after_reload"] is True

    re = api_client.post("/api/v1/cameras/store_aisle/reanalyze")
    assert re.status_code == 200

    legacy = run_playwright_scenario("legacy_index", api_url=api_base_url)
    assert not legacy["console_errors"] and not legacy["page_errors"]
    assert legacy["data"]["options_count"] >= 2


@pytest.mark.f1
@pytest.mark.f4
@pytest.mark.f6
def test_t4_s02_cafe_owner_full_operations_workflow(
    api_client: httpx.Client,
    ui_base_url: str,
    project_root: Path,
    run_playwright_scenario: Callable[..., Dict],
) -> None:
    """Scenario 2: Cafe mode analysis with table+staff zones & text_prompts -> verify occupancy/alerts in API & UI."""
    raw_dir = project_root / "data" / "raw"
    cafe_clips = sorted(raw_dir.glob("*cafe*.mp4")) if raw_dir.exists() else []
    target_clip = cafe_clips[0] if cafe_clips else (raw_dir / "store-aisle-detection.mp4")
    assert target_clip.exists(), f"Cafe demo video missing: {target_clip}"

    zones = [
        {
            "id": "cafe_table_1",
            "name": "Pencere Masa 1",
            "category": "Kafe Masa",
            "zone_type": "table",
            "color_hex": "#8b5cf6",
            "capacity_alert": 4,
            "polygon": [[0.04, 0.10], [0.60, 0.10], [0.60, 0.90], [0.04, 0.90]],
        },
        {
            "id": "cafe_staff_bar",
            "name": "Barista Alani",
            "category": "Personel",
            "zone_type": "staff",
            "color_hex": "#ef4444",
            "capacity_alert": 2,
            "polygon": [[0.65, 0.10], [0.96, 0.10], [0.96, 0.90], [0.65, 0.90]],
        },
    ]
    with target_clip.open("rb") as fh:
        resp = api_client.post(
            "/api/v1/analyze",
            files={"file": (target_clip.name, fh, "video/mp4")},
            data={
                "camera_name": "T4 Kafe Vardiya",
                "mode": "cafe",
                "zones_json": json.dumps(zones),
                "text_prompts": "coffee cup, pastry",
            },
        )
    assert resp.status_code == 200, resp.text
    data = resp.json()
    cafe = data["cafe_analytics"]
    assert cafe["enabled"] is True
    assert cafe["tables_total"] == 1
    assert cafe["uncollected_alerts_count"] >= 1
    assert any(a["category"] == "Toplanmamis Masa" for a in data["alerts"])

    # Also verify Cafe UI mode view renders without errors
    dash = run_playwright_scenario("saas_dashboard_and_recharts", ui_url=ui_base_url)
    assert not dash["page_errors"]


@pytest.mark.f3
@pytest.mark.f5
@pytest.mark.f6
def test_t4_s03_pos_csv_integration_and_conversion_intelligence_flow(
    fresh_api_client: httpx.Client,
) -> None:
    """Scenario 3: Mock fallback -> Turkish POS CSV upload -> summary + combined CV/POS fusion switch."""
    pre_rep = fresh_api_client.get("/api/v1/reports/combined", params={"camera_id": "store_aisle"}).json()
    assert pre_rep["pos_source"] == "mock"

    up = fresh_api_client.post(
        "/api/v1/pos/upload",
        files={"file": ("turkish_cafe_shift.csv", make_full_turkish_pos_csv(bom=True), "text/csv")},
        data={"camera_id": "store_aisle"},
    )
    assert up.status_code == 201, up.text

    uploads = fresh_api_client.get("/api/v1/pos/uploads").json()["uploads"]
    assert len(uploads) == 1 and uploads[0]["filename"] == "turkish_cafe_shift.csv"

    summary = fresh_api_client.get("/api/v1/pos/summary", params={"camera_id": "store_aisle"}).json()
    assert summary["source"] == "csv"
    assert abs(summary["total_revenue_try"] - 1235.5) < 0.01

    post_rep = fresh_api_client.get("/api/v1/reports/combined", params={"camera_id": "store_aisle"}).json()
    assert post_rep["pos_source"] == "csv"
    assert len(post_rep["hourly_fusion"]) >= 1
    assert len(post_rep["insights"]) >= 1


@pytest.mark.f1
@pytest.mark.f2
@pytest.mark.f3
def test_t4_s04_production_resilience_under_bad_inputs_then_valid_recovery(
    fresh_api_client: httpx.Client,
    tmp_path: Path,
) -> None:
    """Scenario 4: Reject .txt video, missing-column CSV, and 2-point polygon, then process valid video + CSV."""
    bad_txt = make_dummy_txt(tmp_path / "wrong.txt")
    with bad_txt.open("rb") as fh:
        r_vid = fresh_api_client.post(
            "/api/v1/analyze",
            files={"file": ("wrong.txt", fh, "text/plain")},
            data={"camera_name": "Bad", "mode": "market"},
        )
    assert r_vid.status_code in (400, 422)

    r_csv = fresh_api_client.post(
        "/api/v1/pos/upload",
        files={"file": ("bad.csv", make_missing_column_csv(), "text/csv")},
    )
    assert r_csv.status_code in (400, 422)

    r_poly = fresh_api_client.put(
        "/api/v1/cameras/grocery_main/zones",
        json={
            "zones": [
                {
                    "id": "bad2",
                    "name": "Bad2",
                    "category": "Test",
                    "zone_type": "market",
                    "color_hex": "#10b981",
                    "capacity_alert": 1,
                    "polygon": [[0.1, 0.1], [0.5, 0.5]],
                }
            ]
        },
    )
    assert r_poly.status_code in (400, 422)
    assert len(fresh_api_client.get("/api/v1/pos/uploads").json()["uploads"]) == 0

    # Immediate valid recovery
    valid_clip = make_valid_mp4(tmp_path / "recovery.mp4", frames=15)
    with valid_clip.open("rb") as fh:
        ok_vid = fresh_api_client.post(
            "/api/v1/analyze",
            files={"file": (valid_clip.name, fh, "video/mp4")},
            data={"camera_name": "Recovery Cam", "mode": "market"},
        )
    assert ok_vid.status_code == 200

    ok_csv = fresh_api_client.post(
        "/api/v1/pos/upload",
        files={"file": ("recovery.csv", make_full_turkish_pos_csv(), "text/csv")},
    )
    assert ok_csv.status_code == 201


@pytest.mark.f2
@pytest.mark.f6
def test_t4_s05_zone_reset_and_recovery_flow(
    api_client: httpx.Client,
    ui_base_url: str,
    run_playwright_scenario: Callable[..., Dict],
) -> None:
    """Scenario 5: Custom polygon edit -> reanalyze -> UI/API zone reset -> reload verifies baseline."""
    baseline = api_client.post("/api/v1/cameras/grocery_main/zones/reset").json()["zones"]
    baseline_ids = [z["id"] for z in baseline]

    custom = [
        {
            "id": "temp_s05_zone",
            "name": "Gecici S05 Reyonu",
            "category": "Test",
            "zone_type": "market",
            "color_hex": "#06b6d4",
            "capacity_alert": 5,
            "polygon": [[0.15, 0.15], [0.85, 0.15], [0.85, 0.85], [0.15, 0.85]],
        }
    ]
    assert api_client.put("/api/v1/cameras/grocery_main/zones", json={"zones": custom}).status_code == 200

    reset_ui = run_playwright_scenario("saas_zone_reset", ui_url=ui_base_url)
    assert not reset_ui["page_errors"]
    assert reset_ui["data"]["reset_ok"] is True

    after_ids = [z["id"] for z in api_client.get("/api/v1/cameras/grocery_main/zones").json()["zones"]]
    assert after_ids == baseline_ids


@pytest.mark.f1
@pytest.mark.f4
@pytest.mark.f5
@pytest.mark.f6
@pytest.mark.f7
def test_t4_s06_entrepreneurship_jury_demo_preflight(
    api_client: httpx.Client,
    api_base_url: str,
    ui_base_url: str,
    deliverable_pptx_path: Path,
    run_playwright_scenario: Callable[..., Dict],
    run_pptx_inspector: Callable[[Path, bool], Dict],
) -> None:
    """Scenario 6: Full-stack jury pre-flight check across API, legacy UI, Next.js SaaS, and Turkish .pptx."""
    health = api_client.get("/api/v1/health")
    assert health.status_code == 200 and health.json()["status"] == "ok"

    assert api_client.get("/").status_code == 200
    assert api_client.get("/api/v1/cameras/grocery_main").status_code == 200
    assert api_client.get("/api/v1/cameras/store_aisle").status_code == 200
    assert api_client.get("/api/v1/reports/combined", params={"camera_id": "grocery_main"}).status_code == 200

    legacy = run_playwright_scenario("legacy_index", api_url=api_base_url)
    assert not legacy["console_errors"] and not legacy["page_errors"]

    saas = run_playwright_scenario("saas_dashboard_and_recharts", ui_url=ui_base_url)
    assert not saas["console_errors"] and not saas["page_errors"]
    assert saas["data"]["surface_count"] >= 1

    assert deliverable_pptx_path.exists(), f"Missing pitch deck: {deliverable_pptx_path}"
    deck = run_pptx_inspector(deliverable_pptx_path, False)
    assert deck["slide_count"] >= 6
    assert not deck["placeholders_found"]
    assert not deck["secrets_found"]
    text = deck["all_text_combined"].lower()
    assert "kvkk" in text and "6698" in text and ("v-count" in text or "vcount" in text)
