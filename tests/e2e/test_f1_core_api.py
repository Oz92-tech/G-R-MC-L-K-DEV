"""F1 — Preserved Core API & Static UI E2E tests (Tier 1 & Tier 2)."""

from __future__ import annotations

from pathlib import Path
from typing import Callable, Dict

import httpx
import pytest

from tests.e2e.fixtures.media_gen import make_corrupt_mp4, make_dummy_txt, make_empty_file, make_valid_mp4

pytestmark = [pytest.mark.f1]

PHASE1_CAMERA_REQUIRED_KEYS = {
    "camera_id",
    "name",
    "mode",
    "source_video",
    "annotated_video",
    "heatmap_image",
    "kvkk_anonymized",
    "updated_at",
    "video_meta",
    "kpis",
    "zones",
    "timeline",
    "hourly_projection",
    "consumption_ranking",
    "funnel",
    "detected_items",
    "alerts",
}


# ---------------------------------------------------------------------------
# Tier 1 — Happy Path (6 tests)
# ---------------------------------------------------------------------------


@pytest.mark.tier1
@pytest.mark.smoke
def test_f1_t1_01_root_serves_legacy_index_html(api_client: httpx.Client) -> None:
    resp = api_client.get("/")
    assert resp.status_code == 200
    assert "text/html" in resp.headers.get("content-type", "")
    html = resp.text
    assert "Retail Vision AI" in html
    for dom_id in ("cameraSelect", "uploadForm", "demoVideo", "timelineChart", "hourlyChart", "consumptionChart"):
        assert dom_id in html


@pytest.mark.tier1
@pytest.mark.smoke
def test_f1_t1_02_health_endpoint_contract(api_client: httpx.Client) -> None:
    resp = api_client.get("/api/v1/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "ok"
    assert data["service"] == "retail-vision-mvp"
    assert isinstance(data["cameras_ready"], int) and data["cameras_ready"] >= 2
    # M1 additive readiness metrics
    assert data.get("db_status") == "ok"
    assert isinstance(data.get("pos_records"), int) and data["pos_records"] >= 0


@pytest.mark.tier1
@pytest.mark.smoke
def test_f1_t1_03_list_cameras_preserves_phase1_fields(api_client: httpx.Client) -> None:
    resp = api_client.get("/api/v1/cameras")
    assert resp.status_code == 200
    body = resp.json()
    assert isinstance(body.get("cameras"), list)
    cam_map = {c["camera_id"]: c for c in body["cameras"]}
    assert "grocery_main" in cam_map
    assert "store_aisle" in cam_map
    for cam in cam_map.values():
        for key in ("camera_id", "name", "mode", "unique_visitors", "peak_occupancy", "avg_dwell_sec", "updated_at"):
            assert key in cam


@pytest.mark.tier1
@pytest.mark.smoke
def test_f1_t1_04_get_camera_detail_preserves_full_phase1_schema(api_client: httpx.Client) -> None:
    resp = api_client.get("/api/v1/cameras/grocery_main")
    assert resp.status_code == 200
    payload = resp.json()
    missing = PHASE1_CAMERA_REQUIRED_KEYS - set(payload.keys())
    assert not missing, f"Missing Phase 1 keys: {missing}"
    assert payload["kvkk_anonymized"] is True
    for k in ("unique_visitors", "peak_occupancy", "avg_dwell_sec", "hottest_zone", "peak_hour", "conversion_rate_pct"):
        assert k in payload["kpis"]
    for k in ("width", "height", "fps", "source_frames", "processed_frames", "duration_sec", "model"):
        assert k in payload["video_meta"]
    for k in ("store_entry", "zone_engaged", "checkout_reached", "purchased", "conversion_rate_pct"):
        assert k in payload["funnel"]


@pytest.mark.tier1
@pytest.mark.smoke
def test_f1_t1_05_media_serves_processed_video_and_heatmap(api_client: httpx.Client) -> None:
    v_resp = api_client.get("/media/annotated_grocery_main.mp4")
    assert v_resp.status_code == 200
    assert len(v_resp.content) > 1024
    assert "video" in v_resp.headers.get("content-type", "") or "octet-stream" in v_resp.headers.get("content-type", "")

    h_resp = api_client.get("/media/heatmap_grocery_main.png")
    assert h_resp.status_code == 200
    assert h_resp.content[:8] == b"\x89PNG\r\n\x1a\n"


@pytest.mark.tier1
@pytest.mark.smoke
def test_f1_t1_06_analyze_upload_and_legacy_ui_playwright(
    api_client: httpx.Client,
    api_base_url: str,
    tmp_path: Path,
    run_playwright_scenario: Callable[..., Dict],
) -> None:
    clip = make_valid_mp4(tmp_path / "e2e_market_clip.mp4", frames=15, width=320, height=240)
    with clip.open("rb") as fh:
        resp = api_client.post(
            "/api/v1/analyze",
            files={"file": (clip.name, fh, "video/mp4")},
            data={"camera_name": "E2E Market Clip", "mode": "market"},
        )
    assert resp.status_code == 200, resp.text
    payload = resp.json()
    missing = PHASE1_CAMERA_REQUIRED_KEYS - set(payload.keys())
    assert not missing, f"Analyze payload missing keys: {missing}"
    assert payload["kvkk_anonymized"] is True
    assert payload["annotated_video"].startswith("/media/")
    assert payload["heatmap_image"].startswith("/media/")

    # Verify newly generated media is retrievable
    assert api_client.get(payload["annotated_video"]).status_code == 200
    assert api_client.get(payload["heatmap_image"]).status_code == 200

    # Verify preserved legacy frontend/index.html renders in real headless Chromium without JS errors
    pw_res = run_playwright_scenario("legacy_index", api_url=api_base_url)
    assert not pw_res["console_errors"], f"Console errors: {pw_res['console_errors']}"
    assert not pw_res["page_errors"], f"Page errors: {pw_res['page_errors']}"
    assert not pw_res["http_errors"], f"HTTP errors: {pw_res['http_errors']}"
    assert pw_res["data"]["options_count"] >= 2
    assert pw_res["data"]["kpi_visitors"] not in ("", "—")
    for chart_id, box in pw_res["data"]["chart_boxes"].items():
        assert box is not None and box["width"] > 50 and box["height"] > 50, f"Chart {chart_id} failed to render: {box}"


# ---------------------------------------------------------------------------
# Tier 2 — Negative, Boundary & Edge Cases (6 tests)
# ---------------------------------------------------------------------------


@pytest.mark.tier2
def test_f1_t2_01_unknown_camera_returns_404(api_client: httpx.Client) -> None:
    resp = api_client.get("/api/v1/cameras/nonexistent_cam_999")
    assert resp.status_code == 404


@pytest.mark.tier2
def test_f1_t2_02_camera_id_path_traversal_rejected(api_client: httpx.Client) -> None:
    for bad_id in ("..%2F..%2Fetc", "bad$cam!id", "cam with spaces"):
        resp = api_client.get(f"/api/v1/cameras/{bad_id}")
        assert resp.status_code in (400, 404, 422), f"Unexpected {resp.status_code} for {bad_id}"


@pytest.mark.tier2
def test_f1_t2_03_media_traversal_and_missing_file_blocked(api_client: httpx.Client) -> None:
    miss = api_client.get("/media/definitely_missing_e2e_file.mp4")
    assert miss.status_code == 404

    trav = api_client.get("/media/..%2F..%2Fconfigs%2Fzones_config.json")
    assert trav.status_code in (400, 404, 422)
    assert "fresh_produce" not in trav.text


@pytest.mark.tier2
def test_f1_t2_04_analyze_rejects_invalid_extension(api_client: httpx.Client, tmp_path: Path) -> None:
    txt_file = make_dummy_txt(tmp_path / "not_a_video.txt")
    with txt_file.open("rb") as fh:
        resp = api_client.post(
            "/api/v1/analyze",
            files={"file": ("not_a_video.txt", fh, "text/plain")},
            data={"camera_name": "Bad Ext", "mode": "market"},
        )
    assert resp.status_code in (400, 422)


@pytest.mark.tier2
def test_f1_t2_05_analyze_rejects_empty_and_corrupt_mp4_without_crash(
    api_client: httpx.Client,
    tmp_path: Path,
) -> None:
    empty_mp4 = make_empty_file(tmp_path / "empty_clip.mp4")
    with empty_mp4.open("rb") as fh:
        r_empty = api_client.post(
            "/api/v1/analyze",
            files={"file": ("empty_clip.mp4", fh, "video/mp4")},
            data={"camera_name": "Empty Clip", "mode": "market"},
        )
    assert r_empty.status_code in (400, 422), f"Expected 4xx on 0-byte mp4, got {r_empty.status_code}"

    corrupt_mp4 = make_corrupt_mp4(tmp_path / "corrupt_clip.mp4")
    with corrupt_mp4.open("rb") as fh:
        r_corrupt = api_client.post(
            "/api/v1/analyze",
            files={"file": ("corrupt_clip.mp4", fh, "video/mp4")},
            data={"camera_name": "Corrupt Clip", "mode": "market"},
        )
    assert r_corrupt.status_code in (400, 422), f"Expected 4xx on corrupt mp4, got {r_corrupt.status_code}"

    # Server must remain healthy after bad media rejections
    assert api_client.get("/api/v1/health").status_code == 200


@pytest.mark.tier2
def test_f1_t2_06_analyze_rejects_invalid_mode_and_malformed_zones_json(
    api_client: httpx.Client,
    tmp_path: Path,
) -> None:
    clip = make_valid_mp4(tmp_path / "mode_test.mp4", frames=10)
    with clip.open("rb") as fh:
        r_mode = api_client.post(
            "/api/v1/analyze",
            files={"file": ("mode_test.mp4", fh, "video/mp4")},
            data={"camera_name": "Bad Mode", "mode": "spaceship_mode"},
        )
    assert r_mode.status_code in (400, 422), f"Expected 4xx on invalid mode, got {r_mode.status_code}"

    with clip.open("rb") as fh:
        r_json = api_client.post(
            "/api/v1/analyze",
            files={"file": ("mode_test.mp4", fh, "video/mp4")},
            data={"camera_name": "Bad Zones JSON", "mode": "market", "zones_json": "{not valid json"},
        )
    assert r_json.status_code in (400, 422), f"Expected 4xx on malformed zones_json, got {r_json.status_code}"
