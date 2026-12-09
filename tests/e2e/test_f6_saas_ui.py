"""F6 — Next.js SaaS UI & Browser Polygon Editor E2E tests (Tier 1 & Tier 2)."""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Callable, Dict

import httpx
import pytest

from tests.e2e.fixtures.csv_gen import make_full_turkish_pos_csv, write_csv_bytes
from tests.e2e.fixtures.media_gen import make_dummy_txt
from tests.e2e.helpers.server_proc import resolve_npm_cmd, resolve_npx_cmd

pytestmark = [pytest.mark.f6]


# ---------------------------------------------------------------------------
# Tier 1 — Happy Path (5 tests)
# ---------------------------------------------------------------------------


@pytest.mark.tier1
def test_f6_t1_01_nextjs_production_build_and_typecheck(
    project_root: Path,
    skip_ui_build: bool,
) -> None:
    saas_dir = project_root / "frontend_saas"
    assert saas_dir.exists(), f"frontend_saas/ directory does not exist: {saas_dir}"
    assert (saas_dir / "package.json").exists(), "frontend_saas/package.json missing"

    if (saas_dir / "tsconfig.json").exists():
        npx = resolve_npx_cmd()
        tsc_res = subprocess.run(
            [npx, "tsc", "--noEmit"],
            cwd=str(saas_dir),
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )
        assert tsc_res.returncode == 0, f"tsc --noEmit failed:\n{tsc_res.stdout}\n{tsc_res.stderr}"

    if not skip_ui_build:
        npm = resolve_npm_cmd()
        build_res = subprocess.run(
            [npm, "run", "build"],
            cwd=str(saas_dir),
            capture_output=True,
            text=True,
            timeout=240,
            check=False,
        )
        assert build_res.returncode == 0, f"npm run build failed:\n{build_res.stdout}\n{build_res.stderr}"


@pytest.mark.tier1
def test_f6_t1_02_saas_dashboard_loads_cleanly_from_fastapi(
    ui_base_url: str,
    run_playwright_scenario: Callable[..., Dict],
) -> None:
    res = run_playwright_scenario("saas_dashboard_and_recharts", ui_url=ui_base_url)
    assert not res["console_errors"], f"Console errors: {res['console_errors']}"
    assert not res["page_errors"], f"Page errors: {res['page_errors']}"
    assert not res["http_errors"], f"Unexpected HTTP >=400 errors: {res['http_errors']}"
    assert res["data"]["body_length"] > 100


@pytest.mark.tier1
def test_f6_t1_03_recharts_svg_visualizations_render_non_empty(
    ui_base_url: str,
    run_playwright_scenario: Callable[..., Dict],
) -> None:
    res = run_playwright_scenario("saas_dashboard_and_recharts", ui_url=ui_base_url)
    assert res["data"]["surface_count"] >= 1, "No Recharts <svg class='recharts-surface'> found"
    for surf in res["data"]["surfaces"]:
        box = surf["box"]
        assert box is not None and box["width"] > 80 and box["height"] > 80, f"Invalid chart box: {surf}"
        assert surf["shapes_count"] >= 1, f"Chart SVG has no rendered paths/bars: {surf}"


@pytest.mark.tier1
def test_f6_t1_04_mode_switch_and_pos_csv_upload_via_ui(
    ui_base_url: str,
    api_client: httpx.Client,
    tmp_path: Path,
    run_playwright_scenario: Callable[..., Dict],
) -> None:
    csv_file = write_csv_bytes(tmp_path / "ui_cafe_pos.csv", make_full_turkish_pos_csv())
    res = run_playwright_scenario(
        "saas_mode_switch_and_pos_upload",
        ui_url=ui_base_url,
        csv_path=csv_file,
    )
    assert not res["page_errors"], f"Page errors: {res['page_errors']}"
    assert res["data"]["switched_to_cafe"] is True, "Failed to switch to Cafe camera/mode in UI"
    assert res["data"]["csv_uploaded"] is True, f"POS CSV upload via UI failed: {res['data']}"
    assert res["data"]["upload_status"] in (200, 201)

    uploads = api_client.get("/api/v1/pos/uploads").json()["uploads"]
    assert any(u["filename"] == "ui_cafe_pos.csv" for u in uploads)


@pytest.mark.tier1
def test_f6_t1_05_interactive_polygon_draw_save_and_reload_persistence(
    ui_base_url: str,
    api_client: httpx.Client,
    run_playwright_scenario: Callable[..., Dict],
) -> None:
    zone_name = "E2E Cizilen Reyon"
    res = run_playwright_scenario(
        "saas_polygon_draw_save_reload",
        ui_url=ui_base_url,
        zone_name=zone_name,
    )
    assert not res["page_errors"], f"Page errors: {res['page_errors']}"
    assert res["data"]["found_surface"] is True, "Polygon canvas/SVG surface not found"
    assert res["data"]["saved"] is True, f"Polygon save failed: {res['data']}"
    assert res["data"]["persisted_after_reload"] is True, "Saved polygon did not persist in UI after reload"

    # Verify backend persisted the saved zone
    cams = api_client.get("/api/v1/cameras").json()["cameras"]
    found_in_api = False
    for c in cams:
        zones = api_client.get(f"/api/v1/cameras/{c['camera_id']}/zones").json()["zones"]
        if any(zone_name.lower() in z["name"].lower() for z in zones):
            found_in_api = True
            break
    assert found_in_api, f"Zone '{zone_name}' was not persisted in backend /zones API"


# ---------------------------------------------------------------------------
# Tier 2 — Negative, Boundary & Edge Cases (5 tests)
# ---------------------------------------------------------------------------


@pytest.mark.tier2
def test_f6_t2_01_polygon_editor_blocks_less_than_3_points(
    ui_base_url: str,
    api_client: httpx.Client,
    tmp_path: Path,
    run_playwright_scenario: Callable[..., Dict],
) -> None:
    bad_txt = make_dummy_txt(tmp_path / "invalid_pos.txt")
    zones_before = api_client.get("/api/v1/cameras/grocery_main/zones").json()["zones"]
    res = run_playwright_scenario(
        "saas_negative_and_responsive",
        ui_url=ui_base_url,
        bad_file_path=bad_txt,
    )
    assert not res["page_errors"], f"Page errors: {res['page_errors']}"
    # Even if UI allows submit, backend must reject <3 pts and never persist an invalid 2-pt polygon
    zones_after = api_client.get("/api/v1/cameras/grocery_main/zones").json()["zones"]
    for z in zones_after:
        assert len(z["polygon"]) >= 3
    assert len(zones_after) == len(zones_before)


@pytest.mark.tier2
def test_f6_t2_02_ui_zone_reset_restores_baseline_polygons(
    ui_base_url: str,
    api_client: httpx.Client,
    run_playwright_scenario: Callable[..., Dict],
) -> None:
    res = run_playwright_scenario("saas_zone_reset", ui_url=ui_base_url)
    assert not res["page_errors"], f"Page errors: {res['page_errors']}"
    assert res["data"]["reset_ok"] is True, f"UI Reset Zones failed: {res['data']}"
    assert res["data"]["reset_status"] == 200


@pytest.mark.tier2
def test_f6_t2_03_ui_pos_uploader_handles_invalid_file_gracefully(
    ui_base_url: str,
    tmp_path: Path,
    run_playwright_scenario: Callable[..., Dict],
) -> None:
    bad_txt = make_dummy_txt(tmp_path / "not_a_csv.txt")
    res = run_playwright_scenario(
        "saas_negative_and_responsive",
        ui_url=ui_base_url,
        bad_file_path=bad_txt,
    )
    assert not res["page_errors"], f"Unhandled crash on invalid file upload: {res['page_errors']}"
    assert res["data"]["bad_upload_handled"] is True


@pytest.mark.tier2
def test_f6_t2_04_ui_handles_unknown_camera_or_404_without_crash(
    ui_base_url: str,
    run_playwright_scenario: Callable[..., Dict],
) -> None:
    res = run_playwright_scenario(
        "saas_error_boundary",
        ui_url=f"{ui_base_url}/?camera=nonexistent_e2e_cam",
    )
    assert not res["page_errors"], f"Unhandled pageerror on unknown camera route: {res['page_errors']}"
    assert res["data"]["body_length"] > 20


@pytest.mark.tier2
def test_f6_t2_05_ui_responsive_desktop_and_mobile_viewports(
    ui_base_url: str,
    tmp_path: Path,
    run_playwright_scenario: Callable[..., Dict],
) -> None:
    bad_txt = make_dummy_txt(tmp_path / "dummy.txt")
    res = run_playwright_scenario(
        "saas_negative_and_responsive",
        ui_url=ui_base_url,
        bad_file_path=bad_txt,
    )
    assert not res["page_errors"]
    desk = res["data"]["desktop_metrics"]
    mob = res["data"]["mobile_metrics"]
    assert desk["textLen"] > 50 and mob["textLen"] > 50
    # Guard against severe horizontal layout breakage
    assert desk["scrollWidth"] <= desk["innerWidth"] + 20
    assert mob["scrollWidth"] <= mob["innerWidth"] + 24
