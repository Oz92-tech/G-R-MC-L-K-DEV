"""F5 — Combined CV + POS Reporting & DB Fusion E2E tests (Tier 1 & Tier 2)."""

from __future__ import annotations

import httpx
import pytest

from tests.e2e.fixtures.csv_gen import make_full_turkish_pos_csv, make_market_pos_csv

pytestmark = [pytest.mark.f5]


# ---------------------------------------------------------------------------
# Tier 1 — Happy Path (5 tests)
# ---------------------------------------------------------------------------


@pytest.mark.tier1
def test_f5_t1_01_combined_report_before_csv_uses_mock_fallback(fresh_api_client: httpx.Client) -> None:
    resp = fresh_api_client.get("/api/v1/reports/combined", params={"camera_id": "grocery_main"})
    assert resp.status_code == 200, resp.text
    data = resp.json()
    assert data["camera_id"] == "grocery_main"
    assert data["pos_source"] == "mock"
    for key in ("kpis", "hourly_fusion", "zone_conversion", "funnel", "insights"):
        assert key in data, f"Missing combined report key: {key}"


@pytest.mark.tier1
def test_f5_t1_02_combined_report_switches_to_csv_after_camera_upload(
    fresh_api_client: httpx.Client,
) -> None:
    csv_bytes = make_market_pos_csv()
    up = fresh_api_client.post(
        "/api/v1/pos/upload",
        files={"file": ("market_pos.csv", csv_bytes, "text/csv")},
        data={"camera_id": "grocery_main"},
    )
    assert up.status_code == 201, up.text

    resp = fresh_api_client.get("/api/v1/reports/combined", params={"camera_id": "grocery_main"})
    assert resp.status_code == 200, resp.text
    data = resp.json()
    assert data["pos_source"] == "csv"
    assert len(data["hourly_fusion"]) >= 1
    assert len(data["zone_conversion"]) >= 1


@pytest.mark.tier1
def test_f5_t1_03_combined_report_for_cafe_camera_includes_cafe_analytics(
    fresh_api_client: httpx.Client,
) -> None:
    assert (
        fresh_api_client.post(
            "/api/v1/pos/upload",
            files={"file": ("cafe_pos.csv", make_full_turkish_pos_csv(), "text/csv")},
            data={"camera_id": "store_aisle"},
        ).status_code
        == 201
    )
    # Trigger cafe reanalyze so cafe_analytics is populated on store_aisle
    assert (
        fresh_api_client.post("/api/v1/cameras/store_aisle/reanalyze", json={"mode": "cafe"}).status_code == 200
    )

    resp = fresh_api_client.get("/api/v1/reports/combined", params={"camera_id": "store_aisle"})
    assert resp.status_code == 200, resp.text
    data = resp.json()
    assert data["pos_source"] == "csv"
    assert isinstance(data.get("cafe_analytics"), dict)
    assert data["cafe_analytics"].get("enabled") is True


@pytest.mark.tier1
def test_f5_t1_04_reanalyze_fuses_uploaded_pos_db_transactions(fresh_api_client: httpx.Client) -> None:
    assert (
        fresh_api_client.post(
            "/api/v1/pos/upload",
            files={"file": ("cafe_fusion.csv", make_full_turkish_pos_csv(), "text/csv")},
            data={"camera_id": "store_aisle"},
        ).status_code
        == 201
    )

    re_resp = fresh_api_client.post("/api/v1/cameras/store_aisle/reanalyze", json={"mode": "cafe"})
    assert re_resp.status_code == 200, re_resp.text
    payload = re_resp.json()
    assert payload.get("pos_source") == "csv"
    # Verify real CSV product names appear in fused consumption_ranking
    all_top_items = " ".join(
        " ".join(row.get("top_products", [])) for row in payload.get("consumption_ranking", [])
    )
    assert any(
        prod in all_top_items
        for prod in ("Türk Kahvesi", "Çilekli Cheesecake", "Soğuk Sandviç", "Buzlu Americano")
    ), f"Expected real CSV products in consumption_ranking, got: {all_top_items}"


@pytest.mark.tier1
def test_f5_t1_05_global_pos_upload_fuses_across_cameras(fresh_api_client: httpx.Client) -> None:
    # Upload without camera_id -> global store POS
    assert (
        fresh_api_client.post(
            "/api/v1/pos/upload",
            files={"file": ("store_global.csv", make_market_pos_csv(), "text/csv")},
        ).status_code
        == 201
    )

    r_grocery = fresh_api_client.get("/api/v1/reports/combined", params={"camera_id": "grocery_main"})
    r_aisle = fresh_api_client.get("/api/v1/reports/combined", params={"camera_id": "store_aisle"})
    assert r_grocery.status_code == 200 and r_aisle.status_code == 200
    assert r_grocery.json()["pos_source"] == "csv"
    assert r_aisle.json()["pos_source"] == "csv"


# ---------------------------------------------------------------------------
# Tier 2 — Negative, Boundary & Edge Cases (5 tests)
# ---------------------------------------------------------------------------


@pytest.mark.tier2
def test_f5_t2_01_combined_report_unknown_camera_returns_404(fresh_api_client: httpx.Client) -> None:
    resp = fresh_api_client.get("/api/v1/reports/combined", params={"camera_id": "nonexistent_cam_e2e"})
    assert resp.status_code == 404


@pytest.mark.tier2
def test_f5_t2_02_combined_report_invalid_camera_id_rejected(fresh_api_client: httpx.Client) -> None:
    resp = fresh_api_client.get("/api/v1/reports/combined", params={"camera_id": "../../etc/passwd"})
    assert resp.status_code in (400, 404, 422)


@pytest.mark.tier2
def test_f5_t2_03_combined_report_default_camera_works_with_zero_uploads(
    fresh_api_client: httpx.Client,
) -> None:
    resp = fresh_api_client.get("/api/v1/reports/combined")
    assert resp.status_code == 200
    data = resp.json()
    assert data["pos_source"] == "mock"


@pytest.mark.tier2
def test_f5_t2_04_camera_a_pos_upload_does_not_overwrite_camera_b_scope(
    fresh_api_client: httpx.Client,
) -> None:
    # Upload scoped specifically to grocery_main
    assert (
        fresh_api_client.post(
            "/api/v1/pos/upload",
            files={"file": ("only_grocery.csv", make_market_pos_csv(), "text/csv")},
            data={"camera_id": "grocery_main"},
        ).status_code
        == 201
    )

    sum_a = fresh_api_client.get("/api/v1/pos/summary", params={"camera_id": "grocery_main"}).json()
    sum_b = fresh_api_client.get("/api/v1/pos/summary", params={"camera_id": "store_aisle"}).json()
    assert sum_a["source"] == "csv"
    assert sum_b["source"] == "mock"


@pytest.mark.tier2
def test_f5_t2_05_pos_summary_unknown_camera_handles_gracefully_without_500(
    fresh_api_client: httpx.Client,
) -> None:
    resp = fresh_api_client.get("/api/v1/pos/summary", params={"camera_id": "unknown_cam_filter"})
    assert resp.status_code in (200, 404)
    if resp.status_code == 200:
        assert resp.json()["source"] in ("mock", "csv")
