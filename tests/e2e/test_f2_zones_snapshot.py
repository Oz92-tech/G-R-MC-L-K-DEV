"""F2 — Zone Management & Snapshot APIs E2E tests (Tier 1 & Tier 2)."""

from __future__ import annotations

import httpx
import pytest

pytestmark = [pytest.mark.f2]


# ---------------------------------------------------------------------------
# Tier 1 — Happy Path (5 tests)
# ---------------------------------------------------------------------------


@pytest.mark.tier1
def test_f2_t1_01_get_camera_zones_returns_valid_config(fresh_api_client: httpx.Client) -> None:
    resp = fresh_api_client.get("/api/v1/cameras/grocery_main/zones")
    assert resp.status_code == 200
    data = resp.json()
    assert data["camera_id"] == "grocery_main"
    assert data["mode"] in ("market", "cafe")
    assert isinstance(data["zones"], list) and len(data["zones"]) >= 1
    for z in data["zones"]:
        assert z["id"]
        assert z["name"]
        assert len(z["polygon"]) >= 3
        for pt in z["polygon"]:
            assert len(pt) == 2
            assert 0.0 <= pt[0] <= 1.0 and 0.0 <= pt[1] <= 1.0


@pytest.mark.tier1
def test_f2_t1_02_put_zones_persists_custom_polygon(fresh_api_client: httpx.Client) -> None:
    custom_zones = [
        {
            "id": "e2e_custom_shelf",
            "name": "E2E Ozel Reyon",
            "category": "Atistirmalik",
            "zone_type": "market",
            "color_hex": "#22c55e",
            "capacity_alert": 6,
            "polygon": [[0.1, 0.1], [0.5, 0.1], [0.5, 0.6], [0.1, 0.6]],
        }
    ]
    put_resp = fresh_api_client.put(
        "/api/v1/cameras/grocery_main/zones",
        json={"zones": custom_zones},
    )
    assert put_resp.status_code == 200, put_resp.text
    put_data = put_resp.json()
    assert len(put_data["zones"]) == 1
    assert put_data["zones"][0]["id"] == "e2e_custom_shelf"

    get_resp = fresh_api_client.get("/api/v1/cameras/grocery_main/zones")
    assert get_resp.status_code == 200
    saved = get_resp.json()["zones"]
    assert len(saved) == 1
    assert saved[0]["name"] == "E2E Ozel Reyon"
    assert saved[0]["capacity_alert"] == 6
    assert saved[0]["polygon"] == [[0.1, 0.1], [0.5, 0.1], [0.5, 0.6], [0.1, 0.6]]


@pytest.mark.tier1
def test_f2_t1_03_put_zones_supports_all_zone_types_and_mode_switch(fresh_api_client: httpx.Client) -> None:
    zones_payload = [
        {
            "id": "z_table_1",
            "name": "Masa 1",
            "category": "Masa",
            "zone_type": "table",
            "color_hex": "#8b5cf6",
            "capacity_alert": 4,
            "polygon": [[0.1, 0.2], [0.4, 0.2], [0.4, 0.6], [0.1, 0.6]],
        },
        {
            "id": "z_staff_1",
            "name": "Barista Alani",
            "category": "Personel",
            "zone_type": "staff",
            "color_hex": "#ef4444",
            "capacity_alert": 2,
            "polygon": [[0.5, 0.2], [0.8, 0.2], [0.8, 0.5], [0.5, 0.5]],
        },
        {
            "id": "z_checkout_1",
            "name": "Kasa",
            "category": "Odeme",
            "zone_type": "checkout",
            "color_hex": "#f59e0b",
            "capacity_alert": 3,
            "polygon": [[0.5, 0.6], [0.9, 0.6], [0.9, 0.9], [0.5, 0.9]],
        },
        {
            "id": "z_entrance_1",
            "name": "Giris",
            "category": "Kapi",
            "zone_type": "entrance",
            "color_hex": "#06b6d4",
            "capacity_alert": 5,
            "polygon": [[0.05, 0.7], [0.3, 0.7], [0.3, 0.95], [0.05, 0.95]],
        },
    ]
    resp = fresh_api_client.put(
        "/api/v1/cameras/store_aisle/zones",
        json={"mode": "cafe", "zones": zones_payload},
    )
    assert resp.status_code == 200, resp.text
    data = resp.json()
    assert data["mode"] == "cafe"
    assert [z["zone_type"] for z in data["zones"]] == ["table", "staff", "checkout", "entrance"]


@pytest.mark.tier1
def test_f2_t1_04_reset_zones_restores_baseline(fresh_api_client: httpx.Client) -> None:
    baseline = fresh_api_client.get("/api/v1/cameras/grocery_main/zones").json()["zones"]
    baseline_ids = [z["id"] for z in baseline]

    # Overwrite with temporary single zone
    put_resp = fresh_api_client.put(
        "/api/v1/cameras/grocery_main/zones",
        json={
            "zones": [
                {
                    "id": "temp_override",
                    "name": "Gecici Bolge",
                    "category": "Test",
                    "zone_type": "market",
                    "color_hex": "#10b981",
                    "capacity_alert": 2,
                    "polygon": [[0.2, 0.2], [0.6, 0.2], [0.6, 0.7]],
                }
            ]
        },
    )
    assert put_resp.status_code == 200

    reset_resp = fresh_api_client.post("/api/v1/cameras/grocery_main/zones/reset")
    assert reset_resp.status_code == 200, reset_resp.text
    restored = reset_resp.json()["zones"]
    assert [z["id"] for z in restored] == baseline_ids


@pytest.mark.tier1
def test_f2_t1_05_snapshot_jpeg_and_reanalyze_reflects_updated_zones(fresh_api_client: httpx.Client) -> None:
    snap_resp = fresh_api_client.get("/api/v1/cameras/store_aisle/snapshot")
    assert snap_resp.status_code == 200
    assert "image/jpeg" in snap_resp.headers.get("content-type", "")
    assert snap_resp.content[:3] == b"\xff\xd8\xff"

    # Update zones and reanalyze store_aisle (lightweight 9.2MB clip)
    new_zones = [
        {
            "id": "e2e_reanalyze_zone",
            "name": "E2E Yeniden Analiz Bolgesi",
            "category": "Test",
            "zone_type": "table",
            "color_hex": "#3b82f6",
            "capacity_alert": 3,
            "polygon": [[0.05, 0.1], [0.95, 0.1], [0.95, 0.9], [0.05, 0.9]],
        }
    ]
    assert (
        fresh_api_client.put(
            "/api/v1/cameras/store_aisle/zones",
            json={"mode": "cafe", "zones": new_zones},
        ).status_code
        == 200
    )

    re_resp = fresh_api_client.post("/api/v1/cameras/store_aisle/reanalyze", json={"mode": "cafe"})
    assert re_resp.status_code == 200, re_resp.text
    re_data = re_resp.json()
    assert [z["id"] for z in re_data["zones"]] == ["e2e_reanalyze_zone"]


# ---------------------------------------------------------------------------
# Tier 2 — Negative, Boundary & Edge Cases (5 tests)
# ---------------------------------------------------------------------------


@pytest.mark.tier2
def test_f2_t2_01_put_zones_rejects_fewer_than_3_vertices(fresh_api_client: httpx.Client) -> None:
    before = fresh_api_client.get("/api/v1/cameras/grocery_main/zones").json()["zones"]
    resp = fresh_api_client.put(
        "/api/v1/cameras/grocery_main/zones",
        json={
            "zones": [
                {
                    "id": "bad_poly",
                    "name": "2 Nokta",
                    "category": "Test",
                    "zone_type": "market",
                    "color_hex": "#10b981",
                    "capacity_alert": 2,
                    "polygon": [[0.1, 0.1], [0.5, 0.5]],
                }
            ]
        },
    )
    assert resp.status_code in (400, 422)
    after = fresh_api_client.get("/api/v1/cameras/grocery_main/zones").json()["zones"]
    assert after == before


@pytest.mark.tier2
def test_f2_t2_02_put_zones_rejects_out_of_range_coordinates(fresh_api_client: httpx.Client) -> None:
    for bad_poly in (
        [[-0.1, 0.2], [0.5, 0.2], [0.5, 0.8]],
        [[0.1, 0.2], [1.25, 0.2], [0.5, 0.8]],
    ):
        resp = fresh_api_client.put(
            "/api/v1/cameras/grocery_main/zones",
            json={
                "zones": [
                    {
                        "id": "oob_poly",
                        "name": "Sinir Disi",
                        "category": "Test",
                        "zone_type": "market",
                        "color_hex": "#10b981",
                        "capacity_alert": 2,
                        "polygon": bad_poly,
                    }
                ]
            },
        )
        assert resp.status_code in (400, 422), f"Expected 4xx for {bad_poly}, got {resp.status_code}"


@pytest.mark.tier2
def test_f2_t2_03_put_zones_rejects_invalid_color_hex_and_negative_capacity(
    fresh_api_client: httpx.Client,
) -> None:
    bad_color = fresh_api_client.put(
        "/api/v1/cameras/grocery_main/zones",
        json={
            "zones": [
                {
                    "id": "bad_color",
                    "name": "Renk Hatali",
                    "category": "Test",
                    "zone_type": "market",
                    "color_hex": "red",
                    "capacity_alert": 2,
                    "polygon": [[0.1, 0.1], [0.4, 0.1], [0.4, 0.4]],
                }
            ]
        },
    )
    assert bad_color.status_code in (400, 422)

    bad_cap = fresh_api_client.put(
        "/api/v1/cameras/grocery_main/zones",
        json={
            "zones": [
                {
                    "id": "bad_cap",
                    "name": "Negatif Kapasite",
                    "category": "Test",
                    "zone_type": "market",
                    "color_hex": "#10b981",
                    "capacity_alert": -1,
                    "polygon": [[0.1, 0.1], [0.4, 0.1], [0.4, 0.4]],
                }
            ]
        },
    )
    assert bad_cap.status_code in (400, 422)


@pytest.mark.tier2
def test_f2_t2_04_put_zones_rejects_invalid_zone_type_and_unknown_camera(
    fresh_api_client: httpx.Client,
) -> None:
    bad_type = fresh_api_client.put(
        "/api/v1/cameras/grocery_main/zones",
        json={
            "zones": [
                {
                    "id": "bad_type",
                    "name": "Tip Hatali",
                    "category": "Test",
                    "zone_type": "rooftop_pool",
                    "color_hex": "#10b981",
                    "capacity_alert": 2,
                    "polygon": [[0.1, 0.1], [0.4, 0.1], [0.4, 0.4]],
                }
            ]
        },
    )
    assert bad_type.status_code in (400, 422)

    unknown_cam = fresh_api_client.put(
        "/api/v1/cameras/unknown_cam_e2e/zones",
        json={
            "zones": [
                {
                    "id": "z1",
                    "name": "Z1",
                    "category": "Test",
                    "zone_type": "market",
                    "color_hex": "#10b981",
                    "capacity_alert": 2,
                    "polygon": [[0.1, 0.1], [0.4, 0.1], [0.4, 0.4]],
                }
            ]
        },
    )
    assert unknown_cam.status_code == 404


@pytest.mark.tier2
def test_f2_t2_05_unknown_camera_returns_404_across_zone_and_snapshot_endpoints(
    fresh_api_client: httpx.Client,
) -> None:
    assert fresh_api_client.get("/api/v1/cameras/missing_cam_999/zones").status_code == 404
    assert fresh_api_client.post("/api/v1/cameras/missing_cam_999/zones/reset").status_code == 404
    assert fresh_api_client.get("/api/v1/cameras/missing_cam_999/snapshot").status_code == 404
    assert fresh_api_client.post("/api/v1/cameras/missing_cam_999/reanalyze").status_code == 404
