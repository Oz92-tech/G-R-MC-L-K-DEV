"""Isolated unit and integration tests for Milestone M1 backend."""

from __future__ import annotations

import json
import os
import shutil
import threading
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from backend import app as app_module
from backend import database, pos_service, zones_service

PROJECT_ROOT = Path(__file__).resolve().parents[2]
REAL_PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
REAL_CONFIGS_DIR = PROJECT_ROOT / "configs"


def _create_synthetic_mp4(path: Path, width: int = 320, height: int = 240, frames: int = 6) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(path), fourcc, 10.0, (width, height))
    assert writer.isOpened(), f"Could not create synthetic video at {path}"
    try:
        for idx in range(frames):
            img = np.zeros((height, width, 3), dtype=np.uint8)
            img[:, :, 1] = (idx * 35) % 255
            cv2.rectangle(img, (20 + idx * 10, 40), (90 + idx * 10, 140), (255, 200, 50), -1)
            writer.write(img)
    finally:
        writer.release()


def _make_fake_analyze_result(camera_id: str, camera_name: str, mode: str, video_name: str) -> dict[str, Any]:
    return {
        "camera_id": camera_id,
        "name": camera_name,
        "mode": mode,
        "source_video": video_name,
        "annotated_video": f"/media/annotated_{camera_id}.mp4",
        "heatmap_image": f"/media/heatmap_{camera_id}.png",
        "kvkk_anonymized": True,
        "updated_at": "2026-12-07T16:00:00+00:00",
        "video_meta": {
            "width": 320,
            "height": 240,
            "fps": 10.0,
            "source_frames": 6,
            "processed_frames": 3,
            "duration_sec": 0.6,
            "model": "yolo11n.pt",
        },
        "kpis": {
            "unique_visitors": 3,
            "peak_occupancy": 2,
            "avg_dwell_sec": 4.2,
            "hottest_zone": "Bolge 1",
            "peak_hour": "14:00",
            "conversion_rate_pct": 60.0,
        },
        "zones": [
            {
                "id": "z1",
                "name": "Bolge 1",
                "category": "Kat 1",
                "color_hex": "#10b981",
                "unique_visitors": 3,
                "peak_occupancy": 2,
                "avg_occupancy": 1.2,
                "avg_dwell_sec": 4.2,
                "max_dwell_sec": 6.0,
            }
        ],
        "timeline": [{"sec": 0.0, "label": "00:00", "total_people": 2, "zones": {"z1": 2}}],
        "hourly_projection": [
            {"hour": "14:00", "visitors": 20, "orders": 12, "avg_dwell_sec": 4.2, "revenue_try": 2400}
        ],
        "consumption_ranking": [
            {
                "zone_id": "z1",
                "zone_name": "Bolge 1",
                "category": "Icecek",
                "cv_visitors": 3,
                "cv_avg_dwell_sec": 4.2,
                "daily_projected_visitors": 42,
                "estimated_units_sold": 25,
                "conversion_rate_pct": 59.5,
                "estimated_revenue_try": 2500,
                "top_products": ["Latte"],
            }
        ],
        "funnel": {
            "store_entry": 20,
            "zone_engaged": 16,
            "checkout_reached": 13,
            "purchased": 12,
            "conversion_rate_pct": 60.0,
            "peak_hour": "14:00",
            "peak_hour_visitors": 20,
        },
        "detected_items": [{"label": "Kahve/Bardak (cup)", "frame_hits": 4}],
        "alerts": [
            {
                "severity": "info",
                "category": "Test",
                "title": "Test Uyarisi",
                "detail": "Sentetik test",
                "timestamp_label": "00:00",
            }
        ],
    }


@pytest.fixture()
def isolated_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Fully isolated DB, config JSONs, raw/processed dirs so production data is untouched."""
    raw_dir = tmp_path / "data" / "raw"
    processed_dir = tmp_path / "data" / "processed"
    configs_dir = tmp_path / "configs"
    raw_dir.mkdir(parents=True, exist_ok=True)
    processed_dir.mkdir(parents=True, exist_ok=True)
    configs_dir.mkdir(parents=True, exist_ok=True)

    zones_cfg = configs_dir / "zones_config.json"
    zones_def = configs_dir / "zones_default.json"
    shutil.copyfile(REAL_CONFIGS_DIR / "zones_config.json", zones_cfg)
    shutil.copyfile(REAL_CONFIGS_DIR / "zones_default.json", zones_def)

    db_path = processed_dir / "retail_analytics.db"

    monkeypatch.setattr(database, "DB_PATH", db_path)
    monkeypatch.setattr(zones_service, "ZONES_CONFIG_PATH", zones_cfg)
    monkeypatch.setattr(zones_service, "ZONES_DEFAULT_PATH", zones_def)
    monkeypatch.setattr(zones_service, "RAW_DIR", raw_dir)
    monkeypatch.setattr(zones_service, "PROCESSED_DIR", processed_dir)
    monkeypatch.setattr(app_module, "RAW_DIR", raw_dir)
    monkeypatch.setattr(app_module, "PROCESSED_DIR", processed_dir)

    database.init_db(db_path)

    # Seed temp DB from existing analytics JSON snapshots (read-only read from real files)
    for json_name in ("grocery_main_analytics.json", "store_aisle_analytics.json"):
        payload = json.loads((REAL_PROCESSED_DIR / json_name).read_text(encoding="utf-8"))
        database.save_camera_run(payload, db_path=db_path)

    # Create tiny synthetic raw videos matching zones_config.json
    _create_synthetic_mp4(raw_dir / "grocery-store.mp4", width=1280, height=720, frames=5)
    _create_synthetic_mp4(raw_dir / "store-aisle-detection.mp4", width=640, height=360, frames=5)

    # Create a sample processed media artifact
    (processed_dir / "sample_media.txt").write_text("ok", encoding="utf-8")

    with TestClient(app_module.app) as client:
        yield {
            "client": client,
            "db_path": db_path,
            "zones_cfg": zones_cfg,
            "zones_def": zones_def,
            "raw_dir": raw_dir,
            "processed_dir": processed_dir,
        }


# ---------------------------------------------------------------------------
# 1. Preserved Phase 1 Routes & Database Hardening
# ---------------------------------------------------------------------------

def test_preserved_core_endpoints_and_db_pragmas(isolated_env):
    client: TestClient = isolated_env["client"]
    db_path: Path = isolated_env["db_path"]

    # DB WAL mode & foreign_keys check
    with database.db_session(db_path) as conn:
        jm = conn.execute("PRAGMA journal_mode").fetchone()[0]
        fk = conn.execute("PRAGMA foreign_keys").fetchone()[0]
        bt = conn.execute("PRAGMA busy_timeout").fetchone()[0]
    assert jm.lower() == "wal"
    assert fk == 1
    assert bt == 10000

    # Root HTML
    r_root = client.get("/")
    assert r_root.status_code == 200
    assert "Retail Vision" in r_root.text

    # Media serving + traversal guard
    assert client.get("/media/sample_media.txt").status_code == 200
    assert client.get("/media/missing.mp4").status_code == 404
    assert client.get("/media/%2e%2e/configs/zones_config.json").status_code == 404

    # Health
    r_health = client.get("/api/v1/health")
    assert r_health.status_code == 200
    h = r_health.json()
    assert h["status"] == "ok"
    assert h["service"] == "retail-vision-mvp"
    assert h["cameras_ready"] == 2
    assert h["db_status"] == "ok"
    assert h["pos_records"] == 0

    # Cameras list & detail
    r_cams = client.get("/api/v1/cameras")
    assert r_cams.status_code == 200
    cam_ids = [c["camera_id"] for c in r_cams.json()["cameras"]]
    assert cam_ids == ["grocery_main", "store_aisle"]

    r_detail = client.get("/api/v1/cameras/grocery_main")
    assert r_detail.status_code == 200
    d = r_detail.json()
    for key in ("camera_id", "name", "mode", "kpis", "zones", "timeline", "hourly_projection", "consumption_ranking", "funnel", "alerts"):
        assert key in d
    assert d["pos_source"] == "mock"

    # Unknown & invalid camera_id
    assert client.get("/api/v1/cameras/does_not_exist").status_code == 404
    assert client.get("/api/v1/cameras/bad$cam").status_code == 400
    assert client.get("/api/v1/cameras/..").status_code in (400, 404)


def test_db_pos_cascade_delete_and_1arg_save_compat(isolated_env):
    db_path: Path = isolated_env["db_path"]

    # 1-arg save_camera_run still uses monkeypatched database.DB_PATH dynamically
    fake = _make_fake_analyze_result("cam_one_arg", "One Arg Cam", "market", "one.mp4")
    database.save_camera_run(fake)
    assert database.get_camera_run("cam_one_arg") is not None

    # ON DELETE CASCADE from pos_uploads -> pos_transactions
    upload_id = database.insert_pos_upload_and_transactions(
        upload_meta={
            "filename": "test.csv",
            "camera_id": None,
            "rows_ingested": 1,
            "total_revenue_try": 50.0,
            "total_units": 1,
            "date_start": "2026-12-07T10:00:00",
            "date_end": "2026-12-07T10:00:00",
            "uploaded_at": "2026-12-07T10:05:00+00:00",
        },
        transactions=[
            {
                "camera_id": None,
                "order_id": "ORD-1",
                "ts": "2026-12-07T10:00:00",
                "hour_bucket": "10:00",
                "product": "Espresso",
                "category": "Kahve",
                "zone_id": "coffee_bar",
                "quantity": 1.0,
                "unit_price_try": 50.0,
                "total_try": 50.0,
            }
        ],
        db_path=db_path,
    )
    assert database.count_pos_transactions(db_path=db_path) == 1
    with database.db_session(db_path) as conn:
        conn.execute("DELETE FROM pos_uploads WHERE id = ?", (upload_id,))
    assert database.count_pos_transactions(db_path=db_path) == 0


# ---------------------------------------------------------------------------
# 2. POST /api/v1/analyze Hardening & Validation
# ---------------------------------------------------------------------------

def test_analyze_upload_validation_and_success(isolated_env, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    client: TestClient = isolated_env["client"]
    raw_dir: Path = isolated_env["raw_dir"]
    processed_dir: Path = isolated_env["processed_dir"]

    # Negative: bad extension
    r_ext = client.post(
        "/api/v1/analyze",
        files={"file": ("notes.txt", b"hello", "text/plain")},
        data={"camera_name": "Bad", "mode": "market"},
    )
    assert r_ext.status_code == 400

    # Negative: invalid mode
    r_mode = client.post(
        "/api/v1/analyze",
        files={"file": ("clip.mp4", b"0000", "video/mp4")},
        data={"camera_name": "Bad Mode", "mode": "warehouse"},
    )
    assert r_mode.status_code == 422

    # Negative: invalid camera_id
    r_cid = client.post(
        "/api/v1/analyze",
        files={"file": ("clip.mp4", b"0000", "video/mp4")},
        data={"camera_name": "Bad ID", "mode": "market", "camera_id": "../evil"},
    )
    assert r_cid.status_code == 400

    # Negative: empty 0-byte video
    r_empty = client.post(
        "/api/v1/analyze",
        files={"file": ("empty.mp4", b"", "video/mp4")},
        data={"camera_name": "Empty", "mode": "market"},
    )
    assert r_empty.status_code == 400

    # Negative: corrupt video bytes (must reject 400 and clean up staging file)
    r_corrupt = client.post(
        "/api/v1/analyze",
        files={"file": ("corrupt.mp4", b"not-a-real-mp4-stream", "video/mp4")},
        data={"camera_name": "Corrupt", "mode": "market"},
    )
    assert r_corrupt.status_code == 400
    assert list(raw_dir.glob(".upload_*")) == []

    # Negative: malformed zones_json
    r_zones = client.post(
        "/api/v1/analyze",
        files={"file": ("clip.mp4", b"1234", "video/mp4")},
        data={"camera_name": "Bad Zones", "mode": "cafe", "zones_json": "[]"},
    )
    assert r_zones.status_code == 422

    # Positive: valid synthetic mp4 with mocked analyze_video (no text_prompts in signature)
    sample_mp4 = tmp_path / "upload_src.mp4"
    _create_synthetic_mp4(sample_mp4, width=320, height=240, frames=4)

    captured_calls = []

    def fake_analyze(
        video_path: Path,
        camera_id: str,
        camera_name: str,
        zones_cfg=None,
        mode: str = "market",
        model_name: str = "yolo11n.pt",
        max_frames: int = 320,
        frame_stride: int = 2,
        conf_threshold: float = 0.30,
        kvkk_blur: bool = True,
    ):
        # Simulate leaked tmp file inside processed_dir to verify finally cleanup
        (processed_dir / f"tmp_{camera_id}.mp4").write_bytes(b"tmp")
        captured_calls.append({"camera_id": camera_id, "mode": mode, "zones_cfg": zones_cfg})
        res = _make_fake_analyze_result(camera_id, camera_name, mode, video_path.name)
        database.save_camera_run(res)
        return res

    monkeypatch.setattr(app_module, "analyze_video", fake_analyze)

    custom_zones = json.dumps([
        {
            "id": "table_1",
            "name": "Masa 1",
            "category": "Kafe Masa",
            "zone_type": "table",
            "color_hex": "#ec4899",
            "capacity_alert": 4,
            "polygon": [[0.1, 0.1], [0.4, 0.1], [0.4, 0.4], [0.1, 0.4]],
        }
    ])

    with sample_mp4.open("rb") as f:
        r_ok = client.post(
            "/api/v1/analyze",
            files={"file": ("cafe_test.mp4", f, "video/mp4")},
            data={
                "camera_name": "Kafe Test",
                "mode": "cafe",
                "camera_id": "cafe_demo_1",
                "zones_json": custom_zones,
                "text_prompts": "kahve fincani, kruvasan",
            },
        )
    assert r_ok.status_code == 200
    assert r_ok.json()["camera_id"] == "cafe_demo_1"
    assert len(captured_calls) == 1
    assert captured_calls[0]["zones_cfg"][0]["zone_type"] == "table"
    assert not (processed_dir / "tmp_cafe_demo_1.mp4").exists()

    # Verify zones persisted for custom camera
    r_get_z = client.get("/api/v1/cameras/cafe_demo_1/zones")
    assert r_get_z.status_code == 200
    assert r_get_z.json()["zones"][0]["id"] == "table_1"


# ---------------------------------------------------------------------------
# 3. Zone Management, Snapshot & Reanalyze
# ---------------------------------------------------------------------------

def test_zone_crud_validation_reset_snapshot_and_reanalyze(
    isolated_env, monkeypatch: pytest.MonkeyPatch
):
    client: TestClient = isolated_env["client"]
    zones_cfg_path: Path = isolated_env["zones_cfg"]
    processed_dir: Path = isolated_env["processed_dir"]

    # GET existing camera zones (defaults zone_type to 'market')
    r_get = client.get("/api/v1/cameras/grocery_main/zones")
    assert r_get.status_code == 200
    body = r_get.json()
    assert body["camera_id"] == "grocery_main"
    assert body["mode"] == "market"
    assert len(body["zones"]) == 3
    assert all(z["zone_type"] == "market" for z in body["zones"])

    # Invalid PUT payloads
    invalid_payloads = [
        {"zones": []},  # empty zones
        {  # < 3 points
            "zones": [
                {
                    "id": "z1",
                    "name": "Z1",
                    "category": "Cat",
                    "color_hex": "#10b981",
                    "polygon": [[0.1, 0.1], [0.5, 0.5]],
                }
            ]
        },
        {  # out of bounds [0, 1]
            "zones": [
                {
                    "id": "z1",
                    "name": "Z1",
                    "category": "Cat",
                    "color_hex": "#10b981",
                    "polygon": [[0.1, 0.1], [1.2, 0.1], [0.5, 0.5]],
                }
            ]
        },
        {  # collinear zero-area polygon
            "zones": [
                {
                    "id": "z1",
                    "name": "Z1",
                    "category": "Cat",
                    "color_hex": "#10b981",
                    "polygon": [[0.1, 0.1], [0.5, 0.1], [0.9, 0.1]],
                }
            ]
        },
        {  # bad color_hex & negative capacity
            "zones": [
                {
                    "id": "z1",
                    "name": "Z1",
                    "category": "Cat",
                    "color_hex": "green",
                    "capacity_alert": -1,
                    "polygon": [[0.1, 0.1], [0.4, 0.1], [0.4, 0.4]],
                }
            ]
        },
        {  # invalid zone_type
            "zones": [
                {
                    "id": "z1",
                    "name": "Z1",
                    "category": "Cat",
                    "zone_type": "invalid_type",
                    "color_hex": "#10b981",
                    "polygon": [[0.1, 0.1], [0.4, 0.1], [0.4, 0.4]],
                }
            ]
        },
        {  # duplicate zone IDs
            "zones": [
                {
                    "id": "dup",
                    "name": "A",
                    "category": "Cat",
                    "color_hex": "#10b981",
                    "polygon": [[0.1, 0.1], [0.4, 0.1], [0.4, 0.4]],
                },
                {
                    "id": "dup",
                    "name": "B",
                    "category": "Cat",
                    "color_hex": "#3b82f6",
                    "polygon": [[0.5, 0.1], [0.8, 0.1], [0.8, 0.4]],
                },
            ]
        },
    ]
    for bad in invalid_payloads:
        assert client.put("/api/v1/cameras/grocery_main/zones", json=bad).status_code == 422

    # Unknown camera -> 404
    assert (
        client.put(
            "/api/v1/cameras/unknown_cam/zones",
            json={
                "zones": [
                    {
                        "id": "z1",
                        "name": "Z1",
                        "category": "Cat",
                        "color_hex": "#10b981",
                        "polygon": [[0.1, 0.1], [0.4, 0.1], [0.4, 0.4]],
                    }
                ]
            },
        ).status_code
        == 404
    )

    # Valid PUT update (legacy 'staff' normalizes to 'exclusion' + door_line persisted)
    new_zones = {
        "mode": "cafe",
        "door_line": {
            "enabled": True,
            "name": "Ana Giris",
            "start": [0.1, 0.85],
            "end": [0.9, 0.85],
            "in_direction": "left",
            "color_hex": "#f59e0b",
        },
        "zones": [
            {
                "id": "masa_1",
                "name": "Masa 1",
                "category": "Oturma Alani",
                "zone_type": "table",
                "color_hex": "#8b5cf6",
                "capacity_alert": 4,
                "polygon": [[0.1, 0.2], [0.45, 0.2], [0.45, 0.7], [0.1, 0.7]],
            },
            {
                "id": "personel_alani",
                "name": "Barista Arkasi",
                "category": "Personel",
                "zone_type": "staff",
                "color_hex": "#ef4444",
                "capacity_alert": 5,
                "polygon": [[0.55, 0.1], [0.95, 0.1], [0.95, 0.5], [0.55, 0.5]],
            },
        ],
    }
    r_put = client.put("/api/v1/cameras/grocery_main/zones", json=new_zones)
    assert r_put.status_code == 200
    assert r_put.json()["mode"] == "cafe"
    assert [z["id"] for z in r_put.json()["zones"]] == ["masa_1", "personel_alani"]
    assert r_put.json()["zones"][1]["zone_type"] == "exclusion"
    assert r_put.json()["door_line"]["name"] == "Ana Giris"

    # Verify persisted to JSON and SQLite camera_zones + camera_door_lines
    disk_cfg = json.loads(zones_cfg_path.read_text(encoding="utf-8"))
    assert disk_cfg["cameras"]["grocery_main"]["mode"] == "cafe"
    assert len(disk_cfg["cameras"]["grocery_main"]["zones"]) == 2
    assert disk_cfg["cameras"]["grocery_main"]["door_line"]["name"] == "Ana Giris"
    db_zones = database.get_camera_zones_from_db("grocery_main")
    assert [z["id"] for z in db_zones] == ["masa_1", "personel_alani"]
    db_line = database.get_camera_door_line_from_db("grocery_main")
    assert db_line is not None and db_line["name"] == "Ana Giris"

    # Snapshot extraction & downscaling (1280x720 -> 960x540) + cache
    r_snap = client.get("/api/v1/cameras/grocery_main/snapshot")
    assert r_snap.status_code == 200
    assert r_snap.headers["content-type"].startswith("image/jpeg")
    assert r_snap.content[:3] == b"\xff\xd8\xff"
    snap_file = processed_dir / "snapshot_grocery_main.jpg"
    assert snap_file.exists()
    img = cv2.imread(str(snap_file))
    assert img is not None and img.shape[1] == 960 and img.shape[0] == 540
    assert client.get("/api/v1/cameras/grocery_main/snapshot?refresh=true").status_code == 200
    assert client.get("/api/v1/cameras/no_such_cam/snapshot").status_code == 404

    # Reanalyze passes saved zones and door_line
    reanalyze_calls = []

    def fake_reanalyze_v1(
        video_path: Path,
        camera_id: str,
        camera_name: str,
        zones_cfg=None,
        mode: str = "market",
        door_line=None,
        max_frames: int = 320,
        frame_stride: int = 2,
        kvkk_blur: bool = True,
    ):
        reanalyze_calls.append(
            {"camera_id": camera_id, "mode": mode, "zones_cfg": zones_cfg, "door_line": door_line}
        )
        res = _make_fake_analyze_result(camera_id, camera_name, mode, video_path.name)
        database.save_camera_run(res)
        return res

    monkeypatch.setattr(app_module, "analyze_video", fake_reanalyze_v1)

    r_re1 = client.post("/api/v1/cameras/grocery_main/reanalyze")
    assert r_re1.status_code == 200
    assert reanalyze_calls[-1]["mode"] == "cafe"
    assert [z["id"] for z in reanalyze_calls[-1]["zones_cfg"]] == ["masa_1", "personel_alani"]
    assert reanalyze_calls[-1]["door_line"]["name"] == "Ana Giris"

    r_re2 = client.post(
        "/api/v1/cameras/grocery_main/reanalyze",
        json={"mode": "market"},
    )
    assert r_re2.status_code == 200
    assert reanalyze_calls[-1]["mode"] == "market"

    # Reset restores baseline from zones_default.json
    r_reset = client.post("/api/v1/cameras/grocery_main/zones/reset")
    assert r_reset.status_code == 200
    reset_data = r_reset.json()
    assert reset_data["mode"] == "market"
    assert [z["id"] for z in reset_data["zones"]] == [
        "fresh_produce",
        "beverages_snacks",
        "checkout_corridor",
    ]
    assert [z["id"] for z in database.get_camera_zones_from_db("grocery_main")] == [
        "fresh_produce",
        "beverages_snacks",
        "checkout_corridor",
    ]


# ---------------------------------------------------------------------------
# 4. POS CSV Upload, Validation, Atomicity & Combined Reporting
# ---------------------------------------------------------------------------

def test_pos_csv_lifecycle_and_combined_report(isolated_env):
    client: TestClient = isolated_env["client"]

    # Initial POS summary uses mock fallback
    r_mock = client.get("/api/v1/pos/summary?camera_id=grocery_main")
    assert r_mock.status_code == 200
    mock_body = r_mock.json()
    assert mock_body["source"] == "mock"
    assert mock_body["total_orders"] > 0
    assert len(mock_body["hourly_sales"]) > 0

    # Initial combined report uses mock
    r_comb_mock = client.get("/api/v1/reports/combined?camera_id=grocery_main")
    assert r_comb_mock.status_code == 200
    assert r_comb_mock.json()["pos_source"] == "mock"

    # Valid CSV with UTF-8 BOM, case-insensitive headers, and omitted total_try
    csv_text = (
        "\ufeffTimestamp,Product,Category,Quantity,Unit_Price_TRY,Zone_ID,Order_ID\n"
        "2026-12-07T09:15:00,Iced Latte,Sicak Icecek,2,120.00,coffee_bar,ORD-100\n"
        "2026-12-07 09:40:00,Kruvasan,Unlu Mamul,1,85.50,coffee_bar,ORD-100\n"
        "2026-12-07T14:10:00Z,Organik Muz,Taze Gida,3,45.00,fresh_produce,ORD-101\n"
    )
    r_up = client.post(
        "/api/v1/pos/upload",
        files={"file": ("pos_dec07.csv", csv_text.encode("utf-8"), "text/csv")},
        data={"camera_id": "grocery_main"},
    )
    assert r_up.status_code == 201
    up = r_up.json()
    assert up["filename"] == "pos_dec07.csv"
    assert up["camera_id"] == "grocery_main"
    assert up["rows_ingested"] == 3
    assert up["total_units"] == 6
    assert up["total_revenue_try"] == pytest.approx(460.50, abs=0.01)
    assert up["date_range"]["start"].startswith("2026-12-07T09:15:00")

    # Uploads list
    r_list = client.get("/api/v1/pos/uploads")
    assert r_list.status_code == 200
    assert len(r_list.json()["uploads"]) == 1

    # Summary transitions to real CSV data
    r_csv_sum = client.get("/api/v1/pos/summary?camera_id=grocery_main")
    assert r_csv_sum.status_code == 200
    s = r_csv_sum.json()
    assert s["source"] == "csv"
    assert s["total_orders"] == 2
    assert s["total_units"] == 6
    assert s["total_revenue_try"] == pytest.approx(460.50, abs=0.01)
    assert s["avg_basket_try"] == pytest.approx(230.25, abs=0.01)
    assert [h["hour"] for h in s["hourly_sales"]] == ["09:00", "14:00"]
    assert s["top_products"][0]["product"] == "Iced Latte"

    # Combined report reflects CSV fusion
    r_comb_csv = client.get("/api/v1/reports/combined?camera_id=grocery_main")
    assert r_comb_csv.status_code == 200
    comb = r_comb_csv.json()
    assert comb["pos_source"] == "csv"
    assert comb["kpis"]["pos_total_orders"] == 2
    assert comb["kpis"]["pos_total_revenue_try"] == pytest.approx(460.50, abs=0.01)
    assert comb["funnel"]["pos_orders"] == 2

    # Health pos_records reflects ingested rows
    assert client.get("/api/v1/health").json()["pos_records"] == 3


def test_pos_csv_rejections_and_transaction_atomicity(isolated_env):
    client: TestClient = isolated_env["client"]

    bad_inputs = [
        ("bad.txt", b"timestamp,product,category,quantity,unit_price_try\n", 400),
        ("empty.csv", b"", 400),
        ("bad_utf8.csv", b"\xff\xfe\x00\x00invalid", 400),
        ("header_only.csv", b"timestamp,product,category,quantity,unit_price_try\n", 422),
        (
            "missing_col.csv",
            b"timestamp,product,category,quantity\n2026-12-07T10:00:00,Latte,Kahve,1\n",
            422,
        ),
        (
            "extra_col.csv",
            (b"timestamp,product,category,quantity,unit_price_try,unknown_col\n"
            b"2026-12-07T10:00:00,Latte,Kahve,1,90,abc\n"),
            422,
        ),
        (
            "bad_ts.csv",
            b"timestamp,product,category,quantity,unit_price_try\nnot-a-date,Latte,Kahve,1,90\n",
            422,
        ),
        (
            "zero_qty.csv",
            b"timestamp,product,category,quantity,unit_price_try\n2026-12-07T10:00:00,Latte,Kahve,0,90\n",
            422,
        ),
        (
            "neg_price.csv",
            b"timestamp,product,category,quantity,unit_price_try\n2026-12-07T10:00:00,Latte,Kahve,2,-5\n",
            422,
        ),
        (
            "atomic_fail_row2.csv",
            (
                b"timestamp,product,category,quantity,unit_price_try\n"
                b"2026-12-07T10:00:00,Latte,Kahve,2,90\n"
                b"2026-12-07T10:05:00,Mocha,Kahve,abc,100\n"
            ),
            422,
        ),
    ]

    for fname, raw, expected_status in bad_inputs:
        resp = client.post(
            "/api/v1/pos/upload",
            files={"file": (fname, raw, "text/csv")},
        )
        assert resp.status_code == expected_status, f"{fname} returned {resp.status_code}: {resp.text}"

    # Zero partial commits must exist
    assert client.get("/api/v1/pos/uploads").json()["uploads"] == []
    assert database.count_pos_transactions() == 0
    assert client.get("/api/v1/pos/summary").json()["source"] == "mock"


def test_pos_semicolon_csv_global_fallback_and_combined_default_camera(isolated_env):
    client: TestClient = isolated_env["client"]

    # Negative: explicit negative total_try must fail 422
    bad_total = (
        b"timestamp,product,category,quantity,unit_price_try,total_try\n"
        b"2026-12-07 11:00:00,Simit,Unlu Mamul,2,20,-40\n"
    )
    assert (
        client.post(
            "/api/v1/pos/upload",
            files={"file": ("bad_total.csv", bad_total, "text/csv")},
        ).status_code
        == 422
    )

    # Semicolon-delimited store-wide CSV (camera_id omitted -> NULL)
    semi_csv = (
        b"timestamp;product;category;quantity;unit_price_try;total_try\n"
        b"2026-12-07 11:15:00;Filtre Kahve;Kahve;2;95;190\n"
    )
    r_up = client.post(
        "/api/v1/pos/upload",
        files={"file": ("semi.csv", semi_csv, "text/csv")},
    )
    assert r_up.status_code == 201
    assert r_up.json()["camera_id"] is None
    assert r_up.json()["total_revenue_try"] == pytest.approx(190.0, abs=0.01)

    # Store-wide CSV serves as fallback for store_aisle as well
    r_sum = client.get("/api/v1/pos/summary?camera_id=store_aisle")
    assert r_sum.status_code == 200
    assert r_sum.json()["source"] == "csv"
    assert r_sum.json()["total_revenue_try"] == pytest.approx(190.0, abs=0.01)

    # Combined report without camera_id selects first available camera
    r_comb_default = client.get("/api/v1/reports/combined")
    assert r_comb_default.status_code == 200
    assert r_comb_default.json()["camera_id"] == "grocery_main"
    assert r_comb_default.json()["pos_source"] == "csv"

    # Unknown camera on combined report & reanalyze -> 404
    assert client.get("/api/v1/reports/combined?camera_id=nonexistent").status_code == 404
    assert client.post("/api/v1/cameras/nonexistent/reanalyze").status_code == 404


def test_concurrent_zone_updates_and_db_reads(isolated_env):
    from concurrent.futures import ThreadPoolExecutor

    client: TestClient = isolated_env["client"]

    def worker(idx: int) -> int:
        payload = {
            "mode": "market",
            "zones": [
                {
                    "id": f"zone_{idx}",
                    "name": f"Bolge {idx}",
                    "category": "Test",
                    "zone_type": "market",
                    "color_hex": "#10b981",
                    "capacity_alert": 3,
                    "polygon": [[0.1, 0.1], [0.5, 0.1], [0.5, 0.5], [0.1, 0.5]],
                }
            ],
        }
        r1 = client.put("/api/v1/cameras/store_aisle/zones", json=payload)
        r2 = client.get("/api/v1/cameras/store_aisle/zones")
        assert r1.status_code == 200
        assert r2.status_code == 200
        return r1.status_code

    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(worker, range(8)))
    assert all(code == 200 for code in results)


# ---------------------------------------------------------------------------
# 5. M1 Iteration 2 Remediation Regression Tests
# ---------------------------------------------------------------------------

def test_raw_nan_infinity_returns_422_never_500(isolated_env):
    client: TestClient = isolated_env["client"]

    for literal in ("NaN", "Infinity", "-Infinity"):
        raw_json = (
            '{"zones":[{"id":"z1","name":"Z1","category":"Cat","color_hex":"#10b981",'
            f'"polygon":[[{literal},0.1],[0.9,0.1],[0.5,0.9]]}}]}}'
        )
        resp = client.put(
            "/api/v1/cameras/grocery_main/zones",
            content=raw_json.encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        assert resp.status_code == 422, f"{literal} returned {resp.status_code}: {resp.text}"
        body = resp.json()
        assert "detail" in body and isinstance(body["detail"], list)


def test_concurrent_put_zones_12_threads_json_db_parity(isolated_env):
    from concurrent.futures import ThreadPoolExecutor

    client: TestClient = isolated_env["client"]
    zones_cfg_path: Path = isolated_env["zones_cfg"]

    def worker(idx: int) -> int:
        payload = {
            "mode": "market",
            "zones": [
                {
                    "id": f"z_{idx}",
                    "name": f"Bolge {idx}",
                    "category": "Concurrency",
                    "zone_type": "market",
                    "color_hex": "#10b981",
                    "capacity_alert": 4,
                    "polygon": [[0.1, 0.1], [0.6, 0.1], [0.6, 0.6], [0.1, 0.6]],
                }
            ],
        }
        resp = client.put("/api/v1/cameras/grocery_main/zones", json=payload)
        assert resp.status_code == 200
        return resp.status_code

    with ThreadPoolExecutor(max_workers=12) as pool:
        results = list(pool.map(worker, range(16)))
    assert all(code == 200 for code in results)

    disk_cfg = json.loads(zones_cfg_path.read_text(encoding="utf-8"))
    json_zone_ids = [z["id"] for z in disk_cfg["cameras"]["grocery_main"]["zones"]]
    db_zone_ids = [z["id"] for z in database.get_camera_zones_from_db("grocery_main")]
    assert json_zone_ids == db_zone_ids
    assert len(json_zone_ids) == 1


def test_polygon_self_intersection_concave_and_bool_coords(isolated_env):
    client: TestClient = isolated_env["client"]

    # Asymmetric bowtie -> 422
    asym_bowtie = {
        "zones": [
            {
                "id": "bowtie",
                "name": "Asymmetric Bowtie",
                "category": "Test",
                "color_hex": "#10b981",
                "polygon": [[0.1, 0.1], [0.9, 0.8], [0.9, 0.1], [0.1, 0.5]],
            }
        ]
    }
    assert client.put("/api/v1/cameras/grocery_main/zones", json=asym_bowtie).status_code == 422

    # Pinched figure-8 sharing a vertex -> 422
    pinched_poly = {
        "zones": [
            {
                "id": "pinched",
                "name": "Pinched",
                "category": "Test",
                "color_hex": "#10b981",
                "polygon": [[0.1, 0.1], [0.5, 0.5], [0.9, 0.1], [0.9, 0.9], [0.5, 0.5], [0.1, 0.9]],
            }
        ]
    }
    assert client.put("/api/v1/cameras/grocery_main/zones", json=pinched_poly).status_code == 422

    # Boolean polygon coordinates -> 422
    bool_poly = {
        "zones": [
            {
                "id": "bool_z",
                "name": "Bool Zone",
                "category": "Test",
                "color_hex": "#10b981",
                "polygon": [[True, False], [False, True], [True, True]],
            }
        ]
    }
    assert client.put("/api/v1/cameras/grocery_main/zones", json=bool_poly).status_code == 422

    # Valid non-self-intersecting concave L-shape polygon -> 200
    l_shape = {
        "zones": [
            {
                "id": "l_shape",
                "name": "L Sekli Reyon",
                "category": "Test",
                "color_hex": "#10b981",
                "polygon": [[0.1, 0.1], [0.5, 0.1], [0.5, 0.5], [0.9, 0.5], [0.9, 0.9], [0.1, 0.9]],
            }
        ]
    }
    r_ok = client.put("/api/v1/cameras/grocery_main/zones", json=l_shape)
    assert r_ok.status_code == 200
    assert len(r_ok.json()["zones"][0]["polygon"]) == 6


def test_analyze_failure_preserves_existing_raw_video_and_overwrite_updates_reanalyze(
    isolated_env, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    client: TestClient = isolated_env["client"]
    raw_dir: Path = isolated_env["raw_dir"]

    existing_raw = raw_dir / "cam_preserve.mp4"
    _create_synthetic_mp4(existing_raw, width=320, height=240, frames=5)
    original_bytes = existing_raw.read_bytes()

    new_upload = tmp_path / "new_diff.mp4"
    _create_synthetic_mp4(new_upload, width=640, height=480, frames=7)
    assert new_upload.read_bytes() != original_bytes

    def boom_analyze(**_kwargs):
        raise RuntimeError("boom inside analyze_video")

    monkeypatch.setattr(app_module, "analyze_video", boom_analyze)

    with new_upload.open("rb") as f:
        r_fail = client.post(
            "/api/v1/analyze",
            files={"file": ("new_diff.mp4", f, "video/mp4")},
            data={"camera_name": "Preserve", "mode": "market", "camera_id": "cam_preserve"},
        )
    assert r_fail.status_code == 500
    assert existing_raw.exists()
    assert existing_raw.read_bytes() == original_bytes
    assert list(raw_dir.glob(".backup_*")) == []
    assert list(raw_dir.glob(".upload_*")) == []

    # Verify overwriting configured camera 'grocery_main' updates reanalyze source video
    reanalyze_seen = []

    def ok_analyze(
        video_path: Path,
        camera_id: str,
        camera_name: str,
        zones_cfg=None,
        mode: str = "market",
        max_frames: int = 320,
        frame_stride: int = 2,
        kvkk_blur: bool = True,
    ):
        reanalyze_seen.append(video_path.name)
        res = _make_fake_analyze_result(camera_id, camera_name, mode, video_path.name)
        database.save_camera_run(res)
        return res

    monkeypatch.setattr(app_module, "analyze_video", ok_analyze)

    with new_upload.open("rb") as f:
        r_over = client.post(
            "/api/v1/analyze",
            files={"file": ("replacement.mp4", f, "video/mp4")},
            data={"camera_name": "Grocery Replaced", "mode": "market", "camera_id": "grocery_main"},
        )
    assert r_over.status_code == 200
    assert reanalyze_seen[-1] == "grocery_main.mp4"

    r_re = client.post("/api/v1/cameras/grocery_main/reanalyze")
    assert r_re.status_code == 200
    assert reanalyze_seen[-1] == "grocery_main.mp4"


def test_validation_consistency_whitespace_empty_prompts_fractional_qty_and_413(
    isolated_env, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    client: TestClient = isolated_env["client"]

    # 1. camera_id whitespace/newline consistency in query/form routes -> 400
    for bad_cid in ("cam ", " cam", "cam\n", "   "):
        assert client.get("/api/v1/pos/summary", params={"camera_id": bad_cid}).status_code == 400
        assert client.get("/api/v1/reports/combined", params={"camera_id": bad_cid}).status_code == 400
        assert (
            client.post(
                "/api/v1/pos/upload",
                files={"file": ("p.csv", b"timestamp,product,category,quantity,unit_price_try\n2026-12-07T10:00:00,A,B,1,10\n", "text/csv")},
                data={"camera_id": bad_cid},
            ).status_code
            == 400
        )
        assert (
            client.post(
                "/api/v1/analyze",
                files={"file": ("clip.mp4", b"0000", "video/mp4")},
                data={"camera_name": "Bad", "mode": "market", "camera_id": bad_cid},
            ).status_code
            == 400
        )

    # Empty string "" form camera_id treated as None on /pos/upload
    r_empty_cid = client.post(
        "/api/v1/pos/upload",
        files={"file": ("empty_cid.csv", b"timestamp,product,category,quantity,unit_price_try\n2026-12-07T10:00:00,Tea,Drink,1,20\n", "text/csv")},
        data={"camera_id": ""},
    )
    assert r_empty_cid.status_code == 201
    assert r_empty_cid.json()["camera_id"] is None

    # 2. Invalid door_line configurations -> 422
    valid_zone = {
        "id": "z_ok",
        "name": "Masa 1",
        "category": "Genel",
        "zone_type": "table",
        "color_hex": "#10b981",
        "capacity_alert": 4,
        "polygon": [[0.1, 0.1], [0.5, 0.1], [0.5, 0.5], [0.1, 0.5]],
    }
    for bad_line in (
        {"start": [0.5, 0.5], "end": [0.505, 0.505]},  # too short (<0.02)
        {"start": [1.5, 0.5], "end": [0.9, 0.5]},  # out of bounds
        {"start": [True, 0.5], "end": [0.9, 0.5]},  # bool coord
        {"start": [0.1, 0.5], "end": [0.9, 0.5], "in_direction": "up"},  # bad dir
    ):
        assert (
            client.put(
                "/api/v1/cameras/grocery_main/zones",
                json={"zones": [valid_zone], "door_line": bad_line},
            ).status_code
            == 422
        )

    # 3. Fractional POS quantity=0.2 -> total_units >= 1
    frac_csv = (
        b"timestamp,product,category,quantity,unit_price_try\n"
        b"2026-12-07T12:00:00,Bulk Coffee Bean,Kahve,0.2,100\n"
    )
    r_frac = client.post(
        "/api/v1/pos/upload",
        files={"file": ("frac.csv", frac_csv, "text/csv")},
        data={"camera_id": "grocery_main"},
    )
    assert r_frac.status_code == 201
    assert r_frac.json()["total_units"] >= 1
    assert r_frac.json()["total_revenue_try"] == pytest.approx(20.0, abs=0.01)

    r_frac_sum = client.get("/api/v1/pos/summary?camera_id=grocery_main")
    assert r_frac_sum.status_code == 200
    assert r_frac_sum.json()["total_units"] >= 1

    # 4. Size limit 413 checks via monkeypatch
    monkeypatch.setattr(pos_service, "MAX_CSV_BYTES", 32)
    r_csv_413 = client.post(
        "/api/v1/pos/upload",
        files={"file": ("big.csv", b"a" * 64, "text/csv")},
    )
    assert r_csv_413.status_code == 413

    monkeypatch.setattr(app_module, "MAX_VIDEO_UPLOAD_BYTES", 32)
    sample_mp4 = tmp_path / "tiny_over_32b.mp4"
    _create_synthetic_mp4(sample_mp4, width=160, height=120, frames=2)
    with sample_mp4.open("rb") as f:
        r_vid_413 = client.post(
            "/api/v1/analyze",
            files={"file": ("big.mp4", f, "video/mp4")},
            data={"camera_name": "Big", "mode": "market"},
        )
    assert r_vid_413.status_code == 413


# ---------------------------------------------------------------------------
# 6. M1 Iteration 3 Remediation Regression Tests
# ---------------------------------------------------------------------------

def test_concurrent_snapshot_refresh_and_mixed_put_zones_no_permission_error(isolated_env):
    from concurrent.futures import ThreadPoolExecutor

    client: TestClient = isolated_env["client"]

    def snap_worker(_idx: int) -> tuple[int, str, bytes]:
        resp = client.get("/api/v1/cameras/grocery_main/snapshot?refresh=true")
        return resp.status_code, resp.headers.get("content-type", ""), resp.content[:3]

    with ThreadPoolExecutor(max_workers=12) as pool:
        snap_results = list(pool.map(snap_worker, range(24)))

    assert len(snap_results) == 24
    for status, ctype, magic in snap_results:
        assert status == 200
        assert ctype.startswith("image/jpeg")
        assert magic == b"\xff\xd8\xff"

    def mixed_worker(idx: int) -> tuple[str, int, bytes]:
        if idx % 3 == 0:
            payload = {
                "mode": "market",
                "zones": [
                    {
                        "id": f"mix_{idx}",
                        "name": f"Mix {idx}",
                        "category": "Test",
                        "zone_type": "market",
                        "color_hex": "#10b981",
                        "capacity_alert": 4,
                        "polygon": [[0.1, 0.1], [0.5, 0.1], [0.5, 0.5], [0.1, 0.5]],
                    }
                ],
            }
            r = client.put("/api/v1/cameras/grocery_main/zones", json=payload)
            return ("put", r.status_code, b"")
        r = client.get("/api/v1/cameras/grocery_main/snapshot?refresh=true")
        return ("snap", r.status_code, r.content[:3])

    with ThreadPoolExecutor(max_workers=16) as pool:
        mixed_results = list(pool.map(mixed_worker, range(24)))

    for kind, status, magic in mixed_results:
        assert status == 200
        if kind == "snap":
            assert magic == b"\xff\xd8\xff"


def test_pos_csv_extreme_finite_float_overflow_returns_422_zero_db_rows(isolated_env):
    client: TestClient = isolated_env["client"]

    overflow_csvs = [
        (
            "qty_1e308.csv",
            (
                b"timestamp,product,category,quantity,unit_price_try\n"
                b"2026-12-07T10:00:00,Latte,Kahve,1e308,10\n"
            ),
        ),
        (
            "price_1e308_two_rows.csv",
            (
                b"timestamp,product,category,quantity,unit_price_try\n"
                b"2026-12-07T10:00:00,Latte,Kahve,1,1e308\n"
                b"2026-12-07T10:05:00,Mocha,Kahve,1,1e308\n"
            ),
        ),
        (
            "qty_over_limit.csv",
            (
                b"timestamp,product,category,quantity,unit_price_try\n"
                b"2026-12-07T10:00:00,Latte,Kahve,1000001,10\n"
            ),
        ),
        (
            "price_over_limit.csv",
            (
                b"timestamp,product,category,quantity,unit_price_try\n"
                b"2026-12-07T10:00:00,Latte,Kahve,1,1000000001\n"
            ),
        ),
        (
            "product_over_total_limit.csv",
            (
                b"timestamp,product,category,quantity,unit_price_try\n"
                b"2026-12-07T10:00:00,Latte,Kahve,1000000,1000000000\n"
            ),
        ),
        (
            "explicit_total_over_limit.csv",
            (
                b"timestamp,product,category,quantity,unit_price_try,total_try\n"
                b"2026-12-07T10:00:00,Latte,Kahve,1,10,1000000000001\n"
            ),
        ),
    ]

    for fname, raw in overflow_csvs:
        resp = client.post(
            "/api/v1/pos/upload",
            files={"file": (fname, raw, "text/csv")},
        )
        assert resp.status_code == 422, f"{fname} returned {resp.status_code}: {resp.text}"

    assert client.get("/api/v1/pos/uploads").json()["uploads"] == []
    assert database.count_pos_transactions() == 0


# ---------------------------------------------------------------------------
# 7. M1 Iteration 4 Remediation Regression Tests
# ---------------------------------------------------------------------------

def test_concurrent_analyze_overwrite_and_snapshot_refresh_no_winerror32(
    isolated_env, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    from concurrent.futures import ThreadPoolExecutor

    client: TestClient = isolated_env["client"]
    raw_dir: Path = isolated_env["raw_dir"]
    processed_dir: Path = isolated_env["processed_dir"]

    # Create two distinct valid MP4 payloads so overwrites swap real video content
    upload_a = tmp_path / "race_a.mp4"
    upload_b = tmp_path / "race_b.mp4"
    _create_synthetic_mp4(upload_a, width=320, height=240, frames=6)
    _create_synthetic_mp4(upload_b, width=320, height=240, frames=8)
    bytes_a = upload_a.read_bytes()
    bytes_b = upload_b.read_bytes()

    def real_cv_reader_analyze(
        video_path: Path,
        camera_id: str,
        camera_name: str,
        zones_cfg=None,
        mode: str = "market",
        max_frames: int = 320,
        frame_stride: int = 2,
        kvkk_blur: bool = True,
        text_prompts=None,
    ):
        cap = cv2.VideoCapture(str(video_path))
        frames_read = 0
        try:
            assert cap.isOpened(), f"Failed to open {video_path}"
            while frames_read < 3:
                ok, frame = cap.read()
                if not ok or frame is None:
                    break
                frames_read += 1
        finally:
            cap.release()
        assert frames_read >= 1
        res = _make_fake_analyze_result(camera_id, camera_name, mode, video_path.name)
        database.save_camera_run(res)
        return res

    monkeypatch.setattr(app_module, "analyze_video", real_cv_reader_analyze)

    # Seed cam_race so every concurrent POST /analyze overwrites an existing raw file
    r_seed = client.post(
        "/api/v1/analyze",
        files={"file": ("race_seed.mp4", bytes_a, "video/mp4")},
        data={"camera_name": "Race Cam", "mode": "market", "camera_id": "cam_race"},
    )
    assert r_seed.status_code == 200
    assert (raw_dir / "cam_race.mp4").exists()

    # 20 concurrent worker threads running 40 mixed requests:
    # 10 POST /api/v1/analyze (idx % 4 == 0) + 30 GET /snapshot?refresh=true
    def mixed_worker(idx: int) -> tuple[str, int, str, bytes]:
        if idx % 4 == 0:
            payload_bytes = bytes_a if (idx // 4) % 2 == 0 else bytes_b
            resp = client.post(
                "/api/v1/analyze",
                files={"file": (f"race_{idx}.mp4", payload_bytes, "video/mp4")},
                data={"camera_name": "Race Cam", "mode": "market", "camera_id": "cam_race"},
            )
            return ("analyze", resp.status_code, resp.headers.get("content-type", ""), b"")
        resp = client.get("/api/v1/cameras/cam_race/snapshot?refresh=true")
        return ("snapshot", resp.status_code, resp.headers.get("content-type", ""), resp.content)

    with ThreadPoolExecutor(max_workers=20) as pool:
        results = list(pool.map(mixed_worker, range(40)))

    assert len(results) == 40
    analyze_results = [r for r in results if r[0] == "analyze"]
    snapshot_results = [r for r in results if r[0] == "snapshot"]
    assert len(analyze_results) == 10
    assert len(snapshot_results) == 30

    for _kind, status, _ctype, _body in analyze_results:
        assert status == 200

    for _kind, status, ctype, body in snapshot_results:
        assert status == 200
        assert ctype.startswith("image/jpeg")
        assert body[:3] == b"\xff\xd8\xff"
        decoded = cv2.imdecode(np.frombuffer(body, dtype=np.uint8), cv2.IMREAD_COLOR)
        assert decoded is not None and decoded.size > 0

    assert list(raw_dir.glob(".backup_*")) == []
    assert list(raw_dir.glob(".upload_*")) == []
    assert list(processed_dir.glob("tmp_cam_race*")) == []


# ---------------------------------------------------------------------------
# 8. M1 Iteration 5 Remediation Regression Tests
# ---------------------------------------------------------------------------

def _create_solid_mp4(
    path: Path, bgr_color: tuple[int, int, int], width: int = 320, height: int = 240, frames: int = 5
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(path), fourcc, 10.0, (width, height))
    assert writer.isOpened(), f"Could not create solid video at {path}"
    try:
        frame = np.full((height, width, 3), bgr_color, dtype=np.uint8)
        for _ in range(frames):
            writer.write(frame)
    finally:
        writer.release()


def _decode_mean_bgr(jpg_bytes: bytes) -> tuple[float, float, float]:
    img = cv2.imdecode(np.frombuffer(jpg_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
    assert img is not None and img.size > 0
    mean = img.mean(axis=(0, 1))
    return float(mean[0]), float(mean[1]), float(mean[2])


def test_failed_analyze_rollback_invalidates_midflight_snapshot_cache(
    isolated_env, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    client: TestClient = isolated_env["client"]
    raw_dir: Path = isolated_env["raw_dir"]
    processed_dir: Path = isolated_env["processed_dir"]

    # 1. Seed cam_poison with a solid RED video (BGR = (0, 0, 255)) and older mtime
    red_video = raw_dir / "cam_poison.mp4"
    _create_solid_mp4(red_video, (0, 0, 255), frames=5)
    old_mtime = time.time() - 120.0
    os.utime(red_video, (old_mtime, old_mtime))
    red_bytes = red_video.read_bytes()
    database.save_camera_run(
        _make_fake_analyze_result("cam_poison", "Poison Cam", "market", "cam_poison.mp4")
    )

    # 2. Prime GET /snapshot -> must return RED frame
    r_before = client.get("/api/v1/cameras/cam_poison/snapshot")
    assert r_before.status_code == 200
    b_before, g_before, r_ch_before = _decode_mean_bgr(r_before.content)
    assert r_ch_before > 200.0 and b_before < 30.0 and g_before < 30.0

    # 3. Upload a solid BLUE video (BGR = (255, 0, 0)) while a mid-flight
    #    GET /snapshot?refresh=true runs before analyze_video raises RuntimeError
    blue_upload = tmp_path / "blue_upload.mp4"
    _create_solid_mp4(blue_upload, (255, 0, 0), frames=5)

    entered_analyze = threading.Event()
    midflight_done = threading.Event()
    midflight_result: dict[str, Any] = {}

    def midflight_snapshot_worker() -> None:
        assert entered_analyze.wait(timeout=5.0), "analyze_video did not start in time"
        try:
            resp = client.get("/api/v1/cameras/cam_poison/snapshot?refresh=true")
            midflight_result["status_code"] = resp.status_code
            midflight_result["content"] = resp.content
        finally:
            midflight_done.set()

    def slow_failing_analyze(**_kwargs):
        entered_analyze.set()
        assert midflight_done.wait(timeout=5.0), "mid-flight snapshot did not finish in time"
        raise RuntimeError("boom during mid-flight snapshot refresh")

    monkeypatch.setattr(app_module, "analyze_video", slow_failing_analyze)

    snap_thread = threading.Thread(target=midflight_snapshot_worker, daemon=True)
    snap_thread.start()
    try:
        with blue_upload.open("rb") as f:
            r_post = client.post(
                "/api/v1/analyze",
                files={"file": ("blue_upload.mp4", f, "video/mp4")},
                data={"camera_name": "Poison Cam", "mode": "market", "camera_id": "cam_poison"},
            )
    finally:
        snap_thread.join(timeout=5.0)

    assert not snap_thread.is_alive()
    assert r_post.status_code == 500
    assert midflight_result["status_code"] == 200
    b_mid, g_mid, r_ch_mid = _decode_mean_bgr(midflight_result["content"])
    assert b_mid > 200.0 and r_ch_mid < 30.0 and g_mid < 30.0

    # Original RED video on disk must be restored verbatim
    assert red_video.read_bytes() == red_bytes

    # 4. Subsequent default GET /snapshot (refresh=false) must NOT serve the failed BLUE frame;
    #    cache invalidation after rollback must cause it to re-extract the rolled-back RED frame.
    r_after = client.get("/api/v1/cameras/cam_poison/snapshot")
    assert r_after.status_code == 200
    b_after, g_after, r_ch_after = _decode_mean_bgr(r_after.content)
    assert r_ch_after > 200.0 and b_after < 30.0 and g_after < 30.0

    assert list(raw_dir.glob(".backup_*")) == []
    assert list(raw_dir.glob(".upload_*")) == []
    assert list(processed_dir.glob("tmp_cam_poison*")) == []


# ---------------------------------------------------------------------------
# 9. Revision v4.0 Backend Integrity Regression Tests
# ---------------------------------------------------------------------------

def test_live_snapshot_fallback_zone_reload_and_validation(
    isolated_env, monkeypatch: pytest.MonkeyPatch
):
    client: TestClient = isolated_env["client"]
    processed_dir: Path = isolated_env["processed_dir"]

    # 1. Live camera snapshot served from live_frame_{id}.jpg with no raw .mp4
    img = np.full((240, 320, 3), (40, 180, 90), dtype=np.uint8)
    ok, buf = cv2.imencode(".jpg", img)
    assert ok
    (processed_dir / "live_frame_live_sim_video.jpg").write_bytes(buf.tobytes())

    r_snap = client.get("/api/v1/cameras/live_sim_video/snapshot")
    assert r_snap.status_code == 200
    assert r_snap.headers["content-type"].startswith("image/jpeg")
    assert r_snap.content[:3] == b"\xff\xd8\xff"

    # 2. PUT /zones triggers live_manager.reload_zones with zones and door_line
    reloaded = []

    def fake_reload(
        camera_id: str,
        zones_cfg: list[dict[str, Any]],
        door_line: dict[str, Any] | None = None,
    ) -> bool:
        reloaded.append((camera_id, [z["id"] for z in zones_cfg], door_line["name"] if door_line else None))
        return True

    monkeypatch.setattr(app_module.live_manager, "reload_zones", fake_reload)
    r_put = client.put(
        "/api/v1/cameras/grocery_main/zones",
        json={
            "mode": "cafe",
            "door_line": {
                "enabled": True,
                "name": "Kapi 1",
                "start": [0.1, 0.85],
                "end": [0.9, 0.85],
                "in_direction": "right",
                "color_hex": "#f59e0b",
            },
            "zones": [
                {
                    "id": "bar_1",
                    "name": "Bar 1",
                    "category": "Bar",
                    "zone_type": "exclusion",
                    "color_hex": "#8b5cf6",
                    "capacity_alert": 0,
                    "polygon": [[0.1, 0.1], [0.4, 0.1], [0.4, 0.5], [0.1, 0.5]],
                }
            ],
        },
    )
    assert r_put.status_code == 200
    assert reloaded == [("grocery_main", ["bar_1"], "Kapi 1")]

    # 3. POST /api/v1/live/start rejects invalid sample_fps / mode with 422
    for bad_body in (
        {"source": "0", "sample_fps": 0},
        {"source": "0", "sample_fps": 99},
        {"source": "0", "sample_fps": "not-a-float"},
        {"source": "0", "mode": "warehouse"},
    ):
        assert client.post("/api/v1/live/start", json=bad_body).status_code == 422


def test_get_camera_dynamic_pos_csv_refresh(isolated_env):
    client: TestClient = isolated_env["client"]

    r_before = client.get("/api/v1/cameras/grocery_main")
    assert r_before.status_code == 200
    assert r_before.json()["pos_source"] == "mock"

    csv_bytes = (
        b"timestamp,product,category,quantity,unit_price_try,zone_id,order_id\n"
        b"2026-12-07T10:15:00,Flat White,Kahve,2,110.00,fresh_produce,ORD-501\n"
        b"2026-12-07T15:30:00,Tiramisu,Tatli,1,140.00,beverages_snacks,ORD-502\n"
    )
    r_up = client.post(
        "/api/v1/pos/upload",
        files={"file": ("live_pos.csv", csv_bytes, "text/csv")},
        data={"camera_id": "grocery_main"},
    )
    assert r_up.status_code == 201

    r_after = client.get("/api/v1/cameras/grocery_main")
    assert r_after.status_code == 200
    body = r_after.json()
    assert body["pos_source"] == "csv"
    assert body["funnel"]["purchased"] == 2
    hr_10 = next(h for h in body["hourly_projection"] if h["hour"] == "10:00")
    assert hr_10["orders"] == 1
    assert hr_10["revenue_try"] == pytest.approx(220.0, abs=0.01)


def test_v2_settings_crud_hot_reload_and_table_clean_endpoint(isolated_env, monkeypatch):
    client: TestClient = isolated_env["client"]

    # 1. GET default settings for existing camera
    r_get = client.get("/api/v1/cameras/grocery_main/settings")
    assert r_get.status_code == 200
    s_body = r_get.json()["settings"]
    assert s_body["rfdetr_variant"] == "small"
    assert s_body["service_wait_alert_sec"] == 300.0
    assert s_body["queue_abandon_min_sec"] == 20.0

    # 2. Invalid settings -> 422
    for bad_payload in (
        {"rfdetr_variant": "giant"},
        {"service_wait_alert_sec": 1.0},  # below ge=3.0
        {"conf_threshold": True},  # bool rejected
    ):
        assert client.put("/api/v1/cameras/grocery_main/settings", json=bad_payload).status_code == 422

    # 3. Valid PUT persists to JSON & SQLite and triggers live_manager.reload_settings
    reloaded_settings = []

    def fake_reload_settings(camera_id: str, settings: dict[str, Any]) -> bool:
        reloaded_settings.append((camera_id, settings["service_wait_alert_sec"], settings["rfdetr_variant"]))
        return True

    monkeypatch.setattr(app_module.live_manager, "reload_settings", fake_reload_settings)
    custom = {
        "rfdetr_variant": "nano",
        "conf_threshold": 0.4,
        "service_wait_alert_sec": 15.0,
        "min_session_for_clean_sec": 10.0,
        "occupy_debounce_sec": 1.5,
        "vacate_debounce_sec": 2.5,
        "queue_wait_alert_sec": 30.0,
        "queue_abandon_min_sec": 12.0,
        "browse_min_sec": 3.0,
        "browse_max_speed_norm": 0.09,
    }
    r_put = client.put("/api/v1/cameras/grocery_main/settings", json=custom)
    assert r_put.status_code == 200
    assert r_put.json()["settings"]["service_wait_alert_sec"] == 15.0
    assert reloaded_settings == [("grocery_main", 15.0, "nano")]
    assert database.get_camera_settings_from_db("grocery_main")["rfdetr_variant"] == "nano"

    # 4. POST /tables/{table_id}/clean transitions a needs_cleaning table to empty
    run_payload = database.get_camera_run("grocery_main")
    assert run_payload is not None
    run_payload["cafe_analytics"] = {
        "enabled": True,
        "customer_count": 2,
        "excluded_count": 0,
        "tables_total": 1,
        "tables_occupied": 0,
        "tables_empty": 0,
        "tables_needs_cleaning": 1,
        "tables_needs_service": 0,
        "total_turnovers": 1,
        "tables": [{"table_id": "table_1", "name": "Masa 1", "status": "needs_cleaning"}],
        "customer_sessions": [],
    }
    database.save_camera_run(run_payload)

    r_clean = client.post("/api/v1/cameras/grocery_main/tables/table_1/clean")
    assert r_clean.status_code == 200
    assert r_clean.json()["status"] == "empty"
    updated_run = database.get_camera_run("grocery_main")
    assert updated_run["cafe_analytics"]["tables"][0]["status"] == "empty"
    assert updated_run["cafe_analytics"]["tables_needs_cleaning"] == 0
    assert updated_run["cafe_analytics"]["tables_empty"] == 1


def test_analyze_upload_with_auto_discover_wires_zones_door_and_anchor(
    isolated_env, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    client: TestClient = isolated_env["client"]
    sample_mp4 = tmp_path / "auto_upload.mp4"
    _create_synthetic_mp4(sample_mp4, width=320, height=240, frames=4)

    mock_zones = [
        {
            "id": "auto_zone_1",
            "name": "Kasa & Reyon 1",
            "category": "Otomatik Bolge",
            "zone_type": "market",
            "color_hex": "#10b981",
            "capacity_alert": 4,
            "polygon": [[0.1, 0.2], [0.5, 0.2], [0.5, 0.7], [0.1, 0.7]],
        }
    ]
    mock_door_line = {
        "enabled": True,
        "name": "Otomatik Giris",
        "start": [0.15, 0.85],
        "end": [0.85, 0.85],
        "in_direction": "left",
        "color_hex": "#f59e0b",
    }

    discover_calls: list[dict[str, Any]] = []

    def fake_discover(video_path: Path, mode: str = "market", rfdetr_variant: str = "small"):
        discover_calls.append(
            {"video_exists": video_path.exists(), "mode": mode, "rfdetr_variant": rfdetr_variant}
        )
        return {
            "mode": mode,
            "zones": mock_zones,
            "door_line": mock_door_line,
            "checkout_anchor": [0.2, 0.4],
            "stats": {"frames_sampled": 4},
            "summary": "mock",
        }

    captured_analyze: list[dict[str, Any]] = []

    def fake_analyze(
        video_path: Path,
        camera_id: str,
        camera_name: str,
        zones_cfg=None,
        mode: str = "market",
        door_line=None,
        settings=None,
        max_frames: int = 120,
        frame_stride: int = 3,
        kvkk_blur: bool = True,
    ):
        captured_analyze.append(
            {
                "camera_id": camera_id,
                "mode": mode,
                "zones_cfg": zones_cfg,
                "door_line": door_line,
                "settings": settings,
            }
        )
        res = _make_fake_analyze_result(camera_id, camera_name, mode, video_path.name)
        database.save_camera_run(res)
        return res

    monkeypatch.setattr("cv_engine.auto_zones.discover_camera_zones", fake_discover)
    monkeypatch.setattr(app_module, "analyze_video", fake_analyze)

    with sample_mp4.open("rb") as f:
        r_ok = client.post(
            "/api/v1/analyze",
            files={"file": ("market_auto.mp4", f, "video/mp4")},
            data={
                "camera_name": "Auto Discover Cam",
                "mode": "market",
                "camera_id": "auto_cam_1",
                "auto_discover": "true",
            },
        )

    assert r_ok.status_code == 200
    body = r_ok.json()
    assert body["camera_id"] == "auto_cam_1"
    assert body["auto_discover_summary"] == "mock"
    assert len(discover_calls) == 1
    assert discover_calls[0] == {"video_exists": True, "mode": "market", "rfdetr_variant": "small"}

    assert len(captured_analyze) == 1
    call = captured_analyze[0]
    assert [z["id"] for z in call["zones_cfg"]] == ["auto_zone_1"]
    assert call["door_line"]["name"] == "Otomatik Giris"
    assert call["settings"]["checkout_anchor"] == [0.2, 0.4]

    r_zones = client.get("/api/v1/cameras/auto_cam_1/zones")
    assert r_zones.status_code == 200
    zones_body = r_zones.json()
    assert [z["id"] for z in zones_body["zones"]] == ["auto_zone_1"]
    assert zones_body["door_line"]["name"] == "Otomatik Giris"

    r_settings = client.get("/api/v1/cameras/auto_cam_1/settings")
    assert r_settings.status_code == 200
    assert r_settings.json()["settings"]["checkout_anchor"] == [0.2, 0.4]
