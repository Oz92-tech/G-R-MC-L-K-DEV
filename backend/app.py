"""Retail Vision V2 (Apache-2.0) — FastAPI Backend & Analytics API."""

from __future__ import annotations

import csv
import inspect
import io
import json
import logging
import math
import os
import re
import sys
import threading
import time
from contextlib import asynccontextmanager
from datetime import date
from pathlib import Path
from typing import Annotated, Any
from uuid import uuid4

import cv2
from fastapi import Body, FastAPI, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
from starlette.concurrency import run_in_threadpool

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend import database, pos_service, zones_service
from backend.live_manager import live_manager
from backend.schemas import (
    AnalyticsSettings,
    AutoDiscoverRequest,
    AutoDiscoverResponse,
    CameraListResponse,
    CameraSettingsResponse,
    CameraZonesResponse,
    CombinedReportResponse,
    DoorLineConfig,
    HealthResponse,
    LiveStartRequest,
    PosSummaryResponse,
    PosUploadResponse,
    PosUploadsListResponse,
    ReanalyzeRequest,
    TableCleanResponse,
    UpdateZonesRequest,
    ZoneConfig,
    ensure_valid_camera_id,
)
from cv_engine.analyzer import (
    analyze_video,
    build_pos_fusion_and_hourly,
    load_pos_profile,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
)
logger = logging.getLogger("retail_vision.api")

PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
RAW_DIR = PROJECT_ROOT / "data" / "raw"
FRONTEND_DIR = PROJECT_ROOT / "frontend"

ALLOWED_VIDEO_EXTS = {".mp4", ".avi", ".mov", ".webm", ".mkv"}
MAX_VIDEO_UPLOAD_BYTES = 2048 * 1024 * 1024  # 2 GB
UPLOAD_CHUNK_SIZE = 1024 * 1024  # 1 MB

_CAMERA_LOCKS_GUARD = threading.Lock()
_CAMERA_LOCKS: dict[str, threading.Lock] = {}


def _get_camera_lock(camera_id: str) -> threading.Lock:
    with _CAMERA_LOCKS_GUARD:
        lock = _CAMERA_LOCKS.get(camera_id)
        if lock is None:
            lock = threading.Lock()
            _CAMERA_LOCKS[camera_id] = lock
        return lock


@asynccontextmanager
async def lifespan(_app: FastAPI):
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    database.init_db()
    logger.info(
        "event=startup processed_dir=%s raw_dir=%s db_path=%s",
        PROCESSED_DIR,
        RAW_DIR,
        database.DB_PATH,
    )
    yield


app = FastAPI(
    title="Retail Vision AI — V2 Kamera Analitik API (Apache-2.0)",
    description=(
        "Perakende ve kafe CCTV video analitigi "
        "(RF-DETR Apache-2.0 + ByteTrack + Kapi/Masa/Kuyruk Analitigi + KVKK Blur + POS Fusion)"
    ),
    version="2.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000", "http://127.0.0.1:3000", "*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _sanitize_nonfinite_values(val: Any) -> Any:
    """Recursively convert non-finite floats (NaN/Inf) and non-JSON primitives for 422 responses."""
    if isinstance(val, float):
        if math.isnan(val):
            return "NaN"
        if math.isinf(val):
            return "Infinity" if val > 0 else "-Infinity"
        return val
    if isinstance(val, dict):
        return {k: _sanitize_nonfinite_values(v) for k, v in val.items()}
    if isinstance(val, (list, tuple)):
        return [_sanitize_nonfinite_values(v) for v in val]
    if isinstance(val, BaseException):
        return str(val)
    if isinstance(val, bytes):
        return val.decode("utf-8", errors="replace")
    return val


@app.exception_handler(RequestValidationError)
async def request_validation_exception_handler(
    _request: Request, exc: RequestValidationError
) -> JSONResponse:
    sanitized_errors = jsonable_encoder(_sanitize_nonfinite_values(exc.errors()))
    return JSONResponse(status_code=422, content={"detail": sanitized_errors})


def _save_upload_stream(upload: UploadFile, staging_path: Path, max_bytes: int) -> int:
    staging_path.parent.mkdir(parents=True, exist_ok=True)
    total = 0
    upload.file.seek(0)
    with staging_path.open("wb") as out:
        while True:
            chunk = upload.file.read(UPLOAD_CHUNK_SIZE)
            if not chunk:
                break
            total += len(chunk)
            if total > max_bytes:
                raise HTTPException(
                    status_code=413,
                    detail=f"Dosya boyutu maksimum limiti ({max_bytes // (1024 * 1024)} MB) asiyor.",
                )
            out.write(chunk)
    return total


def _read_bounded_bytes(upload: UploadFile, max_bytes: int) -> bytes:
    upload.file.seek(0)
    chunks: list[bytes] = []
    total = 0
    while True:
        chunk = upload.file.read(UPLOAD_CHUNK_SIZE)
        if not chunk:
            break
        total += len(chunk)
        if total > max_bytes:
            raise HTTPException(
                status_code=413,
                detail=f"CSV dosyasi maksimum limiti ({max_bytes // (1024 * 1024)} MB) asiyor.",
            )
        chunks.append(chunk)
    return b"".join(chunks)


def _probe_video(video_path: Path) -> None:
    cap = cv2.VideoCapture(str(video_path))
    try:
        if not cap.isOpened():
            raise HTTPException(
                status_code=400,
                detail="Yuklenen video dosyasi OpenCV tarafindan acilamadi.",
            )
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        if width <= 0 or height <= 0:
            raise HTTPException(
                status_code=400,
                detail="Gecersiz video cozunurlugu (genislik/yukseklik 0).",
            )
        ok, frame = cap.read()
        if not ok or frame is None:
            raise HTTPException(
                status_code=400,
                detail="Video dosyasi okunabilir kare icermiyor veya bozuk.",
            )
    finally:
        cap.release()


def _parse_zones_json_form(zones_json: str | None) -> list[dict[str, Any]] | None:
    if zones_json is None or not zones_json.strip():
        return None
    try:
        raw = json.loads(zones_json)
    except json.JSONDecodeError as exc:
        raise HTTPException(status_code=422, detail=f"Gecersiz zones_json: {exc}") from exc
    if not isinstance(raw, list) or len(raw) == 0:
        raise HTTPException(
            status_code=422,
            detail="zones_json en az 1 bolge iceren bir JSON dizisi olmalidir.",
        )
    try:
        validated = UpdateZonesRequest(zones=[ZoneConfig.model_validate(z) for z in raw])
    except Exception as exc:
        raise HTTPException(status_code=422, detail=f"Gecersiz bolge tanimi: {exc}") from exc
    return [z.model_dump() for z in validated.zones]


def _cleanup_temp_artifacts(camera_id: str, processed_dir: Path) -> None:
    leaked_tmp = processed_dir / f"tmp_{camera_id}.mp4"
    if leaked_tmp.exists():
        try:
            leaked_tmp.unlink()
        except OSError:
            pass


def _invoke_analyze_locked(
    *,
    video_path: Path,
    camera_id: str,
    camera_name: str,
    zones_cfg: list[dict[str, Any]] | None,
    mode: str,
    door_line: dict[str, Any] | None = None,
    settings: dict[str, Any] | None = None,
    max_frames: int,
    frame_stride: int,
    staging_path: Path | None = None,
    dest_path: Path | None = None,
    processed_dir: Path,
    sync_zones_to_db: bool = False,
    sync_settings_to_db: bool = False,
) -> dict[str, Any]:
    lock = _get_camera_lock(camera_id)
    t0 = time.perf_counter()
    with lock:
        snapshot_lock = zones_service.get_snapshot_lock(camera_id, processed_dir=processed_dir)
        backup_path: Path | None = None
        replaced_dest = False
        try:
            if staging_path is not None and dest_path is not None:
                dest_path.parent.mkdir(parents=True, exist_ok=True)
                with snapshot_lock:
                    if dest_path.exists():
                        backup_path = (
                            dest_path.parent / f".backup_{uuid4().hex}{dest_path.suffix}"
                        )
                        os.replace(dest_path, backup_path)
                    os.replace(staging_path, dest_path)
                    replaced_dest = True

            sig_params = inspect.signature(analyze_video).parameters
            kwargs: dict[str, Any] = {
                "video_path": video_path,
                "camera_id": camera_id,
                "camera_name": camera_name,
                "zones_cfg": zones_cfg,
                "mode": mode,
                "max_frames": max_frames,
                "frame_stride": frame_stride,
                "kvkk_blur": True,
            }
            if "door_line" in sig_params:
                kwargs["door_line"] = door_line
            if "settings" in sig_params and settings is not None:
                kwargs["settings"] = settings

            result = analyze_video(**kwargs)

            if sync_zones_to_db and zones_cfg:
                update_kwargs: dict[str, Any] = {
                    "zones": [ZoneConfig.model_validate(z) for z in zones_cfg],
                    "mode": mode,
                }
                if door_line is not None:
                    update_kwargs["door_line"] = DoorLineConfig.model_validate(door_line)
                try:
                    zones_service.update_camera_zones(
                        camera_id=camera_id,
                        payload=UpdateZonesRequest(**update_kwargs),
                    )
                except HTTPException as exc:
                    if exc.status_code != 404:
                        raise
                    database.replace_camera_zones(
                        camera_id=camera_id,
                        zones=zones_cfg,
                        camera_name=camera_name,
                        mode=mode,
                    )
                    if door_line is not None:
                        database.save_camera_door_line(camera_id=camera_id, door_line=door_line)
            elif sync_zones_to_db and door_line is not None:
                database.save_camera_door_line(camera_id=camera_id, door_line=door_line)

            if sync_settings_to_db and settings is not None:
                validated_settings = AnalyticsSettings.model_validate(settings)
                try:
                    zones_service.update_camera_settings(
                        camera_id=camera_id, payload=validated_settings
                    )
                except HTTPException as exc:
                    if exc.status_code != 404:
                        raise
                    database.save_camera_settings(
                        camera_id=camera_id, settings=validated_settings.model_dump()
                    )

            if staging_path is not None and dest_path is not None:
                zones_service.update_camera_video_file_if_configured(
                    camera_id=camera_id, video_filename=dest_path.name
                )

            elapsed_ms = int((time.perf_counter() - t0) * 1000)
            logger.info(
                "event=analyze_complete camera_id=%s mode=%s duration_ms=%d",
                camera_id,
                mode,
                elapsed_ms,
            )
            return result
        except HTTPException:
            _restore_dest_on_failure(snapshot_lock, dest_path, backup_path, replaced_dest)
            raise
        except Exception as exc:
            _restore_dest_on_failure(snapshot_lock, dest_path, backup_path, replaced_dest)
            logger.exception("event=analyze_failed camera_id=%s", camera_id)
            raise HTTPException(
                status_code=500,
                detail="Video analizi sirasinda beklenmeyen bir hata olustu.",
            ) from exc
        finally:
            if backup_path is not None and backup_path.exists():
                try:
                    backup_path.unlink()
                except OSError:
                    pass
            _cleanup_temp_artifacts(camera_id, processed_dir)
            if staging_path is not None and replaced_dest:
                with snapshot_lock:
                    zones_service.invalidate_snapshot_cache(
                        camera_id, processed_dir=processed_dir
                    )


def _restore_dest_on_failure(
    snapshot_lock: threading.RLock,
    dest_path: Path | None,
    backup_path: Path | None,
    replaced_dest: bool,
) -> None:
    if dest_path is None or not ((backup_path is not None and backup_path.exists()) or replaced_dest):
        return
    with snapshot_lock:
        if backup_path is not None and backup_path.exists():
            os.replace(backup_path, dest_path)
        elif replaced_dest and dest_path.exists():
            try:
                dest_path.unlink()
            except OSError:
                pass


@app.get("/", include_in_schema=False)
def serve_dashboard() -> FileResponse:
    index_path = FRONTEND_DIR / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=404, detail="Dashboard dosyasi bulunamadi.")
    return FileResponse(str(index_path))


@app.get("/media/{filename:path}", include_in_schema=False)
def serve_media(filename: str) -> FileResponse:
    if not filename or "/" in filename or "\\" in filename or ".." in filename:
        raise HTTPException(status_code=404, detail="Medya dosyasi bulunamadi.")
    base_dir = PROCESSED_DIR.resolve()
    target = (base_dir / filename).resolve()
    if not target.is_relative_to(base_dir) or target == base_dir or not target.is_file():
        raise HTTPException(status_code=404, detail="Medya dosyasi bulunamadi.")
    return FileResponse(str(target))


@app.get("/api/v1/health", response_model=HealthResponse)
def health() -> HealthResponse:
    return HealthResponse(
        status="ok",
        service="retail-vision-mvp",
        cameras_ready=len(database.list_camera_runs()),
        db_status=database.check_db_health(),
        pos_records=database.count_pos_transactions(),
    )


@app.get("/api/v1/cameras", response_model=CameraListResponse)
def api_list_cameras() -> dict[str, Any]:
    return {"cameras": database.list_camera_runs()}


@app.get("/api/v1/cameras/{camera_id}")
def api_get_camera(camera_id: str) -> dict[str, Any]:
    ensure_valid_camera_id(camera_id)
    data = database.get_camera_run(camera_id)
    if not data:
        raise HTTPException(status_code=404, detail=f"Kamera verisi bulunamadi: {camera_id}")
    pos_txs = database.query_pos_transactions(camera_id=camera_id)
    if pos_txs:
        kpis = dict(data.get("kpis") or {})
        door_entries = int(kpis.get("door_entries") or 0)
        hourly_proj, ranking, funnel, pos_source = build_pos_fusion_and_hourly(
            zone_stats=list(data.get("zones") or []),
            unique_visitors=int(kpis.get("unique_visitors") or 0),
            avg_dwell_sec=float(kpis.get("avg_dwell_sec") or 0.0),
            pos_profile=load_pos_profile(),
            pos_transactions=pos_txs,
            door_entries=door_entries,
        )
        data["pos_source"] = pos_source
        data["hourly_projection"] = hourly_proj
        data["consumption_ranking"] = ranking
        data["funnel"] = funnel
        kpis["conversion_rate_pct"] = funnel["conversion_rate_pct"]
        kpis["peak_hour"] = funnel["peak_hour"]
        data["kpis"] = kpis

        # Recompute store-level real RevPASH dynamically when CSV POS data exists
        ca = data.get("cafe_analytics")
        if isinstance(ca, dict) and ca.get("tables_total", 0) > 0:
            total_rev = sum(float(tx["total_try"]) for tx in pos_txs)
            active_hrs = max(1, len({str(tx["hour_bucket"]) for tx in pos_txs}))
            ca["revpash_try"] = round(total_rev / (ca["tables_total"] * active_hrs), 2)
    elif "pos_source" not in data:
        data["pos_source"] = "mock"
    return data


@app.post("/api/v1/analyze")
async def api_analyze_upload(
    file: Annotated[UploadFile, File(...)],
    camera_name: str = Form("Ozel Yuklenen Kamera"),
    mode: str = Form("market"),
    camera_id: str | None = Form(default=None),
    zones_json: str | None = Form(default=None),
    auto_discover: bool = Form(default=False),
) -> dict[str, Any]:
    """Upload a custom video, probe it, run RF-DETR (Apache-2.0) + ByteTrack + KVKK blur."""
    if mode not in ("market", "cafe"):
        raise HTTPException(
            status_code=422, detail="Gecersiz mode. 'market' veya 'cafe' olmalidir."
        )
    if not file.filename:
        raise HTTPException(status_code=400, detail="Video dosya adi eksik.")
    ext = Path(file.filename).suffix.lower()
    if ext not in ALLOWED_VIDEO_EXTS:
        raise HTTPException(
            status_code=400,
            detail="Lutfen gecerli bir video dosyasi (.mp4, .avi, .mov, .webm, .mkv) yukleyin.",
        )

    if camera_id is not None and camera_id != "":
        resolved_camera_id = ensure_valid_camera_id(camera_id)
    else:
        safe_stem = (
            re.sub(r"[^a-zA-Z0-9_-]+", "_", Path(file.filename).stem).strip("_")[:32]
            or "custom_cam"
        )
        resolved_camera_id = ensure_valid_camera_id(f"custom_{safe_stem.lower()}")

    parsed_zones = _parse_zones_json_form(zones_json)
    resolved_cam_name = camera_name.strip() or f"Kamera — {resolved_camera_id}"
    settings_dict = zones_service.get_camera_settings_dict(resolved_camera_id)

    staging_path = RAW_DIR / f".upload_{uuid4().hex}{ext}"
    dest_path = RAW_DIR / f"{resolved_camera_id}{ext}"

    try:
        total_bytes = await run_in_threadpool(
            _save_upload_stream, file, staging_path, MAX_VIDEO_UPLOAD_BYTES
        )
        if total_bytes == 0:
            raise HTTPException(status_code=400, detail="Bos video dosyasi yuklenemez.")

        await run_in_threadpool(_probe_video, staging_path)

        zones_to_use = parsed_zones
        discovered_door_line: dict[str, Any] | None = None
        auto_discover_summary: str | None = None
        sync_settings_to_db = False

        if auto_discover and parsed_zones is None:
            from cv_engine.auto_zones import discover_camera_zones

            variant = str(settings_dict.get("rfdetr_variant") or "small")
            try:
                discovered = await run_in_threadpool(
                    discover_camera_zones,
                    staging_path,
                    mode=mode,
                    rfdetr_variant=variant,
                )
                raw_discovered = (
                    discovered.model_dump()
                    if hasattr(discovered, "model_dump")
                    else dict(discovered)
                )
                raw_zones = raw_discovered.get("zones") or []
                validated_zones = [ZoneConfig.model_validate(z).model_dump() for z in raw_zones]
                if validated_zones:
                    zones_to_use = validated_zones

                raw_door_line = raw_discovered.get("door_line")
                if raw_door_line is not None:
                    discovered_door_line = DoorLineConfig.model_validate(raw_door_line).model_dump()

                raw_anchor = raw_discovered.get("checkout_anchor")
                if raw_anchor is not None:
                    try:
                        merged_settings = AnalyticsSettings.model_validate(
                            {**settings_dict, "checkout_anchor": raw_anchor}
                        )
                    except (ValueError, TypeError) as anchor_exc:
                        logger.warning(
                            "event=upload_auto_discover_invalid_anchor camera_id=%s error=%s",
                            resolved_camera_id,
                            anchor_exc,
                        )
                    else:
                        settings_dict = merged_settings.model_dump()
                        try:
                            await run_in_threadpool(
                                zones_service.update_camera_settings,
                                resolved_camera_id,
                                merged_settings,
                            )
                        except HTTPException as settings_exc:
                            if settings_exc.status_code != 404:
                                raise
                            sync_settings_to_db = True

                summary_val = raw_discovered.get("summary")
                if isinstance(summary_val, str) and summary_val.strip():
                    auto_discover_summary = summary_val.strip()
            except Exception as exc:  # noqa: BLE001
                logger.warning(
                    "event=upload_auto_discover_fallback camera_id=%s mode=%s error=%s",
                    resolved_camera_id,
                    mode,
                    exc,
                )

        result = await run_in_threadpool(
            _invoke_analyze_locked,
            video_path=dest_path,
            camera_id=resolved_camera_id,
            camera_name=resolved_cam_name,
            zones_cfg=zones_to_use,
            mode=mode,
            door_line=discovered_door_line,
            settings=settings_dict,
            max_frames=120,
            frame_stride=3,
            staging_path=staging_path,
            dest_path=dest_path,
            processed_dir=PROCESSED_DIR,
            sync_zones_to_db=bool(zones_to_use or discovered_door_line),
            sync_settings_to_db=sync_settings_to_db,
        )
        if auto_discover_summary is not None:
            result = {**result, "auto_discover_summary": auto_discover_summary}
        return result
    finally:
        if staging_path.exists():
            try:
                staging_path.unlink()
            except OSError:
                pass


@app.get("/api/v1/cameras/{camera_id}/zones", response_model=CameraZonesResponse)
def api_get_camera_zones(camera_id: str) -> CameraZonesResponse:
    return zones_service.get_camera_zones(camera_id)


@app.put("/api/v1/cameras/{camera_id}/zones", response_model=CameraZonesResponse)
def api_update_camera_zones(
    camera_id: str, payload: UpdateZonesRequest
) -> CameraZonesResponse:
    resp = zones_service.update_camera_zones(camera_id, payload)
    live_manager.reload_zones(
        camera_id,
        [z.model_dump() for z in resp.zones],
        resp.door_line.model_dump() if resp.door_line else None,
    )
    return resp


@app.post("/api/v1/cameras/{camera_id}/zones/reset", response_model=CameraZonesResponse)
def api_reset_camera_zones(camera_id: str) -> CameraZonesResponse:
    resp = zones_service.reset_camera_zones(camera_id)
    live_manager.reload_zones(
        camera_id,
        [z.model_dump() for z in resp.zones],
        resp.door_line.model_dump() if resp.door_line else None,
    )
    return resp


@app.get("/api/v1/cameras/{camera_id}/settings", response_model=CameraSettingsResponse)
def api_get_camera_settings(camera_id: str) -> CameraSettingsResponse:
    return zones_service.get_camera_settings(camera_id)


@app.put("/api/v1/cameras/{camera_id}/settings", response_model=CameraSettingsResponse)
def api_update_camera_settings(
    camera_id: str, payload: AnalyticsSettings
) -> CameraSettingsResponse:
    resp = zones_service.update_camera_settings(camera_id, payload)
    live_manager.reload_settings(camera_id, resp.settings.model_dump())
    return resp


@app.post(
    "/api/v1/cameras/{camera_id}/tables/{table_id}/clean",
    response_model=TableCleanResponse,
)
def api_mark_table_cleaned(camera_id: str, table_id: str) -> TableCleanResponse:
    ensure_valid_camera_id(camera_id)
    ensure_valid_camera_id(table_id)
    live_updated = live_manager.mark_table_cleaned(camera_id, table_id)

    data = database.get_camera_run(camera_id)
    if data and isinstance(data.get("cafe_analytics"), dict):
        ca = data["cafe_analytics"]
        tables = ca.get("tables") or []
        found = False
        for t in tables:
            if t.get("table_id") == table_id:
                found = True
                if t.get("status") == "needs_cleaning":
                    t["status"] = "empty"
        if found:
            ca["tables_occupied"] = sum(1 for t in tables if t.get("status") == "occupied")
            ca["tables_needs_cleaning"] = sum(
                1 for t in tables if t.get("status") == "needs_cleaning"
            )
            ca["tables_empty"] = sum(1 for t in tables if t.get("status") == "empty")
            database.save_camera_run(data)
        elif not live_updated:
            raise HTTPException(status_code=404, detail=f"Masa bulunamadi: {table_id}")
    elif not live_updated:
        raise HTTPException(status_code=404, detail=f"Kamera verisi bulunamadi: {camera_id}")

    return TableCleanResponse(
        camera_id=camera_id, table_id=table_id, status="empty", live_updated=live_updated
    )


@app.get("/api/v1/cameras/{camera_id}/snapshot")
async def api_get_camera_snapshot(
    camera_id: str, refresh: bool = Query(default=False)
) -> Response:
    jpg_bytes = await run_in_threadpool(
        zones_service.get_or_extract_snapshot_bytes, camera_id, refresh=refresh
    )
    return Response(content=jpg_bytes, media_type="image/jpeg")


@app.post("/api/v1/cameras/{camera_id}/auto-discover", response_model=AutoDiscoverResponse)
async def api_auto_discover_zones(
    camera_id: str, payload: Annotated[AutoDiscoverRequest | None, Body()] = None
) -> AutoDiscoverResponse:
    ensure_valid_camera_id(camera_id)
    video_path, _, saved_mode, *_ = await run_in_threadpool(
        zones_service.resolve_camera_video_and_params,
        camera_id,
        allow_annotated_fallback=True,
    )
    resolved_mode = payload.mode if (payload and payload.mode) else saved_mode
    settings_dict = await run_in_threadpool(zones_service.get_camera_settings_dict, camera_id)
    variant = str(settings_dict.get("rfdetr_variant") or "small")

    from cv_engine.auto_zones import discover_camera_zones

    try:
        proposal = await run_in_threadpool(
            discover_camera_zones,
            video_path,
            mode=resolved_mode,
            rfdetr_variant=variant,
        )
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("event=auto_discover_failed camera_id=%s", camera_id)
        raise HTTPException(
            status_code=500,
            detail="Otomatik bolge kesfi sirasinda beklenmeyen bir hata olustu.",
        ) from exc

    raw_proposal = proposal.model_dump() if hasattr(proposal, "model_dump") else dict(proposal)
    return AutoDiscoverResponse.model_validate(
        {
            "camera_id": camera_id,
            "mode": raw_proposal.get("mode", resolved_mode),
            "zones": raw_proposal.get("zones", []),
            "door_line": raw_proposal.get("door_line"),
            "checkout_anchor": raw_proposal.get("checkout_anchor"),
            "stats": raw_proposal.get("stats", {}),
            "summary": raw_proposal.get("summary", ""),
        }
    )


@app.post("/api/v1/cameras/{camera_id}/reanalyze")
async def api_reanalyze_camera(
    camera_id: str, payload: Annotated[ReanalyzeRequest | None, Body()] = None
) -> dict[str, Any]:
    video_path, cam_name, saved_mode, max_frames, frame_stride, zones_dicts, door_line_dict = (
        await run_in_threadpool(
            zones_service.resolve_camera_video_and_params,
            camera_id,
            allow_annotated_fallback=False,
        )
    )
    settings_dict = await run_in_threadpool(zones_service.get_camera_settings_dict, camera_id)
    req_mode = payload.mode if (payload and payload.mode) else saved_mode

    return await run_in_threadpool(
        _invoke_analyze_locked,
        video_path=video_path,
        camera_id=camera_id,
        camera_name=cam_name,
        zones_cfg=zones_dicts,
        mode=req_mode,
        door_line=door_line_dict,
        settings=settings_dict,
        max_frames=max_frames,
        frame_stride=frame_stride,
        staging_path=None,
        dest_path=None,
        processed_dir=PROCESSED_DIR,
        sync_zones_to_db=False,
    )


@app.post("/api/v1/pos/upload", response_model=PosUploadResponse, status_code=201)
async def api_upload_pos_csv(
    file: Annotated[UploadFile, File(...)],
    camera_id: str | None = Form(default=None),
) -> PosUploadResponse:
    raw_bytes = await run_in_threadpool(_read_bounded_bytes, file, pos_service.MAX_CSV_BYTES)
    return await run_in_threadpool(
        pos_service.ingest_pos_csv,
        file.filename or "",
        raw_bytes,
        camera_id=camera_id,
    )


@app.get("/api/v1/pos/uploads", response_model=PosUploadsListResponse)
def api_list_pos_uploads() -> PosUploadsListResponse:
    return pos_service.list_pos_uploads()


@app.get("/api/v1/pos/summary", response_model=PosSummaryResponse)
def api_get_pos_summary(camera_id: str | None = Query(default=None)) -> PosSummaryResponse:
    return pos_service.get_pos_summary(camera_id=camera_id)


@app.get("/api/v1/reports/combined", response_model=CombinedReportResponse)
def api_get_combined_report(
    camera_id: str | None = Query(default=None),
) -> CombinedReportResponse:
    return pos_service.get_combined_report(camera_id=camera_id)


@app.get("/api/v1/reports/daily-export")
def api_export_daily_report_csv(
    camera_id: str | None = Query(default=None),
) -> Response:
    """Export an Excel-ready (UTF-8 BOM) End-of-Day combined CV + POS CSV report."""
    report = pos_service.get_combined_report(camera_id=camera_id)
    cam_data = database.get_camera_run(report.camera_id) or {}

    buf = io.StringIO()
    writer = csv.writer(buf, delimiter=";")

    writer.writerow(["RETAIL VISION AI V2 (Apache-2.0) — GUN SONU ANALITIK RAPORU"])
    writer.writerow(["Kamera ID", report.camera_id, "Kamera Adi", cam_data.get("name", report.camera_id)])
    writer.writerow(["Tarih", date.today().isoformat(), "POS Kaynagi", report.pos_source.upper()])
    writer.writerow([])

    writer.writerow(["=== 1. GENEL KPI & KAPI GIRIS/CIKIS OZETI ==="])
    writer.writerow(["Metrik", "Deger"])
    for key, val in report.kpis.items():
        writer.writerow([key, val])
    writer.writerow([])

    writer.writerow(["=== 2. BOLGE BAZLI YOGUNLUK & BEKLEME SURESI ==="])
    writer.writerow(["Bolge ID", "Bolge Adi", "Tip", "Kategori", "Tekil Musteri", "Maks Anlik", "Ort. Kalma (sn)"])
    for z in cam_data.get("zones", []):
        writer.writerow([
            z.get("id"),
            z.get("name"),
            z.get("zone_type", "market"),
            z.get("category"),
            z.get("unique_visitors"),
            z.get("peak_occupancy"),
            z.get("avg_dwell_sec"),
        ])
    writer.writerow([])

    writer.writerow(["=== 3. SAATLIK YOGUNLUK, SIPARIS, CIRO & VARDIYA ONERISI ==="])
    writer.writerow(["Saat", "Ziyaretci", "POS Siparis", "Urun Adedi", "Ort. Dwell (sn)", "Ciro (TRY)", "Onerilen Personel"])
    staff_by_hr = {
        h.get("hour"): h.get("recommended_staff", 1)
        for h in cam_data.get("hourly_projection", [])
    }
    for h in report.hourly_fusion:
        writer.writerow([
            h.get("hour"),
            h.get("visitors"),
            h.get("orders"),
            h.get("units"),
            h.get("avg_dwell_sec"),
            h.get("revenue_try"),
            staff_by_hr.get(h.get("hour"), 1),
        ])
    writer.writerow([])

    if report.cafe_analytics:
        ca = report.cafe_analytics
        writer.writerow(["=== 4. MASA DOLULUK, TEMIZLIK, SERVIS, DEVIR & REVPASH ==="])
        writer.writerow([
            "Onayli Musteri", ca.get("customer_count", 0),
            "Dislanan (Bar/Personel)", ca.get("excluded_count", 0),
            "Masa Doluluk (%)", ca.get("table_occupancy_pct", 0.0),
            "Toplam Devir", ca.get("total_turnovers", 0),
            "Temizlenmeli", ca.get("tables_needs_cleaning", 0),
            "Servis Bekleyen", ca.get("tables_needs_service", 0),
            "Gercek POS RevPASH (TRY)", ca.get("revpash_try") if report.pos_source == "csv" else "POS CSV gerekli",
        ])
        if ca.get("tables"):
            writer.writerow([
                "Masa", "Durum", "Tekil Musteri", "Ort. Oturma (sn)",
                "Devir", "Doluluk (%)", "Servis Bekliyor",
            ])
            for t in ca.get("tables", []):
                writer.writerow([
                    t.get("name"),
                    t.get("status"),
                    t.get("customer_count"),
                    t.get("avg_dwell_sec"),
                    t.get("turnover_count", 0),
                    t.get("occupancy_pct", 0.0),
                    "EVET" if t.get("needs_service") else "Hayir",
                ])

        qa = ca.get("queue_analytics") or {}
        if qa.get("zones"):
            writer.writerow([])
            writer.writerow(["=== 5. KUYRUK BEKLEME, VAZGECME & GECIS/INCELEME ==="])
            writer.writerow([
                "Bolge", "Toplam", "Inceleyen (Engaged)", "Gecen (Transit)",
                "Ilgi (%)", "Ort. Bekleme (sn)", "Vazgecen", "Vazgecme (%)",
            ])
            for qz in qa.get("zones", []):
                writer.writerow([
                    qz.get("name"),
                    qz.get("total_visitors"),
                    qz.get("engaged_visitors"),
                    qz.get("transit_visitors"),
                    qz.get("engagement_rate_pct"),
                    qz.get("avg_wait_sec"),
                    qz.get("abandoned_count"),
                    qz.get("abandonment_rate_pct"),
                ])
        writer.writerow([])

    writer.writerow(["=== 6. IS ZEKASI ONERILERI ==="])
    for ins in report.insights:
        writer.writerow([ins])

    csv_bytes = ("\ufeff" + buf.getvalue()).encode("utf-8")
    filename = f"gun_sonu_raporu_{report.camera_id}_{date.today().isoformat()}.csv"
    return Response(
        content=csv_bytes,
        media_type="text/csv; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


@app.get("/api/v1/live/raw-videos")
def api_list_raw_videos() -> dict[str, Any]:
    files = sorted(
        p.name for p in RAW_DIR.glob("*") if p.is_file() and p.suffix.lower() in ALLOWED_VIDEO_EXTS
    )
    return {"videos": files}


@app.get("/api/v1/live/status")
def api_live_status() -> dict[str, Any]:
    return live_manager.get_status()


@app.post("/api/v1/live/start")
def api_live_start(payload: LiveStartRequest) -> dict[str, Any]:
    return live_manager.start(
        source=payload.source,
        camera_id=payload.camera_id,
        camera_name=payload.camera_name,
        mode=payload.mode,
        sample_fps=payload.sample_fps,
        speed=payload.speed,
    )


@app.post("/api/v1/live/stop")
def api_live_stop() -> dict[str, Any]:
    return live_manager.stop()


@app.post("/api/v1/live/push-frame")
async def api_live_push_frame(request: Request) -> dict[str, Any]:
    raw = await request.body()
    if not raw or len(raw) > 8 * 1024 * 1024:
        raise HTTPException(status_code=422, detail="Gecersiz veya cok buyuk kare verisi.")
    ok = live_manager.push_frame_bytes(raw)
    if not ok:
        raise HTTPException(status_code=422, detail="JPEG kare cozumlenemedi.")
    return {"ok": True}


@app.post("/api/v1/live/auto-calibrate")
async def api_live_auto_calibrate(
    payload: Annotated[dict[str, Any] | None, Body()] = None,
) -> dict[str, Any]:
    req_mode = payload.get("mode") if isinstance(payload, dict) else None
    if req_mode is not None and req_mode not in ("cafe", "market"):
        raise HTTPException(status_code=422, detail="mode yalnizca 'cafe' veya 'market' olabilir.")
    persist = bool(payload.get("persist", True)) if isinstance(payload, dict) else True
    try:
        return await run_in_threadpool(
            live_manager.auto_calibrate_live, mode=req_mode, persist=persist
        )
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/v1/live/stream/{camera_id}")
def api_live_mjpeg_stream(camera_id: str) -> StreamingResponse:
    ensure_valid_camera_id(camera_id)
    return StreamingResponse(
        live_manager.mjpeg_generator(camera_id),
        media_type="multipart/x-mixed-replace; boundary=frame",
    )
