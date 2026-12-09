"""Zone & door line management, atomic config persistence, SQLite sync, and snapshot extraction."""

from __future__ import annotations

import json
import os
import tempfile
import threading
from pathlib import Path
from typing import Any

import cv2
from fastapi import HTTPException

from backend import database
from backend.schemas import (
    AnalyticsSettings,
    CameraSettingsResponse,
    CameraZonesResponse,
    DoorLineConfig,
    UpdateZonesRequest,
    ZoneConfig,
    ensure_valid_camera_id,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ZONES_CONFIG_PATH = PROJECT_ROOT / "configs" / "zones_config.json"
ZONES_DEFAULT_PATH = PROJECT_ROOT / "configs" / "zones_default.json"
RAW_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

FALLBACK_DEFAULT_ZONES: list[dict[str, Any]] = [
    {
        "id": "zone_left",
        "name": "Sol Reyon / Vitrin Alani",
        "category": "Reyon A",
        "zone_type": "market",
        "color_hex": "#10b981",
        "capacity_alert": 4,
        "polygon": [[0.03, 0.18], [0.48, 0.18], [0.48, 0.90], [0.03, 0.90]],
    },
    {
        "id": "zone_right",
        "name": "Sag Reyon / Kasa Kuyrugu",
        "category": "Reyon B & Kasa",
        "zone_type": "market",
        "color_hex": "#3b82f6",
        "capacity_alert": 4,
        "polygon": [[0.52, 0.18], [0.97, 0.18], [0.97, 0.90], [0.52, 0.90]],
    },
]

FALLBACK_CAFE_ZONES: list[dict[str, Any]] = [
    {
        "id": "table_1",
        "name": "Masa 1 (Sol Salon)",
        "category": "Sicak Icecek & Tatli",
        "zone_type": "table",
        "color_hex": "#10b981",
        "capacity_alert": 6,
        "polygon": [[0.03, 0.15], [0.48, 0.15], [0.48, 0.92], [0.03, 0.92]],
    },
    {
        "id": "table_2",
        "name": "Masa 2 (Sag Salon)",
        "category": "Soguk Icecek",
        "zone_type": "table",
        "color_hex": "#06b6d4",
        "capacity_alert": 6,
        "polygon": [[0.52, 0.15], [0.97, 0.15], [0.97, 0.92], [0.52, 0.92]],
    },
]


def _default_zones_for_mode(mode: str | None) -> list[dict[str, Any]]:
    return FALLBACK_CAFE_ZONES if mode == "cafe" else FALLBACK_DEFAULT_ZONES


_ZONES_FILE_LOCK = threading.Lock()
_SNAPSHOT_LOCKS_GUARD = threading.Lock()
_SNAPSHOT_LOCKS: dict[tuple[str, str], threading.RLock] = {}


def _get_snapshot_lock(processed_dir: Path, camera_id: str) -> threading.RLock:
    key = (str(processed_dir.resolve()), camera_id)
    with _SNAPSHOT_LOCKS_GUARD:
        lock = _SNAPSHOT_LOCKS.get(key)
        if lock is None:
            lock = threading.RLock()
            _SNAPSHOT_LOCKS[key] = lock
        return lock


def get_snapshot_lock(
    camera_id: str,
    processed_dir: Path | None = None,
) -> threading.RLock:
    """Return the per-camera re-entrant snapshot lock for coordinating video swaps and snapshots."""
    ensure_valid_camera_id(camera_id)
    _, _, _, _, p_dir = _resolve_paths(processed_dir=processed_dir)
    return _get_snapshot_lock(p_dir, camera_id)


def _resolve_paths(
    zones_config_path: Path | None = None,
    zones_default_path: Path | None = None,
    db_path: Path | None = None,
    raw_dir: Path | None = None,
    processed_dir: Path | None = None,
) -> tuple[Path, Path, Path | None, Path, Path]:
    return (
        Path(zones_config_path) if zones_config_path is not None else Path(ZONES_CONFIG_PATH),
        Path(zones_default_path) if zones_default_path is not None else Path(ZONES_DEFAULT_PATH),
        Path(db_path) if db_path is not None else None,
        Path(raw_dir) if raw_dir is not None else Path(RAW_DIR),
        Path(processed_dir) if processed_dir is not None else Path(PROCESSED_DIR),
    )


def _read_config_dict(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {"cameras": {}}
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        return {"cameras": {}}
    if not isinstance(raw.get("cameras"), dict):
        raw["cameras"] = {}
    return raw


def _atomic_write_bytes(target: Path, payload: bytes) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        dir=str(target.parent), prefix=f".{target.stem}_", suffix=".tmp"
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(payload)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, target)
    finally:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass


def _atomic_write_json(target: Path, data: dict[str, Any]) -> None:
    encoded = json.dumps(data, ensure_ascii=False, indent=2).encode("utf-8")
    _atomic_write_bytes(target, encoded)


def _normalize_zones(raw_zones: list[dict[str, Any]]) -> list[ZoneConfig]:
    return [ZoneConfig.model_validate(z) for z in raw_zones]


def _normalize_door_line(raw_line: Any) -> DoorLineConfig | None:
    if not raw_line:
        return None
    return DoorLineConfig.model_validate(raw_line)


def _normalize_mode(mode: str | None) -> str:
    return mode if mode in ("market", "cafe") else "market"


def _build_entry_from_run(camera_id: str, run_data: dict[str, Any]) -> dict[str, Any]:
    return {
        "name": str(run_data.get("name") or camera_id),
        "mode": _normalize_mode(run_data.get("mode")),
        "video_file": str(run_data.get("source_video") or f"{camera_id}.mp4"),
        "max_frames": 240,
        "frame_stride": 2,
        "zones": [],
    }


def get_camera_zones(
    camera_id: str,
    zones_config_path: Path | None = None,
    db_path: Path | None = None,
) -> CameraZonesResponse:
    ensure_valid_camera_id(camera_id)
    cfg_path, _, resolved_db, _, _ = _resolve_paths(
        zones_config_path=zones_config_path, db_path=db_path
    )

    with _ZONES_FILE_LOCK:
        cfg = _read_config_dict(cfg_path)
        cam_entry = cfg["cameras"].get(camera_id)

    db_door_line = database.get_camera_door_line_from_db(camera_id, db_path=resolved_db)

    if isinstance(cam_entry, dict):
        cam_mode = _normalize_mode(cam_entry.get("mode"))
        zones = _normalize_zones(cam_entry.get("zones") or _default_zones_for_mode(cam_mode))
        raw_line = cam_entry.get("door_line", db_door_line)
        return CameraZonesResponse(
            camera_id=camera_id,
            name=str(cam_entry.get("name") or camera_id),
            mode=cam_mode,  # type: ignore[arg-type]
            zones=zones,
            door_line=_normalize_door_line(raw_line),
        )

    db_zones = database.get_camera_zones_from_db(camera_id, db_path=resolved_db)
    if db_zones:
        first = db_zones[0]
        return CameraZonesResponse(
            camera_id=camera_id,
            name=str(first.get("camera_name") or camera_id),
            mode=_normalize_mode(first.get("mode")),  # type: ignore[arg-type]
            zones=_normalize_zones(db_zones),
            door_line=_normalize_door_line(db_door_line),
        )

    run_data = database.get_camera_run(camera_id, db_path=resolved_db)
    if run_data:
        run_mode = _normalize_mode(run_data.get("mode"))
        return CameraZonesResponse(
            camera_id=camera_id,
            name=str(run_data.get("name") or camera_id),
            mode=run_mode,  # type: ignore[arg-type]
            zones=_normalize_zones(_default_zones_for_mode(run_mode)),
            door_line=_normalize_door_line(db_door_line),
        )

    raise HTTPException(status_code=404, detail=f"Kamera bulunamadi: {camera_id}")


def update_camera_zones(
    camera_id: str,
    payload: UpdateZonesRequest,
    zones_config_path: Path | None = None,
    db_path: Path | None = None,
) -> CameraZonesResponse:
    ensure_valid_camera_id(camera_id)
    cfg_path, _, resolved_db, _, _ = _resolve_paths(
        zones_config_path=zones_config_path, db_path=db_path
    )

    with _ZONES_FILE_LOCK:
        cfg = _read_config_dict(cfg_path)
        cam_entry = cfg["cameras"].get(camera_id)
        if not isinstance(cam_entry, dict):
            run_data = database.get_camera_run(camera_id, db_path=resolved_db)
            if not run_data:
                raise HTTPException(status_code=404, detail=f"Kamera bulunamadi: {camera_id}")
            cam_entry = _build_entry_from_run(camera_id, run_data)
        else:
            cam_entry = dict(cam_entry)

        cam_entry["mode"] = (
            payload.mode if payload.mode is not None else _normalize_mode(cam_entry.get("mode"))
        )
        dumped_zones = [z.model_dump() for z in payload.zones]
        cam_entry["zones"] = dumped_zones

        if "door_line" in payload.model_fields_set:
            dumped_line = payload.door_line.model_dump() if payload.door_line else None
            cam_entry["door_line"] = dumped_line
        else:
            dumped_line = cam_entry.get("door_line")

        cfg["cameras"][camera_id] = cam_entry
        _atomic_write_json(cfg_path, cfg)

        database.replace_camera_zones(
            camera_id=camera_id,
            zones=dumped_zones,
            camera_name=str(cam_entry.get("name") or camera_id),
            mode=str(cam_entry["mode"]),
            db_path=resolved_db,
        )
        if "door_line" in payload.model_fields_set:
            database.save_camera_door_line(
                camera_id=camera_id, door_line=dumped_line, db_path=resolved_db
            )

    return CameraZonesResponse(
        camera_id=camera_id,
        name=str(cam_entry.get("name") or camera_id),
        mode=cam_entry["mode"],  # type: ignore[arg-type]
        zones=payload.zones,
        door_line=_normalize_door_line(dumped_line),
    )


def reset_camera_zones(
    camera_id: str,
    zones_config_path: Path | None = None,
    zones_default_path: Path | None = None,
    db_path: Path | None = None,
) -> CameraZonesResponse:
    ensure_valid_camera_id(camera_id)
    cfg_path, def_path, resolved_db, _, _ = _resolve_paths(
        zones_config_path=zones_config_path,
        zones_default_path=zones_default_path,
        db_path=db_path,
    )

    with _ZONES_FILE_LOCK:
        cfg = _read_config_dict(cfg_path)
        defaults = _read_config_dict(def_path)

        default_entry = defaults["cameras"].get(camera_id)
        existing_entry = cfg["cameras"].get(camera_id)
        run_data = None
        if not isinstance(default_entry, dict) and not isinstance(existing_entry, dict):
            run_data = database.get_camera_run(camera_id, db_path=resolved_db)
            if not run_data:
                raise HTTPException(status_code=404, detail=f"Kamera bulunamadi: {camera_id}")

        raw_line: Any = None
        if isinstance(default_entry, dict):
            restored = dict(existing_entry) if isinstance(existing_entry, dict) else {}
            restored["name"] = str(default_entry.get("name") or restored.get("name") or camera_id)
            restored["mode"] = _normalize_mode(default_entry.get("mode"))
            restored["video_file"] = str(
                default_entry.get("video_file") or restored.get("video_file") or f"{camera_id}.mp4"
            )
            restored["max_frames"] = int(default_entry.get("max_frames") or restored.get("max_frames") or 320)
            restored["frame_stride"] = int(default_entry.get("frame_stride") or restored.get("frame_stride") or 2)
            raw_zones = default_entry.get("zones") or _default_zones_for_mode(restored["mode"])
            raw_line = default_entry.get("door_line")
        elif isinstance(existing_entry, dict):
            restored = dict(existing_entry)
            restored["mode"] = _normalize_mode(restored.get("mode"))
            raw_zones = _default_zones_for_mode(restored["mode"])
        else:
            assert run_data is not None
            restored = {
                "name": str(run_data.get("name") or camera_id),
                "mode": _normalize_mode(run_data.get("mode")),
                "video_file": str(run_data.get("source_video") or f"{camera_id}.mp4"),
                "max_frames": 240,
                "frame_stride": 2,
            }
            raw_zones = _default_zones_for_mode(restored["mode"])

        validated_zones = _normalize_zones(raw_zones)
        validated_line = _normalize_door_line(raw_line)
        dumped_zones = [z.model_dump() for z in validated_zones]
        dumped_line = validated_line.model_dump() if validated_line else None

        restored["zones"] = dumped_zones
        restored["door_line"] = dumped_line
        cfg["cameras"][camera_id] = restored
        _atomic_write_json(cfg_path, cfg)

        database.replace_camera_zones(
            camera_id=camera_id,
            zones=dumped_zones,
            camera_name=str(restored.get("name") or camera_id),
            mode=str(restored["mode"]),
            db_path=resolved_db,
        )
        database.save_camera_door_line(
            camera_id=camera_id, door_line=dumped_line, db_path=resolved_db
        )

    return CameraZonesResponse(
        camera_id=camera_id,
        name=str(restored.get("name") or camera_id),
        mode=restored["mode"],  # type: ignore[arg-type]
        zones=validated_zones,
        door_line=validated_line,
    )


def get_camera_settings(
    camera_id: str,
    zones_config_path: Path | None = None,
    db_path: Path | None = None,
) -> CameraSettingsResponse:
    ensure_valid_camera_id(camera_id)
    cfg_path, _, resolved_db, _, _ = _resolve_paths(
        zones_config_path=zones_config_path, db_path=db_path
    )

    with _ZONES_FILE_LOCK:
        cam_entry = _read_config_dict(cfg_path)["cameras"].get(camera_id)

    raw_cfg_settings = cam_entry.get("settings") if isinstance(cam_entry, dict) else None
    if isinstance(raw_cfg_settings, dict):
        return CameraSettingsResponse(
            camera_id=camera_id, settings=AnalyticsSettings.model_validate(raw_cfg_settings)
        )

    db_settings = database.get_camera_settings_from_db(camera_id, db_path=resolved_db)
    if isinstance(db_settings, dict):
        return CameraSettingsResponse(
            camera_id=camera_id, settings=AnalyticsSettings.model_validate(db_settings)
        )

    camera_exists = isinstance(cam_entry, dict) or bool(
        database.get_camera_run(camera_id, db_path=resolved_db)
    )
    if camera_exists:
        return CameraSettingsResponse(camera_id=camera_id, settings=AnalyticsSettings())

    raise HTTPException(status_code=404, detail=f"Kamera bulunamadi: {camera_id}")


def update_camera_settings(
    camera_id: str,
    payload: AnalyticsSettings,
    zones_config_path: Path | None = None,
    db_path: Path | None = None,
) -> CameraSettingsResponse:
    ensure_valid_camera_id(camera_id)
    cfg_path, _, resolved_db, _, _ = _resolve_paths(
        zones_config_path=zones_config_path, db_path=db_path
    )
    dumped = payload.model_dump()

    with _ZONES_FILE_LOCK:
        cfg = _read_config_dict(cfg_path)
        cam_entry = cfg["cameras"].get(camera_id)
        if isinstance(cam_entry, dict):
            cam_entry = dict(cam_entry)
        else:
            run_data = database.get_camera_run(camera_id, db_path=resolved_db)
            if not run_data:
                raise HTTPException(status_code=404, detail=f"Kamera bulunamadi: {camera_id}")
            cam_entry = _build_entry_from_run(camera_id, run_data)

        cam_entry["settings"] = dumped
        cfg["cameras"][camera_id] = cam_entry
        _atomic_write_json(cfg_path, cfg)
        database.save_camera_settings(camera_id=camera_id, settings=dumped, db_path=resolved_db)

    return CameraSettingsResponse(camera_id=camera_id, settings=payload)


def get_camera_settings_dict(
    camera_id: str,
    zones_config_path: Path | None = None,
    db_path: Path | None = None,
) -> dict[str, Any]:
    """Return validated analytics settings dict, falling back to defaults for unregistered cameras."""
    try:
        return get_camera_settings(
            camera_id,
            zones_config_path=zones_config_path,
            db_path=db_path,
        ).settings.model_dump()
    except HTTPException as exc:
        if exc.status_code == 404:
            return AnalyticsSettings().model_dump()
        raise


def update_camera_video_file_if_configured(
    camera_id: str,
    video_filename: str,
    zones_config_path: Path | None = None,
) -> None:
    """Keep zones_config.json video_file in sync when an existing configured camera is overwritten."""
    ensure_valid_camera_id(camera_id)
    cfg_path, _, _, _, _ = _resolve_paths(zones_config_path=zones_config_path)
    safe_name = Path(video_filename).name
    with _ZONES_FILE_LOCK:
        cfg = _read_config_dict(cfg_path)
        cam_entry = cfg["cameras"].get(camera_id)
        if not isinstance(cam_entry, dict) or cam_entry.get("video_file") == safe_name:
            return
        updated_entry = dict(cam_entry)
        updated_entry["video_file"] = safe_name
        cfg["cameras"][camera_id] = updated_entry
        _atomic_write_json(cfg_path, cfg)


def resolve_camera_video_and_params(
    camera_id: str,
    zones_config_path: Path | None = None,
    db_path: Path | None = None,
    raw_dir: Path | None = None,
    processed_dir: Path | None = None,
    allow_annotated_fallback: bool = False,
) -> tuple[Path, str, str, int, int, list[dict[str, Any]], dict[str, Any] | None]:
    """Resolve camera video path, metadata, normalized zone list, and optional door line."""
    ensure_valid_camera_id(camera_id)
    cfg_path, _, resolved_db, r_dir, p_dir = _resolve_paths(
        zones_config_path=zones_config_path,
        db_path=db_path,
        raw_dir=raw_dir,
        processed_dir=processed_dir,
    )

    with _ZONES_FILE_LOCK:
        cfg = _read_config_dict(cfg_path)
        cam_entry = cfg["cameras"].get(camera_id)

    run_data = database.get_camera_run(camera_id, db_path=resolved_db)
    if not isinstance(cam_entry, dict) and not run_data:
        raise HTTPException(status_code=404, detail=f"Kamera bulunamadi: {camera_id}")

    cam_name = str((cam_entry or {}).get("name") or (run_data or {}).get("name") or camera_id)
    cam_mode = _normalize_mode((cam_entry or {}).get("mode") or (run_data or {}).get("mode"))
    max_frames = int((cam_entry or {}).get("max_frames") or 320)
    frame_stride = int((cam_entry or {}).get("frame_stride") or 2)

    zones_resp = get_camera_zones(camera_id, zones_config_path=cfg_path, db_path=resolved_db)
    zones_dicts = [z.model_dump() for z in zones_resp.zones]
    door_line_dict = zones_resp.door_line.model_dump() if zones_resp.door_line else None

    candidate_names: list[str] = []
    if isinstance(run_data, dict) and run_data.get("source_video"):
        candidate_names.append(str(run_data["source_video"]))
    if isinstance(cam_entry, dict) and cam_entry.get("video_file"):
        candidate_names.append(str(cam_entry["video_file"]))
    for ext in (".mp4", ".avi", ".mov", ".webm", ".mkv"):
        candidate_names.append(f"{camera_id}{ext}")

    video_path: Path | None = None
    for name in candidate_names:
        cand = r_dir / Path(name).name
        if cand.exists() and cand.is_file():
            video_path = cand
            break

    if video_path is None and allow_annotated_fallback:
        ann = p_dir / f"annotated_{camera_id}.mp4"
        if ann.exists() and ann.is_file():
            video_path = ann

    if video_path is None:
        raise HTTPException(status_code=404, detail=f"Kamera video dosyasi bulunamadi: {camera_id}")

    return video_path, cam_name, cam_mode, max_frames, frame_stride, zones_dicts, door_line_dict


def invalidate_snapshot_cache(
    camera_id: str,
    processed_dir: Path | None = None,
) -> None:
    """Remove cached snapshot under the per-camera snapshot lock."""
    ensure_valid_camera_id(camera_id)
    _, _, _, _, p_dir = _resolve_paths(processed_dir=processed_dir)
    with _get_snapshot_lock(p_dir, camera_id):
        stale_snap = p_dir / f"snapshot_{camera_id}.jpg"
        if stale_snap.exists():
            try:
                stale_snap.unlink()
            except OSError:
                pass


def _get_or_extract_snapshot_locked(
    camera_id: str,
    refresh: bool = False,
    zones_config_path: Path | None = None,
    db_path: Path | None = None,
    raw_dir: Path | None = None,
    processed_dir: Path | None = None,
) -> tuple[Path, bytes]:
    ensure_valid_camera_id(camera_id)
    cfg_path, _, resolved_db, r_dir, p_dir = _resolve_paths(
        zones_config_path=zones_config_path,
        db_path=db_path,
        raw_dir=raw_dir,
        processed_dir=processed_dir,
    )

    with _get_snapshot_lock(p_dir, camera_id):
        if p_dir.resolve() == Path(PROCESSED_DIR).resolve():
            from backend.live_manager import live_manager

            in_mem_jpeg = live_manager.get_latest_jpeg(camera_id)
            if in_mem_jpeg:
                return p_dir / f"live_frame_{camera_id}.jpg", in_mem_jpeg

        live_frame_path = p_dir / f"live_frame_{camera_id}.jpg"
        if live_frame_path.exists() and live_frame_path.stat().st_size > 0:
            return live_frame_path, live_frame_path.read_bytes()

        video_path, *_ = resolve_camera_video_and_params(
            camera_id=camera_id,
            zones_config_path=cfg_path,
            db_path=resolved_db,
            raw_dir=r_dir,
            processed_dir=p_dir,
            allow_annotated_fallback=True,
        )

        snapshot_path = p_dir / f"snapshot_{camera_id}.jpg"
        if (
            not refresh
            and snapshot_path.exists()
            and snapshot_path.stat().st_size > 0
            and snapshot_path.stat().st_mtime >= video_path.stat().st_mtime
        ):
            return snapshot_path, snapshot_path.read_bytes()

        cap = cv2.VideoCapture(str(video_path))
        try:
            if not cap.isOpened():
                raise HTTPException(status_code=404, detail=f"Snapshot icin video acilamadi: {camera_id}")
            ok, frame = cap.read()
            if not ok or frame is None:
                raise HTTPException(status_code=404, detail=f"Videodan kare okunamadi: {camera_id}")
        finally:
            cap.release()

        h, w = frame.shape[:2]
        if w > 960 and h > 0:
            scale = 960.0 / float(w)
            frame = cv2.resize(frame, (960, max(2, round(h * scale))), interpolation=cv2.INTER_AREA)

        ok_enc, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 88])
        if not ok_enc:
            raise HTTPException(status_code=500, detail="Snapshot JPEG kodlamasi basarisiz.")

        jpg_bytes = buf.tobytes()
        _atomic_write_bytes(snapshot_path, jpg_bytes)
        return snapshot_path, jpg_bytes


def get_or_extract_snapshot_bytes(
    camera_id: str,
    refresh: bool = False,
    zones_config_path: Path | None = None,
    db_path: Path | None = None,
    raw_dir: Path | None = None,
    processed_dir: Path | None = None,
) -> bytes:
    """Return cached or freshly extracted JPEG snapshot bytes under per-camera lock."""
    _, jpg_bytes = _get_or_extract_snapshot_locked(
        camera_id=camera_id,
        refresh=refresh,
        zones_config_path=zones_config_path,
        db_path=db_path,
        raw_dir=raw_dir,
        processed_dir=processed_dir,
    )
    return jpg_bytes
