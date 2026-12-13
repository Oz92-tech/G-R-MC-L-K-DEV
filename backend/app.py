"""Retail Vision AI v3 — Single-Port FastAPI Server (v1 Python CV Engine + v2 Catalox Preact UI)."""

from __future__ import annotations

import asyncio
import json
import os
import re
import sys
import threading
import time
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from fastapi import (
    FastAPI,
    File,
    Form,
    HTTPException,
    Query,
    Request,
    UploadFile,
    WebSocket,
    WebSocketDisconnect,
)
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles

V3_ROOT = Path(__file__).resolve().parent.parent
if str(V3_ROOT) not in sys.path:
    sys.path.insert(0, str(V3_ROOT))

from cv_engine.detector import RFDetrDetector
from cv_engine.human_filter import get_default_rfdetr_variant
from cv_engine.pipeline_core import (
    DEFAULT_CAFE_ZONES,
    DEFAULT_ZONES,
    FramePipelineSession,
    PipelineConfig,
)

from backend import db
from backend.pipeline import (
    _adapt_payload_to_snapshot,
    _extract_timeline_point,
    _v2_regions_to_v1_zones,
    detect_heads_on_jpeg,
    run_single_image_analysis_v3,
    run_video_analysis_v3,
    seed_demo_scenario,
)
from backend.pos import export_eod_csv, parse_pos_csv, summarize_pos
from backend.sensors import SensorHub

DATA_DIR = V3_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
DB_PATH = PROCESSED_DIR / "retail_vision_v3.db"
WEB_DIST = V3_ROOT / "web" / "dist"

RAW_DIR.mkdir(parents=True, exist_ok=True)
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
db.init_db(DB_PATH)

app = FastAPI(title="Retail Vision AI v3 (Python CV + Catalox UI)", version="3.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

sensor_hub = SensorHub()
_detector_lock = threading.Lock()
_shared_detector: RFDetrDetector | None = None

# Async job tracker
_jobs_lock = threading.Lock()
_jobs: dict[str, dict[str, Any]] = {}
_job_cancels: dict[str, threading.Event] = {}

# WebSocket clients
_ws_clients: set[WebSocket] = set()
_main_loop: asyncio.AbstractEventLoop | None = None

# Live stream state
_live_lock = threading.Lock()
_live_stop = threading.Event()
_live_session: FramePipelineSession | None = None
_live_pushed_frame: np.ndarray | None = None
_live_latest_jpeg: dict[str, bytes] = {}
_live_status: dict[str, Any] = {
    "running": False,
    "camera_id": None,
    "profile": "cafe",
    "inference_ms": 0.0,
    "current_occupancy": 0,
}


def _get_detector() -> RFDetrDetector:
    global _shared_detector
    with _detector_lock:
        if _shared_detector is None:
            _shared_detector = RFDetrDetector(variant="nano")
        return _shared_detector


def _broadcast_ws(event: str, payload: Any) -> None:
    if _main_loop is None or not _ws_clients:
        return
    msg = json.dumps({"event": event, "payload": payload}, ensure_ascii=False)

    async def _send_all() -> None:
        dead = []
        for ws in list(_ws_clients):
            try:
                await ws.send_text(msg)
            except Exception:
                dead.append(ws)
        for ws in dead:
            _ws_clients.discard(ws)

    try:
        asyncio.run_coroutine_threadsafe(_send_all(), _main_loop)
    except Exception:
        pass


def _process_ram_mb() -> float:
    try:
        import psutil

        return round(psutil.Process(os.getpid()).memory_info().rss / (1024 * 1024), 1)
    except Exception:
        return 0.0


@app.on_event("startup")
async def _on_startup() -> None:
    global _main_loop
    _main_loop = asyncio.get_running_loop()
    if not db.list_cameras(DB_PATH):
        seed_demo_scenario(DB_PATH, PROCESSED_DIR, "cafe")


# ─── Health ───────────────────────────────────────────────────────────────────


@app.get("/api/v1/health")
def get_health() -> dict[str, Any]:
    sh = sensor_hub.snapshot()
    return {
        "status": "ok",
        "engine": "Retail Vision AI v3 (Python RF-DETR + ByteTrack)",
        "process_ram_mb": _process_ram_mb(),
        "onnx_loaded": True,
        "model_label": "RF-DETR Nano + ByteTrack (v1 Python CV Engine)",
        "cameras_ready": len(db.list_cameras(DB_PATH)),
        "pos_records": db.count_pos_transactions(DB_PATH),
        "sensor_packets": sh["packets_received"],
        "power_watts": sh["env_power"]["power_watts"],
        "fps_per_watt": sh["env_power"]["fps_per_watt"],
    }


# ─── Cameras & Layouts ────────────────────────────────────────────────────────


@app.get("/api/v1/cameras")
def get_cameras() -> dict[str, Any]:
    return {"cameras": db.list_cameras(DB_PATH)}


@app.get("/api/v1/cameras/{camera_id}")
def get_camera(camera_id: str, demo_mode: bool = Query(False)) -> dict[str, Any]:
    snap = db.get_snapshot(DB_PATH, camera_id)
    if not snap:
        raise HTTPException(status_code=404, detail="Kamera bulunamadi.")
    return snap


@app.delete("/api/v1/cameras/{camera_id}")
def delete_camera(camera_id: str) -> dict[str, Any]:
    db.delete_camera(DB_PATH, camera_id)
    for f in RAW_DIR.glob(f"{camera_id}.*"):
        f.unlink(missing_ok=True)
    for name in (
        f"annotated_{camera_id}.mp4",
        f"snapshot_{camera_id}.jpg",
        f"heatmap_{camera_id}.png",
    ):
        (PROCESSED_DIR / name).unlink(missing_ok=True)
    _live_latest_jpeg.pop(camera_id, None)
    return {"deleted": True, "camera_id": camera_id}


@app.post("/api/v1/cameras/demo-seed")
async def post_demo_seed(request: Request) -> dict[str, Any]:
    body = await request.json()
    profile = "market" if str(body.get("profile", "cafe")).lower() == "market" else "cafe"
    return seed_demo_scenario(DB_PATH, PROCESSED_DIR, profile)


@app.get("/api/v1/cameras/{camera_id}/layout")
def get_layout(camera_id: str) -> dict[str, Any]:
    layout = db.get_layout(DB_PATH, camera_id)
    if layout:
        return layout
    snap = db.get_snapshot(DB_PATH, camera_id)
    return {
        "camera_id": camera_id,
        "camera_name": (snap or {}).get("camera_name", camera_id),
        "profile": (snap or {}).get("profile", "cafe"),
        "regions": (snap or {}).get("regions", []),
        "door_line": None,
        "settings": db.default_settings(),
    }


@app.put("/api/v1/cameras/{camera_id}/layout")
async def put_layout(camera_id: str, request: Request) -> dict[str, Any]:
    body = await request.json()
    existing = db.get_layout(DB_PATH, camera_id) or {}
    snap = db.get_snapshot(DB_PATH, camera_id) or {}
    door_line = body.get("door_line")
    regions = body.get("regions", [])
    profile = body.get("profile", existing.get("profile", "cafe"))
    layout = {
        "camera_id": camera_id,
        "camera_name": existing.get("camera_name") or snap.get("camera_name") or camera_id,
        "profile": profile,
        "regions": regions,
        "door_line": door_line,
        "settings": existing.get("settings") or db.default_settings(),
    }
    db.save_layout(DB_PATH, layout)

    # Hot-reload active live stream immediately when layout or door_line changes
    with _live_lock:
        live_sess = _live_session
        live_cam_id = _live_status.get("camera_id")
    if live_sess is not None and live_cam_id == camera_id:
        live_sess.reload_zones(
            _v2_regions_to_v1_zones(regions),
            door_line=door_line,
            mode=profile,
        )

    # Keep stored snapshot metadata synchronized with newly saved door_line state
    if snap:
        dc = dict(snap.get("door_counter") or {})
        dc["enabled"] = bool(door_line and door_line.get("enabled", True))
        if door_line and door_line.get("name"):
            dc["name"] = str(door_line["name"])
        snap["door_counter"] = dc
        db.save_snapshot(DB_PATH, snap)

    return layout


@app.get("/api/v1/cameras/{camera_id}/settings")
def get_settings(camera_id: str) -> dict[str, Any]:
    layout = db.get_layout(DB_PATH, camera_id)
    return (layout or {}).get("settings") or db.default_settings()


@app.put("/api/v1/cameras/{camera_id}/settings")
async def put_settings(camera_id: str, request: Request) -> dict[str, Any]:
    body = await request.json()
    existing = db.get_layout(DB_PATH, camera_id) or {}
    snap = db.get_snapshot(DB_PATH, camera_id) or {}
    merged = {**db.default_settings(), **body}
    db.save_layout(
        DB_PATH,
        {
            "camera_id": camera_id,
            "camera_name": existing.get("camera_name") or snap.get("camera_name") or camera_id,
            "profile": existing.get("profile") or snap.get("profile") or "cafe",
            "regions": existing.get("regions") or [],
            "door_line": existing.get("door_line"),
            "settings": merged,
        },
    )
    with _live_lock:
        live_sess = _live_session
        live_cam_id = _live_status.get("camera_id")
    if live_sess is not None and live_cam_id == camera_id:
        live_sess.reload_settings(merged)
    return merged


@app.post("/api/v1/cameras/{camera_id}/tables/{table_id}/clean")
def post_clean_table(camera_id: str, table_id: str) -> dict[str, Any]:
    snap = db.get_snapshot(DB_PATH, camera_id)
    if snap and snap.get("cafe"):
        for t in snap["cafe"].get("tables", []):
            if t["table_id"] == table_id:
                t["status"] = "empty"
                t["led_color"] = "green"
                t["current_session_sec"] = 0.0
                t["waiter_wait_sec"] = 0.0
        db.save_snapshot(DB_PATH, snap)
    return {"ok": True, "camera_id": camera_id, "table_id": table_id}


# ─── Video Upload, Async Jobs, Progress, Cancel, Reanalyze ────────────────────


def _find_raw_video(camera_id: str) -> Path | None:
    for ext in ("mp4", "avi", "mov", "webm", "mkv"):
        p = RAW_DIR / f"{camera_id}.{ext}"
        if p.exists():
            return p
    return None


def _start_analysis_job(
    *,
    video_path: Path,
    camera_id: str,
    camera_name: str,
    profile: str,
    delete_raw_on_cancel: bool,
) -> dict[str, Any]:
    job_id = f"job_{uuid.uuid4().hex[:10]}"
    cancel_ev = threading.Event()
    init_status = {
        "job_id": job_id,
        "camera_id": camera_id,
        "camera_name": camera_name,
        "status": "running",
        "current_frame": 0,
        "total_frames": 1,
        "progress_pct": 0.0,
        "elapsed_sec": 0.0,
        "estimated_total_sec": 0.0,
        "remaining_sec": 0.0,
        "error": None,
    }
    with _jobs_lock:
        _jobs[job_id] = dict(init_status)
        _job_cancels[job_id] = cancel_ev

    def _on_progress(done: int, total: int, elapsed: float) -> None:
        safe_total = max(1, total, done)
        pct = min(99.5, (done / safe_total) * 100.0)
        avg_per = elapsed / max(1, done)
        est_total = avg_per * safe_total
        rem = max(0.0, est_total - elapsed)
        with _jobs_lock:
            st = _jobs[job_id]
            st.update(
                {
                    "current_frame": done,
                    "total_frames": safe_total,
                    "progress_pct": round(pct, 1),
                    "elapsed_sec": round(elapsed, 1),
                    "estimated_total_sec": round(est_total, 1),
                    "remaining_sec": round(rem, 1),
                }
            )
            payload = dict(st)
        _broadcast_ws("job_progress", payload)

    def _worker() -> None:
        t_start = time.perf_counter()
        try:
            snap = run_video_analysis_v3(
                db_path=DB_PATH,
                processed_dir=PROCESSED_DIR,
                video_path=video_path,
                camera_id=camera_id,
                camera_name=camera_name,
                profile=profile,
                sensor_hub=sensor_hub,
                progress_cb=_on_progress,
                cancel_event=cancel_ev,
                delete_raw_on_cancel=delete_raw_on_cancel,
            )
            elapsed = round(time.perf_counter() - t_start, 1)
            with _jobs_lock:
                st = _jobs[job_id]
                st.update(
                    {
                        "status": "completed",
                        "current_frame": snap["processed_frames"],
                        "total_frames": snap["processed_frames"],
                        "progress_pct": 100.0,
                        "elapsed_sec": elapsed,
                        "estimated_total_sec": elapsed,
                        "remaining_sec": 0.0,
                    }
                )
                payload = dict(st)
            _broadcast_ws("camera_updated", snap)
            _broadcast_ws("job_progress", payload)
        except InterruptedError:
            with _jobs_lock:
                st = _jobs[job_id]
                st.update({"status": "cancelled", "remaining_sec": 0.0})
                payload = dict(st)
            _broadcast_ws("job_progress", payload)
        except Exception as exc:
            with _jobs_lock:
                st = _jobs[job_id]
                st.update({"status": "failed", "remaining_sec": 0.0, "error": str(exc)})
                payload = dict(st)
            _broadcast_ws("job_progress", payload)

    threading.Thread(target=_worker, daemon=True).start()
    return init_status


async def _stream_upload_to_raw(file: UploadFile, camera_id: str) -> Path:
    orig = file.filename or "upload.mp4"
    ext = Path(orig).suffix.lstrip(".").lower() or "mp4"
    tmp_path = RAW_DIR / f".tmp_{uuid.uuid4().hex}.part"
    dest_path = RAW_DIR / f"{camera_id}.{ext}"
    total = 0
    try:
        with tmp_path.open("wb") as out:
            while True:
                chunk = await file.read(1024 * 1024)  # 1 MB streaming chunks (zero RAM spike!)
                if not chunk:
                    break
                out.write(chunk)
                total += len(chunk)
    except Exception as exc:
        tmp_path.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail=f"Dosya aktarim hatasi: {exc}") from exc
    if total == 0:
        tmp_path.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail="Video dosyasi bos.")
    tmp_path.replace(dest_path)
    return dest_path


@app.post("/api/v1/analyze/start")
async def post_analyze_start(
    file: UploadFile = File(...),
    camera_name: str = Form("Yuklenen Kamera"),
    profile: str = Form("cafe"),
    analysis_fps: float = Form(0.0),
) -> dict[str, Any]:
    prof = "market" if profile.strip().lower() == "market" else "cafe"
    stem = re.sub(r"[^a-z0-9]+", "_", Path(file.filename or "cam").stem.lower()).strip("_")[:20] or "cam"
    camera_id = f"cam_{stem}_{uuid.uuid4().hex[:6]}"
    dest_path = await _stream_upload_to_raw(file, camera_id)

    if analysis_fps > 0.0:
        init_settings = db.default_settings()
        init_settings["analysis_fps"] = max(0.5, min(12.0, float(analysis_fps)))
        db.save_layout(
            DB_PATH,
            {
                "camera_id": camera_id,
                "camera_name": camera_name.strip() or "Yuklenen Kamera",
                "profile": prof,
                "regions": [],
                "door_line": None,
                "settings": init_settings,
            },
        )

    return _start_analysis_job(
        video_path=dest_path,
        camera_id=camera_id,
        camera_name=camera_name.strip() or "Yuklenen Kamera",
        profile=prof,
        delete_raw_on_cancel=True,
    )


@app.post("/api/v1/analyze")
async def post_analyze_sync(
    file: UploadFile = File(...),
    camera_name: str = Form("Yuklenen Kamera"),
    profile: str = Form("cafe"),
    analysis_fps: float = Form(0.0),
) -> dict[str, Any]:
    prof = "market" if profile.strip().lower() == "market" else "cafe"
    stem = re.sub(r"[^a-z0-9]+", "_", Path(file.filename or "cam").stem.lower()).strip("_")[:20] or "cam"
    camera_id = f"cam_{stem}_{uuid.uuid4().hex[:6]}"
    dest_path = await _stream_upload_to_raw(file, camera_id)
    if analysis_fps > 0.0:
        init_settings = db.default_settings()
        init_settings["analysis_fps"] = max(0.5, min(12.0, float(analysis_fps)))
        db.save_layout(
            DB_PATH,
            {
                "camera_id": camera_id,
                "camera_name": camera_name.strip() or "Yuklenen Kamera",
                "profile": prof,
                "regions": [],
                "door_line": None,
                "settings": init_settings,
            },
        )
    return await asyncio.to_thread(
        run_video_analysis_v3,
        db_path=DB_PATH,
        processed_dir=PROCESSED_DIR,
        video_path=dest_path,
        camera_id=camera_id,
        camera_name=camera_name.strip() or "Yuklenen Kamera",
        profile=prof,
        sensor_hub=sensor_hub,
    )


@app.post("/api/v1/cameras/{camera_id}/reanalyze/start")
def post_reanalyze_start(camera_id: str) -> dict[str, Any]:
    raw_path = _find_raw_video(camera_id)
    if not raw_path:
        raise HTTPException(status_code=404, detail="Bu kamera icin ham video dosyasi bulunamadi.")
    layout = db.get_layout(DB_PATH, camera_id) or {}
    snap = db.get_snapshot(DB_PATH, camera_id) or {}
    return _start_analysis_job(
        video_path=raw_path,
        camera_id=camera_id,
        camera_name=layout.get("camera_name") or snap.get("camera_name") or camera_id,
        profile=layout.get("profile") or snap.get("profile") or "cafe",
        delete_raw_on_cancel=False,
    )


@app.post("/api/v1/cameras/{camera_id}/reanalyze")
async def post_reanalyze_sync(camera_id: str) -> dict[str, Any]:
    raw_path = _find_raw_video(camera_id)
    if not raw_path:
        raise HTTPException(status_code=404, detail="Bu kamera icin ham video dosyasi bulunamadi.")
    layout = db.get_layout(DB_PATH, camera_id) or {}
    snap = db.get_snapshot(DB_PATH, camera_id) or {}
    return await asyncio.to_thread(
        run_video_analysis_v3,
        db_path=DB_PATH,
        processed_dir=PROCESSED_DIR,
        video_path=raw_path,
        camera_id=camera_id,
        camera_name=layout.get("camera_name") or snap.get("camera_name") or camera_id,
        profile=layout.get("profile") or snap.get("profile") or "cafe",
        sensor_hub=sensor_hub,
    )


@app.get("/api/v1/jobs/{job_id}")
def get_job(job_id: str) -> dict[str, Any]:
    with _jobs_lock:
        st = _jobs.get(job_id)
    if not st:
        raise HTTPException(status_code=404, detail="Islem bulunamadi.")
    return dict(st)


@app.post("/api/v1/jobs/{job_id}/cancel")
def cancel_job(job_id: str) -> dict[str, Any]:
    with _jobs_lock:
        ev = _job_cancels.get(job_id)
        st = _jobs.get(job_id)
    if not ev or not st:
        raise HTTPException(status_code=404, detail="Islem bulunamadi.")
    ev.set()
    return dict(st)


@app.post("/api/v1/kvkk/detect-heads")
async def post_kvkk_detect_heads(request: Request) -> dict[str, Any]:
    body = await request.body()
    if not body:
        return {"head_boxes": []}
    det = _get_detector()
    heads = await asyncio.to_thread(detect_heads_on_jpeg, det, body)
    return {"head_boxes": heads}


# ─── Live Webcam / Stream Mode ────────────────────────────────────────────────


@app.get("/api/v1/live/raw-videos")
def get_live_raw_videos() -> dict[str, Any]:
    vids = sorted(
        p.name
        for p in RAW_DIR.iterdir()
        if p.is_file() and p.suffix.lower() in {".mp4", ".avi", ".mov", ".webm", ".mkv"}
    )
    return {"videos": vids}


@app.get("/api/v1/live/status")
def get_live_status() -> dict[str, Any]:
    with _live_lock:
        return dict(_live_status)


@app.post("/api/v1/live/push-frame")
async def post_live_push_frame(request: Request) -> dict[str, Any]:
    global _live_pushed_frame
    raw = await request.body()
    arr = np.frombuffer(raw, dtype=np.uint8)
    frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if frame is None:
        raise HTTPException(status_code=422, detail="Gecersiz JPEG kare.")
    with _live_lock:
        _live_pushed_frame = frame
    return {"ok": True}


@app.post("/api/v1/analyze-image")
async def post_analyze_image(
    file: UploadFile = File(...),
    camera_name: str = Form("Anlik Kamera"),
    profile: str = Form("cafe"),
    camera_id: str = Form(""),
) -> dict[str, Any]:
    raw = await file.read()
    arr = np.frombuffer(raw, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None or img.size == 0:
        raise HTTPException(status_code=422, detail="Gecersiz goruntu dosyasi (JPG/PNG/WebP bekleniyor).")
    prof = "market" if profile.strip().lower() == "market" else "cafe"
    cid = camera_id.strip()
    if not cid:
        stem = re.sub(r"[^a-z0-9]+", "_", Path(file.filename or "img").stem.lower()).strip("_")[:20] or "img"
        cid = f"img_{stem}_{uuid.uuid4().hex[:6]}"
    snap = await asyncio.to_thread(
        run_single_image_analysis_v3,
        db_path=DB_PATH,
        processed_dir=PROCESSED_DIR,
        image_bgr=img,
        camera_id=cid,
        camera_name=camera_name.strip() or "Anlik Kamera",
        profile=prof,
        source_name=file.filename or "instant.jpg",
        sensor_hub=sensor_hub,
    )
    _broadcast_ws("camera_updated", snap)
    return snap


@app.post("/api/v1/live/start")
async def post_live_start(request: Request) -> dict[str, Any]:
    global _live_pushed_frame
    body = await request.json()
    existing_cam_id = str(body.get("camera_id") or "").strip()
    source = str(body.get("source") or "browser_capture")
    cam_name = str(body.get("camera_name") or "Canli Kamera")
    profile = "market" if str(body.get("profile", "cafe")).lower() == "market" else "cafe"
    sample_fps = max(1.0, min(12.0, float(body.get("sample_fps", 4.0))))

    if existing_cam_id:
        cam_id = existing_cam_id
        existing_layout = db.get_layout(DB_PATH, cam_id)
        existing_snap = db.get_snapshot(DB_PATH, cam_id)
        if existing_layout:
            cam_name = existing_layout.get("camera_name") or cam_name
            profile = existing_layout.get("profile") or profile
        elif existing_snap:
            cam_name = existing_snap.get("camera_name") or cam_name
            profile = existing_snap.get("profile") or profile
        if source == "camera_video":
            raw_p = _find_raw_video(cam_id)
            if not raw_p:
                raise HTTPException(status_code=404, detail="Bu kamera icin ham video bulunamadi.")
            source = raw_p.name
    else:
        slug = re.sub(r"[^a-z0-9]+", "_", cam_name.lower()).strip("_")[:20] or "live"
        cam_id = f"live_{slug}"

    _live_stop.set()
    time.sleep(0.15)
    _live_stop.clear()
    with _live_lock:
        _live_pushed_frame = None
        _live_status.update(
            {
                "running": True,
                "camera_id": cam_id,
                "profile": profile,
                "inference_ms": 0.0,
                "current_occupancy": 0,
            }
        )

    saved_layout = db.get_layout(DB_PATH, cam_id)
    if saved_layout and saved_layout.get("regions"):
        zones = _v2_regions_to_v1_zones(saved_layout["regions"])
    else:
        zones = DEFAULT_CAFE_ZONES if profile == "cafe" else DEFAULT_ZONES
    saved_door_line = (saved_layout or {}).get("door_line")
    saved_settings = (saved_layout or {}).get("settings") or db.default_settings()
    prev_snap = db.get_snapshot(DB_PATH, cam_id)
    preserved_video_url = (prev_snap or {}).get("video_url")
    preserved_has_video = bool((prev_snap or {}).get("has_source_video", False))

    def _live_loop() -> None:
        global _live_pushed_frame, _live_session
        session = FramePipelineSession(
            PipelineConfig(
                camera_id=cam_id,
                camera_name=cam_name,
                zones_cfg=zones,
                mode=profile,
                door_line=saved_door_line,
                eff_fps=sample_fps,
                model_name=get_default_rfdetr_variant(),
                conf_threshold=float(saved_settings.get("conf_threshold", 0.28)),
                kvkk_blur=True,
                draw_sv_heatmap=True,
                draw_hud_overlay=True,
                settings=saved_settings,
            )
        )
        with _live_lock:
            _live_session = session
        cap = None
        is_rtsp_stream = str(source).lower().startswith(("rtsp://", "http://", "https://"))
        src_path_str = str(RAW_DIR / source) if (not is_rtsp_stream and source != "browser_capture" and (RAW_DIR / source).exists()) else str(source)
        if source != "browser_capture":
            cap = cv2.VideoCapture(src_path_str)
            src_fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
            if not math.isfinite(src_fps) or src_fps <= 0.1 or src_fps > 120.0:
                src_fps = 25.0
            frame_skip = 1 if is_rtsp_stream else max(1, int(round(src_fps / sample_fps)))
        else:
            frame_skip = 1

        tl: list[dict[str, Any]] = []
        idx = 0
        reconnect_backoff = 1.0
        reconnect_attempts = 0
        t_start = time.perf_counter()
        period = 1.0 / sample_fps
        broadcast_every = 1 if sample_fps <= 5.0 else 2
        with _live_lock:
            _live_status["stream_health"] = "connected"
            _live_status["reconnect_attempts"] = 0
        try:
            while not _live_stop.is_set():
                t0 = time.perf_counter()
                frame = None
                if source == "browser_capture":
                    with _live_lock:
                        if _live_pushed_frame is not None:
                            frame = _live_pushed_frame
                            _live_pushed_frame = None
                elif cap is not None:
                    ok, f = cap.read()
                    for _ in range(frame_skip - 1):
                        if not ok:
                            break
                        ok, f = cap.read()
                    if not ok:
                        if is_rtsp_stream:
                            # RTSP / IP Camera Auto-Reconnect Watchdog (exponential backoff 1s -> 15s)
                            reconnect_attempts += 1
                            with _live_lock:
                                _live_status["stream_health"] = "reconnecting"
                                _live_status["reconnect_attempts"] = reconnect_attempts
                            cap.release()
                            time.sleep(reconnect_backoff)
                            reconnect_backoff = min(15.0, reconnect_backoff * 2.0)
                            cap = cv2.VideoCapture(src_path_str)
                            continue
                        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                        session.reset_for_loop()
                        tl.clear()
                        ok, f = cap.read()
                    if ok:
                        if is_rtsp_stream and reconnect_attempts > 0:
                            reconnect_backoff = 1.0
                            with _live_lock:
                                _live_status["stream_health"] = "connected"
                        frame = f
                if frame is None:
                    time.sleep(0.04)
                    continue

                step = session.process_frame(
                    frame,
                    idx,
                    record_timeline=True,
                    instant_mode=(idx == 0),
                )
                inf_ms = (time.perf_counter() - t0) * 1000.0
                ok_jpg, buf = cv2.imencode(".jpg", step.annotated_frame, [int(cv2.IMWRITE_JPEG_QUALITY), 82])
                if ok_jpg:
                    _live_latest_jpeg[cam_id] = buf.tobytes()

                pt = _extract_timeline_point(session, step, time.perf_counter() - t_start)
                tl.append(pt)
                if len(tl) > 240:
                    tl = tl[-240:]
                with _live_lock:
                    _live_status["inference_ms"] = round(inf_ms, 1)
                    _live_status["current_occupancy"] = pt["total_people"]

                if idx == 0 or (idx % broadcast_every == 0):
                    hm_path = PROCESSED_DIR / f"heatmap_{cam_id}.png"
                    snap_path = PROCESSED_DIR / f"snapshot_{cam_id}.jpg"
                    if idx == 0 or idx % 6 == 0:
                        cv2.imwrite(str(snap_path), step.annotated_frame)
                    v1_p = session.build_payload(
                        source_video=source,
                        annotated_video="",
                        heatmap_path=hm_path,
                    )
                    snap = _adapt_payload_to_snapshot(
                        v1_p,
                        profile=profile,
                        source_type="live" if not preserved_has_video else "video",
                        has_source_video=preserved_has_video,
                        video_url=preserved_video_url,
                        snapshot_url=f"/media/{snap_path.name}",
                        extra_timeline=list(tl),
                        pos_source="none",
                        pos_revenue_try=None,
                        active_pos_hours=0,
                    )
                    if idx == 0 or idx % 6 == 0:
                        db.save_snapshot(DB_PATH, snap)
                    _broadcast_ws("camera_updated", snap)
                idx += 1
                sleep_left = period - (time.perf_counter() - t0)
                if sleep_left > 0:
                    time.sleep(sleep_left)
        finally:
            if cap is not None:
                cap.release()
            with _live_lock:
                _live_status["running"] = False
                _live_session = None

    threading.Thread(target=_live_loop, daemon=True).start()
    return {"running": True, "camera_id": cam_id}


@app.post("/api/v1/live/stop")
def post_live_stop() -> dict[str, Any]:
    _live_stop.set()
    with _live_lock:
        _live_status["running"] = False
        return dict(_live_status)


@app.get("/api/v1/live/stream/{camera_id}")
async def get_live_mjpeg(camera_id: str) -> StreamingResponse:
    async def _gen():
        while True:
            jpg = _live_latest_jpeg.get(camera_id)
            if jpg:
                yield (
                    b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                    + str(len(jpg)).encode()
                    + b"\r\n\r\n"
                    + jpg
                    + b"\r\n"
                )
            await asyncio.sleep(0.12)
            with _live_lock:
                if not _live_status["running"]:
                    break

    return StreamingResponse(
        _gen(),
        media_type="multipart/x-mixed-replace; boundary=frame",
        headers={"Cache-Control": "no-cache"},
    )


# ─── Sensors & POS & Reports ─────────────────────────────────────────────────


@app.get("/api/v1/sensors/status")
def get_sensors_status() -> dict[str, Any]:
    return sensor_hub.snapshot()


@app.post("/api/v1/sensors/ingest")
async def post_sensors_ingest(request: Request) -> dict[str, Any]:
    pkt = await request.json()
    return sensor_hub.ingest(pkt)


@app.post("/api/v1/sensors/simulate")
async def post_sensors_simulate(request: Request) -> dict[str, Any]:
    body = await request.json()
    scenario = str(body.get("scenario") or "normal_fusion")
    target_id = str(body.get("target_id") or "auto_table_3")
    try:
        res = sensor_hub.simulate_scenario(scenario, target_id=target_id)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return {**res, "hub": sensor_hub.snapshot()}


@app.get("/api/v1/cameras/{camera_id}/history")
def get_camera_history(camera_id: str, limit: int = 50) -> dict[str, Any]:
    return {
        "camera_id": camera_id,
        "runs": db.list_analysis_history(DB_PATH, camera_id=camera_id, limit=limit),
    }


@app.get("/api/v1/alerts/history")
def get_alerts_history(camera_id: str | None = None, limit: int = 100) -> dict[str, Any]:
    return {
        "camera_id": camera_id,
        "alerts": db.list_alerts_history(DB_PATH, camera_id=camera_id, limit=limit),
    }


@app.get("/api/v1/self-learning/status")
def get_self_learning_status(camera_id: str | None = None) -> dict[str, Any]:
    from cv_engine.self_learning import summarize_self_learning_datasets

    summary = summarize_self_learning_datasets()
    cam_mem = db.get_camera_memory(DB_PATH, camera_id) if camera_id else None
    return {**summary, "camera_memory": cam_mem}


@app.post("/api/v1/pos/upload")
async def post_pos_upload(
    file: UploadFile = File(...),
    camera_id: str | None = Form(None),
) -> JSONResponse:
    raw = await file.read()
    try:
        rows = parse_pos_csv(raw)
    except Exception as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    rec = db.insert_pos_upload(DB_PATH, file.filename or "pos.csv", camera_id or None, rows)
    return JSONResponse(status_code=201, content=rec)


@app.get("/api/v1/pos/uploads")
def get_pos_uploads() -> dict[str, Any]:
    return {"uploads": db.list_pos_uploads(DB_PATH)}


@app.get("/api/v1/pos/summary")
def get_pos_summary(
    camera_id: str | None = Query(None),
    demo_mode: bool = Query(False),
) -> dict[str, Any]:
    cid = camera_id if camera_id else None
    txs = db.query_pos_transactions(DB_PATH, cid)
    vis = int((db.get_snapshot(DB_PATH, cid) or {}).get("unique_visitors", 0)) if cid else 0
    return summarize_pos(txs, vis, demo_mode)


@app.get("/api/v1/reports/daily-export")
def get_daily_export(
    camera_id: str | None = Query(None),
    demo_mode: bool = Query(False),
) -> Response:
    cid = camera_id
    if not cid:
        cams = db.list_cameras(DB_PATH)
        if not cams:
            raise HTTPException(status_code=404, detail="Henuz analiz edilmis kamera yok.")
        cid = cams[0]["camera_id"]
    snap = db.get_snapshot(DB_PATH, cid)
    if not snap:
        raise HTTPException(status_code=404, detail="Kamera verisi bulunamadi.")
    txs = db.query_pos_transactions(DB_PATH, cid)
    pos = summarize_pos(txs, int(snap.get("unique_visitors", 0)), demo_mode)
    data = export_eod_csv(snap, pos)
    return Response(
        content=data,
        media_type="text/csv; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="gun_sonu_raporu_{cid}.csv"'},
    )


# ─── WebSocket Telemetry ─────────────────────────────────────────────────────


@app.websocket("/ws/telemetry")
async def ws_telemetry(ws: WebSocket) -> None:
    await ws.accept()
    _ws_clients.add(ws)
    try:
        while True:
            await ws.receive_text()
    except WebSocketDisconnect:
        pass
    finally:
        _ws_clients.discard(ws)


# ─── Media & Static Catalox SPA ──────────────────────────────────────────────

app.mount("/media/raw", StaticFiles(directory=str(RAW_DIR)), name="media_raw")
app.mount("/media", StaticFiles(directory=str(PROCESSED_DIR)), name="media")

if (WEB_DIST / "assets").exists():
    app.mount("/assets", StaticFiles(directory=str(WEB_DIST / "assets")), name="web_assets")


@app.get("/{full_path:path}")
def serve_spa(full_path: str) -> Response:
    index_html = WEB_DIST / "index.html"
    if index_html.exists():
        return FileResponse(index_html)
    return JSONResponse({"detail": "Frontend build (v3/web/dist) bulunamadi."}, status_code=404)
