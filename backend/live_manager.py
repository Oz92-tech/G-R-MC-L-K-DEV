"""In-browser live stream manager (FastAPI MJPEG + V2 Apache-2.0 RF-DETR + ByteTrack)."""

from __future__ import annotations

import logging
import threading
import time
from collections import deque
from collections.abc import Generator
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from fastapi import HTTPException

from backend import database, zones_service
from backend.notifier import send_telegram_alert_async
from backend.schemas import AnalyticsSettings, UpdateZonesRequest
from cv_engine.human_filter import get_best_device
from cv_engine.pipeline_core import (
    DEFAULT_CAFE_ZONES,
    DEFAULT_ZONES,
    FramePipelineSession,
    PipelineConfig,
)

logger = logging.getLogger("retail_vision.live_manager")
PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
RAW_DIR = PROJECT_ROOT / "data" / "raw"


class LiveStreamManager:
    """Thread-safe singleton managing live MJPEG streaming, hot zone/settings reloads & DB flushes."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._latest_jpeg: dict[str, bytes] = {}
        self._pending_config: dict[str, tuple[list[dict[str, Any]], dict[str, Any] | None]] = {}
        self._pending_settings: dict[str, dict[str, Any]] = {}
        self._pending_cleans: dict[str, list[str]] = {}
        self._frame_cond = threading.Condition()
        self._push_cond = threading.Condition()
        self._pushed_frame: np.ndarray | None = None
        self._pushed_seq = 0
        self._status = self._blank_status()
        self._frame_buffer: deque[np.ndarray] = deque(maxlen=48)
        self._calibrated: bool = False
        self._calibration_summary: str = ""
        self._live_tables_occupied: int = 0
        self._live_tables_total: int = 0
        self._live_queue_count: int = 0
        self._live_queue_avg_wait_sec: float = 0.0
        self._live_queue_mode: str = "auto_dbscan"

    @staticmethod
    def _blank_status() -> dict[str, Any]:
        return {
            "running": False,
            "camera_id": None,
            "camera_name": None,
            "source": None,
            "mode": "cafe",
            "device": get_best_device(),
            "processed_frames": 0,
            "current_people": 0,
            "unique_visitors": 0,
            "door_entries": 0,
            "door_exits": 0,
            "net_inside": 0,
            "excluded_count": 0,
            "tables_occupied": 0,
            "tables_total": 0,
            "tables_needs_cleaning": 0,
            "tables_needs_service": 0,
            "queue_abandoned": 0,
            "filtered_non_humans": 0,
            "elapsed_sec": 0.0,
            "last_error": None,
            "eod_csv_url": None,
            "buffer_frames": 0,
            "calibrated": False,
            "calibration_summary": "",
            "live_tables_occupied": 0,
            "live_tables_total": 0,
            "live_queue_count": 0,
            "live_queue_avg_wait_sec": 0.0,
            "live_queue_mode": "auto_dbscan",
        }

    def get_status(self) -> dict[str, Any]:
        with self._lock:
            st = dict(self._status)
            st.update(
                {
                    "buffer_frames": len(self._frame_buffer),
                    "calibrated": self._calibrated,
                    "calibration_summary": self._calibration_summary,
                    "live_tables_occupied": self._live_tables_occupied,
                    "live_tables_total": self._live_tables_total,
                    "live_queue_count": self._live_queue_count,
                    "live_queue_avg_wait_sec": self._live_queue_avg_wait_sec,
                    "live_queue_mode": self._live_queue_mode,
                }
            )
            return st

    def _record_live_frame_and_telemetry(
        self, frame_bgr: np.ndarray, session: FramePipelineSession, step: Any
    ) -> None:
        h, w = frame_bgr.shape[:2]
        if w > 960:
            tw = 960
            th = round(h * (tw / float(w)))
            th -= th % 2
            buf_frame = cv2.resize(frame_bgr, (tw, th), interpolation=cv2.INTER_AREA)
        else:
            buf_frame = frame_bgr.copy()

        t_occ = t_tot = 0
        if session.zone_tracker is not None:
            t_states = getattr(session.zone_tracker, "_table_states", {})
            t_tot = len(t_states)
            t_occ = sum(1 for st in t_states.values() if st.status == "occupied")

        q_count = int(getattr(step, "dynamic_queue_count", 0))
        q_avg = 0.0
        q_mode = "auto_dbscan"
        if session.dynamic_queue is not None:
            dq_sum = session.dynamic_queue.build_summary()
            q_avg = float(dq_sum.get("avg_wait_sec", 0.0))
            q_mode = str(dq_sum.get("mode", "auto_dbscan"))

        with self._lock:
            self._frame_buffer.append(buf_frame)
            self._live_tables_occupied = t_occ
            self._live_tables_total = t_tot
            self._live_queue_count = q_count
            self._live_queue_avg_wait_sec = q_avg
            self._live_queue_mode = q_mode

    def auto_calibrate_live(
        self,
        mode: str | None = None,
        persist: bool = True,
    ) -> dict[str, Any]:
        """Run multi-frame live auto-calibration on the rolling buffer and hot-reload without stopping."""
        with self._lock:
            if not self._status.get("running") or not self._status.get("camera_id"):
                raise RuntimeError("Aktif canli akis bulunamadi.")
            cam_id = str(self._status["camera_id"])
            resolved_mode = mode if mode in ("cafe", "market") else str(self._status.get("mode") or "cafe")
            frames = list(self._frame_buffer)

        if len(frames) < 3:
            raise ValueError(
                "Kalibrasyon icin en az 3 canli kare gerekli; birkac saniye bekleyin."
            )

        variant = "small"
        try:
            cur_settings = zones_service.get_camera_settings(cam_id).settings
            variant = cur_settings.rfdetr_variant
        except (HTTPException, ValueError, OSError) as exc:
            logger.debug("Live auto-calibrate using default variant for %s: %s", cam_id, exc)

        from cv_engine.auto_zones import discover_from_frames

        res = discover_from_frames(
            frames,
            mode=resolved_mode,
            rfdetr_variant=variant,
            allow_default_fallback=False,
        )
        calibrated = bool(res.get("calibrated")) and bool(res.get("zones"))
        zones_out = list(res.get("zones") or [])
        door_line = res.get("door_line")
        checkout_anchor = res.get("checkout_anchor")
        summary = str(res.get("summary") or "")

        if calibrated:
            self.reload_zones(cam_id, zones_out, door_line=door_line)
            if checkout_anchor is not None:
                self.reload_settings(cam_id, {"checkout_anchor": checkout_anchor})
            with self._lock:
                self._calibrated = True
                self._calibration_summary = summary
                self._status["calibrated"] = True
                self._status["calibration_summary"] = summary

            if persist:
                try:
                    zones_service.update_camera_zones(
                        cam_id,
                        UpdateZonesRequest(
                            zones=zones_out,
                            mode=resolved_mode,  # type: ignore[arg-type]
                            door_line=door_line,
                        ),
                    )
                except (HTTPException, ValueError, OSError) as exc:
                    logger.debug("Live auto-calibrate zone persist skipped for %s: %s", cam_id, exc)
                if checkout_anchor is not None:
                    try:
                        base_s = zones_service.get_camera_settings(cam_id).settings.model_dump()
                        base_s["checkout_anchor"] = checkout_anchor
                        zones_service.update_camera_settings(
                            cam_id, AnalyticsSettings.model_validate(base_s)
                        )
                    except (HTTPException, ValueError, OSError) as exc:
                        logger.debug("Live auto-calibrate anchor persist skipped for %s: %s", cam_id, exc)

        return {
            "calibrated": calibrated,
            "camera_id": cam_id,
            "mode": resolved_mode,
            "buffer_frames": len(frames),
            "zones": zones_out,
            "door_line": door_line,
            "checkout_anchor": checkout_anchor,
            "stats": res.get("stats") or {},
            "summary": summary,
        }

    def get_latest_jpeg(self, camera_id: str) -> bytes | None:
        with self._frame_cond:
            return self._latest_jpeg.get(camera_id)

    def reload_zones(
        self,
        camera_id: str,
        zones_cfg: list[dict[str, Any]],
        door_line: dict[str, Any] | None = None,
    ) -> bool:
        """Queue a thread-safe hot-reload of polygons and door line for a running live camera."""
        with self._lock:
            is_active = bool(
                self._status.get("running")
                and self._status.get("camera_id") == camera_id
            )
            if is_active:
                self._pending_config[camera_id] = (
                    [dict(z) for z in zones_cfg],
                    dict(door_line) if door_line else None,
                )
            return is_active

    def reload_settings(self, camera_id: str, settings: dict[str, Any]) -> bool:
        """Queue a thread-safe hot-reload of analytics settings for a running live camera."""
        with self._lock:
            is_active = bool(
                self._status.get("running")
                and self._status.get("camera_id") == camera_id
            )
            if is_active:
                self._pending_settings[camera_id] = dict(settings)
            return is_active

    def mark_table_cleaned(self, camera_id: str, table_id: str) -> bool:
        """Queue a table-cleaned acknowledgement for a running live camera."""
        with self._lock:
            is_active = bool(
                self._status.get("running")
                and self._status.get("camera_id") == camera_id
            )
            if is_active:
                self._pending_cleans.setdefault(camera_id, []).append(table_id)
            return is_active

    def _consume_pending(
        self, camera_id: str
    ) -> tuple[
        tuple[list[dict[str, Any]], dict[str, Any] | None] | None,
        dict[str, Any] | None,
        list[str],
    ]:
        with self._lock:
            cfg = self._pending_config.pop(camera_id, None)
            settings = self._pending_settings.pop(camera_id, None)
            cleans = self._pending_cleans.pop(camera_id, [])
            return cfg, settings, cleans

    def start(
        self,
        *,
        source: str,
        camera_id: str,
        camera_name: str,
        mode: str = "cafe",
        sample_fps: float = 4.0,
        speed: float = 1.0,
    ) -> dict[str, Any]:
        if self._thread is not None and self._thread.is_alive():
            self.stop()

        self._stop_event.clear()
        with self._lock:
            self._pending_config.pop(camera_id, None)
            self._pending_settings.pop(camera_id, None)
            self._pending_cleans.pop(camera_id, None)
            self._status = self._blank_status()
            self._status.update(
                {
                    "running": True,
                    "camera_id": camera_id,
                    "camera_name": camera_name,
                    "source": source,
                    "mode": mode,
                }
            )
            self._frame_buffer = deque(maxlen=48)
            self._calibrated = False
            self._calibration_summary = ""
            self._live_tables_occupied = 0
            self._live_tables_total = 0
            self._live_queue_count = 0
            self._live_queue_avg_wait_sec = 0.0

        t = threading.Thread(
            target=self._worker_loop,
            kwargs={
                "source": source,
                "camera_id": camera_id,
                "camera_name": camera_name,
                "mode": mode,
                "sample_fps": sample_fps,
                "speed": speed,
            },
            daemon=True,
        )
        self._thread = t
        t.start()
        return self.get_status()

    def push_frame_bytes(self, jpeg_bytes: bytes) -> bool:
        """Accept a live JPEG frame pushed from browser getDisplayMedia() capture."""
        if not jpeg_bytes:
            return False
        frame = cv2.imdecode(np.frombuffer(jpeg_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
        if frame is None or frame.size == 0:
            return False
        with self._push_cond:
            self._pushed_frame = frame
            self._pushed_seq += 1
            self._push_cond.notify_all()
        return True

    def stop(self) -> dict[str, Any]:
        self._stop_event.set()
        with self._push_cond:
            self._push_cond.notify_all()
        t = self._thread
        if t is not None and t.is_alive():
            t.join(timeout=8.0)
        with self._lock:
            self._status["running"] = False
            return dict(self._status)

    def mjpeg_generator(self, camera_id: str) -> Generator[bytes, None, None]:
        """Yield continuous multipart/x-mixed-replace MJPEG frames for HTML <img>."""
        last_bytes: bytes | None = None
        idle_ticks = 0
        while True:
            with self._frame_cond:
                frame_bytes = self._latest_jpeg.get(camera_id)
                if frame_bytes is None or frame_bytes is last_bytes:
                    self._frame_cond.wait(timeout=0.5)
                    frame_bytes = self._latest_jpeg.get(camera_id)

            if frame_bytes is not None and frame_bytes is not last_bytes:
                last_bytes = frame_bytes
                idle_ticks = 0
                yield (
                    b"--frame\r\n"
                    b"Content-Type: image/jpeg\r\n"
                    b"Cache-Control: no-cache\r\n\r\n"
                    + frame_bytes
                    + b"\r\n"
                )
            else:
                disk_jpg = PROCESSED_DIR / f"live_frame_{camera_id}.jpg"
                if last_bytes is None and disk_jpg.exists():
                    fb = disk_jpg.read_bytes()
                    last_bytes = fb
                    yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + fb + b"\r\n"
                idle_ticks += 1
                st = self.get_status()
                if (not st["running"] or st["camera_id"] != camera_id) and idle_ticks >= 3:
                    break

    def _publish_jpeg(self, camera_id: str, frame_bgr: np.ndarray) -> None:
        ok, enc = cv2.imencode(".jpg", frame_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
        if not ok:
            return
        jpg_bytes = enc.tobytes()
        with self._frame_cond:
            self._latest_jpeg[camera_id] = jpg_bytes
            self._frame_cond.notify_all()
        try:
            tmp = PROCESSED_DIR / f".tmp_live_{camera_id}.jpg"
            dst = PROCESSED_DIR / f"live_frame_{camera_id}.jpg"
            tmp.write_bytes(jpg_bytes)
            tmp.replace(dst)
        except OSError:
            pass

    def _open_source(
        self, resolved_source: str
    ) -> tuple[bool, bool, cv2.VideoCapture | None, float]:
        is_browser = resolved_source.lower() == "browser_capture"
        is_file = (
            not is_browser
            and not resolved_source.isdigit()
            and not resolved_source.lower().startswith(("rtsp://", "http://", "https://"))
        )
        cap: cv2.VideoCapture | None = None
        file_fps = 25.0
        if not is_browser:
            cap_src: Any = int(resolved_source) if resolved_source.isdigit() else resolved_source
            cap = cv2.VideoCapture(cap_src)
            if not cap.isOpened():
                raise RuntimeError(f"Kamera / video kaynagi acilamadi: {resolved_source}")
            if is_file:
                file_fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        return is_browser, is_file, cap, file_fps

    def _worker_loop(
        self,
        *,
        source: str,
        camera_id: str,
        camera_name: str,
        mode: str,
        sample_fps: float,
        speed: float,
    ) -> None:
        PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
        database.init_db()
        try:
            z_resp = zones_service.get_camera_zones(camera_id)
            zones_cfg = [z.model_dump() for z in z_resp.zones]
            door_line = z_resp.door_line.model_dump() if z_resp.door_line else None
        except HTTPException:
            zones_cfg = DEFAULT_CAFE_ZONES if mode == "cafe" else DEFAULT_ZONES
            door_line = None

        settings_dict = zones_service.get_camera_settings_dict(camera_id)

        resolved_source = source.strip()
        if (RAW_DIR / resolved_source).is_file():
            resolved_source = str(RAW_DIR / resolved_source)

        cap: cv2.VideoCapture | None = None
        try:
            is_browser, is_file, cap, file_fps = self._open_source(resolved_source)
            last_pushed_seq = 0
            if is_browser:
                with self._push_cond:
                    self._pushed_frame = None
                    last_pushed_seq = self._pushed_seq

            session = FramePipelineSession(
                PipelineConfig(
                    camera_id=camera_id,
                    camera_name=camera_name,
                    zones_cfg=zones_cfg,
                    mode=mode,
                    door_line=door_line,
                    eff_fps=max(1.0, sample_fps),
                    settings=settings_dict,
                )
            )
            sec_per_step = session.sec_per_step
            start_mono = time.monotonic()
            last_sample_mono = 0.0
            last_flush_mono = start_mono
            file_next_sec = 0.0

            def _flush_db() -> dict[str, Any]:
                info_alert = {
                    "severity": "info",
                    "category": "KVKK 6698 Kenar Isleme",
                    "title": "Tarayici Ici Canli Akis Aktif (Ham Goruntu Kaydedilmiyor)",
                    "detail": (
                        f"V2 Apache-2.0 ({session.device}) | {session.detector.model_label} + ByteTrack | "
                        f"Elenen insan disi: {session.filtered_non_humans}"
                    ),
                    "timestamp_label": datetime.now().strftime("%H:%M"),
                }
                payload = session.build_payload(
                    source_video=f"live:{source}",
                    annotated_video=f"/api/v1/live/stream/{camera_id}",
                    heatmap_path=PROCESSED_DIR / f"heatmap_{camera_id}.png",
                    extra_alerts=[info_alert],
                    merge_real_hours=True,
                    timeline_limit=120,
                )
                database.save_camera_run(payload)
                return payload

            while not self._stop_event.is_set():
                now_mono = time.monotonic()
                frame: np.ndarray | None = None

                if is_browser:
                    with self._push_cond:
                        if self._pushed_seq == last_pushed_seq:
                            self._push_cond.wait(timeout=0.4)
                        if self._stop_event.is_set():
                            break
                        if self._pushed_seq == last_pushed_seq or self._pushed_frame is None:
                            continue
                        last_pushed_seq = self._pushed_seq
                        frame = self._pushed_frame.copy()
                elif cap is not None:
                    if is_file:
                        if (now_mono - last_sample_mono) < (sec_per_step / max(0.25, speed)):
                            time.sleep(0.01)
                            continue
                        last_sample_mono = now_mono
                        cap.set(cv2.CAP_PROP_POS_FRAMES, int(file_next_sec * file_fps))
                        ok, f_read = cap.read()
                        if not ok or f_read is None:
                            file_next_sec = 0.0
                            session.reset_for_loop()
                            continue
                        frame = f_read
                        file_next_sec += sec_per_step
                    else:
                        ok, f_read = cap.read()
                        if not ok or f_read is None:
                            if resolved_source.lower().startswith(("rtsp://", "http://", "https://")):
                                time.sleep(0.8)
                                cap.release()
                                cap = cv2.VideoCapture(resolved_source)
                                continue
                            break
                        if (now_mono - last_sample_mono) < sec_per_step:
                            continue
                        last_sample_mono = now_mono
                        frame = f_read

                if frame is None:
                    break

                pending_cfg, pending_settings, pending_cleans = self._consume_pending(camera_id)
                if pending_cfg is not None:
                    session.reload_zones(pending_cfg[0], pending_cfg[1])
                if pending_settings is not None:
                    session.reload_settings(pending_settings)
                for clean_tid in pending_cleans:
                    session.mark_table_cleaned(clean_tid)

                step = session.process_frame(
                    frame,
                    session.processed_frames,
                    track_real_hour=True,
                    timeline_label=datetime.now().strftime("%H:%M:%S"),
                )
                self._record_live_frame_and_telemetry(frame, session, step)
                self._publish_jpeg(camera_id, step.annotated_frame)

                if session.processed_frames == 1 or (now_mono - last_flush_mono) >= 5.0:
                    payload = _flush_db()
                    last_flush_mono = now_mono
                    try:
                        tg_cfg = zones_service.get_camera_settings(camera_id).settings
                        if tg_cfg.telegram_enabled and tg_cfg.telegram_bot_token and tg_cfg.telegram_chat_id:
                            for alert_item in payload.get("alerts") or []:
                                a_title = str(alert_item.get("title") or "").strip()
                                a_detail = str(alert_item.get("detail") or "").strip()
                                if a_title:
                                    send_telegram_alert_async(
                                        tg_cfg.telegram_bot_token,
                                        tg_cfg.telegram_chat_id,
                                        f"[{camera_name}] {a_title}\n{a_detail}",
                                        dedupe_key=f"{camera_id}:{a_title}",
                                    )
                    except (HTTPException, ValueError, OSError) as exc:
                        logger.debug("Live telegram dispatch skipped for %s: %s", camera_id, exc)
                    ca = payload.get("cafe_analytics") or {}
                    dc = payload.get("door_counter") or {}
                    qa = ca.get("queue_analytics") or {}
                    with self._lock:
                        self._status.update(
                            {
                                "processed_frames": session.processed_frames,
                                "current_people": step.current_people,
                                "unique_visitors": payload["kpis"]["unique_visitors"],
                                "door_entries": dc.get("entries", 0),
                                "door_exits": dc.get("exits", 0),
                                "net_inside": dc.get("net_inside", 0),
                                "excluded_count": ca.get("excluded_count", 0),
                                "tables_occupied": ca.get("tables_occupied", 0),
                                "tables_total": ca.get("tables_total", 0),
                                "tables_needs_cleaning": ca.get("tables_needs_cleaning", 0),
                                "tables_needs_service": ca.get("tables_needs_service", 0),
                                "queue_abandoned": qa.get("total_abandoned", 0),
                                "filtered_non_humans": session.filtered_non_humans,
                                "elapsed_sec": round(now_mono - start_mono, 1),
                            }
                        )
                else:
                    with self._lock:
                        self._status.update(
                            {
                                "processed_frames": session.processed_frames,
                                "current_people": step.current_people,
                                "door_entries": step.door_entries,
                                "door_exits": step.door_exits,
                                "net_inside": max(0, step.door_entries - step.door_exits),
                                "tables_needs_cleaning": step.tables_needs_cleaning,
                                "tables_needs_service": step.tables_needs_service,
                                "queue_abandoned": step.queue_abandoned,
                                "filtered_non_humans": session.filtered_non_humans,
                                "elapsed_sec": round(now_mono - start_mono, 1),
                            }
                        )

            if session.processed_frames > 0:
                _flush_db()
                with self._lock:
                    self._status["eod_csv_url"] = (
                        f"/api/v1/reports/daily-export?camera_id={camera_id}"
                    )
        except Exception as exc:
            logger.exception("Live stream worker error")
            with self._lock:
                self._status["last_error"] = str(exc)
        finally:
            if cap is not None:
                cap.release()
            with self._lock:
                self._status["running"] = False
                self._frame_buffer = deque(maxlen=48)
                self._calibrated = False
                self._calibration_summary = ""
                self._live_tables_occupied = 0
                self._live_tables_total = 0
                self._live_queue_count = 0
                self._live_queue_avg_wait_sec = 0.0
            with self._frame_cond:
                self._frame_cond.notify_all()


live_manager = LiveStreamManager()
