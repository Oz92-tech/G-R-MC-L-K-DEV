"""v3 CV Pipeline Bridge: wraps v1's FramePipelineSession, RF-DETR, ByteTrack, Auto-Zones,
and OpenCV KVKK GaussianBlur into the v3/Catalox SpatialSnapshot contract with real progress & cancel.
"""

from __future__ import annotations

import math
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import cv2
import imageio_ffmpeg
import numpy as np

V3_ROOT = Path(__file__).resolve().parent.parent
if str(V3_ROOT) not in sys.path:
    sys.path.insert(0, str(V3_ROOT))

from cv_engine.auto_zones import discover_camera_zones
from cv_engine.cafe_mode import normalize_zone_type
from cv_engine.detector import RFDetrDetector
from cv_engine.human_filter import get_default_rfdetr_variant
from cv_engine.pipeline_core import (
    DEFAULT_CAFE_ZONES,
    DEFAULT_ZONES,
    FramePipelineSession,
    PipelineConfig,
)
from cv_engine.privacy import blur_person_heads

from backend import db
from backend.pos import summarize_pos


def _fmt_hms(sec: float) -> str:
    s = max(0, int(round(sec)))
    h, rem = divmod(s, 3600)
    m, ss = divmod(rem, 60)
    return f"{h:02d}:{m:02d}:{ss:02d}" if h > 0 else f"{m:02d}:{ss:02d}"


def _v2_regions_to_v1_zones(regions: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out = []
    for r in regions:
        kind = str(r.get("kind", "aisle")).lower()
        ztype = "table" if kind == "table" else ("exclusion" if kind == "exclusion" else "market")
        out.append(
            {
                "id": r["id"],
                "name": r["name"],
                "category": r.get("category", "Genel"),
                "zone_type": ztype,
                "color_hex": r.get("color_hex", "#10B981"),
                "capacity_alert": int(r.get("capacity_alert", 4)),
                "polygon": r.get("polygon", []),
                "sensor_node_id": r.get("sensor_node_id"),
            }
        )
    return out


def _v1_zones_to_v2_regions(zones: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out = []
    for z in zones:
        zt = normalize_zone_type(z.get("zone_type"))
        kind = "table" if zt == "table" else ("exclusion" if zt == "exclusion" else "aisle")
        out.append(
            {
                "id": z["id"],
                "name": z["name"],
                "category": z.get("category", "Genel"),
                "kind": kind,
                "color_hex": z.get("color_hex", "#10B981"),
                "capacity_alert": int(z.get("capacity_alert", 4)),
                "polygon": z.get("polygon", []),
                "sensor_node_id": z.get("sensor_node_id"),
            }
        )
    return out


def reencode_h264(input_mp4: Path, output_mp4: Path) -> None:
    cmd = [
        imageio_ffmpeg.get_ffmpeg_exe(),
        "-y",
        "-i",
        str(input_mp4),
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        "24",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(output_mp4),
    ]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def _adapt_payload_to_snapshot(
    v1_payload: dict[str, Any],
    *,
    profile: str,
    source_type: str,
    has_source_video: bool,
    video_url: str | None,
    snapshot_url: str,
    extra_timeline: list[dict[str, Any]],
    pos_source: str,
    pos_revenue_try: float | None,
    active_pos_hours: int,
    sensor_hub: Any = None,
) -> dict[str, Any]:
    kpis = v1_payload.get("kpis") or {}
    vmeta = v1_payload.get("video_meta") or {}
    dc = v1_payload.get("door_counter") or {}
    dq = v1_payload.get("dynamic_queue") or {}
    cafe_raw = v1_payload.get("cafe_analytics") or {}
    zones = v1_payload.get("zones") or []

    regions = []
    for z in zones:
        zt = normalize_zone_type(z.get("zone_type"))
        kind = "table" if zt == "table" else ("exclusion" if zt == "exclusion" else "aisle")
        regions.append(
            {
                "id": z["id"],
                "name": z["name"],
                "category": z.get("category", "Genel"),
                "kind": kind,
                "color_hex": z.get("color_hex", "#10B981"),
                "current_occupancy": int(round(float(z.get("avg_occupancy", 0.0)))),
                "unique_visitors": int(z.get("unique_visitors", 0)),
                "peak_occupancy": int(z.get("peak_occupancy", 0)),
                "avg_dwell_sec": round(float(z.get("avg_dwell_sec", 0.0)), 2),
                "polygon": z.get("polygon", []),
            }
        )

    # Update current_occupancy from latest timeline point if available
    if extra_timeline:
        last_rc = extra_timeline[-1].get("region_counts") or {}
        for r in regions:
            if r["id"] in last_rc:
                r["current_occupancy"] = int(last_rc[r["id"]])

    # Cafe summary
    cafe_summary: dict[str, Any] | None = None
    if profile == "cafe":
        tables_out = []
        for t in cafe_raw.get("tables") or []:
            st = str(t.get("status", "empty"))
            led = "amber" if st == "needs_cleaning" else ("blue" if st == "occupied" else "green")
            tables_out.append(
                {
                    "table_id": t.get("zone_id") or t.get("table_id") or "",
                    "name": t.get("name", "Masa"),
                    "status": st,
                    "current_customers": int(t.get("current_customers", 0)),
                    "customer_count": int(t.get("customer_count", t.get("unique_visitors", 0))),
                    "turnover_count": int(t.get("turnover_count", 0)),
                    "current_session_sec": round(float(t.get("current_session_sec", 0.0)), 2),
                    "waiter_wait_sec": round(float(t.get("waiter_wait_sec", 0.0)), 2),
                    "needs_service": bool(t.get("needs_service", False)),
                    "avg_dwell_sec": round(float(t.get("avg_dwell_sec", 0.0)), 2),
                    "occupancy_pct": round(float(t.get("occupancy_pct", 0.0)), 2),
                    "heat_score": round(float(t.get("heat_score", 0.0)), 2),
                    "sensor_load_grams": None,
                    "waiter_call_active": False,
                    "led_color": led,
                }
            )
        nft = cafe_raw.get("next_free_table")
        tables_total = int(cafe_raw.get("tables_total", len(tables_out)))
        revpash = (
            round(pos_revenue_try / max(1, tables_total * max(1, active_pos_hours)), 2)
            if (pos_revenue_try is not None and tables_total > 0)
            else cafe_raw.get("revpash_try")
        )
        cafe_summary = {
            "tables_total": tables_total,
            "tables_empty": int(cafe_raw.get("tables_empty", 0)),
            "tables_occupied": int(cafe_raw.get("tables_occupied", 0)),
            "tables_needs_cleaning": int(cafe_raw.get("tables_needs_cleaning", 0)),
            "tables_needs_service": int(cafe_raw.get("tables_needs_service", 0)),
            "table_occupancy_pct": round(float(cafe_raw.get("table_occupancy_pct", 0.0)), 2),
            "total_turnovers": int(cafe_raw.get("total_turnovers", 0)),
            "customer_count": int(cafe_raw.get("customer_count", kpis.get("unique_visitors", 0))),
            "excluded_count": int(cafe_raw.get("excluded_count", kpis.get("excluded_count", 0))),
            "revpash_try": revpash,
            "next_free_table": (
                {
                    "table_id": nft.get("zone_id") or nft.get("table_id") or "",
                    "name": nft.get("name", ""),
                    "status": nft.get("status", "occupied"),
                    "eta_sec": round(float(nft.get("eta_sec", 0.0)), 1),
                    "eta_label": str(nft.get("eta_label", "-")),
                    "reason": str(nft.get("reason", "")),
                }
                if isinstance(nft, dict)
                else None
            ),
            "tables": tables_out,
        }

    # Market summary (objective metrics only — zero prescriptive commentary)
    aisles_out = []
    for r in regions:
        if r["kind"] == "aisle":
            vis = r["unique_visitors"]
            eng = vis if r["avg_dwell_sec"] >= 4.0 else max(0, vis // 2)
            aisles_out.append(
                {
                    "region_id": r["id"],
                    "name": r["name"],
                    "category": r["category"],
                    "total_visitors": vis,
                    "engaged_visitors": eng,
                    "transit_visitors": max(0, vis - eng),
                    "engagement_rate_pct": round((eng / vis * 100.0) if vis > 0 else 0.0, 2),
                    "avg_dwell_sec": r["avg_dwell_sec"],
                }
            )

    market_summary: dict[str, Any] = {
        "dynamic_queue": {
            "enabled": bool(dq.get("enabled", True)),
            "mode": str(dq.get("mode", "dynamic_proximity")),
            "current_queue_length": int(dq.get("current_queue_length", 0)),
            "peak_queue_length": int(dq.get("peak_queue_length", 0)),
            "avg_queue_length": round(float(dq.get("avg_queue_length", 0.0)), 2),
            "avg_wait_sec": round(float(dq.get("avg_wait_sec", 0.0)), 2),
            "max_wait_sec": round(float(dq.get("max_wait_sec", 0.0)), 2),
            "abandoned_count": int(dq.get("abandoned_count", 0)),
            "recommended_open_checkouts": 1,
            "bottleneck_alert": False,
            "bottleneck_message": "",
            "checkout_anchor": dq.get("checkout_anchor"),
            "active_chains_norm": dq.get("active_chains_norm") or [],
        },
        "aisles": aisles_out,
    }

    last_occ = extra_timeline[-1]["total_people"] if extra_timeline else int(kpis.get("peak_occupancy", 0))
    entries = int(dc.get("entries", kpis.get("door_entries", 0)))
    exits = int(dc.get("exits", kpis.get("door_exits", 0)))

    return {
        "camera_id": v1_payload["camera_id"],
        "camera_name": v1_payload.get("name", v1_payload["camera_id"]),
        "profile": profile,
        "source_type": source_type,
        "has_source_video": has_source_video,
        "source_video": v1_payload.get("source_video", ""),
        "video_url": video_url,
        "heatmap_url": v1_payload.get("heatmap_image", f"/media/heatmap_{v1_payload['camera_id']}.png"),
        "snapshot_url": snapshot_url,
        "kvkk_anonymized": bool(v1_payload.get("kvkk_anonymized", True)),
        "model_label": str(vmeta.get("model", "RF-DETR + ByteTrack (Python v1 Engine)")),
        "processed_frames": int(vmeta.get("processed_frames", len(extra_timeline))),
        "effective_fps": round(float(vmeta.get("fps", 4.0)), 3),
        "unique_visitors": int(kpis.get("unique_visitors", 0)),
        "current_occupancy": int(last_occ),
        "peak_occupancy": int(kpis.get("peak_occupancy", 0)),
        "avg_dwell_sec": round(float(kpis.get("avg_dwell_sec", 0.0)), 2),
        "hottest_region": str(kpis.get("hottest_zone", "-")),
        "pos_source": pos_source,
        "door_counter": (
            lambda _f: {
                "enabled": bool(dc.get("enabled", False)),
                "name": str(dc.get("name", "Ana Giris Kapisi")),
                "camera_entries": entries,
                "camera_exits": exits,
                "sensor_tof_entries": int(_f["sensor_tof_entries"]),
                "sensor_tof_exits": int(_f["sensor_tof_exits"]),
                "fused_entries": int(_f["fused_entries"]),
                "fused_exits": int(_f["fused_exits"]),
                "fusion_mode": str(_f["fusion_mode"]),
                "sensor_health": str(_f["sensor_health"]),
                "net_inside": max(0, int(_f["fused_entries"]) - int(_f["fused_exits"])),
            }
        )(
            sensor_hub.fuse_door_counts(entries, exits)
            if sensor_hub is not None and hasattr(sensor_hub, "fuse_door_counts")
            else {
                "sensor_tof_entries": 0,
                "sensor_tof_exits": 0,
                "fused_entries": entries,
                "fused_exits": exits,
                "fusion_mode": "camera_only",
                "sensor_health": "none",
            }
        ),
        "regions": regions,
        "timeline": extra_timeline,
        "cafe": cafe_summary,
        "market": market_summary,
        "alerts": [
            {
                "severity": "info",
                "category": "KVKK 6698",
                "title": "Cihaz Uzerinde Yuz Anonimlestirme Aktif",
                "detail": "Tum karelerde bas/yuz bolgesi OpenCV GaussianBlur ile anlik maskelenmektedir.",
                "timestamp_label": "00:00",
            }
        ],
        "updated_at": datetime.now(UTC).isoformat(),
    }


def run_video_analysis_v3(
    *,
    db_path: Path,
    processed_dir: Path,
    video_path: Path,
    camera_id: str,
    camera_name: str,
    profile: str,
    sensor_hub: Any,
    progress_cb: Callable[[int, int, float], None] | None = None,
    cancel_event: threading.Event | None = None,
    delete_raw_on_cancel: bool = False,
) -> dict[str, Any]:
    """Run v1's FramePipelineSession with real progress, ETA, zero-trace cancel, and H.264 KVKK output."""
    processed_dir.mkdir(parents=True, exist_ok=True)
    layout = db.get_layout(db_path, camera_id)
    settings = dict((layout or {}).get("settings") or db.default_settings())
    regions = list((layout or {}).get("regions") or [])
    door_line = (layout or {}).get("door_line")

    model_variant = str(settings.get("model_variant") or get_default_rfdetr_variant())
    # Auto-discover zones + door line using v1's proven auto_zones.py when camera has no regions yet
    if not regions:
        try:
            disc = discover_camera_zones(
                video_path,
                mode=profile,
                rfdetr_variant=model_variant,
                max_samples=12,
            )
            if disc.get("zones"):
                regions = _v1_zones_to_v2_regions(disc["zones"])
            if not door_line and disc.get("door_line"):
                door_line = disc["door_line"]
            if disc.get("checkout_anchor") and not settings.get("checkout_anchor"):
                settings["checkout_anchor"] = disc["checkout_anchor"]
        except Exception:
            pass
        if not regions:
            regions = _v1_zones_to_v2_regions(
                DEFAULT_CAFE_ZONES if profile == "cafe" else DEFAULT_ZONES
            )
        db.save_layout(
            db_path,
            {
                "camera_id": camera_id,
                "camera_name": camera_name,
                "profile": profile,
                "regions": regions,
                "door_line": door_line,
                "settings": settings,
            },
        )

    v1_zones = _v2_regions_to_v1_zones(regions)
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Video acilamadi: {video_path}")

    src_fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
    if not math.isfinite(src_fps) or src_fps <= 0.1:
        src_fps = 25.0
    total_src_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    video_duration_sec = (float(total_src_frames) / src_fps) if total_src_frames > 0 else 0.0

    # V3.6 Long-Video Engine: ZERO 320-frame truncation! Covers 100% of 1-hour+ videos with true timestamps.
    scan_mode = str(settings.get("video_scan_mode") or "full").strip().lower()
    req_fps = float(settings.get("analysis_fps") or 0.0)
    is_long_video = video_duration_sec > 120.0

    if req_fps > 0.0:
        target_fps = max(0.25, min(30.0, req_fps))
        stride = max(1, int(round(src_fps / target_fps)))
    elif is_long_video:
        # Mode-selectable full-duration sampling for 1-hour+ recordings (never cuts at 42s!)
        mode_fps = {"fast": 0.5, "full": 1.0, "balanced": 1.5}.get(scan_mode, 1.0)
        stride = max(1, int(round(src_fps / mode_fps)))
    else:
        stride = 2

    eff_fps = max(0.25, src_fps / float(stride))
    target_samples = (
        max(1, (total_src_frames + stride - 1) // stride)
        if total_src_frames > 0
        else 3600
    )
    # For long videos (>600 sampled frames), write a crisp ~450-frame timelapse MP4 (~20 MB)
    # while running full CV analytics on 100% of sampled frames across the entire duration!
    write_every = max(1, target_samples // 450) if target_samples > 600 else 1
    out_video_fps = 10.0 if write_every > 1 else max(4.0, eff_fps)

    # Inject per-camera persistent Self-Learning memory from SQLite
    run_settings = dict(settings)
    if hasattr(db, "get_camera_memory"):
        cam_mem = db.get_camera_memory(db_path, camera_id)
        if cam_mem:
            run_settings["_camera_memory"] = cam_mem

    raw_out_mp4 = processed_dir / f"tmp_{camera_id}.mp4"
    final_mp4 = processed_dir / f"annotated_{camera_id}.mp4"
    heatmap_png = processed_dir / f"heatmap_{camera_id}.png"
    snapshot_jpg = processed_dir / f"snapshot_{camera_id}.jpg"

    session = FramePipelineSession(
        PipelineConfig(
            camera_id=camera_id,
            camera_name=camera_name,
            zones_cfg=v1_zones,
            mode=profile,
            door_line=door_line,
            eff_fps=eff_fps,
            model_name=model_variant,
            conf_threshold=float(settings.get("conf_threshold", 0.35)),
            kvkk_blur=True,
            draw_sv_heatmap=True,   # Exact v1 Supervision smooth heatmap baked into video!
            draw_hud_overlay=True,  # Exact v1 Clean HUD (zones, tables, queue, door, banner)!
            settings=run_settings,
        )
    )

    writer: cv2.VideoWriter | None = None
    first_snap_saved = False
    timeline_pts: list[dict[str, Any]] = []
    # Short videos: 2 Hz smooth sync; Long videos (>5 min): 1-minute bucketed timeline (never loses early hours!)
    use_minute_buckets = video_duration_sec > 300.0
    minute_buckets: dict[int, list[dict[str, Any]]] = {}
    step_interval = max(1, round(eff_fps * 0.5)) if not use_minute_buckets else max(1, round(eff_fps * 5.0))
    t0 = time.perf_counter()
    cancelled = False

    try:
        src_idx = 0
        done = 0
        while done < target_samples:
            if cancel_event is not None and cancel_event.is_set():
                cancelled = True
                break
            cur_src = src_idx
            src_idx += 1
            if cur_src % stride != 0:
                # Fast grab() skips non-sampled frames ~10x faster than full H.264 decode!
                if not cap.grab():
                    break
                continue
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            # True wall-clock timestamp from source video (1-hour video reads 60:00, never 42s!)
            t_sec = round(float(cur_src) / src_fps, 1)
            record_tl = (done % step_interval == 0) or (done == 0)
            step = session.process_frame(frame, done, record_timeline=record_tl, timeline_label=_fmt_hms(t_sec))
            if not first_snap_saved:
                cv2.imwrite(str(snapshot_jpg), step.annotated_frame, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
                first_snap_saved = True
            if (done % write_every == 0) or (done == 0):
                if writer is None:
                    writer = cv2.VideoWriter(
                        str(raw_out_mp4),
                        cv2.VideoWriter_fourcc(*"mp4v"),
                        out_video_fps,
                        (session.target_w, session.target_h),
                    )
                writer.write(step.annotated_frame)
            if record_tl:
                pt = _extract_timeline_point(session, step, t_sec)
                if use_minute_buckets:
                    minute_buckets.setdefault(int(t_sec // 60), []).append(pt)
                else:
                    timeline_pts.append(pt)
            done += 1
            if progress_cb:
                progress_cb(done, target_samples, time.perf_counter() - t0)
    finally:
        cap.release()
        if writer is not None:
            writer.release()

    if use_minute_buckets and minute_buckets:
        for m_idx in sorted(minute_buckets.keys()):
            pts_m = minute_buckets[m_idx]
            peak_pt = max(pts_m, key=lambda x: (x.get("total_people", 0), x.get("queue_len", 0)))
            avg_p = round(sum(x.get("total_people", 0) for x in pts_m) / len(pts_m), 1)
            bucket_pt = dict(peak_pt)
            bucket_pt["sec"] = float(m_idx * 60)
            bucket_pt["time_label"] = _fmt_hms(float(m_idx * 60))
            bucket_pt["avg_people_min"] = avg_p
            timeline_pts.append(bucket_pt)

    if cancelled:
        for p in (raw_out_mp4, final_mp4, heatmap_png, snapshot_jpg):
            if p.exists():
                p.unlink(missing_ok=True)
        if delete_raw_on_cancel:
            if video_path.exists():
                video_path.unlink(missing_ok=True)
            db.delete_camera(db_path, camera_id)
        raise InterruptedError("Islem kullanici tarafindan iptal edildi.")

    if session.processed_frames == 0:
        raise RuntimeError(f"Videodan gecerli kare okunamadi: {video_path}")

    # Re-encode to browser-playable H.264 MP4 with v1's baked OpenCV KVKK GaussianBlur!
    try:
        if raw_out_mp4.exists():
            reencode_h264(raw_out_mp4, final_mp4)
    finally:
        if raw_out_mp4.exists():
            raw_out_mp4.unlink(missing_ok=True)

    elapsed = max(0.01, time.perf_counter() - t0)
    if sensor_hub is not None:
        sensor_hub.update_observed_fps(session.processed_frames / elapsed)

    v1_payload = session.build_payload(
        source_video=video_path.name,
        annotated_video=f"/media/{final_mp4.name}",
        heatmap_path=heatmap_png,
        source_frames=total_src_frames,
    )

    pos_txs = db.query_pos_transactions(db_path, camera_id)
    pos_sum = summarize_pos(pos_txs, int(v1_payload["kpis"]["unique_visitors"]), False)
    pos_rev = pos_sum["total_revenue_try"] if pos_sum["source"] == "csv" else None

    video_url = f"/media/{final_mp4.name}" if final_mp4.exists() else f"/media/raw/{video_path.name}"
    snap = _adapt_payload_to_snapshot(
        v1_payload,
        profile=profile,
        source_type="video",
        has_source_video=True,
        video_url=video_url,
        snapshot_url=f"/media/{snapshot_jpg.name}",
        extra_timeline=timeline_pts,
        pos_source=pos_sum["source"],
        pos_revenue_try=pos_rev,
        active_pos_hours=pos_sum["active_hours"],
        sensor_hub=sensor_hub,
    )
    db.save_snapshot(db_path, snap)

    # Persist Self-Learning memory, multi-run analysis history, and alerts history in SQLite
    dq_peak = int(((snap.get("market") or {}).get("dynamic_queue") or {}).get("peak_queue_length", 0))
    learned_mem = session.self_learner.finalize_run(
        peak_occupancy=int(snap.get("peak_occupancy", 0)),
        peak_queue=dq_peak,
    )
    snap["video_duration_sec"] = round(video_duration_sec, 1)
    snap["video_scan_mode"] = scan_mode
    snap["self_learning"] = learned_mem
    if session.self_learner.session_alerts:
        snap.setdefault("alerts", []).extend(session.self_learner.session_alerts)
    db.save_snapshot(db_path, snap)
    if hasattr(db, "save_camera_memory"):
        db.save_camera_memory(db_path, camera_id, learned_mem)
    if hasattr(db, "insert_analysis_history"):
        dc_s = snap.get("door_counter") or {}
        db.insert_analysis_history(
            db_path,
            {
                "camera_id": camera_id,
                "camera_name": camera_name,
                "profile": profile,
                "video_duration_sec": round(video_duration_sec, 1),
                "scan_mode": scan_mode,
                "processed_frames": int(snap.get("processed_frames", 0)),
                "unique_visitors": int(snap.get("unique_visitors", 0)),
                "peak_occupancy": int(snap.get("peak_occupancy", 0)),
                "avg_dwell_sec": float(snap.get("avg_dwell_sec", 0.0)),
                "peak_queue": dq_peak,
                "door_entries": int(dc_s.get("fused_entries", 0)),
                "door_exits": int(dc_s.get("fused_exits", 0)),
            },
        )
    if hasattr(db, "insert_alerts_history"):
        all_alerts = list(snap.get("alerts") or []) + list(session.alerts or [])
        db.insert_alerts_history(db_path, camera_id, all_alerts)

    return snap


def _extract_timeline_point(session: FramePipelineSession, step: Any, t_sec: float) -> dict[str, Any]:
    footpoints: list[list[float]] = list(getattr(step, "footpoints_norm", None) or [])
    head_boxes: list[list[float]] = list(getattr(step, "head_boxes_norm", None) or [])
    region_counts: dict[str, int] = {
        str(k): int(v) for k, v in (getattr(step, "zone_counts", None) or {}).items()
    }
    table_states: dict[str, str] = {
        str(k): str(v) for k, v in (getattr(step, "table_statuses", None) or {}).items()
    }
    tables_occ = sum(1 for st in table_states.values() if st == "occupied")

    chains: list[list[list[float]]] = []
    if session.dynamic_queue is not None:
        dq_sum = session.dynamic_queue.build_summary()
        chains = dq_sum.get("active_chains_norm") or []

    dq_len = int(getattr(step, "dynamic_queue_count", 0))
    door_entries = int(getattr(step, "door_entries", 0))
    door_exits = int(getattr(step, "door_exits", 0))
    total_people = int(getattr(step, "current_people", len(footpoints)))
    seated_count = int(getattr(step, "seated_count", 0))
    standing_count = int(getattr(step, "standing_count", 0))

    return {
        "sec": round(t_sec, 2),
        "label": _fmt_hms(t_sec),
        "total_people": total_people,
        "queue_len": dq_len,
        "tables_occupied": tables_occ,
        "door_entries": door_entries,
        "door_exits": door_exits,
        "seated_count": seated_count,
        "standing_count": standing_count,
        "region_counts": region_counts,
        "table_states": table_states,
        "footpoints": footpoints,
        "head_boxes": head_boxes,
        "queue_chains": chains,
    }


def run_single_image_analysis_v3(
    *,
    db_path: Path,
    processed_dir: Path,
    image_bgr: np.ndarray,
    camera_id: str,
    camera_name: str,
    profile: str,
    source_name: str = "instant_frame.jpg",
    sensor_hub: Any = None,
) -> dict[str, Any]:
    """Zero-lag single-frame / instant photo analysis (RF-DETR + Regional SAHI + COCO-17 Pose + Homography)."""
    processed_dir.mkdir(parents=True, exist_ok=True)
    layout = db.get_layout(db_path, camera_id)
    settings = dict((layout or {}).get("settings") or db.default_settings())
    regions = list((layout or {}).get("regions") or [])
    door_line = (layout or {}).get("door_line")

    if not regions:
        regions = _v1_zones_to_v2_regions(
            DEFAULT_CAFE_ZONES if profile == "cafe" else DEFAULT_ZONES
        )
        db.save_layout(
            db_path,
            {
                "camera_id": camera_id,
                "camera_name": camera_name,
                "profile": profile,
                "regions": regions,
                "door_line": door_line,
                "settings": settings,
            },
        )

    v1_zones = _v2_regions_to_v1_zones(regions)
    model_variant = str(settings.get("model_variant") or get_default_rfdetr_variant())
    t0 = time.perf_counter()

    session = FramePipelineSession(
        PipelineConfig(
            camera_id=camera_id,
            camera_name=camera_name,
            zones_cfg=v1_zones,
            mode=profile,
            door_line=door_line,
            eff_fps=4.0,
            model_name=model_variant,
            conf_threshold=float(settings.get("conf_threshold", 0.28)),
            kvkk_blur=True,
            draw_sv_heatmap=True,
            draw_hud_overlay=True,
            settings=settings,
        )
    )
    step = session.process_frame(image_bgr, 0, record_timeline=True, instant_mode=True)
    elapsed = max(0.01, time.perf_counter() - t0)
    if sensor_hub is not None:
        sensor_hub.update_observed_fps(1.0 / elapsed)

    snapshot_jpg = processed_dir / f"snapshot_{camera_id}.jpg"
    heatmap_png = processed_dir / f"heatmap_{camera_id}.png"
    cv2.imwrite(str(snapshot_jpg), step.annotated_frame, [int(cv2.IMWRITE_JPEG_QUALITY), 88])

    v1_payload = session.build_payload(
        source_video=source_name,
        annotated_video="",
        heatmap_path=heatmap_png,
        source_frames=1,
    )
    tl_pt = _extract_timeline_point(session, step, 0.0)
    pos_txs = db.query_pos_transactions(db_path, camera_id)
    pos_sum = summarize_pos(pos_txs, int(v1_payload["kpis"]["unique_visitors"]), False)
    pos_rev = pos_sum["total_revenue_try"] if pos_sum["source"] == "csv" else None

    snap = _adapt_payload_to_snapshot(
        v1_payload,
        profile=profile,
        source_type="snapshot",
        has_source_video=False,
        video_url=None,
        snapshot_url=f"/media/{snapshot_jpg.name}",
        extra_timeline=[tl_pt],
        pos_source=pos_sum["source"],
        pos_revenue_try=pos_rev,
        active_pos_hours=pos_sum["active_hours"],
    )
    db.save_snapshot(db_path, snap)

    # Persist Self-Learning memory, multi-run analysis history, and alerts history in SQLite
    dq_peak = int(((snap.get("market") or {}).get("dynamic_queue") or {}).get("peak_queue_length", 0))
    learned_mem = session.self_learner.finalize_run(
        peak_occupancy=int(snap.get("peak_occupancy", 0)),
        peak_queue=dq_peak,
    )
    snap["video_duration_sec"] = round(video_duration_sec, 1)
    snap["video_scan_mode"] = scan_mode
    snap["self_learning"] = learned_mem
    if session.self_learner.session_alerts:
        snap.setdefault("alerts", []).extend(session.self_learner.session_alerts)
    db.save_snapshot(db_path, snap)
    if hasattr(db, "save_camera_memory"):
        db.save_camera_memory(db_path, camera_id, learned_mem)
    if hasattr(db, "insert_analysis_history"):
        dc_s = snap.get("door_counter") or {}
        db.insert_analysis_history(
            db_path,
            {
                "camera_id": camera_id,
                "camera_name": camera_name,
                "profile": profile,
                "video_duration_sec": round(video_duration_sec, 1),
                "scan_mode": scan_mode,
                "processed_frames": int(snap.get("processed_frames", 0)),
                "unique_visitors": int(snap.get("unique_visitors", 0)),
                "peak_occupancy": int(snap.get("peak_occupancy", 0)),
                "avg_dwell_sec": float(snap.get("avg_dwell_sec", 0.0)),
                "peak_queue": dq_peak,
                "door_entries": int(dc_s.get("fused_entries", 0)),
                "door_exits": int(dc_s.get("fused_exits", 0)),
            },
        )
    if hasattr(db, "insert_alerts_history"):
        all_alerts = list(snap.get("alerts") or []) + list(session.alerts or [])
        db.insert_alerts_history(db_path, camera_id, all_alerts)

    return snap


def detect_heads_on_jpeg(detector: RFDetrDetector, jpg_bytes: bytes) -> list[list[float]]:
    arr = np.frombuffer(jpg_bytes, dtype=np.uint8)
    frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if frame is None or frame.size == 0:
        return []
    fh, fw = frame.shape[:2]
    xyxy, _conf, cls_ids = detector.detect(frame, threshold=0.28)
    heads: list[list[float]] = []
    for box, cid in zip(xyxy, cls_ids):
        if int(cid) != 0:
            continue
        x1, y1, x2, y2 = float(box[0]), float(box[1]), float(box[2]), float(box[3])
        bw_n = max(0.01, (x2 - x1) / fw)
        bh_n = max(0.01, (y2 - y1) / fh)
        cx_n = ((x1 + x2) * 0.5) / fw
        y1_n = y1 / fh
        hw = max(0.022, min(0.075, bw_n * 0.44))
        hh = max(0.032, min(0.105, bh_n * 0.24))
        heads.append(
            [
                round(max(0.0, cx_n - hw * 0.5), 3),
                round(max(0.0, y1_n), 3),
                round(min(1.0, cx_n + hw * 0.5), 3),
                round(min(1.0, y1_n + hh), 3),
            ]
        )
    return heads


def seed_demo_scenario(db_path: Path, processed_dir: Path, profile: str) -> dict[str, Any]:
    """Create a clean instant demo snapshot so the dashboard loads immediately on first launch."""
    cam_id = "cafe_demo_floor" if profile == "cafe" else "market_demo_floor"
    cam_name = "Kafe Merkez Salon (Demo)" if profile == "cafe" else "Market Kasa & Reyon (Demo)"
    zones = DEFAULT_CAFE_ZONES if profile == "cafe" else DEFAULT_ZONES
    regions = _v1_zones_to_v2_regions(zones)
    door_line = {
        "enabled": True,
        "name": "Ana Giris Kapisi",
        "start": [0.10, 0.14],
        "end": [0.40, 0.14],
        "in_direction": "left",
        "color_hex": "#4F5D8A",
    }
    db.save_layout(
        db_path,
        {
            "camera_id": cam_id,
            "camera_name": cam_name,
            "profile": profile,
            "regions": regions,
            "door_line": door_line,
            "settings": db.default_settings(),
        },
    )
    # Create clean placeholder snapshot & heatmap PNG
    processed_dir.mkdir(parents=True, exist_ok=True)
    snap_path = processed_dir / f"snapshot_{cam_id}.jpg"
    hm_path = processed_dir / f"heatmap_{cam_id}.png"
    bg = np.full((360, 640, 3), 245, dtype=np.uint8)
    cv2.imwrite(str(snap_path), bg)
    cv2.imwrite(str(hm_path), bg)

    timeline = []
    for i in range(12):
        occ = 2 + (i % 3)
        timeline.append(
            {
                "sec": float(i),
                "label": _fmt_hms(i),
                "total_people": occ,
                "queue_len": 1 if profile == "market" else 0,
                "tables_occupied": 1 if profile == "cafe" else 0,
                "door_entries": min(4, i // 2),
                "region_counts": {r["id"]: 1 for r in regions},
                "table_states": {r["id"]: "occupied" for r in regions if r["kind"] == "table"},
                "footpoints": [[0.25, 0.55], [0.68, 0.58]],
                "head_boxes": [[0.23, 0.35, 0.27, 0.43], [0.66, 0.38, 0.70, 0.46]],
                "queue_chains": [],
            }
        )

    snap = {
        "camera_id": cam_id,
        "camera_name": cam_name,
        "profile": profile,
        "source_type": "simulation",
        "has_source_video": False,
        "source_video": "",
        "video_url": None,
        "heatmap_url": f"/media/{hm_path.name}",
        "snapshot_url": f"/media/{snap_path.name}",
        "kvkk_anonymized": True,
        "model_label": "RF-DETR + ByteTrack (Python v3 Engine)",
        "processed_frames": 12,
        "effective_fps": 2.0,
        "unique_visitors": 4,
        "current_occupancy": 2,
        "peak_occupancy": 4,
        "avg_dwell_sec": 12.5,
        "hottest_region": regions[0]["name"] if regions else "-",
        "pos_source": "none",
        "door_counter": {
            "enabled": True,
            "name": "Ana Giris Kapisi",
            "camera_entries": 4,
            "camera_exits": 2,
            "sensor_tof_entries": 0,
            "sensor_tof_exits": 0,
            "fused_entries": 4,
            "fused_exits": 2,
            "net_inside": 2,
        },
        "regions": [
            {
                **r,
                "current_occupancy": 1,
                "unique_visitors": 2,
                "peak_occupancy": 2,
                "avg_dwell_sec": 12.5,
            }
            for r in regions
        ],
        "timeline": timeline,
        "cafe": (
            {
                "tables_total": len(regions),
                "tables_empty": max(0, len(regions) - 1),
                "tables_occupied": 1,
                "tables_needs_cleaning": 0,
                "tables_needs_service": 0,
                "table_occupancy_pct": 50.0,
                "total_turnovers": 1,
                "customer_count": 4,
                "excluded_count": 0,
                "revpash_try": None,
                "next_free_table": None,
                "tables": [
                    {
                        "table_id": r["id"],
                        "name": r["name"],
                        "status": "occupied" if idx == 0 else "empty",
                        "current_customers": 1 if idx == 0 else 0,
                        "customer_count": 2,
                        "turnover_count": 1 if idx == 0 else 0,
                        "current_session_sec": 18.0 if idx == 0 else 0.0,
                        "waiter_wait_sec": 0.0,
                        "needs_service": False,
                        "avg_dwell_sec": 12.5,
                        "occupancy_pct": 50.0 if idx == 0 else 0.0,
                        "heat_score": 0.7 if idx == 0 else 0.0,
                        "sensor_load_grams": None,
                        "waiter_call_active": False,
                        "led_color": "blue" if idx == 0 else "green",
                    }
                    for idx, r in enumerate(regions)
                ],
            }
            if profile == "cafe"
            else None
        ),
        "market": {
            "dynamic_queue": {
                "enabled": True,
                "mode": "dynamic_proximity",
                "current_queue_length": 1 if profile == "market" else 0,
                "peak_queue_length": 2 if profile == "market" else 0,
                "avg_queue_length": 1.0 if profile == "market" else 0.0,
                "avg_wait_sec": 8.0 if profile == "market" else 0.0,
                "max_wait_sec": 14.0 if profile == "market" else 0.0,
                "abandoned_count": 0,
                "recommended_open_checkouts": 1,
                "bottleneck_alert": False,
                "bottleneck_message": "",
                "checkout_anchor": None,
                "active_chains_norm": [],
            },
            "aisles": [
                {
                    "region_id": r["id"],
                    "name": r["name"],
                    "category": r["category"],
                    "total_visitors": 2,
                    "engaged_visitors": 2,
                    "transit_visitors": 0,
                    "engagement_rate_pct": 100.0,
                    "avg_dwell_sec": 12.5,
                }
                for r in regions
                if r["kind"] == "aisle"
            ],
        },
        "alerts": [
            {
                "severity": "info",
                "category": "KVKK 6698",
                "title": "Cihaz Uzerinde Yuz Anonimlestirme Aktif",
                "detail": "OpenCV GaussianBlur tum karelerde bas/yuz bolgesini anlik maskeler.",
                "timestamp_label": "00:00",
            }
        ],
        "updated_at": datetime.now(UTC).isoformat(),
    }
    db.save_snapshot(db_path, snap)

    # Persist Self-Learning memory, multi-run analysis history, and alerts history in SQLite
    dq_peak = int(((snap.get("market") or {}).get("dynamic_queue") or {}).get("peak_queue_length", 0))
    learned_mem = session.self_learner.finalize_run(
        peak_occupancy=int(snap.get("peak_occupancy", 0)),
        peak_queue=dq_peak,
    )
    snap["video_duration_sec"] = round(video_duration_sec, 1)
    snap["video_scan_mode"] = scan_mode
    snap["self_learning"] = learned_mem
    if session.self_learner.session_alerts:
        snap.setdefault("alerts", []).extend(session.self_learner.session_alerts)
    db.save_snapshot(db_path, snap)
    if hasattr(db, "save_camera_memory"):
        db.save_camera_memory(db_path, camera_id, learned_mem)
    if hasattr(db, "insert_analysis_history"):
        dc_s = snap.get("door_counter") or {}
        db.insert_analysis_history(
            db_path,
            {
                "camera_id": camera_id,
                "camera_name": camera_name,
                "profile": profile,
                "video_duration_sec": round(video_duration_sec, 1),
                "scan_mode": scan_mode,
                "processed_frames": int(snap.get("processed_frames", 0)),
                "unique_visitors": int(snap.get("unique_visitors", 0)),
                "peak_occupancy": int(snap.get("peak_occupancy", 0)),
                "avg_dwell_sec": float(snap.get("avg_dwell_sec", 0.0)),
                "peak_queue": dq_peak,
                "door_entries": int(dc_s.get("fused_entries", 0)),
                "door_exits": int(dc_s.get("fused_exits", 0)),
            },
        )
    if hasattr(db, "insert_alerts_history"):
        all_alerts = list(snap.get("alerts") or []) + list(session.alerts or [])
        db.insert_alerts_history(db_path, camera_id, all_alerts)

    return snap
