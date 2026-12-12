"""Offline V2 video analytics entry point powered by cv_engine.pipeline_core (RF-DETR + ByteTrack)."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import cv2
import imageio_ffmpeg

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from cv_engine.cafe_mode import normalize_zone_type
from cv_engine.pipeline_core import (
    DEFAULT_CAFE_ZONES,
    DEFAULT_ZONES,
    PERSON_CLASS_ID,
    FramePipelineSession,
    PipelineConfig,
    build_pos_fusion_and_hourly,
    hex_to_bgr,
    load_pos_profile,
)

__all__ = [
    "DEFAULT_CAFE_ZONES",
    "DEFAULT_ZONES",
    "PERSON_CLASS_ID",
    "analyze_video",
    "build_pos_fusion_and_hourly",
    "hex_to_bgr",
    "load_pos_profile",
    "reencode_h264",
    "run_all_configured_demos",
]


def reencode_h264(input_mp4: Path, output_mp4: Path) -> None:
    """Convert OpenCV mp4v output to browser-playable H.264 MP4."""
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


def analyze_video(
    video_path: Path,
    camera_id: str,
    camera_name: str,
    zones_cfg: list[dict[str, Any]] | None = None,
    mode: str = "market",
    door_line: dict[str, Any] | None = None,
    model_name: str | None = None,
    max_frames: int = 320,
    frame_stride: int = 2,
    conf_threshold: float = 0.35,
    kvkk_blur: bool = True,
    settings: dict[str, Any] | None = None,
    output_dir: Path | None = None,
    persist_to_db: bool = True,
) -> dict[str, Any]:
    """Run V2 Apache-2.0 CV pipeline on a video file and persist outputs to disk & optional SQLite."""
    resolved_zones = (
        zones_cfg
        if zones_cfg is not None
        else (DEFAULT_CAFE_ZONES if mode == "cafe" else DEFAULT_ZONES)
    )
    out_dir = output_dir if output_dir is not None else (PROJECT_ROOT / "data" / "processed")
    out_dir.mkdir(parents=True, exist_ok=True)

    raw_out_mp4 = out_dir / f"tmp_{camera_id}.mp4"
    final_mp4 = out_dir / f"annotated_{camera_id}.mp4"
    heatmap_png = out_dir / f"heatmap_{camera_id}.png"
    json_out = out_dir / f"{camera_id}_analytics.json"

    cap = cv2.VideoCapture(str(video_path))
    writer: cv2.VideoWriter | None = None
    total_src_frames = 0

    try:
        if not cap.isOpened():
            raise RuntimeError(f"Video acilamadi: {video_path}")

        src_fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_src_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if width <= 0 or height <= 0:
            raise RuntimeError(f"Gecersiz video boyutlari: {width}x{height}")

        eff_fps = max(5.0, src_fps / float(frame_stride))
        session = FramePipelineSession(
            PipelineConfig(
                camera_id=camera_id,
                camera_name=camera_name,
                zones_cfg=resolved_zones,
                mode=mode,
                door_line=door_line,
                eff_fps=eff_fps,
                model_name=model_name,
                conf_threshold=conf_threshold,
                kvkk_blur=kvkk_blur,
                draw_sv_heatmap=True,
                settings=settings,
            )
        )
        step_interval = max(1, round(eff_fps))
        src_frame_idx = 0

        while True:
            ret, frame = cap.read()
            if not ret:
                break
            src_frame_idx += 1
            if (src_frame_idx - 1) % frame_stride != 0:
                continue
            if session.processed_frames >= max_frames:
                break

            frame_idx = session.processed_frames
            step = session.process_frame(
                frame,
                frame_idx,
                record_timeline=(frame_idx % step_interval == 0),
            )
            if writer is None:
                writer = cv2.VideoWriter(
                    str(raw_out_mp4),
                    cv2.VideoWriter_fourcc(*"mp4v"),
                    eff_fps,
                    (session.target_w, session.target_h),
                )
            writer.write(step.annotated_frame)
    finally:
        cap.release()
        if writer is not None:
            writer.release()

    if writer is None or session.processed_frames == 0:
        raise RuntimeError(f"Videodan gecerli kare okunamadi: {video_path}")

    try:
        reencode_h264(raw_out_mp4, final_mp4)
    finally:
        if raw_out_mp4.exists():
            raw_out_mp4.unlink()

    extra_alerts = _build_summary_alerts(session)
    result = session.build_payload(
        source_video=video_path.name,
        annotated_video=f"/media/{final_mp4.name}",
        heatmap_path=heatmap_png,
        source_frames=total_src_frames,
        extra_alerts=extra_alerts,
    )
    json_out.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    if persist_to_db:
        try:
            from backend.database import save_camera_run

            save_camera_run(result)
        except ImportError:
            pass
    return result


def _build_summary_alerts(session: FramePipelineSession) -> list[dict[str, Any]]:
    alerts: list[dict[str, Any]] = []
    non_excl = [
        z
        for z in session._build_zone_stats()
        if normalize_zone_type(z.get("zone_type")) != "exclusion"
    ]
    hottest = (
        max(non_excl, key=lambda z: (z["unique_visitors"], z["avg_dwell_sec"]))
        if non_excl
        else None
    )
    if hottest and hottest["avg_dwell_sec"] >= 4.0:
        alerts.append(
            {
                "severity": "medium",
                "category": "Bolge Ilgi / Firsat",
                "title": f"En yuksek ilgi: {hottest['name']}",
                "detail": (
                    f"{hottest['unique_visitors']} tekil musteri ortalama "
                    f"{hottest['avg_dwell_sec']} sn bekledi."
                ),
                "timestamp_label": "Ozet",
            }
        )
    alerts.append(
        {
            "severity": "info",
            "category": "KVKK 6698 Uyum",
            "title": "Tasarimdan Itibaren Gizlilik (Privacy-by-Design) Aktif",
            "detail": (
                "Tum karelerde bas/yuz bolgesi anlik Gaussian Blur ile maskelendi; "
                "biyometrik veri kaydedilmedi."
            ),
            "timestamp_label": "Sistem",
        }
    )
    return alerts


def run_all_configured_demos() -> None:
    cfg_path = PROJECT_ROOT / "configs" / "zones_config.json"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    for cam_id, cam in cfg["cameras"].items():
        vpath = PROJECT_ROOT / "data" / "raw" / cam["video_file"]
        if not vpath.exists():
            print(f"[ATLANDI] Video bulunamadi: {vpath}")
            continue
        print(f"[ISLENIYOR] {cam_id} ({vpath.name}, mode={cam.get('mode', 'market')})...")
        res = analyze_video(
            video_path=vpath,
            camera_id=cam_id,
            camera_name=cam["name"],
            zones_cfg=cam["zones"],
            mode=cam.get("mode", "market"),
            door_line=cam.get("door_line"),
            max_frames=cam.get("max_frames", 320),
            frame_stride=cam.get("frame_stride", 2),
            settings=cam.get("settings"),
        )
        print(
            f"[TAMAM] {cam_id}: {res['kpis']['unique_visitors']} musteri, "
            f"giren={res['kpis']['door_entries']} cikan={res['kpis']['door_exits']}, "
            f"ort {res['kpis']['avg_dwell_sec']}s dwell"
        )


if __name__ == "__main__":
    run_all_configured_demos()
