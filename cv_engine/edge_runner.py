"""Standalone Edge AI CLI runner for Retail Vision AI (zero FastAPI / SQLite dependency).

Designed to run independently on Edge hardware (Jetson Orin Nano, Raspberry Pi 5, industrial PC)
consuming a local MP4, USB webcam index, or RTSP IP camera stream, applying KVKK 6698 head blur
on-device, and emitting JSON analytics + hardware telemetry (FPS, latency) locally or via HTTP webhook.

Example:
    python -m cv_engine.edge_runner --source rtsp://192.168.1.50:554/stream --camera-id edge_cam_1 --mode cafe
    python -m cv_engine.edge_runner --source data/raw/sample.mp4 --camera-id edge_test --output-dir ./edge_out
"""

from __future__ import annotations

import argparse
import json
import time
import urllib.request
from pathlib import Path
from typing import Any

import cv2

from cv_engine.pipeline_core import (
    DEFAULT_CAFE_ZONES,
    DEFAULT_ZONES,
    FramePipelineSession,
    PipelineConfig,
)


def _open_source(source: str) -> cv2.VideoCapture:
    if source.isdigit():
        return cv2.VideoCapture(int(source))
    return cv2.VideoCapture(source)


def _post_webhook(url: str, payload: dict[str, Any], timeout: float = 5.0) -> bool:
    try:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        req = urllib.request.Request(
            url,
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            resp.read(0)
        return True
    except (OSError, ValueError):
        return False


def run_edge_node(
    *,
    source: str,
    camera_id: str,
    camera_name: str,
    mode: str = "cafe",
    zones_path: Path | None = None,
    output_dir: Path = Path("edge_output"),
    max_frames: int = 300,
    frame_stride: int = 2,
    rfdetr_variant: str = "nano",
    conf_threshold: float = 0.35,
    kvkk_blur: bool = True,
    webhook_url: str | None = None,
) -> dict[str, Any]:
    """Run standalone CV analytics on an Edge node without backend/DB dependencies."""
    output_dir.mkdir(parents=True, exist_ok=True)
    zones_cfg: list[dict[str, Any]]
    door_line: dict[str, Any] | None = None
    settings: dict[str, Any] = {
        "rfdetr_variant": rfdetr_variant,
        "conf_threshold": conf_threshold,
    }

    if zones_path is not None and zones_path.exists():
        loaded = json.loads(zones_path.read_text(encoding="utf-8"))
        zones_cfg = list(loaded.get("zones") or [])
        door_line = loaded.get("door_line")
        if isinstance(loaded.get("settings"), dict):
            settings.update(loaded["settings"])
    else:
        zones_cfg = DEFAULT_CAFE_ZONES if mode == "cafe" else DEFAULT_ZONES

    cap = _open_source(source)
    if not cap.isOpened():
        raise RuntimeError(f"Edge video/kamera kaynagi acilamadi: {source}")

    src_fps = cap.get(cv2.CAP_PROP_FPS) or 20.0
    eff_fps = max(2.0, src_fps / float(max(1, frame_stride)))

    session = FramePipelineSession(
        PipelineConfig(
            camera_id=camera_id,
            camera_name=camera_name,
            zones_cfg=zones_cfg,
            mode=mode,
            door_line=door_line,
            eff_fps=eff_fps,
            conf_threshold=conf_threshold,
            kvkk_blur=kvkk_blur,
            draw_sv_heatmap=False,
            settings=settings,
        )
    )

    step_latencies_ms: list[float] = []
    src_idx = 0
    step_interval = max(1, round(eff_fps))
    t_start = time.perf_counter()

    try:
        while True:
            ret, frame = cap.read()
            if not ret or frame is None:
                break
            src_idx += 1
            if (src_idx - 1) % max(1, frame_stride) != 0:
                continue
            if max_frames > 0 and session.processed_frames >= max_frames:
                break

            frame_idx = session.processed_frames
            t0 = time.perf_counter()
            session.process_frame(
                frame,
                frame_idx,
                record_timeline=(frame_idx % step_interval == 0),
                track_real_hour=True,
            )
            step_latencies_ms.append((time.perf_counter() - t0) * 1000.0)
    finally:
        cap.release()

    total_elapsed = max(1e-6, time.perf_counter() - t_start)
    heatmap_path = output_dir / f"heatmap_{camera_id}.png"
    payload = session.build_payload(
        source_video=f"edge:{source}",
        annotated_video="",
        heatmap_path=heatmap_path,
        source_frames=src_idx,
        pos_transactions=[],
    )
    avg_ms = (
        round(sum(step_latencies_ms) / len(step_latencies_ms), 2) if step_latencies_ms else 0.0
    )
    payload["edge_telemetry"] = {
        "standalone_mode": True,
        "device": session.device,
        "rfdetr_variant": rfdetr_variant,
        "frames_processed": session.processed_frames,
        "elapsed_sec": round(total_elapsed, 2),
        "effective_fps": round(session.processed_frames / total_elapsed, 2),
        "avg_inference_ms": avg_ms,
        "kvkk_on_device_blur": kvkk_blur,
    }

    json_path = output_dir / f"{camera_id}_edge_analytics.json"
    json_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    if webhook_url:
        payload["edge_telemetry"]["webhook_delivered"] = _post_webhook(webhook_url, payload)

    return payload


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Retail Vision AI — Standalone Edge AI Node (Zero Backend Dependency)"
    )
    parser.add_argument("--source", required=True, help="MP4 path, RTSP URL, or webcam index (0)")
    parser.add_argument("--camera-id", default="edge_cam_1")
    parser.add_argument("--camera-name", default="Edge Kamera 1")
    parser.add_argument("--mode", choices=("cafe", "market"), default="cafe")
    parser.add_argument("--zones", type=Path, default=None, help="Optional JSON file with zones/door_line")
    parser.add_argument("--output-dir", type=Path, default=Path("edge_output"))
    parser.add_argument("--max-frames", type=int, default=200, help="0 = run until stream ends")
    parser.add_argument("--stride", type=int, default=2)
    parser.add_argument("--variant", choices=("nano", "small", "medium"), default="nano")
    parser.add_argument("--conf", type=float, default=0.35)
    parser.add_argument("--no-kvkk-blur", action="store_true")
    parser.add_argument("--webhook-url", default=None, help="Optional HTTP endpoint to POST JSON telemetry")
    args = parser.parse_args()

    result = run_edge_node(
        source=args.source,
        camera_id=args.camera_id,
        camera_name=args.camera_name,
        mode=args.mode,
        zones_path=args.zones,
        output_dir=args.output_dir,
        max_frames=args.max_frames,
        frame_stride=args.stride,
        rfdetr_variant=args.variant,
        conf_threshold=args.conf,
        kvkk_blur=not args.no_kvkk_blur,
        webhook_url=args.webhook_url,
    )
    tel = result["edge_telemetry"]
    print(
        f"[EDGE OK] camera={args.camera_id} frames={tel['frames_processed']} "
        f"fps={tel['effective_fps']} latency={tel['avg_inference_ms']}ms device={tel['device']}"
    )


if __name__ == "__main__":
    main()
