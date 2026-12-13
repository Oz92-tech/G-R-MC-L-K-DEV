"""3-Level KVKK-Safe Self-Learning Engine for Retail Vision AI v3.6.

Level 1 — Online Self-Calibration (Zero-Training, Persistent SQLite Camera Memory):
  - Learns persistent static false-positive coordinates (reflections, mannequins, posters) per camera.
  - Learns hourly normal occupancy & queue EMA baselines and flags real anomalies.
Level 2 — Active Learning Hard-Example Collector (KVKK Head-Blurred):
  - Captures uncertain RF-DETR boxes (0.22..0.40) cross-verified by RTMPose / OSNet into
    `data/self_learning/{camera_id}/` (images + YOLO labels + metadata) for local RTX 5060 fine-tuning.
Level 3 — Automatic Staff / Waiter Behavior Learner:
  - Identifies roaming standing staff visiting >=3 distinct tables without sitting (`seated_frames == 0`)
    using persistent OSNet canonical track IDs.
"""

from __future__ import annotations

import json
import math
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from cv_engine.privacy import blur_person_heads


class SelfLearningEngine:
    """Per-camera adaptive memory, KVKK-safe active learning collector, and auto-staff learner."""

    def __init__(
        self,
        camera_id: str,
        memory: dict[str, Any] | None = None,
        *,
        dataset_root: Path | None = None,
        max_hard_examples: int = 250,
    ) -> None:
        self.camera_id = camera_id
        self.dataset_dir = (
            (dataset_root / camera_id)
            if dataset_root is not None
            else (Path(__file__).resolve().parent.parent / "data" / "self_learning" / camera_id)
        )
        self.max_hard_examples = max(10, int(max_hard_examples))

        mem = dict(memory or {})
        self.static_fp_points: list[list[float]] = [
            [float(p[0]), float(p[1])]
            for p in (mem.get("static_fp_points") or [])
            if isinstance(p, (list, tuple)) and len(p) == 2
        ]
        self.hourly_baselines: dict[str, dict[str, float]] = dict(mem.get("hourly_baselines") or {})
        self.runs_learned: int = int(mem.get("runs_learned", 0))
        self.hard_examples_saved_total: int = int(mem.get("hard_examples_saved_total", 0))

        # Per-session runtime state
        self._hard_saved_this_run = 0
        self._last_hard_frame = -999
        self._anomaly_emitted = False
        self.session_alerts: list[dict[str, Any]] = []

        # Level 3: Auto-Staff behavior state
        self._track_tables_visited: dict[int, set[str]] = defaultdict(set)
        self._track_seated_frames: dict[int, int] = defaultdict(int)
        self._track_standing_frames: dict[int, int] = defaultdict(int)
        self.auto_staff_ids: set[int] = set()

    def is_known_static_fp(self, cx_norm: float, cy_norm: float, radius: float = 0.035) -> bool:
        """Return True if normalized center matches a persistently learned static reflection/mannequin."""
        for px, py in self.static_fp_points:
            if math.hypot(cx_norm - px, cy_norm - py) <= radius:
                return True
        return False

    def record_static_fp(self, cx_norm: float, cy_norm: float) -> None:
        """Persist a newly confirmed frozen ghost coordinate into per-camera memory."""
        if not self.is_known_static_fp(cx_norm, cy_norm, radius=0.04):
            self.static_fp_points.append([round(cx_norm, 4), round(cy_norm, 4)])
            if len(self.static_fp_points) > 40:
                del self.static_fp_points[:-40]

    def update_staff_behavior(
        self,
        track_ids: np.ndarray,
        boxes: np.ndarray,
        poses_by_tid: dict[int, Any],
        table_polygons: list[tuple[str, np.ndarray]],
    ) -> set[int]:
        """Level 3: Learn roaming waiters/staff visiting >=3 distinct tables while never sitting."""
        if len(track_ids) == 0 or not table_polygons:
            return self.auto_staff_ids

        for box, raw_tid in zip(boxes, track_ids):
            tid = int(raw_tid)
            pose = poses_by_tid.get(tid)
            posture = getattr(pose, "posture", None) if pose is not None else None
            if posture == "seated":
                self._track_seated_frames[tid] += 1
                self.auto_staff_ids.discard(tid)
                continue
            self._track_standing_frames[tid] += 1

            cx = 0.5 * float(box[0] + box[2])
            cy = float(box[3]) - 0.12 * max(1.0, float(box[3] - box[1]))
            for zid, poly in table_polygons:
                # Within 22px proximity of a table while standing/moving -> service visit
                dist = float(cv2.pointPolygonTest(poly, (cx, cy), True))
                if dist >= -22.0:
                    self._track_tables_visited[tid].add(zid)

            if (
                len(self._track_tables_visited[tid]) >= 3
                and self._track_seated_frames[tid] == 0
                and self._track_standing_frames[tid] >= 18
            ):
                self.auto_staff_ids.add(tid)

        return self.auto_staff_ids

    def maybe_collect_hard_example(
        self,
        frame_bgr: np.ndarray,
        frame_idx: int,
        boxes: np.ndarray,
        confs: np.ndarray | None,
        poses_by_tid: dict[int, Any],
        track_ids: np.ndarray,
    ) -> bool:
        """Level 2: Save KVKK head-blurred hard/uncertain frames cross-verified by RTMPose."""
        if self._hard_saved_this_run >= 15 or self.hard_examples_saved_total >= self.max_hard_examples:
            return False
        if (frame_idx - self._last_hard_frame) < 20 or len(boxes) == 0:
            return False

        h, w = frame_bgr.shape[:2]
        if h <= 0 or w <= 0:
            return False

        # Trigger when any tracked person is either uncertain-conf (0.22..0.42) or occluded/small yet verified by Pose
        has_hard = False
        for i, raw_tid in enumerate(track_ids):
            tid = int(raw_tid)
            pose = poses_by_tid.get(tid)
            if pose is None:
                continue
            conf_val = float(confs[i]) if (confs is not None and i < len(confs)) else 0.35
            bw = float(boxes[i][2] - boxes[i][0])
            bh = float(boxes[i][3] - boxes[i][1])
            is_small = (bw * bh) / float(w * h) < 0.015
            if (0.22 <= conf_val <= 0.42) or is_small:
                has_hard = True
                break

        if not has_hard:
            return False

        img_dir = self.dataset_dir / "images"
        lbl_dir = self.dataset_dir / "labels"
        img_dir.mkdir(parents=True, exist_ok=True)
        lbl_dir.mkdir(parents=True, exist_ok=True)

        ts_tag = datetime.now(UTC).strftime("%Y%m%d_%H%M%S")
        stem = f"{self.camera_id}_{ts_tag}_f{frame_idx:05d}"
        # Always apply KVKK Gaussian head blur before persisting any training sample!
        safe_frame = blur_person_heads(frame_bgr.copy(), boxes)
        cv2.imwrite(str(img_dir / f"{stem}.jpg"), safe_frame, [int(cv2.IMWRITE_JPEG_QUALITY), 88])

        yolo_lines: list[str] = []
        for b in boxes:
            x1 = max(0.0, min(float(w), float(b[0])))
            y1 = max(0.0, min(float(h), float(b[1])))
            x2 = max(x1 + 1.0, min(float(w), float(b[2])))
            y2 = max(y1 + 1.0, min(float(h), float(b[3])))
            cx = ((x1 + x2) * 0.5) / float(w)
            cy = ((y1 + y2) * 0.5) / float(h)
            nw = (x2 - x1) / float(w)
            nh = (y2 - y1) / float(h)
            yolo_lines.append(f"0 {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}")
        (lbl_dir / f"{stem}.txt").write_text("\n".join(yolo_lines) + "\n", encoding="utf-8")

        self._last_hard_frame = frame_idx
        self._hard_saved_this_run += 1
        self.hard_examples_saved_total += 1
        return True

    def finalize_run(
        self,
        *,
        peak_occupancy: int,
        peak_queue: int,
        hour_bucket: str | None = None,
    ) -> dict[str, Any]:
        """Level 1: Update persistent hourly EMA baseline and detect crowd/queue anomalies."""
        hb = hour_bucket or datetime.now().strftime("%H:00")
        prev = self.hourly_baselines.get(hb)
        anomaly: dict[str, Any] | None = None

        if prev is not None and prev.get("samples", 0) >= 1:
            base_peak = float(prev.get("peak_occ_ema", peak_occupancy))
            base_q = float(prev.get("peak_queue_ema", peak_queue))
            if not self._anomaly_emitted and peak_occupancy >= max(5, round(base_peak * 1.45)):
                self._anomaly_emitted = True
                anomaly = {
                    "severity": "warning",
                    "category": "Kendi Kendine Ogrenen Anomali",
                    "title": f"Saat {hb} Normalin Ustunde Yogunluk ({peak_occupancy} kisi)",
                    "detail": f"Ogrenilen normal saatlik ortalama {base_peak:.1f} kisi iken {peak_occupancy} kisi olculdu.",
                    "timestamp_label": hb,
                }
                self.session_alerts.append(anomaly)
            new_peak = 0.72 * base_peak + 0.28 * float(peak_occupancy)
            new_q = 0.72 * base_q + 0.28 * float(peak_queue)
            samples = int(prev.get("samples", 1)) + 1
        else:
            new_peak = float(peak_occupancy)
            new_q = float(peak_queue)
            samples = 1

        self.hourly_baselines[hb] = {
            "peak_occ_ema": round(new_peak, 2),
            "peak_queue_ema": round(new_q, 2),
            "samples": samples,
        }
        self.runs_learned += 1
        return self.export_memory()

    def export_memory(self) -> dict[str, Any]:
        return {
            "camera_id": self.camera_id,
            "runs_learned": self.runs_learned,
            "static_fp_points": self.static_fp_points,
            "hourly_baselines": self.hourly_baselines,
            "hard_examples_saved_total": self.hard_examples_saved_total,
            "hard_examples_this_run": self._hard_saved_this_run,
            "auto_staff_detected_count": len(self.auto_staff_ids),
            "updated_at": datetime.now(UTC).isoformat(),
        }


def summarize_self_learning_datasets(root: Path | None = None) -> dict[str, Any]:
    """Inspect local KVKK-safe collected active-learning datasets across all cameras."""
    base = root if root is not None else (Path(__file__).resolve().parent.parent / "data" / "self_learning")
    cameras: list[dict[str, Any]] = []
    total_images = 0
    if base.exists():
        for cam_dir in sorted(base.iterdir()):
            if not cam_dir.is_dir():
                continue
            img_dir = cam_dir / "images"
            imgs = list(img_dir.glob("*.jpg")) if img_dir.exists() else []
            total_images += len(imgs)
            cameras.append(
                {
                    "camera_id": cam_dir.name,
                    "collected_samples": len(imgs),
                    "ready_for_finetune": len(imgs) >= 30,
                    "dataset_path": str(cam_dir),
                }
            )
    return {
        "dataset_root": str(base),
        "total_collected_samples": total_images,
        "kvkk_blurred": True,
        "cameras": cameras,
        "finetune_command": ".venv\\Scripts\\python.exe scripts/finetune_rfdetr.py --epochs 5",
    }
