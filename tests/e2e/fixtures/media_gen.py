"""Deterministic synthetic media generators for E2E tests (cv2 + numpy)."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import cv2
import numpy as np


def make_valid_mp4(
    path: Path | str,
    frames: int = 15,
    width: int = 320,
    height: int = 240,
    fps: float = 10.0,
    draw_shapes: bool = True,
) -> Path:
    """Create a tiny valid MP4 clip with a moving colored shape."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(out_path), fourcc, float(fps), (int(width), int(height)))
    if not writer.isOpened():
        raise RuntimeError(f"Failed to open cv2.VideoWriter for {out_path}")
    try:
        for idx in range(frames):
            frame = np.full((height, width, 3), 36, dtype=np.uint8)
            cv2.rectangle(frame, (10, 10), (width - 10, height - 10), (70, 80, 95), 2)
            if draw_shapes:
                cx = int(30 + (width - 60) * (idx / max(1, frames - 1)))
                cy = height // 2
                cv2.rectangle(frame, (cx - 18, cy - 35), (cx + 18, cy + 35), (40, 200, 120), -1)
                cv2.circle(frame, (cx, cy - 42), 12, (200, 180, 140), -1)
            writer.write(frame)
    finally:
        writer.release()

    if not out_path.exists() or out_path.stat().st_size == 0:
        raise RuntimeError(f"Generated MP4 is missing or empty: {out_path}")
    return out_path


def make_cafe_scene_mp4(
    path: Path | str,
    frames: int = 30,
    width: int = 640,
    height: int = 480,
    fps: float = 10.0,
    with_people: bool = True,
    with_items: bool = True,
    staff_only: bool = False,
    person_leaves_at_frame: Optional[int] = None,
) -> Path:
    """Create a deterministic synthetic cafe scene MP4 (640x480, 30 frames).

    Layout:
    - Left/top counter: staff region (x: 0.05..0.32, y: 0.10..0.85)
    - Center/right tables: Table 1 (x: 0.36..0.66, y: 0.15..0.85), Table 2 (x: 0.68..0.95, y: 0.15..0.85)
    """
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(out_path), fourcc, float(fps), (int(width), int(height)))
    if not writer.isOpened():
        raise RuntimeError(f"Failed to open cv2.VideoWriter for {out_path}")
    try:
        for idx in range(frames):
            frame = np.full((height, width, 3), 240, dtype=np.uint8)
            # Floor grid texture
            cv2.rectangle(frame, (0, 0), (width, height), (225, 218, 205), -1)
            # Staff counter zone (left)
            cv2.rectangle(frame, (30, 50), (200, 410), (140, 110, 85), -1)
            cv2.putText(frame, "STAFF BAR", (45, 85), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

            # Table 1 (center)
            cv2.rectangle(frame, (240, 120), (410, 340), (165, 130, 95), -1)
            cv2.putText(frame, "TABLE 1", (275, 150), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)

            # Table 2 (right)
            cv2.rectangle(frame, (445, 120), (610, 340), (165, 130, 95), -1)
            cv2.putText(frame, "TABLE 2", (480, 150), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)

            if with_items:
                # Cups / plates on Table 1
                cv2.circle(frame, (315, 220), 14, (245, 245, 250), -1)
                cv2.circle(frame, (315, 220), 9, (60, 40, 30), -1)
                cv2.circle(frame, (355, 255), 18, (250, 250, 250), -1)
                cv2.circle(frame, (355, 255), 10, (90, 140, 210), -1)

            show_customer = with_people and not staff_only
            if person_leaves_at_frame is not None and idx >= person_leaves_at_frame:
                show_customer = False

            if with_people:
                # Moving staff figure in staff zone
                sy = 160 + int(120 * abs(np.sin(idx * 0.2)))
                cv2.rectangle(frame, (95, sy - 30), (145, sy + 40), (30, 80, 180), -1)
                cv2.circle(frame, (120, sy - 42), 14, (190, 165, 140), -1)

            if show_customer:
                # Moving customer figure near Table 1
                cx = 285 + int(25 * np.sin(idx * 0.25))
                cy = 310
                cv2.rectangle(frame, (cx - 22, cy - 35), (cx + 22, cy + 45), (50, 160, 90), -1)
                cv2.circle(frame, (cx, cy - 48), 14, (200, 175, 150), -1)

            writer.write(frame)
    finally:
        writer.release()

    if not out_path.exists() or out_path.stat().st_size == 0:
        raise RuntimeError(f"Generated cafe MP4 is missing or empty: {out_path}")
    return out_path


def make_empty_room_mp4(
    path: Path | str,
    frames: int = 15,
    width: int = 320,
    height: int = 240,
    fps: float = 10.0,
) -> Path:
    """Create a blank neutral room MP4 with zero people and zero tableware."""
    return make_valid_mp4(path, frames=frames, width=width, height=height, fps=fps, draw_shapes=False)


def make_valid_jpg(path: Path | str, width: int = 320, height: int = 240) -> Path:
    """Create a valid JPEG snapshot image."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    img = np.full((height, width, 3), 48, dtype=np.uint8)
    cv2.rectangle(img, (20, 20), (width - 20, height - 20), (16, 185, 129), 3)
    cv2.putText(img, "E2E Snapshot", (40, height // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    ok = cv2.imwrite(str(out_path), img)
    if not ok or not out_path.exists():
        raise RuntimeError(f"Failed to write JPEG image: {out_path}")
    return out_path


def make_empty_file(path: Path | str) -> Path:
    """Create a 0-byte file."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(b"")
    return out_path


def make_corrupt_mp4(path: Path | str) -> Path:
    """Create a non-decodable garbage byte stream with .mp4 extension."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(b"NOT_A_VALID_MP4_HEADER_\x00\xff\xfe\xfd_GARBAGE_BYTES" * 32)
    return out_path


def make_dummy_txt(path: Path | str, content: str = "bu bir video dosyasi degildir\n") -> Path:
    """Create a dummy .txt file for negative upload tests."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(content, encoding="utf-8")
    return out_path
