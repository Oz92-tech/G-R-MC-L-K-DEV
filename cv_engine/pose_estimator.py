"""17-Keypoint Human Pose Estimator (RTMPose-m ONNX Apache-2.0 primary + KeypointRCNN fallback).

Provides fast top-down skeleton extraction directly on RF-DETR/SAHI person boxes to:
1. Classify `seated` vs `standing` posture for zero-delay cafe table occupancy.
2. Supply exact hip keypoints (`hip_pt`) for side-by-side table separation.
3. Supply exact ankle/ground keypoints (`foot_pt`) for height-invariant market queue & homography.
"""

from __future__ import annotations

import logging
import threading
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np
import torch
import torchvision

from cv_engine.human_filter import box_iou_and_containment, get_best_device
from cv_engine.onnx_runtime_utils import ensure_onnx_cuda_dlls, has_onnx_cuda

logger = logging.getLogger("retail_vision.pose")

_RTMPOSE_M_URL = (
    "https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/onnx_sdk/"
    "rtmpose-m_simcc-body7_pt-body7_420e-256x192-e48f03d0_20230504.zip"
)

# COCO-17 keypoint indices
_NOSE = 0
_L_SHOULDER, _R_SHOULDER = 5, 6
_L_ELBOW, _R_ELBOW = 7, 8
_L_WRIST, _R_WRIST = 9, 10
_L_HIP, _R_HIP = 11, 12
_L_KNEE, _R_KNEE = 13, 14
_L_ANKLE, _R_ANKLE = 15, 16

_SKELETON_EDGES: tuple[tuple[int, int], ...] = (
    (_L_SHOULDER, _R_SHOULDER),
    (_L_SHOULDER, _L_HIP),
    (_R_SHOULDER, _R_HIP),
    (_L_HIP, _R_HIP),
    (_L_HIP, _L_KNEE),
    (_R_HIP, _R_KNEE),
    (_L_KNEE, _L_ANKLE),
    (_R_KNEE, _R_ANKLE),
)


@dataclass(slots=True)
class PoseObservation:
    """Matched 17-keypoint pose metadata for a single tracked person."""

    keypoints: np.ndarray  # shape (17, 3) -> x, y, visibility/score
    posture: str  # "seated" | "standing" | "unknown"
    hip_pt: tuple[float, float] | None
    foot_pt: tuple[float, float] | None
    head_pt: tuple[float, float] | None
    torso_pt: tuple[float, float] | None = None
    hands_pt: tuple[float, float] | None = None


_POSE_MODEL_CACHE: dict[str, tuple[str, Any]] = {}
_POSE_LOCK = threading.Lock()
_POSE_INFER_LOCK = threading.Lock()


def _load_pose_model(device: str) -> tuple[str, Any]:
    """Load RTMPose-m (ONNX Runtime, Apache-2.0) first, falling back to KeypointRCNN."""
    with _POSE_LOCK:
        cached = _POSE_MODEL_CACHE.get(device)
        if cached is not None:
            return cached

        try:
            ensure_onnx_cuda_dlls()
            from rtmlib import RTMPose  # type: ignore[import-untyped]

            rtm_dev = "cuda" if (device.startswith("cuda") and has_onnx_cuda()) else "cpu"
            logger.info("Loading RTMPose-m (ONNX Runtime, Apache-2.0) on %s", rtm_dev)
            rtm = RTMPose(
                onnx_model=_RTMPOSE_M_URL,
                model_input_size=(192, 256),
                backend="onnxruntime",
                device=rtm_dev,
            )
            entry = ("rtmpose", rtm)
            _POSE_MODEL_CACHE[device] = entry
            return entry
        except Exception as exc:
            logger.warning("RTMPose-m unavailable (%s); falling back to KeypointRCNN", exc)

        logger.info("Loading KeypointRCNN ResNet50-FPN (COCO-17) on %s", device)
        weights = torchvision.models.detection.KeypointRCNN_ResNet50_FPN_Weights.DEFAULT
        model = torchvision.models.detection.keypointrcnn_resnet50_fpn(weights=weights)
        model.to(device).eval()
        entry = ("keypointrcnn", model)
        _POSE_MODEL_CACHE[device] = entry
        return entry


def _avg_visible(
    kpts: np.ndarray, indices: tuple[int, ...], min_vis: float = 0.35
) -> tuple[float, float] | None:
    pts = [kpts[i, :2] for i in indices if float(kpts[i, 2]) >= min_vis]
    if not pts:
        return None
    arr = np.asarray(pts, dtype=np.float32)
    return (float(arr[:, 0].mean()), float(arr[:, 1].mean()))


def _classify_posture(kpts: np.ndarray, box: np.ndarray, min_vis: float = 0.35) -> str:
    """Classify seated vs standing using COCO-17 torso/hip/knee/ankle geometry."""
    sh = _avg_visible(kpts, (_L_SHOULDER, _R_SHOULDER), min_vis=min_vis)
    hip = _avg_visible(kpts, (_L_HIP, _R_HIP), min_vis=min_vis)
    knee = _avg_visible(kpts, (_L_KNEE, _R_KNEE), min_vis=min_vis)
    ankle = _avg_visible(kpts, (_L_ANKLE, _R_ANKLE), min_vis=min_vis)

    bw = max(1.0, float(box[2] - box[0]))
    bh = max(1.0, float(box[3] - box[1]))
    aspect = bh / bw

    if sh is not None and hip is not None:
        torso_h = max(8.0, abs(hip[1] - sh[1]))
        if ankle is not None:
            leg_drop = (ankle[1] - hip[1]) / torso_h
            if leg_drop >= 1.15:
                return "standing"
            if leg_drop <= 0.85:
                return "seated"
        if knee is not None:
            knee_drop = (knee[1] - hip[1]) / torso_h
            if knee_drop <= 0.52:
                return "seated"
            if knee_drop >= 0.78 and aspect >= 1.75:
                return "standing"
        # Lower body hidden under table (hips near bottom of visible box) -> seated
        lower_visible = (float(box[3]) - hip[1]) / bh
        if lower_visible <= 0.34 and aspect <= 1.65:
            return "seated"

    if aspect <= 1.35:
        return "seated"
    if aspect >= 2.10:
        return "standing"
    return "unknown"


class PoseEstimator:
    """Top-down COCO-17 pose estimator (RTMPose-m primary, KeypointRCNN fallback)."""

    def __init__(self, device: str | None = None, min_score: float = 0.55) -> None:
        self.device = device if device is not None else get_best_device()
        self.min_score = min_score
        self.backend_name, self._model = _load_pose_model(self.device)
        self.min_vis = 0.35 if self.backend_name == "rtmpose" else 0.50

    def estimate_for_boxes(
        self,
        frame_bgr: np.ndarray,
        person_boxes: np.ndarray,
        *,
        max_side: int = 640,
    ) -> list[PoseObservation | None]:
        """Run top-down RTMPose-m (or fallback KeypointRCNN) on `person_boxes`."""
        n = len(person_boxes)
        if n == 0:
            return []

        if self.backend_name == "rtmpose":
            return self._estimate_rtmpose(frame_bgr, person_boxes)
        return self._estimate_keypointrcnn(frame_bgr, person_boxes, max_side=max_side)

    def _estimate_rtmpose(
        self, frame_bgr: np.ndarray, person_boxes: np.ndarray
    ) -> list[PoseObservation | None]:
        n = len(person_boxes)
        boxes_arr = np.asarray(person_boxes, dtype=np.float32)
        with _POSE_INFER_LOCK:
            kpts_xy, kpts_scores = self._model(frame_bgr, bboxes=boxes_arr)

        if kpts_xy is None or len(kpts_xy) == 0:
            return [None] * n

        xy_arr = np.asarray(kpts_xy, dtype=np.float32)
        sc_arr = np.asarray(kpts_scores, dtype=np.float32)
        out: list[PoseObservation | None] = [None] * n
        for i in range(min(n, len(xy_arr))):
            kpts = np.zeros((17, 3), dtype=np.float32)
            kpts[:, :2] = xy_arr[i, :17, :2]
            kpts[:, 2] = sc_arr[i, :17]
            if float(np.max(kpts[:, 2])) < 0.25:
                continue
            pbox = boxes_arr[i]
            sh_pt = _avg_visible(kpts, (_L_SHOULDER, _R_SHOULDER), min_vis=self.min_vis)
            hip_pt = _avg_visible(kpts, (_L_HIP, _R_HIP), min_vis=self.min_vis)
            torso_pt: tuple[float, float] | None = None
            if sh_pt is not None and hip_pt is not None:
                torso_pt = (0.55 * sh_pt[0] + 0.45 * hip_pt[0], 0.55 * sh_pt[1] + 0.45 * hip_pt[1])
            elif sh_pt is not None:
                torso_pt = sh_pt
            hands_pt = _avg_visible(kpts, (_L_ELBOW, _R_ELBOW, _L_WRIST, _R_WRIST), min_vis=self.min_vis)
            out[i] = PoseObservation(
                keypoints=kpts,
                posture=_classify_posture(kpts, pbox, min_vis=self.min_vis),
                hip_pt=hip_pt,
                foot_pt=_avg_visible(kpts, (_L_ANKLE, _R_ANKLE), min_vis=self.min_vis),
                head_pt=_avg_visible(kpts, (_NOSE, 1, 2, 3, 4), min_vis=self.min_vis),
                torso_pt=torso_pt,
                hands_pt=hands_pt,
            )
        return out

    def _estimate_keypointrcnn(
        self, frame_bgr: np.ndarray, person_boxes: np.ndarray, *, max_side: int = 640
    ) -> list[PoseObservation | None]:
        n = len(person_boxes)
        h0, w0 = frame_bgr.shape[:2]
        scale = min(1.0, float(max_side) / float(max(w0, h0)))
        if scale < 0.99:
            rw, rh = max(64, round(w0 * scale)), max(64, round(h0 * scale))
            work = cv2.resize(frame_bgr, (rw, rh), interpolation=cv2.INTER_AREA)
        else:
            work = frame_bgr
            scale = 1.0

        rgb = cv2.cvtColor(work, cv2.COLOR_BGR2RGB)
        tensor = torch.from_numpy(rgb).permute(2, 0, 1).float().div_(255.0).to(self.device)

        with _POSE_INFER_LOCK, torch.inference_mode():
            use_amp = self.device.startswith("cuda")
            with torch.amp.autocast("cuda", enabled=use_amp):
                out = self._model([tensor])[0]

        scores = out["scores"].detach().cpu().numpy()
        keep = scores >= self.min_score
        if not np.any(keep):
            return [None] * n

        pose_boxes = out["boxes"][keep].detach().cpu().numpy() / scale
        pose_kpts = out["keypoints"][keep].detach().cpu().numpy()
        pose_kpts[:, :, 0] /= scale
        pose_kpts[:, :, 1] /= scale

        matched: list[PoseObservation | None] = [None] * n
        used_pose: set[int] = set()

        for i in range(n):
            pbox = person_boxes[i]
            best_j = -1
            best_iou = 0.22
            for j in range(len(pose_boxes)):
                if j in used_pose:
                    continue
                iou, _ = box_iou_and_containment(pbox, pose_boxes[j])
                if iou > best_iou:
                    best_iou = iou
                    best_j = j
            if best_j >= 0:
                used_pose.add(best_j)
                kpts = pose_kpts[best_j]
                matched[i] = PoseObservation(
                    keypoints=kpts,
                    posture=_classify_posture(kpts, pbox, min_vis=self.min_vis),
                    hip_pt=_avg_visible(kpts, (_L_HIP, _R_HIP), min_vis=self.min_vis),
                    foot_pt=_avg_visible(kpts, (_L_ANKLE, _R_ANKLE), min_vis=self.min_vis),
                    head_pt=_avg_visible(kpts, (_NOSE, 1, 2, 3, 4), min_vis=self.min_vis),
                )

        return matched


def draw_pose_skeleton(
    frame: np.ndarray,
    pose: PoseObservation,
    *,
    color_bgr: tuple[int, int, int] = (56, 189, 248),
) -> None:
    """Draw clean torso/leg keypoints and skeleton bones onto `frame`."""
    kpts = pose.keypoints
    for a, b in _SKELETON_EDGES:
        if float(kpts[a, 2]) >= 0.35 and float(kpts[b, 2]) >= 0.35:
            p1 = (round(float(kpts[a, 0])), round(float(kpts[a, 1])))
            p2 = (round(float(kpts[b, 0])), round(float(kpts[b, 1])))
            cv2.line(frame, p1, p2, color_bgr, 1, cv2.LINE_AA)
    for idx in (_L_SHOULDER, _R_SHOULDER, _L_HIP, _R_HIP, _L_KNEE, _R_KNEE, _L_ANKLE, _R_ANKLE):
        if float(kpts[idx, 2]) >= 0.35:
            pt = (round(float(kpts[idx, 0])), round(float(kpts[idx, 1])))
            cv2.circle(frame, pt, 2, (248, 250, 252), -1, cv2.LINE_AA)
