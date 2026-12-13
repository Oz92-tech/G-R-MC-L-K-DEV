"""Deep OSNet-x0.25 (ONNX GPU, MIT) + CIE-Lab/HSV Appearance ReID & Frame-0 Track Stabilizer.

Eliminates:
1. Frame-0 synthetic ID duplication (`900001+` vs Frame-1 ByteTrack IDs).
2. Short/medium occlusion ID switches behind shelves, pillars, or passing staff
   using batched 512-D OSNet-x0.25 deep person embeddings (trained on MSMT17)
   fused with 48-D upper/lower-torso CIE-Lab + HSV chrominance, spatial kinematics,
   and 3D Depth Anything V2 gating (inspired by OSNet & Hybrid-SORT).
"""

from __future__ import annotations

import logging
import math
import threading
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from cv_engine.human_filter import box_iou_and_containment
from cv_engine.onnx_runtime_utils import get_onnx_providers

logger = logging.getLogger("retail_vision.reid")

_OSNET_URLS = (
    "https://huggingface.co/kornia/osnet/resolve/main/osnet_x0_25_msmt17.onnx",
    "https://huggingface.co/anriha/osnet_x0_25_msmt17/resolve/main/osnet_x0_25_msmt17.onnx",
)
_OSNET_CACHE_PATH = Path.home() / ".cache" / "retail_vision" / "models" / "osnet_x0_25_msmt17.onnx"
_IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(3, 1, 1)
_IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(3, 1, 1)

_OSNET_LOCK = threading.Lock()
_OSNET_SINGLETON: OSNetEmbedder | None = None
_OSNET_FAILED = False


class OSNetEmbedder:
    """Batched OSNet-x0.25 (512-D, MSMT17, ONNX GPU/CPU) visual identity extractor."""

    def __init__(self, model_path: Path = _OSNET_CACHE_PATH) -> None:
        import onnxruntime as ort

        if not model_path.exists() or model_path.stat().st_size < 100_000:
            model_path.parent.mkdir(parents=True, exist_ok=True)
            last_err: Exception | None = None
            for url in _OSNET_URLS:
                try:
                    logger.info("Downloading OSNet-x0.25 ONNX weights from %s", url)
                    urllib.request.urlretrieve(url, model_path)
                    if model_path.stat().st_size >= 100_000:
                        break
                except Exception as exc:
                    last_err = exc
            if not model_path.exists() or model_path.stat().st_size < 100_000:
                raise RuntimeError(f"OSNet download failed: {last_err}")

        providers = get_onnx_providers(prefer_cuda=True)
        self._session: Any = ort.InferenceSession(str(model_path), providers=providers)
        inp = self._session.get_inputs()[0]
        self._input_name: str = inp.name
        shape = inp.shape
        self._batch_size: int = int(shape[0]) if isinstance(shape[0], int) and shape[0] > 0 else 16
        self._infer_lock = threading.Lock()
        self.active_providers: list[str] = list(self._session.get_providers())
        logger.info("OSNet-x0.25 ReID ready (batch=%d, providers=%s)", self._batch_size, self.active_providers)

    def extract_batch(self, frame_bgr: np.ndarray, boxes: np.ndarray) -> np.ndarray:
        """Extract L2-normalized (N, 512) deep identity vectors in batched ONNX pass(es)."""
        n = len(boxes)
        if n == 0:
            return np.zeros((0, 512), dtype=np.float32)

        h, w = frame_bgr.shape[:2]
        crops = np.zeros((n, 3, 256, 128), dtype=np.float32)
        for i, box in enumerate(boxes):
            x1 = max(0, min(w - 2, int(round(float(box[0])))))
            y1 = max(0, min(h - 2, int(round(float(box[1])))))
            x2 = max(x1 + 2, min(w, int(round(float(box[2])))))
            y2 = max(y1 + 2, min(h, int(round(float(box[3])))))
            crop = frame_bgr[y1:y2, x1:x2]
            if crop.size == 0:
                continue
            resized = cv2.resize(crop, (128, 256), interpolation=cv2.INTER_LINEAR)
            rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
            chw = np.transpose(rgb, (2, 0, 1))
            crops[i] = (chw - _IMAGENET_MEAN) / _IMAGENET_STD

        bs = self._batch_size
        outputs: list[np.ndarray] = []
        for start in range(0, n, bs):
            chunk = crops[start : start + bs]
            m = len(chunk)
            if m < bs:
                padded = np.zeros((bs, 3, 256, 128), dtype=np.float32)
                padded[:m] = chunk
            else:
                padded = chunk
            with self._infer_lock:
                raw = self._session.run(None, {self._input_name: padded})[0]
            outputs.append(np.asarray(raw[:m], dtype=np.float32))

        vecs = np.vstack(outputs)
        norms = np.linalg.norm(vecs, axis=1, keepdims=True)
        vecs = np.divide(vecs, np.maximum(norms, 1e-6))
        return vecs


def get_osnet_embedder() -> OSNetEmbedder | None:
    """Return process-wide cached OSNet-x0.25 embedder, or None if unavailable."""
    global _OSNET_SINGLETON, _OSNET_FAILED
    if _OSNET_SINGLETON is not None:
        return _OSNET_SINGLETON
    if _OSNET_FAILED:
        return None
    with _OSNET_LOCK:
        if _OSNET_SINGLETON is not None:
            return _OSNET_SINGLETON
        if _OSNET_FAILED:
            return None
        try:
            _OSNET_SINGLETON = OSNetEmbedder()
            return _OSNET_SINGLETON
        except Exception as exc:
            logger.warning("OSNet-x0.25 ReID unavailable (%s); falling back to Lab/HSV ReID", exc)
            _OSNET_FAILED = True
            return None


def extract_appearance_embedding(frame_bgr: np.ndarray, box: np.ndarray) -> np.ndarray:
    """Extract an L2-normalized 48-D upper+lower torso Lab/HSV appearance vector (<0.2 ms)."""
    h, w = frame_bgr.shape[:2]
    x1 = max(0, min(w - 2, int(round(float(box[0])))))
    y1 = max(0, min(h - 2, int(round(float(box[1])))))
    x2 = max(x1 + 2, min(w, int(round(float(box[2])))))
    y2 = max(y1 + 2, min(h, int(round(float(box[3])))))
    bw = x2 - x1
    bh = y2 - y1

    # Crop central 64% width to exclude background clutter at bounding box edges
    ix1 = max(0, min(w - 2, x1 + int(0.18 * bw)))
    ix2 = max(ix1 + 2, min(w, x2 - int(0.18 * bw)))
    uy1 = max(0, min(h - 2, y1 + int(0.16 * bh)))
    uy2 = max(uy1 + 2, min(h, y1 + int(0.55 * bh)))
    ly1 = max(0, min(h - 2, y1 + int(0.52 * bh)))
    ly2 = max(ly1 + 2, min(h, y1 + int(0.88 * bh)))

    feats: list[np.ndarray] = []
    for cy1, cy2 in ((uy1, uy2), (ly1, ly2)):
        crop = frame_bgr[cy1:cy2, ix1:ix2]
        if crop.size == 0:
            feats.append(np.zeros((24,), dtype=np.float32))
            continue
        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        lab = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB)
        h_hist = cv2.calcHist([hsv], [0], None, [12], [0, 180]).reshape(-1)
        a_hist = cv2.calcHist([lab], [1], None, [6], [64, 192]).reshape(-1)
        b_hist = cv2.calcHist([lab], [2], None, [6], [64, 192]).reshape(-1)
        vec = np.concatenate([h_hist, a_hist, b_hist]).astype(np.float32)
        norm = float(np.linalg.norm(vec))
        if norm > 1e-6:
            vec /= norm
        feats.append(vec)

    out = np.concatenate(feats).astype(np.float32)
    norm = float(np.linalg.norm(out))
    if norm > 1e-6:
        out /= norm
    return out


def _fuse_embeddings(deep_vec: np.ndarray | None, color_vec: np.ndarray) -> np.ndarray:
    """Fuse 512-D OSNet deep identity (0.72) + 48-D Lab/HSV color (0.28) into a unit vector."""
    if deep_vec is None:
        return color_vec
    fused = np.concatenate([deep_vec * math.sqrt(0.72), color_vec * math.sqrt(0.28)]).astype(np.float32)
    norm = float(np.linalg.norm(fused))
    if norm > 1e-6:
        fused /= norm
    return fused


@dataclass(slots=True)
class _GalleryEntry:
    canonical_id: int
    box: np.ndarray
    embedding: np.ndarray
    color_embedding: np.ndarray
    depth: float | None
    last_frame: int
    vx: float = 0.0
    vy: float = 0.0
    provisional: bool = False


class ReIDTrackStabilizer:
    """Maps noisy raw tracker IDs onto persistent canonical customer IDs via OSNet + Lab/HSV + 3D depth."""

    def __init__(
        self,
        max_lost_frames: int = 45,
        sim_threshold: float | None = None,
        use_osnet: bool = True,
    ) -> None:
        self.max_lost_frames = max(10, int(max_lost_frames))
        self._osnet: OSNetEmbedder | None = get_osnet_embedder() if use_osnet else None
        self.backend_name = "osnet_x0_25" if self._osnet is not None else "lab_hsv"
        if sim_threshold is not None:
            self.sim_threshold = sim_threshold
        else:
            # Fused 512-D OSNet + 48-D Lab/HSV cosine similarities for partially occluded CCTV crops.
            self.sim_threshold = 0.56 if self._osnet is not None else 0.78
        self._raw_to_canonical: dict[int, int] = {}
        self._gallery: dict[int, _GalleryEntry] = {}
        self._next_canonical_id = 1

    def reset(self) -> None:
        self._raw_to_canonical.clear()
        self._gallery.clear()
        self._next_canonical_id = 1

    def stabilize(
        self,
        frame_bgr: np.ndarray,
        frame_idx: int,
        boxes: np.ndarray,
        raw_ids: np.ndarray,
        *,
        depths: list[float] | None = None,
        is_provisional: bool = False,
    ) -> np.ndarray:
        """Return stabilized canonical track IDs with zero Frame-0 inflation and deep occlusion ReID."""
        n = len(boxes)
        if n == 0:
            self._prune(frame_idx)
            return np.zeros((0,), dtype=int)

        color_embs = [extract_appearance_embedding(frame_bgr, b) for b in boxes]

        # Amortize OSNet GPU inference: run on Frame 0, whenever a new/unmatched ID appears, or every 4th frame.
        has_unmatched = is_provisional or any(int(r) not in self._raw_to_canonical for r in raw_ids)
        run_deep = self._osnet is not None and (frame_idx == 0 or has_unmatched or (frame_idx % 4 == 0))
        deep_vecs: np.ndarray | None = None
        if run_deep and self._osnet is not None:
            try:
                deep_vecs = self._osnet.extract_batch(frame_bgr, boxes)
            except Exception as exc:
                logger.debug("OSNet batch failed on frame %d: %s", frame_idx, exc)
                deep_vecs = None

        canonical_out = np.zeros((n,), dtype=int)
        used_canonical: set[int] = set()

        # Pass 1: Keep already-mapped active raw IDs (skipping Frame-0 provisional IDs >= 900000)
        unmatched_indices: list[int] = []
        for i in range(n):
            rid = int(raw_ids[i])
            if not is_provisional and rid in self._raw_to_canonical:
                cid = self._raw_to_canonical[rid]
                if cid not in used_canonical:
                    canonical_out[i] = cid
                    used_canonical.add(cid)
                    fused = _fuse_embeddings(deep_vecs[i] if deep_vecs is not None else None, color_embs[i]) if deep_vecs is not None else None
                    self._update_entry(
                        cid,
                        boxes[i],
                        fused,
                        color_embs[i],
                        depths[i] if depths else None,
                        frame_idx,
                        False,
                    )
                    continue
            unmatched_indices.append(i)

        # Pass 2: Match new raw IDs to Frame-0 provisional tracks or recently lost gallery tracks
        for i in unmatched_indices:
            rid = int(raw_ids[i])
            box = boxes[i]
            c_emb = color_embs[i]
            f_emb = _fuse_embeddings(deep_vecs[i] if deep_vecs is not None else None, c_emb)
            dep = depths[i] if depths else None
            bh = max(24.0, float(box[3] - box[1]))
            cx = 0.5 * float(box[0] + box[2])
            cy = 0.5 * float(box[1] + box[3])

            best_cid: int | None = None
            best_score = -1.0

            for cid, entry in self._gallery.items():
                if cid in used_canonical:
                    continue
                age = frame_idx - entry.last_frame
                if age < 0 or age > self.max_lost_frames:
                    continue
                if age == 0 and not entry.provisional:
                    continue

                iou, _ = box_iou_and_containment(box, entry.box)
                if len(f_emb) == len(entry.embedding):
                    sim = float(np.dot(f_emb, entry.embedding))
                else:
                    sim = float(np.dot(c_emb, entry.color_embedding))

                # Provisional Frame-0 -> Frame-1 handoff: match strictly by IoU + appearance
                if entry.provisional and age <= 3:
                    if iou >= 0.30 or (iou >= 0.12 and sim >= (self.sim_threshold - 0.08)):
                        score = iou + 0.5 * sim
                        if score > best_score:
                            best_score = score
                            best_cid = cid
                    continue

                # Occlusion recovery for lost tracks (age >= 1)
                if dep is not None and entry.depth is not None and abs(dep - entry.depth) > 0.18:
                    continue
                pred_cx = 0.5 * float(entry.box[0] + entry.box[2]) + entry.vx * min(age, 6)
                pred_cy = 0.5 * float(entry.box[1] + entry.box[3]) + entry.vy * min(age, 6)
                dist_bh = math.hypot(cx - pred_cx, cy - pred_cy) / bh
                max_dist = 0.85 + 0.16 * min(age, 20)
                if dist_bh > max_dist:
                    continue
                if sim >= self.sim_threshold or (iou >= 0.38 and sim >= (self.sim_threshold - 0.12)):
                    score = sim + 0.35 * iou - 0.12 * dist_bh
                    if score > best_score:
                        best_score = score
                        best_cid = cid

            if best_cid is not None:
                cid = best_cid
            else:
                cid = self._next_canonical_id
                self._next_canonical_id += 1

            used_canonical.add(cid)
            canonical_out[i] = cid
            if not is_provisional:
                self._raw_to_canonical[rid] = cid
            self._update_entry(cid, box, f_emb, c_emb, dep, frame_idx, is_provisional)

        self._prune(frame_idx)
        return canonical_out

    def _update_entry(
        self,
        cid: int,
        box: np.ndarray,
        fused_emb: np.ndarray | None,
        color_emb: np.ndarray,
        depth: float | None,
        frame_idx: int,
        provisional: bool,
    ) -> None:
        prev = self._gallery.get(cid)
        if prev is None:
            self._gallery[cid] = _GalleryEntry(
                canonical_id=cid,
                box=box.copy(),
                embedding=fused_emb if fused_emb is not None else color_emb,
                color_embedding=color_emb,
                depth=depth,
                last_frame=frame_idx,
                provisional=provisional,
            )
            return
        dt = max(1, frame_idx - prev.last_frame)
        cx_new = 0.5 * float(box[0] + box[2])
        cy_new = 0.5 * float(box[1] + box[3])
        cx_old = 0.5 * float(prev.box[0] + prev.box[2])
        cy_old = 0.5 * float(prev.box[1] + prev.box[3])
        prev.vx = 0.6 * prev.vx + 0.4 * ((cx_new - cx_old) / dt)
        prev.vy = 0.6 * prev.vy + 0.4 * ((cy_new - cy_old) / dt)
        prev.box = box.copy()

        c_ema = 0.75 * prev.color_embedding + 0.25 * color_emb
        cnrm = float(np.linalg.norm(c_ema))
        if cnrm > 1e-6:
            c_ema /= cnrm
        prev.color_embedding = c_ema

        if fused_emb is not None:
            if len(fused_emb) == len(prev.embedding):
                ema_emb = 0.78 * prev.embedding + 0.22 * fused_emb
                nrm = float(np.linalg.norm(ema_emb))
                if nrm > 1e-6:
                    ema_emb /= nrm
                prev.embedding = ema_emb
            else:
                prev.embedding = fused_emb

        if depth is not None:
            prev.depth = depth if prev.depth is None else (0.7 * prev.depth + 0.3 * depth)
        prev.last_frame = frame_idx
        prev.provisional = provisional

    def _prune(self, frame_idx: int) -> None:
        stale = [
            cid
            for cid, entry in self._gallery.items()
            if (frame_idx - entry.last_frame) > self.max_lost_frames
        ]
        for cid in stale:
            self._gallery.pop(cid, None)
