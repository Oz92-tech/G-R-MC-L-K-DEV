"""One-time Offline Model Preparation Tool (Python -> ONNX).

Exports an Apache-2.0 person/object detector to `v2/models/detector.onnx` so that the
Rust `vision-core` ONNX Runtime (`ort`) engine runs 100% standalone with zero Python at runtime.

Usage (from v2/ directory using v1's existing Python environment):
    ..\\v1\\.venv\\Scripts\\python.exe tools\\export_onnx.py
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
import torchvision


class NormalizedFasterRcnnWrapper(torch.nn.Module):
    """Wraps torchvision MobileNetV3-FasterRCNN into a single [1, N, 6] tensor:
    [x1_norm, y1_norm, x2_norm, y2_norm, score, coco0_class_id] for Rust `ort`."""

    # Map COCO-91 1-indexed IDs (person=1, chair=62, couch=63, dining_table=67) -> COCO-80 0-indexed
    def __init__(self, base: torch.nn.Module, size: int = 640) -> None:
        super().__init__()
        self.base = base
        self.size = float(size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)[0]
        boxes = out["boxes"] / self.size  # normalized [0..1]
        scores = out["scores"].unsqueeze(1)
        # COCO-91 person=1 -> COCO-80 person=0
        labels = (out["labels"] - 1).to(torch.float32).unsqueeze(1)
        combined = torch.cat([boxes, scores, labels], dim=1)
        return combined.unsqueeze(0)


def main() -> None:
    parser = argparse.ArgumentParser(description="Export lightweight detector.onnx for Rust v2")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "models" / "detector.onnx",
    )
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)

    print("[1/2] Loading pretrained MobileNetV3-Large-320 detector (Apache-2.0 / BSD)...")
    weights = torchvision.models.detection.FasterRCNN_MobileNet_V3_Large_320_FPN_Weights.DEFAULT
    model = torchvision.models.detection.fasterrcnn_mobilenet_v3_large_320_fpn(weights=weights)
    model.eval()

    wrapped = NormalizedFasterRcnnWrapper(model, size=640).eval()
    dummy = torch.rand(1, 3, 640, 640, dtype=torch.float32)

    print(f"[2/2] Exporting ONNX graph to {args.output} ...")
    torch.onnx.export(
        wrapped,
        dummy,
        str(args.output),
        input_names=["images"],
        output_names=["detections"],
        opset_version=17,
    )
    size_mb = args.output.stat().st_size / (1024 * 1024)
    print(f"[DONE] Saved {args.output} ({size_mb:.1f} MB). You can now close Python permanently!")


if __name__ == "__main__":
    main()
