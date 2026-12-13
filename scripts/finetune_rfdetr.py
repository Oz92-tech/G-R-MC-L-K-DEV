"""Local RTX 5060 Active-Learning Fine-Tuning Utility for Retail Vision AI v3.6.

Converts KVKK head-blurred hard examples collected in `data/self_learning/` (YOLO labels)
into standard COCO JSON format and optionally launches local RF-DETR fine-tuning.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2


def export_self_learning_to_coco(dataset_root: Path, out_dir: Path) -> tuple[Path, int]:
    """Convert all collected KVKK-blurred images + YOLO labels into a COCO dataset."""
    train_dir = out_dir / "train"
    train_dir.mkdir(parents=True, exist_ok=True)
    images_meta = []
    annotations = []
    img_id = 1
    ann_id = 1

    for cam_dir in sorted(dataset_root.iterdir()):
        img_dir = cam_dir / "images"
        lbl_dir = cam_dir / "labels"
        if not img_dir.exists() or not lbl_dir.exists():
            continue
        for img_path in sorted(img_dir.glob("*.jpg")):
            lbl_path = lbl_dir / f"{img_path.stem}.txt"
            if not lbl_path.exists():
                continue
            im = cv2.imread(str(img_path))
            if im is None:
                continue
            h, w = im.shape[:2]
            dst_name = img_path.name
            cv2.imwrite(str(train_dir / dst_name), im)
            images_meta.append({"id": img_id, "file_name": dst_name, "width": w, "height": h})

            for line in lbl_path.read_text(encoding="utf-8").splitlines():
                parts = line.strip().split()
                if len(parts) != 5:
                    continue
                cls_id, cx, cy, nw, nh = int(parts[0]), float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4])
                bw, bh = nw * w, nh * h
                x1, y1 = (cx * w) - 0.5 * bw, (cy * h) - 0.5 * bh
                annotations.append(
                    {
                        "id": ann_id,
                        "image_id": img_id,
                        "category_id": cls_id,
                        "bbox": [round(x1, 2), round(y1, 2), round(bw, 2), round(bh, 2)],
                        "area": round(bw * bh, 2),
                        "iscrowd": 0,
                    }
                )
                ann_id += 1
            img_id += 1

    coco = {
        "images": images_meta,
        "annotations": annotations,
        "categories": [{"id": 0, "name": "person"}],
    }
    ann_path = train_dir / "_annotations.coco.json"
    ann_path.write_text(json.dumps(coco, indent=2), encoding="utf-8")
    return out_dir, len(images_meta)


def main() -> None:
    ap = argparse.ArgumentParser(description="Local RF-DETR Active-Learning Fine-Tuner")
    ap.add_argument("--dataset-root", default="data/self_learning")
    ap.add_argument("--coco-out", default="data/self_learning_coco")
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--dry-run", action="store_true", help="Only export COCO dataset and verify count.")
    args = ap.parse_args()

    ds_root = Path(args.dataset_root)
    if not ds_root.exists():
        print(f"[INFO] No collected samples yet at {ds_root}")
        return

    coco_dir, count = export_self_learning_to_coco(ds_root, Path(args.coco_out))
    print(f"[SELF-LEARNING] Exported {count} KVKK-blurred hard examples to {coco_dir}")
    if args.dry_run or count < 20:
        if count < 20:
            print("[INFO] Recommend at least 20-30 collected samples before fine-tuning.")
        return

    from rfdetr import RFDETRMedium

    model = RFDETRMedium()
    model.train(dataset_dir=str(coco_dir), epochs=args.epochs, batch_size=4, lr=1e-4, output_dir="data/custom_weights")


if __name__ == "__main__":
    main()
