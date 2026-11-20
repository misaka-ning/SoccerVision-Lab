"""Train YOLO11-seg on the rearranged TORSO-21 data.

YOLO's native segmentation task uses one shared class vocabulary for boxes and
masks.  We therefore reserve class 3 for ``white_line`` and filter that class
from detection outputs at inference time; classes 0..2 remain the requested
ball/robot/goalpost detections.  White-line masks are semantic at output
time by taking the union of all predicted class-3 instance masks.
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
from PIL import Image
from skimage.measure import find_contours


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data" / "rearrange"
GENERATED = ROOT / "data" / "yolo_seg"


def polygons(mask: np.ndarray) -> list[list[float]]:
    result = []
    for contour in find_contours(mask.astype(np.uint8), 0.5):
        if len(contour) < 8:
            continue
        # find_contours returns (row, col); YOLO expects normalized x,y.
        result.append(contour[:, [1, 0]].reshape(-1).tolist())
    return result


def convert_split(split: str) -> None:
    src = SOURCE / split
    dst = GENERATED / split
    (dst / "images").mkdir(parents=True, exist_ok=True)
    (dst / "labels").mkdir(parents=True, exist_ok=True)
    coco = json.loads((src / "_annotations.coco.json").read_text())
    names = {int(c["id"]): str(c["name"]).lower() for c in coco["categories"]}
    class_ids = {"ball": 0, "robot": 1, "goalpost": 2}
    anns = {}
    for a in coco["annotations"]:
        anns.setdefault(int(a["image_id"]), []).append(a)
    for image in coco["images"]:
        name = image["file_name"]
        shutil.copy2(src / name, dst / "images" / name)
        w, h = float(image["width"]), float(image["height"])
        lines = []
        for a in anns.get(int(image["id"]), []):
            category = class_ids.get(names.get(int(a["category_id"]), ""))
            if category is None:
                continue
            x, y, bw, bh = map(float, a["bbox"])
            lines.append(f"{category} {(x+bw/2)/w:.8f} {(y+bh/2)/h:.8f} {bw/w:.8f} {bh/h:.8f}")
        mask_path = src / image["line_mask"]
        with Image.open(mask_path) as mask:
            mask_array = np.asarray(mask) > 127
        for poly in polygons(mask_array):
            coords = [f"{v / (w if i % 2 == 0 else h):.8f}" for i, v in enumerate(poly)]
            lines.append("3 " + " ".join(coords))
        (dst / "labels" / (Path(name).stem + ".txt")).write_text("\n".join(lines) + "\n")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--device", default="0")
    args = p.parse_args()
    for split in ("train", "valid"):
        convert_split(split)
    data_yaml = GENERATED / "dataset.yaml"
    data_yaml.write_text("path: .\ntrain: train/images\nval: valid/images\nnc: 4\nnames: [ball, robot, goalpost, white_line]\n")
    from ultralytics import YOLO
    model = YOLO(str(ROOT / "yolo" / "yolo11n-seg.pt"))
    model.train(data=str(data_yaml), epochs=args.epochs, imgsz=args.imgsz, batch=args.batch,
                device=args.device, project=str(ROOT / "runs"), name="yolo11n_seg")


if __name__ == "__main__":
    main()
