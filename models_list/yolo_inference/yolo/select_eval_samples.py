"""Select representative annotated samples for PC/K230 evaluation."""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from multitask_model import YOLO11MultiTask

ROOT = Path(__file__).resolve().parents[1]
LACK = ROOT / "data/torso21_combined/test/lack-of-robot"
ROBOT = ROOT / "data/torso21_combined/test/robot-only/test"
MODEL_W, MODEL_H = 640, 384
MODEL_NAMES = ("ball", "robot", "goalpost")


def load_coco(root):
    data = json.loads((root / "_annotations.coco.json").read_text())
    categories = {c["id"]: c["name"] for c in data["categories"]}
    grouped = defaultdict(list)
    for ann in data["annotations"]:
        grouped[ann["image_id"]].append(ann)
    return data, categories, grouped


def run(model, path):
    im = Image.open(path).convert("RGB")
    x = torch.from_numpy(np.asarray(im.resize((MODEL_W, MODEL_H), Image.Resampling.BILINEAR), dtype=np.float32).transpose(2, 0, 1)).unsqueeze(0) / 255
    with torch.inference_mode():
        out = model(x)
    det = out["detections"]
    det = det[0] if isinstance(det, tuple) else det
    det = det[0].numpy()
    seg = out["seg_logits"][0, 0].numpy()
    return im.size, det, seg


def xywh_to_xyxy(b):
    x, y, w, h = b
    return np.array([x, y, x + w, y + h], dtype=np.float32)


def iou(a, b):
    inter = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))
    union = (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - inter
    return float(inter / (union + 1e-9))


def best_for_gt(det, size, gt_name, gt_box):
    cls = MODEL_NAMES.index(gt_name)
    sx, sy = size[0] / MODEL_W, size[1] / MODEL_H
    scores = det[4 + cls]
    best = None
    for idx in np.argsort(scores)[-80:]:
        score = float(scores[idx])
        cx, cy, w, h = det[:4, idx] * [sx, sy, sx, sy]
        box = np.array([cx-w/2, cy-h/2, cx+w/2, cy+h/2])
        match = iou(box, gt_box)
        rank = score * match
        if best is None or rank > best[0]: best = (rank, score, match, box.tolist())
    return best


def main():
    model = YOLO11MultiTask(ROOT / "yolo/yolo11n.pt", device="cpu").eval()
    ckpt = torch.load(ROOT / "runs/yolo_total100/yolo11_multitask.pt", map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["model"], strict=True); model.detector.export = True

    selected = {}
    data, cats, grouped = load_coco(LACK)
    ranks = []
    for info in data["images"]:
        anns = grouped[info["id"]]
        names = {cats[a["category_id"]] for a in anns}
        if not {"ball", "goalpost"} <= names: continue
        mask_path = LACK / info.get("line_mask", "")
        if not mask_path.is_file(): continue
        gt_mask = np.asarray(Image.open(mask_path)) > 127
        if not gt_mask.any(): continue
        size, det, seg = run(model, LACK / info["file_name"])
        matches = []
        for name in ("ball", "goalpost"):
            gt = xywh_to_xyxy(next(a["bbox"] for a in anns if cats[a["category_id"]] == name))
            matches.append(best_for_gt(det, size, name, gt))
        inter = np.logical_and(seg > 0, np.asarray(Image.fromarray(gt_mask).resize((MODEL_W, MODEL_H), Image.Resampling.NEAREST))).sum()
        union = np.logical_or(seg > 0, np.asarray(Image.fromarray(gt_mask).resize((MODEL_W, MODEL_H), Image.Resampling.NEAREST))).sum()
        seg_iou = float(inter / union) if union else 1.0
        score = min(x[1] for x in matches) + min(x[2] for x in matches) + seg_iou
        ranks.append((score, info["file_name"], matches, seg_iou))
    ranks.sort(reverse=True)
    selected["ball_goalpost_line"] = ranks[0]
    print("BALL_GOALPOST_LINE TOP")
    for x in ranks[:10]: print(x)

    data, cats, grouped = load_coco(ROBOT)
    ranks = []
    for info in data["images"]:
        anns = grouped[info["id"]]
        size, det, _seg = run(model, ROBOT / info["file_name"])
        matches = [best_for_gt(det, size, "robot", xywh_to_xyxy(a["bbox"])) for a in anns]
        score = max(x[1] * x[2] for x in matches)
        ranks.append((score, info["file_name"], matches))
    ranks.sort(reverse=True)
    selected["robot"] = ranks[0]
    print("ROBOT TOP")
    for x in ranks[:10]: print(x)
    (ROOT / "runs/canmv_eval_selected.json").write_text(json.dumps(selected, indent=2))


if __name__ == "__main__": main()
