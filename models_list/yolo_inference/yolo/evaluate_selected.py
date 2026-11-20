"""Evaluate selected PC/K230 outputs and render GT/PC/K230 comparison panels."""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from multitask_model import YOLO11MultiTask

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "runs" / "canmv_eval"
MODEL_W, MODEL_H = 640, 384
LABELS = ("ball", "robot", "goalpost")
CONF = 0.25
NMS = 0.45

SAMPLES = [
    {
        "name": "ball_goalpost_line",
        "image": ROOT / "data/torso21_combined/test/lack-of-robot/hust__valid__2077.jpg",
        "annotations": ROOT / "data/torso21_combined/test/lack-of-robot/_annotations.coco.json",
        "k230_det": OUT / "ball_goalpost_line_k230_detections.bin",
        "k230_seg": OUT / "ball_goalpost_line_k230_seg_logits.bin",
        "gt_root": ROOT / "data/torso21_combined/test/lack-of-robot",
    },
    {
        "name": "robot",
        "image": ROOT / "data/torso21_combined/test/robot-only/test/HD1080_SN11848121_10-07-55_left_frame_003810.jpg",
        "annotations": ROOT / "data/torso21_combined/test/robot-only/test/_annotations.coco.json",
        "k230_det": OUT / "robot_k230_detections.bin",
        "k230_seg": OUT / "robot_k230_seg_logits.bin",
        "gt_root": ROOT / "data/torso21_combined/test/robot-only/test",
    },
]


def load_annotations(sample):
    data = json.loads(sample["annotations"].read_text())
    categories = {c["id"]: c["name"].lower() for c in data["categories"]}
    info = next(x for x in data["images"] if x["file_name"] == sample["image"].name)
    anns = [a for a in data["annotations"] if a["image_id"] == info["id"]]
    boxes = []
    for a in anns:
        name = categories[a["category_id"]]
        if name not in LABELS:
            continue
        x, y, w, h = a["bbox"]
        boxes.append((LABELS.index(name), np.array([x, y, x + w, y + h], dtype=np.float32)))
    mask = None
    if info.get("line_mask"):
        mask_path = sample["gt_root"] / info["line_mask"]
        if mask_path.is_file():
            mask = np.asarray(Image.open(mask_path).convert("L")) > 127
    return boxes, mask


def model_output(model, path):
    image = Image.open(path).convert("RGB")
    x = torch.from_numpy(np.asarray(image.resize((MODEL_W, MODEL_H), Image.Resampling.BILINEAR), dtype=np.float32).transpose(2, 0, 1)).unsqueeze(0) / 255.0
    with torch.inference_mode():
        out = model(x)
    det = out["detections"]
    det = det[0] if isinstance(det, tuple) else det
    return image.size, det[0].cpu().numpy(), out["seg_logits"][0, 0].cpu().numpy()


def iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    return float(inter / (area_a + area_b - inter + 1e-9))


def decode(det, size):
    sx, sy = size[0] / MODEL_W, size[1] / MODEL_H
    candidates = []
    for i in range(det.shape[1]):
        cls = int(np.argmax(det[4:, i]))
        score = float(det[4 + cls, i])
        if score < CONF:
            continue
        cx, cy, w, h = det[:4, i] * [sx, sy, sx, sy]
        candidates.append((cls, score, np.array([max(0, cx - w / 2), max(0, cy - h / 2), min(size[0], cx + w / 2), min(size[1], cy + h / 2)], dtype=np.float32)))
    kept = []
    for cls in range(len(LABELS)):
        items = sorted((x for x in candidates if x[0] == cls), key=lambda x: x[1], reverse=True)
        while items and len(kept) < 50:
            current = items.pop(0); kept.append(current)
            items = [x for x in items if iou(current[2], x[2]) < NMS]
    return sorted(kept, key=lambda x: x[1], reverse=True)[:50]


def detection_metrics(pred, gt):
    used = set(); matches = []
    for cls, score, box in sorted(pred, key=lambda x: x[1], reverse=True):
        choices = [(iou(box, gbox), j) for j, (gcls, gbox) in enumerate(gt) if j not in used and gcls == cls]
        if choices:
            best_iou, j = max(choices)
            if best_iou >= 0.5:
                used.add(j); matches.append((cls, score, best_iou))
    tp = len(matches); fp = len(pred) - tp; fn = len(gt) - tp
    precision = tp / (tp + fp) if tp + fp else 1.0
    recall = tp / (tp + fn) if tp + fn else 1.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"tp": tp, "fp": fp, "fn": fn, "precision": precision, "recall": recall, "f1": f1, "matched_mean_iou": float(np.mean([x[2] for x in matches])) if matches else 0.0, "matches": [{"label": LABELS[x[0]], "score": x[1], "iou": x[2]} for x in matches]}


def seg_metrics(pred, gt):
    if gt is None:
        return None
    gt_small = np.asarray(Image.fromarray(gt.astype(np.uint8)).resize((MODEL_W, MODEL_H), Image.Resampling.NEAREST)) > 0
    pred = pred > 0
    inter = np.logical_and(pred, gt_small).sum(); union = np.logical_or(pred, gt_small).sum()
    tp = np.logical_and(pred, gt_small).sum(); fp = np.logical_and(pred, ~gt_small).sum(); fn = np.logical_and(~pred, gt_small).sum()
    return {"pred_positive": int(pred.sum()), "gt_positive": int(gt_small.sum()), "intersection": int(inter), "union": int(union), "iou": float(inter / union) if union else 1.0, "dice": float(2 * inter / (pred.sum() + gt_small.sum())) if pred.sum() + gt_small.sum() else 1.0, "pixel_accuracy": float(np.mean(pred == gt_small)), "precision": float(tp / (tp + fp)) if tp + fp else 1.0, "recall": float(tp / (tp + fn)) if tp + fn else 1.0}


def font(size, bold=False):
    try:
        name = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
        return ImageFont.truetype("/usr/share/fonts/truetype/dejavu/" + name, size)
    except OSError:
        return ImageFont.load_default()


def panel(image_path, title, boxes, mask, gt=False):
    base = Image.open(image_path).convert("RGB")
    w, h = base.size
    if mask is not None:
        mask_img = Image.fromarray((mask.astype(np.uint8) * 255)).resize((w, h), Image.Resampling.NEAREST)
        overlay = Image.new("RGBA", (w, h), (0, 220, 255, 0)); overlay.putalpha(mask_img.point(lambda v: int(v * 0.38)))
        base = Image.alpha_composite(base.convert("RGBA"), overlay)
    draw = ImageDraw.Draw(base)
    colors = ((255, 50, 50), (50, 255, 50), (50, 120, 255))
    for cls, score, box in boxes:
        b = [int(round(v)) for v in box]; color = (0, 180, 0) if gt else colors[cls]
        draw.rectangle(b, outline=color, width=16)
        text = f"{LABELS[cls]}" if gt else f"{LABELS[cls]} {score:.3f}"
        y = max(112, b[1] - 86); bb = draw.textbbox((b[0], y), text, font=font(72, True))
        draw.rectangle((bb[0] - 8, bb[1] - 4, bb[2] + 8, bb[3] + 4), fill=(255, 255, 255, 220)); draw.text((b[0], y), text, fill=color, font=font(72, True))
    draw.rectangle((0, 0, w, 108), fill=(255, 255, 255, 235)); draw.text((24, 18), title, fill=(0, 0, 0), font=font(58, True))
    return base.convert("RGB")


def render(sample, gt_boxes, gt_mask, pc_boxes, pc_mask, k_boxes, k_mask):
    image = sample["image"]; w, h = Image.open(image).size
    gt_vis = panel(image, "Ground truth | green boxes + cyan line mask" if gt_mask is not None else "Ground truth | green boxes (no line-mask annotation)", [(c, 1.0, b) for c, b in gt_boxes], gt_mask, gt=True)
    pc_vis = panel(image, "PC original weights | detection + line segmentation", pc_boxes, pc_mask)
    k_vis = panel(image, "K230 KModel | detection + line segmentation", k_boxes, k_mask)
    combined = Image.new("RGB", (w * 3, h), "white"); combined.paste(gt_vis, (0, 0)); combined.paste(pc_vis, (w, 0)); combined.paste(k_vis, (w * 2, 0))
    combined.save(OUT / f"{sample['name']}_gt_pc_k230_det_seg.jpg", quality=95, subsampling=0)


def render_summary():
    """Stack the two three-panel comparisons into one overview image."""
    names = ["ball_goalpost_line", "robot"]
    rows = []
    for name in names:
        image = Image.open(OUT / f"{name}_gt_pc_k230_det_seg.jpg").convert("RGB")
        # Both source images are 16:9; normalize each row to 5760x1080 so
        # every individual panel has the same 1920x1080 display size.
        image = image.resize((5760, 1080), Image.Resampling.LANCZOS)
        rows.append(image)
    summary = Image.new("RGB", (5760, 2160), "white")
    summary.paste(rows[0], (0, 0)); summary.paste(rows[1], (0, 1080))
    summary.save(OUT / "torso21_selected_gt_pc_k230_summary.jpg", quality=95, subsampling=0)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    model = YOLO11MultiTask(ROOT / "yolo/yolo11n.pt", device="cpu").eval()
    ckpt = torch.load(ROOT / "runs/yolo_total100/yolo11_multitask.pt", map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["model"], strict=True); model.detector.export = True
    report = {}
    for sample in SAMPLES:
        gt_boxes, gt_mask = load_annotations(sample)
        size, pc_det, pc_seg = model_output(model, sample["image"])
        k_det = np.fromfile(sample["k230_det"], dtype=np.float32).reshape(1, 7, 5040)[0]
        k_seg = np.fromfile(sample["k230_seg"], dtype=np.float32).reshape(1, 1, MODEL_H, MODEL_W)[0, 0]
        pc_boxes, k_boxes = decode(pc_det, size), decode(k_det, size)
        report[sample["name"]] = {"image": str(sample["image"]), "ground_truth": [{"label": LABELS[c], "box_xyxy": b.tolist()} for c, b in gt_boxes], "pc": {"detections": [{"label": LABELS[c], "score": s, "box_xyxy": b.tolist()} for c, s, b in pc_boxes], "detection_metrics": detection_metrics(pc_boxes, gt_boxes), "segmentation_metrics": seg_metrics(pc_seg, gt_mask)}, "k230": {"detections": [{"label": LABELS[c], "score": s, "box_xyxy": b.tolist()} for c, s, b in k_boxes], "detection_metrics": detection_metrics(k_boxes, gt_boxes), "segmentation_metrics": seg_metrics(k_seg, gt_mask)}, "segmentation_ground_truth_available": gt_mask is not None}
        render(sample, gt_boxes, gt_mask, pc_boxes, pc_seg > 0, k_boxes, k_seg > 0)
    (OUT / "evaluation_report.json").write_text(json.dumps(report, indent=2))
    render_summary()
    print(json.dumps(report, indent=2))


if __name__ == "__main__": main()
