"""Compare original PyTorch weights against the K230 output for one image."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from multitask_model import YOLO11MultiTask


ROOT = Path(__file__).resolve().parents[1]
IMAGE = ROOT / "data" / "torso21_combined" / "test" / "lack-of-robot" / "hust__valid__2015.jpg"
WEIGHTS = ROOT / "runs" / "yolo_total100" / "yolo11_multitask.pt"
K230_DET = ROOT / "runs" / "canmv_offline" / "k230_detections.bin"
K230_SEG = ROOT / "runs" / "canmv_offline" / "k230_seg_logits.bin"
OUT = ROOT / "runs" / "canmv_offline"
MODEL_W, MODEL_H = 640, 384
LABELS = ("ball", "robot", "goalpost")
CONF = 0.25
NMS = 0.45


def iou(a: np.ndarray, b: np.ndarray) -> float:
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    aa = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    ab = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    return float(inter / (aa + ab - inter + 1e-9))


def decode(pred: np.ndarray, source_w: int, source_h: int):
    sx, sy = source_w / MODEL_W, source_h / MODEL_H
    candidates = []
    for i in range(pred.shape[1]):
        cls = int(np.argmax(pred[4:, i]))
        score = float(pred[4 + cls, i])
        if score < CONF:
            continue
        cx, cy, bw, bh = pred[:4, i] * [sx, sy, sx, sy]
        box = np.array([max(0, cx - bw / 2), max(0, cy - bh / 2),
                        min(source_w, cx + bw / 2), min(source_h, cy + bh / 2)], dtype=np.float32)
        candidates.append((cls, score, box))
    kept = []
    for cls in range(len(LABELS)):
        items = sorted((x for x in candidates if x[0] == cls), key=lambda x: x[1], reverse=True)
        while items and len(kept) < 50:
            cur = items.pop(0)
            kept.append(cur)
            items = [x for x in items if iou(cur[2], x[2]) < NMS]
    return sorted(kept, key=lambda x: x[1], reverse=True)[:50]


def summarize(results):
    return [{"label": LABELS[c], "score": float(s), "box_xyxy": [float(v) for v in b]} for c, s, b in results]


def draw_results(results, path: Path):
    image = Image.open(IMAGE).convert("RGB")
    draw = ImageDraw.Draw(image)
    for cls, score, box in results:
        b = [int(round(v)) for v in box]
        draw.rectangle(b, outline=(255, 0, 0), width=8)
        draw.text((b[0], max(0, b[1] - 28)), f"{LABELS[cls]} {score:.3f}", fill=(255, 0, 0))
    image.save(path, quality=95)


def draw_overlay(results, mask: np.ndarray, title: str, path: Path):
    """Draw detections and the model-resolution white-line mask together."""
    base = Image.open(IMAGE).convert("RGB")
    # Nearest-neighbour enlargement preserves the binary segmentation edges.
    mask_img = Image.fromarray((mask.astype(np.uint8) * 255), mode="L")
    mask_img = mask_img.resize(base.size, Image.Resampling.NEAREST)
    overlay = Image.new("RGBA", base.size, (255, 220, 0, 0))
    overlay.putalpha(mask_img.point(lambda value: int(value * 0.36)))
    base = Image.alpha_composite(base.convert("RGBA"), overlay)
    draw = ImageDraw.Draw(base)
    try:
        title_font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 56)
        label_font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 72)
    except OSError:
        title_font = ImageFont.load_default()
        label_font = ImageFont.load_default()
    colors = ((255, 50, 50), (50, 255, 50), (50, 120, 255))
    for cls, score, box in results:
        b = [int(round(v)) for v in box]
        draw.rectangle(b, outline=colors[cls], width=16)
        text = f"{LABELS[cls]} {score:.3f}"
        tx, ty = b[0] + 4, max(100, b[1] - 82)
        bbox = draw.textbbox((tx, ty), text, font=label_font)
        draw.rectangle((bbox[0] - 6, bbox[1] - 4, bbox[2] + 6, bbox[3] + 4), fill=(255, 255, 255, 210))
        draw.text((tx, ty), text, fill=colors[cls], font=label_font)
    draw.rectangle((0, 0, base.width, 100), fill=(255, 255, 255, 235))
    draw.text((24, 18), title, fill=(0, 0, 0), font=title_font)
    base.convert("RGB").save(path, quality=95, subsampling=0)


def main():
    image = Image.open(IMAGE).convert("RGB")
    source_w, source_h = image.size
    resized = image.resize((MODEL_W, MODEL_H), Image.Resampling.BILINEAR)
    x = torch.from_numpy(np.asarray(resized, dtype=np.float32).transpose(2, 0, 1)).unsqueeze(0) / 255.0

    model = YOLO11MultiTask(ROOT / "yolo" / "yolo11n.pt", device="cpu").eval()
    checkpoint = torch.load(WEIGHTS, map_location="cpu", weights_only=False)
    model.load_state_dict(checkpoint["model"], strict=True)
    model.detector.export = True
    with torch.inference_mode():
        output = model(x)
    pc_det = output["detections"]
    pc_det = pc_det[0] if isinstance(pc_det, tuple) else pc_det
    pc_det = pc_det[0].cpu().numpy()
    pc_seg = output["seg_logits"][0, 0].cpu().numpy()

    k230_det = np.fromfile(K230_DET, dtype=np.float32).reshape(1, 7, 5040)[0]
    k230_seg = np.fromfile(K230_SEG, dtype=np.float32).reshape(1, 1, MODEL_H, MODEL_W)[0, 0]
    pc_results = decode(pc_det, source_w, source_h)
    k230_results = decode(k230_det, source_w, source_h)
    pc_mask, k230_mask = pc_seg > 0, k230_seg > 0
    intersection = np.logical_and(pc_mask, k230_mask).sum()
    union = np.logical_or(pc_mask, k230_mask).sum()

    raw_det_diff = pc_det - k230_det
    raw_seg_diff = pc_seg - k230_seg
    report = {
        "image": str(IMAGE),
        "weights": str(WEIGHTS),
        "k230_model_outputs": {"detections": str(K230_DET), "seg_logits": str(K230_SEG)},
        "input": {"source": [source_w, source_h], "model": [MODEL_W, MODEL_H], "preprocess": "RGB, direct bilinear resize, /255"},
        "pc_detections": summarize(pc_results),
        "k230_detections": summarize(k230_results),
        "raw_output": {
            "det_mae": float(np.mean(np.abs(raw_det_diff))),
            "det_max_abs": float(np.max(np.abs(raw_det_diff))),
            "det_cosine": float(np.dot(pc_det.ravel(), k230_det.ravel()) / (np.linalg.norm(pc_det) * np.linalg.norm(k230_det) + 1e-12)),
            "seg_mae": float(np.mean(np.abs(raw_seg_diff))),
            "seg_max_abs": float(np.max(np.abs(raw_seg_diff))),
            "seg_cosine": float(np.dot(pc_seg.ravel(), k230_seg.ravel()) / (np.linalg.norm(pc_seg) * np.linalg.norm(k230_seg) + 1e-12)),
        },
        "segmentation_binary": {
            "pc_positive": int(pc_mask.sum()), "k230_positive": int(k230_mask.sum()),
            "intersection": int(intersection), "union": int(union),
            "iou": float(intersection / union) if union else 1.0,
            "pixel_agreement": float(np.mean(pc_mask == k230_mask)),
        },
    }
    if pc_results and k230_results:
        report["top_detection_iou"] = iou(pc_results[0][2], k230_results[0][2])
        report["top_detection_score_abs_diff"] = abs(pc_results[0][1] - k230_results[0][1])
    (OUT / "pc_k230_comparison.json").write_text(json.dumps(report, indent=2))
    draw_results(pc_results, OUT / "hust__valid__2015_pc_result.jpg")
    Image.fromarray((pc_mask.astype(np.uint8) * 255)).save(OUT / "hust__valid__2015_pc_white_line.png")
    pc_overlay = OUT / "hust__valid__2015_pc_det_seg.jpg"
    k230_overlay = OUT / "hust__valid__2015_k230_det_seg.jpg"
    draw_overlay(pc_results, pc_mask, "PC original weights | detection + white-line segmentation", pc_overlay)
    draw_overlay(k230_results, k230_mask, "K230 KModel | detection + white-line segmentation", k230_overlay)

    # One large side-by-side comparison image.  Both panels have identical
    # source dimensions, overlays, and a common separator/title bar.
    pc_img = Image.open(pc_overlay).convert("RGB")
    k230_img = Image.open(k230_overlay).convert("RGB")
    if pc_img.size != k230_img.size:
        raise RuntimeError(f"overlay size mismatch: {pc_img.size} vs {k230_img.size}")
    combined = Image.new("RGB", (pc_img.width * 2, pc_img.height), "white")
    combined.paste(pc_img, (0, 0))
    combined.paste(k230_img, (pc_img.width, 0))
    combined.save(OUT / "hust__valid__2015_pc_vs_k230_det_seg.jpg", quality=95, subsampling=0)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
