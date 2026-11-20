"""Train YOLO11n multi-task model for 10 epochs and visualize 16 valid samples."""
from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw
from torch.utils.data import DataLoader
from torchvision.ops import nms

from multitask_model import YOLO11MultiTask
from train_multitask import RearrangedDataset, collate

ROOT = Path(__file__).resolve().parents[1]


def draw_result(image, mask, boxes, scores, labels, path):
    image = image.convert("RGBA")
    overlay = Image.fromarray(np.zeros((*mask.shape, 4), dtype=np.uint8), "RGBA")
    overlay_array = np.asarray(overlay).copy()
    overlay_array[mask] = (255, 255, 0, 105)
    image = Image.alpha_composite(image, Image.fromarray(overlay_array, "RGBA"))
    draw = ImageDraw.Draw(image)
    names = ("ball", "robot", "goalpost")
    for box, score, label in zip(boxes, scores, labels):
        x1, y1, x2, y2 = box
        draw.rectangle((x1, y1, x2, y2), outline=(255, 40, 40, 255), width=2)
        draw.text((x1 + 2, max(0, y1 - 15)), f"{names[label]} {score:.2f}", fill=(255, 40, 40, 255))
    image.convert("RGB").save(path, quality=95)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", type=Path, default=ROOT / "data" / "rearrange")
    p.add_argument("--weights", type=Path, default=ROOT / "yolo" / "yolo11n.pt")
    p.add_argument("--output", type=Path, default=ROOT / "yolo" / "train10_visualize")
    p.add_argument("--epochs", type=int, default=10); p.add_argument("--batch", type=int, default=8)
    p.add_argument("--imgsz", type=int, default=384); p.add_argument("--device", default="cuda:0")
    p.add_argument("--seed", type=int, default=42); p.add_argument("--workers", type=int, default=2)
    args = p.parse_args(); random.seed(args.seed); torch.manual_seed(args.seed)
    device = torch.device(args.device if args.device.startswith("cuda") and torch.cuda.is_available() else "cpu")
    if device.type == "cpu": print("WARNING: CUDA unavailable; falling back to CPU", flush=True)
    out = args.output; out.mkdir(parents=True, exist_ok=True)
    model = YOLO11MultiTask(args.weights, device=str(device)).train()
    from ultralytics.cfg import get_cfg
    model.detector.args = get_cfg()
    size = (args.imgsz, round(args.imgsz * 5 / 3))
    train_ds = RearrangedDataset(args.dataset, "train", size)
    loader = DataLoader(train_ds, batch_size=args.batch, shuffle=True, num_workers=args.workers,
                        pin_memory=device.type == "cuda", collate_fn=collate)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
    history = []
    for epoch in range(args.epochs):
        start, det_sum, seg_sum, count = time.time(), 0.0, 0.0, 0
        for images, masks, cls, boxes, batch_idx in loader:
            images, masks = images.to(device, non_blocking=True), masks.to(device, non_blocking=True)
            batch = {"img": images, "cls": cls.to(device), "bboxes": boxes.to(device), "batch_idx": batch_idx.to(device)}
            pred = model(images)
            det_loss, _ = model.detector.loss(batch, pred["detections"]); det_loss = det_loss.sum()
            seg_loss = model.segmentation_loss(pred["seg_logits"], masks)
            loss = det_loss + seg_loss
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
            det_sum += det_loss.item(); seg_sum += seg_loss.item(); count += 1
        rec = {"epoch": epoch + 1, "det_loss": det_sum / count, "seg_loss": seg_sum / count, "seconds": time.time() - start}
        history.append(rec); print(rec, flush=True)
    torch.save({"model": model.state_dict(), "epochs": args.epochs, "history": history}, out / "checkpoint_final.pt")
    (out / "train_history.json").write_text(json.dumps(history, indent=2))

    # Fixed random validation sample for reproducible visual comparison.
    model.eval(); model.detector.export = True
    valid_ds = RearrangedDataset(args.dataset, "valid", size)
    indices = random.Random(args.seed).sample(range(len(valid_ds)), 16)
    vis_dir = out / "valid_random16"; vis_dir.mkdir(exist_ok=True)
    for rank, index in enumerate(indices, 1):
        image, mask, _cls, _boxes = valid_ds[index]
        with torch.inference_mode(): pred = model(image.unsqueeze(0).to(device))
        det = pred["detections"][0] if isinstance(pred["detections"], tuple) else pred["detections"]
        det = det[0].detach().cpu(); boxes = det[:4].T; scores_all = det[4:].T
        scores, labels = scores_all.max(dim=1); keep = scores > 0.25
        boxes, scores, labels = boxes[keep], scores[keep], labels[keep]
        if len(boxes):
            xywh = boxes; xyxy = torch.stack((xywh[:, 0] - xywh[:, 2] / 2, xywh[:, 1] - xywh[:, 3] / 2,
                                               xywh[:, 0] + xywh[:, 2] / 2, xywh[:, 1] + xywh[:, 3] / 2), 1)
            keep_nms = nms(xyxy, scores, 0.5)[:50]; xyxy, scores, labels = xyxy[keep_nms], scores[keep_nms], labels[keep_nms]
        else: xyxy = torch.zeros((0, 4))
        mask_np = (pred["seg_logits"][0, 0].sigmoid().cpu().numpy() > 0.5)
        draw_result(Image.fromarray((image.permute(1, 2, 0).numpy() * 255).astype(np.uint8)), mask_np,
                    xyxy.tolist(), scores.tolist(), labels.tolist(),
                    vis_dir / f"{rank:02d}_{Path(valid_ds.items[index][0]['file_name']).stem}.jpg")
    print(f"saved checkpoint and 16 validation visualizations under {out}")


if __name__ == "__main__": main()
