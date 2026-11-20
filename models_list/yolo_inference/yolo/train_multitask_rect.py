"""Train the custom YOLO11n detector + white-line semantic head.

The dataset is the rearranged COCO layout at ``../data/rearrange`` relative to
the project root. Detection uses three classes (ball, robot, goalpost), while
``line_masks`` supplies the independent binary semantic target.
"""
from __future__ import annotations

import argparse
import hashlib
import os
import time
import json
from pathlib import Path
import random
import sys

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from multitask_model_rect import YOLO11MultiTask


ROOT = Path(__file__).resolve().parents[1]
from augmentations_rect import JointAugmentation, get_augmentation_config


class RearrangedDataset(Dataset):
    def __init__(self, root: Path, split: str, size: tuple[int, int], *, train: bool = False) -> None:
        self.root, self.split, self.size, self.train = root, split, size, train
        self.augmentation = JointAugmentation(get_augmentation_config("medium")) if train else None
        split_root = root / split
        coco = json.loads((split_root / "_annotations.coco.json").read_text())
        names = {int(c["id"]): str(c["name"]).lower() for c in coco["categories"]}
        self.items = []
        grouped: dict[int, list[dict]] = {}
        for ann in coco["annotations"]:
            grouped.setdefault(int(ann["image_id"]), []).append(ann)
        for image in coco["images"]:
            anns = []
            for ann in grouped.get(int(image["id"]), []):
                name = names[int(ann["category_id"])]
                if name == "ball": cls = 0
                elif name == "robot": cls = 1
                elif name == "goalpost": cls = 2
                else: continue
                anns.append((cls, ann["bbox"]))
            self.items.append((image, anns))

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        image, anns = self.items[index]
        split_root = self.root / self.split
        with Image.open(split_root / image["file_name"]) as im:
            im = im.convert("RGB")
            src_w, src_h = im.size
            im = im.resize((self.size[1], self.size[0]), Image.Resampling.BILINEAR)
            image_tensor = torch.from_numpy(np.asarray(im).copy()).permute(2, 0, 1).float() / 255
        mask_path = split_root / image["line_mask"]
        with Image.open(mask_path) as mask:
            mask = mask.convert("L").resize((self.size[1], self.size[0]), Image.Resampling.NEAREST)
            mask_tensor = torch.from_numpy((np.asarray(mask) > 127).astype(np.float32))
        boxes, labels = [], []
        sx, sy = self.size[1] / src_w, self.size[0] / src_h
        for cls, (x, y, w, h) in anns:
            boxes.append([((x + w / 2) * sx) / self.size[1], ((y + h / 2) * sy) / self.size[0],
                          w * sx / self.size[1], h * sy / self.size[0]])
            labels.append(cls)
        labels_tensor = torch.tensor(labels, dtype=torch.long).reshape(-1)
        boxes_tensor = torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4)
        if self.augmentation is not None:
            image_tensor, mask_tensor, boxes_tensor, labels_tensor = self.augmentation(
                image_tensor, mask_tensor.long(), boxes_tensor, labels_tensor
            )
        return image_tensor, mask_tensor.float(), labels_tensor.float().reshape(-1, 1), boxes_tensor.reshape(-1, 4)


def collate(batch):
    images, masks, classes, boxes, batch_idx = [], [], [], [], []
    for i, (image, mask, cls, box) in enumerate(batch):
        images.append(image); masks.append(mask)
        if len(cls): classes.append(cls); boxes.append(box); batch_idx.append(torch.full((len(cls),), i, dtype=torch.long))
    return (torch.stack(images), torch.stack(masks),
            torch.cat(classes) if classes else torch.zeros((0, 1)),
            torch.cat(boxes) if boxes else torch.zeros((0, 4)),
            torch.cat(batch_idx) if batch_idx else torch.zeros((0,), dtype=torch.long))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", type=Path, default=Path("/tmp/wujiasheng/torso21_combined"))
    p.add_argument("--weights", type=Path, default=ROOT / "yolo" / "yolo11n.pt")
    p.add_argument("--output", type=Path, default=ROOT / "runs" / "yolo11_multitask.pt")
    p.add_argument("--epochs", type=int, default=5); p.add_argument("--batch", type=int, default=2)
    p.add_argument("--height", type=int, default=384); p.add_argument("--width", type=int, default=512); p.add_argument("--device", default="cpu")
    p.add_argument("--seg-weight", type=float, default=1.0); p.add_argument("--lr", type=float, default=1e-4); p.add_argument("--weight-decay", type=float, default=1e-4); p.add_argument("--workers", type=int, default=4); p.add_argument("--smoke-test", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    if min(args.height, args.width) <= 0 or args.height % 32 or args.width % 32:
        p.error("height and width must be positive multiples of 32")
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    torch.set_num_threads(4)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.exists():
        raise FileExistsError(f"Refusing to overwrite {args.output}")
    device = torch.device(args.device if args.device != "cuda" or torch.cuda.is_available() else "cpu")
    model = YOLO11MultiTask(args.weights, device=str(device)).train()
    from ultralytics.cfg import get_cfg
    model.detector.args = get_cfg()
    # Explicit height/width; PIL resize uses (width, height).
    ds = RearrangedDataset(args.dataset, "train", (args.height, args.width), train=True)
    loader = DataLoader(ds, batch_size=args.batch, shuffle=True, num_workers=args.workers, persistent_workers=args.workers > 0, pin_memory=device.type == "cuda", collate_fn=collate)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    amp_enabled = device.type == "cuda"
    scaler = torch.cuda.amp.GradScaler(enabled=amp_enabled)
    config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    config.update(input_nchw=[args.batch, 3, args.height, args.width],
                  train_images=len(ds), cuda_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"),
                  initialization="fine-tune existing 384x384 total100 checkpoint",
                  weights_sha256=hashlib.sha256(args.weights.read_bytes()).hexdigest(),
                  script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  model_sha256=hashlib.sha256((Path(__file__).parent / "multitask_model_rect.py").read_bytes()).hexdigest(),
                  augmentation_sha256=hashlib.sha256((Path(__file__).parent / "augmentations_rect.py").read_bytes()).hexdigest(),
                  augmentation="medium", resize="PIL bilinear direct resize",
                  segmentation_logits_hw=[96, 96], torch_version=torch.__version__)
    (args.output.parent / "run_config.json").write_text(json.dumps(config, indent=2))
    print("RUN_CONFIG " + json.dumps(config), flush=True)
    for epoch in range(args.epochs):
        started = time.monotonic()
        det_total = seg_total = seen = 0

        for step, (images, masks, cls, boxes, batch_idx) in enumerate(loader):
            assert tuple(images.shape[1:]) == (3, args.height, args.width)
            images, masks = images.to(device), masks.to(device)
            batch = {"img": images, "cls": cls.to(device), "bboxes": boxes.to(device), "batch_idx": batch_idx.to(device)}
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp_enabled):
                out = model(images)
                det_loss, _ = model.detector.loss(batch, out["detections"])
                det_loss = det_loss.sum()
                seg_loss = model.segmentation_loss(out["seg_logits"], masks)
                loss = det_loss + args.seg_weight * seg_loss
            if not torch.isfinite(loss).item():
                raise RuntimeError(f"Non-finite loss at epoch={epoch+1}, step={step}")
            det_total += det_loss.item() * len(images)
            seg_total += seg_loss.item() * len(images)
            seen += len(images)
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 0.1)
            scaler.step(optimizer); scaler.update()
            if step % 20 == 0: print(f"epoch={epoch+1} step={step} det={det_loss.item():.4f} seg={seg_loss.item():.4f}", flush=True)
            if args.smoke_test and step >= 19: break
        scheduler.step()
        payload = {"model": model.state_dict(), "detection_names": list(model.detection_names),
                   "segmentation": ["background", "white_line"], "epoch": epoch + 1,
                   "run_config": config, "optimizer": optimizer.state_dict(),
                   "scheduler": scheduler.state_dict(), "scaler": scaler.state_dict()}
        temporary = args.output.with_suffix(".tmp.pt")
        torch.save(payload, temporary)
        temporary.replace(args.output)
        metrics = {"epoch": epoch + 1, "images": seen, "det_loss": det_total / seen,
                   "seg_loss": seg_total / seen, "seconds": time.monotonic() - started,
                   "learning_rate": optimizer.param_groups[0]["lr"]}
        with (args.output.parent / "history.jsonl").open("a") as f:
            f.write(json.dumps(metrics) + "\n")
        print("EPOCH_COMPLETE " + json.dumps(metrics), flush=True)
        if args.smoke_test: break
    args.output.parent.mkdir(parents=True, exist_ok=True)
    print(f"saved {args.output}")


if __name__ == "__main__": main()
