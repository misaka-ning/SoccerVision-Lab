"""Train the custom YOLO11n detector + white-line semantic head.

The dataset is the rearranged COCO layout at ``../data/rearrange`` relative to
the project root. Detection uses three classes (ball, robot, goalpost), while
``line_masks`` supplies the independent binary semantic target.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from multitask_model import YOLO11MultiTask


ROOT = Path(__file__).resolve().parents[1]


class RearrangedDataset(Dataset):
    def __init__(self, root: Path, split: str, size: tuple[int, int]) -> None:
        self.root, self.split, self.size = root, split, size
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
            labels.append([cls])
        return image_tensor, mask_tensor, torch.tensor(labels, dtype=torch.float32).reshape(-1, 1), torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4)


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
    p.add_argument("--dataset", type=Path, default=ROOT / "data" / "rearrange")
    p.add_argument("--weights", type=Path, default=ROOT / "yolo" / "yolo11n.pt")
    p.add_argument("--output", type=Path, default=ROOT / "runs" / "yolo11_multitask.pt")
    p.add_argument("--epochs", type=int, default=100); p.add_argument("--batch", type=int, default=8)
    p.add_argument("--imgsz", type=int, default=384); p.add_argument("--device", default="cpu")
    p.add_argument("--seg-weight", type=float, default=1.0); p.add_argument("--smoke-test", action="store_true")
    args = p.parse_args()
    device = torch.device(args.device if args.device != "cuda" or torch.cuda.is_available() else "cpu")
    model = YOLO11MultiTask(args.weights, device=str(device)).train()
    from ultralytics.cfg import get_cfg
    model.detector.args = get_cfg()
    # Keep the VGA aspect ratio: height=imgsz, width=imgsz*640/384.
    ds = RearrangedDataset(args.dataset, "train", (args.imgsz, round(args.imgsz * 5 / 3)))
    loader = DataLoader(ds, batch_size=args.batch, shuffle=True, num_workers=0, collate_fn=collate)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
    for epoch in range(args.epochs):
        for step, (images, masks, cls, boxes, batch_idx) in enumerate(loader):
            images, masks = images.to(device), masks.to(device)
            batch = {"img": images, "cls": cls.to(device), "bboxes": boxes.to(device), "batch_idx": batch_idx.to(device)}
            out = model(images)
            det_loss, _ = model.detector.loss(batch, out["detections"])
            det_loss = det_loss.sum()
            seg_loss = model.segmentation_loss(out["seg_logits"], masks)
            loss = det_loss + args.seg_weight * seg_loss
            optimizer.zero_grad(set_to_none=True); loss.backward(); optimizer.step()
            if step % 20 == 0: print(f"epoch={epoch+1} step={step} det={det_loss.item():.4f} seg={seg_loss.item():.4f}", flush=True)
            if args.smoke_test: break
        if args.smoke_test: break
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": model.state_dict(), "detection_names": list(model.detection_names), "segmentation": ["background", "white_line"]}, args.output)
    print(f"saved {args.output}")


if __name__ == "__main__": main()
