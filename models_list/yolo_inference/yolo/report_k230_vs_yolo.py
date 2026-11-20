"""Aggregate full K230 quantized results and compare with saved YOLO11 metrics."""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "runs/full_eval_serial"
OUT = ROOT / "runs/k230_vs_yolo_report"
K230_MODEL = ROOT / "runs/optimized/yolo11_multitask_384x288_uint8_nchw.kmodel"
YOLO_REPORT = ROOT / "result/reference_v3_native_eval_20260910/comparison_metrics.json"
W, H = 384, 288
LABELS = ("ball", "robot", "goalpost")


def result_map():
    out = {}
    for p in RUN.glob("batch_*/*.json"):
        try:
            out[p.stem] = json.loads(p.read_text())
        except json.JSONDecodeError:
            pass
    return out


def mask_map():
    return {p.stem: p for p in RUN.glob("batch_*/*.mask")}


def dataset_eval(root: Path, result_by_stem: dict, masks: dict, has_line_mask: bool):
    coco = COCO(str(root / "_annotations.coco.json"))
    cats = {c["id"]: c["name"].lower() for c in coco.loadCats(coco.getCatIds())}
    images = coco.loadImgs(coco.getImgIds())
    image_by_name = {x["file_name"]: x for x in images}
    predictions = []
    per_class = defaultdict(lambda: {"images": 0, "detections": 0, "matched": 0, "ious": []})
    for image in images:
        stem = Path(image["file_name"]).stem
        result = result_by_stem.get(stem, {})
        result_w = float(result.get("width", W) or W)
        result_h = float(result.get("height", H) or H)
        sx, sy = image["width"] / result_w, image["height"] / result_h
        for d in result.get("detections", []):
            cls = LABELS.index(d["label"])
            x1, y1, x2, y2 = d["box_xyxy"]
            x1, x2, y1, y2 = x1 * sx, x2 * sx, y1 * sy, y2 * sy
            cat_id = next((k for k, v in cats.items() if v == LABELS[cls]), None)
            if cat_id is not None:
                predictions.append({"image_id": image["id"], "category_id": cat_id, "bbox": [x1, y1, x2 - x1, y2 - y1], "score": d["score"]})
            per_class[d["label"]]["detections"] += 1
    if predictions:
        evaluator = COCOeval(coco, coco.loadRes(predictions), "bbox")
        evaluator.params.imgIds = [x["id"] for x in images]
        evaluator.evaluate(); evaluator.accumulate(); evaluator.summarize()
        stats = evaluator.stats
        map_5095, ap50, ap75, ar100 = [float(stats[i]) for i in (0, 1, 2, 8)]
        per_class_ap = {}
        for cls, label in enumerate(LABELS):
            cat_id = next((k for k, v in cats.items() if v == label), None)
            if cat_id is None: continue
            ev = COCOeval(coco, coco.loadRes(predictions), "bbox")
            ev.params.imgIds = [x["id"] for x in images]; ev.params.catIds = [cat_id]
            ev.evaluate(); ev.accumulate(); ev.summarize()
            per_class_ap[label] = float(ev.stats[0])
    else:
        map_5095 = ap50 = ap75 = ar100 = 0.0; per_class_ap = {}

    det_counts = {label: {"gt": 0, "pred": 0, "tp_iou50": 0, "fp": 0, "fn": 0} for label in LABELS}
    for image in images:
        gt_by_cls = defaultdict(list)
        for ann in coco.loadAnns(coco.getAnnIds(imgIds=[image["id"]])):
            label = cats[ann["category_id"]]
            if label not in LABELS: continue
            x, y, w, h = ann["bbox"]; gt_by_cls[label].append([x, y, x + w, y + h]); det_counts[label]["gt"] += 1
        pred_by_cls = defaultdict(list)
        result = result_by_stem.get(Path(image["file_name"]).stem, {})
        sx = image["width"] / float(result.get("width", W) or W)
        sy = image["height"] / float(result.get("height", H) or H)
        for d in result.get("detections", []):
            d = dict(d)
            x1, y1, x2, y2 = d["box_xyxy"]
            d["box_xyxy"] = [x1 * sx, y1 * sy, x2 * sx, y2 * sy]
            pred_by_cls[d["label"]].append(d)
            det_counts[d["label"]]["pred"] += 1
        for label in LABELS:
            used = set()
            for d in sorted(pred_by_cls[label], key=lambda x: x["score"], reverse=True):
                box = d["box_xyxy"]; choices = [(iou(box, g), j) for j, g in enumerate(gt_by_cls[label]) if j not in used]
                if choices and max(choices)[0] >= 0.5:
                    v, j = max(choices); used.add(j); det_counts[label]["tp_iou50"] += 1
            det_counts[label]["fp"] += len(pred_by_cls[label]) - len(used); det_counts[label]["fn"] += len(gt_by_cls[label]) - len(used)

    seg = None
    if has_line_mask:
        inter = union = pred_pos = gt_pos = equal = total = 0
        for image in images:
            stem = Path(image["file_name"]).stem
            gt_path = root / image["line_mask"]
            gt = np.asarray(Image.open(gt_path).convert("L").resize((W, H), Image.Resampling.NEAREST)) > 127
            raw = masks.get(stem)
            pred = np.zeros(W * H, dtype=bool)
            if raw and raw.stat().st_size >= (W * H + 7) // 8:
                packed = raw.read_bytes()[: (W * H + 7) // 8]
                for i in range(W * H): pred[i] = bool(packed[i >> 3] & (1 << (i & 7)))
            pred = pred.reshape(H, W); inter += np.logical_and(pred, gt).sum(); union += np.logical_or(pred, gt).sum(); pred_pos += pred.sum(); gt_pos += gt.sum(); equal += np.sum(pred == gt); total += gt.size
        seg = {"pred_positive": int(pred_pos), "gt_positive": int(gt_pos), "iou": float(inter / union) if union else 1.0, "dice": float(2 * inter / (pred_pos + gt_pos)) if pred_pos + gt_pos else 1.0, "pixel_accuracy": float(equal / total) if total else 1.0}
    return {"images": len(images), "coco_map_50_95": map_5095, "coco_ap50": ap50, "coco_ap75": ap75, "coco_ar100": ar100, "per_class_ap_50_95": per_class_ap, "detection_at_iou50": det_counts, "line_segmentation": seg}


def iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1]); x2, y2 = min(a[2], b[2]), min(a[3], b[3]); inter = max(0, x2 - x1) * max(0, y2 - y1); aa = max(0, a[2] - a[0]) * max(0, a[3] - a[1]); ab = max(0, b[2] - b[0]) * max(0, b[3] - b[1]); return inter / (aa + ab - inter + 1e-9)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    results, masks = result_map(), mask_map()
    lack = ROOT / "data/torso21_combined/test/lack-of-robot"
    robot = ROOT / "data/torso21_combined/test/robot-only/test"
    k230 = {"lack_of_robot": dataset_eval(lack, results, masks, True), "robot_only": dataset_eval(robot, results, masks, False)}
    saved = json.loads(YOLO_REPORT.read_text())
    yolo = {"lack_of_robot": saved["lack_of_robot"]["yolo11"], "robot_only": saved["robot_only"]["yolo11"]}
    report = {"evaluation": {"k230_model": str(K230_MODEL), "k230_input": [W, H], "k230_preprocess": "host bilinear resize to 384x288 JPEG, K230 uint8 NCHW KModel", "pc_reference": str(YOLO_REPORT), "pc_reference_note": "saved YOLO11 metrics are PC baseline metrics; no separate PC nncase-quantized full-test artifact was found"}, "k230_quantized": k230, "pc_yolo11_reference": yolo}
    (OUT / "report.json").write_text(json.dumps(report, indent=2))
    md = ["# K230 量化结果 vs PC YOLO11 结果", "", "> K230 结果来自 912 张测试集的实际板端推理。PC 结果采用工程中已有的 YOLO11 指标；当前没有发现独立的 PC nncase 量化全量结果，因此不将 PC 指标标记为同一量化链路。", "", "| 数据集 | 指标 | K230 INT8 | PC YOLO11 | 差值 K230-PC |", "|---|---:|---:|---:|---:|"]
    for ds, title in (("lack_of_robot", "lack-of-robot"), ("robot_only", "robot-only")):
        for key, label in (("coco_map_50_95", "COCO mAP50:95"), ("coco_ap50", "AP50"), ("coco_ap75", "AP75"), ("coco_ar100", "AR100")):
            a, b = k230[ds][key], yolo[ds][key]; md.append(f"| {title} | {label} | {a:.4f} | {b:.4f} | {a-b:+.4f} |")
        if k230[ds]["line_segmentation"]:
            for key, label in (("iou", "白线 IoU"), ("dice", "白线 Dice"), ("pixel_accuracy", "白线像素准确率")):
                a, b = k230[ds]["line_segmentation"][key], yolo[ds].get("line_" + key, None); md.append(f"| {title} | {label} | {a:.4f} | {b:.4f} | {a-b:+.4f} |" if b is not None else f"| {title} | {label} | {a:.4f} | — | — |")
        md.append("")
    md += ["## K230 按类别检测 AP", "", "| 数据集 | ball | robot | goalpost |", "|---|---:|---:|---:|"]
    for ds, title in (("lack_of_robot", "lack-of-robot"), ("robot_only", "robot-only")):
        ap = k230[ds]["per_class_ap_50_95"]; md.append(f"| {title} | {ap.get('ball',0):.4f} | {ap.get('robot',0):.4f} | {ap.get('goalpost',0):.4f} |")
    md += ["", "## 说明", "", "- `lack-of-robot` 有白线真值，因此计算检测和分割指标。", "- `robot-only/test` 没有白线真值，只计算机器人检测指标。", "- 检测 AP 使用 COCOeval；另附 IoU≥0.5 的 TP/FP/FN 统计。", "- K230 结果文件为每张图一个 JSON 和一个压缩二值 mask，均来自实际板端推理。"]
    (OUT / "report.md").write_text("\n".join(md))
    print("wrote", OUT / "report.md"); print(json.dumps(report, indent=2))


if __name__ == "__main__": main()
