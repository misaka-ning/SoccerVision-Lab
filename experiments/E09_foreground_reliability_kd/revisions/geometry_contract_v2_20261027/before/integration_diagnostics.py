"""Train-batch-only diagnostics for the FR-KD engineering integration check.

These summaries describe the current *augmented* batch and raw teacher output.
They are not validation metrics, object-level scene labels or evidence that KD
works. This module does not load datasets, run models, update parameters or read
original images/labels. All files made by ``save_diagnostic`` stay under E09.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
import json
import math
from pathlib import Path
from statistics import fmean
from typing import Any

import numpy as np
from PIL import Image, ImageDraw
import torch
from torch import Tensor
from ultralytics.nn.distill_model import DistillationModel

from frkd.functional import (
    decode_teacher_boxes,
    foreground_weights,
    prepare_gt,
    teacher_classification_scores,
)

HERE = Path(__file__).resolve().parent
SIZE_BINS = ("lt16", "16_to_lt32", "32_to_lt96", "ge96")
THRESHOLDS = {"high_classification_response": 0.5, "low_localization_iou": 0.1}


def _percentile(ordered: list[float], probability: float) -> float:
    index = (len(ordered) - 1) * probability
    left, right = math.floor(index), math.ceil(index)
    return ordered[left] + (ordered[right] - ordered[left]) * (index - left)


def summary(values: Iterable[float | None] | Tensor) -> dict[str, Any]:
    """JSON-safe ordinary summary; ignore null, reject NaN/Inf.

    Quantiles linearly interpolate sorted observations at ``(n-1)*p``. No
    fabricated zero enters an empty set. Scalar tensors are accepted as items.
    """
    if isinstance(values, Tensor):
        values = values.detach().reshape(-1).cpu().tolist()
    observations: list[float] = []
    ignored = 0
    for value in values:
        if value is None:
            ignored += 1
            continue
        if isinstance(value, Tensor):
            if value.numel() != 1:
                raise ValueError("summary items must be scalar")
            value = value.detach().item()
        number = float(value)
        if not math.isfinite(number):
            raise ValueError("diagnostic summaries cannot contain NaN or Inf")
        observations.append(number)
    ordered = sorted(observations)
    return {
        "count": len(ordered),
        "excluded_null": ignored,
        "mean": fmean(ordered) if ordered else None,
        "median": _percentile(ordered, 0.5) if ordered else None,
        "p5": _percentile(ordered, 0.05) if ordered else None,
        "p95": _percentile(ordered, 0.95) if ordered else None,
        "min": ordered[0] if ordered else None,
        "max": ordered[-1] if ordered else None,
    }


def _weighted_summary(values: Tensor, weights: Tensor) -> dict[str, Any]:
    values, weights = values.detach().float().reshape(-1), weights.detach().float().reshape(-1)
    if values.shape != weights.shape or not bool(torch.isfinite(values).all()) or not bool(torch.isfinite(weights).all()):
        raise ValueError("weighted diagnostic values/weights must have matching finite shapes")
    if bool((weights < 0).any()):
        raise ValueError("diagnostic weights cannot be negative")
    positive = weights > 0
    v, w = values[positive], weights[positive]
    total = float(w.sum())
    result: dict[str, Any] = {
        "count_positive_weight": int(positive.sum()), "weight_sum": total,
        "mean": None, "median": None, "p5": None, "p95": None,
        "min": None, "max": None,
        "quantile_rule": "inverse weighted empirical CDF (no interpolation)",
    }
    if total == 0:
        return result
    result["mean"] = float((v * w).sum() / w.sum())
    ordered, indices = v.sort()
    # Float64 is used only for descriptive CDF quantiles, not the FR-KD loss.
    cumulative = w[indices].double().cumsum(0)
    for key, probability in (("p5", 0.05), ("median", 0.5), ("p95", 0.95)):
        position = int(torch.searchsorted(cumulative, cumulative[-1] * probability).clamp_max(len(ordered) - 1))
        result[key] = float(ordered[position])
    result["min"], result["max"] = float(ordered[0]), float(ordered[-1])
    return result


def _stats(mask: Tensor, quality: Tensor, scores: Tensor, *, gt_count: int) -> dict[str, Any]:
    mask, quality, scores = mask.detach().float(), quality.detach().float(), scores.detach().float()
    supported = mask > 0
    base = mask * scores
    z, q_mass = float(base.sum()), float((base * quality).sum())
    high = supported & (scores >= THRESHOLDS["high_classification_response"])
    high_low = high & (quality < THRESHOLDS["low_localization_iou"])
    supported_count, high_count, high_low_count = int(supported.sum()), int(high.sum()), int(high_low.sum())
    return {
        "gt_count": gt_count,
        "Z": z, "Q": q_mass,
        "rho": q_mass / z if gt_count > 0 and z > 0 else None,
        "rho_reason": "no_gt" if gt_count == 0 else "zero_Z" if z == 0 else "defined",
        "Msum": float(mask.sum()), "positive_positions": supported_count,
        "q_supported": summary(quality[supported]),
        "q_ma_weighted": _weighted_summary(quality, base),
        "high_score_low_quality": {
            "count": high_low_count,
            "supported_position_denominator": supported_count,
            "fraction_of_supported_positions": high_low_count / supported_count if supported_count else None,
            "high_score_position_denominator": high_count,
            "fraction_of_high_score_positions": high_low_count / high_count if high_count else None,
            "Ma_mass": float(base[high_low].sum()),
            "fraction_of_Ma_mass": float(base[high_low].sum()) / z if z > 0 else None,
        },
    }


def _batch_components(batch: Mapping[str, Any], teacher_raw: Any, teacher_head: Any):
    gt = prepare_gt(batch)
    # Reuse the pinned native tuple/dict normalization rather than an inferred
    # head API; this method does not use self or mutate any model state.
    many = DistillationModel.decouple_outputs(None, teacher_raw, branch="one2many")
    one = DistillationModel.decouple_outputs(None, teacher_raw, branch="one2one")
    if not isinstance(many, Mapping) or not isinstance(one, Mapping):
        raise ValueError("diagnostics require both unfused raw teacher training branches")
    scores = teacher_classification_scores(many, one)
    decoded = decode_teacher_boxes(many, teacher_head)
    sizes = [tuple(feat.shape[-2:]) for feat in many["feats"]]
    if len(sizes) != 3:
        raise ValueError("E09 diagnostics require P3/P4/P5")
    h, w = batch["img"].shape[-2:]
    strides = [float(value) for value in teacher_head.stride]
    if any(hw[0] * stride != h or hw[1] * stride != w for hw, stride in zip(sizes, strides)):
        raise ValueError("diagnostic grids and the current augmented input must share the same coordinate plane")
    lengths = [height * width for height, width in sizes]
    score_levels = scores.split(lengths, dim=1)
    decoded_levels = decoded.split(lengths, dim=1)
    weights = [foreground_weights(gt, hw, stride, boxes) for hw, stride, boxes in zip(sizes, strides, decoded_levels)]
    return gt, sizes, strides, score_levels, decoded_levels, weights


def _size_bin(d640: float) -> str:
    return "lt16" if d640 < 16 else "16_to_lt32" if d640 < 32 else "32_to_lt96" if d640 < 96 else "ge96"


@torch.no_grad()
def analyze_teacher_batch(batch: Mapping[str, Any], teacher_raw: Any, teacher_head: Any) -> dict[str, Any]:
    """Describe whole-batch, per-image and individual augmented-GT quality.

    A per-GT mask is recomputed independently. Its q cannot be borrowed from
    another overlapping GT. Such object records overlap and are NOT summed to
    recover the batch max-envelope mask or q. No graph-level Small/Occluded/
    Blurred metadata is read or transferred to boxes.
    """
    gt, sizes, strides, score_levels, decoded_levels, weights = _batch_components(batch, teacher_raw, teacher_head)
    image_count, _, h, w = batch["img"].shape
    levels = []
    for index, (hw, stride, a, (mask, quality)) in enumerate(zip(sizes, strides, score_levels, weights)):
        images = []
        for image_index, targets in enumerate(gt):
            images.append({
                "image_index": image_index,
                **_stats(mask[image_index], quality[image_index], a[image_index], gt_count=len(targets)),
            })
        levels.append({
            "level": index + 3, "stride": stride, "feature_hw": list(hw),
            "batch": _stats(mask, quality, a, gt_count=sum(len(targets) for targets in gt)),
            "images": images,
        })
    records = []
    for image_index, targets in enumerate(gt):
        for target_index, target in enumerate(targets):
            width, height = float(target[2] - target[0]), float(target[3] - target[1])
            d640 = math.sqrt(width * height) * 640.0 / max(h, w)
            object_levels = []
            for index, (hw, stride, a, boxes) in enumerate(zip(sizes, strides, score_levels, decoded_levels)):
                m, q = foreground_weights((target.reshape(1, 4),), hw, stride, boxes[image_index:image_index + 1])
                object_levels.append({
                    "level": index + 3,
                    **_stats(m, q, a[image_index:image_index + 1], gt_count=1),
                })
            records.append({
                "image_index": image_index, "target_index": target_index,
                "pixel_xyxy": target.detach().cpu().tolist(),
                "d640": d640, "size_bin": _size_bin(d640), "levels": object_levels,
            })
    groups = {}
    for name in SIZE_BINS:
        members = [record for record in records if record["size_bin"] == name]
        group_levels = []
        for index in range(3):
            selected = [record["levels"][index] for record in members]
            group_levels.append({
                "level": index + 3,
                "Msum_per_object": summary(item["Msum"] for item in selected),
                "positive_positions_per_object": summary(item["positive_positions"] for item in selected),
                "rho_per_object": summary(item["rho"] for item in selected),
                "ordinary_q_mean_per_object": summary(item["q_supported"]["mean"] for item in selected),
                "Ma_weighted_q_mean_per_object": summary(item["q_ma_weighted"]["mean"] for item in selected),
            })
        groups[name] = {"gt_count": len(members), "d640": summary(record["d640"] for record in members), "levels": group_levels}
    report = {
        "schema_version": 1,
        "scope": "engineering diagnostics of current augmented Train batch; not detector evaluation",
        "image_hw": [h, w], "image_count": image_count,
        "gt_count": sum(len(targets) for targets in gt),
        "empty_image_count": sum(len(targets) == 0 for targets in gt),
        "diagnostic_thresholds": {**THRESHOLDS, "purpose": "descriptive only; never filters teacher KD inputs"},
        "definitions": {
            "rho": "Q/Z when GT is present and Z>0; null for no GT or zero Z",
            "q_supported": "ordinary distribution over M>0 positions",
            "q_ma_weighted": "distribution weighted by M*a; its mean is Q/Z",
            "d640": "sqrt(augmented pixel GT width*height)*640/max(current H,current W); isotropic letterbox-to-640 size",
            "size_groups": "per-augmented-box size, never inherited image-level Small/Occluded/Blurred tags",
            "overlap": "individual-GT records overlap; do not add their masks/quality to batch max envelopes",
            "empty_images": "zero foreground mass is reported; null rho is excluded from any summary, not replaced by zero",
        },
        "levels": levels, "gt_records": records, "size_groups": groups,
    }
    # Catch accidental Tensor/NaN leakage before the integration runner writes.
    json.dumps(report, allow_nan=False)
    return report


def _output_directory(outdir: str | Path) -> Path:
    directory = Path(outdir).resolve()
    if not directory.is_relative_to(HERE):
        raise ValueError("diagnostic outputs must stay inside E09_foreground_reliability_kd")
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def _draw_boxes(image: Image.Image, targets: Tensor, selections: list[dict[str, Any]]) -> Image.Image:
    result = image.copy()
    draw = ImageDraw.Draw(result)
    w, h = result.size
    for i, box in enumerate(targets.detach().cpu().tolist()):
        draw.rectangle(tuple(box), outline=(40, 255, 70), width=2)
        draw.text((max(0, box[0]), max(0, box[1] - 12)), f"GT {i}", fill=(40, 255, 70))
    colors = {3: (255, 200, 20), 4: (255, 100, 200), 5: (60, 180, 255)}
    for item in selections:
        box = item["pixel_xyxy"]
        clipped = (max(0.0, min(w - 1.0, box[0])), max(0.0, min(h - 1.0, box[1])),
                   max(0.0, min(w - 1.0, box[2])), max(0.0, min(h - 1.0, box[3])))
        color = colors[item["level"]]
        draw.rectangle(clipped, outline=color, width=1)
        draw.text((clipped[0], min(h - 12, clipped[1])), f"P{item['level']} a={item['a']:.2f} q={item['q']:.2f}", fill=color)
    return result


@torch.no_grad()
def save_diagnostic(
    batch: Mapping[str, Any], teacher_raw: Any, teacher_head: Any,
    outdir: str | Path, max_images: int = 2,
) -> list[str]:
    """Save current augmented RGB/GT/selected teacher boxes plus three M maps.

    The boxes are the two highest classification-response positions with M>0
    per level, without NMS. Empty images have no foreground-selected teacher
    boxes. Heatmaps use an absolute [0,1] scale (no per-image amplification).
    Returns PNG paths. Each PNG has a JSON sidecar containing the exact chosen
    positions and *unclipped* decoded teacher boxes; drawing clips only to canvas.
    """
    if not isinstance(max_images, int) or isinstance(max_images, bool) or max_images < 0:
        raise ValueError("max_images must be a nonnegative integer")
    gt, sizes, strides, score_levels, decoded_levels, weights = _batch_components(batch, teacher_raw, teacher_head)
    image = batch["img"].detach().float()
    if image.shape[1] != 3 or bool(((image < 0) | (image > 1)).any()):
        raise ValueError("visualization requires the normalized RGB BCHW training tensor in [0,1]")
    directory = _output_directory(outdir)
    paths = []
    for image_index in range(min(max_images, len(gt))):
        rgb = Image.fromarray((image[image_index].permute(1, 2, 0).cpu().numpy() * 255).round().astype(np.uint8), "RGB")
        width, height = rgb.size
        chosen = []
        for index, (a, boxes, (mask, quality)) in enumerate(zip(score_levels, decoded_levels, weights)):
            positions = torch.where(mask[image_index] > 0)[0]
            if not len(positions):
                continue
            order = torch.argsort(a[image_index, positions], descending=True, stable=True)[:2]
            for position in positions[order].tolist():
                chosen.append({
                    "level": index + 3, "flattened_position": position,
                    "grid_xy": [position % sizes[index][1], position // sizes[index][1]],
                    "a": float(a[image_index, position]), "q": float(quality[image_index, position]),
                    "M": float(mask[image_index, position]),
                    "pixel_xyxy": boxes[image_index, position].detach().cpu().tolist(),
                })
        header = 34
        board = Image.new("RGB", (width * 2, (height + header) * 2), (20, 20, 20))
        panels = [_draw_boxes(rgb, gt[image_index], chosen)]
        titles = ["Augmented Train RGB | GT green | top-2 a per level within M>0"]
        for index, (mask, _) in enumerate(weights):
            # Red/yellow overlay; intensity is actual M, not max-normalized.
            coverage = Image.fromarray(mask[image_index].reshape(sizes[index]).cpu().numpy().astype(np.float32), "F")
            coverage = coverage.resize((width, height), resample=Image.Resampling.NEAREST)
            alpha = np.asarray(coverage, dtype=np.float32)[..., None] * 0.8
            base = np.asarray(rgb, dtype=np.float32)
            heat = np.zeros_like(base)
            heat[..., 0], heat[..., 1] = 255, 160
            panel = Image.fromarray((base * (1 - alpha) + heat * alpha).round().astype(np.uint8), "RGB")
            panels.append(_draw_boxes(panel, gt[image_index], []))
            titles.append(f"P{index + 3} M | stride={strides[index]:g} | absolute [0,1] coverage; nearest display")
        draw = ImageDraw.Draw(board)
        for index, (panel, title) in enumerate(zip(panels, titles)):
            x, y = (index % 2) * width, (index // 2) * (height + header)
            board.paste(panel, (x, y + header))
            draw.text((x + 5, y + 5), title, fill=(240, 240, 240))
        path = directory / f"augmented_train_{image_index:02d}.png"
        board.save(path)
        sidecar = {
            "scope": "current augmented Train image only, no validation/test inference",
            "image_index": image_index, "image_hw": [height, width],
            "gt_pixel_xyxy": gt[image_index].detach().cpu().tolist(),
            "selection": "top 2 classification-response positions per level with M>0; no NMS",
            "teacher_boxes": chosen,
            "display": "GT/teacher boxes share augmented-input pixel plane; teacher drawing only is clipped",
        }
        path.with_suffix(".json").write_text(json.dumps(sidecar, ensure_ascii=False, allow_nan=False, indent=2) + "\n", encoding="utf-8")
        paths.append(str(path))
    return paths
