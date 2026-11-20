"""FP32 mathematics for the minimal FR-KD candidate (paper equations 1--6, 9).

Coordinates are augmented-input pixels. Flattening is level-major, then row-major
(x changes fastest), as in Ultralytics 8.4.173 ``Detect.forward_head``. These
functions perform no NMS, confidence filtering, GT enlargement or background KD.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from numbers import Real
from typing import Any

import torch
from torch import Tensor

from ultralytics.utils.tal import dist2bbox, make_anchors


def _tensor(value: Any, name: str, ndim: int | None = None) -> Tensor:
    if not isinstance(value, Tensor):
        raise ValueError(f"{name} must be a torch.Tensor")
    if ndim is not None and value.ndim != ndim:
        raise ValueError(f"{name} must have {ndim} dimensions, got {tuple(value.shape)}")
    if not value.is_floating_point():
        raise ValueError(f"{name} must have a floating point dtype")
    if not bool(torch.isfinite(value).all()):
        raise ValueError(f"{name} contains non-finite values")
    return value


def _fp32(value: Tensor, name: str, device: torch.device | None = None) -> Tensor:
    result = value.detach().to(device=device, dtype=torch.float32)
    if not bool(torch.isfinite(result).all()):
        raise ValueError(f"{name} is non-finite after conversion to FP32")
    return result


def _probability(value: Tensor, name: str, shape: tuple[int, ...], device: torch.device) -> Tensor:
    _tensor(value, name)
    if tuple(value.shape) != shape or value.device != device:
        raise ValueError(f"{name} must have shape {shape} on {device}")
    value = _fp32(value, name)
    if bool(((value < 0) | (value > 1)).any()):
        raise ValueError(f"{name} must lie in [0, 1]")
    return value


def prepare_gt(batch: Mapping[str, Any]) -> tuple[Tensor, ...]:
    """Convert the *current augmented batch* normalized xywh GT to pixel xyxy.

    All GT is football class 0. Out-of-image boxes are clipped, zero-size boxes
    (including those made degenerate by clipping) are removed. Negative input
    width/height, bad batch indices and non-finite values are explicit errors.
    Source tensors are never mutated. Returned tensors are detached FP32.
    """
    if not isinstance(batch, Mapping):
        raise ValueError("batch must be a mapping")
    for key in ("img", "bboxes", "batch_idx", "cls"):
        if key not in batch:
            raise ValueError(f"batch is missing {key!r}")
    image = _tensor(batch["img"], "img", 4)
    b, channels, height, width = image.shape
    if min(b, channels, height, width) <= 0:
        raise ValueError("img dimensions must be positive")
    boxes = _tensor(batch["bboxes"], "bboxes", 2)
    if boxes.shape[1] != 4:
        raise ValueError("bboxes must have shape (N, 4) in normalized xywh")
    n = boxes.shape[0]
    vectors = {}
    for key in ("batch_idx", "cls"):
        value = batch[key]
        if not isinstance(value, Tensor) or value.ndim not in (1, 2):
            raise ValueError(f"{key} must have shape (N,) or (N, 1)")
        if value.ndim == 2 and value.shape[1] != 1:
            raise ValueError(f"{key} must have shape (N,) or (N, 1)")
        if value.numel() != n or value.dtype == torch.bool or value.is_complex():
            raise ValueError(f"{key} must contain N real numeric entries")
        if not bool(torch.isfinite(value).all()):
            raise ValueError(f"{key} contains non-finite values")
        vectors[key] = value.detach().to(device=image.device).reshape(-1)
    indices = vectors["batch_idx"]
    if bool(((indices < 0) | (indices >= b) | (indices != indices.round())).any()):
        raise ValueError("batch_idx must contain integer indices in [0, B)")
    if bool((vectors["cls"] != 0).any()):
        raise ValueError("minimal football FR-KD accepts only class 0")
    boxes = _fp32(boxes, "bboxes", image.device)
    if bool((boxes[:, 2:] < 0).any()):
        raise ValueError("GT normalized widths and heights cannot be negative")
    with torch.autocast(device_type=image.device.type, enabled=False):
        scale = boxes.new_tensor((width, height, width, height))
        xywh = boxes * scale
        xyxy = torch.cat((xywh[:, :2] - xywh[:, 2:] * 0.5, xywh[:, :2] + xywh[:, 2:] * 0.5), dim=1)
        if not bool(torch.isfinite(xyxy).all()):
            raise ValueError("GT pixel conversion produced non-finite values")
        xyxy[:, 0::2].clamp_(0, width)
        xyxy[:, 1::2].clamp_(0, height)
        valid = (xyxy[:, 2] > xyxy[:, 0]) & (xyxy[:, 3] > xyxy[:, 1])
        return tuple(xyxy[(indices == i) & valid].detach() for i in range(b))


def _raw_layout(raw: Mapping[str, Any], name: str) -> tuple[Tensor, Tensor, list[Tensor]]:
    if not isinstance(raw, Mapping):
        raise ValueError(f"{name} must be an unwrapped raw head mapping")
    if any(key not in raw for key in ("boxes", "scores", "feats")):
        raise ValueError(f"{name} requires boxes, scores and feats")
    boxes = _tensor(raw["boxes"], f"{name}.boxes", 3)
    scores = _tensor(raw["scores"], f"{name}.scores", 3)
    feats = raw["feats"]
    if not isinstance(feats, (tuple, list)) or not feats:
        raise ValueError(f"{name}.feats must be a non-empty level sequence")
    b, _, anchors = boxes.shape
    if b <= 0 or scores.shape[0] != b or scores.shape[1] <= 0 or scores.shape[2] != anchors:
        raise ValueError(f"{name} boxes/scores batch and anchor dimensions disagree")
    count = 0
    for i, feat in enumerate(feats):
        _tensor(feat, f"{name}.feats[{i}]", 4)
        if feat.device != boxes.device or feat.shape[0] != b or min(feat.shape[1:]) <= 0:
            raise ValueError(f"{name}.feats[{i}] has invalid batch, channels, spatial size or device")
        count += feat.shape[-2] * feat.shape[-1]
    if count != anchors or scores.device != boxes.device:
        raise ValueError(f"{name} must concatenate levels in feats order, each with H*W positions")
    return boxes, scores, list(feats)


def decode_teacher_boxes(raw_one2many: Mapping[str, Any], head: Any) -> Tensor:
    """Decode reg_max=1 one-to-many ltrb distances to detached FP32 pixel xyxy.

    Uses the installed Ultralytics ``make_anchors(..., 0.5)`` and ``dist2bbox``
    interfaces, with no persistent head-cache mutation. Finite reversed and
    zero-area boxes are retained without repair; their localization quality is
    defined as zero by the geometry contract in ``foreground_weights``.
    """
    boxes, scores, feats = _raw_layout(raw_one2many, "one2many")
    if getattr(head, "reg_max", None) != 1 or boxes.shape[1] != 4:
        raise ValueError("minimal FR-KD requires head.reg_max=1 and four raw ltrb channels")
    if getattr(head, "nl", None) != len(feats) or getattr(head, "nc", None) != scores.shape[1]:
        raise ValueError("head nl/nc do not match the raw output layout")
    stride = getattr(head, "stride", None)
    if not isinstance(stride, Tensor) or stride.ndim != 1 or stride.numel() != len(feats):
        raise ValueError("head.stride must be a per-level 1-D tensor")
    _tensor(stride, "head.stride", 1)
    stride = _fp32(stride, "head.stride", boxes.device)
    if bool((stride <= 0).any()):
        raise ValueError("head strides must be positive")
    canvas = [(f.shape[-2] * float(s), f.shape[-1] * float(s)) for f, s in zip(feats, stride)]
    if any(hw != canvas[0] for hw in canvas[1:]):
        raise ValueError("head feature levels and strides describe different input coordinate planes")
    with torch.autocast(device_type=boxes.device.type, enabled=False):
        # make_anchors reads only shape, dtype and device: zero-channel views
        # avoid converting whole teacher features merely to establish FP32.
        fp32_layout = [torch.empty((f.shape[0], 0, *f.shape[-2:]), device=f.device, dtype=torch.float32) for f in feats]
        anchors, per_position_stride = make_anchors(fp32_layout, stride, 0.5)
        decoded = dist2bbox(_fp32(boxes, "raw boxes").permute(0, 2, 1), anchors, xywh=False, dim=-1)
        decoded = decoded * per_position_stride
        if not bool(torch.isfinite(decoded).all()):
            raise ValueError("teacher box decoding produced non-finite values")
        return decoded.detach()


def teacher_classification_scores(raw_many: Mapping[str, Any], raw_one: Mapping[str, Any]) -> Tensor:
    """Equation (1): average branch logits, then sigmoid and max over classes."""
    _, many, many_feats = _raw_layout(raw_many, "one2many")
    _, one, one_feats = _raw_layout(raw_one, "one2one")
    if many.shape != one.shape or many.device != one.device:
        raise ValueError("the two classification branches must have matching shapes and devices")
    if len(many_feats) != len(one_feats) or any(a.shape != b.shape for a, b in zip(many_feats, one_feats)):
        raise ValueError("the two classification branches must use the same feature flattening layout")
    with torch.autocast(device_type=many.device.type, enabled=False):
        # Multiply before adding to avoid overflow for finite extreme logits.
        logits = 0.5 * _fp32(many, "one2many scores") + 0.5 * _fp32(one, "one2one scores")
        result = logits.sigmoid().amax(dim=1)
        if not bool(torch.isfinite(result).all()):
            raise ValueError("classification fusion produced non-finite values")
        return result.detach()


def foreground_weights(
    gt_by_image: Sequence[Tensor],
    feature_hw: tuple[int, int],
    stride: Real | Tensor,
    decoded_boxes_level: Tensor | None = None,
    *,
    return_stats: bool = False,
) -> tuple[Tensor, Tensor | None] | tuple[Tensor, Tensor | None, dict[str, Any]]:
    """Equations (4),(5): max continuous coverage and supported-GT max IoU.

    Each GT is processed separately; no B*N_GT*H*W tensor is materialized. For
    q, a GT may contribute only to cells with a positive intersection with it.
    Finite reversed/zero-area teacher boxes have q=0 without changing M or Z.
    With decoded_boxes_level=None this computes only M, with no box/IoU work.
    """
    if not isinstance(feature_hw, (tuple, list)) or len(feature_hw) != 2:
        raise ValueError("feature_hw must be (height, width)")
    if any(not isinstance(v, int) or isinstance(v, bool) or v <= 0 for v in feature_hw):
        raise ValueError("feature height and width must be positive integers")
    h, w = feature_hw
    if not isinstance(return_stats, bool):
        raise ValueError("return_stats must be a boolean")
    if not isinstance(gt_by_image, Sequence) or not gt_by_image:
        raise ValueError("gt_by_image must contain at least one image tensor")
    if decoded_boxes_level is None:
        first = _tensor(gt_by_image[0], "gt_by_image[0]", 2)
        b, p, device = len(gt_by_image), h*w, first.device
        boxes = None
    else:
        boxes = _tensor(decoded_boxes_level, "decoded_boxes_level", 3)
        b, p, coord = boxes.shape
        if b <= 0 or coord != 4 or p != h * w:
            raise ValueError("decoded_boxes_level must have shape (B, H*W, 4)")
        if len(gt_by_image) != b:
            raise ValueError("gt_by_image must contain one tensor for each image")
        device = boxes.device
    if isinstance(stride, Tensor):
        _tensor(stride, "stride")
        if stride.numel() != 1:
            raise ValueError("stride must be scalar")
        stride_value = float(stride.detach())
    elif isinstance(stride, Real) and not isinstance(stride, bool):
        stride_value = float(stride)
    else:
        raise ValueError("stride must be a positive finite scalar")
    if not math.isfinite(stride_value) or stride_value <= 0:
        raise ValueError("stride must be a positive finite scalar")
    with torch.autocast(device_type=device.type, enabled=False):
        if boxes is not None:
            boxes = _fp32(boxes, "decoded_boxes_level")
        x = torch.arange(w, device=device, dtype=torch.float32).repeat(h) * stride_value
        y = torch.arange(h, device=device, dtype=torch.float32).repeat_interleave(w) * stride_value
        cell_area = x.new_tensor(stride_value).square()
        if not bool(torch.isfinite(cell_area)) or not bool(cell_area > 0):
            raise ValueError("stride squared must be finite and positive in FP32")
        mask = x.new_zeros((b, p))
        quality = x.new_zeros((b, p)) if boxes is not None else None
        invalid = (boxes[...,2:] < boxes[...,:2]).any(-1) if boxes is not None else None
        zero_area = ((boxes[...,2:] == boxes[...,:2]).any(-1) & ~invalid) if boxes is not None else None
        for i, gt in enumerate(gt_by_image):
            _tensor(gt, f"gt_by_image[{i}]", 2)
            if gt.shape[1] != 4 or gt.device != device:
                raise ValueError("pixel GT must have shape (N,4) on the teacher device")
            gt = _fp32(gt, f"gt_by_image[{i}]")
            if bool((gt[:, 2:] <= gt[:, :2]).any()):
                raise ValueError("prepared GT must have positive width and height")
            if bool((gt[:, :2] < 0).any()) or bool((gt[:, 2] > w * stride_value).any()) or bool((gt[:, 3] > h * stride_value).any()):
                raise ValueError("prepared GT must be clipped to the current feature input plane")
            teacher = boxes[i] if boxes is not None else None
            if teacher is not None:
                predicted_area = (teacher[:, 2] - teacher[:, 0]) * (teacher[:, 3] - teacher[:, 1])
                if not bool(torch.isfinite(predicted_area).all()):
                    raise ValueError("decoded teacher box areas are non-finite in FP32")
            for target in gt:
                area = (target[2] - target[0]) * (target[3] - target[1])
                if not bool(torch.isfinite(area)) or not bool(area > 0):
                    raise ValueError("positive GT area must remain finite and positive in FP32")
                intersection_w = (torch.minimum(x + stride_value, target[2]) - torch.maximum(x, target[0])).clamp_min(0)
                intersection_h = (torch.minimum(y + stride_value, target[3]) - torch.maximum(y, target[1])).clamp_min(0)
                coverage = (intersection_w * intersection_h / cell_area).clamp(0, 1)
                mask[i] = torch.maximum(mask[i], coverage)
                supported = coverage > 0
                if not bool(supported.any()):
                    raise ValueError("positive GT coverage underflowed to zero in FP32")
                if teacher is None:
                    continue
                # Invalid geometry is a q=0 domain case, not a reason to remove
                # the GT-supported position from M, a or the denominator Z.
                selected = supported & ~invalid[i] & ~zero_area[i]
                if not bool(selected.any()):
                    continue
                pred = teacher[selected]
                intersection = (torch.minimum(pred[:, 2:], target[2:]) - torch.maximum(pred[:, :2], target[:2])).clamp_min(0).prod(dim=-1)
                union = predicted_area[selected] + area - intersection
                # Prepared GT has strictly positive area; teacher zero-area
                # boxes therefore have a positive union and IoU exactly 0.
                if not bool(torch.isfinite(union).all()) or bool((union <= 0).any()):
                    raise ValueError("IoU union must be finite and positive in FP32")
                iou = intersection / union
                if not bool(torch.isfinite(iou).all()):
                    raise ValueError("teacher/GT IoU produced non-finite values")
                quality[i, selected] = torch.maximum(quality[i, selected], iou.clamp(0, 1))
        if not bool(torch.isfinite(mask).all()) or (quality is not None and not bool(torch.isfinite(quality).all())):
            raise ValueError("foreground weighting produced non-finite values")
        result = (mask.detach(), quality.detach() if quality is not None else None)
        if not return_stats:
            return result
        geometry = {"geometry_computed": boxes is not None,
            "invalid_geometry_mask": invalid.detach() if invalid is not None else None,
            "invalid_geometry_positions": invalid.sum().detach() if invalid is not None else None,
            "invalid_geometry_supported_positions": (invalid & (mask>0)).sum().detach() if invalid is not None else None,
            "invalid_geometry_supported_Msum": mask[invalid].sum().detach() if invalid is not None else None,
            "zero_area_geometry_positions": zero_area.sum().detach() if zero_area is not None else None}
        return (*result, geometry)


def level_loss(
    student_feature: Tensor,
    teacher_feature: Tensor,
    scores: Tensor,
    mask: Tensor,
    quality: Tensor | None,
    variant: str,
) -> tuple[Tensor, dict[str, Tensor | None]]:
    """Equations (2),(6),(9), for A2 (M), A3 (M*q), or A4 (rho*M).

    The projected student retains its graph. All teacher/weight quantities and
    diagnostics are detached. No lambda, level average or batch multiplier is
    applied here; the training adapter follows the unchanged native contract.
    """
    if variant not in {"A2", "A3", "A4"}:
        raise ValueError("variant must be A2, A3 or A4")
    student = _tensor(student_feature, "student_feature", 4)
    teacher = _tensor(teacher_feature, "teacher_feature", 4)
    if student.shape != teacher.shape or student.device != teacher.device or min(student.shape) <= 0:
        raise ValueError("projected student and teacher must have identical positive BCHW shape and device")
    b, c, h, w = student.shape
    a = _probability(scores, "scores", (b, h * w), student.device)
    m = _probability(mask, "mask", (b, h * w), student.device)
    if quality is None and variant != "A2":
        raise ValueError("A3/A4 require localization quality; only A2 can omit it")
    q = _probability(quality, "quality", (b, h * w), student.device) if quality is not None else None
    with torch.autocast(device_type=student.device.type, enabled=False):
        s = student.float()
        t = _fp32(teacher, "teacher_feature")
        error = (s - t).square().mean(dim=1).reshape(b, h * w)
        if not bool(torch.isfinite(error).all()):
            raise ValueError("feature squared error is non-finite in FP32")
        base = m * a
        z = base.sum()
        quality_mass = (base * q).sum() if q is not None else None
        delta = z.new_tensor(1e-9 / c)
        if not bool(torch.isfinite(z)) or (quality_mass is not None and not bool(torch.isfinite(quality_mass))):
            raise ValueError("foreground mass accumulation is non-finite")
        if bool(z > 0):
            # Crucial: rho uses Z, never Z+delta (paper equation 9).
            rho = quality_mass / z if quality_mass is not None else None
            denominator = z + delta
            weights = base if variant == "A2" else base * q if variant == "A3" else base * rho
            if variant == "A4":
                # Implement the scalar control literally as rho*D^M; no
                # quality-dependent redistribution of the feature errors.
                loss = rho * ((base * error).sum() / denominator)
            else:
                loss = (weights * error).sum() / denominator
            mass_a3 = quality_mass / denominator if quality_mass is not None else None
            mass_a4 = rho * z / denominator if rho is not None else None
            effective_mass = weights.sum() / denominator
        else:
            rho = z.new_zeros(()) if q is not None else None
            # Mean avoids overflow of summing large finite student activations.
            loss = error.mean() * 0.0
            effective_mass = z.new_zeros(())
            mass_a3 = mass_a4 = z.new_zeros(()) if q is not None else None
        if not bool(torch.isfinite(loss)):
            raise ValueError("FR-KD loss is non-finite")
        stats = {
            "Z": z,
            "Q": quality_mass,
            "quality_mass": quality_mass,
            "rho": rho,
            "delta": delta,
            "effective_mass_a3": mass_a3,
            "effective_mass_a4": mass_a4,
            "effective_mass": effective_mass,
            "mask_mass": m.sum(),
            "positive_positions": (m > 0).sum(),
            "loss": loss,
        }
        return loss, {name: value.detach() if value is not None else None for name, value in stats.items()}
