"""Equations (1)--(6), (8), (9), using the installed native KD wrapper."""

from __future__ import annotations

import math

import torch
from torch import nn
from ultralytics.nn.distill_model import DistillationModel

from .contract import verify_library_contract
from .functional import (
    decode_teacher_boxes,
    foreground_weights,
    level_loss,
    prepare_gt,
    teacher_classification_scores,
)


class ForegroundReliabilityDistillationModel(DistillationModel):
    """Native teacher/projectors, with A2/A3/A4 losses on the *current augmented batch*.

    This is not an experiment launcher. The caller supplies the same student initialization,
    teacher and trainer args for each ablation. No source labels or datasets are opened here.
    """

    def __init__(self, teacher_model, student_model: nn.Module, *, variant: str):
        if variant not in {"A2", "A3", "A4"}:
            raise ValueError("variant must be A2, A3 or A4")
        verify_library_contract()
        # Reuse the actual two-convolution projectors, hooks and teacher freezing verbatim.
        super().__init__(teacher_model=teacher_model, student_model=student_model)
        self.frkd_variant = variant
        self.frkd_schema_version = 1
        self.last_frkd_stats = ()
        if self.feats_idx != [16, 19, 22, 23] or self.teacher_feats_idx != [16, 19, 22, 23]:
            raise ValueError("This implementation is pinned to YOLO26 P3/P4/P5 + Detect")
        for model in (self.teacher_model, self.student_model):
            head = model.model[-1]
            if head.nc != 1 or head.reg_max != 1 or getattr(head, "one2one_cv2", None) is None:
                raise ValueError("Unfused, single-class, dual-branch YOLO26 with reg_max=1 is required")
        if not math.isfinite(float(self.dis)) or self.dis < 0:
            raise ValueError("distillation coefficient must be finite and nonnegative")

    def loss(self, batch, preds=None):
        if not self.training:
            # Native validation does not need a teacher (including teacher-free EMA).
            self.last_frkd_stats = ()
            return super().loss(batch, preds)
        if self.teacher_model is None:
            raise RuntimeError("Teacher-free EMA/final models cannot be used for FR-KD training")
        image = batch["img"]
        if not bool(torch.isfinite(image).all()):
            raise ValueError("Non-finite training image")
        gt_by_image = prepare_gt(batch)
        self.last_frkd_stats = ()
        self._teacher_feats.clear()
        self._student_feats.clear()
        try:
            with torch.no_grad():
                self.teacher_model(image)
            student_preds = self.student_model(image)
            # Do not mask, rescale or replace the original GT detection supervision.
            regular_loss, loss_items = self.student_model.loss(batch, student_preds)
            if not bool(torch.isfinite(regular_loss).all()):
                raise ValueError("Non-finite GT detection loss")
            count = len(self.feats_idx) - 1
            head_output = self._teacher_feats[count]
            many = self.decouple_outputs(head_output, branch="one2many")
            one = self.decouple_outputs(head_output, branch="one2one")
            teacher_head = self.teacher_model.model[-1]
            scores = teacher_classification_scores(many, one)
            decoded = decode_teacher_boxes(many, teacher_head)
            sizes = [self._teacher_feats[i].shape[-2:] for i in range(count)]
            lengths = [h * w for h, w in sizes]
            if scores.shape[1] != sum(lengths) or decoded.shape[1] != sum(lengths):
                raise ValueError("Teacher head flatten order/position count does not match neck features")
            raw_sizes = [f.shape[-2:] for f in many["feats"]]
            if raw_sizes != sizes:
                raise ValueError("Teacher raw head levels and hooked P3/P4/P5 shapes differ")
            score_levels = scores.split(lengths, dim=1)
            box_levels = decoded.split(lengths, dim=1)
            terms, diagnostics = [], []
            for i, (hw, a, boxes) in enumerate(zip(sizes, score_levels, box_levels)):
                stride = float(teacher_head.stride[i])
                if hw[0] * stride != image.shape[-2] or hw[1] * stride != image.shape[-1]:
                    raise ValueError("Input geometry, teacher stride and feature grid are inconsistent")
                teacher_feature = self._teacher_feats[i]
                student_feature = self._student_feats[i]
                if student_feature.shape[-2:] != hw:
                    raise ValueError("Student and teacher feature grids must match without resizing")
                mask, quality = foreground_weights(gt_by_image, hw, stride, boxes)
                projected = self.projector[i](student_feature)
                term, stats = level_loss(
                    projected, teacher_feature, a, mask, quality, self.frkd_variant
                )
                terms.append(term)
                diagnostics.append({"level": i + 3, "stride": stride, **stats})
            kd_log = torch.stack(terms).sum().reshape(1) * self.dis
            if not bool(torch.isfinite(kd_log).all()):
                raise ValueError("Non-finite FR-KD loss")
            self.last_frkd_stats = tuple(diagnostics)
            loss_items["dis_loss"] = kd_log.detach()
            # Equation (8): native losses already include B. Apply B to KD exactly once.
            return torch.cat((regular_loss, kd_log * image.shape[0])), loss_items
        finally:
            # Diagnostics are detached scalars; do not retain graphs through feature hooks.
            self._teacher_feats.clear()
            self._student_feats.clear()

    def finalize_student(self) -> nn.Module:
        """Remove training hooks and return the unchanged ordinary student (no fusion)."""
        self._remove_feature_hooks()
        self.last_frkd_stats = ()
        return self.student_model
