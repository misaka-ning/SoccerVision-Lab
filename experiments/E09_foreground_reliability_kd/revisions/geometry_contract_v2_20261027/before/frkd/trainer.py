"""Minimal, single-device DetectionTrainer adapter; no training is launched on import.

Native resume is deliberately rejected: 8.4.173 rebuilds every DistillationModel
checkpoint as the native class, which would silently discard the FR-KD loss.
This adapter accepts an ordinary student initialization for a *new* experiment.
Its ordinary constructor has the native Trainer's dataset/directory side effects;
do not instantiate it just to inspect a model or run the synthetic unit tests.
"""

from __future__ import annotations

from pathlib import Path

import torch
from ultralytics.models.yolo.detect.train import DetectionTrainer
from ultralytics.nn.distill_model import DistillationModel
from ultralytics.nn.tasks import load_checkpoint
from ultralytics.utils import DEFAULT_CFG, LOCAL_RANK, RANK, WORLD_SIZE
from ultralytics.utils.checks import check_imgsz

from .contract import verify_library_contract
from .model import ForegroundReliabilityDistillationModel


class FRKDTrainer(DetectionTrainer):
    """Pass ``variant='A2'|'A3'|'A4'`` separately from native Ultralytics args.

    The caller must explicitly choose student, teacher, dataset and run settings.
    Construction/train() are reserved for a later authorized experiment stage.
    EMA, validation, optimizer construction and final stripping remain native.
    Full interrupted-run restoration is not implemented in this minimal adapter.
    """

    def __init__(self, cfg=DEFAULT_CFG, overrides=None, _callbacks=None, *, variant: str):
        if variant not in {"A2", "A3", "A4"}:
            raise ValueError("variant must be A2, A3 or A4")
        verify_library_contract()
        self.frkd_variant = variant
        super().__init__(cfg=cfg, overrides=overrides, _callbacks=_callbacks)

    def _check_frkd_options(self):
        if getattr(self.args, "resume", False) or getattr(self, "resume", False):
            raise NotImplementedError(
                "FR-KD resume is not implemented; native resume would rebuild the native KD loss. "
                "Use a plain student only as an explicit new-run initialization."
            )
        if self.args.distill_model is None:
            raise ValueError("FR-KD requires an explicit distill_model teacher")
        if self.args.compile:
            raise NotImplementedError("The minimal FR-KD adapter requires compile=False")
        if self.args.quantize not in {None, False}:
            raise NotImplementedError("The minimal FR-KD adapter does not support quantized/QAT training")
        device = self.args.device
        count = len(device) if isinstance(device, (list, tuple)) else len(str(device).split(","))
        if count > 1 or WORLD_SIZE > 1 or LOCAL_RANK != -1 or getattr(self, "world_size", 1) > 1:
            raise NotImplementedError("The minimal FR-KD adapter supports a single device only")

    def check_resume(self, overrides):
        """Fail before native constructor reads datasets or creates a run directory."""
        self._check_frkd_options()
        self.resume = False

    def setup_model(self):
        """Native ordinary-student loading, with the unsafe wrapper-rebuild branch removed."""
        self._check_frkd_options()
        if isinstance(self.model, torch.nn.Module):
            if isinstance(self.model, DistillationModel):
                raise ValueError("FR-KD setup requires an ordinary student, not a distillation wrapper")
            return None

        cfg, weights, ckpt = self.model, None, None
        if str(self.model).endswith(".pt"):
            weights, ckpt = load_checkpoint(self.model)
            if isinstance(weights, DistillationModel):
                raise ValueError("Distillation checkpoints cannot initialize this minimal FR-KD adapter")
            cfg = weights.yaml
        if isinstance(self.args.pretrained, (str, Path)):
            weights, _ = load_checkpoint(self.args.pretrained)
        elif self.args.pretrained is False:
            weights = None
        if isinstance(weights, DistillationModel):
            raise ValueError("Distillation pretrained checkpoints require a future explicit FR-KD restore path")
        self.model = self.get_model(cfg=cfg, weights=weights, verbose=RANK in {-1, 0})
        return ckpt

    def set_model_attributes(self):
        """Wrap after native args/names attachment and before freeze/EMA/optimizer setup."""
        self._check_frkd_options()
        if isinstance(self.model, DistillationModel):
            raise ValueError("FR-KD model is already wrapped; refusing to silently replace its loss")
        super().set_model_attributes()
        # Native check_imgsz otherwise runs just *after* this hook. Run the same check
        # before the native KD constructor's feature-shape probing forward pass.
        gs = max(int(self.model.stride.max()), 32)
        self.args.imgsz = check_imgsz(self.args.imgsz, stride=gs, floor=gs, max_dim=1)
        self.model = ForegroundReliabilityDistillationModel(
            teacher_model=self.args.distill_model,
            student_model=self.model,
            variant=self.frkd_variant,
        )
        # The inherited _setup_train checks isinstance(..., DistillationModel),
        # protecting the teacher during freeze handling and skipping native wrapping.
