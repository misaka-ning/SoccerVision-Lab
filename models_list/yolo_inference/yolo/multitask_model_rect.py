"""YOLO11n detector with an independent one-channel white-line head."""
from __future__ import annotations

from pathlib import Path

import torch
import torch.nn.functional as F
from torch import Tensor, nn


class WhiteLineHead(nn.Module):
    """Lightweight semantic decoder from YOLO11 P3 (stride 8) features."""

    def __init__(self, channels: int = 64) -> None:
        super().__init__()
        self.decode = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1, groups=channels, bias=False),
            nn.BatchNorm2d(channels), nn.SiLU(inplace=True),
            nn.Conv2d(channels, 32, 1, bias=False), nn.BatchNorm2d(32), nn.SiLU(inplace=True),
            nn.Conv2d(32, 16, 3, padding=1, groups=16, bias=False),
            nn.BatchNorm2d(16), nn.SiLU(inplace=True),
            nn.Conv2d(16, 1, 1),
        )

    def forward(self, p3: Tensor, size: tuple[int, int]) -> Tensor:
        x = self.decode(p3)
        return F.interpolate(x, size=size, mode="bilinear", align_corners=False)


class YOLO11MultiTask(nn.Module):
    """YOLO11n 3-class detector plus binary white-line semantic segmentation."""

    detection_names = ("ball", "robot", "goalpost")

    def __init__(self, weights: str | Path, *, device: str = "cpu") -> None:
        super().__init__()
        from ultralytics.nn.tasks import DetectionModel

        import ultralytics
        cfg = Path(ultralytics.__file__).resolve().parent / "cfg" / "models" / "11" / "yolo11.yaml"
        detector = DetectionModel(str(cfg), nc=3, verbose=False)
        self.detector = detector
        self.detector.model[16].register_forward_hook(self._capture_p3)
        self.segmentation_head = WhiteLineHead(64)
        self._p3: Tensor | None = None
        checkpoint = torch.load(weights, map_location="cpu", weights_only=False)
        state = checkpoint["model"] if isinstance(checkpoint, dict) and "model" in checkpoint else checkpoint
        self.load_state_dict(state, strict=True)
        self.to(device)

    def _capture_p3(self, _module: nn.Module, _inputs: tuple[Tensor, ...], output: Tensor) -> None:
        self._p3 = output

    def forward(self, images: Tensor) -> dict[str, object]:
        self._p3 = None
        detections = self.detector(images)
        if self._p3 is None:
            raise RuntimeError("YOLO11 P3 feature hook did not run")
        seg_logits = self.segmentation_head(self._p3, (96, 96))
        return {"detections": detections, "seg_logits": seg_logits}

    def segmentation_loss(self, logits: Tensor, target: Tensor) -> Tensor:
        if target.ndim == 3:
            target = target.unsqueeze(1)
        target = target.float()
        if target.shape[-2:] != logits.shape[-2:]:
            target = F.interpolate(target, size=logits.shape[-2:], mode="nearest")
        bce = F.binary_cross_entropy_with_logits(logits, target)
        prob = logits.sigmoid()
        intersection = (prob * target).sum(dim=(1, 2, 3))
        dice = 1 - ((2 * intersection + 1e-6) /
                    (prob.sum(dim=(1, 2, 3)) + target.sum(dim=(1, 2, 3)) + 1e-6)).mean()
        return bce + dice

