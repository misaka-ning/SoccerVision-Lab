"""Joint image augmentations for robot detection and white-line segmentation.

The important rule for this dataset is that geometric operations must be shared
by the image, robot boxes, and line mask.  Appearance operations are applied to
the image only.  The transforms in this module operate on an already letterboxed
sample, so every output keeps the detector's fixed ``(H, W)`` input size.
"""

from __future__ import annotations

import math
import random
from dataclasses import asdict, dataclass, replace
from typing import Any

import torch
import torchvision.transforms.functional as TF
from torch import Tensor
from torchvision.transforms import InterpolationMode


@dataclass(frozen=True)
class JointAugmentationConfig:
    """Configuration for synchronized detection/segmentation augmentation.

    Bounding boxes are expected in normalized ``cxcywh`` format.  Translation
    values are fractions of the current image width/height; all other spatial
    coordinates are in pixels internally.
    """

    hflip_prob: float = 0.50
    affine_prob: float = 0.70
    affine_degrees: float = 7.0
    affine_scale: tuple[float, float] = (0.90, 1.10)
    affine_translate: tuple[float, float] = (0.06, 0.04)
    affine_shear: float = 2.0

    color_jitter_prob: float = 0.80
    brightness: float = 0.20
    contrast: float = 0.20
    saturation: float = 0.15
    hue: float = 0.02
    grayscale_prob: float = 0.04
    blur_prob: float = 0.08
    blur_kernel_size: int = 3
    blur_sigma: tuple[float, float] = (0.10, 1.20)
    noise_prob: float = 0.12
    noise_std: float = 0.015
    cutout_prob: float = 0.10
    cutout_scale: tuple[float, float] = (0.02, 0.08)
    cutout_ratio: tuple[float, float] = (0.50, 2.00)

    # A box that is mostly outside a random crop is not a useful positive
    # target.  Keeping only sufficiently visible boxes avoids stale labels.
    min_box_visibility: float = 0.25
    min_box_size: float = 2.0
    image_fill: tuple[float, float, float] = (0.485, 0.456, 0.406)

    def __post_init__(self) -> None:
        for name in (
            "hflip_prob",
            "affine_prob",
            "color_jitter_prob",
            "grayscale_prob",
            "blur_prob",
            "noise_prob",
            "cutout_prob",
        ):
            _check_probability(name, getattr(self, name))
        if self.affine_degrees < 0 or self.affine_shear < 0:
            raise ValueError("affine_degrees and affine_shear must be non-negative")
        _check_range("affine_scale", self.affine_scale, lower=0.0, strictly_positive=True)
        _check_nonnegative_pair("affine_translate", self.affine_translate)
        _check_range("blur_sigma", self.blur_sigma, lower=0.0, strictly_positive=True)
        _check_range("cutout_scale", self.cutout_scale, lower=0.0, strictly_positive=True)
        _check_range("cutout_ratio", self.cutout_ratio, lower=0.0, strictly_positive=True)
        if self.blur_kernel_size <= 0 or self.blur_kernel_size % 2 == 0:
            raise ValueError("blur_kernel_size must be a positive odd integer")
        if self.brightness < 0 or self.contrast < 0 or self.saturation < 0 or self.hue < 0:
            raise ValueError("color jitter magnitudes must be non-negative")
        if self.noise_std < 0:
            raise ValueError("noise_std must be non-negative")
        if not 0.0 <= self.min_box_visibility <= 1.0:
            raise ValueError("min_box_visibility must be in [0, 1]")
        if self.min_box_size < 0:
            raise ValueError("min_box_size must be non-negative")
        if len(self.image_fill) != 3:
            raise ValueError("image_fill must contain three RGB values")

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable representation for run metadata."""
        return asdict(self)


def _check_probability(name: str, value: float) -> None:
    if not 0.0 <= value <= 1.0:
        raise ValueError(f"{name} must be in [0, 1], got {value}")


def _check_range(
    name: str,
    value: tuple[float, float],
    *,
    lower: float,
    strictly_positive: bool = False,
) -> None:
    if len(value) != 2:
        raise ValueError(f"{name} must contain exactly two values")
    low, high = float(value[0]), float(value[1])
    if strictly_positive:
        valid = low > lower and high >= low
    else:
        valid = low >= lower and high >= low
    if not valid:
        comparison = ">" if strictly_positive else ">="
        raise ValueError(f"{name} must satisfy {comparison}{lower} and low <= high, got {value}")


def _check_nonnegative_pair(name: str, value: tuple[float, float]) -> None:
    if len(value) != 2 or any(float(item) < 0.0 for item in value):
        raise ValueError(f"{name} must contain two non-negative values, got {value}")


def get_augmentation_config(profile: str) -> JointAugmentationConfig:
    """Build one of the supported train-time augmentation presets.

    ``medium`` is intentionally conservative for thin white field lines.  It
    changes viewpoint and image appearance without using aggressive crops that
    would frequently remove most of the line annotation.
    """

    name = profile.strip().casefold()
    default = JointAugmentationConfig()
    if name == "medium":
        return default
    if name == "none":
        return replace(
            default,
            hflip_prob=0.0,
            affine_prob=0.0,
            color_jitter_prob=0.0,
            grayscale_prob=0.0,
            blur_prob=0.0,
            noise_prob=0.0,
            cutout_prob=0.0,
        )
    if name == "light":
        return replace(
            default,
            affine_prob=0.45,
            affine_degrees=4.0,
            affine_scale=(0.95, 1.05),
            affine_translate=(0.03, 0.02),
            color_jitter_prob=0.55,
            grayscale_prob=0.02,
            blur_prob=0.03,
            noise_prob=0.05,
            cutout_prob=0.03,
        )
    if name == "strong":
        return replace(
            default,
            affine_prob=0.85,
            affine_degrees=10.0,
            affine_scale=(0.84, 1.16),
            affine_translate=(0.08, 0.06),
            affine_shear=3.0,
            color_jitter_prob=0.90,
            brightness=0.28,
            contrast=0.28,
            saturation=0.22,
            grayscale_prob=0.07,
            blur_prob=0.12,
            noise_prob=0.18,
            cutout_prob=0.16,
        )
    if name in {"fp_hard", "false_positive_hard", "hard_negative"}:
        return replace(
            default,
            hflip_prob=0.50,
            affine_prob=0.82,
            affine_degrees=8.0,
            affine_scale=(0.88, 1.12),
            affine_translate=(0.08, 0.06),
            affine_shear=2.5,
            color_jitter_prob=0.92,
            brightness=0.26,
            contrast=0.26,
            saturation=0.18,
            hue=0.025,
            grayscale_prob=0.08,
            blur_prob=0.14,
            noise_prob=0.20,
            cutout_prob=0.18,
        )
    raise ValueError(f"unknown augmentation profile {profile!r}; choose none, light, medium, or strong")


def _affine_linear_matrix(angle: float, scale: float, shear: tuple[float, float]) -> tuple[float, ...]:
    """Return the forward 2D linear part used by torchvision's tensor affine."""
    rotation = math.radians(angle)
    shear_x = math.radians(shear[0])
    shear_y = math.radians(shear[1])
    cos_rotation = math.cos(rotation)
    sin_rotation = math.sin(rotation)

    # This is the forward counterpart of torchvision's internal inverse affine
    # matrix.  Coordinates use the image convention: x right, y down.
    a = math.cos(rotation - shear_y) / math.cos(shear_y)
    b = -math.cos(rotation - shear_y) * math.tan(shear_x) / math.cos(shear_y) - sin_rotation
    c = math.sin(rotation - shear_y) / math.cos(shear_y)
    d = -math.sin(rotation - shear_y) * math.tan(shear_x) / math.cos(shear_y) + cos_rotation
    return a * scale, b * scale, c * scale, d * scale


def _transform_boxes_affine(
    boxes: Tensor,
    labels: Tensor,
    *,
    width: int,
    height: int,
    angle: float,
    scale: float,
    translate: tuple[float, float],
    shear: tuple[float, float],
    min_visibility: float,
    min_box_size: float,
) -> tuple[Tensor, Tensor]:
    """Transform normalized ``cxcywh`` boxes and remove mostly cropped boxes."""
    if boxes.numel() == 0:
        return boxes.reshape(-1, 4), labels.reshape(-1)
    if boxes.ndim != 2 or boxes.shape[-1] != 4:
        raise ValueError(f"boxes must have shape (N, 4), got {tuple(boxes.shape)}")
    if labels.ndim != 1 or labels.shape[0] != boxes.shape[0]:
        raise ValueError("labels must have one value per box")

    image_size = boxes.new_tensor((width, height, width, height))
    boxes_xywh = boxes * image_size
    x1 = boxes_xywh[:, 0] - boxes_xywh[:, 2] * 0.5
    y1 = boxes_xywh[:, 1] - boxes_xywh[:, 3] * 0.5
    x2 = boxes_xywh[:, 0] + boxes_xywh[:, 2] * 0.5
    y2 = boxes_xywh[:, 1] + boxes_xywh[:, 3] * 0.5
    old_area = (x2 - x1).clamp_min(0.0) * (y2 - y1).clamp_min(0.0)

    corners = torch.stack(
        (
            torch.stack((x1, y1), dim=-1),
            torch.stack((x2, y1), dim=-1),
            torch.stack((x2, y2), dim=-1),
            torch.stack((x1, y2), dim=-1),
        ),
        dim=1,
    )
    a, b, c, d = _affine_linear_matrix(angle, scale, shear)
    centered = corners - corners.new_tensor((width * 0.5, height * 0.5))
    transformed = torch.empty_like(centered)
    transformed[..., 0] = a * centered[..., 0] + b * centered[..., 1] + translate[0] + width * 0.5
    transformed[..., 1] = c * centered[..., 0] + d * centered[..., 1] + translate[1] + height * 0.5

    new_x1 = transformed[..., 0].amin(dim=1).clamp(0.0, float(width))
    new_y1 = transformed[..., 1].amin(dim=1).clamp(0.0, float(height))
    new_x2 = transformed[..., 0].amax(dim=1).clamp(0.0, float(width))
    new_y2 = transformed[..., 1].amax(dim=1).clamp(0.0, float(height))
    new_width = (new_x2 - new_x1).clamp_min(0.0)
    new_height = (new_y2 - new_y1).clamp_min(0.0)
    new_area = new_width * new_height
    visibility = new_area / old_area.clamp_min(1e-6)
    keep = (
        (old_area > 0.0)
        & (new_width >= min_box_size)
        & (new_height >= min_box_size)
        & (visibility >= min_visibility)
    )

    kept_boxes = torch.stack(
        (
            (new_x1 + new_x2) * 0.5 / width,
            (new_y1 + new_y2) * 0.5 / height,
            new_width / width,
            new_height / height,
        ),
        dim=-1,
    )
    return kept_boxes[keep].clamp(0.0, 1.0), labels[keep]


class JointAugmentation:
    """Apply synchronized geometry and image-only appearance transforms."""

    def __init__(self, config: JointAugmentationConfig | None = None) -> None:
        self.config = config or JointAugmentationConfig()

    def __call__(
        self,
        image: Tensor,
        line_mask: Tensor,
        boxes: Tensor,
        labels: Tensor,
        *,
        rng: random.Random | Any | None = None,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """Augment one letterboxed sample.

        Args:
            image: ``(3, H, W)`` float tensor in ``[0, 1]``.
            line_mask: ``(H, W)`` binary/long tensor.
            boxes: normalized ``cxcywh`` boxes.
            labels: one class id per box.
            rng: optional object implementing ``random``, ``uniform``, and
                ``randint``.  Supplying it makes preview/tests reproducible.
        """
        rng = rng or random
        if image.ndim != 3 or image.shape[0] != 3:
            raise ValueError(f"image must have shape (3, H, W), got {tuple(image.shape)}")
        if line_mask.ndim != 2 or line_mask.shape != image.shape[-2:]:
            raise ValueError("line_mask must have shape (H, W) matching image")
        if boxes.ndim != 2 or boxes.shape[-1] != 4:
            raise ValueError(f"boxes must have shape (N, 4), got {tuple(boxes.shape)}")
        if labels.ndim != 1 or labels.shape[0] != boxes.shape[0]:
            raise ValueError("labels must have one value per box")

        image = image.float().clone()
        line_mask = line_mask.long().clone()
        boxes = boxes.float().clone()
        labels = labels.long().clone()
        height, width = int(image.shape[-2]), int(image.shape[-1])

        if rng.random() < self.config.hflip_prob:
            image = torch.flip(image, dims=(-1,))
            line_mask = torch.flip(line_mask, dims=(-1,))
            if boxes.numel():
                boxes[:, 0] = 1.0 - boxes[:, 0]

        if rng.random() < self.config.affine_prob:
            angle = rng.uniform(-self.config.affine_degrees, self.config.affine_degrees)
            scale = rng.uniform(*self.config.affine_scale)
            translate = (
                rng.uniform(-self.config.affine_translate[0], self.config.affine_translate[0]) * width,
                rng.uniform(-self.config.affine_translate[1], self.config.affine_translate[1]) * height,
            )
            shear = (
                rng.uniform(-self.config.affine_shear, self.config.affine_shear),
                rng.uniform(-self.config.affine_shear, self.config.affine_shear),
            )
            image = TF.affine(
                image,
                angle=angle,
                translate=[round(translate[0]), round(translate[1])],
                scale=scale,
                shear=list(shear),
                interpolation=InterpolationMode.BILINEAR,
                fill=list(self.config.image_fill),
            )
            line_mask = TF.affine(
                line_mask.unsqueeze(0).float(),
                angle=angle,
                translate=[round(translate[0]), round(translate[1])],
                scale=scale,
                shear=list(shear),
                interpolation=InterpolationMode.NEAREST,
                fill=[0.0],
            )[0].round().long()
            boxes, labels = _transform_boxes_affine(
                boxes,
                labels,
                width=width,
                height=height,
                angle=angle,
                scale=scale,
                translate=(round(translate[0]), round(translate[1])),
                shear=shear,
                min_visibility=self.config.min_box_visibility,
                min_box_size=self.config.min_box_size,
            )

        image = self._appearance(image, rng)
        return image.clamp(0.0, 1.0), (line_mask > 0).long(), boxes, labels

    def _appearance(self, image: Tensor, rng: Any) -> Tensor:
        """Apply image-only transforms so the binary line target stays exact."""
        config = self.config
        if rng.random() < config.color_jitter_prob:
            if config.brightness:
                image = TF.adjust_brightness(image, rng.uniform(max(0.0, 1.0 - config.brightness), 1.0 + config.brightness))
            if config.contrast:
                image = TF.adjust_contrast(image, rng.uniform(max(0.0, 1.0 - config.contrast), 1.0 + config.contrast))
            if config.saturation:
                image = TF.adjust_saturation(image, rng.uniform(max(0.0, 1.0 - config.saturation), 1.0 + config.saturation))
            if config.hue:
                image = TF.adjust_hue(image, rng.uniform(-config.hue, config.hue))

        if rng.random() < config.grayscale_prob:
            image = TF.rgb_to_grayscale(image, num_output_channels=3)

        if rng.random() < config.blur_prob:
            sigma = rng.uniform(*config.blur_sigma)
            image = TF.gaussian_blur(image, [config.blur_kernel_size] * 2, [sigma, sigma])

        if rng.random() < config.noise_prob and config.noise_std:
            image = image + torch.randn_like(image) * config.noise_std

        if rng.random() < config.cutout_prob:
            image = self._cutout(image, rng)
        return image

    def _cutout(self, image: Tensor, rng: Any) -> Tensor:
        height, width = image.shape[-2:]
        area = height * width * rng.uniform(*self.config.cutout_scale)
        aspect = math.exp(rng.uniform(math.log(self.config.cutout_ratio[0]), math.log(self.config.cutout_ratio[1])))
        cutout_height = max(1, min(height, round(math.sqrt(area / aspect))))
        cutout_width = max(1, min(width, round(math.sqrt(area * aspect))))
        top = rng.randint(0, max(0, height - cutout_height))
        left = rng.randint(0, max(0, width - cutout_width))
        fill = image.new_tensor(self.config.image_fill).view(3, 1, 1)
        image = image.clone()
        image[:, top : top + cutout_height, left : left + cutout_width] = fill
        return image


__all__ = ["JointAugmentation", "JointAugmentationConfig", "get_augmentation_config"]

