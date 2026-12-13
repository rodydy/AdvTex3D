from __future__ import annotations

import math
from abc import ABC, abstractmethod

import torch
from torch.nn import functional as F

from adv3d.scene import CompositedBatch, DetectionTarget, RenderOutput, SceneSample


class Compositor(ABC):
    """Combines rendered foreground with backgrounds and synchronizes annotations."""

    @abstractmethod
    def composite(self, render: RenderOutput) -> CompositedBatch:
        """Prefer external scene masks when present, otherwise derive masks from alpha."""


class AlphaCompositor(Compositor):
    """Composite NHWC RGBA over CHW backgrounds and derive normalized cxcywh boxes."""

    def __init__(
        self,
        *,
        box_threshold: float = 0.5,
        class_id: int = 0,
        default_background: float = 0.0,
    ) -> None:
        if not math.isfinite(box_threshold) or not 0 < box_threshold <= 1:
            raise ValueError("box_threshold must be in (0, 1].")
        if isinstance(class_id, bool) or not isinstance(class_id, int) or class_id < 0:
            raise ValueError("class_id must be a non-negative integer.")
        if not math.isfinite(default_background) or not 0 <= default_background <= 1:
            raise ValueError("default_background must be in [0, 1].")
        self.box_threshold = box_threshold
        self.class_id = class_id
        self.default_background = default_background

    def composite(self, render: RenderOutput) -> CompositedBatch:
        rgba = render.rgba
        if rgba.ndim != 4 or rgba.shape[-1] != 4 or not rgba.is_floating_point():
            raise ValueError("RenderOutput.rgba must be a floating-point NHWC tensor with four channels.")
        if rgba.shape[0] != len(render.scenes):
            raise ValueError("The RGBA batch dimension must match the number of scenes.")
        if not torch.isfinite(rgba).all():
            raise ValueError("RenderOutput.rgba must contain only finite values.")
        if torch.any((rgba[..., 3] < 0) | (rgba[..., 3] > 1)):
            raise ValueError("Rendered alpha values must be in [0, 1].")

        images = []
        masks = []
        targets = []
        mask_sources = []
        annotation_sources = []
        for index, scene in enumerate(render.scenes):
            foreground = rgba[index, ..., :3].permute(2, 0, 1)
            alpha = rgba[index, ..., 3]
            mask, mask_source = self._scene_mask(scene, alpha)
            background = self._background(scene, foreground)
            images.append(foreground * mask + background * (1 - mask))
            masks.append(mask)
            mask_sources.append(mask_source)

            if scene.target is None:
                target = self._target_from_mask(mask, scene)
                annotation_sources.append("mask")
            else:
                self._validate_target(scene.target)
                target = DetectionTarget(
                    boxes=scene.target.boxes,
                    labels=scene.target.labels,
                    source=scene.target.source,
                    metadata={**scene.target.metadata, "mask_source": mask_source},
                )
                annotation_sources.append(scene.target.source)
            targets.append(target)

        return CompositedBatch(
            images=torch.stack(images).clamp(0, 1),
            targets=tuple(targets),
            object_mask=torch.stack(masks),
            metadata={
                "mask_sources": tuple(mask_sources),
                "annotation_sources": tuple(annotation_sources),
                "box_threshold": self.box_threshold,
            },
        )

    def _scene_mask(self, scene: SceneSample, alpha: torch.Tensor) -> tuple[torch.Tensor, str]:
        if scene.object_mask is None:
            return alpha.unsqueeze(0), "alpha"
        mask = scene.object_mask
        if mask.ndim == 2:
            mask = mask.unsqueeze(0)
        if mask.ndim != 3 or mask.shape[0] != 1 or mask.shape[1:] != alpha.shape:
            raise ValueError("External object_mask must have HW or 1HW shape matching the rendered image.")
        mask = mask.to(device=alpha.device, dtype=alpha.dtype)
        if not torch.isfinite(mask).all() or torch.any((mask < 0) | (mask > 1)):
            raise ValueError("External object_mask values must be finite and in [0, 1].")
        return mask, "external"

    def _background(self, scene: SceneSample, foreground: torch.Tensor) -> torch.Tensor:
        height, width = foreground.shape[1:]
        if scene.background is None:
            return torch.full_like(foreground, self.default_background)
        background = scene.background
        if background.ndim != 3 or background.shape[0] != 3 or not background.is_floating_point():
            raise ValueError("Scene background must be a floating-point CHW tensor with three channels.")
        if not torch.isfinite(background).all() or torch.any((background < 0) | (background > 1)):
            raise ValueError("Scene background values must be finite and in [0, 1].")
        background = background.to(device=foreground.device, dtype=foreground.dtype)
        if background.shape[1:] != (height, width):
            background = F.interpolate(
                background.unsqueeze(0),
                size=(height, width),
                mode="bilinear",
                align_corners=False,
            )[0]
        return background

    def _target_from_mask(self, mask: torch.Tensor, scene: SceneSample) -> DetectionTarget:
        visible = mask[0] >= self.box_threshold
        class_id = scene.metadata.get("class_id", self.class_id)
        if isinstance(class_id, bool) or not isinstance(class_id, int) or class_id < 0:
            raise ValueError("Scene class_id must be a non-negative integer.")
        if not visible.any():
            return DetectionTarget(
                boxes=mask.new_zeros((0, 4)),
                labels=torch.empty(0, dtype=torch.long, device=mask.device),
                source="mask",
                metadata={"mask_source": "external" if scene.object_mask is not None else "alpha"},
            )

        y_indices, x_indices = torch.where(visible)
        height, width = visible.shape
        left = x_indices.min().to(dtype=mask.dtype)
        right = (x_indices.max() + 1).to(dtype=mask.dtype)
        top = y_indices.min().to(dtype=mask.dtype)
        bottom = (y_indices.max() + 1).to(dtype=mask.dtype)
        box = torch.stack(
            (
                (left + right) / (2 * width),
                (top + bottom) / (2 * height),
                (right - left) / width,
                (bottom - top) / height,
            )
        ).unsqueeze(0)
        return DetectionTarget(
            boxes=box.detach(),
            labels=torch.tensor([class_id], dtype=torch.long, device=mask.device),
            source="mask",
            metadata={"mask_source": "external" if scene.object_mask is not None else "alpha"},
        )

    @staticmethod
    def _validate_target(target: DetectionTarget) -> None:
        if target.boxes.ndim != 2 or target.boxes.shape[1] != 4:
            raise ValueError("DetectionTarget.boxes must have shape (K, 4).")
        if target.labels.ndim != 1 or target.labels.shape[0] != target.boxes.shape[0]:
            raise ValueError("DetectionTarget.labels must have shape (K,).")
        if not torch.isfinite(target.boxes).all() or torch.any((target.boxes < 0) | (target.boxes > 1)):
            raise ValueError("Normalized detection boxes must be finite and in [0, 1].")
