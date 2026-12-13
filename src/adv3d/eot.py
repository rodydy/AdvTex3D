from __future__ import annotations

import math
from abc import ABC, abstractmethod
from dataclasses import replace
from typing import Any, Generic, Sequence, TypeVar

import torch
from torch.nn import functional as F

from adv3d.scene import CompositedBatch, DetectionTarget, SceneSample

ValueT = TypeVar("ValueT")
FloatRange = tuple[float, float]
VectorRanges = tuple[FloatRange, FloatRange, FloatRange]


class Transform(ABC, Generic[ValueT]):
    """A reproducible stage in an ordered EOT pipeline."""

    @abstractmethod
    def apply(
        self,
        value: ValueT,
        *,
        generator: torch.Generator | None = None,
    ) -> ValueT:
        """Transform a value and record sampled parameters in its metadata."""


class SceneTransform(Transform[Sequence[SceneSample]]):
    """Pre-render scene EOT such as camera, object pose, or lighting sampling."""


class ImageTransform(Transform[CompositedBatch]):
    """Post-composite EOT; geometric transforms must update masks and boxes too."""


class Compose(Transform[ValueT]):
    """Apply same-stage transforms in the user-supplied order."""

    def __init__(self, transforms: Sequence[Transform[ValueT]]) -> None:
        self.transforms = tuple(transforms)

    def apply(
        self,
        value: ValueT,
        *,
        generator: torch.Generator | None = None,
    ) -> ValueT:
        for transform in self.transforms:
            value = transform.apply(value, generator=generator)
        return value


class RandomCameraTransform(SceneTransform):
    """Independently sample camera fields from uniform ranges."""

    def __init__(
        self,
        *,
        distance: FloatRange | None = None,
        elevation: FloatRange | None = None,
        azimuth: FloatRange | None = None,
        fov: FloatRange | None = None,
    ) -> None:
        self.ranges = {
            "distance": distance,
            "elevation": elevation,
            "azimuth": azimuth,
            "fov": fov,
        }
        for name, value_range in self.ranges.items():
            if value_range is not None:
                _validate_range(name, value_range)
        if distance is not None and distance[0] <= 0:
            raise ValueError("Sampled camera distance must be positive.")
        if fov is not None and (fov[0] <= 0 or fov[1] >= 180):
            raise ValueError("Sampled camera FoV must be between 0 and 180 degrees.")

    def apply(
        self,
        value: Sequence[SceneSample],
        *,
        generator: torch.Generator | None = None,
    ) -> Sequence[SceneSample]:
        transformed = []
        for scene in value:
            parameters = {
                name: (
                    _sample_uniform(value_range, generator)
                    if value_range is not None
                    else getattr(scene.camera, name)
                )
                for name, value_range in self.ranges.items()
            }
            transformed.append(
                replace(
                    scene,
                    camera=replace(scene.camera, **parameters),
                    metadata=_eot_metadata(scene, self, parameters),
                )
            )
        return tuple(transformed)


class RandomLightTransform(SceneTransform):
    """Sample point-light coordinates and ambient/diffuse/specular strengths."""

    def __init__(
        self,
        *,
        position: VectorRanges | None = None,
        ambient: FloatRange | None = None,
        diffuse: FloatRange | None = None,
        specular: FloatRange | None = None,
    ) -> None:
        if position is not None:
            if len(position) != 3:
                raise ValueError("Light position requires exactly three axis ranges.")
            for axis, value_range in zip("xyz", position):
                _validate_range(f"position.{axis}", value_range)
        self.position = position
        self.ranges = {"ambient": ambient, "diffuse": diffuse, "specular": specular}
        for name, value_range in self.ranges.items():
            if value_range is not None:
                _validate_range(name, value_range, nonnegative=True)

    def apply(
        self,
        value: Sequence[SceneSample],
        *,
        generator: torch.Generator | None = None,
    ) -> Sequence[SceneSample]:
        transformed = []
        for scene in value:
            if scene.light.kind != "point" and self.position is not None:
                raise ValueError("Light position sampling requires point lights.")
            position = scene.light.position
            if self.position is not None:
                position = tuple(_sample_uniform(axis, generator) for axis in self.position)
            parameters: dict[str, Any] = {"position": position}
            for name, value_range in self.ranges.items():
                parameters[name] = (
                    _sample_uniform(value_range, generator)
                    if value_range is not None
                    else getattr(scene.light, name)
                )
            transformed.append(
                replace(
                    scene,
                    light=replace(scene.light, **parameters),
                    metadata=_eot_metadata(scene, self, parameters),
                )
            )
        return tuple(transformed)


def _sample_uniform(value_range: FloatRange, generator: torch.Generator | None) -> float:
    lower, upper = value_range
    device = generator.device if generator is not None else torch.device("cpu")
    sample = torch.rand((), generator=generator, device=device).item()
    return lower + (upper - lower) * sample


def _validate_range(name: str, value_range: FloatRange, *, nonnegative: bool = False) -> None:
    if (
        len(value_range) != 2
        or any(not math.isfinite(value) for value in value_range)
        or value_range[0] > value_range[1]
    ):
        raise ValueError(f"{name} must be a finite (minimum, maximum) range.")
    if nonnegative and value_range[0] < 0:
        raise ValueError(f"{name} must be non-negative.")


def _eot_metadata(scene: SceneSample, transform: Transform, parameters: dict[str, Any]) -> dict[str, Any]:
    history = tuple(scene.metadata.get("eot", ()))
    entry = {"transform": type(transform).__name__, "parameters": parameters}
    return {**scene.metadata, "eot": (*history, entry)}


class BrightnessTransform(ImageTransform):
    """Scale each image independently and leave masks and targets unchanged."""

    def __init__(self, factor: FloatRange) -> None:
        _validate_range("brightness factor", factor, nonnegative=True)
        self.factor = factor

    def apply(
        self,
        value: CompositedBatch,
        *,
        generator: torch.Generator | None = None,
    ) -> CompositedBatch:
        _validate_composited_batch(value)
        factors = [_sample_uniform(self.factor, generator) for _ in range(value.images.shape[0])]
        scale = torch.tensor(factors, dtype=value.images.dtype, device=value.images.device)[:, None, None, None]
        return replace(
            value,
            images=(value.images * scale).clamp(0, 1),
            metadata=_image_eot_metadata(value, self, {"factors": factors}),
        )


class GaussianNoiseTransform(ImageTransform):
    """Add independent Gaussian noise without changing object annotations."""

    def __init__(self, std: FloatRange, *, mean: float = 0.0) -> None:
        _validate_range("noise std", std, nonnegative=True)
        if not math.isfinite(mean):
            raise ValueError("Noise mean must be finite.")
        self.std = std
        self.mean = mean

    def apply(
        self,
        value: CompositedBatch,
        *,
        generator: torch.Generator | None = None,
    ) -> CompositedBatch:
        _validate_composited_batch(value)
        stds = [_sample_uniform(self.std, generator) for _ in range(value.images.shape[0])]
        generator_device = generator.device if generator is not None else value.images.device
        noise = torch.randn(value.images.shape, generator=generator, device=generator_device)
        noise = noise.to(device=value.images.device, dtype=value.images.dtype)
        scale = torch.tensor(stds, dtype=value.images.dtype, device=value.images.device)[:, None, None, None]
        return replace(
            value,
            images=(value.images + self.mean + noise * scale).clamp(0, 1),
            metadata=_image_eot_metadata(value, self, {"stds": stds, "mean": self.mean}),
        )


class GaussianBlurTransform(ImageTransform):
    """Blur each image with a sampled Gaussian sigma; masks and boxes are unchanged."""

    def __init__(self, kernel_size: int, sigma: FloatRange) -> None:
        if isinstance(kernel_size, bool) or not isinstance(kernel_size, int) or kernel_size <= 0 or kernel_size % 2 == 0:
            raise ValueError("Gaussian blur kernel_size must be a positive odd integer.")
        _validate_range("blur sigma", sigma, nonnegative=True)
        if sigma[0] <= 0:
            raise ValueError("Gaussian blur sigma must be positive.")
        self.kernel_size = kernel_size
        self.sigma = sigma

    def apply(
        self,
        value: CompositedBatch,
        *,
        generator: torch.Generator | None = None,
    ) -> CompositedBatch:
        _validate_composited_batch(value)
        sigmas = [_sample_uniform(self.sigma, generator) for _ in range(value.images.shape[0])]
        blurred = [self._blur(image, sigma) for image, sigma in zip(value.images, sigmas)]
        return replace(
            value,
            images=torch.stack(blurred).clamp(0, 1),
            metadata=_image_eot_metadata(
                value,
                self,
                {"sigmas": sigmas, "kernel_size": self.kernel_size},
            ),
        )

    def _blur(self, image: torch.Tensor, sigma: float) -> torch.Tensor:
        radius = self.kernel_size // 2
        coordinates = torch.arange(self.kernel_size, dtype=image.dtype, device=image.device) - radius
        kernel_1d = torch.exp(-(coordinates.square()) / (2 * sigma * sigma))
        kernel_1d = kernel_1d / kernel_1d.sum()
        kernel_2d = kernel_1d[:, None] @ kernel_1d[None, :]
        weight = kernel_2d.expand(image.shape[0], 1, self.kernel_size, self.kernel_size)
        return F.conv2d(image.unsqueeze(0), weight, padding=radius, groups=image.shape[0])[0]


class RandomHorizontalFlipTransform(ImageTransform):
    """Flip images, masks, and normalized cxcywh boxes together."""

    def __init__(self, probability: float = 0.5) -> None:
        if not math.isfinite(probability) or not 0 <= probability <= 1:
            raise ValueError("Flip probability must be in [0, 1].")
        self.probability = probability

    def apply(
        self,
        value: CompositedBatch,
        *,
        generator: torch.Generator | None = None,
    ) -> CompositedBatch:
        _validate_composited_batch(value)
        applied = _sample_uniform((0.0, 1.0), generator) < self.probability
        if not applied:
            return replace(value, metadata=_image_eot_metadata(value, self, {"applied": False}))
        targets = []
        for target in value.targets:
            boxes = target.boxes.clone()
            boxes[:, 0] = 1 - boxes[:, 0]
            targets.append(
                DetectionTarget(
                    boxes=boxes,
                    labels=target.labels,
                    source=target.source,
                    metadata={**target.metadata, "horizontal_flip": True},
                )
            )
        return replace(
            value,
            images=torch.flip(value.images, dims=[-1]),
            object_mask=torch.flip(value.object_mask, dims=[-1]),
            targets=tuple(targets),
            metadata=_image_eot_metadata(value, self, {"applied": True}),
        )


class RandomRotationTransform(ImageTransform):
    """Rotate images and masks, rotate box corners, and clip boxes to the image."""

    def __init__(self, degrees: FloatRange) -> None:
        _validate_range("rotation degrees", degrees)
        self.degrees = degrees

    def apply(
        self,
        value: CompositedBatch,
        *,
        generator: torch.Generator | None = None,
    ) -> CompositedBatch:
        _validate_composited_batch(value)
        angle = _sample_uniform(self.degrees, generator)
        radians = math.radians(angle)
        cosine, sine = math.cos(radians), math.sin(radians)
        theta = value.images.new_tensor(
            [[[cosine, sine, 0.0], [-sine, cosine, 0.0]]]
        ).expand(value.images.shape[0], -1, -1)
        grid = F.affine_grid(theta, list(value.images.shape), align_corners=False)
        images = F.grid_sample(value.images, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
        mask_grid = F.affine_grid(theta, list(value.object_mask.shape), align_corners=False)
        object_mask = F.grid_sample(
            value.object_mask,
            mask_grid,
            mode="nearest",
            padding_mode="zeros",
            align_corners=False,
        )
        targets = tuple(self._rotate_target(target, cosine, sine, angle) for target in value.targets)
        return replace(
            value,
            images=images.clamp(0, 1),
            object_mask=object_mask,
            targets=targets,
            metadata=_image_eot_metadata(value, self, {"degrees": angle}),
        )

    @staticmethod
    def _rotate_target(
        target: DetectionTarget,
        cosine: float,
        sine: float,
        angle: float,
    ) -> DetectionTarget:
        boxes = target.boxes
        if boxes.numel() == 0:
            return DetectionTarget(
                boxes=boxes.clone(),
                labels=target.labels,
                source=target.source,
                metadata={**target.metadata, "rotation_degrees": angle, "dropped_boxes": 0},
            )
        center_x, center_y, widths, heights = (boxes[:, index : index + 1] for index in range(4))
        x_coordinates = torch.cat(
            (center_x - widths / 2, center_x + widths / 2, center_x + widths / 2, center_x - widths / 2),
            dim=1,
        ) * 2 - 1
        y_coordinates = torch.cat(
            (center_y - heights / 2, center_y - heights / 2, center_y + heights / 2, center_y + heights / 2),
            dim=1,
        ) * 2 - 1
        rotated_x = cosine * x_coordinates - sine * y_coordinates
        rotated_y = sine * x_coordinates + cosine * y_coordinates
        left = ((rotated_x.min(dim=1).values + 1) / 2).clamp(0, 1)
        right = ((rotated_x.max(dim=1).values + 1) / 2).clamp(0, 1)
        top = ((rotated_y.min(dim=1).values + 1) / 2).clamp(0, 1)
        bottom = ((rotated_y.max(dim=1).values + 1) / 2).clamp(0, 1)
        visible = (right - left > 1e-6) & (bottom - top > 1e-6)
        left, right, top, bottom = (
            coordinate[visible] for coordinate in (left, right, top, bottom)
        )
        rotated_boxes = torch.stack(
            (
                (left + right) / 2,
                (top + bottom) / 2,
                right - left,
                bottom - top,
            ),
            dim=1,
        )
        return DetectionTarget(
            boxes=rotated_boxes,
            labels=target.labels[visible],
            source=target.source,
            metadata={
                **target.metadata,
                "rotation_degrees": angle,
                "dropped_boxes": int((~visible).sum()),
            },
        )


def _validate_composited_batch(value: CompositedBatch) -> None:
    if value.images.ndim != 4 or value.images.shape[1] != 3 or not value.images.is_floating_point():
        raise ValueError("ImageTransform expects floating-point NCHW images with three channels.")
    if value.object_mask.shape != (value.images.shape[0], 1, *value.images.shape[2:]):
        raise ValueError("ImageTransform object_mask must have N1HW shape matching the images.")
    if len(value.targets) != value.images.shape[0]:
        raise ValueError("ImageTransform targets must match the image batch size.")


def _image_eot_metadata(
    batch: CompositedBatch,
    transform: Transform,
    parameters: dict[str, Any],
) -> dict[str, Any]:
    history = tuple(batch.metadata.get("eot", ()))
    entry = {"transform": type(transform).__name__, "parameters": parameters}
    return {**batch.metadata, "eot": (*history, entry)}
