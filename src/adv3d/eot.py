from __future__ import annotations

import math
from abc import ABC, abstractmethod
from dataclasses import replace
from typing import Any, Generic, Sequence, TypeVar

import torch

from adv3d.scene import CompositedBatch, SceneSample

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
