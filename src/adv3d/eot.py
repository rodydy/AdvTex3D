from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Generic, Sequence, TypeVar

import torch

from adv3d.scene import CompositedBatch, SceneSample

ValueT = TypeVar("ValueT")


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
