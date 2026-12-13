from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Literal, Sequence

import torch

Color = tuple[float, float, float]
Vector3 = tuple[float, float, float]


@dataclass(frozen=True)
class CameraSpec:
    """Perspective camera parameters; angles and FoV are expressed in degrees."""

    distance: float
    elevation: float
    azimuth: float
    fov: float = 60.0
    rotation: torch.Tensor | None = None


@dataclass(frozen=True)
class LightSpec:
    kind: Literal["ambient", "point"]
    position: Vector3 | None = None
    direction: Vector3 | None = None
    color: Color = (1.0, 1.0, 1.0)
    ambient: float = 0.5
    diffuse: float = 0.5
    specular: float = 0.0


@dataclass
class DetectionTarget:
    """Boxes use normalized cxcywh coordinates, matching the legacy detector adapter."""

    boxes: torch.Tensor
    labels: torch.Tensor
    source: Literal["mask", "provider", "user"] = "provider"
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class SceneSample:
    """One independently sampled view of an object."""

    camera: CameraSpec
    light: LightSpec
    background: torch.Tensor | None = None
    object_mask: torch.Tensor | None = None
    target: DetectionTarget | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class RenderOutput:
    """Batched renderer output; rgba is NHWC and retains its alpha channel."""

    rgba: torch.Tensor
    scenes: Sequence[SceneSample]
    fragments: Any | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class CompositedBatch:
    """Detector-ready NCHW images in [0, 1] with synchronized targets and masks."""

    images: torch.Tensor
    targets: Sequence[DetectionTarget]
    object_mask: torch.Tensor
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class StepContext:
    """Mutable per-step state shared by objectives, transforms, and hooks."""

    step: int = 0
    epoch: int = 0
    eot_index: int = 0
    latent: torch.Tensor | None = None
    texture: torch.Tensor | None = None
    scenes: Sequence[SceneSample] = ()
    render: RenderOutput | None = None
    composite: CompositedBatch | None = None
    detector_output: Any | None = None
    losses: dict[str, torch.Tensor] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)


class SceneProvider(ABC):
    """Produces explicit scenes or adapts a legacy dataset to the core contract."""

    @abstractmethod
    def sample(
        self,
        batch_size: int,
        *,
        step: int,
        generator: torch.Generator | None = None,
    ) -> Sequence[SceneSample]:
        """Sample exactly batch_size scenes using reproducible random state."""


class ExplicitSceneProvider(SceneProvider):
    """Sample from user-provided scenes with optional replacement."""

    def __init__(self, scenes: Sequence[SceneSample], *, with_replacement: bool = True) -> None:
        if not scenes:
            raise ValueError("ExplicitSceneProvider requires at least one scene.")
        self.scenes = tuple(scenes)
        self.with_replacement = with_replacement

    def sample(
        self,
        batch_size: int,
        *,
        step: int,
        generator: torch.Generator | None = None,
    ) -> Sequence[SceneSample]:
        if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size <= 0:
            raise ValueError("batch_size must be a positive integer.")
        if isinstance(step, bool) or not isinstance(step, int) or step < 0:
            raise ValueError("step must be a non-negative integer.")
        device = generator.device if generator is not None else torch.device("cpu")
        if self.with_replacement:
            indices = torch.randint(
                0,
                len(self.scenes),
                (batch_size,),
                generator=generator,
                device=device,
            )
        else:
            if batch_size > len(self.scenes):
                raise ValueError("batch_size cannot exceed the scene count without replacement.")
            indices = torch.randperm(len(self.scenes), generator=generator, device=device)[:batch_size]

        sampled = []
        for index_tensor in indices.cpu():
            index = int(index_tensor)
            scene = self.scenes[index]
            sampled.append(
                SceneSample(
                    camera=scene.camera,
                    light=scene.light,
                    background=scene.background,
                    object_mask=scene.object_mask,
                    target=scene.target,
                    metadata={**scene.metadata, "scene_index": index, "step": step},
                )
            )
        return tuple(sampled)
