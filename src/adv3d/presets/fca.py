from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

import torch

from adv3d.assets import MeshAsset
from adv3d.compositing import AlphaCompositor, Compositor
from adv3d.eot import Transform
from adv3d.objectives import DetectorLossAdapter, DetectorObjective, LossTerm
from adv3d.pipeline import AttackPipeline, PipelineHook
from adv3d.rendering import Renderer
from adv3d.scene import CompositedBatch, SceneProvider, SceneSample, StepContext
from adv3d.textures import TextureParameterization, UVTextureParameterization


@dataclass(frozen=True)
class FCAConfig:
    """Optimization defaults from the official FCA camouflage training entry point."""

    learning_rate: float = 0.01
    smooth_weight: float = 1e-4
    batch_size: int = 1
    eot_samples: int = 1
    seed: int = 2

    def __post_init__(self) -> None:
        if not math.isfinite(self.learning_rate) or self.learning_rate <= 0:
            raise ValueError("learning_rate must be finite and positive.")
        if not math.isfinite(self.smooth_weight) or self.smooth_weight < 0:
            raise ValueError("smooth_weight must be finite and non-negative.")
        for name, value in (("batch_size", self.batch_size), ("eot_samples", self.eot_samples)):
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive integer.")
        if isinstance(self.seed, bool) or not isinstance(self.seed, int):
            raise ValueError("seed must be an integer.")


def fca_smooth_loss(images: torch.Tensor, object_mask: torch.Tensor) -> torch.Tensor:
    """Compute unweighted official-FCA smoothness on NCHW rendered foreground."""
    if images.ndim != 4 or images.shape[1] != 3 or not images.is_floating_point():
        raise ValueError("fca_smooth_loss expects floating-point NCHW RGB images.")
    if object_mask.ndim == 3:
        object_mask = object_mask.unsqueeze(1)
    if object_mask.ndim != 4 or object_mask.shape[1] != 1:
        raise ValueError("object_mask must have NHW or N1HW shape.")
    if object_mask.shape[0] != images.shape[0] or object_mask.shape[2:] != images.shape[2:]:
        raise ValueError("object_mask must match the image batch and spatial dimensions.")

    vertical = (images[:, :, 1:, :-1] - images[:, :, :-1, :-1]).square()
    horizontal = (images[:, :, :-1, 1:] - images[:, :, :-1, :-1]).square()
    mask = object_mask[:, :, :-1, :-1].to(device=images.device, dtype=images.dtype)
    return (mask * (vertical + horizontal)).sum()


class FCASmoothObjective:
    """Apply FCA smoothness to rendered RGB, excluding the scene background."""

    def __call__(self, context: StepContext) -> torch.Tensor:
        if context.render is None or context.composite is None:
            raise ValueError("FCASmoothObjective requires rendered RGBA and composited masks.")
        images = context.render.rgba[..., :3].permute(0, 3, 1, 2)
        return fca_smooth_loss(images, context.composite.object_mask)


def build_fca_pipeline(
    *,
    asset: MeshAsset,
    scenes: SceneProvider,
    detector: DetectorLossAdapter,
    renderer: Renderer,
    base_uv: torch.Tensor | None = None,
    mask: torch.Tensor | None = None,
    texture: TextureParameterization | None = None,
    compositor: Compositor | None = None,
    config: FCAConfig | None = None,
    scene_eot: Transform[Sequence[SceneSample]] | None = None,
    image_eot: Transform[CompositedBatch] | None = None,
    extra_losses: Sequence[LossTerm] = (),
    hooks: Sequence[PipelineHook] = (),
) -> AttackPipeline:
    """Assemble the official FCA objective without coupling to its neural renderer."""
    config = config or FCAConfig()
    if texture is None:
        if base_uv is None:
            raise ValueError("base_uv is required when no texture parameterization is supplied.")
        texture = UVTextureParameterization(base_uv, mask, constraint="tanh")
    elif base_uv is not None or mask is not None:
        raise ValueError("base_uv and mask cannot be supplied with a custom texture.")
    if any(term.name in {"detector", "smooth"} for term in extra_losses):
        raise ValueError("Additional FCA loss names must not duplicate 'detector' or 'smooth'.")

    losses = [
        LossTerm("detector", DetectorObjective(detector)),
        LossTerm("smooth", FCASmoothObjective(), weight=config.smooth_weight),
        *extra_losses,
    ]
    return AttackPipeline(
        asset=asset,
        texture=texture,
        renderer=renderer,
        scenes=scenes,
        compositor=compositor or AlphaCompositor(),
        detector=detector,
        losses=losses,
        optimizer=lambda parameters: torch.optim.Adam(parameters, lr=config.learning_rate),
        scene_eot=scene_eot,
        image_eot=image_eot,
        hooks=hooks,
        batch_size=config.batch_size,
        eot_samples=config.eot_samples,
        seed=config.seed,
    )
