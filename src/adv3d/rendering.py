from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Sequence

import torch

from adv3d.assets import MeshAsset
from adv3d.scene import RenderOutput, SceneSample


@dataclass(frozen=True)
class RenderConfig:
    image_size: int | tuple[int, int]
    faces_per_pixel: int = 1
    blur_radius: float = 0.0
    bin_size: int = 0
    device: torch.device | str = "cpu"
    batch_views: bool = True
    return_fragments: bool = False
    shininess: float = 64.0


class Renderer(ABC):
    """Maps one mesh, one UV texture, and one or more scenes to batched RGBA."""

    @abstractmethod
    def render(
        self,
        asset: MeshAsset,
        texture: torch.Tensor,
        scenes: Sequence[SceneSample],
    ) -> RenderOutput:
        """Render without loading backgrounds, applying EOT, or computing losses."""
