from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import torch

if TYPE_CHECKING:
    from pytorch3d.structures import Meshes

Vector3 = tuple[float, float, float]
NormalizationMode = Literal["canonical", "preserve"]


@dataclass(frozen=True)
class MeshConstraints:
    """Optional size constraints expressed in the source model's units."""

    min_size: Vector3 | None = None
    max_size: Vector3 | None = None


@dataclass(frozen=True)
class BoundingBox:
    min_xyz: torch.Tensor
    max_xyz: torch.Tensor

    def __post_init__(self) -> None:
        if self.min_xyz.shape != (3,) or self.max_xyz.shape != (3,):
            raise ValueError("Bounding box tensors must both have shape (3,).")
        if not torch.isfinite(self.min_xyz).all() or not torch.isfinite(self.max_xyz).all():
            raise ValueError("Bounding box tensors must contain only finite values.")
        if torch.any(self.max_xyz < self.min_xyz):
            raise ValueError("Each maximum bound must be greater than or equal to its minimum bound.")

    @property
    def center(self) -> torch.Tensor:
        return (self.min_xyz + self.max_xyz) / 2

    @property
    def size(self) -> torch.Tensor:
        return self.max_xyz - self.min_xyz

    @property
    def longest_edge(self) -> torch.Tensor:
        return self.size.max()


@dataclass(frozen=True)
class NormalizationTransform:
    """Reversible row-vector transform between source and canonical coordinates."""

    mode: NormalizationMode
    center: torch.Tensor
    scale: float
    rotation: torch.Tensor = field(default_factory=lambda: torch.eye(3))

    def __post_init__(self) -> None:
        if self.center.shape != (3,) or self.rotation.shape != (3, 3):
            raise ValueError("Normalization center must be (3,) and rotation must be (3, 3).")
        if not torch.isfinite(self.center).all() or not torch.isfinite(self.rotation).all():
            raise ValueError("Normalization tensors must contain only finite values.")
        if not torch.isfinite(torch.tensor(self.scale)) or self.scale <= 0:
            raise ValueError("Normalization scale must be finite and positive.")

    def to_canonical(self, points: torch.Tensor) -> torch.Tensor:
        return (points - self.center) @ self.rotation.T * self.scale

    def to_source(self, points: torch.Tensor) -> torch.Tensor:
        return (points / self.scale) @ self.rotation + self.center


@dataclass(frozen=True)
class UVMetadata:
    texture_size: tuple[int, int]
    uv_vertex_count: int
    uv_face_count: int
    material_count: int = 1


@dataclass
class MeshAsset:
    """A single normalized mesh and the metadata needed to reproduce its transform."""

    meshes: Meshes
    original_bounds: BoundingBox
    canonical_bounds: BoundingBox
    normalization: NormalizationTransform
    uv: UVMetadata
    source_path: Path | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


class MeshAssetLoader(ABC):
    """Loads and validates UV-mapped assets without guessing units or orientation."""

    @abstractmethod
    def from_obj(
        self,
        path: str | Path,
        *,
        constraints: MeshConstraints | None = None,
        normalization_mode: NormalizationMode = "canonical",
        canonical_size: float = 1.0,
        rotation: torch.Tensor | None = None,
        device: torch.device | str = "cpu",
    ) -> MeshAsset:
        """Load one OBJ or raise a clear error when required UV data is unavailable."""
