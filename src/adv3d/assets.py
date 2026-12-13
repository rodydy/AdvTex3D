from __future__ import annotations

import math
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
    """Optional per-axis size constraints expressed in the source model's units."""

    min_size: Vector3 | None = None
    max_size: Vector3 | None = None

    def __post_init__(self) -> None:
        for name, size in (("min_size", self.min_size), ("max_size", self.max_size)):
            if size is None:
                continue
            if len(size) != 3 or any(not math.isfinite(value) or value < 0 for value in size):
                raise ValueError(f"{name} must contain three finite, non-negative values.")
        if self.min_size is not None and self.max_size is not None:
            if any(minimum > maximum for minimum, maximum in zip(self.min_size, self.max_size)):
                raise ValueError("Each min_size value must be less than or equal to max_size.")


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
        if not math.isfinite(self.scale) or self.scale <= 0:
            raise ValueError("Normalization scale must be finite and positive.")
        identity = torch.eye(3, dtype=self.rotation.dtype, device=self.rotation.device)
        if not torch.allclose(self.rotation @ self.rotation.T, identity, atol=1e-5, rtol=1e-5):
            raise ValueError("Normalization rotation must be orthonormal.")
        if not torch.allclose(self.rotation.det(), torch.ones((), device=self.rotation.device), atol=1e-5):
            raise ValueError("Normalization rotation must have determinant 1.")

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


class ObjAssetLoader(MeshAssetLoader):
    """PyTorch3D OBJ loader for one mesh with UV coordinates and a texture map."""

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
        from pytorch3d.io import load_obj, load_objs_as_meshes
        from pytorch3d.renderer import TexturesUV

        source_path = Path(path).expanduser().resolve()
        if not source_path.is_file():
            raise FileNotFoundError(f"OBJ asset does not exist: {source_path}")
        if normalization_mode not in {"canonical", "preserve"}:
            raise ValueError(f"Unsupported normalization mode: {normalization_mode}")
        if not math.isfinite(canonical_size) or canonical_size <= 0:
            raise ValueError("canonical_size must be finite and positive.")

        try:
            verts, faces, aux = load_obj(str(source_path), load_textures=False, device="cpu")
        except Exception as exc:
            raise ValueError(f"Failed to parse OBJ asset '{source_path}': {exc}") from exc

        face_indices = faces.verts_idx
        if verts.numel() == 0 or verts.ndim != 2 or verts.shape[1] != 3:
            raise ValueError("OBJ asset must contain vertices with XYZ coordinates.")
        if face_indices.numel() == 0 or face_indices.ndim != 2 or face_indices.shape[1] != 3:
            raise ValueError("OBJ asset must contain triangular faces.")
        if not torch.isfinite(verts).all():
            raise ValueError("OBJ vertices must contain only finite values.")

        verts_uvs = getattr(aux, "verts_uvs", None)
        faces_uvs = getattr(faces, "textures_idx", None)
        if verts_uvs is None or verts_uvs.numel() == 0 or faces_uvs is None or faces_uvs.numel() == 0:
            raise ValueError("OBJ asset must provide UV coordinates and UV face indices; automatic UV unwrapping is not supported.")
        if not torch.isfinite(verts_uvs).all():
            raise ValueError("OBJ UV coordinates must contain only finite values.")
        if faces_uvs.shape != face_indices.shape:
            raise ValueError("Every triangle corner must reference a UV coordinate.")
        if faces_uvs.min() < 0 or faces_uvs.max() >= verts_uvs.shape[0]:
            raise ValueError("OBJ UV face indices are out of range.")

        original_bounds = BoundingBox(verts.min(dim=0).values, verts.max(dim=0).values)
        self._check_constraints(original_bounds, constraints)
        longest_edge = float(original_bounds.longest_edge)
        if longest_edge <= 0:
            raise ValueError("OBJ asset must have at least one non-zero bounding box edge.")

        if rotation is None:
            rotation = torch.eye(3, dtype=verts.dtype)
        else:
            rotation = rotation.detach().to(device="cpu", dtype=verts.dtype)
        normalization = NormalizationTransform(
            mode=normalization_mode,
            center=original_bounds.center if normalization_mode == "canonical" else torch.zeros(3),
            scale=canonical_size / longest_edge if normalization_mode == "canonical" else 1.0,
            rotation=rotation,
        )
        canonical_verts = normalization.to_canonical(verts)
        canonical_bounds = BoundingBox(
            canonical_verts.min(dim=0).values,
            canonical_verts.max(dim=0).values,
        )

        try:
            meshes = load_objs_as_meshes([str(source_path)], load_textures=True, device=device)
        except Exception as exc:
            raise ValueError(f"Failed to load OBJ texture data from '{source_path}': {exc}") from exc
        if not isinstance(meshes.textures, TexturesUV):
            raise ValueError("OBJ asset must provide a UV texture map; vertex colors are not supported.")
        texture_maps = meshes.textures.maps_padded()
        if texture_maps.ndim != 4 or texture_maps.shape[0] != 1 or texture_maps.shape[-1] != 3:
            raise ValueError("Expected one UV texture map with NHWC layout and three color channels.")
        if texture_maps.shape[1] == 0 or texture_maps.shape[2] == 0 or not torch.isfinite(texture_maps).all():
            raise ValueError("OBJ texture map must be non-empty and contain only finite values.")

        meshes.offset_verts_(canonical_verts.to(device=meshes.verts_packed().device) - meshes.verts_packed())
        material_colors = getattr(aux, "material_colors", None)
        uv_metadata = UVMetadata(
            texture_size=(texture_maps.shape[1], texture_maps.shape[2]),
            uv_vertex_count=verts_uvs.shape[0],
            uv_face_count=faces_uvs.shape[0],
            material_count=len(material_colors) if material_colors else 1,
        )
        return MeshAsset(
            meshes=meshes,
            original_bounds=original_bounds,
            canonical_bounds=canonical_bounds,
            normalization=normalization,
            uv=uv_metadata,
            source_path=source_path,
            metadata={"vertex_count": verts.shape[0], "face_count": face_indices.shape[0]},
        )

    @staticmethod
    def _check_constraints(bounds: BoundingBox, constraints: MeshConstraints | None) -> None:
        if constraints is None:
            return
        size = bounds.size.tolist()
        if constraints.min_size is not None and any(
            actual < minimum for actual, minimum in zip(size, constraints.min_size)
        ):
            raise ValueError(f"Mesh size {tuple(size)} is below min_size {constraints.min_size}.")
        if constraints.max_size is not None and any(
            actual > maximum for actual, maximum in zip(size, constraints.max_size)
        ):
            raise ValueError(f"Mesh size {tuple(size)} exceeds max_size {constraints.max_size}.")
