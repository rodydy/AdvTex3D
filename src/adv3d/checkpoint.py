from __future__ import annotations

import hashlib
import tempfile
from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import torch
from PIL import Image

from adv3d.assets import MeshAsset


@dataclass
class CheckpointState:
    """Serializable training state; latent tensors remain lossless."""

    step: int
    epoch: int
    texture: dict[str, torch.Tensor]
    asset: dict[str, Any]
    normalization: dict[str, Any]
    optimizer: dict[str, Any] | None = None
    scheduler: dict[str, Any] | None = None
    rng_state: dict[str, Any] = field(default_factory=dict)
    config: dict[str, Any] = field(default_factory=dict)
    eot: dict[str, Any] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)


class CheckpointStore(ABC):
    """Persistence port for complete state, resume validation, and UV previews."""

    @abstractmethod
    def save(
        self,
        path: str | Path,
        state: CheckpointState,
        *,
        uv_texture: torch.Tensor | None = None,
    ) -> None:
        """Save full training state independently from lossy JPG previews."""

    @abstractmethod
    def load(self, path: str | Path) -> CheckpointState:
        """Load state for subsequent asset-fingerprint and texture-shape validation."""


class TorchCheckpointStore(CheckpointStore):
    """Save tensor checkpoints atomically with optional 8-bit UV previews."""

    def save(
        self,
        path: str | Path,
        state: CheckpointState,
        *,
        uv_texture: torch.Tensor | None = None,
    ) -> None:
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary_path = None
        try:
            with tempfile.NamedTemporaryFile(
                dir=destination.parent,
                prefix=f".{destination.name}.",
                suffix=".tmp",
                delete=False,
            ) as temporary:
                temporary_path = Path(temporary.name)
            torch.save(asdict(state), temporary_path)
            temporary_path.replace(destination)
        finally:
            if temporary_path is not None:
                temporary_path.unlink(missing_ok=True)
        if uv_texture is not None:
            self.save_uv_previews(destination, uv_texture)

    def load(self, path: str | Path) -> CheckpointState:
        payload = torch.load(Path(path), map_location="cpu", weights_only=True)
        if not isinstance(payload, dict):
            raise ValueError("Checkpoint must contain a CheckpointState dictionary.")
        try:
            return CheckpointState(**payload)
        except TypeError as exc:
            raise ValueError("Checkpoint fields do not match CheckpointState.") from exc

    @staticmethod
    def save_uv_previews(path: str | Path, uv_texture: torch.Tensor) -> tuple[Path, Path]:
        if (
            uv_texture.ndim != 3
            or uv_texture.shape[-1] != 3
            or not uv_texture.is_floating_point()
            or not torch.isfinite(uv_texture).all()
            or torch.any((uv_texture < 0) | (uv_texture > 1))
        ):
            raise ValueError("UV preview must be a finite HWC floating-point RGB tensor in [0, 1].")
        pixels = uv_texture.detach().cpu().mul(255).round().to(torch.uint8).contiguous()
        height, width = pixels.shape[:2]
        image = Image.frombytes("RGB", (width, height), bytes(pixels.flatten().tolist()))
        png_path = Path(path).with_suffix(".png")
        jpg_path = Path(path).with_suffix(".jpg")
        image.save(png_path, format="PNG")
        image.save(jpg_path, format="JPEG")
        return png_path, jpg_path


def asset_checkpoint_metadata(asset: MeshAsset | None) -> dict[str, Any]:
    if asset is None:
        return {"source_path": None, "fingerprint": None}
    digest = hashlib.sha256()
    if asset.source_path is not None:
        with asset.source_path.open("rb") as source:
            for block in iter(lambda: source.read(1024 * 1024), b""):
                digest.update(block)
    else:
        for tensor in (asset.meshes.verts_packed(), asset.meshes.faces_packed()):
            value = tensor.detach().cpu().contiguous()
            digest.update(str(tuple(value.shape)).encode("ascii"))
            digest.update(str(value.dtype).encode("ascii"))
            digest.update(value.numpy().tobytes())
    return {
        "source_path": str(asset.source_path) if asset.source_path is not None else None,
        "fingerprint": digest.hexdigest(),
        "uv": asdict(asset.uv),
    }


def normalization_checkpoint_metadata(asset: MeshAsset | None) -> dict[str, Any]:
    return asdict(asset.normalization) if asset is not None else {}
