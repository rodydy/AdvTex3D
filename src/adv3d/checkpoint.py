from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch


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
    def save(self, path: str | Path, state: CheckpointState) -> None:
        """Save full training state independently from lossy JPG previews."""

    @abstractmethod
    def load(self, path: str | Path) -> CheckpointState:
        """Load state for subsequent asset-fingerprint and texture-shape validation."""
