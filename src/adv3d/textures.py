from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Iterator, Literal

import torch
from torch import nn

TextureConstraint = Literal["direct", "sigmoid", "tanh"]


class TextureParameterization(nn.Module, ABC):
    """A trainable representation that produces one HWC UV texture in [0, 1]."""

    @abstractmethod
    def forward(self) -> torch.Tensor:
        """Construct the current UV texture without rendering or compositing."""

    @abstractmethod
    def project_(self) -> None:
        """Project trainable parameters back to their feasible domain in place."""


class TextureTransform(nn.Module, ABC):
    """Pre-render texture EOT, such as a differentiable painter."""

    @abstractmethod
    def forward(
        self,
        texture: torch.Tensor,
        *,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        """Return a transformed HWC texture and preserve differentiability."""

    def optimization_parameters(self) -> Iterator[nn.Parameter]:
        """Opt in explicitly when transform parameters should be optimized."""
        return iter(())


class UVTextureParameterization(TextureParameterization):
    """Optimize a full or masked UV map while preserving the base outside the mask."""

    def __init__(
        self,
        base_uv: torch.Tensor,
        mask: torch.Tensor | None = None,
        *,
        latent: torch.Tensor | None = None,
        constraint: TextureConstraint = "direct",
    ) -> None:
        super().__init__()
        if base_uv.ndim != 3:
            raise ValueError("base_uv must have HWC shape.")
        if not torch.isfinite(base_uv).all() or torch.any((base_uv < 0) | (base_uv > 1)):
            raise ValueError("base_uv must contain finite values in [0, 1].")
        if constraint not in {"direct", "sigmoid", "tanh"}:
            raise ValueError(f"Unsupported texture constraint: {constraint}.")

        if mask is None:
            mask = torch.ones_like(base_uv[..., :1])
        if mask.ndim == 2:
            mask = mask.unsqueeze(-1)
        if mask.shape != base_uv.shape[:2] + (1,) and mask.shape != base_uv.shape:
            raise ValueError("mask must have HW, HW1, or HWC shape matching base_uv.")
        if not torch.isfinite(mask).all() or torch.any((mask < 0) | (mask > 1)):
            raise ValueError("mask must contain finite values in [0, 1].")

        if latent is None:
            latent = self._inverse_constraint(base_uv, constraint)
        if latent.shape != base_uv.shape:
            raise ValueError("latent must have the same HWC shape as base_uv.")
        if not torch.isfinite(latent).all():
            raise ValueError("latent must contain only finite values.")

        self.register_buffer("base_uv", base_uv.detach().clone())
        self.register_buffer("mask", mask.detach().clone().to(dtype=base_uv.dtype))
        self.latent = nn.Parameter(latent.detach().clone())
        self.constraint = constraint

    @staticmethod
    def _inverse_constraint(base_uv: torch.Tensor, constraint: TextureConstraint) -> torch.Tensor:
        if constraint == "direct":
            return base_uv.clone()
        epsilon = torch.finfo(base_uv.dtype).eps
        if constraint == "sigmoid":
            return torch.logit(base_uv.clamp(epsilon, 1 - epsilon))
        return torch.atanh((base_uv * 2 - 1).clamp(-1 + epsilon, 1 - epsilon))

    def _constrained_latent(self) -> torch.Tensor:
        if self.constraint == "sigmoid":
            return torch.sigmoid(self.latent)
        if self.constraint == "tanh":
            return (torch.tanh(self.latent) + 1) / 2
        return self.latent

    def forward(self) -> torch.Tensor:
        constrained = self._constrained_latent()
        return self.base_uv * (1 - self.mask) + constrained * self.mask

    def project_(self) -> None:
        if self.constraint == "direct":
            with torch.no_grad():
                self.latent.clamp_(0, 1)
