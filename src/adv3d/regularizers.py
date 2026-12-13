from __future__ import annotations

import math
from typing import Literal

import torch

from adv3d.objectives import LossOutput


def _masked_uv(texture: torch.Tensor, mask: torch.Tensor | None) -> torch.Tensor:
    if texture.ndim != 3 or not texture.is_floating_point():
        raise ValueError("Texture regularizers expect a floating-point HWC tensor.")
    if mask is None:
        return texture
    if mask.ndim == 2:
        mask = mask.unsqueeze(-1)
    if mask.ndim != 3:
        raise ValueError("Texture mask must have HW, HW1, or HWC shape.")
    try:
        return texture * mask.to(device=texture.device, dtype=texture.dtype)
    except RuntimeError as exc:
        raise ValueError("Texture mask must be broadcastable to the HWC texture.") from exc


def total_variation(texture: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
    """Compute the legacy FCA squared total variation for one HWC texture."""
    value = _masked_uv(texture, mask)
    height, width = value.shape[:2]
    vertical = (value[1:] - value[:-1]).square().sum()
    horizontal = (value[:, 1:] - value[:, :-1]).square().sum()
    vertical_count = max((height - 1) * width, 1)
    horizontal_count = max(height * (width - 1), 1)
    return 2 * (vertical / vertical_count + horizontal / horizontal_count)


def non_printable_loss(
    texture: torch.Tensor,
    mask: torch.Tensor | None = None,
    *,
    printable_range: tuple[float, float] = (32.0, 127.0),
    reduction: Literal["mean", "sum", "none"] = "mean",
) -> torch.Tensor:
    """Penalize values outside a printable range using the legacy range inference."""
    if (
        len(printable_range) != 2
        or not all(math.isfinite(value) for value in printable_range)
        or printable_range[0] > printable_range[1]
    ):
        raise ValueError("printable_range must contain two finite ordered values.")
    if reduction not in {"mean", "sum", "none"}:
        raise ValueError("reduction must be 'mean', 'sum', or 'none'.")

    value = _masked_uv(texture, mask)
    minimum, maximum = printable_range
    if value.min() >= -1 and value.max() <= 1:
        scaled = value * 255 if value.min() >= 0 else (value + 1) * 127.5
    else:
        scaled = value
    loss = torch.relu(minimum - scaled) + torch.relu(scaled - maximum)
    outside = (scaled < minimum) | (scaled > maximum)
    loss = loss * outside.to(dtype=loss.dtype)
    if reduction == "mean":
        return loss.mean()
    if reduction == "sum":
        return loss.sum()
    return loss


def block_camouflage_loss(
    texture: torch.Tensor,
    *,
    n_blocks: int = 20,
    tau: float = 0.05,
    similarity_weight: float = 1.0,
    diversity_weight: float = 0.1,
) -> LossOutput:
    """Match neighboring block statistics while retaining global block diversity."""
    if isinstance(n_blocks, bool) or not isinstance(n_blocks, int) or n_blocks < 2:
        raise ValueError("n_blocks must be an integer greater than or equal to 2.")
    if not math.isfinite(tau) or tau < 0:
        raise ValueError("tau must be finite and non-negative.")
    if not math.isfinite(similarity_weight) or not math.isfinite(diversity_weight):
        raise ValueError("Block loss weights must be finite.")
    if texture.ndim != 3 or not texture.is_floating_point():
        raise ValueError("block_camouflage_loss expects a floating-point HWC tensor.")

    height, width, channels = texture.shape
    if height < n_blocks or width < n_blocks:
        raise ValueError("n_blocks cannot exceed either texture spatial dimension.")
    block_height, block_width = height // n_blocks, width // n_blocks
    cropped = texture[: n_blocks * block_height, : n_blocks * block_width]
    blocks = cropped.reshape(
        n_blocks,
        block_height,
        n_blocks,
        block_width,
        channels,
    ).permute(0, 2, 4, 1, 3)
    means = blocks.mean(dim=(-2, -1))
    variances = blocks.var(dim=(-2, -1), unbiased=False)
    stats = torch.cat((means, variances), dim=-1)

    horizontal = (stats[:, 1:] - stats[:, :-1]).square().mean()
    vertical = (stats[1:] - stats[:-1]).square().mean()
    similarity = (horizontal + vertical) / 2
    global_variance = stats.reshape(-1, stats.shape[-1]).var(dim=0).mean()
    diversity = torch.relu(tau - global_variance)
    total = similarity_weight * similarity + diversity_weight * diversity
    return LossOutput(
        total=total,
        components={
            "similarity": similarity,
            "diversity": diversity,
            "global_variance": global_variance,
        },
    )


def patch_average_gradient(gradient: torch.Tensor, patch_size: int) -> torch.Tensor:
    """Average each HWC gradient patch independently, including incomplete edge patches."""
    if isinstance(patch_size, bool) or not isinstance(patch_size, int) or patch_size <= 0:
        raise ValueError("patch_size must be a positive integer.")
    if gradient.ndim != 3 or not gradient.is_floating_point():
        raise ValueError("patch_average_gradient expects a floating-point HWC tensor.")
    transformed = gradient.clone()
    height, width = gradient.shape[:2]
    for row in range(0, height, patch_size):
        for column in range(0, width, patch_size):
            patch = gradient[row : row + patch_size, column : column + patch_size]
            transformed[row : row + patch_size, column : column + patch_size] = patch.mean(
                dim=(0, 1),
                keepdim=True,
            )
    return transformed
