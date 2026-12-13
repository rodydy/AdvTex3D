from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Callable, Mapping, Sequence

import torch

from adv3d.scene import DetectionTarget, StepContext


@dataclass
class LossOutput:
    """A differentiable scalar total and optional named component losses."""

    total: torch.Tensor
    components: Mapping[str, torch.Tensor] = field(default_factory=dict)


class DetectorLossAdapter(ABC):
    """Port for differentiable detectors; post-processing-only APIs are insufficient."""

    @abstractmethod
    def compute_loss(
        self,
        images: torch.Tensor,
        targets: Sequence[DetectionTarget],
    ) -> LossOutput:
        """Compute a minimization loss from NCHW images in [0, 1]."""

    @abstractmethod
    def train(self) -> None:
        """Set the detector to the mode required by its loss implementation."""


class DetectorObjective:
    """Adapt a detector to a LossTerm while retaining its raw output in the context."""

    def __init__(self, detector: DetectorLossAdapter) -> None:
        self.detector = detector

    def __call__(self, context: StepContext) -> LossOutput:
        if context.composite is None:
            raise ValueError("DetectorObjective requires a composited batch in StepContext.")
        output = self.detector.compute_loss(context.composite.images, context.composite.targets)
        context.detector_output = output
        return output


LossFunction = Callable[[StepContext], torch.Tensor | LossOutput]


@dataclass(frozen=True)
class LossTerm:
    """One explicitly weighted minimization term in an ordered objective list."""

    name: str
    fn: LossFunction
    weight: float = 1.0

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("LossTerm name must not be empty.")
        if not torch.isfinite(torch.tensor(self.weight)):
            raise ValueError("LossTerm weight must be finite.")

    def compute(self, context: StepContext) -> LossOutput:
        output = self.fn(context)
        if isinstance(output, torch.Tensor):
            output = LossOutput(total=output)
        return LossOutput(total=output.total * self.weight, components=output.components)


def aggregate_losses(terms: Sequence[LossTerm], context: StepContext) -> LossOutput:
    """Evaluate ordered minimization terms and collect named weighted totals."""
    if not terms:
        raise ValueError("At least one LossTerm is required.")
    names = [term.name for term in terms]
    if len(set(names)) != len(names):
        raise ValueError("LossTerm names must be unique.")

    total: torch.Tensor | None = None
    components: dict[str, torch.Tensor] = {}
    for term in terms:
        output = term.compute(context)
        if output.total.numel() != 1:
            raise ValueError(f"LossTerm '{term.name}' must return a scalar total.")
        total = output.total if total is None else total + output.total
        components[term.name] = output.total
        for name, value in output.components.items():
            components[f"{term.name}/{name}"] = value
        context.losses[term.name] = output.total
    if total is None:
        raise ValueError("At least one LossTerm is required.")
    return LossOutput(total=total, components=components)
