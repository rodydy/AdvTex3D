from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Callable, Iterable, Sequence

import torch
from torch import nn

from adv3d.scene import StepContext

OptimizerFactory = Callable[[Iterable[nn.Parameter]], torch.optim.Optimizer]
SchedulerFactory = Callable[[torch.optim.Optimizer], object]


@dataclass
class StepResult:
    context: StepContext
    total_loss: torch.Tensor
    metrics: dict[str, float] = field(default_factory=dict)


class PipelineHook:
    """Optional lifecycle callbacks; subclasses override only the events they need."""

    def before_step(self, pipeline: AttackPipeline, context: StepContext) -> None:
        pass

    def after_render(self, pipeline: AttackPipeline, context: StepContext) -> None:
        pass

    def after_backward(self, pipeline: AttackPipeline, context: StepContext) -> None:
        pass

    def after_step(self, pipeline: AttackPipeline, result: StepResult) -> None:
        pass


class AttackPipeline(ABC):
    """Composable attack contract with an overridable training step."""

    def __init__(self, hooks: Sequence[PipelineHook] | None = None) -> None:
        self.hooks = tuple(hooks or ())
        self.global_step = 0

    @abstractmethod
    def training_step(self, *, step: int, epoch: int) -> StepResult:
        """Run forward, losses, backward, optimization, projection, and logging."""

    def fit(self, epochs: int, *, steps_per_epoch: int = 1) -> list[StepResult]:
        if epochs < 0 or steps_per_epoch <= 0:
            raise ValueError("epochs must be non-negative and steps_per_epoch must be positive.")

        results: list[StepResult] = []
        for epoch in range(epochs):
            for _ in range(steps_per_epoch):
                result = self.training_step(step=self.global_step, epoch=epoch)
                results.append(result)
                for hook in self.hooks:
                    hook.after_step(self, result)
                self.global_step += 1
        return results
