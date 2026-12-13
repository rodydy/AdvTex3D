from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

import torch
from torch import nn

from adv3d.assets import MeshAsset
from adv3d.checkpoint import (
    CheckpointState,
    CheckpointStore,
    asset_checkpoint_metadata,
    normalization_checkpoint_metadata,
)
from adv3d.compositing import Compositor
from adv3d.eot import Transform
from adv3d.objectives import DetectorLossAdapter, LossTerm, aggregate_losses
from adv3d.rendering import Renderer
from adv3d.scene import CompositedBatch, SceneProvider, SceneSample, StepContext
from adv3d.textures import TextureParameterization, TextureTransform

OptimizerFactory = Callable[[Iterable[nn.Parameter]], torch.optim.Optimizer]
SchedulerFactory = Callable[[torch.optim.Optimizer], Any]
GradientTransform = Callable[[nn.Parameter, torch.Tensor], torch.Tensor | None]
ParameterProjection = Callable[[], None]


@dataclass
class StepResult:
    context: StepContext
    total_loss: torch.Tensor
    metrics: dict[str, float] = field(default_factory=dict)
    eot_contexts: Sequence[StepContext] = ()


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


class AttackPipeline:
    """Composable attack pipeline with an overridable default training step."""

    def __init__(
        self,
        *,
        asset: MeshAsset,
        texture: TextureParameterization,
        renderer: Renderer,
        scenes: SceneProvider,
        compositor: Compositor,
        losses: Sequence[LossTerm],
        optimizer: OptimizerFactory,
        detector: DetectorLossAdapter | None = None,
        scene_eot: Transform[Sequence[SceneSample]] | None = None,
        image_eot: Transform[CompositedBatch] | None = None,
        texture_eot: TextureTransform | None = None,
        trainable_modules: Sequence[nn.Module] = (),
        scheduler: SchedulerFactory | None = None,
        gradient_transforms: Sequence[GradientTransform] = (),
        projections: Sequence[ParameterProjection] = (),
        hooks: Sequence[PipelineHook] | None = None,
        batch_size: int = 1,
        eot_samples: int = 1,
        seed: int = 0,
    ) -> None:
        if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size <= 0:
            raise ValueError("batch_size must be a positive integer.")
        if isinstance(eot_samples, bool) or not isinstance(eot_samples, int) or eot_samples <= 0:
            raise ValueError("eot_samples must be a positive integer.")
        if not losses:
            raise ValueError("AttackPipeline requires at least one LossTerm.")

        self.asset = asset
        self.texture = texture
        self.renderer = renderer
        self.scenes = scenes
        self.compositor = compositor
        self.losses = tuple(losses)
        self.detector = detector
        self.scene_eot = scene_eot
        self.image_eot = image_eot
        self.texture_eot = texture_eot
        self.batch_size = batch_size
        self.eot_samples = eot_samples
        self.gradient_transforms = tuple(gradient_transforms)
        self.projections = tuple(projections)
        self.hooks = tuple(hooks or ())
        self.global_step = 0
        self.epoch = 0
        self.generator = torch.Generator(device="cpu").manual_seed(seed)

        parameters = list(self.texture.parameters())
        for module in trainable_modules:
            parameters.extend(module.parameters())
        unique_parameters = {id(parameter): parameter for parameter in parameters}
        self._optimized_parameters = tuple(unique_parameters.values())
        if not self._optimized_parameters:
            raise ValueError("AttackPipeline requires at least one trainable texture parameter.")
        self.optimizer = optimizer(self._optimized_parameters)
        self.scheduler = scheduler(self.optimizer) if scheduler is not None else None
        if self.detector is not None:
            self.detector.train()

    def training_step(self, *, step: int, epoch: int) -> StepResult:
        self.optimizer.zero_grad()
        base_texture = self.texture()
        latent = getattr(self.texture, "latent", None)
        summary = StepContext(
            step=step,
            epoch=epoch,
            latent=latent,
            texture=base_texture,
            metadata={"eot_samples": self.eot_samples, "batch_size": self.batch_size},
        )
        for hook in self.hooks:
            hook.before_step(self, summary)

        total_loss: torch.Tensor | None = None
        component_totals: dict[str, torch.Tensor] = {}
        sample_contexts = []
        for eot_index in range(self.eot_samples):
            scenes = self.scenes.sample(self.batch_size, step=step, generator=self.generator)
            if self.scene_eot is not None:
                scenes = self.scene_eot.apply(scenes, generator=self.generator)
            texture = base_texture
            if self.texture_eot is not None:
                texture = self.texture_eot(texture, generator=self.generator)
            context = StepContext(
                step=step,
                epoch=epoch,
                eot_index=eot_index,
                latent=latent,
                texture=texture,
                scenes=scenes,
            )
            context.render = self.renderer.render(self.asset, texture, scenes)
            for hook in self.hooks:
                hook.after_render(self, context)
            composite = self.compositor.composite(context.render)
            if self.image_eot is not None:
                composite = self.image_eot.apply(composite, generator=self.generator)
            context.composite = composite

            sample_loss = aggregate_losses(self.losses, context)
            weighted_loss = sample_loss.total / self.eot_samples
            total_loss = weighted_loss if total_loss is None else total_loss + weighted_loss
            for name, value in sample_loss.components.items():
                detached = value.detach() / self.eot_samples
                component_totals[name] = detached if name not in component_totals else component_totals[name] + detached
            sample_contexts.append(context)

        if total_loss is None:
            raise RuntimeError("No EOT samples were evaluated.")
        total_loss.backward()
        self._transform_gradients()
        summary.losses = {name: value.detach() for name, value in component_totals.items()}
        for hook in self.hooks:
            hook.after_backward(self, summary)
        self.optimizer.step()
        self.texture.project_()
        for projection in self.projections:
            projection()
        if self.scheduler is not None:
            self.scheduler.step()

        metrics = {f"loss/{name}": float(value) for name, value in component_totals.items()}
        metrics["loss/total"] = float(total_loss.detach())
        metrics["lr"] = float(self.optimizer.param_groups[0]["lr"])
        return StepResult(
            context=summary,
            total_loss=total_loss.detach(),
            metrics=metrics,
            eot_contexts=tuple(sample_contexts),
        )

    def _transform_gradients(self) -> None:
        for parameter in self._optimized_parameters:
            if parameter.grad is None:
                continue
            for transform in self.gradient_transforms:
                transformed = transform(parameter, parameter.grad)
                if transformed is not None:
                    parameter.grad = transformed

    def checkpoint_state(
        self,
        *,
        config: dict[str, Any] | None = None,
        eot: dict[str, Any] | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> CheckpointState:
        config_snapshot = {
            "batch_size": self.batch_size,
            "eot_samples": self.eot_samples,
            "components": {
                name: self._component_type(component)
                for name, component in (
                    ("texture", self.texture),
                    ("renderer", self.renderer),
                    ("scenes", self.scenes),
                    ("compositor", self.compositor),
                    ("detector", self.detector),
                    ("optimizer", self.optimizer),
                    ("scheduler", self.scheduler),
                )
                if component is not None
            },
        }
        if config is not None:
            config_snapshot["user"] = config
        eot_snapshot = {
            stage: self._component_type(transform)
            for stage, transform in (
                ("texture", self.texture_eot),
                ("scene", self.scene_eot),
                ("image", self.image_eot),
            )
            if transform is not None
        }
        if eot is not None:
            eot_snapshot["user"] = eot
        rng_state = {
            "pipeline_generator": self.generator.get_state(),
            "torch_cpu": torch.get_rng_state(),
        }
        if torch.cuda.is_available() and torch.cuda.is_initialized():
            rng_state["torch_cuda"] = torch.cuda.get_rng_state_all()
        return CheckpointState(
            step=self.global_step,
            epoch=self.epoch,
            texture=self.texture.state_dict(),
            asset=asset_checkpoint_metadata(self.asset),
            normalization=normalization_checkpoint_metadata(self.asset),
            optimizer=self.optimizer.state_dict(),
            scheduler=self.scheduler.state_dict() if self.scheduler is not None else None,
            rng_state=rng_state,
            config=config_snapshot,
            eot=eot_snapshot,
            metadata=dict(metadata or {}),
        )

    def load_checkpoint_state(self, state: CheckpointState, *, restore_global_rng: bool = True) -> None:
        current_asset = asset_checkpoint_metadata(self.asset)
        if state.asset.get("fingerprint") != current_asset.get("fingerprint"):
            raise ValueError("Checkpoint asset fingerprint does not match the pipeline asset.")

        current_texture = self.texture.state_dict()
        if state.texture.keys() != current_texture.keys():
            raise ValueError("Checkpoint texture keys do not match the pipeline texture.")
        for name, current in current_texture.items():
            saved = state.texture[name]
            if saved.shape != current.shape:
                raise ValueError(
                    f"Checkpoint texture shape for '{name}' is {tuple(saved.shape)}, "
                    f"expected {tuple(current.shape)}."
                )
        if state.optimizer is None:
            raise ValueError("Checkpoint does not contain optimizer state.")
        if (state.scheduler is None) != (self.scheduler is None):
            raise ValueError("Checkpoint scheduler presence does not match the pipeline.")

        self.texture.load_state_dict(state.texture)
        self.optimizer.load_state_dict(state.optimizer)
        if self.scheduler is not None and state.scheduler is not None:
            self.scheduler.load_state_dict(state.scheduler)
        self.global_step = state.step
        self.epoch = state.epoch
        if "pipeline_generator" in state.rng_state:
            self.generator.set_state(state.rng_state["pipeline_generator"])
        if restore_global_rng and "torch_cpu" in state.rng_state:
            torch.set_rng_state(state.rng_state["torch_cpu"])
        if (
            restore_global_rng
            and "torch_cuda" in state.rng_state
            and torch.cuda.is_available()
            and torch.cuda.is_initialized()
        ):
            torch.cuda.set_rng_state_all(state.rng_state["torch_cuda"])

    def save_checkpoint(
        self,
        path: str | Path,
        *,
        store: CheckpointStore | None = None,
        config: dict[str, Any] | None = None,
        eot: dict[str, Any] | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> CheckpointState:
        if store is None:
            from adv3d.checkpoint import TorchCheckpointStore

            store = TorchCheckpointStore()
        state = self.checkpoint_state(config=config, eot=eot, metadata=metadata)
        store.save(path, state, uv_texture=self.texture().detach())
        return state

    def load_checkpoint(
        self,
        path: str | Path,
        *,
        store: CheckpointStore | None = None,
        restore_global_rng: bool = True,
    ) -> CheckpointState:
        if store is None:
            from adv3d.checkpoint import TorchCheckpointStore

            store = TorchCheckpointStore()
        state = store.load(path)
        self.load_checkpoint_state(state, restore_global_rng=restore_global_rng)
        return state

    @staticmethod
    def _component_type(component: Any) -> str:
        component_type = type(component)
        return f"{component_type.__module__}.{component_type.__qualname__}"

    def fit(self, epochs: int, *, steps_per_epoch: int = 1) -> list[StepResult]:
        if isinstance(epochs, bool) or not isinstance(epochs, int) or epochs < 0:
            raise ValueError("epochs must be a non-negative integer.")
        if isinstance(steps_per_epoch, bool) or not isinstance(steps_per_epoch, int) or steps_per_epoch <= 0:
            raise ValueError("steps_per_epoch must be a positive integer.")

        results: list[StepResult] = []
        first_epoch = getattr(self, "epoch", 0)
        for epoch in range(first_epoch, first_epoch + epochs):
            for _ in range(steps_per_epoch):
                result = self.training_step(step=self.global_step, epoch=epoch)
                results.append(result)
                for hook in self.hooks:
                    hook.after_step(self, result)
                self.global_step += 1
        self.epoch = first_epoch + epochs
        return results
