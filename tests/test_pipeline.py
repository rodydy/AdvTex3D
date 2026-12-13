import unittest
from pathlib import Path

import torch

from adv3d import (
    AlphaCompositor,
    AttackPipeline,
    BrightnessTransform,
    CameraSpec,
    DetectorLossAdapter,
    DetectorObjective,
    ExplicitSceneProvider,
    LightSpec,
    LossOutput,
    LossTerm,
    ObjAssetLoader,
    PipelineHook,
    PyTorch3DRenderer,
    RenderConfig,
    RenderOutput,
    Renderer,
    SceneSample,
    StepContext,
    StepResult,
    UVTextureParameterization,
    aggregate_losses,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
JEEP_PATH = PROJECT_ROOT / "asserts" / "car_jeep" / "Jeep_Renegade_2016.obj"


class DummyDetector(DetectorLossAdapter):
    def __init__(self) -> None:
        self.training = False
        self.weight = torch.nn.Parameter(torch.tensor(1.0))

    def train(self) -> None:
        self.training = True

    def compute_loss(self, images, targets) -> LossOutput:
        total = images.mean() * self.weight
        return LossOutput(total, {"mean": total})


class TinyRenderer(Renderer):
    def render(self, asset, texture, scenes) -> RenderOutput:
        rgba = texture.mean().expand(len(scenes), 1, 1, 4).clone()
        rgba[..., 3] = 1
        return RenderOutput(rgba, scenes)


class RecordingHook(PipelineHook):
    def __init__(self) -> None:
        self.events = []

    def before_step(self, pipeline, context) -> None:
        self.events.append("before")

    def after_render(self, pipeline, context) -> None:
        self.events.append("render")

    def after_backward(self, pipeline, context) -> None:
        self.events.append("backward")

    def after_step(self, pipeline, result) -> None:
        self.events.append("step")


def make_tiny_pipeline(*, detector=None, losses=None, image_eot=None, hooks=(), eot_samples=2, lr=0.0, trainable_modules=()):
    texture = UVTextureParameterization(torch.full((2, 2, 3), 0.5))
    scenes = ExplicitSceneProvider(
        [SceneSample(CameraSpec(3.0, 0.0, 0.0), LightSpec("ambient", ambient=1.0))]
    )
    detector = detector or DummyDetector()
    losses = losses or [LossTerm("detector", DetectorObjective(detector))]
    return AttackPipeline(
        asset=None,
        texture=texture,
        renderer=TinyRenderer(),
        scenes=scenes,
        compositor=AlphaCompositor(),
        detector=detector,
        losses=losses,
        optimizer=lambda parameters: torch.optim.SGD(parameters, lr=lr),
        trainable_modules=trainable_modules,
        image_eot=image_eot,
        hooks=hooks,
        eot_samples=eot_samples,
        seed=9,
    )


class AttackPipelineTest(unittest.TestCase):
    def test_eot_average_matches_two_manual_forwards(self) -> None:
        image_eot = BrightnessTransform((0.5, 1.5))
        pipeline = make_tiny_pipeline(image_eot=image_eot)
        texture = pipeline.texture
        generator = torch.Generator().manual_seed(9)
        manual_total = None
        for eot_index in range(2):
            scenes = pipeline.scenes.sample(1, step=0, generator=generator)
            render = pipeline.renderer.render(None, texture(), scenes)
            composite = pipeline.compositor.composite(render)
            composite = image_eot.apply(composite, generator=generator)
            context = StepContext(eot_index=eot_index, texture=texture(), composite=composite)
            loss = aggregate_losses(pipeline.losses, context).total / 2
            manual_total = loss if manual_total is None else manual_total + loss
        expected_gradient = torch.autograd.grad(manual_total, texture.latent)[0]

        result = pipeline.training_step(step=0, epoch=0)

        self.assertTrue(torch.allclose(result.total_loss, manual_total.detach()))
        self.assertTrue(torch.allclose(texture.latent.grad, expected_gradient))
        self.assertEqual(len(result.eot_contexts), 2)

    def test_hooks_fire_once_per_step_and_per_eot_render(self) -> None:
        hook = RecordingHook()
        pipeline = make_tiny_pipeline(hooks=[hook])

        pipeline.fit(1)

        self.assertEqual(hook.events, ["before", "render", "render", "backward", "step"])
        self.assertEqual(pipeline.global_step, 1)

    def test_detector_parameters_are_not_optimized(self) -> None:
        detector = DummyDetector()
        extra = torch.nn.Linear(1, 1)
        pipeline = make_tiny_pipeline(detector=detector, trainable_modules=[extra])

        optimized_ids = {
            id(parameter)
            for group in pipeline.optimizer.param_groups
            for parameter in group["params"]
        }
        self.assertNotIn(id(detector.weight), optimized_ids)
        self.assertTrue(detector.training)
        self.assertTrue(all(id(parameter) in optimized_ids for parameter in extra.parameters()))

    def test_gradient_transform_projection_and_scheduler_are_applied(self) -> None:
        scheduler = None

        def make_scheduler(optimizer):
            nonlocal scheduler
            scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=1, gamma=0.1)
            return scheduler

        pipeline = make_tiny_pipeline(lr=0.1)
        pipeline.scheduler = make_scheduler(pipeline.optimizer)
        pipeline.gradient_transforms = (lambda parameter, gradient: torch.zeros_like(gradient),)
        before = pipeline.texture.latent.detach().clone()

        result = pipeline.training_step(step=0, epoch=0)

        self.assertTrue(torch.equal(before, pipeline.texture.latent))
        self.assertEqual(scheduler.last_epoch, 1)
        self.assertAlmostEqual(result.metrics["lr"], 0.01)
        self.assertAlmostEqual(pipeline.optimizer.param_groups[0]["lr"], 0.01)

    def test_training_step_can_be_overridden(self) -> None:
        class CustomPipeline(AttackPipeline):
            def __init__(self) -> None:
                self.hooks = ()
                self.global_step = 0

            def training_step(self, *, step, epoch):
                return StepResult(StepContext(step=step, epoch=epoch), torch.tensor(3.0))

        result = CustomPipeline().fit(1)[0]
        self.assertEqual(float(result.total_loss), 3.0)

    def test_real_detector_gradient_and_adamw_update(self) -> None:
        asset = ObjAssetLoader().from_obj(JEEP_PATH)
        base_uv = asset.meshes.textures.maps_padded()[0].detach().clone()
        texture = UVTextureParameterization(base_uv)
        scene = SceneSample(
            CameraSpec(3.0, 15.0, 0.0),
            LightSpec("ambient", ambient=0.8),
            background=torch.zeros(3, 32, 32),
        )
        detector = DummyDetector()
        pipeline = AttackPipeline(
            asset=asset,
            texture=texture,
            renderer=PyTorch3DRenderer(RenderConfig(32)),
            scenes=ExplicitSceneProvider([scene]),
            compositor=AlphaCompositor(),
            detector=detector,
            losses=[
                LossTerm("detector", DetectorObjective(detector)),
                LossTerm("custom", lambda context: context.texture.square().mean(), weight=0.1),
            ],
            optimizer=lambda parameters: torch.optim.AdamW(parameters, lr=1e-3),
            image_eot=BrightnessTransform((0.9, 1.1)),
            eot_samples=2,
            seed=4,
        )
        before = texture.latent.detach().clone()

        result = pipeline.fit(1)[0]

        self.assertFalse(torch.equal(before, texture.latent))
        self.assertTrue(torch.isfinite(texture.latent.grad).all())
        self.assertEqual(len(result.eot_contexts), 2)
        self.assertIn("loss/custom", result.metrics)
        self.assertTrue(detector.training)


if __name__ == "__main__":
    unittest.main()
