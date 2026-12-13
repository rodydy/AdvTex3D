import unittest
from pathlib import Path

import torch

from adv3d import (
    BrightnessTransform,
    CameraSpec,
    DetectorLossAdapter,
    ExplicitSceneProvider,
    FCAConfig,
    LightSpec,
    LossOutput,
    LossTerm,
    ObjAssetLoader,
    PyTorch3DRenderer,
    RenderConfig,
    RenderOutput,
    Renderer,
    SceneSample,
    UVTextureParameterization,
    build_fca_pipeline,
    fca_smooth_loss,
)


class DummyDetector(DetectorLossAdapter):
    def __init__(self) -> None:
        self.weight = torch.nn.Parameter(torch.tensor(1.0))
        self.training = False

    def train(self) -> None:
        self.training = True

    def compute_loss(self, images, targets) -> LossOutput:
        total = images.mean() * self.weight
        return LossOutput(total, {"mean": total})


class TinyRenderer(Renderer):
    def render(self, asset, texture, scenes) -> RenderOutput:
        rgb = texture.unsqueeze(0).expand(len(scenes), -1, -1, -1)
        alpha = torch.stack(
            [scene.object_mask if scene.object_mask is not None else torch.ones(1, *texture.shape[:2]) for scene in scenes]
        )
        if alpha.ndim == 4:
            alpha = alpha[:, 0]
        rgba = torch.cat((rgb, alpha.unsqueeze(-1).to(dtype=rgb.dtype)), dim=-1)
        return RenderOutput(rgba, scenes)


def make_scene(mask=None) -> SceneSample:
    return SceneSample(
        CameraSpec(3.0, 0.0, 0.0),
        LightSpec("ambient", ambient=1.0),
        background=torch.zeros(3, 3, 4),
        object_mask=mask,
    )


def legacy_smooth(images: torch.Tensor, mask: torch.Tensor, weight: float = 1e-4) -> torch.Tensor:
    vertical = (images[:, :, 1:, :-1] - images[:, :, :-1, :-1]).square()
    horizontal = (images[:, :, :-1, 1:] - images[:, :, :-1, :-1]).square()
    return weight * (mask[:, :-1, :-1].unsqueeze(1) * (vertical + horizontal)).sum()


class FCAPresetTest(unittest.TestCase):
    def test_smooth_loss_matches_official_formula_and_gradient(self) -> None:
        generator = torch.Generator().manual_seed(71)
        images = torch.rand((2, 3, 4, 5), generator=generator)
        mask = torch.randint(0, 2, (2, 4, 5), generator=generator).float()
        actual_input = images.clone().requires_grad_(True)
        expected_input = images.clone().requires_grad_(True)

        actual = fca_smooth_loss(actual_input, mask) * 1e-4
        expected = legacy_smooth(expected_input, mask)
        actual.backward()
        expected.backward()

        self.assertTrue(torch.allclose(actual, expected))
        self.assertTrue(torch.allclose(actual_input.grad, expected_input.grad))

    def test_default_preset_uses_tanh_adam_and_official_losses(self) -> None:
        detector = DummyDetector()
        pipeline = build_fca_pipeline(
            asset=None,
            scenes=ExplicitSceneProvider([make_scene()]),
            detector=detector,
            renderer=TinyRenderer(),
            base_uv=torch.full((3, 4, 3), 0.5),
        )

        self.assertEqual(pipeline.texture.constraint, "tanh")
        self.assertIsInstance(pipeline.optimizer, torch.optim.Adam)
        self.assertEqual(pipeline.optimizer.param_groups[0]["lr"], 0.01)
        self.assertEqual([term.name for term in pipeline.losses], ["detector", "smooth"])
        self.assertEqual(pipeline.losses[1].weight, 1e-4)
        self.assertEqual(pipeline.batch_size, 1)
        self.assertEqual(pipeline.eot_samples, 1)
        self.assertIsNone(pipeline.scheduler)
        self.assertEqual(pipeline.gradient_transforms, ())
        optimized = [parameter for group in pipeline.optimizer.param_groups for parameter in group["params"]]
        self.assertEqual(optimized, [pipeline.texture.latent])
        self.assertNotIn(id(detector.weight), {id(parameter) for parameter in optimized})
        self.assertTrue(torch.equal(pipeline.generator.get_state(), torch.Generator().manual_seed(2).get_state()))

    def test_preset_step_updates_texture_and_excludes_background_from_smoothness(self) -> None:
        generator = torch.Generator().manual_seed(82)
        base_uv = torch.rand((3, 4, 3), generator=generator)
        uv_mask = torch.tensor(
            [[[1.0], [1.0], [0.0], [0.0]], [[1.0], [1.0], [1.0], [0.0]], [[0.0], [0.0], [0.0], [0.0]]]
        )
        render_mask = torch.tensor(
            [[[0.0, 1.0, 1.0, 0.0], [0.0, 1.0, 1.0, 0.0], [0.0, 0.0, 0.0, 0.0]]]
        )
        detector = DummyDetector()
        pipeline = build_fca_pipeline(
            asset=None,
            scenes=ExplicitSceneProvider([make_scene(render_mask)]),
            detector=detector,
            renderer=TinyRenderer(),
            base_uv=base_uv,
            mask=uv_mask,
            config=FCAConfig(batch_size=2, eot_samples=2, seed=7),
            image_eot=BrightnessTransform((0.9, 1.1)),
            extra_losses=[LossTerm("custom", lambda context: context.texture.square().mean(), weight=0.01)],
        )
        before = pipeline.texture.latent.detach().clone()

        result = pipeline.fit(1)[0]

        self.assertEqual(len(result.eot_contexts), 2)
        self.assertFalse(torch.equal(before, pipeline.texture.latent))
        self.assertEqual(float(detector.weight), 1.0)
        self.assertTrue(detector.training)
        self.assertTrue(
            torch.equal(
                pipeline.texture().detach() * (1 - uv_mask),
                base_uv * (1 - uv_mask),
            )
        )
        smooth = sum(
            fca_smooth_loss(
                context.render.rgba[..., :3].permute(0, 3, 1, 2),
                context.composite.object_mask,
            )
            for context in result.eot_contexts
        ) / 2
        self.assertGreater(float(smooth), 0.0)
        self.assertAlmostEqual(result.metrics["loss/smooth"], float(smooth) * 1e-4)
        expected_total = result.metrics["loss/detector"] + result.metrics["loss/smooth"] + result.metrics["loss/custom"]
        self.assertAlmostEqual(result.metrics["loss/total"], expected_total)

    def test_real_jeep_preset_render_backpropagates_and_updates_texture(self) -> None:
        obj_path = Path(__file__).resolve().parents[1] / "asserts" / "car_jeep" / "Jeep_Renegade_2016.obj"
        asset = ObjAssetLoader().from_obj(obj_path)
        base_uv = asset.meshes.textures.maps_padded()[0].detach().clone()
        scene = SceneSample(
            CameraSpec(3.0, 15.0, 0.0),
            LightSpec("ambient", ambient=0.8),
            background=torch.zeros(3, 32, 32),
        )
        pipeline = build_fca_pipeline(
            asset=asset,
            scenes=ExplicitSceneProvider([scene]),
            detector=DummyDetector(),
            renderer=PyTorch3DRenderer(RenderConfig(32)),
            base_uv=base_uv,
        )
        before = pipeline.texture.latent.detach().clone()

        result = pipeline.fit(1)[0]

        self.assertFalse(torch.equal(before, pipeline.texture.latent))
        self.assertTrue(torch.isfinite(pipeline.texture.latent.grad).all())
        self.assertGreater(result.metrics["loss/smooth"], 0.0)
        self.assertEqual(result.eot_contexts[0].render.rgba.shape, (1, 32, 32, 4))

    def test_custom_texture_and_duplicate_losses_are_validated(self) -> None:
        texture = UVTextureParameterization(torch.full((3, 4, 3), 0.5))
        arguments = dict(
            asset=None,
            scenes=ExplicitSceneProvider([make_scene()]),
            detector=DummyDetector(),
            renderer=TinyRenderer(),
        )
        with self.assertRaisesRegex(ValueError, "custom texture"):
            build_fca_pipeline(**arguments, texture=texture, base_uv=torch.ones(3, 4, 3))
        with self.assertRaisesRegex(ValueError, "duplicate"):
            build_fca_pipeline(
                **arguments,
                base_uv=torch.ones(3, 4, 3),
                extra_losses=[LossTerm("smooth", lambda context: context.texture.sum())],
            )
        with self.assertRaisesRegex(ValueError, "smooth_weight"):
            FCAConfig(smooth_weight=-1.0)


if __name__ == "__main__":
    unittest.main()
