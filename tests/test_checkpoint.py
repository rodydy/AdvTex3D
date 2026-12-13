import tempfile
import unittest
from pathlib import Path

import torch
from PIL import Image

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
    RenderOutput,
    Renderer,
    SceneSample,
    TorchCheckpointStore,
    UVTextureParameterization,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
JEEP_PATH = PROJECT_ROOT / "asserts" / "car_jeep" / "Jeep_Renegade_2016.obj"


class DummyDetector(DetectorLossAdapter):
    def train(self) -> None:
        pass

    def compute_loss(self, images, targets) -> LossOutput:
        return LossOutput(images.mean(), {"mean": images.mean()})


class TinyRenderer(Renderer):
    def render(self, asset, texture, scenes) -> RenderOutput:
        rgba = texture.mean().expand(len(scenes), 1, 1, 4).clone()
        rgba[..., 3] = 1
        return RenderOutput(rgba, scenes)


def make_pipeline(*, asset=None, texture_shape=(2, 2, 3), scheduler=True) -> AttackPipeline:
    detector = DummyDetector()
    scene = SceneSample(CameraSpec(3.0, 0.0, 0.0), LightSpec("ambient", ambient=1.0))
    return AttackPipeline(
        asset=asset,
        texture=UVTextureParameterization(torch.full(texture_shape, 0.5)),
        renderer=TinyRenderer(),
        scenes=ExplicitSceneProvider([scene]),
        compositor=AlphaCompositor(),
        detector=detector,
        losses=[LossTerm("detector", DetectorObjective(detector))],
        optimizer=lambda parameters: torch.optim.AdamW(parameters, lr=0.01),
        scheduler=(
            (lambda optimizer: torch.optim.lr_scheduler.StepLR(optimizer, step_size=1, gamma=0.9))
            if scheduler
            else None
        ),
        image_eot=BrightnessTransform((0.5, 1.5)),
        eot_samples=2,
        seed=19,
    )


def assert_nested_equal(test: unittest.TestCase, expected, actual) -> None:
    if isinstance(expected, torch.Tensor):
        test.assertTrue(torch.equal(expected, actual))
    elif isinstance(expected, dict):
        test.assertEqual(expected.keys(), actual.keys())
        for key in expected:
            assert_nested_equal(test, expected[key], actual[key])
    elif isinstance(expected, (list, tuple)):
        test.assertEqual(len(expected), len(actual))
        for expected_item, actual_item in zip(expected, actual):
            assert_nested_equal(test, expected_item, actual_item)
    else:
        test.assertEqual(expected, actual)


class CheckpointTest(unittest.TestCase):
    def test_resume_matches_continuous_training_and_writes_previews(self) -> None:
        continuous = make_pipeline()
        continuous.fit(1, steps_per_epoch=2)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "attack.pt"
            continuous.save_checkpoint(
                path,
                config={"experiment": "resume-test"},
                metadata={"reason": "unit-test"},
            )
            self.assertTrue(path.is_file())
            for suffix, image_format in ((".png", "PNG"), (".jpg", "JPEG")):
                with Image.open(path.with_suffix(suffix)) as preview:
                    self.assertEqual(preview.format, image_format)
                    self.assertEqual(preview.size, (2, 2))
                    preview.verify()

            resumed = make_pipeline()
            state = resumed.load_checkpoint(path)
            self.assertEqual(state.step, 2)
            self.assertEqual(state.epoch, 1)
            self.assertEqual(state.config["user"]["experiment"], "resume-test")
            self.assertEqual(resumed.global_step, 2)
            self.assertEqual(resumed.epoch, 1)

            expected = continuous.fit(1, steps_per_epoch=2)
            actual = resumed.fit(1, steps_per_epoch=2)

        self.assertEqual(continuous.global_step, resumed.global_step)
        self.assertEqual(continuous.epoch, resumed.epoch)
        self.assertTrue(torch.equal(continuous.texture.latent, resumed.texture.latent))
        self.assertTrue(torch.equal(continuous.generator.get_state(), resumed.generator.get_state()))
        assert_nested_equal(self, continuous.optimizer.state_dict(), resumed.optimizer.state_dict())
        assert_nested_equal(self, continuous.scheduler.state_dict(), resumed.scheduler.state_dict())
        for expected_result, actual_result in zip(expected, actual):
            self.assertEqual(expected_result.context.step, actual_result.context.step)
            self.assertEqual(expected_result.context.epoch, actual_result.context.epoch)
            self.assertEqual(expected_result.metrics, actual_result.metrics)
            self.assertTrue(torch.equal(expected_result.total_loss, actual_result.total_loss))

    def test_resume_rejects_asset_and_texture_shape_mismatches(self) -> None:
        asset = ObjAssetLoader().from_obj(JEEP_PATH)
        pipeline = make_pipeline(asset=asset)
        state = pipeline.checkpoint_state()
        wrong_asset = make_pipeline()
        with self.assertRaisesRegex(ValueError, "fingerprint"):
            wrong_asset.load_checkpoint_state(state)

        wrong_shape = make_pipeline(asset=asset, texture_shape=(3, 2, 3))
        before = wrong_shape.texture.latent.detach().clone()
        with self.assertRaisesRegex(ValueError, "shape"):
            wrong_shape.load_checkpoint_state(state)
        self.assertTrue(torch.equal(before, wrong_shape.texture.latent))

    def test_scheduler_presence_and_preview_values_are_validated(self) -> None:
        state = make_pipeline().checkpoint_state()
        with self.assertRaisesRegex(ValueError, "scheduler"):
            make_pipeline(scheduler=False).load_checkpoint_state(state)
        with self.assertRaisesRegex(ValueError, "UV preview"):
            TorchCheckpointStore.save_uv_previews("unused.pt", torch.full((2, 2, 3), 2.0))


if __name__ == "__main__":
    unittest.main()
