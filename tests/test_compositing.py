import unittest
from pathlib import Path

import torch

from adv3d import (
    AlphaCompositor,
    CameraSpec,
    DetectionTarget,
    LightSpec,
    ObjAssetLoader,
    PyTorch3DRenderer,
    RenderConfig,
    RenderOutput,
    SceneSample,
    UVTextureParameterization,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
JEEP_PATH = PROJECT_ROOT / "asserts" / "car_jeep" / "Jeep_Renegade_2016.obj"


def make_scene(**kwargs) -> SceneSample:
    return SceneSample(CameraSpec(3.0, 0.0, 0.0), LightSpec("ambient"), **kwargs)


class AlphaCompositorTest(unittest.TestCase):
    def setUp(self) -> None:
        self.compositor = AlphaCompositor()

    def test_alpha_compositing_and_box_derivation(self) -> None:
        rgba = torch.zeros(1, 4, 4, 4)
        rgba[..., 0] = 1
        rgba[0, 1:3, 1:3, 3] = 1

        output = self.compositor.composite(RenderOutput(rgba, (make_scene(),)))

        self.assertEqual(output.images.shape, (1, 3, 4, 4))
        self.assertEqual(output.object_mask.shape, (1, 1, 4, 4))
        self.assertTrue(torch.allclose(output.images[0, 0], rgba[0, ..., 3]))
        self.assertTrue(torch.allclose(output.images[0, 1:], torch.zeros(2, 4, 4)))
        self.assertTrue(torch.allclose(
            output.targets[0].boxes,
            torch.tensor([[0.5, 0.5, 0.5, 0.5]]),
        ))
        self.assertEqual(output.targets[0].labels.tolist(), [0])
        self.assertEqual(output.targets[0].source, "mask")
        self.assertEqual(output.metadata["mask_sources"], ("alpha",))

    def test_soft_alpha_blends_foreground_and_background(self) -> None:
        rgba = torch.zeros(1, 2, 2, 4)
        rgba[..., 0] = 1
        rgba[..., 3] = 0.5
        background = torch.zeros(3, 2, 2)
        background[2] = 1

        output = self.compositor.composite(
            RenderOutput(rgba, (make_scene(background=background),))
        )

        self.assertTrue(torch.allclose(output.images[0, 0], torch.full((2, 2), 0.5)))
        self.assertTrue(torch.allclose(output.images[0, 1], torch.zeros(2, 2)))
        self.assertTrue(torch.allclose(output.images[0, 2], torch.full((2, 2), 0.5)))

    def test_external_mask_takes_precedence(self) -> None:
        rgba = torch.zeros(1, 2, 2, 4)
        rgba[..., 0] = 1
        rgba[..., 3] = 1
        external_mask = torch.tensor([[1.0, 0.0], [0.0, 0.0]])

        output = self.compositor.composite(
            RenderOutput(rgba, (make_scene(object_mask=external_mask),))
        )

        self.assertTrue(torch.allclose(output.object_mask[0, 0], external_mask))
        self.assertTrue(torch.allclose(output.images[0, 0], external_mask))
        self.assertTrue(torch.allclose(
            output.targets[0].boxes,
            torch.tensor([[0.25, 0.25, 0.5, 0.5]]),
        ))
        self.assertEqual(output.metadata["mask_sources"], ("external",))

    def test_provider_target_is_preserved(self) -> None:
        target = DetectionTarget(
            boxes=torch.tensor([[0.1, 0.2, 0.3, 0.4]]),
            labels=torch.tensor([2]),
            source="provider",
            metadata={"scene": 7},
        )
        rgba = torch.zeros(1, 2, 2, 4)
        rgba[..., 3] = 1

        output = self.compositor.composite(
            RenderOutput(rgba, (make_scene(target=target),))
        )

        self.assertIs(output.targets[0].boxes, target.boxes)
        self.assertIs(output.targets[0].labels, target.labels)
        self.assertEqual(output.targets[0].source, "provider")
        self.assertEqual(output.targets[0].metadata, {"scene": 7, "mask_source": "alpha"})
        self.assertEqual(output.metadata["annotation_sources"], ("provider",))

    def test_empty_mask_produces_empty_target(self) -> None:
        output = self.compositor.composite(
            RenderOutput(torch.zeros(1, 3, 3, 4), (make_scene(),))
        )

        self.assertEqual(output.targets[0].boxes.shape, (0, 4))
        self.assertEqual(output.targets[0].labels.shape, (0,))
        self.assertTrue(torch.count_nonzero(output.images) == 0)

    def test_background_is_resized_to_render_resolution(self) -> None:
        rgba = torch.zeros(1, 4, 4, 4)
        background = torch.full((3, 2, 2), 0.5)

        output = self.compositor.composite(
            RenderOutput(rgba, (make_scene(background=background),))
        )

        self.assertEqual(output.images.shape, (1, 3, 4, 4))
        self.assertTrue(torch.allclose(output.images, torch.full_like(output.images, 0.5)))

    def test_mismatched_external_mask_is_rejected(self) -> None:
        rgba = torch.zeros(1, 4, 4, 4)
        with self.assertRaisesRegex(ValueError, "matching the rendered image"):
            self.compositor.composite(
                RenderOutput(rgba, (make_scene(object_mask=torch.ones(2, 2)),))
            )


class RenderCompositeGradientTest(unittest.TestCase):
    def test_latent_to_composite_gradient_is_finite_and_nonzero(self) -> None:
        asset = ObjAssetLoader().from_obj(JEEP_PATH)
        base_uv = asset.meshes.textures.maps_padded()[0].detach().clone()
        parameterization = UVTextureParameterization(base_uv)
        scene = SceneSample(
            CameraSpec(3.0, 15.0, 0.0),
            LightSpec("ambient", ambient=0.8),
            background=torch.zeros(3, 32, 32),
        )
        render = PyTorch3DRenderer(RenderConfig(32)).render(asset, parameterization(), (scene,))

        composite = AlphaCompositor().composite(render)
        composite.images.mean().backward()

        gradient = parameterization.latent.grad
        self.assertEqual(composite.images.shape, (1, 3, 32, 32))
        self.assertEqual(composite.targets[0].boxes.shape, (1, 4))
        self.assertIsNotNone(gradient)
        self.assertTrue(torch.isfinite(gradient).all())
        self.assertGreater(float(gradient.abs().sum()), 0.0)


if __name__ == "__main__":
    unittest.main()
