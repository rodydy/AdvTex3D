import unittest
from pathlib import Path

import torch

from adv3d import (
    CameraSpec,
    LightSpec,
    ObjAssetLoader,
    PyTorch3DRenderer,
    RenderConfig,
    SceneSample,
    UVTextureParameterization,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
JEEP_PATH = PROJECT_ROOT / "asserts" / "car_jeep" / "Jeep_Renegade_2016.obj"


class PyTorch3DRendererTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.asset = ObjAssetLoader().from_obj(JEEP_PATH)
        cls.base_uv = cls.asset.meshes.textures.maps_padded()[0].detach().clone()
        cls.scenes = (
            SceneSample(CameraSpec(3.0, 15.0, 0.0), LightSpec("ambient", ambient=0.8)),
            SceneSample(CameraSpec(3.5, 30.0, 90.0), LightSpec("ambient", ambient=0.8)),
        )
        cls.renderer = PyTorch3DRenderer(RenderConfig(48, return_fragments=True))
        cls.output = cls.renderer.render(cls.asset, cls.base_uv, cls.scenes)

    def test_multi_view_rgba_and_fragments(self) -> None:
        self.assertEqual(self.output.rgba.shape, (2, 48, 48, 4))
        self.assertEqual(self.output.fragments.pix_to_face.shape, (2, 48, 48, 1))
        self.assertEqual(tuple(self.output.scenes), self.scenes)
        self.assertTrue(torch.isfinite(self.output.rgba).all())
        self.assertTrue((self.output.rgba[..., 3] == 0).any())
        self.assertTrue((self.output.rgba[..., 3] > 0).any())

    def test_different_cameras_produce_different_images(self) -> None:
        self.assertFalse(torch.allclose(self.output.rgba[0], self.output.rgba[1]))

    def test_render_is_deterministic_and_does_not_mutate_asset(self) -> None:
        original_maps = self.asset.meshes.textures.maps_padded().detach().clone()
        repeated = self.renderer.render(self.asset, self.base_uv, self.scenes)

        self.assertTrue(torch.allclose(repeated.rgba, self.output.rgba))
        self.assertTrue(torch.allclose(
            self.asset.meshes.textures.maps_padded(),
            original_maps,
        ))

    def test_texture_gradient_is_finite_and_nonzero(self) -> None:
        parameterization = UVTextureParameterization(self.base_uv)
        output = self.renderer.render(self.asset, parameterization(), self.scenes)

        output.rgba[..., :3].mean().backward()

        gradient = parameterization.latent.grad
        self.assertIsNotNone(gradient)
        self.assertTrue(torch.isfinite(gradient).all())
        self.assertGreater(float(gradient.abs().sum()), 0.0)

    def test_sequential_views_match_batched_views(self) -> None:
        batched = PyTorch3DRenderer(RenderConfig((32, 48))).render(
            self.asset,
            self.base_uv,
            self.scenes,
        )
        sequential = PyTorch3DRenderer(RenderConfig((32, 48), batch_views=False)).render(
            self.asset,
            self.base_uv,
            self.scenes,
        )

        self.assertEqual(batched.rgba.shape, (2, 32, 48, 4))
        self.assertTrue(torch.allclose(sequential.rgba, batched.rgba, atol=1e-6))

    def test_sequential_views_can_mix_light_types(self) -> None:
        scenes = (
            SceneSample(CameraSpec(3.0, 15.0, 0.0), LightSpec("ambient", ambient=0.8)),
            SceneSample(
                CameraSpec(3.0, 15.0, 0.0),
                LightSpec("point", position=(0.0, 2.0, 3.0), ambient=0.1, diffuse=0.8),
            ),
        )
        output = PyTorch3DRenderer(RenderConfig(32, batch_views=False)).render(
            self.asset,
            self.base_uv,
            scenes,
        )

        self.assertTrue(torch.isfinite(output.rgba).all())
        self.assertFalse(torch.allclose(output.rgba[0], output.rgba[1]))

    def test_invalid_inputs_are_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "image_size"):
            RenderConfig(0)
        with self.assertRaisesRegex(ValueError, "At least one"):
            self.renderer.render(self.asset, self.base_uv, ())
        with self.assertRaisesRegex(ValueError, "values must be in"):
            self.renderer.render(self.asset, self.base_uv + 1, self.scenes[:1])
        with self.assertRaisesRegex(ValueError, "require a position"):
            self.renderer.render(
                self.asset,
                self.base_uv,
                (SceneSample(CameraSpec(3.0, 0.0, 0.0), LightSpec("point")),),
            )

    def test_batched_views_reject_mixed_light_types(self) -> None:
        scenes = (
            self.scenes[0],
            SceneSample(
                CameraSpec(3.0, 15.0, 90.0),
                LightSpec("point", position=(0.0, 2.0, 3.0)),
            ),
        )
        with self.assertRaisesRegex(ValueError, "one light type"):
            self.renderer.render(self.asset, self.base_uv, scenes)


if __name__ == "__main__":
    unittest.main()
