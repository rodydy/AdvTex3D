import unittest

import torch

from adv3d import (
    CameraSpec,
    Compose,
    ExplicitSceneProvider,
    LightSpec,
    RandomCameraTransform,
    RandomLightTransform,
    SceneSample,
)


def make_scenes(count: int = 3) -> tuple[SceneSample, ...]:
    return tuple(
        SceneSample(
            CameraSpec(distance=index + 2.0, elevation=10.0, azimuth=index * 30.0),
            LightSpec("point", position=(0.0, 1.0, 3.0), ambient=0.2, diffuse=0.7),
            metadata={"name": f"scene-{index}"},
        )
        for index in range(count)
    )


class ExplicitSceneProviderTest(unittest.TestCase):
    def test_sampling_is_reproducible_and_records_indices(self) -> None:
        provider = ExplicitSceneProvider(make_scenes())

        first = provider.sample(8, step=4, generator=torch.Generator().manual_seed(17))
        second = provider.sample(8, step=4, generator=torch.Generator().manual_seed(17))

        self.assertEqual([scene.camera.distance for scene in first], [scene.camera.distance for scene in second])
        self.assertEqual([scene.metadata["step"] for scene in first], [4] * 8)
        self.assertTrue(all(0 <= scene.metadata["scene_index"] < 3 for scene in first))
        self.assertEqual([scene.metadata["name"] for scene in provider.scenes], ["scene-0", "scene-1", "scene-2"])
        self.assertTrue(all("scene_index" not in scene.metadata for scene in provider.scenes))

    def test_sampling_without_replacement_is_unique_and_bounded(self) -> None:
        provider = ExplicitSceneProvider(make_scenes(), with_replacement=False)
        scenes = provider.sample(3, step=0, generator=torch.Generator().manual_seed(3))

        self.assertEqual(len({scene.metadata["scene_index"] for scene in scenes}), 3)
        with self.assertRaisesRegex(ValueError, "cannot exceed"):
            provider.sample(4, step=0)
        with self.assertRaisesRegex(ValueError, "batch_size"):
            provider.sample(0, step=0)


class SceneSamplingTransformTest(unittest.TestCase):
    def setUp(self) -> None:
        self.scenes = make_scenes(2)

    def test_camera_sampling_is_reproducible_and_non_mutating(self) -> None:
        transform = RandomCameraTransform(
            distance=(2.0, 5.0),
            elevation=(-20.0, 30.0),
            azimuth=(0.0, 360.0),
            fov=(40.0, 70.0),
        )
        original = self.scenes[0].camera

        first = transform.apply(self.scenes, generator=torch.Generator().manual_seed(11))
        second = transform.apply(self.scenes, generator=torch.Generator().manual_seed(11))
        different = transform.apply(self.scenes, generator=torch.Generator().manual_seed(12))

        self.assertEqual(tuple(scene.camera for scene in first), tuple(scene.camera for scene in second))
        self.assertNotEqual(first[0].camera, different[0].camera)
        self.assertEqual(self.scenes[0].camera, original)
        for scene in first:
            self.assertTrue(2.0 <= scene.camera.distance <= 5.0)
            self.assertTrue(-20.0 <= scene.camera.elevation <= 30.0)
            self.assertTrue(0.0 <= scene.camera.azimuth <= 360.0)
            self.assertTrue(40.0 <= scene.camera.fov <= 70.0)
            self.assertEqual(scene.metadata["eot"][0]["transform"], "RandomCameraTransform")

    def test_light_sampling_checks_ranges_and_records_parameters(self) -> None:
        transform = RandomLightTransform(
            position=((-1.0, 1.0), (2.0, 3.0), (4.0, 6.0)),
            ambient=(0.1, 0.3),
            diffuse=(0.5, 0.8),
            specular=(0.0, 0.2),
        )

        first = transform.apply(self.scenes, generator=torch.Generator().manual_seed(5))
        second = transform.apply(self.scenes, generator=torch.Generator().manual_seed(5))

        self.assertEqual(tuple(scene.light for scene in first), tuple(scene.light for scene in second))
        for scene in first:
            self.assertTrue(-1.0 <= scene.light.position[0] <= 1.0)
            self.assertTrue(2.0 <= scene.light.position[1] <= 3.0)
            self.assertTrue(4.0 <= scene.light.position[2] <= 6.0)
            self.assertTrue(0.1 <= scene.light.ambient <= 0.3)
            self.assertTrue(0.5 <= scene.light.diffuse <= 0.8)
            self.assertTrue(0.0 <= scene.light.specular <= 0.2)
            self.assertEqual(scene.metadata["eot"][0]["parameters"]["position"], scene.light.position)

    def test_compose_matches_manual_ordered_application(self) -> None:
        transforms = (
            RandomCameraTransform(distance=(2.0, 4.0), azimuth=(0.0, 90.0)),
            RandomLightTransform(ambient=(0.1, 0.4)),
        )
        compose = Compose(transforms)

        composed = compose.apply(self.scenes, generator=torch.Generator().manual_seed(23))
        expected_generator = torch.Generator().manual_seed(23)
        expected = self.scenes
        for transform in transforms:
            expected = transform.apply(expected, generator=expected_generator)

        self.assertEqual(tuple(scene.camera for scene in composed), tuple(scene.camera for scene in expected))
        self.assertEqual(tuple(scene.light for scene in composed), tuple(scene.light for scene in expected))
        self.assertEqual(composed[0].metadata["eot"], expected[0].metadata["eot"])
        self.assertEqual(
            [entry["transform"] for entry in composed[0].metadata["eot"]],
            ["RandomCameraTransform", "RandomLightTransform"],
        )

    def test_invalid_ranges_and_ambient_position_sampling_are_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "distance"):
            RandomCameraTransform(distance=(0.0, 2.0))
        with self.assertRaisesRegex(ValueError, "FoV"):
            RandomCameraTransform(fov=(0.0, 60.0))
        with self.assertRaisesRegex(ValueError, "non-negative"):
            RandomLightTransform(ambient=(-0.1, 0.5))

        ambient_scene = SceneSample(CameraSpec(3.0, 0.0, 0.0), LightSpec("ambient"))
        transform = RandomLightTransform(position=((0.0, 1.0), (0.0, 1.0), (0.0, 1.0)))
        with self.assertRaisesRegex(ValueError, "point lights"):
            transform.apply((ambient_scene,))


if __name__ == "__main__":
    unittest.main()
