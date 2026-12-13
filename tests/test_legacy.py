import shutil
import tempfile
import unittest
from pathlib import Path

import torch

from adv3d import AlphaCompositor, LegacySceneProvider, ObjAssetLoader, PyTorch3DRenderer, RenderConfig

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASET_ROOT = PROJECT_ROOT / "asserts" / "datasets" / "my_dataset" / "org" / "test"
JEEP_PATH = PROJECT_ROOT / "asserts" / "car_jeep" / "Jeep_Renegade_2016.obj"


class LegacySceneProviderTest(unittest.TestCase):
    def setUp(self) -> None:
        self.provider = LegacySceneProvider(DATASET_ROOT)

    def test_real_scene_pose_images_and_target(self) -> None:
        index = self.provider.file_names.index("8_45_0_27.jpg")
        scene = self.provider.scene_at(index)

        self.assertEqual(scene.camera.distance, 8.0)
        self.assertEqual(scene.camera.elevation, 45.0)
        self.assertEqual(scene.camera.azimuth, 0.0)
        self.assertEqual(scene.camera.fov, 60.0)
        self.assertEqual(scene.background.shape, (3, 640, 640))
        self.assertEqual(scene.object_mask.shape, (640, 640))
        self.assertTrue(0 <= scene.background.min() <= scene.background.max() <= 1)
        self.assertTrue(0 <= scene.object_mask.min() <= scene.object_mask.max() <= 1)
        self.assertEqual(scene.target.labels.tolist(), [2])
        self.assertTrue(torch.allclose(
            scene.target.boxes,
            torch.tensor([[0.5028632198952879, 0.4374181937172775, 0.25032722513089, 0.43439136125654443]]),
        ))
        self.assertEqual(scene.target.source, "provider")
        self.assertEqual(scene.metadata["scene_id"], 27)
        self.assertEqual(scene.metadata["legacy_file"], "8_45_0_27.jpg")

    def test_sampling_is_reproducible(self) -> None:
        first = self.provider.sample(5, step=8, generator=torch.Generator().manual_seed(31))
        second = self.provider.sample(5, step=8, generator=torch.Generator().manual_seed(31))

        self.assertEqual(
            [scene.metadata["legacy_file"] for scene in first],
            [scene.metadata["legacy_file"] for scene in second],
        )
        self.assertEqual([scene.metadata["step"] for scene in first], [8] * 5)

    def test_sampling_without_replacement(self) -> None:
        provider = LegacySceneProvider(DATASET_ROOT, with_replacement=False)
        scenes = provider.sample(2, step=0, generator=torch.Generator().manual_seed(2))
        self.assertEqual(len({scene.metadata["scene_index"] for scene in scenes}), 2)
        with self.assertRaisesRegex(ValueError, "cannot exceed"):
            provider.sample(3, step=0)

    def test_labels_are_loaded_lazily_and_support_multiple_or_empty_rows(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = self._copy_scene(temp_dir)
            label_path = root / "labels" / "8_45_0_27.txt"
            label_path.write_text(
                "2 0.5 0.5 0.25 0.25\n3 0.25 0.25 0.1 0.1\n",
                encoding="utf-8",
            )
            provider = LegacySceneProvider(root)

            multi_target = provider.scene_at(0).target
            self.assertEqual(multi_target.labels.tolist(), [2, 3])
            self.assertEqual(multi_target.boxes.shape, (2, 4))

            label_path.write_text("", encoding="utf-8")
            empty_target = provider.scene_at(0).target
            self.assertEqual(empty_target.boxes.shape, (0, 4))
            self.assertEqual(empty_target.labels.shape, (0,))

    def test_invalid_pose_is_rejected_during_discovery(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = self._copy_scene(temp_dir)
            background = root / "background"
            (background / "bad.jpg").write_bytes((background / "8_45_0_27.jpg").read_bytes())
            with self.assertRaisesRegex(ValueError, "Legacy filename"):
                LegacySceneProvider(root)

    def test_missing_mask_and_invalid_labels_raise_clear_errors(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = self._copy_scene(temp_dir)
            provider = LegacySceneProvider(root)
            (root / "masks" / "8_45_0_27.jpg").unlink()
            with self.assertRaises(FileNotFoundError):
                provider.scene_at(0)

        with tempfile.TemporaryDirectory() as temp_dir:
            root = self._copy_scene(temp_dir)
            (root / "labels" / "8_45_0_27.txt").write_text("2 0.5 0.5\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "five YOLO fields"):
                LegacySceneProvider(root).scene_at(0)

    def test_real_legacy_scene_renders_and_composites(self) -> None:
        scene = self.provider.scene_at(0)
        asset = ObjAssetLoader().from_obj(JEEP_PATH, normalization_mode="preserve")
        texture = asset.meshes.textures.maps_padded()[0]

        render = PyTorch3DRenderer(RenderConfig(640)).render(asset, texture, (scene,))
        output = AlphaCompositor().composite(render)

        self.assertEqual(output.images.shape, (1, 3, 640, 640))
        self.assertEqual(output.object_mask.shape, (1, 1, 640, 640))
        self.assertTrue(torch.equal(output.targets[0].boxes, scene.target.boxes))
        self.assertTrue(torch.equal(output.object_mask[0, 0], scene.object_mask))
        self.assertTrue(torch.isfinite(output.images).all())

    @staticmethod
    def _copy_scene(temp_dir: str) -> Path:
        root = Path(temp_dir)
        for directory in ("background", "masks", "labels"):
            (root / directory).mkdir()
        file_name = "8_45_0_27.jpg"
        shutil.copyfile(DATASET_ROOT / "background" / file_name, root / "background" / file_name)
        shutil.copyfile(DATASET_ROOT / "masks" / file_name, root / "masks" / file_name)
        shutil.copyfile(DATASET_ROOT / "labels" / "8_45_0_27.txt", root / "labels" / "8_45_0_27.txt")
        return root


if __name__ == "__main__":
    unittest.main()
