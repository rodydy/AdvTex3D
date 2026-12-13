import tempfile
import unittest
from pathlib import Path

import torch

from adv3d.assets import MeshConstraints, ObjAssetLoader

PROJECT_ROOT = Path(__file__).resolve().parents[1]
JEEP_PATH = PROJECT_ROOT / "asserts" / "car_jeep" / "Jeep_Renegade_2016.obj"


def write_simple_obj(directory: Path, *, with_uv: bool = True) -> Path:
    (directory / "texture.ppm").write_bytes(b"P6\n1 1\n255\n\xff\x00\x00")
    (directory / "simple.mtl").write_text(
        "newmtl red\nKd 1 0 0\nmap_Kd texture.ppm\n",
        encoding="utf-8",
    )
    if with_uv:
        uv_and_faces = (
            "vt 0 0\nvt 1 0\nvt 1 1\nvt 0 1\n"
            "f 1/1 2/2 3/3\nf 1/1 3/3 4/4\n"
        )
    else:
        uv_and_faces = "f 1 2 3\nf 1 3 4\n"
    obj_path = directory / "simple.obj"
    obj_path.write_text(
        "mtllib simple.mtl\nusemtl red\n"
        "v 0 0 0\nv 2 0 0\nv 2 1 0\nv 0 1 0\n" + uv_and_faces,
        encoding="utf-8",
    )
    return obj_path


class SimpleObjAssetTest(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.directory = Path(self.temp_dir.name)
        self.obj_path = write_simple_obj(self.directory)
        self.loader = ObjAssetLoader()

    def tearDown(self) -> None:
        self.temp_dir.cleanup()

    def test_canonical_normalization_and_uv_metadata(self) -> None:
        asset = self.loader.from_obj(self.obj_path)

        self.assertTrue(torch.allclose(asset.original_bounds.size, torch.tensor([2.0, 1.0, 0.0])))
        self.assertTrue(torch.allclose(asset.canonical_bounds.center, torch.zeros(3)))
        self.assertAlmostEqual(float(asset.canonical_bounds.longest_edge), 1.0)
        self.assertTrue(torch.allclose(
            asset.canonical_bounds.min_xyz,
            torch.tensor([-0.5, -0.25, 0.0]),
        ))
        self.assertEqual(asset.uv.texture_size, (1, 1))
        self.assertEqual(asset.uv.uv_vertex_count, 4)
        self.assertEqual(asset.uv.uv_face_count, 2)
        self.assertEqual(asset.metadata, {"vertex_count": 4, "face_count": 2})

        source_verts = asset.normalization.to_source(asset.meshes.verts_packed())
        expected = torch.tensor([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [2.0, 1.0, 0.0], [0.0, 1.0, 0.0]])
        self.assertTrue(torch.allclose(source_verts, expected))

    def test_preserve_mode_only_applies_explicit_rotation(self) -> None:
        rotation = torch.tensor([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
        asset = self.loader.from_obj(
            self.obj_path,
            normalization_mode="preserve",
            rotation=rotation,
        )

        expected = torch.tensor([[0.0, 0.0, 0.0], [0.0, 2.0, 0.0], [-1.0, 2.0, 0.0], [-1.0, 0.0, 0.0]])
        self.assertTrue(torch.allclose(asset.meshes.verts_packed(), expected))
        self.assertTrue(torch.allclose(asset.canonical_bounds.size, torch.tensor([1.0, 2.0, 0.0])))
        self.assertEqual(asset.normalization.scale, 1.0)
        self.assertTrue(torch.allclose(asset.normalization.center, torch.zeros(3)))

    def test_size_constraints_are_checked_before_normalization(self) -> None:
        with self.assertRaisesRegex(ValueError, "below min_size"):
            self.loader.from_obj(self.obj_path, constraints=MeshConstraints(min_size=(0.0, 2.0, 0.0)))
        with self.assertRaisesRegex(ValueError, "exceeds max_size"):
            self.loader.from_obj(self.obj_path, constraints=MeshConstraints(max_size=(1.0, 2.0, 1.0)))

    def test_missing_uv_is_rejected(self) -> None:
        obj_path = write_simple_obj(self.directory, with_uv=False)
        with self.assertRaisesRegex(ValueError, "UV coordinates"):
            self.loader.from_obj(obj_path)

    def test_non_finite_vertices_are_rejected(self) -> None:
        self.obj_path.write_text(
            self.obj_path.read_text(encoding="utf-8").replace("v 2 0 0", "v nan 0 0", 1),
            encoding="utf-8",
        )
        with self.assertRaisesRegex(ValueError, "finite"):
            self.loader.from_obj(self.obj_path)

    def test_invalid_loader_options_are_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "canonical_size"):
            self.loader.from_obj(self.obj_path, canonical_size=0)
        with self.assertRaisesRegex(ValueError, "normalization mode"):
            self.loader.from_obj(self.obj_path, normalization_mode="invalid")
        with self.assertRaisesRegex(ValueError, "orthonormal"):
            self.loader.from_obj(self.obj_path, rotation=torch.eye(3) * 2)

    def test_invalid_constraints_are_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "min_size"):
            MeshConstraints(min_size=(-1.0, 0.0, 0.0))
        with self.assertRaisesRegex(ValueError, "min_size"):
            MeshConstraints(min_size=(2.0, 0.0, 0.0), max_size=(1.0, 1.0, 1.0))


class JeepAssetTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.asset = ObjAssetLoader().from_obj(JEEP_PATH)

    def test_real_asset_geometry_and_texture(self) -> None:
        self.assertEqual(self.asset.metadata, {"vertex_count": 2384, "face_count": 4734})
        self.assertEqual(self.asset.uv.uv_vertex_count, 1907)
        self.assertEqual(self.asset.uv.uv_face_count, 4734)
        self.assertEqual(self.asset.uv.texture_size, (640, 515))
        self.assertEqual(self.asset.meshes.textures.maps_padded().shape[-1], 3)
        self.assertTrue(torch.isfinite(self.asset.meshes.verts_packed()).all())
        self.assertTrue(torch.isfinite(self.asset.meshes.textures.maps_padded()).all())

    def test_real_asset_is_centered_and_scaled(self) -> None:
        self.assertTrue(torch.allclose(self.asset.canonical_bounds.center, torch.zeros(3), atol=1e-6))
        self.assertAlmostEqual(float(self.asset.canonical_bounds.longest_edge), 1.0, places=6)

        source_verts = self.asset.normalization.to_source(self.asset.meshes.verts_packed().cpu())
        self.assertTrue(torch.allclose(
            source_verts.min(dim=0).values,
            self.asset.original_bounds.min_xyz,
            atol=1e-5,
        ))
        self.assertTrue(torch.allclose(
            source_verts.max(dim=0).values,
            self.asset.original_bounds.max_xyz,
            atol=1e-5,
        ))


if __name__ == "__main__":
    unittest.main()
