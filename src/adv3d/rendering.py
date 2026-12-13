from __future__ import annotations

import math
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Sequence

import torch

from adv3d.assets import MeshAsset
from adv3d.scene import CameraSpec, LightSpec, RenderOutput, SceneSample


@dataclass(frozen=True)
class RenderConfig:
    image_size: int | tuple[int, int]
    faces_per_pixel: int = 1
    blur_radius: float = 0.0
    bin_size: int = 0
    device: torch.device | str = "cpu"
    batch_views: bool = True
    return_fragments: bool = False
    shininess: float = 64.0

    def __post_init__(self) -> None:
        sizes = (self.image_size, self.image_size) if isinstance(self.image_size, int) else self.image_size
        if len(sizes) != 2 or any(isinstance(size, bool) or size <= 0 for size in sizes):
            raise ValueError("image_size must be a positive integer or a pair of positive integers.")
        if isinstance(self.faces_per_pixel, bool) or self.faces_per_pixel <= 0:
            raise ValueError("faces_per_pixel must be a positive integer.")
        if not math.isfinite(self.blur_radius) or self.blur_radius < 0:
            raise ValueError("blur_radius must be finite and non-negative.")
        if isinstance(self.bin_size, bool) or self.bin_size < 0:
            raise ValueError("bin_size must be a non-negative integer.")
        if not math.isfinite(self.shininess) or self.shininess <= 0:
            raise ValueError("shininess must be finite and positive.")


class Renderer(ABC):
    """Maps one mesh, one UV texture, and one or more scenes to batched RGBA."""

    @abstractmethod
    def render(
        self,
        asset: MeshAsset,
        texture: torch.Tensor,
        scenes: Sequence[SceneSample],
    ) -> RenderOutput:
        """Render without loading backgrounds, applying EOT, or computing losses."""


class PyTorch3DRenderer(Renderer):
    """Differentiable FoV/Phong renderer with batched cameras and lights."""

    def __init__(self, config: RenderConfig) -> None:
        self.config = config
        self.device = torch.device(config.device)

    def render(
        self,
        asset: MeshAsset,
        texture: torch.Tensor,
        scenes: Sequence[SceneSample],
    ) -> RenderOutput:
        from pytorch3d.renderer.mesh.rasterizer import Fragments

        scene_batch = tuple(scenes)
        if not scene_batch:
            raise ValueError("At least one SceneSample is required for rendering.")
        self._validate_texture(texture)
        for scene in scene_batch:
            self._validate_camera(scene.camera)
            self._validate_light(scene.light)

        if self.config.batch_views:
            rgba, fragments = self._render_batch(asset, texture, scene_batch)
        else:
            renders = [self._render_batch(asset, texture, (scene,)) for scene in scene_batch]
            rgba = torch.cat([item[0] for item in renders], dim=0)
            fragment_batch = [item[1] for item in renders]
            fragments = Fragments(
                pix_to_face=torch.cat([item.pix_to_face for item in fragment_batch], dim=0),
                zbuf=torch.cat([item.zbuf for item in fragment_batch], dim=0),
                bary_coords=torch.cat([item.bary_coords for item in fragment_batch], dim=0),
                dists=(
                    torch.cat([item.dists for item in fragment_batch], dim=0)
                    if all(item.dists is not None for item in fragment_batch)
                    else None
                ),
            )

        if not torch.isfinite(rgba).all():
            raise RuntimeError("Renderer produced non-finite RGBA values.")
        return RenderOutput(
            rgba=rgba,
            scenes=scene_batch,
            fragments=fragments if self.config.return_fragments else None,
            metadata={
                "backend": "pytorch3d",
                "batch_views": self.config.batch_views,
                "image_size": self.config.image_size,
            },
        )

    def _render_batch(
        self,
        asset: MeshAsset,
        texture: torch.Tensor,
        scenes: Sequence[SceneSample],
    ):
        from pytorch3d.renderer import (
            FoVPerspectiveCameras,
            Materials,
            MeshRasterizer,
            RasterizationSettings,
            SoftPhongShader,
            TexturesUV,
        )

        batch_size = len(scenes)
        source_textures = asset.meshes.textures
        if not isinstance(source_textures, TexturesUV):
            raise ValueError("PyTorch3DRenderer requires a mesh with TexturesUV.")
        meshes = asset.meshes.to(self.device).extend(batch_size)
        source_textures = meshes.textures
        maps = texture.to(device=self.device, dtype=meshes.verts_packed().dtype).unsqueeze(0)
        maps = maps.expand(batch_size, -1, -1, -1)
        meshes.textures = TexturesUV(
            maps=maps,
            faces_uvs=source_textures.faces_uvs_padded(),
            verts_uvs=source_textures.verts_uvs_padded(),
            padding_mode=source_textures.padding_mode,
            align_corners=source_textures.align_corners,
            sampling_mode=source_textures.sampling_mode,
        )

        cameras = self._build_cameras(tuple(scene.camera for scene in scenes))
        lights = self._build_lights(tuple(scene.light for scene in scenes))
        rasterizer = MeshRasterizer(
            cameras=cameras,
            raster_settings=RasterizationSettings(
                image_size=self.config.image_size,
                blur_radius=self.config.blur_radius,
                faces_per_pixel=self.config.faces_per_pixel,
                bin_size=self.config.bin_size,
            ),
        )
        fragments = rasterizer(meshes, cameras=cameras)
        shader = SoftPhongShader(
            device=self.device,
            cameras=cameras,
            lights=lights,
            materials=Materials(device=self.device, shininess=self.config.shininess),
        )
        rgba = shader(fragments=fragments, meshes=meshes, cameras=cameras, lights=lights)
        return rgba, fragments

    def _build_cameras(self, specs: Sequence[CameraSpec]):
        from pytorch3d.renderer import FoVPerspectiveCameras, look_at_view_transform

        rotations, translations = look_at_view_transform(
            dist=[spec.distance for spec in specs],
            elev=[spec.elevation for spec in specs],
            azim=[spec.azimuth for spec in specs],
            degrees=True,
            device=self.device,
        )
        camera_rotations = []
        for index, spec in enumerate(specs):
            rotation = rotations[index]
            if spec.rotation is not None:
                additional = spec.rotation.to(device=self.device, dtype=rotation.dtype)
                rotation = additional @ rotation
            camera_rotations.append(rotation)
        return FoVPerspectiveCameras(
            device=self.device,
            R=torch.stack(camera_rotations),
            T=translations,
            fov=[spec.fov for spec in specs],
            degrees=True,
        )

    def _build_lights(self, specs: Sequence[LightSpec]):
        from pytorch3d.renderer import AmbientLights, PointLights

        kinds = {spec.kind for spec in specs}
        if len(kinds) != 1:
            raise ValueError("A render batch must use one light type; disable batch_views to mix light types.")
        if kinds == {"ambient"}:
            return AmbientLights(
                device=self.device,
                ambient_color=[self._light_color(spec, spec.ambient) for spec in specs],
            )
        return PointLights(
            device=self.device,
            location=[spec.position for spec in specs],
            ambient_color=[self._light_color(spec, spec.ambient) for spec in specs],
            diffuse_color=[self._light_color(spec, spec.diffuse) for spec in specs],
            specular_color=[self._light_color(spec, spec.specular) for spec in specs],
        )

    @staticmethod
    def _light_color(spec: LightSpec, strength: float) -> tuple[float, float, float]:
        return tuple(channel * strength for channel in spec.color)

    @staticmethod
    def _validate_texture(texture: torch.Tensor) -> None:
        if texture.ndim != 3 or texture.shape[-1] != 3 or not texture.is_floating_point():
            raise ValueError("texture must be a floating-point HWC tensor with three color channels.")
        if texture.shape[0] == 0 or texture.shape[1] == 0 or not torch.isfinite(texture).all():
            raise ValueError("texture must be non-empty and contain only finite values.")
        if torch.any((texture < 0) | (texture > 1)):
            raise ValueError("texture values must be in [0, 1].")

    @staticmethod
    def _validate_camera(camera: CameraSpec) -> None:
        values = (camera.distance, camera.elevation, camera.azimuth, camera.fov)
        if any(not math.isfinite(value) for value in values) or camera.distance <= 0:
            raise ValueError("Camera parameters must be finite and distance must be positive.")
        if not 0 < camera.fov < 180:
            raise ValueError("Camera FoV must be between 0 and 180 degrees.")
        if camera.rotation is not None:
            if camera.rotation.shape != (3, 3) or not torch.isfinite(camera.rotation).all():
                raise ValueError("Camera rotation must be a finite (3, 3) tensor.")

    @staticmethod
    def _validate_light(light: LightSpec) -> None:
        if light.kind not in {"ambient", "point"}:
            raise ValueError(f"Unsupported light type: {light.kind}")
        if light.kind == "point" and light.position is None:
            raise ValueError("Point lights require a position.")
        values = (*light.color, light.ambient, light.diffuse, light.specular)
        if any(not math.isfinite(value) or value < 0 for value in values):
            raise ValueError("Light colors and strengths must be finite and non-negative.")
        if light.position is not None and any(not math.isfinite(value) for value in light.position):
            raise ValueError("Light position must contain only finite values.")
