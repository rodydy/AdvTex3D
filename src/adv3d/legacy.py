from __future__ import annotations

import math
from pathlib import Path
from typing import Sequence

import torch

from adv3d.scene import CameraSpec, DetectionTarget, LightSpec, SceneProvider, SceneSample

_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}


class LegacySceneProvider(SceneProvider):
    """Adapt background/masks/labels directories and filename-encoded camera poses."""

    def __init__(
        self,
        root: str | Path,
        *,
        light: LightSpec | None = None,
        fov: float = 60.0,
        with_replacement: bool = True,
        device: torch.device | str = "cpu",
    ) -> None:
        self.root = Path(root).expanduser().resolve()
        self.background_dir = self.root / "background"
        self.masks_dir = self.root / "masks"
        self.labels_dir = self.root / "labels"
        for directory in (self.background_dir, self.masks_dir, self.labels_dir):
            if not directory.is_dir():
                raise FileNotFoundError(f"Legacy scene directory is missing: {directory}")
        if not math.isfinite(fov) or not 0 < fov < 180:
            raise ValueError("Legacy camera FoV must be between 0 and 180 degrees.")

        self.light = light or LightSpec("ambient", ambient=1.0)
        self.fov = fov
        self.with_replacement = with_replacement
        self.device = torch.device(device)
        self.file_names = tuple(
            sorted(
                path.name
                for path in self.background_dir.iterdir()
                if path.is_file() and path.suffix.lower() in _IMAGE_EXTENSIONS
            )
        )
        if not self.file_names:
            raise ValueError(f"No legacy background images were found in {self.background_dir}.")
        for file_name in self.file_names:
            self._parse_pose(file_name)

    def __len__(self) -> int:
        return len(self.file_names)

    def scene_at(self, index: int) -> SceneSample:
        if isinstance(index, bool) or not isinstance(index, int) or not 0 <= index < len(self):
            raise IndexError(f"Legacy scene index is out of range: {index}")
        file_name = self.file_names[index]
        distance, elevation, azimuth, scene_id = self._parse_pose(file_name)
        background_path = self.background_dir / file_name
        mask_path = self.masks_dir / file_name
        label_path = self.labels_dir / f"{Path(file_name).stem}.txt"
        background = self._read_background(background_path)
        object_mask = self._read_mask(mask_path)
        if background.shape[1:] != object_mask.shape:
            raise ValueError(f"Background and mask dimensions differ for '{file_name}'.")
        target = self._read_target(label_path)
        return SceneSample(
            camera=CameraSpec(
                distance=distance,
                elevation=elevation,
                azimuth=azimuth,
                fov=self.fov,
            ),
            light=self.light,
            background=background,
            object_mask=object_mask,
            target=target,
            metadata={
                "legacy_file": file_name,
                "scene_index": index,
                "scene_id": scene_id,
                "source_path": str(self.root),
            },
        )

    def sample(
        self,
        batch_size: int,
        *,
        step: int,
        generator: torch.Generator | None = None,
    ) -> Sequence[SceneSample]:
        if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size <= 0:
            raise ValueError("batch_size must be a positive integer.")
        if isinstance(step, bool) or not isinstance(step, int) or step < 0:
            raise ValueError("step must be a non-negative integer.")
        device = generator.device if generator is not None else torch.device("cpu")
        if self.with_replacement:
            indices = torch.randint(0, len(self), (batch_size,), generator=generator, device=device)
        else:
            if batch_size > len(self):
                raise ValueError("batch_size cannot exceed the scene count without replacement.")
            indices = torch.randperm(len(self), generator=generator, device=device)[:batch_size]

        scenes = []
        for index_tensor in indices.cpu():
            scene = self.scene_at(int(index_tensor))
            scene.metadata["step"] = step
            scenes.append(scene)
        return tuple(scenes)

    @staticmethod
    def _parse_pose(file_name: str) -> tuple[float, float, float, int]:
        parts = Path(file_name).stem.split("_")
        if len(parts) != 4:
            raise ValueError(
                f"Legacy filename must be '<distance>_<elevation>_<azimuth>_<scene>': {file_name}"
            )
        try:
            distance, elevation, azimuth = (float(value) for value in parts[:3])
            scene_id = int(parts[3])
        except ValueError as exc:
            raise ValueError(f"Legacy filename contains a non-numeric pose: {file_name}") from exc
        if not all(math.isfinite(value) for value in (distance, elevation, azimuth)) or distance <= 0:
            raise ValueError(f"Legacy camera distance must be finite and positive: {file_name}")
        return distance, elevation, azimuth, scene_id

    def _read_background(self, path: Path) -> torch.Tensor:
        from PIL import Image

        with Image.open(path) as source:
            image = source.convert("RGB")
            width, height = image.size
            data = bytearray(image.tobytes())
        tensor = torch.frombuffer(data, dtype=torch.uint8).reshape(height, width, 3)
        return tensor.permute(2, 0, 1).to(device=self.device, dtype=torch.float32) / 255

    def _read_mask(self, path: Path) -> torch.Tensor:
        from PIL import Image

        with Image.open(path) as source:
            image = source.convert("L")
            width, height = image.size
            data = bytearray(image.tobytes())
        tensor = torch.frombuffer(data, dtype=torch.uint8).reshape(height, width)
        return tensor.to(device=self.device, dtype=torch.float32) / 255

    def _read_target(self, path: Path) -> DetectionTarget:
        boxes = []
        labels = []
        for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
            if not line.strip():
                continue
            parts = line.split()
            if len(parts) != 5:
                raise ValueError(f"Expected five YOLO fields at {path}:{line_number}.")
            try:
                class_id = int(parts[0])
                box = [float(value) for value in parts[1:]]
            except ValueError as exc:
                raise ValueError(f"Invalid YOLO value at {path}:{line_number}.") from exc
            if class_id < 0 or any(not math.isfinite(value) or not 0 <= value <= 1 for value in box):
                raise ValueError(f"YOLO class or normalized box is out of range at {path}:{line_number}.")
            labels.append(class_id)
            boxes.append(box)
        return DetectionTarget(
            boxes=torch.tensor(boxes, dtype=torch.float32, device=self.device).reshape(-1, 4),
            labels=torch.tensor(labels, dtype=torch.long, device=self.device),
            source="provider",
            metadata={"label_file": str(path)},
        )
