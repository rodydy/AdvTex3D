# AGENTS.md

## Project overview

AdvTex3D is an early-stage Python framework for differentiable UV texture adversarial optimization. The current implementation establishes stable data contracts, masked UV parameterization, OBJ loading, differentiable multi-view rendering, compositing, explicit and legacy scene providers, reproducible scene/image EOT with annotation synchronization, named loss aggregation, a composable default attack pipeline, and resumable tensor checkpoints. It does not yet provide a concrete detector implementation or FCA preset.

The package uses a `src/` layout and is imported as `adv3d`.

## Technology stack and configuration

- Python 3.10 or newer.
- PyTorch 2.0 or newer, PyTorch3D 0.7 or newer, and Pillow 9 or newer are declared in `pyproject.toml`.
- `pyproject.toml` uses the setuptools build backend.
- Tests use Python's standard-library `unittest`; no third-party test runner is required.

The implementation has been checked with Python 3.11.16, PyTorch 2.4.0+cu121, and PyTorch3D 0.7.8 from the adjacent cycle-fca-attack virtual environment. This does not establish that every supported Python or dependency version has been tested.

## Architecture and code organization

`src/adv3d/` contains:

- `assets.py`: mesh metadata, bounds, reversible normalization, UV metadata, the asset-loader interface, and `ObjAssetLoader`.
- `textures.py`: texture parameterization and texture-transform interfaces, plus masked direct/sigmoid/tanh UV parameterization.
- `scene.py`: scene data contracts, `SceneProvider`, and `ExplicitSceneProvider`.
- `rendering.py`: render configuration, the renderer interface, and `PyTorch3DRenderer`.
- `compositing.py`: the compositor interface and `AlphaCompositor`.
- `eot.py`: ordered scene/image transforms and `Compose`.
- `legacy.py`: lazy `LegacySceneProvider` for background/masks/labels directories and filename-encoded poses.
- `objectives.py`: detector adapter, detector objective, loss output, weighted loss terms, and named loss aggregation.
- `pipeline.py`: optimizer factories, lifecycle hooks, step results, and the composable default attack pipeline with an overridable training step.
- `checkpoint.py`: complete checkpoint state, atomic `TorchCheckpointStore` persistence, asset fingerprints, normalization metadata, and UV previews.

`ObjAssetLoader` loads one UV-mapped OBJ, rejects missing/non-finite geometry and UV data, validates source-unit size constraints, applies explicit rotation and canonical/preserve normalization, and retains the reversible transform. It does not generate UV coordinates or guess model units and orientation.

`PyTorch3DRenderer` replaces only the UV texture map on an extended mesh, renders FoV perspective views with ambient or point lights through a Phong shader, returns NHWC RGBA, and optionally returns batched fragments. Batched views require one light type; sequential views can mix light types. The renderer does not composite backgrounds or apply EOT.

`AlphaCompositor` uses an external scene mask when provided and rendered alpha otherwise. It composites over CHW backgrounds, resizing backgrounds when necessary, clamps detector images to `[0, 1]`, preserves provider targets, and derives normalized cxcywh boxes from final masks when targets are absent. External masks must already match the rendered spatial dimensions. Mask and annotation sources are recorded in batch metadata.

`ExplicitSceneProvider` samples user-provided scenes with or without replacement. `RandomCameraTransform` and `RandomLightTransform` sample uniform camera and light ranges through a caller-provided `torch.Generator`, return new scene objects, and append sampled parameters to the scene's ordered EOT metadata.

Image EOT includes `BrightnessTransform`, `GaussianNoiseTransform`, `GaussianBlurTransform`, `RandomHorizontalFlipTransform`, and `RandomRotationTransform`. Non-geometric transforms leave annotations unchanged. Geometric transforms synchronize images, masks, and boxes; rotation transforms box corners, clips them to the image, and filters invisible boxes together with their labels. `Compose` shares one generator across same-stage transforms in user-specified order and records sampled parameters.

`LegacySceneProvider` parses `<distance>_<elevation>_<azimuth>_<scene>` filenames, lazily loads RGB backgrounds, single-channel masks, and normalized YOLO cxcywh labels, and supports reproducible sampling with or without replacement. Background and mask dimensions must match. Legacy distances remain in source-scene units, so legacy rendering normally uses `normalization_mode="preserve"`; compatibility does not imply numerical FCA equivalence.

`aggregate_losses` evaluates uniquely named weighted minimization terms and exposes their weighted totals and named components. `AttackPipeline` averages losses across EOT samples before one backward pass, then applies gradient transforms, optimizer updates, texture projections, additional projections, and scheduler updates in order. Detector parameters are excluded from the optimizer unless they are explicitly supplied through `trainable_modules`. The default `training_step` remains overridable.

`TorchCheckpointStore` atomically saves the complete state with `torch.save` and loads tensor-only state using `weights_only=True`. Pipeline checkpoints include the full texture state, optimizer, scheduler, global step, next epoch, pipeline/global RNG states, component type snapshots, asset SHA-256 fingerprint, and normalization transform. Resume validates the asset fingerprint and all texture keys and shapes before changing texture parameters. `save_checkpoint` also writes 8-bit PNG and JPG UV previews; neither preview is a lossless resume source. Each `fit` call advances the stored epoch so subsequent calls and resumed runs continue epoch numbering.

Detection boxes use normalized cxcywh coordinates. UV textures use HWC layout and values in `[0, 1]`; rendered RGBA uses NHWC and composited detector images use NCHW.

## Assets

Runtime and test assets belong under `asserts/`. The Jeep fixture is in `asserts/car_jeep/` and contains its OBJ, MTL, 640×515 UV texture, and mask. Two real legacy scenes with backgrounds, masks, and labels are in `asserts/datasets/my_dataset/org/test/`. Tests also generate temporary simple OBJ assets and corrupted legacy fixtures at runtime. Do not move assets back into source directories.

## Build, run, and test commands

Build source and wheel distributions:

```bash
uv build
```

Run all unit tests with an environment that provides the declared dependencies:

```bash
PYTHONPATH=src python -m unittest discover -s tests -v
```

Both commands have been run successfully. The current suite contains 58 tests covering assets, rendering, compositing, scene/image EOT, annotation synchronization, gradients, legacy parsing, a real 640×640 legacy integration, loss aggregation, the default training pipeline, and checkpoints. Tests verify dummy-detector gradients, EOT aggregation, optimizer and scheduler behavior, custom training steps, PNG/JPG previews, and exact continuous-versus-resumed training state. Setuptools warns that no README exists; the build still succeeds. There is no application entry point, lint configuration, or CI workflow.

Only the dummy-detector gradient path has been verified; do not claim that a concrete YOLO integration or FCA numerical equivalence has been verified until those implementations and their runtime checks exist. Set `PYTHONDONTWRITEBYTECODE=1` when bytecode artifacts are unwanted.

## Development conventions

- Keep public docstrings and project documentation in English.
- Preserve the explicit tensor layouts and coordinate formats documented above.
- Add unit tests alongside each implemented component and run the complete suite after changes.
- Keep rendering, compositing, EOT, detector losses, and optimization separate. Do not move EOT or background loading into the renderer.
- Concrete detectors must expose differentiable losses. Post-processed detection boxes alone are not a valid training interface.
- Geometric image transforms must synchronize images, masks, and detection targets.
- Detector parameters must not be added automatically to texture optimizers.
- Add concrete implementations behind the existing interfaces instead of expanding the contracts with implementation-specific fields.

## Deployment and release processes

No deployment, publishing, release automation, or CI process is configured. The local `main` branch tracks `origin/main`.

## Security considerations

No application-specific security or authentication layer exists. Keep credentials and other secrets out of version control. The framework is intended for authorized research and evaluation.

## Keeping this guide current

Update this file when concrete components, dependencies, commands, tests, assets, or architecture boundaries change. Distinguish component-level verification from end-to-end attack verification.
