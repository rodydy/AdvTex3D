# AGENTS.md

## Project overview

AdvTex3D is an early-stage Python framework for differentiable UV texture adversarial optimization. The current implementation establishes stable data contracts and abstract component interfaces; it does not yet provide an OBJ loader, concrete renderer, compositor, detector implementation, default attack step, or FCA preset.

The package uses a `src/` layout and is imported as `adv3d`.

## Technology stack and configuration

- Python 3.10 or newer.
- PyTorch 2.0 or newer is the only runtime dependency currently declared in `pyproject.toml`.
- PyTorch3D is part of the intended rendering stack. `Meshes` is currently imported only for type checking, so no concrete PyTorch3D renderer is implemented yet.
- `pyproject.toml` uses the setuptools build backend.

The core contracts have been checked with Python 3.11.16, PyTorch 2.4.0+cu121, and PyTorch3D 0.7.8 from the adjacent cycle-fca-attack virtual environment. This does not establish that every supported Python or dependency version has been tested.

## Architecture and code organization

`src/adv3d/` contains:

- `assets.py`: mesh metadata, bounds, reversible normalization, UV metadata, and the asset-loader interface.
- `textures.py`: texture parameterization and texture-transform interfaces, plus masked direct/sigmoid/tanh UV parameterization.
- `scene.py`: camera, light, detection target, scene, render, composite, and step-context contracts; `SceneProvider` is also defined here.
- `rendering.py`: render configuration and the backend-neutral renderer interface.
- `compositing.py`: foreground/background compositing and annotation synchronization boundary.
- `eot.py`: generic ordered transforms, scene transforms, image transforms, and `Compose`.
- `objectives.py`: detector adapter, detector objective, loss output, and weighted loss terms.
- `pipeline.py`: optimizer factories, lifecycle hooks, step results, and the overridable attack-pipeline contract.
- `checkpoint.py`: complete checkpoint-state contract and persistence interface.

Detection boxes currently use normalized cxcywh coordinates to match the legacy detector adapter. UV textures use HWC layout and values in `[0, 1]`; rendered RGBA uses NHWC and composited detector images use NCHW.

## Build, run, and test commands

Build source and wheel distributions:

```bash
uv build
```

This command has been run successfully. Setuptools currently warns that no README exists; the build still succeeds.

There is no automated test suite, lint configuration, application entry point, or CI workflow. Do not claim that rendering, detector gradients, checkpoint resume, or FCA equivalence has been verified until those implementations and their runtime checks exist.

For local contract checks without installing the package, use `PYTHONPATH=src` with a Python environment that provides PyTorch. Set `PYTHONDONTWRITEBYTECODE=1` when bytecode artifacts are unwanted.

## Development conventions

- Keep public docstrings and project documentation in English.
- Preserve the explicit tensor layouts and coordinate formats documented above.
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

Update this file when concrete components, dependencies, commands, tests, or architecture boundaries change. Distinguish interface-level verification from end-to-end rendering and attack verification.
