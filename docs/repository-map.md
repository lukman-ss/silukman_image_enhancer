# Repository Map

This map reflects the current repository structure scanned from disk.

## Top Level

- `main.py`: desktop application entry point.
- `enhance.py`: command line enhancement entry point.
- `download_models.py`: top-level helper for model setup.
- `setup_models.py`: legacy/setup helper for model files.
- `verify_bundle.py`: PyInstaller bundle verification helper.
- `image_enchanter.spec`: PyInstaller single-file build spec.
- `pyi_rth_app.py`: PyInstaller runtime hook.
- `pyproject.toml`: package metadata, dependencies, console scripts, pytest defaults.
- `pytest.ini`: safe default test discovery and markers.
- `requirements.txt`, `requirements-dev.txt`, `requirements-gpu.txt`: install profiles.

## Source Packages

- `app/`: application layer, data models, analyzer, preset registry, model resolution, queue manager, preview worker, quality scoring.
- `pipeline/`: image processing pipeline, tiling, face detection/enhancement, export, enhancement validation.
- `inference/`: backend interface and implementations for ONNX CPU, ONNX DirectML, OpenCV SR, PyTorch CUDA placeholder/backend, and backend registry.
- `ui/`: PySide6 widgets and main window.
- `utils/`: file validation and logging.
- `tools/`: developer utilities for comparison, preset A/B tests, and DirectML validation.

## Config and Model Files

- `app/config/models_manifest.json`: primary model manifest.
- `app/config/presets.json`: external preset routing and post-processing config.
- `app/config/preset_compatibility.json`: content/preset compatibility.
- `app/models/onnx/`: app-local ONNX/OpenCV model files.
- `models/`: legacy model registry and OpenCV model files.

## Tests

- `tests/unit/`: safe default test suite used by `pytest`.
- `tests_risky/unit/`: backend/pipeline tests that may touch heavier components.
- `tests_risky/integration/`: end-to-end and integration coverage.
- `tests_risky/ui/`: Qt/UI tests.
- `tests_risky/property/`: property-based tests.
- `tests_risky/manual/` and `tests_risky/manual_scripts/`: manual diagnostics.

## Generated or Heavy Local Artifacts

These are not primary source documentation targets:

- `build/`, `build_postsharpen/`
- `dist/`, `dist_fresh/`, `dist_postsharpen/`
- `scratch_*`, `tmp_pytest*`, `pytest-cache-files-*`
- large generated preview/output images and `.report.json` smoke outputs.

## Legacy Root Documents

Several root-level `.md` files are historical fix summaries and investigation notes.
They are indexed in [Legacy Documents](legacy-documents.md).
