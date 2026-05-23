# CLI and Tools

This project has both user-facing and developer-facing command line entry points.

## CLI Enhancer

Main file: `enhance.py`.

Basic usage:

```powershell
python enhance.py input.jpg --output output.jpg --scale 2 --preset "Photo Detail" --backend auto
```

Useful options:

- `--scale 2` or `--scale 4`: Target upscale scale factor.
- `--preset <preset_name>`: Select enhancement preset (e.g., `"Balanced HD"`, `"Auto Best"`).
- `--backend auto`, `onnx_directml`, `onnx_cpu`, or `opencv_sr`: Preferred backend engine.
- `--model <model_id>`: Explicitly force a specific model from models manifest (e.g., `swinir_realworld_x2_onnx`).
- `--processing-mode <mode>`: Set processing mode profile. Supported choices:
  - `ai_enhance` (default AI super-resolution and filters)
  - `resize_only` (clean interpolation upscale baseline)
  - `ai_denoise_upscale` (denoise and upscale workflow)
  - `ai_face_restore` (face reconstruction)
  - `ai_photo_restore` (full photo restoration)
  - `preview` (render small test crops)
- `--strict-ai-mode` / `--no-strict-ai-mode`: Enable or disable strict AI mode (failing instead of silently resizing on backend failure).
- `--report path\to\report.json`: Custom output path for sidecar report.
- `--debug`: Write debug comparison sheets and crops.
- `--debug-dir path\to\debug`: Destination folder for debug artifacts.

The CLI uses the same analyzer, preset compatibility, model resolver, pipeline, quality scorer, exporter, and report generation as the UI.

## Model Downloader

Primary script:

```powershell
python app/scripts/download_models.py --required-only
```

Options include:

```powershell
python app/scripts/download_models.py --force
```

Top-level `download_models.py` and `setup_models.py` also exist as setup helpers.

## Preset A/B Test

Script:

```powershell
python app/scripts/test_presets.py samples/IMG-20250403-WA0062.jpg --max-input-side 160
```

Use `--full-size` only for intentional heavy runs.

Developer tool:

```powershell
python tools/preset_ab_test.py <image>
```

## Image Compare Tool

Script:

```powershell
python tools/compare_images.py <before> <after> --output comparison.jpg
```

It creates crop comparison sheets for visual inspection.

## DirectML Validator

Script:

```powershell
python tools/validate_directml_model.py
```

Use this when diagnosing ONNX Runtime DirectML provider availability or model compatibility.

## Bundle Verifier

Script:

```powershell
python verify_bundle.py
```

Use after PyInstaller builds to check bundled model/config availability.
