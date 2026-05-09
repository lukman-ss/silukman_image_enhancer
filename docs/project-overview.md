# Project Overview

Image Enchanter is a local-first desktop image enhancement application for
Windows. It enhances photos, product images, text/screenshots, anime or
illustrations, transparent assets, and compressed social/chat images without
cloud processing.

## Product Positioning

The app targets practical local enhancement rather than pure artistic filtering:

- Real image upscale with visible model routing and export validation.
- Presets for photo, portrait, product/object, text/UI, anime, compressed recovery, old photo, and transparent assets.
- CPU usable, with DirectML acceleration on Windows when available.
- Queue-based batch processing with preview, progress, status, report, and saved output validation.
- Honest verdicts that separate real enhancement from resize fallback, cleanup, beautify, and weak AI output.

## Current Main Entry Points

- Desktop UI: `python main.py`
- CLI enhancer: `python enhance.py <input> --output <output>`
- Console script from `pyproject.toml`: `image-enchanter = "main:main"`
- CLI console script from `pyproject.toml`: `image-enhance = "enhance:main"`

## Core Guarantees

- Strict AI mode prevents silent resize fallback for real enhancement jobs.
- Saved files are reopened and validated against expected output dimensions.
- Model routing is reported with requested model, actual model, fallback state, and fallback reason.
- Comparison to bicubic resize is included in JSON reports.
- New reports can include comparison artifacts such as crop sheets and summary grids.

## Out of Scope

- Cloud enhancement.
- Video enhancement.
- Generative image editing.
- Model training.
- Mobile or browser-only app.

## Important Runtime Files

- `app/config/models_manifest.json`: model definitions, paths, scale, backend compatibility, tile sizes, and download URLs.
- `app/config/presets.json`: preset to model routing, fallback policy, scale adapter permission, post-processing, and performance caps.
- `app/config/preset_compatibility.json`: allowed and blocked image types per preset.
- `models/model_registry.json`: legacy/local OpenCV and fallback model registry.
- `image_enchanter.spec`: PyInstaller bundle configuration.
