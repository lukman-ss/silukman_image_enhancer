# Architecture

Image Enchanter is split into application, UI, inference, pipeline, utility, and tooling layers.

## High-Level Flow

The image enhancement request travels through the following decoupled modular stages:

```mermaid
graph TD
    A[Input Image] --> B[Image Analyzer]
    B -->|Classify Image Type| C{Content Routing & Validation}
    B -->|Face/Text Signals| C
    C -->|Manual/Auto Best Preset| D[Model Resolver]
    D -->|Enforce Fallbacks & Adapters| E[Backend Registry & Cache]
    E -->|Initialize ORT/OpenCV DNN Session| F[Processing Pipeline]
    
    subgraph F [Processing Pipeline]
        F1[Alpha Channel Split] --> F2[Fast Internal Resize Cap]
        F2 --> F3[Overlap Tiling / TileManager]
        F3 --> F4[Model Inference Engine]
        F4 --> F5[GPU/CPU Post-Sharpening]
        F5 --> F6[Face-Safe Blend / Dynamic Masks]
        F6 --> F7[Recompose Alpha & Downscaling]
    end

    F --> G[Quality Scorer & Delta Evaluator]
    G --> H[Exporter & Physical File Saver]
    H --> I{Final Verdict Gate}
    I -->|PASSED: Strong/Moderate| J[Write AI Output & Sidecar Report]
    I -->|FAILED: Plastic/Weak/Fallback| K[Safe Resize Output Fallback]
    K --> J
```

## Application Layer: `app/`

- `app/models.py`: enums and dataclasses shared across the app, including `Job`, `Preset`, `PostProcessingConfig`, `QualityReport`, and `TileConfig`.
- `app/analyzer.py`: classifies image type, detects faces/text signals, and recommends mode/preset.
- `app/preset_registry.py`: declares built-in presets, merges external strategy data from `app/config/presets.json`, and applies default speed caps.
- `app/preset_compatibility.py`: blocks wrong preset usage, such as `Anime Clean` on real photos.
- `app/model_resolver.py`: picks model/backend, enforces fallback rules, and builds scale adapter metadata.
- `app/model_manifest.py`: validates model manifest records and required model readiness.
- `app/model_registry.py`: legacy/local model spec helpers and model path resolution.
- `app/quality_scorer.py`: scores output quality and fake enhancement signals.
- `app/queue_manager.py`: runs jobs through `QThreadPool`, handles fallback policy, updates status, and exports reports.
- `app/preview_worker.py`: processes preview regions without blocking the UI.
- `app/debug_artifacts.py`: writes debug comparison assets.

## Pipeline Layer: `pipeline/`

- `pipeline/pipeline.py`: applies inference and post-processing, including tiling, scale adaptation, fast internal resize, face-safe blending, and alpha handling.
- `pipeline/tile_manager.py`: splits large images into overlap tiles and merges them back.
- `pipeline/exporter.py`: saves PNG/JPG/WEBP, validates physical files, writes JSON sidecars, compares AI output to bicubic, and writes comparison sheets.
- `pipeline/face_detector.py`: OpenCV Haar face detection.
- `pipeline/face_enhancer.py`: face-aware masked blending helper.
- `pipeline/enhancement_validator.py`: detects fake enhancement and dimensional failures.

## Inference Layer: `inference/`

- `inference/base.py`: `BackendInterface` contract.
- `inference/onnx_directml.py`: Windows GPU backend using `DmlExecutionProvider`.
- `inference/onnx_cpu.py`: CPU ONNX Runtime backend.
- `inference/onnx_sr.py`: shared ONNX super-resolution input/output utilities.
- `inference/opencv_sr.py`: OpenCV DNN super-resolution backend.
- `inference/pytorch_cuda.py`: PyTorch CUDA backend.
- `inference/registry.py`: backend discovery, model format validation, and backend cache.

## UI Layer: `ui/`

- `ui/main_window.py`: wires queue, settings, preview, reports, and pipeline factories.
- `ui/settings_panel.py`: backend, scale, processing mode, strict AI mode, preset, tiling, and export settings.
- `ui/batch_panel.py`: drag/drop queue table with progress and status.
- `ui/preview_panel.py`: before/after preview, crop selection, split compare, zoom, and pan.
- `ui/enhancement_report_panel.py`: model/report details and verdict display.
- `ui/notification_bar.py`: non-blocking status and warning messages.

## Utilities

- `utils/file_validator.py`: input validation and safe output path resolution.
- `utils/logger.py`: rotating log setup and structured event logging.

## Design Boundaries

- UI does not decide model compatibility directly; it delegates to `model_resolver` and preset compatibility helpers.
- Backends expose a small common interface so the pipeline can run ONNX, OpenCV, or future backends.
- Export is the final authority for saved-file validation and report metadata.
- Quality verdicts are user-facing and intentionally more specific than raw pipeline success.
