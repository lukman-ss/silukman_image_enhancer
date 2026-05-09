# Pipeline, Quality, and Export

The processing pipeline runs inference, applies post-processing, validates dimensions, scores output quality, saves the file, and writes a sidecar report.

## Pipeline Execution

Primary code: `pipeline/pipeline.py`.

Main behaviors:

- Splits and restores alpha channels for transparent assets.
- Uses tile processing for large inputs.
- Uses DirectML tiled path for ONNX DirectML jobs.
- Applies model scale adapter when configured by the backend.
- Applies fast internal resize when `preset.fast_max_input_side` is set and the input is larger.
- Applies mode-specific post-processing after inference.
- Applies face-safe blending when preset post-processing enables face protection.

## Fast Internal Resize

Large images can be internally resized before inference, then returned to the requested final size. This reduces tile count while keeping export dimensions valid.

Report field:

```json
{
  "performance_adapter": {
    "used": true,
    "mode": "fast_internal_resize",
    "max_input_side": 1600,
    "original_input_size": {"width": 3024, "height": 4032},
    "internal_input_size": {"width": 1200, "height": 1600},
    "final_output_size": {"width": 6048, "height": 8064}
  }
}
```

## Face-Safe Post-Processing

Face-safe processing is implemented in `pipeline/pipeline.py` with support from `pipeline/face_detector.py`.

The current approach:

- Detect face regions.
- Estimate skin masks.
- Protect skin from aggressive sharpening.
- Preserve or restore local detail around eyes/lips/features.
- Apply more detail to hair and non-skin regions.
- Blend softly to avoid harsh borders.
- For portrait-safe presets, blend the AI result back toward a high-quality resize baseline to reduce synthetic detail when zoomed.
- Current portrait preservation uses a lightly sharpened Lanczos baseline with a conservative blend of about 98% baseline and 2% AI texture.

The exporter also computes an anti-plastic guard:

- `skin_texture_loss_score`
- `eye_sharpness_score`
- `face_flatness_score`
- `skin_smoothing_score`
- `face_naturalness_score`
- `reasons`
- `passed`

Portrait output is rejected as unsafe when any of these guard checks fail:

- `skin_texture_loss_score > 5.5`
- `face_flatness_score > 5.0`
- `skin_smoothing_score > 5.0`
- `eye_sharpness_score < 5.0`
- `face_naturalness_score < 7.5`

The guard is calibrated so a conservative output that is visually close to bicubic resize is not called plastic solely because crop sharpness is weaker than bicubic. Those cases should resolve to `AI_PROCESSED_NOT_BETTER_THAN_RESIZE` or `AI_PROCESSED_CLEANER_BUT_NOT_SHARPER`, not `AI_FACE_TOO_PLASTIC`.

## Quality Scoring

`app/quality_scorer.py` scores the general quality report. `pipeline/exporter.py` performs saved-output comparison against bicubic resize.

Report sections include:

- `quality_score`
- `comparison_to_bicubic`
- `crop_comparison`
- `anti_plastic_face_guard`
- `dimension_validation`
- `saved_file_validation`
- `export_quality`

## Crop Comparison

The exporter compares AI output against bicubic resize on named crops:

- `face`
- `eye`
- `hair`
- `clothing`
- `object`
- `background`
- `text_logo`
- `edge`

Scores include:

- `detail_gain_score`
- `edge_score`
- `texture_score`
- `noise_reduction_score`
- `artifact_reduction_score`
- `perceptual_quality_score`
- `face_naturalness_score`
- `crop_final_score`

## Final Verdicts

Current user-facing verdicts include:

- `AI_ENHANCED_STRONG`
- `AI_ENHANCED_MODERATE`
- `AI_ENHANCED_BEAUTIFY_ONLY`
- `AI_PROCESSED_CLEANER_BUT_NOT_SHARPER`
- `AI_PROCESSED_NOT_BETTER_THAN_RESIZE`
- `AI_FAILED_EXPORT_VALIDATION`
- `AI_MODEL_FALLBACK_USED`
- `AI_FACE_TOO_PLASTIC`
- `RESIZE_FALLBACK`

Strong or moderate verdicts are publishable as enhanced. Cleanup, beautify-only, plastic portrait output, resize fallback, model fallback weakness, and export validation failures are not publishable as true enhancement.

`AI_FACE_TOO_PLASTIC` means inference and export succeeded, but the portrait face failed the anti-plastic quality guard and should not be presented as a successful enhancement.

## Required Report Fields

Portrait-aware reports include:

- `detected_image_type`
- `resolved_preset`
- `resolved_model`
- `portrait_safe_mode`
- `face_safe_pipeline_used`
- `anti_plastic_face_guard`
- `rejected_candidates`
- `manual_zoom_warning`
- `auto_best`

## Export

Primary code: `pipeline/exporter.py`.

Supported output formats:

- PNG
- JPG
- WEBP

JPG export uses high quality and disables chroma subsampling. Every export can write a `.report.json` sidecar.

## Comparison Artifacts

When possible, exporter writes:

```text
comparison/
  input_original.jpg
  bicubic_2x.jpg
  ai_result.jpg
  crop_face_comparison.jpg
  crop_eye_comparison.jpg
  crop_hair_comparison.jpg
  crop_clothing_comparison.jpg
  crop_background_comparison.jpg
  summary_grid.jpg
  report.json
```

The report field `comparison_artifacts` lists the generated paths.
