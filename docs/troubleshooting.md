# Troubleshooting

Use the report JSON first. It is usually more precise than visual inspection alone.

## Where to Look

- Output sidecar: `<output_file>.report.json`
- Comparison artifacts: `comparison/` next to output when generation succeeds.
- App logs: configured by `utils/logger.py`.
- Console output: run the executable or `main.py` from PowerShell for full traceback.

## Slow Processing

Large phone photos can be expensive. Current presets have `fast_max_input_side` caps to reduce internal AI input size while preserving final output dimensions.

Check report:

```json
"performance_adapter": {
  "used": true,
  "mode": "fast_internal_resize"
}
```

If processing is still slow:

- Use `Auto Best`, `Photo Enhance`, or `Fast Upscale`.
- Use 2x instead of 4x.
- Use preview crop before full render.
- Avoid full-size A/B tests unless intentionally benchmarking.

## Anime Clean on Real Photos

`Anime Clean` is blocked for real photos. This is intentional.

Reason:

- It is only for anime, cartoon, illustration, and digital art.
- It has no general-photo model fallback.
- It may use a scale adapter for native 4x to requested 2x only when content is compatible.

## Backend Provider Failure

Symptoms:

- DirectML provider unavailable.
- ONNX session creation fails.
- `failed_provider` status.

Actions:

- Try `onnx_cpu` for diagnosis.
- Confirm `onnxruntime-directml` is installed for DirectML.
- Run `python tools/validate_directml_model.py`.
- Check `provider_used` in report.

## Model Missing or Invalid

Symptoms:

- `failed_model_load`
- `missing_models` in report.
- Model file below minimum size.

Actions:

```powershell
python app/scripts/download_models.py --required-only
python app/scripts/download_models.py --force
```

Then rerun:

```powershell
python -m pytest tests/unit/test_model_manifest.py tests/unit/test_model_resolver.py -q
```

## AI Output Not Better Than Resize

Relevant report fields:

- `comparison_to_bicubic.is_better_than_resize`
- `crop_comparison.crop_pass_ratio`
- `detail_gain_score`
- `perceptual_quality_score`
- `anti_plastic_face_guard`
- `final_verdict`

Common verdicts:

- `AI_CLEANER_BUT_NOT_SHARPER` / `AI_PROCESSED_CLEANER_BUT_NOT_SHARPER`: output is cleaner, but bicubic is sharper.
- `AI_ENHANCED_BEAUTIFY_ONLY`: face looks too smooth or beautified (not real detail recovery).
- `AI_NOT_BETTER_THAN_RESIZE` / `AI_PROCESSED_NOT_BETTER_THAN_RESIZE`: AI ran, but did not beat resize baseline.
- `AI_MODEL_FALLBACK_USED`: a model fallback happened and crop comparison is weak.
- `AI_FACE_TOO_PLASTIC`: portrait failed the anti-plastic face guard quality check.

Try:

- Portrait photo: `Portrait Natural` or `Photo Enhance`.
- Product/object: `Strong Detail`, `Product HD`, or `Product Detail`.
- Text/screenshot: `Text Sharp` or `Text Safe`.
- Unknown image: `Auto Best`.

## Export Validation Failure

Report fields:

- `saved_file_validation.output_exists`
- `dimension_check_passed`
- `scale_check_passed`
- `actual_output_width`
- `actual_output_height`
- `expected_output_width`
- `expected_output_height`

If validation fails, the issue is no longer the model alone. Check export format, output path, overwrite mode, and whether a downstream resize changed dimensions.

## Tests Fail Locally

Use safe suite first:

```powershell
python -m pytest tests/unit -q
```

Clear cache:

```powershell
pytest --cache-clear
```

Run only relevant tests:

```powershell
python -m pytest tests/unit/test_exporter.py -q
python -m pytest tests/unit/test_model_resolver.py -q
python -m pytest tests/unit/test_preset_registry.py -q
```
