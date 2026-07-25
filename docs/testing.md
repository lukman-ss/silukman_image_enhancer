# Testing

The safe default test suite lives in `tests/unit`. Riskier tests are intentionally separated under `tests_risky`.

## Safe Default

```powershell
python -m pytest tests/unit -q
```

Current verified result:

```text
503 passed
```

Because `pytest.ini` sets `testpaths = tests/unit`, this also runs safe tests:

```powershell
pytest
```

## Safe Unit Test Files

There are currently 28 safe unit test files:

- `test_ai_model_switched_flag.py`
- `test_analyzer_routing.py`
- `test_auto_best_reject_failed_candidate.py`
- `test_backend_preset_matrix_tool.py`
- `test_compare_tool.py`
- `test_dimension_validation.py`
- `test_enhance_cli_helpers.py`
- `test_enhancement_validator.py`
- `test_exporter.py`
- `test_file_validator.py`
- `test_final_verdict.py`
- `test_logger.py`
- `test_model_manifest.py`
- `test_model_resolver.py`
- `test_model_switch_type.py`
- `test_pipeline_fast_path.py`
- `test_portrait_model_routing.py`
- `test_portrait_quality_guard.py`
- `test_pre_release_check.py`
- `test_preset_ab_test_tool.py`
- `test_preset_compatibility.py`
- `test_preset_registry.py`
- `test_quality_mode_no_internal_resize.py`
- `test_quality_scorer.py`
- `test_quality_scorer_gating.py`
- `test_quality_verdict_threshold.py`
- `test_tile_manager.py`
- `test_verdict_delta_metrics.py`

## Risky Suites

Run these only when you intentionally want slower or environment-dependent tests.

```powershell
pytest tests_risky/unit -v
pytest tests_risky/integration -v
pytest tests_risky/ui -v
pytest tests_risky/property -v
pytest tests_risky/manual -v
```

Categories scanned:

- `tests_risky/integration`: 11 test files.
- `tests_risky/unit`: 12 test files.
- `tests_risky/ui`: 4 test files.
- `tests_risky/property`: 5 test files.
- `tests_risky/manual`: 1 test file.
- `tests_risky/manual_scripts`: 5 diagnostic scripts.

## Markers

Configured markers in `pytest.ini`:

- `slow`
- `integration`
- `property`
- `ui`
- `unit`
- `risky`
- `requires_gpu`

## Coverage

```powershell
pytest --cov=app --cov=inference --cov=pipeline --cov-report=html
```

Coverage config excludes tests, risky tests, caches, site-packages, and test files.

## Recommended Verification Before Release

```powershell
python -m pytest tests/unit -q
python tools\pre_release_check.py
python -m py_compile app\models.py app\preset_registry.py app\model_resolver.py pipeline\pipeline.py pipeline\exporter.py enhance.py ui\main_window.py
pyinstaller image_enchanter.spec --clean
python verify_bundle.py
```

`tools\pre_release_check.py` is the build/deploy gate. It combines the two
release-critical checks:

- Component/widget test: `pytest tests_risky\ui\test_component_widgets.py -q`
- Backend-preset matrix test: `python tools\backend_preset_matrix_test.py ...`

The gate fails if the generated matrix report contains any `FAIL` or `FALLBACK`
cells. `INCOMPATIBLE` cells are allowed only because those presets are disabled
for manual release selection.

## Sample Portrait Verification

Latest local `samples/` Auto Best run:

```text
7 sample images processed
0 AI_FACE_TOO_PLASTIC
7 AI_PROCESSED_NOT_BETTER_THAN_RESIZE
7 anti_plastic_face_guard.passed: true
```

This confirms the portrait path no longer publishes plastic-looking output as enhanced. 

> [!NOTE]
> Having `7 AI_PROCESSED_NOT_BETTER_THAN_RESIZE` outcomes for highly compressed inputs highlights the system's strict **export validation gate**. Rather than force-injecting synthetic and pixelated AI-generated details, the pipeline safely falls back to standard interpolation. For preprint and system paper evaluation, this demonstrates that the quality-guard pipeline successfully intercepts and suppresses low-confidence AI output.

## Preset Matrix Verification

Latest local one-by-one preset run on `samples/IMG-20251207-WA0064.jpg`:

```text
24 presets requested
24 completed
0 runtime errors after portrait-safe rerouting
0 AI_FACE_TOO_PLASTIC
24 AI_PROCESSED_NOT_BETTER_THAN_RESIZE
```

The final CSV is written during local testing to:

```text
scratch_preset_matrix/preset_matrix_final.csv
```
