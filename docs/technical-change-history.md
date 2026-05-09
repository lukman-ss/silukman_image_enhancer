# Technical Change History

This page consolidates the older root-level implementation reports into one
maintained documentation page. It is historical context, not a replacement for
the current behavior docs.

## Build and Packaging

The PyInstaller build was fixed around model path resolution and bundle layout.
Current packaging guidance lives in [Build and Packaging](build-and-packaging.md).

Key decisions:

- Build from a clean `.venv` instead of a global Python environment.
- Bundle app models inside the single EXE using the `app/models/...` layout from
  `app/config/models_manifest.json`.
- Do not copy `app/models` back into `dist/app/models` after build, because that
  duplicates model files outside the EXE.
- In frozen mode, `app/model_manifest.py` resolves bundled model paths from
  `sys._MEIPASS`.
- Reinstall `onnxruntime-directml` last in the build environment so
  `DmlExecutionProvider` is available.

Current expected one-file build output:

```text
dist/ImageEnchanter.exe
```

## Model Registry and Path Resolution

Several earlier fixes centered on missing or mismatched model files.

The current system uses:

- `app/config/models_manifest.json` as the canonical model manifest.
- `app/model_registry.py` to expose model specs.
- `app/model_resolver.py` to select a compatible model and backend.
- `app/model_manifest.py` to validate required model availability.

Important outcomes:

- Frozen EXE builds must resolve bundled resources from `_MEIPASS`.
- Development runs resolve paths from the project root.
- The resolver checks the manifest before assuming a model exists.
- Required models are validated before enhancement jobs depend on them.

## Backend Compatibility

Earlier failures happened when presets requested a model that did not support
the selected backend. The resolver now makes backend/model compatibility visible
instead of silently falling into resize behavior.

Current policy:

- Prefer a real AI model compatible with the requested backend.
- If a preset model is unavailable but another real compatible model exists,
  record the switch as an AI model switch.
- If only resize fallback is available, mark it as resize fallback.
- Strict AI mode blocks resize fallback for AI enhancement jobs.
- Logs and report JSON include `model_requested`, `model_actual`,
  `model_switch_type`, `ai_model_switched`, and fallback reasons.

See [Models and Inference](models-and-inference.md) and
[Presets and Routing](presets-and-routing.md).

## Logging and Error Diagnosis

Logging was expanded so model and queue failures are easier to diagnose.

Current debugging surfaces:

- Queue worker exception logging.
- Model selection and resolution logs.
- Report JSON sidecars for completed or partially failed jobs.
- Provider failure fields such as `failed_provider`.
- Model fallback fields such as `missing_models` and `model_fallback_reason`.

See [Troubleshooting](troubleshooting.md).

## JSON Serialization

Sidecar report generation was hardened after tests exposed non-JSON-safe test
objects such as mocks. Report/export code should serialize plain JSON-compatible
values only.

Guidance:

- Convert paths to strings before JSON output.
- Convert NumPy scalar and array-derived values to native Python types.
- Keep debug/test doubles out of final report structures.
- Add regression tests when introducing new report fields.

## Quality Verdict Thresholds

Quality verdict logic was tightened so outputs are not labeled as strong
enhancements unless both detail and sharpness justify it.

Historical rules that still matter:

- A good verdict requires meaningful detail and sharpness.
- Weak detail recovery should cap the verdict.
- Excellent verdicts require stronger detail and sharpness thresholds.
- Zero or cosmetic-only enhancement must not masquerade as real improvement.

See [Pipeline, Quality, and Export](pipeline-quality-export.md).

## Presets and Mode Work

Enhancement mode presets added more explicit routing between user intent,
content type, backend capability, and model candidates.

Key outcomes:

- Presets carry candidate model lists and routing strategy metadata.
- Analyzer output can influence selected preset/model paths.
- Portrait-safe presets prefer SwinIR/photo-safe models before general texture
  models.
- Scale adapters are explicitly represented when a native model scale differs
  from requested output scale.

See [Presets and Routing](presets-and-routing.md).

## Testing Evolution

The project split test suites by risk:

- `tests/unit`: safe, default, fast unit tests.
- `tests_risky`: integration, UI, backend, property, manual, and long-running
  tests.
- `tools/pre_release_check.py`: release gate for component/widget checks and
  backend-preset matrix validation.

See [Testing](testing.md).

## User Testing Notes

Older user testing guides focused on confirming that the previously failing
High Quality preset could load a compatible model and produce a real AI output.

Modern smoke test expectations:

- App launches without missing model errors.
- High Quality on portrait photos routes to a portrait-safe real model.
- Report JSON shows a real model in `model_actual`.
- Resize fallback is not used in strict AI jobs.
- Export validation confirms expected dimensions.
