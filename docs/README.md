# Documentation Index

This directory is the canonical documentation entry point for Image Enchanter.
It was written after scanning the current source tree, configs, tests, tools,
legacy root documents, and build files in this repository.

## Start Here

- [Project Overview](project-overview.md): product scope, supported workflows, and current boundaries.
- [Repository Map](repository-map.md): file and folder inventory by responsibility.
- [Architecture](architecture.md): how app, UI, inference, pipeline, and exporter fit together.

## Runtime Behavior

- [Presets and Routing](presets-and-routing.md): every preset, model routing, compatibility rules, scale adapters, and speed caps.
- [Models and Inference](models-and-inference.md): model manifest, backend contracts, DirectML, CPU, OpenCV SR, and fallback policy.
- [Pipeline, Quality, and Export](pipeline-quality-export.md): tile processing, face-safe post-processing, crop scoring, final verdicts, and comparison artifacts.
- [UI and Workflows](ui-and-workflows.md): desktop panels, queue flow, preview flow, report panel, and user-facing statuses.

## Operations

- [CLI and Tools](cli-and-tools.md): details on standalone runner commands and diagnostic utilities.
- [Testing](testing.md): safe unit suite, risky suites, markers, and verification commands.
- [Build and Packaging](build-and-packaging.md): PyInstaller spec, runtime hook, bundle verification, and release artifacts.
- [Release Backend-Preset Matrix](RELEASE_BACKEND_PRESET_MATRIX.md): validation matrix for backend and preset release combinations.
- [Troubleshooting](troubleshooting.md): common failures, model problems, backend mismatch, slow processing, and report diagnosis.
- [Preprint Draft](preprint-draft.md): academic paper draft, experiment setup, dataset, benchmark scores, and limitations.
- [Technical Change History](technical-change-history.md): consolidated history from older implementation reports.
- [Legacy Documents](legacy-documents.md): index of older consolidated fix reports.

## Current Verification Snapshot

Safe unit suite:

```powershell
python -m pytest tests/unit -q
```

Latest local result after portrait preset matrix routing changes:

```text
503 passed
```

## Documentation Rules

- Put durable documentation in `docs/`, grouped by category.
- Consolidate task-specific investigation reports into current docs or [Technical Change History](technical-change-history.md).
- When routing, preset, report, or backend behavior changes, update:
  - `docs/presets-and-routing.md`
  - `docs/models-and-inference.md`
  - `docs/pipeline-quality-export.md`
  - `docs/README.md` only if the entry points change.
