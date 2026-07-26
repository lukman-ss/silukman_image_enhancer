# Changelog

All notable changes to the Silukman Image Enhancer project will be documented in this file.

## [1.1.2] - 2026-07-26

### Fixed
- **Testing**: Fixed LPIPS test gracefully skipping issues.
- **Testing**: Fixed jsonschema `quality_gate_verdict` to `production_gate_verdict` variable mismatch.
- **Testing**: Fixed absolute path evaluation for Linux on CI/CD pipelines.

## [1.1.1] - 2026-07-25

### Added
- **Research Audit**: Audited `paper/preprint.md` against actual benchmark data in `experiments/benchmark_summary.csv`; removed all unsubstantiated claims.
- **Verified Bibliography**: Created `paper/references.bib` with 13 entries (DOIs verified against primary sources). Replaced all placeholder references in preprint with `[@key]` Pandoc citation format.
- **Metadata Single Source**: Created `paper/metadata.yaml` as single source of truth for author, version, DOI, keywords, and abstract. Synchronized to `CITATION.cff`, `README.md`, `ARTIFACT.md`, `paper/zenodo_metadata.json`, and `CHANGELOG.md`.
- **Zenodo Archive**: Software artifact archived at Zenodo (DOI: 10.5281/zenodo.21543303).
- **Validation Scripts**: Added `paper/validate_references.py` (citation consistency) and `paper/validate_metadata.py` (cross-file metadata consistency).
- **New Preprint Sections**: Added Research Questions, Threats to Validity, Ethical and Licensing Considerations, Artifact Availability, Data Availability, Reproducibility, Failure Cases, and Negative Results.
- **Performance Benchmark**: Added `research/benchmark_performance.py` for instrumented pipeline profiling.
- **Statistical Analysis**: Added `research/analysis/statistics.py` for paired t-test, Wilcoxon, Cohen's d, and FDR correction.
- **Comparison Grid Generator**: Added `research/scripts/generate_comparison_grid.py` for PNG grid/contact sheet output.
- **Paper Assets Generator**: Added `research/scripts/generate_paper_assets.py` for table and figure generation from JSON reports.

### Changed
- **CITATION.cff**: Updated version to v1.1.1, release date to 2026-07-25, added Zenodo DOI, added `preferred-citation` block.
- **README.md**: Added DOI badge, version badge, citation notice, and metadata header.
- **ARTIFACT.md**: Added full author metadata table, Zenodo DOI, null preprint DOI placeholder, and citation block.

---

## [1.0.0] - 2026-05-23

### Added
- **Academic Preprint Draft**: Created preprint paper draft in `paper/preprint.md` covering system methodology, experiment setup, and results.
- **Experiment Folder Structure**: Created `paper/`, `experiments/`, `experiments/reports/`, `experiments/metrics/`, `experiments/scripts/`, and sample output placeholders to organize experimental artifacts.
- **Dataset Manifest & Summary**: Added `experiments/dataset_manifest.csv` and `experiments/benchmark_summary.csv` for transparent reporting.
- **Benchmark Script**: Created `experiments/scripts/run_benchmark.py` to compile report metrics into a benchmark sheet.
- **Artifact Declaration & Citation**: Added `ARTIFACT.md` and `CITATION.cff` for open science submission readiness.
- **Reproducibility Instructions**: Added `docs/reproducibility.md` to guide reviewers through replication commands.

### Changed
- **Conservative Scientific Claim**: Adjusted root README and docs to align with the safety-aware quality gate capability.
- **Gated Validation Explanation**: Clarified in `docs/testing.md` and `docs/presets-and-routing.md` that low-quality portrait outputs resolving to `AI_PROCESSED_NOT_BETTER_THAN_RESIZE` represent correct and intended validation gate behavior, preventing bad AI details from saving to disk.
- **PyInstaller Path Resolution**: Fixed runtime hook configuration to resolve model manifest resources via `sys._MEIPASS` when compiled into a single EXE.
- **Speed Caps and Quality Mode Gating**: Added validation gates to raise `RuntimeError` if a high-fidelity Quality Preset is configured with active performance adaptors or downscaling, guaranteeing execution exclusively via full-resolution tiled inference.

### Fixed
- **UI Verdict Synchronization**: Corrected the warning banner matching strings in `ui/enhancement_report_panel.py` to match the exporter output (`AI_PROCESSED_...` instead of legacy `AI_...`), ensuring that warning layouts display correctly in the user interface.
- **UI Grid Layout Word Wrap**: Activated `setWordWrap(True)` on the report panel's fallback reason label to prevent grid layout breakage when displaying long strings.
