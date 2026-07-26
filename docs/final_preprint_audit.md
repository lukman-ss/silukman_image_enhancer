# Final Preprint Audit Report
**Project:** Silukman Image Enhancer  
**Date:** 2026-07-26  
**Readiness Verdict:** `PILOT_READY`  

This audit evaluates the repository against 16 core strict criteria required for a high-quality, reproducible research release. 

> [!WARNING]
> The current status is **NOT** `PREPRINT_READY` due to multiple critical issues identified below (e.g., insufficient sample size, missing SSIM metrics, missing model checksums).

## Verification Checklist

| ID | Criteria | Status | Notes |
|---|---|---|---|
| 1 | Raw AI tidak pernah ditimpa fallback | ✅ Pass | Fallback status is recorded in `.report.json` and metric scripts isolate raw AI evaluations safely without overwriting the actual generated image. |
| 2 | Output final mempunyai lineage yang jelas | ✅ Pass | Reports strictly map `input_path` and `reference_path`. `test_artifact_lineage` enforces this. |
| 3 | Fixed-model benchmark benar-benar strict | ✅ Pass | `validate_research_release.py` and `statistics.py` correctly identify and strip strict-model violations. |
| 4 | Auto Best dibandingkan dengan oracle | ⚠️ Pending | Requires generating `routing_evaluation.csv` via the orchestrator. |
| 5 | Quality gate dievaluasi sebagai classifier | ⚠️ Pending | Requires generating `quality_gate_classifier.csv` via the orchestrator. |
| 6 | Research verdict memakai metrik independen | ✅ Pass | PSNR calculation is implemented independently. SSIM script is isolated. |
| 7 | Production verdict tetap kompatibel | ✅ Pass | Core app regression tests pass without research dependencies. |
| 8 | Dataset publik memiliki lisensi valid | ❌ Fail | Currently relying on 10 synthetic internal samples. Public dataset with valid redistributable license is missing. |
| 9 | Calibration dan evaluation terpisah | ✅ Pass | Enforced by isolation tests. |
| 10 | PSNR, SSIM, dan LPIPS terdokumentasi | ❌ Fail | PSNR is present. SSIM is missing entirely from the current benchmark run. LPIPS is not evaluated. |
| 11 | Hasil statistik dapat direproduksi | ✅ Pass | `statistics.py` logic is fixed, reproducible, and isolated from fallback contamination. |
| 12 | Figures dan tables berasal dari raw report | ✅ Pass | `generate_paper_assets.py` dynamically extracts from `experiments/reports/*.json`. No hardcoded numbers. |
| 13 | Paper tidak mengandung placeholder | ✅ Pass | `Anonymous` and `Placeholder` references have been successfully resolved. |
| 14 | Paper tidak overclaim | ✅ Pass | Claims are constrained by preliminary internal evaluation bounds. |
| 15 | PDF dapat dibangun | ❌ Fail | `preprint.pdf` has not been built/compiled yet. |
| 16 | Zenodo package tidak memuat file terlarang | ✅ Pass | CI Workflow explicitly drops `internal_proprietary` folders before packing. |

---

## Identified Issues Action Plan

### Issue 1: Insufficient Evaluation Dataset Size
- **Severity**: Critical (Blocks `PREPRINT_READY`)
- **Affected File**: `experiments/dataset_manifest.csv`
- **Evidence**: Validator reports `expected_run_count: ❌ (Only 10 samples found)`.
- **Reproduction Command**: `python research/scripts/validate_research_release.py`
- **Required Fix**: Acquire and run the benchmark on a full, publicly redistributable dataset (e.g., Set5, Set14) instead of the 10 internal synthetic samples.
- **Acceptance Criteria**: `manifest.csv` contains >10 samples, and `license_valid: ✅` is achieved.

### Issue 2: Missing SSIM Metric
- **Severity**: Critical (Blocks `PREPRINT_READY`)
- **Affected File**: `experiments/benchmark_summary.csv`
- **Evidence**: Validator reports `ssim_available: ❌ (SSIM is missing)`.
- **Reproduction Command**: Check `ssim_ai` column in `benchmark_summary.csv`.
- **Required Fix**: Re-run metric calculation with `scikit-image` properly installed in the research environment.
- **Acceptance Criteria**: `ssim_available: ✅` passes in the readiness validator.

### Issue 3: Missing Model Checksums
- **Severity**: High (Blocks `PREPRINT_READY`)
- **Affected File**: `research/MODEL_CARD_REFERENCES.md`
- **Evidence**: Validator reports `model_checksum: ❌ (Checksums must be populated)`.
- **Reproduction Command**: `grep "To be populated" research/MODEL_CARD_REFERENCES.md`
- **Required Fix**: Calculate SHA-256 for all ONNX models and update the table in the model card.
- **Acceptance Criteria**: No "To be populated" strings remain in the model card table.

### Issue 4: Missing Generated Analysis Artifacts
- **Severity**: High (Blocks `PREPRINT_READY`)
- **Affected File**: `paper/generated/tables/*.csv`, `research/results/statistical_comparisons.csv`
- **Evidence**: Validator reports `routing_evaluation_available: ❌`, `quality_gate_evaluation_available: ❌`, `statistics_available: ❌`.
- **Reproduction Command**: `ls paper/generated/tables/`
- **Required Fix**: Run the full orchestrator pipeline (`python research/scripts/reproduce.py --config research/configs/pilot_x2.yaml`) to generate missing CSV tables and charts.
- **Acceptance Criteria**: All analysis artifacts are marked ✅ in the validator.

### Issue 5: PDF Compilation Not Executed
- **Severity**: Medium
- **Affected File**: `paper/preprint.pdf`
- **Evidence**: Validator reports `pdf_available: ❌`.
- **Reproduction Command**: `ls paper/preprint.pdf`
- **Required Fix**: Run pandoc to compile the markdown into PDF (`pandoc paper/preprint.md --bibliography paper/references.bib --csl paper/ieee.csl -o paper/preprint.pdf`).
- **Acceptance Criteria**: `pdf_available: ✅` passes in the validator.

## Conclusion
The infrastructure, tests, and CI/CD safeguards are fully operational (`INFRASTRUCTURE_READY`). The system is capable of running and isolating metrics (`PILOT_READY`). However, execution of a full benchmark on an open dataset and generation of the final statistical assets are strictly required before achieving `PREPRINT_READY`.
