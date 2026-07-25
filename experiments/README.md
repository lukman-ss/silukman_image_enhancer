# Experiment Artifacts and Benchmark Suite

This directory contains the dataset manifests, benchmark scripts, quality reports, and visual comparison assets used to evaluate the Silukman Image Enhancer pipeline.

## Directory Structure

- `dataset_manifest.csv`: The metadata record of all benchmark input images, content types, resolutions, and sources.
- `image_benchmark_summary.csv`: Image-level benchmark summary table.
- `preset_backend_summary.csv`: Preset-backend configuration matrix validation summary table.
- `benchmark_summary.csv`: The compiled results table mapping presets, backends, execution providers, and measured quality deltas.
- `scripts/generate_baseline.py`: Python script to generate standard bicubic x2 resizes.
- `scripts/run_benchmark.py`: The evaluation runner script that scans input samples and compiles the benchmark summary.
- `reports/`: The JSON sidecar validation reports generated during test runs.
- `metrics/`: The raw numerical data outputs of quality scorers.

---

## Reproducing the Experiments

To fully replicate the experiments, baseline generation, and summary compilation on a local Windows host:

### 1. Generating Baseline Outputs
Generate deterministic bicubic x2 resize baseline images:

```powershell
python experiments/scripts/generate_baseline.py
```
This scans `samples/input/` and saves PNG baseline images to `samples/output_baseline/` matching the naming convention `{sample_id}_baseline_bicubic_x2.png`.

### 2. Running AI Enhancement
To execute the pipeline and write AI enhanced images to `samples/output_ai/`:

```powershell
python enhance.py samples/input/silukman_test_001_portrait_input.jpg --output samples/output_ai/silukman_test_001_portrait_ai_enhanced.png --scale 2 --preset "Portrait Natural"
```
Or execute the automated benchmark runner:

```powershell
python experiments/scripts/run_benchmark.py
```

### 3. Generating Comparison Grids & Crops
The benchmark runner `experiments/scripts/run_benchmark.py` will automatically assemble:
- Side-by-side comparison grids in `samples/comparison_grids/{sample_id}_comparison_grid.png` with column order `INPUT | BASELINE | AI OUTPUT | REFERENCE (if available)`.
- Center-focused crop comparison sheets in `samples/crop_comparisons/{sample_id}_crop_comparison.png` matching the semantic category's optimal focus coordinates.

### 4. Regenerating the Benchmark Summary
To rebuild `experiments/benchmark_summary.csv` and `experiments/image_benchmark_summary.csv` from current reports:

```powershell
python experiments/scripts/run_benchmark.py
```

---

## Verdict Definitions

The evaluation pipeline produces one of the following final verdicts:

- `AI_BETTER_THAN_BASELINE`: The AI output successfully ran and mathematically/visually outperformed the standard bicubic interpolation baseline.
- `BASELINE_BETTER_OR_EQUAL`: The standard baseline interpolation is mathematically equal or superior to the AI output, indicating no visual improvement.
- `FALLBACK_USED`: The AI model failed or triggered quality guard limits, and the exporter successfully executed the safe resize fallback to overwrite output.
- `AI_FAILED`: The pipeline crashed or threw a model load/execution exception.
- `NOT_EVALUATED`: The evaluation run was skipped or was not completed.

---

## Scientific Limitations Notice

> [!IMPORTANT]
> The benchmark dataset and preset evaluations contained within this repository are diagnostic tools designed to test system boundaries and pipeline stability. 
> 
> **This dataset alone does not prove universal image enhancement superiority.**
> 
> AI super-resolution and detail recovery are highly input-dependent. On low-quality, heavily compressed social media inputs, standard bicubic resizes or fallback modes frequently outperform AI model runs. Review the `Discussion` and `Limitations` sections of the preprint draft under [paper/preprint.md](file:///d:/BELAJAR/image_enhancer/silukman_image_enhancer/paper/preprint.md) for full context.
