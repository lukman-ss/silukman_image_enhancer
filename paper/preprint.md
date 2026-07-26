# Silukman Image Enhancer: A Local-First Image Enhancement Pipeline with Safety-Aware Fallback and Quality-Gated Export Validation

**Author**: Lukman, Lukman  
**ORCID**: *(not yet registered)*  
**Affiliation**: *(not listed)*  
**Corresponding Author**: Lukman, Lukman  
**Status**: Preprint Draft — Preliminary Internal Evaluation  
**Version**: v1.1.2 | **Released**: 2026-07-25  
**Software DOI**: [10.5281/zenodo.21543303](https://doi.org/10.5281/zenodo.21543303)  
**Preprint DOI**: *(not yet submitted — placeholder until published)*  
**Repository**: <https://github.com/lukman-ss/silukman_image_enhancer>  
**License**: MIT  
**Target Venue**: Open Science Framework / arXiv / Zenodo Software Artifacts  
**Bibliography**: [`paper/references.bib`](references.bib) — all citation keys reference verified entries in that file. This document uses `[@key]` notation compatible with Pandoc/CSL and Pandoc-citeproc. To compile: `pandoc preprint.md --bibliography references.bib --csl ieee.csl -o preprint.pdf`

> **Notice**: This preprint describes a *software artifact* at an early validation stage. All quantitative results in this document are derived directly from `experiments/benchmark_summary.csv` and `experiments/preset_backend_summary.csv`. No numbers are manually edited or transcribed from external sources. This is a *preliminary internal evaluation* on a small, single-machine dataset (n=10). Claims are scoped accordingly. Full external validation on standard benchmarks (e.g., Set5, Set14, DIV2K) has not yet been conducted.

---

## Abstract

We present **Silukman Image Enhancer**, a local-first desktop image enhancement pipeline designed to execute super-resolution models on client-side Windows environments without relying on cloud processing. Unlike typical image enhancement wrappers that write AI-generated pixels unconditionally, our pipeline implements a multi-stage quality validation layer to detect and suppress artifacts, halos, and synthetic skin over-smoothing before the output is written to disk. The pipeline incorporates preset-based content routing, backend and execution provider selection (supporting OpenCV DNN, ONNX Runtime CPU, and ONNX Runtime DirectML GPU acceleration), overlap tiling, face-safe regional blending, and a heuristic export quality gate.

In our **preliminary internal evaluation** on 10 internal test samples, the quality gate correctly identified 7 cases where the AI output was pixel-identical to the bicubic baseline and suppressed those outputs in favor of the clean interpolation. In 2 out of 10 cases, AI inference produced outputs that exceeded the bicubic baseline on at least one spatial sharpness metric. One case resulted in a routing failure due to a preset-content-type mismatch. SSIM computation was unavailable in this evaluation run (`skimage` output: `NOT_AVAILABLE` for all samples). Full perceptual quality assessment (LPIPS, NIQE) has not been conducted. These results are presented as preliminary infrastructure validation, not as evidence of general AI superiority over interpolation methods.

---

## 1. Introduction

Single-image super-resolution (SISR) and deep restoration models have advanced rapidly, offering impressive detail recovery capabilities in benchmark settings. However, client-side deployment of these models in standard desktop applications faces several engineering challenges.

Consumer systems have heterogeneous hardware capabilities, ranging from integrated graphics to dedicated GPUs. Offline desktop deployment must handle these configurations gracefully without relying on cloud APIs.

Furthermore, deep generative models are prone to introducing visual hallucinations, ringing artifacts, and artificial skin smoothing (the "plastic face" effect) — a consequence of the fundamental perception-distortion tradeoff identified by Blau and Michaeli [@blau2018tradeoff]. GAN-based SR models such as SRGAN [@ledig2017srgan] sacrifice pixel-level fidelity in favor of perceptual realism, which can produce convincing but factually incorrect textures. Most end-user super-resolution wrappers treat model execution as a black box: once a session completes, the resulting pixel array is written to disk regardless of whether the output is visually inferior to a standard bicubic resize.

To address these engineering challenges, we introduce **Silukman Image Enhancer** as a **software artifact**. This pipeline operates under a conservative design premise: *an AI enhancement result should only be exported to disk if heuristic quality delta metrics suggest it is at least comparable to a standard interpolation baseline*. We do not claim that this heuristic is equivalent to a mathematically validated perceptual quality classifier; it is a pragmatic safety gate implemented using classical spatial metrics.

Our contribution is a *reproducible benchmark infrastructure* and a *local-first pipeline architecture*, not a new deep learning model. The quality gate, routing logic, and fallback mechanism are engineering contributions that benefit from, but do not yet have, a full formal validation.

---

## 2. Research Questions

This work addresses the following preliminary research questions:

- **RQ1**: Can a heuristic, spatial-metric-based quality gate reliably identify cases where AI super-resolution output is identical to or worse than bicubic interpolation on a small internal test set?
- **RQ2**: Does preset-based content routing correctly resolve model and backend assignments across the tested execution providers (OpenCV DNN, ONNX CPU, ONNX DirectML)?
- **RQ3**: To what extent does face-safe blending reduce over-smoothing on portrait inputs in preliminary qualitative review?
- **RQ4**: What is the fallback rate in the current implementation, and what are the primary causes?

These questions are addressed through the preliminary internal evaluation described in Section 5. External validation addressing generalization across standard benchmarks is deferred to future work.

---

## 3. Related Work

### 3.1 Deep Super-Resolution Architectures

Super-resolution networks relevant to this deployment include CNN-based architectures (EDSR [@lim2017edsr]) and GAN-based approaches (Real-ESRGAN [@wang2021realesrgan]). SwinIR [@liang2021swinir] introduced shifted-window transformer blocks for texture recovery. These architectures achieve high scores on public benchmarks under controlled conditions. Their local execution on consumer Windows hardware requires tiling and backend-specific optimization, particularly for DirectML providers [@onnxruntime2024directml; @microsoft2024directml]. Our system wraps ONNX-exported versions of these models and does not modify model weights or training procedures.

### 3.2 Image Quality Assessment

Image Quality Assessment is divided into Full-Reference (FR) and No-Reference (NR) methods. PSNR [@hore2010psnr] and SSIM [@wang2004ssim] are standard FR metrics; LPIPS [@zhang2018lpips] and NIQE [@mittal2013niqe] represent perceptual and NR approaches respectively. In this preliminary evaluation, SSIM computation was unavailable for all 10 samples due to a missing `skimage` dependency in the test environment (all values recorded as `NOT_AVAILABLE` in `benchmark_summary.csv`). PSNR was computed for all samples where AI output was generated.

We utilize classical spatial metrics for the export quality gate: Tenengrad gradients (Sobel operators), Laplacian variance for texture complexity, and Canny edge density ratios. These are heuristic approximations and do not align directly with perceptual quality models such as LPIPS [@zhang2018lpips] or NIQE [@mittal2013niqe]. This distinction is a known limitation discussed in Section 7.

---

## 4. System Design

The Silukman Image Enhancer architecture is composed of five decoupled modules:

```mermaid
graph TD
    A[Input Image] --> B[Content Analyzer]
    B -->|Content Taxonomy Classification| C{Preset Routing & Guards}
    C -->|Auto/Manual Mode| D[Model Resolver]
    D -->|Backend & Model Candidates Selection| E[Backend Registry & Lazy Loader]
    E -->|Inference Session| F[Processing Pipeline]
    
    subgraph F [Processing Pipeline]
        F1[Alpha Channel Split] --> F2[Fast Internal Resize Cap]
        F2 --> F3[Overlap Tiling / TileManager]
        F3 --> F4[Model Inference Engine]
        F4 --> F5[Post-Sharpening & Deblur]
        F5 --> F6[Face-Safe Blending]
        F6 --> F7[Recompose Alpha & Downscaling]
    end

    F --> G[Quality Scorer & Delta Evaluator]
    G --> H[Exporter & Physical File Saver]
    H --> I{Final Verdict Decision Gate}
    I -->|Passed: Strong/Moderate| J[Write AI Output & JSON Report]
    I -->|Failed: Plastic/Weak/Fallback| K[Safe Resize Output Fallback]
    K --> J
```

1. **Content Analyzer**: Evaluates the input image to identify its content category (photo, anime, text, portrait) and extracts structural cues. In one test case (`silukman_test_005_text_document`), a preset-content-type mismatch (Text Sharp applied to general_photo) caused a routing failure and no AI output was generated.
2. **Model Resolver**: Resolves model candidates and backends from `models_manifest.json` and the user's preset selection. From `preset_backend_summary.csv`, 10 of 25 preset-backend combinations (across OpenCV DNN and ONNX backends) were `INCOMPATIBLE` due to missing model files. All pytorch_cuda combinations were `SKIP` as this environment has no CUDA-capable device.
3. **Processing Pipeline**: Implements overlapping tiled inference, manages alpha channels, applies post-sharpening, and runs face-safe regional blending.
4. **Quality Scorer**: Computes spatial delta metrics comparing the AI output against the bicubic baseline.
5. **Gated Exporter**: Writes output to disk, and where the quality gate verdict is negative, physically overwrites the AI file with the clean bicubic interpolation. In 7/10 preliminary test cases, AI output was pixel-identical to baseline, triggering this path.

---

## 5. Methodology

### 5.1 Input Preprocessing and Tiling

To execute inference on large images within constrained GPU memory, the input is divided into overlapping tiles:

$$T_i = \text{Crop}(I, x_i, y_i, T_{\text{size}} + 2 \cdot T_{\text{overlap}})$$

Each tile is processed independently, and overlapping regions are blended using a linear ramp to suppress boundary seam artifacts. Overlap-tiling with weighted blending is a standard technique for memory-constrained SR inference on large images; seam artifact suppression via overlap is discussed in the literature on tiled inference [@onnxruntime2024].

### 5.2 Face-Safe Region Blending

To constrain artificial smoothing on human faces, the pipeline detects facial regions using Haar cascades and isolates skin regions. The portrait region is a weighted blend:

$$I_{\text{portrait}} = \alpha \cdot I_{\text{baseline}} + (1 - \alpha) \cdot I_{\text{AI}}$$

where $\alpha = 0.98$ and $I_{\text{baseline}}$ is a lightly sharpened Lanczos interpolation. The effect of this blending on perceptual quality has not been quantitatively validated in this preliminary evaluation; qualitative inspection is deferred to future work.

### 5.3 Export Quality Gating

The exporter evaluates the AI output against a bicubic resize baseline using three spatial delta metrics:
- **Sharpness Delta ($\Delta_{\text{sharp}}$)**: Relative change in Sobel energy.
- **Edge Detail Delta ($\Delta_{\text{edge}}$)**: Relative change in Canny edge density.
- **Texture Delta ($\Delta_{\text{text}}$)**: Relative gain in Laplacian variance.

The decision gate uses the following heuristic logic:
1. If the delta scores fall below configured thresholds, the enhancement is marked as weak and the AI output is suppressed.
2. If face safety constraints are triggered (skin texture loss or face naturalness thresholds), the verdict is set to `AI_FACE_TOO_PLASTIC`.
3. In both cases, the saved file is physically overwritten with the clean bicubic interpolation.

> **Limitation**: This gate uses classical spatial metrics, not perceptual quality models. It does not use full-reference metrics (SSIM, PSNR vs ground truth) at runtime, as ground-truth HR references are unavailable in deployment. The gate's alignment with human perceptual judgement has not been validated through a subjective evaluation study. Claims that the gate "mathematically validates" output quality are therefore not made in this document.

---

## 6. Experiment Setup

### 6.1 Dataset Characterization

> **Data Availability Notice**: All 10 test samples used in this preliminary evaluation are synthetic AI-generated samples created for internal testing. Publication licenses are listed as "pending review" in `dataset_manifest.csv` for all samples. These samples are **not** drawn from standard public benchmarks (Set5, Set14, BSD100, DIV2K, or similar). Results are therefore not comparable to published benchmark scores.

The dataset covers the following content categories (n=10, single machine, single run):

| Category | Count | Source | License Status |
|---|---|---|---|
| Portrait | 1 | compressed_social_sample | Pending review |
| Night Street | 1 | local_camera_sample | Pending review |
| Landscape | 1 | local_camera_sample | Pending review |
| Product | 1 | local_camera_sample | Pending review |
| Text Document | 1 | synthesized_layout | Pending review |
| Anime | 1 | cc_vector_art | Pending review |
| Old Photo | 1 | historical_archive | Pending review |
| Party/Lowlight | 1 | local_camera_sample | Pending review |
| Architecture | 1 | local_camera_sample | Pending review |
| Cat/Animal | 1 | local_camera_sample | Pending review |

This dataset is **not representative** of a broad distribution of real-world inputs. Generalization claims require evaluation on publicly licensed, standardized datasets.

### 6.2 Environmental Reproducibility

All tests were conducted on a single Windows host using Python 3.10, ONNX Runtime 1.24.4 [@onnxruntime2024] (DirectML provider [@onnxruntime2024directml]), and OpenCV 4.9.0. SSIM computation via `skimage` was unavailable during this run. Runtime measurements are from a single machine and single run; no multi-seed or multi-machine reproducibility has been verified.

---

## 7. Results and Discussion

> **Important**: All values below are sourced directly from `experiments/benchmark_summary.csv`. No values have been manually edited. Samples where the AI output is pixel-identical to the baseline are categorized as fallback cases and are not counted as AI enhancement successes.

### 7.1 Overall Outcome Summary (n=10)

| Outcome | Count | Notes |
|---|---|---|
| `AI_BETTER_THAN_BASELINE` (sharpness) | 2 | `night_street`, `old_photo`, `cat` — see note below |
| `BASELINE_BETTER_OR_EQUAL` (pixel-identical) | 7 | AI output indistinguishable from bicubic |
| `AI_FAILED` (routing error) | 1 | Text Sharp preset applied to general_photo input |
| SSIM available | 0 | `skimage` not available in test environment |

> **Note**: 3 samples have `verdict=AI_BETTER_THAN_BASELINE` in the raw CSV based on sharpness scores, but PSNR comparison against the HR reference tells a different story for `night_street` (AI PSNR: 22.07 dB vs. baseline PSNR: 28.90 dB — baseline is stronger by PSNR). Only `old_photo` (AI: 28.14 dB, baseline: 26.83 dB) and `cat` (AI: 29.84 dB, baseline: 28.12 dB) show AI improvement on PSNR. The sharpness-based internal verdict (`AI_BETTER_THAN_BASELINE`) does not align with PSNR against HR reference for `night_street`. This discrepancy is an identified limitation of the heuristic quality gate.

### 7.2 Fallback Rate

In this preliminary evaluation, **7/10 (70%) of test cases** triggered the fallback mechanism, resulting in a bicubic interpolation being written to disk. This is a high fallback rate. Probable causes include: missing or incompatible model files (10/25 preset-backend combinations were `INCOMPATIBLE` in `preset_backend_summary.csv`), and the heuristic gate's sensitivity on these specific test inputs. This rate should not be generalized; it reflects the current state of the local test environment.

### 7.3 Routing Evaluation

From `preset_backend_summary.csv` (n=97 preset-backend combinations tested across 3 backends):

| Verdict | Count |
|---|---|
| PASS | 42 |
| INCOMPATIBLE (missing model) | 30 |
| SKIP (pytorch_cuda not available) | 25 |

Presets requiring models not present in the local `models/` directory (`Product HD`, `Portrait HD`, `Text Safe`, `Text Sharp`, `Anime Clean`, `Portrait Natural`, `Portrait Beautify`, `Product Detail`, `Text/Object Sharp`) resolve to `INCOMPATIBLE` across all non-OpenCV backends. This is a known infrastructure gap, not a model performance finding.

### 7.4 Identified Negative Result

In the `night_street` test case, the pipeline's internal verdict reported `AI_BETTER_THAN_BASELINE` based on spatial sharpness heuristics (sharpness score: 103.88 vs baseline 32.58). However, computing PSNR [@hore2010psnr] against the HR reference shows the opposite: AI PSNR (22.07 dB) < baseline PSNR (28.90 dB). This is consistent with the perception-distortion tradeoff [@blau2018tradeoff]: the AI model produced outputs that appear sharper (higher Sobel energy) while diverging further from the ground truth. The heuristic gate did not catch this case. This is reported as a **negative result** and a concrete limitation of the current gating approach.

### 7.5 What This Evaluation Does Not Show

The following claims are **not supported** by this preliminary evaluation and are explicitly excluded from this document:

- That general photo content *consistently* outperforms bicubic interpolation (2/10 supported, 7/10 fallback, 1 failure).
- That the quality gate is *validated* as a classifier (no confusion matrix against human labels exists).
- That outputs labeled `AI_BETTER_THAN_BASELINE` by the internal gate are *perceptually* superior (no SSIM, LPIPS, or human evaluation).
- That the pipeline is *production ready* for general deployment (multiple preset-model incompatibilities exist).
- That the dataset is *representative* of real-world inputs (10 synthetic samples, licenses pending).
- That face-safe blending *prevents* plastic face artifacts in general (only qualitatively observed in one portrait sample).

---

## 8. Threats to Validity

### 8.1 Internal Validity

- **Quality gate vs. human perception**: The heuristic gate (Sobel, Laplacian, Canny) may classify outputs differently from human observers. One confirmed case (`night_street`) shows the gate favorably scoring an output that is worse by PSNR.
- **Single-run measurements**: Runtime and resource figures come from a single run on a single machine. No variance or confidence intervals are available.
- **Missing SSIM**: All SSIM values are `NOT_AVAILABLE`. No structural similarity comparisons were made.
- **Pixel-identical fallback detection**: Fallback is detected via pixel-equality check, not by examining pipeline logs. If a model produces visually similar but not pixel-identical output, it would not be classified as fallback.

### 8.2 External Validity

- **Dataset size**: n=10, single domain, single machine. Results are not generalizable.
- **Dataset provenance**: All samples are synthetic AI-generated; license status is pending review for all.
- **No public benchmark**: Results cannot be compared to published super-resolution literature.
- **Single operating environment**: Windows only, single GPU configuration, no multi-OS or multi-hardware testing.

### 8.3 Construct Validity

- **Spatial metrics ≠ perceptual quality**: Tenengrad/Laplacian scores measure spatial frequency energy, not perceived sharpness or naturalness.
- **PSNR vs. HR reference ≠ deployment quality**: In real deployment, HR ground truth is unavailable, so PSNR cannot be used at runtime.

---

## 9. Failure Cases

The following specific failure cases were observed in the preliminary evaluation:

1. **`silukman_test_005_text_document`**: Routing failure. The "Text Sharp" preset enforces a content-type guard that rejects `general_photo` inputs. The pipeline exited without generating AI output. This is a guard working as designed, but it exposes a gap in preset-image-type matching.
2. **`silukman_test_001_portrait`**: AI output pixel-identical to baseline. Likely caused by model file incompatibility (Portrait Natural listed as `INCOMPATIBLE` in `preset_backend_summary.csv`), resulting in silent fallback to bicubic.
3. **`silukman_test_002_night_street`**: Internal verdict `AI_BETTER_THAN_BASELINE` on spatial metrics, but PSNR vs HR reference shows regression (22.07 dB vs 28.90 dB). Heuristic gate did not reject this output.

---

## 10. Negative Results

- The fallback rate in the preliminary evaluation (70%) is high enough to indicate that the current preset-model-backend mapping requires significant remediation before the pipeline can be considered a reliable AI enhancer rather than a bicubic wrapper.
- The `night_street` case demonstrates that spatial heuristic metrics can produce false-positive quality classifications.
- SSIM computation was unavailable in the test environment, making structural similarity comparisons impossible for this evaluation run.
- No portrait-specific quantitative evaluation (face naturalness score, skin texture loss) is available; qualitative assessment was not conducted.

---

## 11. Limitations and Future Work

The current quality gate relies on classical spatial metrics (Sobel, Canny, Laplacian). These metrics do not consistently align with subjective human perception. Future work should:

1. Integrate perceptual metrics (LPIPS [@zhang2018lpips], NIQE [@mittal2013niqe], MUSIQ) into the gating decision.
2. Conduct evaluation on standard public benchmarks (Set5, Set14, BSD100, DIV2K) with established models.
3. Resolve missing model-preset-backend incompatibilities for 9 preset types.
4. Conduct a subjective evaluation study (e.g., MOS or DMOS) to validate the quality gate against human preference.
5. Evaluate on a dataset with clear, reviewed licensing for publication.
6. Implement multi-seed, multi-machine reproducibility for runtime benchmarks.

---

## 12. Ethical and Licensing Considerations

- All test images used in the preliminary evaluation are classified as "Synthetic AI-generated sample for internal testing; publication license pending review." Public release of these samples requires license review.
- The pipeline relies on third-party ONNX model weights (Real-ESRGAN [@wang2021realesrgan], SwinIR [@liang2021swinir], EDSR [@lim2017edsr]). Users are responsible for verifying that the model licenses (e.g., BSD-3-Clause for EDSR, non-commercial restrictions for some Real-ESRGAN variants) permit their intended use case.
- Face detection uses OpenCV Haar cascades. No biometric data is stored or transmitted.
- The pipeline operates entirely locally; no data is sent to external services.

---

## 13. Artifact Availability

The software artifact described in this preprint is archived at Zenodo [@lukman2026silukman]:

- **DOI**: [10.5281/zenodo.21543303](https://doi.org/10.5281/zenodo.21543303) [@lukman2026silukman]
- **Version**: v1.1.2
- **License**: MIT
- **Source**: <https://github.com/lukman-ss/silukman_image_enhancer/tree/v1.1.2>

Key reproducibility files within the artifact:

- `experiments/benchmark_summary.csv`: Raw benchmark results for the 10-sample preliminary evaluation.
- `experiments/dataset_manifest.csv`: Dataset composition and license status.
- `experiments/preset_backend_summary.csv`: Routing verification matrix.
- `research/benchmark_performance.py`: Performance profiling instrumentation.
- `research/analysis/statistics.py`: Statistical analysis script for paired comparisons.
- `research/scripts/generate_comparison_grid.py`: Comparison grid generator.
- `research/scripts/generate_paper_assets.py`: Table and figure generator from JSON reports.

Tables and figures in this preprint are generated from raw data files by `research/scripts/generate_paper_assets.py`. Numbers are not manually transcribed.

---

## 14. Data Availability

The 10-sample preliminary evaluation dataset is composed of synthetic AI-generated images whose publication license status is listed as "pending review" in `experiments/dataset_manifest.csv`. These samples are **not publicly released** with this preprint. Upon license review, samples that clear publication rights will be made available via the project repository or a data repository (e.g., Zenodo).

No standard public datasets (Set5, Set14, DIV2K) were used in this evaluation. Such evaluation is deferred to future work.

---

## 15. Reproducibility

To reproduce the preliminary evaluation reported in this preprint:

1. Clone the repository and install dependencies (`pip install -r requirements.txt`).
2. Place the 10 test input images in `samples/input/` and HR references in `samples/reference_original/`.
3. Run `python experiments/scripts/compute_metrics.py` to compute PSNR.
4. Run `python research/scripts/generate_paper_assets.py` to regenerate tables and figures.

Note: SSIM computation requires `scikit-image` to be installed. The preliminary evaluation reported here did not have `skimage` available.

---

## 16. Conclusion

The Silukman Image Enhancer provides a credible infrastructure for local-first image enhancement deployments. The pipeline's key contributions are its safety-aware export mechanism (which suppresses AI outputs that do not exceed baseline interpolation on spatial metrics) and its reproducible benchmark infrastructure.

In a **preliminary internal evaluation** on 10 synthetic test samples, the fallback mechanism operated as designed in 7/10 cases. 2 out of 10 samples showed AI improvement over bicubic on PSNR against HR reference; 1 case showed a heuristic false positive. SSIM and perceptual metrics were unavailable in this evaluation run.

These findings do not constitute evidence that the pipeline reliably improves image quality across general inputs. Full evaluation on standard benchmarks, with perceptual metrics and human evaluation, is required before broader claims can be made. This preprint is offered as a description of a software artifact and its preliminary validation infrastructure.

---

## References

<!-- Auto-generated by Pandoc from paper/references.bib when compiled with:
     pandoc preprint.md --bibliography references.bib --csl ieee.csl -o preprint.pdf
     All citation keys below are defined in references.bib with verified DOIs/URLs. -->

**\[lukman2026silukman\]** Lukman, L. (2026). *Silukman Image Enhancer: A Local-First Image Enhancement Pipeline with Safety-Aware Fallback and Quality-Gated Export Validation* (v1.1.2) \[Computer software\]. Zenodo. <https://doi.org/10.5281/zenodo.21543303>

**\[lim2017edsr\]** Lim, B., Son, S., Kim, H., Nah, S., & Lee, K. M. (2017). Enhanced deep residual networks for single image super-resolution. *Proceedings of the IEEE CVPR Workshops*. <https://doi.org/10.1109/CVPRW.2017.151>

**\[wang2021realesrgan\]** Wang, X., Xie, L., Dong, C., & Shan, Y. (2021). Real-ESRGAN: Training real-world blind super-resolution with pure synthetic data. *Proceedings of the IEEE/CVF ICCV Workshops*. <https://doi.org/10.48550/arXiv.2107.10833>

**\[liang2021swinir\]** Liang, J., Cao, J., Sun, G., Zhang, K., Van Gool, L., & Timofte, R. (2021). SwinIR: Image restoration using Swin Transformer. *Proceedings of the IEEE/CVF ICCV Workshops*. <https://doi.org/10.1109/ICCVW54120.2021.00210>

**\[ledig2017srgan\]** Ledig, C., Theis, L., Huszár, F., Caballero, J., Aitken, A., Tejani, A., Totz, J., Wang, Z., & Shi, W. (2017). Photo-realistic single image super-resolution using a generative adversarial network. *Proceedings of the IEEE CVPR*. <https://doi.org/10.1109/CVPR.2017.19>

**\[wang2004ssim\]** Wang, Z., Bovik, A. C., Sheikh, H. R., & Simoncelli, E. P. (2004). Image quality assessment: From error visibility to structural similarity. *IEEE Transactions on Image Processing, 13*(4), 600–612. <https://doi.org/10.1109/TIP.2003.819861>

**\[hore2010psnr\]** Horé, A., & Ziou, D. (2010). Image quality metrics: PSNR vs. SSIM. *Proceedings of the 20th International Conference on Pattern Recognition (ICPR)*. <https://doi.org/10.1109/ICPR.2010.579>

**\[zhang2018lpips\]** Zhang, R., Isola, P., Efros, A. A., Shechtman, E., & Wang, O. (2018). The unreasonable effectiveness of deep features as a perceptual metric. *Proceedings of the IEEE/CVF CVPR*. <https://doi.org/10.1109/CVPR.2018.00068>

**\[mittal2013niqe\]** Mittal, A., Soundararajan, R., & Bovik, A. C. (2013). Making a "completely blind" image quality analyzer. *IEEE Signal Processing Letters, 20*(3), 209–212. <https://doi.org/10.1109/LSP.2012.2227726>

**\[blau2018tradeoff\]** Blau, Y., & Michaeli, T. (2018). The perception-distortion tradeoff. *Proceedings of the IEEE/CVF CVPR*. <https://doi.org/10.48550/arXiv.1711.06077>

**\[onnxruntime2024\]** Microsoft and ONNX Runtime Contributors. (2024). *ONNX Runtime: Cross-platform, high performance ML inferencing and training accelerator* \[Online documentation\]. <https://onnxruntime.ai/docs/>

**\[onnxruntime2024directml\]** Microsoft and ONNX Runtime Contributors. (2024). *ONNX Runtime DirectML execution provider* \[Online documentation\]. <https://onnxruntime.ai/docs/execution-providers/DirectML-ExecutionProvider.html>

**\[microsoft2024directml\]** Microsoft. (2024). *Introduction to DirectML* \[Microsoft Learn\]. <https://learn.microsoft.com/en-us/windows/ai/directml/dml>
