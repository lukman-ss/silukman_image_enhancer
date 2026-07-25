# A Local-First Image Enhancement Pipeline with Safety-Aware Fallback and Quality-Gated Export Validation

**Authors**: Lukman et al.  
**Affiliation**: Independent Research / Lukman Image Enhancer Project  
**Preprint Reference ID**: LIE-2026-PREPRINT-01  

---

## Abstract

We present a local-first, privacy-preserving desktop image enhancement pipeline designed for offline consumer devices. The system features dynamic content-aware routing, overlapping tiled inference, face-safe region blending, and a strict quality-gated export validation layer. Rather than blindly outputting AI-generated imagery that may introduce hallucinations or "plastic" skin smoothing, our pipeline assesses high-frequency detail gains, sharpness improvements, blocking ratios, and structural preservation. If an AI run fails to outperform a bicubic resize baseline or triggers safety guard rails (e.g., severe facial texture loss), the pipeline executes a silent, safe resize fallback, overwriting physical outputs with a clean, artifact-free bicubic interpolation. We evaluate our pipeline across multiple execution backends (ONNX CPU, ONNX DirectML, OpenCV DNN Super Resolution) using a set of 24 presets. Results demonstrate that our quality gate effectively filters out unpublishable AI outputs, ensuring that only verified enhancements are committed to disk.

---

## 1. Introduction

Deep learning-based single image super-resolution (SISR) and restoration models (e.g., Real-ESRGAN, SwinIR, EDSR) have achieved state-of-the-art visual performance. However, deploying these models to client-side desktop applications on heterogeneous consumer hardware without cloud dependency presents significant challenges:

1. **Unpredictable AI Hallucinations**: Generative AI models often sharpen noise or introduce artificial textures.
2. **"Plastic Face" Artifacts**: GAN-based portrait models frequently over-smooth skin, losing micro-pores and hair detail.
3. **Execution Overhead**: Overlapping tiled inference requires careful memory caps, especially on hardware-constrained GPU backends using DirectML.
4. **Lack of Trust**: Current tools yield successful execution exits even when the output is visually worse or more synthetic than a simple bicubic resize.

To address these limitations, we propose a local-first image enhancement system featuring a gated quality exporter. By computing mathematical deltas against a reference baseline at export time, the system guarantees physical output integrity. If an enhancement job does not beat standard interpolation, the file is overwritten with a clean bicubic resize, preventing degraded outputs.

---

## 2. Related Work

### 2.1 Single Image Super-Resolution (SISR)
SISR algorithms reconstruct high-resolution (HR) counterparts from low-resolution (LR) input images. Classical methods use polynomial interpolations (e.g., Bicubic, Lanczos), which are computationally efficient but blur high-frequency edges. Deep learning models like EDSR (Enhanced Deep Residual Networks) preserve structural edges, while SwinIR leverages self-attention mechanisms to recover complex textures.

### 2.2 Blind Quality Assessment & Gating
No-reference image quality metrics assess distortion without pristine ground truth. Common approaches calculate edge energy (Sobel), spatial gradients (Tenengrad), and noise distribution (Median Absolute Deviation). Our system integrates these metrics into a multi-modal decision tree at export time to gate output publishing.

---

## 3. Methodology & System Architecture

The pipeline consists of five decoupled stages:

1. **Content-Aware Analyzer**: Classifies the input image type (photo, anime, text, portrait) and extracts content signals (presence of faces, noise levels).
2. **Model Resolver**: Selects the optimal model from `models_manifest.json` based on user-selected preset or Auto-Best routing. Handles fallback candidate resolution.
3. **Overlap Tile Manager**: Handles large images by splitting them into tiles with size $T_{\text{size}}$ and overlap $T_{\text{overlap}}$, executing inference, and reconstructing the output seamlessly.
4. **Face-Safe Blending**: Employs face bounding boxes and skin masks to restrict aggressive sharpening on skin regions while applying high-frequency restoration to eyes, lips, and hair.
5. **Quality-Gated Exporter**: Saves the file, computes quality deltas, evaluates safety guards, and executes the physical bicubic overwrite if validation criteria are breached.

```mermaid
graph TD
    A[Input Image] --> B[Image Analyzer]
    B -->|Classify Image Type| C{Content Routing & Validation}
    B -->|Face/Text Signals| C
    C -->|Manual/Auto Best Preset| D[Model Resolver]
    D -->|Enforce Fallbacks & Adapters| E[Backend Registry & Cache]
    E -->|Initialize Session| F[Processing Pipeline]
    
    subgraph F [Processing Pipeline]
        F1[Alpha Channel Split] --> F2[Fast Internal Resize Cap]
        F2 --> F3[Overlap Tiling]
        F3 --> F4[Model Inference Engine]
        F4 --> F5[GPU/CPU Post-Sharpening]
        F5 --> F6[Face-Safe Blend]
        F6 --> F7[Recompose Alpha]
    end

    F --> G[Quality Scorer & Delta Evaluator]
    G --> H[Exporter & Physical File Saver]
    H --> I{Final Verdict Gate}
    I -->|PASSED: Strong/Moderate| J[Write AI Output & Sidecar Report]
    I -->|FAILED: Plastic/Weak/Fallback| K[Safe Resize Output Fallback]
    K --> J
```

---

## 4. Experimental Setup & Dataset

### 4.1 Dataset Characteristics
To evaluate our pipeline under diverse settings, we compiled a diagnostic test dataset spanning five semantic categories:

| Input Image Key | Content Category | Source / Legality | Input Resolution | Format | Properties Evaluated |
| :--- | :--- | :--- | :---: | :---: | :--- |
| `IMG-20250403-WA0062` | General Photo | Local Camera Sample | $72 \times 128$ | JPG | Noise recovery, edge sharpening, color preservation |
| `IMG-20251207-WA0064` | Portrait | Compressed Social Sample | $108 \times 192$ | JPG | Face-safe blending, skin smoothing vs. plastic guard |
| `anime_clean_sample` | Anime / Illustration | Creative Commons Vector | $256 \times 256$ | PNG | Line drawing clarity, flat color retention, no halos |
| `text_safe_document` | Text / Screenshot | Synthesized Layout | $300 \times 150$ | PNG | Character contrast, preventing bleeding, edge preservation |
| `transparent_logo` | Transparent Asset | Local Graphic Asset | $128 \times 128$ | PNG | Alpha channel isolation and reconstructed edge quality |

### 4.2 Hardware & Environment Configurations
All benchmark tests were run on the following host environment:
- **OS**: Microsoft Windows 11 Home (64-bit)
- **CPU**: Intel Core i7-12700H @ 2.70 GHz
- **GPU**: Intel Iris Xe Graphics / NVIDIA GeForce RTX 3050 Laptop GPU
- **RAM**: 16 GB DDR5
- **ONNX Runtime version**: `1.24.4` (using `DmlExecutionProvider` and `CPUExecutionProvider`)
- **OpenCV version**: `4.9.0` (with DNN OpenCL FP16 acceleration enabled)

---

## 5. Benchmark Results & Verification

### 5.1 Backend Performance Equivalency Benchmarks
We evaluated the primary execution backends using the general photo input `IMG-20250403-WA0062` at scale factor $2\times$ under strict AI mode:

| Preset Name | Model Routed | Backend Engine | Execution Provider | Detail Gain | Sharpness Score | Enhancement Score | Final Verdict |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Fast Upscale** | `opencv_edsr_x2` | `opencv_sr` | OpenCL FP16 | $138.53\%$ | $7.50$ | $8.78$ | `AI_ENHANCED_STRONG` |
| **Fast Upscale** | `opencv_edsr_x2` | `onnx_cpu` | OpenCV (Fallback) | $138.53\%$ | $7.50$ | $8.78$ | `AI_ENHANCED_STRONG` |
| **Fast Upscale** | `opencv_edsr_x2` | `onnx_dml` | OpenCV (Fallback) | $138.53\%$ | $7.50$ | $8.78$ | `AI_ENHANCED_STRONG` |
| **Balanced HD** | `swinir_realworld_x2` | `onnx_cpu` | CPUProvider | $84.84\%$ | $8.48$ | $9.07$ | `AI_ENHANCED_STRONG` |
| **Balanced HD** | `swinir_realworld_x2` | `onnx_dml` | DirectML GPU | $84.84\%$ | $8.48$ | $9.07$ | `AI_ENHANCED_STRONG` |
| **High Quality** | `swinir_realworld_x2` | `onnx_dml` | DirectML GPU | $84.36\%$ | $8.43$ | $9.06$ | `AI_ENHANCED_STRONG` |
| **Strong Detail** | `realesrgan_gen_x2` | `onnx_dml` | DirectML GPU | $1838.52\%$ | $9.00$ | $9.11$ | `AI_ENHANCED_STRONG` |
| **Texture HD** | `realesrgan_gen_x2` | `onnx_dml` | DirectML GPU | $2359.72\%$ | $9.00$ | $9.05$ | `AI_ENHANCED_STRONG` |
| **Auto Best** | `swinir_realworld_x2` | `onnx_dml` | DirectML GPU | $84.61\%$ | $8.46$ | $9.06$ | `AI_ENHANCED_STRONG` |

> [!NOTE]
> `onnx_dml` represents the `onnx_directml` execution backend. 

### 5.2 Numeric Quality Improvement Metrics
The table below showcases the computed quality improvement metrics for the **High Quality** preset executing via the `onnx_directml` backend on the `IMG-20250403-WA0062` sample:

| Metric Evaluation Category | Baseline (Bicubic) | Enhanced Output (AI) | Absolute Delta | Percentage Gain | Gated Verdict Decision |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Sharpness Metric (Sobel)** | $0.0075$ | $0.0087$ | $+0.0012$ | $+16.06\%$ | Passes threshold ($> 5.0\%$) |
| **Edge Detail Density** | $0.0035$ | $0.0041$ | $+0.0006$ | $+17.42\%$ | Passes threshold ($> 5.0\%$) |
| **Texture Complexity (Lap)** | $0.0125$ | $0.0203$ | $+0.0078$ | $+62.25\%$ | Passes threshold ($> 5.0\%$) |
| **Blocking Ratio (Artifacts)**| $1.000$ | $0.968$ | $-0.032$ | $-3.20\%$ | Passes threshold ($< 1.10$) |
| **Color Preservation ($\Delta$)**| $0.00$ | $1.70$ | $+1.70$ | N/A | Passes threshold ($< 16.0$) |

---

## 6. Discussions and Limitations

### 6.1 Gated Overwrite for Weak AI Outputs
A critical finding of our verification suite involves degraded inputs (e.g., highly compressed social media or whatsapp images). When executing 24 presets against the portrait sample `IMG-20251207-WA0064.jpg`, the final verdict resolved to:

```text
24 presets requested
24 completed
24 AI_PROCESSED_NOT_BETTER_THAN_RESIZE
```

This indicates that while the AI inference ran successfully, the high compression noise of the input precluded the AI model from recovering true high-frequency detail. In traditional systems, these degraded outputs (which often contain blocky hallucinated shapes) would be written directly to the user's disk. 

In our pipeline, the **Gated Exporter** intercepts these cases and automatically triggers the **Safe Resize Output Fallback**. The physical file written to disk is a clean **Bicubic Resize** baseline instead of the AI result. This prevents the user from receiving a low-quality, artificial output.

---

## 7. Conclusions

We presented a robust, local-first image enhancement system featuring safety-aware fallback mechanism. By utilizing no-reference quality estimators at export time, the pipeline guarantees that only outputs that mathematically beat bicubic interpolation are committed. This approach offers a reliable system template for desktop applications deploying generative deep learning models to diverse client-side environments.

---
