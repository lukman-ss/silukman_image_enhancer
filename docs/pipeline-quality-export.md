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

The general quality evaluation is computed by `app/quality_scorer.py`, while spatial crop comparisons and bicubic resize baselines are performed during saving in `pipeline/exporter.py`.

The system measures mathematical properties of the output image $I_{\text{enhanced}}$ against the original input image $I_{\text{original}}$ and a bicubic interpolation baseline $I_{\text{bicubic}}$. All calculations are performed on normalized float32 images representing the luminance channel $Y$ using standard ITU-R BT.601 coefficients:

$$Y = 0.299 \cdot R + 0.587 \cdot G + 0.114 \cdot B$$

### Improvement Mapping Function

To translate raw relative metric improvements into a bounded quality score range of $[0.0, 10.0]$, the system utilizes a parameterized improvement mapping function $\text{Improvement}(C, B, \lambda_{\text{full}})$:

$$\text{Improvement}(C, B, \lambda_{\text{full}}) = \begin{cases}
10.0, & \text{if } B < 10^{-6} \text{ and } C > 10^{-6} \\
0.0, & \text{if } B < 10^{-6} \text{ and } C \le 10^{-6} \\
\text{clip}\left( \frac{C - B}{B \cdot \lambda_{\text{full}}} \cdot 10.0, 0.0, 10.0 \right), & \text{otherwise}
\end{cases}$$

where $C$ is the candidate enhanced metric, $B$ is the baseline metric, and $\lambda_{\text{full}}$ is the saturation threshold representing the percentage improvement required to achieve a perfect $10.0$ score.

---

### Mathematical Formulations of Core Metrics

#### 1. Sobel Energy (Sharpness and High-Frequency Energy)
To measure edge magnitude and high-frequency content, the system computes the Sobel energy over the luminance channel $Y$:

$$\text{Sobel Energy} = S^2 = \frac{1}{H \cdot W} \sum_{x=1}^{W} \sum_{y=1}^{H} \left( G_x(x,y)^2 + G_y(x,y)^2 \right)$$

where $G_x$ and $G_y$ are horizontal and vertical gradients computed using standard $3 \times 3$ Sobel operator kernels.

#### 2. Laplacian Variance (Texture Complexity)
Texture detail complexity and variance are measured using the variance of the Laplacian filter response:

$$\text{Laplacian Variance} = \text{Var}\left( \nabla^2 Y(x,y) \right) = \frac{1}{H \cdot W} \sum_{x=1}^{W} \sum_{y=1}^{H} \left( L(x,y) - \mu_L \right)^2$$

where $L(x,y)$ is the response of a discrete $3 \times 3$ Laplacian kernel filter and $\mu_L$ is the mean response over the image.

#### 3. Edge Density
The structural density of sharp boundaries is defined as the ratio of edge pixels detected by a Canny edge detector:

$$\text{Edge Density} = E = \frac{1}{H \cdot W} \sum_{x=1}^{W} \sum_{y=1}^{H} \mathbb{I}\left( C(x,y) > 0 \right)$$

where $C(x,y)$ is the Canny filter output with thresholds set to $T_{\text{lower}} = 80$ and $T_{\text{upper}} = 160$, and $\mathbb{I}$ is the indicator function.

#### 4. High-Frequency Noise (MAD Noise)
To isolate noise from true structural detail, the system calculates the Median Absolute Deviation (MAD) of the high-frequency residual image $R(x,y)$ on flat regions:

$$R(x,y) = Y(x,y) - \text{GaussianBlur}(Y, \sigma=1.0)(x,y)$$
$$\text{MAD Noise} = \text{median}\left( \left| R(x,y) - \text{median}(R) \right| \right)$$

For flat region noise estimation, let $\text{grad}(x,y) = \sqrt{G_x^2 + G_y^2}$. The noise is calculated only over coordinates $x,y$ where $\text{grad}(x,y)$ falls below the $35^{\text{th}}$ percentile of the gradient magnitude distribution.

#### 5. Block Boundary Artifacts
Compression blocking artifacts are evaluated by comparing absolute color differences across block boundaries ($8 \times 8$ JPEG grid) to differences inside the blocks:

$$\text{Blocking Ratio} = \text{BR} = \frac{\mu_{\text{boundary\_diffs}}}{\mu_{\text{non\_boundary\_diffs}}}$$

where $\mu_{\text{boundary\_diffs}}$ averages the differences of adjacent pixels crossing the block boundaries (indices $k \equiv 0 \pmod 8$), and $\mu_{\text{non\_boundary\_diffs}}$ averages internal differences.

#### 6. Color Preservation (Color Delta)
Global color consistency is calculated by checking the average absolute channel-wise difference after downscaling $I_{\text{enhanced}}$ back to the original resolution:

$$\text{Color Delta} = \Delta_{\text{color}} = \frac{1}{3 \cdot H \cdot W} \sum_{c \in \{R,G,B\}} \sum_{x=1}^{W} \sum_{y=1}^{H} \left| I_{\text{original}}^c(x,y) - I_{\text{downscaled}}^c(x,y) \right|$$

---

### Absolute Quality Scores Calculation

The system computes six distinct absolute quality scores in the range $[0.0, 10.0]$:

#### 1. Detail Score ($\text{Score}_{\text{detail}}$)
Detail score measures the high-frequency structural content based on Laplacian Variance and Edge Density:

$$\text{HF}(Y) = \text{Var}\left( \nabla^2 Y \right) + E(Y) \cdot 1000.0$$
$$\text{Score}_{\text{detail}} = \text{Improvement}\left( \text{HF}(Y_{\text{enhanced}}), \text{HF}(Y_{\text{base}}), \lambda_{\text{full}} = 0.35 \right)$$

where $Y_{\text{base}}$ is the luminance of the bicubic baseline resized to the output size.

#### 2. Sharpness Score ($\text{Score}_{\text{sharpness}}$)
Sharpness score blends Sobel energy, Laplacian variance, and Edge Density improvements:

$$\text{Score}_{\text{sobel}} = \text{Improvement}\left( S(Y_{\text{enhanced}}), S(Y_{\text{base}}), 0.22 \right)$$
$$\text{Score}_{\text{laplacian}} = \text{Improvement}\left( \sqrt{\text{Var}\left( \nabla^2 Y_{\text{enhanced}} \right)}, \sqrt{\text{Var}\left( \nabla^2 Y_{\text{base}} \right)}, 0.28 \right)$$
$$\text{Score}_{\text{edge}} = \text{Improvement}\left( E(Y_{\text{enhanced}}), E(Y_{\text{base}}), 0.20 \right)$$
$$\text{Score}_{\text{blended}} = 0.50 \cdot \text{Score}_{\text{sobel}} + 0.40 \cdot \text{Score}_{\text{laplacian}} + 0.10 \cdot \text{Score}_{\text{edge}}$$

The final sharpness score is computed over the output resolution and native resolution (by downscaling the enhanced output back to the original size), prioritizing the maximum:

$$\text{Score}_{\text{sharpness}} = \text{clip}\left( \max\left( \text{Score}_{\text{blended}}, 0.75 \cdot \text{Score}_{\text{sobel}}, 0.75 \cdot \text{Score}_{\text{laplacian}} \right), 0.0, 10.0 \right)$$

#### 3. Noise Score ($\text{Score}_{\text{noise}}$)
Noise score measures flat-region noise reduction:

$$\text{Reduction}_{\text{noise}} = \frac{N_{\text{original}} - N_{\text{enhanced\_down}}}{N_{\text{original}}}$$
$$\text{Score}_{\text{noise}} = \text{clip}\left( 6.0 + \text{Reduction}_{\text{noise}} \cdot 4.0, 0.0, 10.0 \right)$$

where $N$ represents the flat-region noise. If $N_{\text{original}} < 10^{-6}$, the score defaults to $8.0$ if $N_{\text{enhanced\_down}} < 1.0$, and $5.0$ otherwise.

#### 4. Artifact Score ($\text{Score}_{\text{artifact}}$)
Artifact score penalizes blocking artifacts:

$$\text{Penalty}_{\text{blocking}} = \max\left( 0.0, \text{BR} - 1.10 \right) \cdot 10.0$$
$$\text{Score}_{\text{artifact}} = \text{clip}\left( 10.0 - \text{Penalty}_{\text{blocking}}, 0.0, 10.0 \right)$$

#### 5. Naturalness Score ($\text{Score}_{\text{naturalness}}$)
Naturalness score penalizes excessive color shifts and over-sharpening:

$$\text{Ratio}_{\text{sharpness}} = \frac{S^2(Y_{\text{enhanced}})}{\max\left( S^2(Y_{\text{base}}), 10^{-6} \right)}$$

$$\text{Penalty}_{\text{color}} = \min\left( \max\left( 0.0, \Delta_{\text{color}} - 16.0 \right) / 6.0, 4.0 \right)$$
$$\text{Penalty}_{\text{over\_sharp}} = \min\left( \max\left( 0.0, \text{Ratio}_{\text{sharpness}} - 2.8 \right) \cdot 2.0, 4.0 \right)$$
$$\text{Penalty}_{\text{under\_sharp}} = \min\left( \max\left( 0.0, 0.65 - \text{Ratio}_{\text{sharpness}} \right) \cdot 4.0, 3.0 \right)$$

$$\text{Score}_{\text{naturalness}} = \text{clip}\left( 10.0 - \text{Penalty}_{\text{color}} - \text{Penalty}_{\text{over\_sharp}} - \text{Penalty}_{\text{under\_sharp}}, 0.0, 10.0 \right)$$

#### 6. Color Score ($\text{Score}_{\text{color}}$)
Color score measures absolute color deviation:

$$\text{Score}_{\text{color}} = \text{clip}\left( 10.0 - \frac{\Delta_{\text{color}}}{5.0}, 0.0, 10.0 \right)$$

#### 7. Global Combined Enhancement Score ($\text{Score}_{\text{enhancement}}$)
The overall weighted enhancement score represents the unified scalar quality index:

$$\text{Score}_{\text{enhancement}} = 0.28 \cdot \text{Score}_{\text{detail}} + 0.28 \cdot \text{Score}_{\text{sharpness}} + 0.12 \cdot \text{Score}_{\text{noise}} + 0.12 \cdot \text{Score}_{\text{artifact}} + 0.12 \cdot \text{Score}_{\text{naturalness}} + 0.08 \cdot \text{Score}_{\text{color}}$$

---

### Delta Metrics (Percentage Improvements)

The system calculates relative percentage differences to assess structural and edge gains:

- **Sharpness Delta**:
  $$\Delta_{\text{sharpness}} = \frac{S(Y_{\text{enhanced}}) - S(Y_{\text{base}})}{S(Y_{\text{base}})} \cdot 100\%$$
- **Edge Detail Delta**:
  $$\Delta_{\text{edge}} = \frac{E(Y_{\text{enhanced}}) - E(Y_{\text{base}})}{E(Y_{\text{base}})} \cdot 100\%$$
- **Texture Delta**:
  $$\Delta_{\text{texture}} = \frac{\text{Var}\left( \nabla^2 Y_{\text{enhanced}} \right) - \text{Var}\left( \nabla^2 Y_{\text{base}} \right)}{\text{Var}\left( \nabla^2 Y_{\text{base}} \right)} \cdot 100\%$$

---

### Portrait Preservation Formula (Face-Safe Blending)
For portrait presets, to prevent artificial "plastic" skin while retaining eye and hair sharpness, the output is blended dynamically:

$$I_{\text{portrait\_blend}} = 0.98 \cdot I_{\text{baseline}} + 0.02 \cdot I_{\text{AI\_raw}}$$

where $I_{\text{baseline}}$ is the input upscaled using Lanczos4 interpolation and subsequently enhanced with a mild edge-preserving unsharp mask filter ($\text{strength}=1.25, \text{radius}=0.60$).

---

## Gated Verdict Decision Hierarchy

The final verdict assignment prioritizes measured quality metrics and safety guards over raw model execution claims. The system applies the following prioritized gating hierarchy:

```mermaid
graph TD
    Start[Calculate Quality Metrics] --> G0{0. Safety Guards}
    G0 -->|Wrong Mode| V_WM[AI_WRONG_MODE_FOR_PHOTO]
    G0 -->|Texture Loss > 5.5 or Naturalness < 7.5| V_P[AI_FACE_TOO_PLASTIC]
    G0 -->|Pass| G1{1. Delta Metrics}
    
    G1 -->|All Deltas < 5%| V_W[WEAK]
    G1 -->|Pass| G2{2. Absolute Scores Capping}
    
    G2 -->|Detail or Sharpness < 2.0 or Artifact < 5.0| Cap_W[Cap Verdict to WEAK]
    G2 -->|Detail or Sharpness < 4.0 or Naturalness < 6.0| Cap_M[Cap Verdict to MODERATE]
    G2 -->|Detail or Sharpness < 6.5| Cap_G[Cap Verdict to GOOD]
    G2 -->|Pass| G3{3. Model Metadata fallback}
    
    Cap_W --> Res[Assign Final Verdict]
    Cap_M --> Res
    Cap_G --> Res
    G3 -->|No Real AI Enhancer used| V_UO[UPSCALE_ONLY / RESIZE_ONLY]
    G3 -->|Passed AI model| Res
```

### 1. Safety Guards (Level 0 - Highest Priority)
- **Mode Mismatch**: If `wrong_mode_detected = True` $\implies$ returns `AI_WRONG_MODE_FOR_PHOTO`.
- **Anti-Plastic Face Guard**: If a face is detected and either $\text{skin\_texture\_loss} > 5.5$ or $\text{face\_naturalness} < 7.5 \implies$ returns `AI_FACE_TOO_PLASTIC` (blocking AI export and forcing bicubic fallback).

### 2. Relative Delta Gates (Level 1)
- If delta metrics are available:
  - Average delta $\Delta_{\text{avg}} = \frac{1}{3}(\Delta_{\text{sharpness}} + \Delta_{\text{edge}} + \Delta_{\text{texture}})$.
  - If $\Delta_{\text{sharpness}} < 5.0\%$ and $\Delta_{\text{edge}} < 5.0\%$ and $\Delta_{\text{texture}} < 5.0\% \implies$ verdict is capped at `WEAK`.
  - Otherwise, base verdict is assigned:
    - `WEAK` if $\Delta_{\text{avg}} < 5.0\%$
    - `MODERATE` if $5.0\% \le \Delta_{\text{avg}} < 10.0\%$
    - `GOOD` if $10.0\% \le \Delta_{\text{avg}} < 20.0\%$
    - `STRONG` if $\Delta_{\text{avg}} \ge 20.0\%$

### 3. Absolute Quality Caps (Level 2)
The base verdict is further capped by the following absolute score boundaries:
- If $\text{Score}_{\text{detail}} < 2.0$, $\text{Score}_{\text{sharpness}} < 2.0$, or $\text{Score}_{\text{artifact}} < 5.0 \implies$ capped to `WEAK`.
- If $\text{Score}_{\text{detail}} < 4.0$, $\text{Score}_{\text{sharpness}} < 4.0$, or $\text{Score}_{\text{naturalness}} < 6.0 \implies$ capped to `MODERATE`.
- If $\text{Score}_{\text{detail}} < 6.5$ or $\text{Score}_{\text{sharpness}} < 6.5 \implies$ capped to `GOOD`.

### 4. Model Metadata Verification (Level 3 - Lowest Priority)
- If the execution did not run a real super-resolution AI model (`is_real_enhancer = False` or `model_type = "resize"`):
  - Returns `RESIZE_ONLY` if processing mode is explicitly `RESIZE_ONLY` without fallback.
  - Returns `UPSCALE_ONLY` otherwise.
- If delta metrics were unavailable, the legacy fallback path maps the final verdict directly from `enhancement_score` (capped by Detail, Sharpness, Artifact, and Naturalness scores as defined above).

---

## Crop Comparison

During validation, the exporter isolates regional crops matching semantic categories to evaluate localized enhancements:

- `face`, `eye`, `hair`, `clothing` (for portraits)
- `object`, `text_logo`, `edge`, `background` (for textures, document layout, and general scenes)

Each crop is scored independently on:
- `detail_gain_score`: Relative high-frequency gain over bicubic.
- `edge_score` / `texture_score`: Contrast preservation.
- `noise_reduction_score` / `artifact_reduction_score`: Suppression of AI halluncinations.
- `perceptual_quality_score`: Weighted blend of structural and noise metrics.

The overall crop pass ratio represents the percentage of semantic crops that mathematically outperform the bicubic resize baseline:

$$\text{Crop Pass Ratio} = \frac{\text{Count}\left( \text{Crops with } S_{\text{enhanced}} > S_{\text{bicubic}} \right)}{\text{Total Crops}}$$

---

## Final Verdicts

The final, user-facing verdict dictates whether the output image constitutes a valid enhancement or must be reverted to the safe resize baseline:

- `AI_ENHANCED_STRONG`: $\text{Crop Pass Ratio} \ge 0.65$ and global detail gain $> 0.0$. Output represents a verified, high-frequency structural enhancement.
- `AI_ENHANCED_MODERATE`: $\text{Crop Pass Ratio} \ge 0.50$ and perceptual quality score $\ge 6.0$. Output is safe and shows moderate improvement.
- `AI_ENHANCED_BEAUTIFY_ONLY`: AI-generated skin smoothing without structural detail recovery.
- `AI_PROCESSED_CLEANER_BUT_NOT_SHARPER` / `AI_CLEANER_BUT_NOT_SHARPER`: The output succeeded in noise/artifact reduction but did not improve edge sharpness over standard resize (typically triggered when $\text{Face Naturalness} \ge 8.0$, $\text{Perceptual} \ge 5.0$, and $\text{Detail Gain} \le 0.0$).
- `AI_PROCESSED_NOT_BETTER_THAN_RESIZE` / `AI_NOT_BETTER_THAN_RESIZE`: The AI model executed successfully, but failed to beat the bicubic baseline across crops.
- `AI_FAILED_EXPORT_VALIDATION`: Saved output file size is zero or dimensions do not match the expected scale factor.
- `AI_MODEL_FALLBACK_USED`: A secondary model was routed, resulting in a weak crop comparison ratio ($< 0.50$).
- `AI_FACE_TOO_PLASTIC`: The output represents a successful model run, but failed the anti-plastic face guard constraints.
- `RESIZE_FALLBACK`: Silent or explicit fallback to basic interpolation due to missing model assets or backend failures.

Only `AI_ENHANCED_STRONG` and `AI_ENHANCED_MODERATE` verdicts are mathematically allowed to publish as enhanced. Other verdicts are classified as unpublishable.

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

### Safe Resize Output Fallback

To preserve physical output image quality, if the final quality verdict resolves to any of the following values, the exporter automatically overwrites the physical file saved to disk with a clean **Bicubic Resize** baseline instead of the AI result:

- `AI_NOT_BETTER_THAN_RESIZE`
- `AI_CLEANER_BUT_NOT_SHARPER`
- `AI_PROCESSED_NOT_BETTER_THAN_RESIZE`
- `AI_PROCESSED_CLEANER_BUT_NOT_SHARPER`
- `AI_FAILED_DUE_TO_INTERNAL_DOWNSCALE`
- `AI_FACE_TOO_PLASTIC`

This guarantees that users never end up with physical outputs that are visually worse or more artificial than a standard bicubic resize. The report sidecar records this state under the `safe_resize_output` object.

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
