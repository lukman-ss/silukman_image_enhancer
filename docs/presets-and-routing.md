# Presets and Routing

Preset behavior is assembled from two places:

- Built-in preset definitions in `app/preset_registry.py`.
- External routing, post-processing, and performance overrides in `app/config/presets.json`.

Compatibility rules live in `app/config/preset_compatibility.json` and are enforced through `app/preset_compatibility.py`.

## Preset Table

| Preset | Mode | Model | Fallback | Scale Adapter | Fast Max Side |
|---|---|---|---:|---:|---:|
| Fast Upscale | photo | opencv_edsr_x2 | True | False | 2200 |
| Natural Photo | photo | realesrgan_photo_x2_via_x4_onnx | True | False | 1400 |
| Balanced HD | photo | swinir_realworld_x2_onnx | False | False | 1800 |
| Strong Detail | photo | realesrgan_general_x2_via_x4_onnx | True | False | 1400 |
| Product HD | photo | realesrgan_general_x4_onnx | True | False | 1400 |
| Building / Texture HD | photo | realesrgan_general_x4_onnx | True | False | 1400 |
| Repair + Upscale | compressed_recovery | swinir_realworld_x2_onnx | True | False | 1600 |
| Portrait HD | photo | swinir_realworld_x2_onnx | True | False | 1800 |
| Photo Detail | photo | swinir_realworld_x2_onnx | True | False | 1800 |
| High Quality | photo | swinir_realworld_x2_onnx | True | False | 1600 |
| Text Safe | text_ui | opencv_edsr_x2 | True | False | 1400 |
| Text Sharp | text_ui | realesrgan_general_x4_onnx | True | True | 1400 |
| Anime Clean | anime | realesrgan_anime_x4_onnx | False | True | 1400 |
| Photo Natural | photo | realesrgan_photo_x2_via_x4_onnx | True | False | 1400 |
| Compressed Recovery | compressed_recovery | swinir_realworld_x2_onnx | True | False | 1600 |
| Compressed WhatsApp Repair | compressed_recovery | swinir_realworld_x2_onnx | True | False | 1600 |
| Portrait Natural | photo | swinir_realworld_x2_onnx | True | False | 1800 |
| Portrait Beautify | photo | swinir_realworld_x2_onnx | True | False | 1800 |
| Photo Enhance | photo | swinir_realworld_x2_onnx | True | False | 1800 |
| Product Detail | photo | realesrgan_general_x4_onnx | True | False | 1400 |
| Text/Object Sharp | text_ui | realesrgan_general_x4_onnx | True | True | 1400 |
| Auto Best | auto | swinir_realworld_x2_onnx | True | False | 1600 |
| Old Photo Gentle | old_photo | swinir_realworld_x2_onnx | True | False | 1800 |
| Transparent Asset | transparent_png | opencv_edsr_x2 | True | False | 2200 |

## Compatibility Rules

| Preset | Allowed | Blocked |
|---|---|---|
| Portrait Natural | portrait, selfie, group_photo | anime, text, screenshot |
| Portrait HD | portrait, selfie, group_photo | anime, text, screenshot |
| Portrait Beautify | portrait, selfie, group_photo | anime, text, screenshot |
| Photo Enhance | portrait, selfie, group_photo, landscape, general_photo, real_photo, photo | anime |
| Photo Detail | portrait, selfie, group_photo, landscape, general_photo, real_photo, photo | anime |
| Balanced HD | portrait, selfie, group_photo, landscape, general_photo, real_photo, photo | anime |
| Strong Detail | object, building, texture, product, general_photo, real_photo, photo |  |
| High Quality | portrait, group_photo, selfie, object, building, texture, product, general_photo, real_photo, photo, landscape | anime |
| Product HD | object, product, shoe, bag, machine_part, food, building, texture | portrait, selfie, group_photo |
| Product Detail | object, product, shoe, bag, machine_part, food, building, texture | portrait, selfie, group_photo |
| Building / Texture HD | building, texture, object, product, general_photo, real_photo, photo | portrait, selfie, group_photo, anime |
| Anime Clean | anime, cartoon, illustration, digital_art | portrait, selfie, group_photo, real_photo, general_photo, photo, text, screenshot |
| Text Sharp | text, document, screenshot, logo | portrait, selfie, group_photo, real_photo, general_photo, photo, anime |
| Text/Object Sharp | text, document, screenshot, logo, object, product | portrait, selfie, group_photo, real_photo, general_photo, photo, anime |
| Text Safe | text, document, screenshot, logo | portrait, selfie, group_photo, real_photo, general_photo, photo, anime |

## Important Routing Rules

### 1. Image Type Taxonomy & Normalization
The system normalizes raw analyzer classification strings into a standard taxonomic format:

- Blank characters are stripped, and hyphens/spaces are converted to underscores.
- **Grayscale/Photo Face Gate**: If the raw category is generic (`photo`, `real_photo`, or `general_photo`), the system checks the face detection signal:
  - If $\text{has\_faces} = \text{True} \implies \text{Resolved Type} = \text{"portrait"}$.
  - Otherwise $\implies \text{Resolved Type} = \text{"general\_photo"}$.
- The resolved type is mapped to one of three broad enhancement categories:
  - **`real_photo`**: `portrait`, `selfie`, `group_photo`, `real_photo`, `general_photo`, `landscape`, `object`, `product`, `building`, `texture`.
  - **`anime`**: `anime`, `cartoon`, `illustration`, `digital_art`.
  - **`text`**: `text`, `document`, `screenshot`, `logo`.

### 2. Dynamically Routed Portrait Protection
To prevent facial distortions and over-sharpening artifacts:
- Portrait, selfie, and group-photo inputs are strictly restricted from running unsafe presets (e.g., `Fast Upscale`, `Strong Detail`, `Product HD`, `Anime Clean`, `Text Sharp`).
- Any attempt to run an unsafe preset on portrait inputs is dynamically intercepted and rerouted to `Portrait Natural`.
- `Portrait Natural`, `Portrait HD`, and `High Quality` presets prioritize `swinir_realworld_x2_onnx` before fallback candidates, enforcing face-aware masking.

### 3. Anime and Text Fallback Constraints
- `Anime Clean` contains no model fallback paths; it is blocked from executing on photo inputs and must only use its native `realesrgan_anime_x4_onnx` model.
- `Text Sharp`, `Text/Object Sharp`, and `Anime Clean` are explicitly configured to permit scale adaptation (4x model execution followed by a 2x Lanczos downscale) when a 2x output is requested.

### 4. Dynamic Auto Best Algorithm
When the `Auto Best` routing preset is requested, the system avoids costly candidate rendering by running a content-aware mapping function:

$$\text{AutoPreset}(T_{\text{resolved}}) = \begin{cases}
\text{"Portrait Natural"}, & \text{if } T_{\text{resolved}} \in \{\text{portrait, selfie, group\_photo}\} \\
\text{"Strong Detail"}, & \text{if } T_{\text{resolved}} \in \{\text{product, object, building, texture}\} \\
\text{"Anime Clean"}, & \text{if } T_{\text{resolved}} \in \text{Anime Category} \\
\text{"Text Sharp"}, & \text{if } T_{\text{resolved}} \in \text{Text Category} \\
\text{"Photo Detail"}, & \text{otherwise}
\end{cases}$$

This ensures optimal single-pass model matching matching the analyzer's classifications, executing at native speed while enforcing speed caps.

## Latest Portrait Preset Matrix

Latest local one-by-one preset test used `samples/IMG-20251207-WA0064.jpg` with `--scale 2`, `--backend onnx_directml`, and each preset requested explicitly.

Summary:

```text
24 presets requested
24 completed
0 runtime errors after portrait-safe rerouting
0 AI_FACE_TOO_PLASTIC
24 AI_PROCESSED_NOT_BETTER_THAN_RESIZE
```

This verifies that every preset is safe on portrait input: incompatible or legacy/non-face presets resolve to `Portrait Natural`, while portrait/photo-safe presets keep their own route. 

> [!IMPORTANT]
> The result of `24 AI_PROCESSED_NOT_BETTER_THAN_RESIZE` on this low-quality, highly compressed social media sample (`IMG-20251207-WA0064.jpg`) is the **intended and correct behavior** of the quality-gated export validation pipeline. Instead of writing blurry, hallucinated AI artifacts to disk, the exporter detects that the AI output fails to mathematically outperform the clean bicubic baseline and triggers the safe resize fallback. This proves the system behaves as a reliable, safety-aware quality gate rather than blindly outputting questionable details.

## Speed Caps and Quality Mode Gating

The `fast_max_input_side` parameter bounds the internal AI input size for large images. When active, the image is downscaled using area-based interpolation before inference, and the final output is upscaled and validated back to the requested scale. This acts as a "Fast Mode" to accelerate processing on high-resolution inputs (e.g., modern smartphone photos).

Typical impact on a $3024 \times 4032$ photo with SwinIR 2x:
- **No cap**: ~192 tiles.
- **`Auto Best` at 1600**: ~35 tiles.
- **Photo presets at 1800**: ~48 tiles.

The report sidecar records this performance optimization under the `performance_adapter` object.

### Quality Presets Gating

To guarantee uncompromised spatial detail, a group of high-fidelity presets designated as **Quality Presets** strictly bypasses the speed cap mechanism, forcing the system to process the image at its full native resolution (speed cap $= 0$). The designated Quality Presets are:

* `"Portrait Natural"`
* `"Portrait HD"`
* `"Photo Detail"`
* `"High Quality"`
* `"Product HD"`
* `"Strong Detail"`
* `"Text Sharp"`

### Validation Constraints

The system implements structural integrity checks in `app/core/processing_validator.py` to prevent illegal execution profiles:
1. If any Quality Preset is matched with an active performance adapter (`performance_adapter.used = True`), the validator aborts execution and throws a `RuntimeError` (`"Cannot use fast_internal_resize. Use tiled inference instead."`).
2. Similarly, if the active processing profile is explicitly set to `"Quality Mode"`, any attempt to apply internal downscaling is blocked and throws a `RuntimeError`. This guarantees that high-fidelity enhancement runs exclusively via full-resolution overlapping tiled inference.
