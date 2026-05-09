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
| High Quality | photo | swinir_realworld_x2_onnx | True | False | 1800 |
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

- `Anime Clean` must not be used on real photos.
- `Anime Clean` has no model fallback and may only use its native anime model.
- `Text Sharp`, `Text/Object Sharp`, and `Anime Clean` may use the 4x to 2x scale adapter when allowed by routing.
- Normal photo models do not use scale adapter unless explicitly configured.
- `Balanced HD` currently has `allow_model_fallback: false`.
- Portrait, selfie, and group-photo inputs default to `Portrait Natural`.
- Unsafe portrait requests such as `Fast Upscale`, `Natural Photo`, `Strong Detail`, `Product HD`, `Building / Texture HD`, `Repair + Upscale`, `Product Detail`, `Anime Clean`, `Text Sharp`, `Text Safe`, `Text/Object Sharp`, `Photo Natural`, `Compressed Recovery`, `Compressed WhatsApp Repair`, `Old Photo Gentle`, and `Transparent Asset` are rerouted to `Portrait Natural`.
- `Portrait Natural`, `Portrait HD`, and `High Quality` use `swinir_realworld_x2_onnx` first; RealESRGAN General is reserved for non-face detail or late fallback.
- `Auto Best` is intentionally fast: it performs analyzer-based preset resolution and uses a bounded internal input size instead of running every candidate preset on the full image.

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

This verifies that every preset is safe on portrait input: incompatible or legacy/non-face presets resolve to `Portrait Natural`, while portrait/photo-safe presets keep their own route. The sample still does not beat bicubic resize, so no preset is publishable as true enhancement for that portrait.

## Speed Caps

`fast_max_input_side` bounds the internal AI input size for large images. The final output is resized back to the requested scale and validated. This is meant to keep large phone photos from taking too long.

Typical impact on a 3024 x 4032 photo with SwinIR 2x:

- No cap: about 192 tiles.
- `Auto Best` at 1600: about 35 tiles.
- Photo presets at 1800: about 48 tiles.

The report includes `performance_adapter` when this path is used.
