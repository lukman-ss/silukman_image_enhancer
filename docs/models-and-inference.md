# Models and Inference

Model metadata is centralized in `app/config/models_manifest.json`. Model selection is handled by `app/model_resolver.py`, then executed through an `inference` backend.

## Model Manifest

| Model ID | Scale | Backend | Type | Algorithm | Tile | Required |
|---|---:|---|---|---|---:|---:|
| swinir_realworld_x2_onnx | 2 | onnx_directml, onnx_cuda, onnx_cpu | super_resolution | swinir | 256 | True |
| realesrgan_general_x2_via_x4_onnx | 2 | onnx_directml, onnx_cuda, onnx_cpu | super_resolution | realesrgan_general | 192 | True |
| realesrgan_general_x4_onnx | 4 | onnx_directml, onnx_cuda, onnx_cpu | super_resolution | realesrgan_general | 96 | False |
| realesrgan_photo_x2_via_x4_onnx | 2 | onnx_directml, onnx_cuda, onnx_cpu | super_resolution | realesrgan | 192 | True |
| realesrgan_anime_x4_onnx | 4 | onnx_directml, onnx_cuda, onnx_cpu | super_resolution | realesrgan_anime | 128 | False |
| opencv_edsr_x2 | 2 | opencv_sr | super_resolution | edsr |  | False |
| opencv_edsr_x4 | 4 | opencv_sr | super_resolution | edsr |  | False |
| opencv_fast_x2 | 2 | opencv_sr | resize | lanczos |  | False |
| opencv_fast_x4 | 4 | opencv_sr | resize | lanczos |  | False |
| directml_resize_fallback_x2 | 2 | onnx_directml, onnx_cpu | resize | resize_linear |  | False |
| directml_resize_fallback_x4 | 4 | onnx_directml, onnx_cpu | resize | resize_linear |  | False |

## Backend Contract

All backends implement `inference/base.py`:

- `initialize(model_path, config)`
- `run(input_array)`
- `unload()`
- `is_available()`
- `backend_type`

The pipeline only depends on this interface.

## Backend Implementations

- `OnnxDirectMLBackend`: DirectML provider for Windows GPU inference.
- `OnnxCpuBackend`: CPU provider fallback for ONNX Runtime.
- `OpenCVSRBackend`: OpenCV DNN Super Resolution backend for `.pb` EDSR models.
- `PytorchCudaBackend`: PyTorch CUDA backend.
- `BackendRegistry`: backend detection, format validation, lazy loading, and cache.

## ONNX Super-Resolution Runtime

`inference/onnx_sr.py` owns shared ONNX tensor behavior:

- Layout conversion between HWC and model input layout.
- Output conversion back to RGB float32.
- Warmup validation.
- Scale adapter resizing when native model scale and requested scale differ.

## Fallback Policy

Fallback is intentionally visible:

- `fallback_used`: resize/runtime fallback was used.
- `model_fallback_used`: requested preset model was replaced by another real model.
- `model_requested`: model the preset asked for.
- `model_actual`: model actually used.
- `model_fallback_reason`: why the model changed.
- `missing_models`: missing candidates discovered during routing.

Strict AI mode blocks resize fallback for real AI enhancement jobs.

Portrait presets now prefer portrait-safe models:

- `Portrait Natural`: `swinir_realworld_x2_onnx`, then `realesrgan_photo_x2_via_x4_onnx`.
- `Portrait HD`: `swinir_realworld_x2_onnx`, then photo RealESRGAN, then general RealESRGAN as a late fallback.
- `High Quality`: `swinir_realworld_x2_onnx`, then photo RealESRGAN, then general RealESRGAN as a late fallback.

`realesrgan_general_x2_via_x4_onnx` remains the primary route for `Strong Detail` and other non-face texture/detail presets.

## Scale Adapter

A scale adapter is allowed only when the preset permits it. Current intended use:

- `Anime Clean`: native 4x model can produce requested 2x by running 4x then downscaling with Lanczos.
- `Text Sharp` and `Text/Object Sharp`: same adapter path for text/object use cases.

Report field:

```json
{
  "scale_adapter": {
    "used": true,
    "model_native_scale": 4,
    "requested_scale": 2,
    "final_scale": 2,
    "downscale_method": "lanczos"
  }
}
```

## Model Setup Commands

Download required models:

```powershell
python app/scripts/download_models.py --required-only
```

Force redownload:

```powershell
python app/scripts/download_models.py --force
```

Validate a DirectML model:

```powershell
python tools/validate_directml_model.py
```
