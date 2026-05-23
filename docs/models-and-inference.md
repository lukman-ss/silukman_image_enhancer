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

The module `inference/onnx_sr.py` orchestrates the preprocessing and postprocessing tensor pipelines to ensure strict compatibility with the ONNX Runtime execution provider APIs.

### Tensor Preprocessing Pipeline

For each input image tile, the preprocessing pipeline performs the following sequence of transformations before GPU execution:

1. **Normalization**: The input HWC numpy array is cast to float32 and normalized from the $[0, 255]$ integer range to the $[0.0, 1.0]$ floating-point range.
2. **Channel Expansion**: Grayscale (single-channel) inputs are replicated across the channel axis to yield standard 3-channel RGB tensors.
3. **Color-Space Conversion**: If the target model manifest specifies a BGR channel order (e.g., standard Real-ESRGAN models), channels are transposed from RGB to BGR:
   $$I_{\text{BGR}}(x,y) = I_{\text{RGB}}(x,y)[:, :, [2, 1, 0]]$$
4. **Pre-downscaling**: If the model manifest specifies a `pre_downscale` factor (e.g., $0.5$ for models running $2\times$ via a native $4\times$ checkpoint), the spatial resolution is downscaled using area-based interpolation to minimize GPU memory consumption:
   $$[H_{\text{down}}, W_{\text{down}}] = \text{round}([H \cdot \lambda_{\text{down}}, W \cdot \lambda_{\text{down}}])$$
5. **Edge Padding**: Tensors are padded at the right and bottom boundaries using edge-pixel replication (mode `edge`) to satisfy:
   - Fixed shape requirements of non-dynamic models ($H_{\text{fixed}} \times W_{\text{fixed}}$).
   - Spatial divisibility rules (e.g., $\text{height} \equiv 0 \pmod 8$ for SwinIR, or $\equiv 0 \pmod{16}$ for Real-ESRGAN).
6. **Layout Transposition**: The HWC layout is transposed to NCHW layout for models expecting planar inputs:
   $$\text{Shape}(T) = [1, C, H, W]$$
7. **Precision Cast**: The tensor is cast to the session's required data type (typically float32, or float16 for optimized DirectML fp16 sessions).

### Tensor Postprocessing Pipeline

Upon completing the ONNX session forward pass, the raw output tensor undergoes post-processing to restore the standard image representation:

1. **Batch Squeeze**: The batch dimension of the 4D output tensor is squeezed to yield a 3D HWC/CHW tensor.
2. **Layout Transposition**: Planar outputs (nchw) are transposed back to standard interleaved format (hwc):
   $$\text{Shape}(I_{\text{out}}) = [H_{\text{out}}, W_{\text{out}}, C_{\text{out}}]$$
3. **Color-Space Restoration**: Tensors matching BGR configuration are transposed back to standard RGB.
4. **Scale Adaptation & Cropping**:
   - If the scale adapter is active (`scale_adapter_used = True`), the upscaled result is resized to the user-requested target scale factor using Lanczos4 interpolation.
   - Otherwise, the tensor is sliced (cropped) at $[0:H_{\text{original}} \cdot \text{scale}, 0:W_{\text{original}} \cdot \text{scale}]$ to remove the edge padding added during preprocessing.
5. **Extreme Value Gating**: NaN values are replaced with $0.0$, and positive/negative infinities are clipped. The output array is clamped to the absolute $[0.0, 1.0]$ range.

### Session Warmup Validation

To prevent runtime failures during active queue batches, the system executes a tiny warmup inference with a zero-initialized dummy tensor of shape $[1, C, H_{\text{warm}}, W_{\text{warm}}]$ immediately after provider initialization. This forces DLL bindings, execution providers, and memory allocations to surface and validate compatibility early.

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
