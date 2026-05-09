"""Utilities for ONNX Runtime super-resolution backends.

This module keeps the DirectML and CPU ONNX backends aligned: both validate
model IO, prepare image tiles in the expected tensor layout, crop padded output,
and optionally run a tiny warmup inference so backend/model failures happen
before the batch starts doing real work.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass
class OnnxSRRuntime:
    input_name: str = ""
    output_names: list[str] | None = None
    input_shape: tuple[Any, ...] = ()
    output_shape: tuple[Any, ...] = ()
    input_type: str = "tensor(float)"
    scale: int = 2
    requested_scale: int = 2
    pre_downscale: float = 1.0
    tile_pad_multiple: int = 1
    preferred_tile_size: int = 512
    input_layout: str = "nchw"
    output_layout: str = "auto"
    channel_order: str = "rgb"
    fixed_height: int | None = None
    fixed_width: int | None = None
    scale_adapter_used: bool = False
    downscale_method: str = "lanczos"


def _shape_tuple(value: Any) -> tuple[Any, ...]:
    if isinstance(value, (list, tuple)):
        return tuple(value)
    return ()


def _positive_int(value: Any) -> int | None:
    return int(value) if isinstance(value, int) and value > 0 else None


def _layout_spatial_indices(layout: str) -> tuple[int, int]:
    return (1, 2) if layout.lower() == "nhwc" else (2, 3)


def create_onnx_sr_runtime(session: Any, config: dict, logger: Any) -> OnnxSRRuntime:
    """Validate ONNX Runtime session metadata and return preprocessing config.

    Real ONNX Runtime sessions expose input/output metadata as lists. Unit-test
    mocks may not, so strict metadata validation is skipped for non-list values
    while real sessions are validated.
    """
    runtime = OnnxSRRuntime(
        scale=max(1, int(config.get("scale") or 2)),
        requested_scale=max(1, int(config.get("output_scale") or config.get("scale") or 2)),
        pre_downscale=float(config.get("pre_downscale") or 1.0),
        tile_pad_multiple=max(1, int(config.get("tile_pad_multiple") or 1)),
        preferred_tile_size=max(16, int(config.get("preferred_tile_size") or 512)),
        input_layout=str(config.get("input_layout") or "nchw").lower(),
        output_layout=str(config.get("output_layout") or "auto").lower(),
        channel_order=str(config.get("channel_order") or "rgb").lower(),
    )
    adapter = config.get("scale_adapter") or {}
    if isinstance(adapter, dict):
        runtime.scale_adapter_used = bool(adapter.get("used", False))
        runtime.downscale_method = str(adapter.get("downscale_method") or "lanczos")

    inputs_raw = session.get_inputs()
    outputs_raw = session.get_outputs()
    if not isinstance(inputs_raw, (list, tuple)) or not isinstance(outputs_raw, (list, tuple)):
        logger.debug("[ONNX] Session metadata unavailable; skipping strict IO validation.")
        return runtime

    if len(inputs_raw) != 1:
        raise RuntimeError(f"ONNX model must expose exactly one input tensor, found {len(inputs_raw)}")
    if len(outputs_raw) < 1:
        raise RuntimeError("ONNX model must expose at least one output tensor")

    input_meta = inputs_raw[0]
    output_meta = outputs_raw[0]
    runtime.input_name = str(getattr(input_meta, "name", "") or "")
    runtime.output_names = [str(getattr(output_meta, "name", "") or "")]
    runtime.input_shape = _shape_tuple(getattr(input_meta, "shape", ()))
    runtime.output_shape = _shape_tuple(getattr(output_meta, "shape", ()))
    runtime.input_type = str(getattr(input_meta, "type", "") or "tensor(float)")

    if "float" not in runtime.input_type:
        raise RuntimeError(
            f"ONNX model input type must be floating point, found {runtime.input_type}"
        )
    if len(runtime.input_shape) not in (0, 4):
        raise RuntimeError(
            f"ONNX model input must be 4D NCHW/NHWC tensor, found shape {runtime.input_shape}"
        )
    if len(runtime.output_shape) not in (0, 4):
        raise RuntimeError(
            f"ONNX model output must be 4D NCHW/NHWC tensor, found shape {runtime.output_shape}"
        )

    if len(runtime.input_shape) == 4:
        h_idx, w_idx = _layout_spatial_indices(runtime.input_layout)
        runtime.fixed_height = _positive_int(runtime.input_shape[h_idx])
        runtime.fixed_width = _positive_int(runtime.input_shape[w_idx])

    if (
        len(runtime.input_shape) == 4
        and len(runtime.output_shape) == 4
        and runtime.fixed_height
        and runtime.fixed_width
    ):
        out_h_idx, out_w_idx = _layout_spatial_indices(
            "nhwc" if runtime.output_layout == "nhwc" else "nchw"
        )
        out_h = _positive_int(runtime.output_shape[out_h_idx])
        out_w = _positive_int(runtime.output_shape[out_w_idx])
        if out_h and out_w:
            inferred_h = max(1, round(out_h / runtime.fixed_height))
            inferred_w = max(1, round(out_w / runtime.fixed_width))
            if inferred_h == inferred_w:
                runtime.scale = inferred_h

    logger.info("[ONNX] Input tensor: name=%s shape=%s type=%s", runtime.input_name, runtime.input_shape, runtime.input_type)
    logger.info("[ONNX] Output tensor: shape=%s", runtime.output_shape)
    logger.info(
        "[ONNX] Runtime config: layout=%s output_layout=%s scale=%sx pad_multiple=%s preferred_tile=%s",
        runtime.input_layout,
        runtime.output_layout,
        runtime.requested_scale,
        runtime.tile_pad_multiple,
        runtime.preferred_tile_size,
    )
    return runtime


def _pad_to_runtime_shape(image: np.ndarray, runtime: OnnxSRRuntime) -> tuple[np.ndarray, int, int]:
    h, w = image.shape[:2]
    target_h = h
    target_w = w

    if runtime.fixed_height is not None and runtime.fixed_width is not None:
        if h > runtime.fixed_height or w > runtime.fixed_width:
            raise RuntimeError(
                "ONNX model has fixed input shape "
                f"{runtime.fixed_width}x{runtime.fixed_height}, "
                f"but received tile {w}x{h}. Reduce tile size or use a dynamic ONNX model."
            )
        target_h = runtime.fixed_height
        target_w = runtime.fixed_width
    elif runtime.tile_pad_multiple > 1:
        multiple = runtime.tile_pad_multiple
        target_h = ((h + multiple - 1) // multiple) * multiple
        target_w = ((w + multiple - 1) // multiple) * multiple

    if target_h == h and target_w == w:
        return image, h, w

    pad_h = target_h - h
    pad_w = target_w - w
    padded = np.pad(
        image,
        ((0, pad_h), (0, pad_w), (0, 0)),
        mode="edge",
    )
    return padded.astype(np.float32, copy=False), h, w


def _resize_float_image(image: np.ndarray, scale: float) -> np.ndarray:
    if scale == 1.0:
        return image

    h, w = image.shape[:2]
    target_h = max(1, int(round(h * scale)))
    target_w = max(1, int(round(w * scale)))
    if target_h == h and target_w == w:
        return image

    try:
        import cv2

        interpolation = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
        resized = cv2.resize(image, (target_w, target_h), interpolation=interpolation)
        if resized.ndim == 2:
            resized = resized[:, :, np.newaxis]
        return resized.astype(np.float32, copy=False)
    except Exception:  # noqa: BLE001
        y_idx = np.clip((np.arange(target_h) / scale).astype(int), 0, h - 1)
        x_idx = np.clip((np.arange(target_w) / scale).astype(int), 0, w - 1)
        return image[y_idx[:, None], x_idx].astype(np.float32, copy=False)


def _resize_to_shape(image: np.ndarray, target_h: int, target_w: int, method: str = "lanczos") -> np.ndarray:
    if image.shape[:2] == (target_h, target_w):
        return image.astype(np.float32, copy=False)
    try:
        import cv2

        interpolation = cv2.INTER_LANCZOS4 if method == "lanczos" else cv2.INTER_AREA
        resized = cv2.resize(image, (target_w, target_h), interpolation=interpolation)
        if resized.ndim == 2:
            resized = resized[:, :, np.newaxis]
        return resized.astype(np.float32, copy=False)
    except Exception:  # noqa: BLE001
        scale_y = image.shape[0] / target_h
        scale_x = image.shape[1] / target_w
        y_idx = np.clip((np.arange(target_h) * scale_y).astype(int), 0, image.shape[0] - 1)
        x_idx = np.clip((np.arange(target_w) * scale_x).astype(int), 0, image.shape[1] - 1)
        return image[y_idx[:, None], x_idx].astype(np.float32, copy=False)


def prepare_onnx_sr_input(input_array: np.ndarray, runtime: OnnxSRRuntime) -> tuple[np.ndarray, int, int]:
    if not isinstance(input_array, np.ndarray):
        raise TypeError("ONNX backend input must be a numpy array")
    if input_array.ndim != 3:
        raise ValueError(f"ONNX backend input must be HWC, got shape {input_array.shape}")
    if input_array.shape[2] not in (1, 3):
        raise ValueError(f"ONNX backend supports 1 or 3 channels, got {input_array.shape[2]}")

    image = np.clip(input_array.astype(np.float32, copy=False), 0.0, 1.0)
    if image.shape[2] == 1:
        image = np.repeat(image, 3, axis=2)
    if runtime.channel_order == "bgr":
        image = image[:, :, ::-1]

    source_h, source_w = image.shape[:2]
    image = _resize_float_image(image, runtime.pre_downscale)
    padded, original_h, original_w = _pad_to_runtime_shape(image, runtime)
    if runtime.input_layout == "nhwc":
        tensor = padded[np.newaxis, ...]
    else:
        tensor = padded.transpose(2, 0, 1)[np.newaxis, ...]

    dtype = np.float16 if runtime.input_type == "tensor(float16)" else np.float32
    return tensor.astype(dtype, copy=False), source_h, source_w


def _to_hwc(output: np.ndarray, runtime: OnnxSRRuntime) -> np.ndarray:
    if output.ndim == 4:
        output = output[0]

    if output.ndim != 3:
        raise RuntimeError(f"ONNX model output must be 3D/4D tensor, got shape {output.shape}")

    if runtime.output_layout == "nhwc":
        hwc = output
    elif runtime.output_layout == "nchw":
        hwc = output.transpose(1, 2, 0)
    elif output.shape[0] in (1, 3, 4):
        hwc = output.transpose(1, 2, 0)
    elif output.shape[-1] in (1, 3, 4):
        hwc = output
    else:
        raise RuntimeError(f"Cannot infer ONNX output layout from shape {output.shape}")

    if hwc.shape[2] == 1:
        hwc = np.repeat(hwc, 3, axis=2)
    if hwc.shape[2] > 3:
        hwc = hwc[:, :, :3]
    if runtime.channel_order == "bgr":
        hwc = hwc[:, :, ::-1]
    return hwc


def run_onnx_sr(session: Any, runtime: OnnxSRRuntime, input_array: np.ndarray) -> np.ndarray:
    tensor, original_h, original_w = prepare_onnx_sr_input(input_array, runtime)
    input_name = runtime.input_name or session.get_inputs()[0].name
    output_names = runtime.output_names if runtime.output_names else None

    outputs = session.run(output_names, {input_name: tensor})
    result = _to_hwc(np.asarray(outputs[0]), runtime)

    target_h = int(round(original_h * runtime.requested_scale))
    target_w = int(round(original_w * runtime.requested_scale))
    if runtime.scale_adapter_used and (
        result.shape[0] != target_h or result.shape[1] != target_w
    ):
        result = _resize_to_shape(result, target_h, target_w, runtime.downscale_method)
    elif result.shape[0] >= target_h and result.shape[1] >= target_w:
        result = result[:target_h, :target_w, :]

    result = np.nan_to_num(result.astype(np.float32, copy=False), nan=0.0, posinf=1.0, neginf=0.0)
    return np.clip(result, 0.0, 1.0).astype(np.float32, copy=False)


def warmup_onnx_sr_session(session: Any, runtime: OnnxSRRuntime, logger: Any) -> None:
    """Run one tiny inference to force provider/model errors to surface early."""
    if not runtime.input_name:
        logger.debug("[ONNX] Warmup skipped; no validated input name.")
        return

    if runtime.fixed_height and runtime.fixed_width:
        h = runtime.fixed_height
        w = runtime.fixed_width
    else:
        tile = min(runtime.preferred_tile_size, 64)
        multiple = max(1, runtime.tile_pad_multiple)
        h = ((tile + multiple - 1) // multiple) * multiple
        w = h

    dummy = np.zeros((h, w, 3), dtype=np.float32)
    _ = run_onnx_sr(session, runtime, dummy)
    logger.info("[ONNX] Warmup inference: true (%sx%s)", w, h)
