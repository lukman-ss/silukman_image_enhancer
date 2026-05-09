r"""Validate a real ONNX super-resolution model on DirectML or CPU.

Examples:
    python tools/validate_directml_model.py --model-id realesrgan_photo_x2_onnx
    python tools/validate_directml_model.py --model C:\models\realesrgan.onnx --scale 2
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.model_registry import get_model_specs, resolve_model_path  # noqa: E402
from inference.onnx_cpu import OnnxCpuBackend  # noqa: E402
from inference.onnx_directml import OnnxDirectMLBackend  # noqa: E402


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Validate ONNX SR model loading, provider selection, tensor IO, and one warmup inference."
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--model-id", help="Model id from models/model_registry.json")
    source.add_argument("--model", help="Direct path to a .onnx model")
    parser.add_argument("--backend", choices=("directml", "cpu"), default="directml")
    parser.add_argument("--scale", type=int, default=2)
    parser.add_argument("--tile-size", type=int, default=64)
    parser.add_argument("--tile-pad-multiple", type=int, default=16)
    parser.add_argument(
        "--allow-cpu-fallback",
        action="store_true",
        help="When backend=directml, retry the same ONNX model on CPU if DirectML initialization fails.",
    )
    return parser.parse_args()


def _config_from_args(args: argparse.Namespace) -> tuple[str, dict]:
    if args.model_id:
        specs = get_model_specs()
        if args.model_id not in specs:
            available = ", ".join(sorted(specs))
            raise SystemExit(f"Unknown model id '{args.model_id}'. Available: {available}")
        spec = specs[args.model_id]
        model_path = resolve_model_path(spec.path)
        config = spec.to_config("onnx_directml" if args.backend == "directml" else "onnx_cpu")
    else:
        model_path = str(Path(args.model).expanduser().resolve())
        config = {
            "model_id": Path(model_path).stem,
            "name": Path(model_path).name,
            "path": model_path,
            "backend": "onnx_directml" if args.backend == "directml" else "onnx_cpu",
            "scale": args.scale,
            "algorithm": "custom_onnx",
            "model_type": "super_resolution",
            "input_type": "photo",
            "supports_face": False,
            "is_real_enhancer": True,
            "fallback": False,
            "input_layout": "nchw",
            "output_layout": "auto",
            "channel_order": "rgb",
            "tile_pad_multiple": args.tile_pad_multiple,
            "preferred_tile_size": args.tile_size,
            "validate_warmup": True,
        }

    config["scale"] = int(config.get("scale") or args.scale)
    config["tile_pad_multiple"] = int(config.get("tile_pad_multiple") or args.tile_pad_multiple)
    config["preferred_tile_size"] = int(config.get("preferred_tile_size") or args.tile_size)
    config["allow_cpu_fallback"] = bool(args.allow_cpu_fallback)
    config["validate_warmup"] = True
    return model_path, config


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    args = _parse_args()
    model_path, config = _config_from_args(args)
    path = Path(model_path)
    if not path.exists():
        print(json.dumps({
            "status": "failed_model_missing",
            "model_path": str(path),
            "reason": "AI model file not found",
        }, indent=2))
        return 2

    backend = OnnxDirectMLBackend() if args.backend == "directml" else OnnxCpuBackend()
    try:
        backend.initialize(str(path), config)
        tile = np.zeros((args.tile_size, args.tile_size, 3), dtype=np.float32)
        output = backend.run(tile)
    except Exception as exc:  # noqa: BLE001
        print(json.dumps({
            "status": "failed_backend_error",
            "model_path": str(path),
            "backend": args.backend,
            "reason": f"{type(exc).__name__}: {exc}",
        }, indent=2))
        return 3

    print(json.dumps({
        "status": "ok",
        "model_path": str(path),
        "backend": backend.backend_type,
        "provider_used": backend.provider_used,
        "model_type": backend.model_type,
        "is_real_enhancer": backend.is_real_enhancer,
        "fallback_used": backend.fallback_used,
        "input_tile": [args.tile_size, args.tile_size, 3],
        "output_tile": list(output.shape),
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
