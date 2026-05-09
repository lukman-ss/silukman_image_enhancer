"""Download or import optional real ONNX super-resolution models."""
from __future__ import annotations

import argparse
import shutil
import tempfile
import urllib.request
import zipfile
from pathlib import Path


MODELS_DIR = Path("models")

MODEL_CATALOG = {
    "realesrgan_x4plus_onnx": {
        "name": "Real-ESRGAN x4plus ONNX float",
        "registry_id": "realesrgan_photo_x4_onnx",
        "url": "https://qaihub-public-assets.s3.us-west-2.amazonaws.com/qai-hub-models/models/real_esrgan_x4plus/releases/v0.49.1/real_esrgan_x4plus-onnx-float.zip",
        "filename": "realesrgan_x4plus.onnx",
        "description": "Photo/general 4x super-resolution ONNX model.",
    },
}


def _download_file(url: str, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)

    def progress_hook(count: int, block_size: int, total_size: int) -> None:
        if total_size <= 0:
            return
        percent = min(100, int(count * block_size * 100 / total_size))
        print(f"\rProgress: {percent:3d}%", end="", flush=True)

    urllib.request.urlretrieve(url, output_path, progress_hook)
    print()


def _copy_onnx_family(source_onnx: Path, target_onnx: Path) -> None:
    """Copy ONNX plus possible external-data siblings into models/."""
    target_onnx.parent.mkdir(parents=True, exist_ok=True)
    for item in source_onnx.parent.iterdir():
        if item.is_file():
            shutil.copy2(item, target_onnx.parent / item.name)
    copied = target_onnx.parent / source_onnx.name
    if copied != target_onnx:
        copied.replace(target_onnx)


def _install_zip_model(model_key: str) -> Path:
    meta = MODEL_CATALOG[model_key]
    target = MODELS_DIR / meta["filename"]
    if target.exists():
        print(f"Already installed: {target}")
        return target

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        archive_path = tmp_dir / f"{model_key}.zip"
        print(f"Downloading {meta['name']}")
        print(f"URL: {meta['url']}")
        _download_file(meta["url"], archive_path)

        extract_dir = tmp_dir / "extract"
        extract_dir.mkdir()
        with zipfile.ZipFile(archive_path) as zf:
            zf.extractall(extract_dir)

        onnx_files = sorted(extract_dir.rglob("*.onnx"), key=lambda p: p.stat().st_size, reverse=True)
        if not onnx_files:
            raise RuntimeError("Downloaded archive did not contain an .onnx file")

        _copy_onnx_family(onnx_files[0], target)
        print(f"Installed: {target}")
        return target


def _import_onnx(source: Path, target_name: str) -> Path:
    if not source.exists():
        raise FileNotFoundError(f"ONNX source not found: {source}")
    if source.suffix.lower() != ".onnx":
        raise ValueError(f"Expected .onnx file, got: {source}")
    target = MODELS_DIR / target_name
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, target)
    print(f"Imported: {source} -> {target}")
    return target


def _list_models() -> None:
    print("Optional ONNX model catalog:")
    for key, meta in MODEL_CATALOG.items():
        target = MODELS_DIR / meta["filename"]
        status = "installed" if target.exists() else "missing"
        print(f"- {key}: {meta['name']} [{status}]")
        print(f"  Registry id: {meta['registry_id']}")
        print(f"  Target: {target}")
        print(f"  {meta['description']}")


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--list", action="store_true", help="List known optional ONNX models.")
    parser.add_argument("--download", choices=sorted(MODEL_CATALOG), help="Download a known ONNX model.")
    parser.add_argument("--import-onnx", help="Copy a local .onnx file into models/.")
    parser.add_argument(
        "--target-name",
        default="realesrgan_x2plus.onnx",
        help="Target filename under models/ for --import-onnx.",
    )
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    MODELS_DIR.mkdir(exist_ok=True)

    if args.list or (not args.download and not args.import_onnx):
        _list_models()
        if not args.download and not args.import_onnx:
            print()
            print("Examples:")
            print("  python download_models.py --download realesrgan_x4plus_onnx")
            print("  python download_models.py --import-onnx C:\\path\\model.onnx --target-name realesrgan_x2plus.onnx")
        return 0

    if args.download:
        _install_zip_model(args.download)
    if args.import_onnx:
        _import_onnx(Path(args.import_onnx).expanduser().resolve(), args.target_name)

    print()
    print("Validate DirectML load with:")
    print("  python tools\\validate_directml_model.py --model-id realesrgan_photo_x4_onnx")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
