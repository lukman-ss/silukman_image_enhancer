"""Download and validate AI enhancer models from app/config/models_manifest.json."""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import tempfile
import time
import urllib.request
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from app.model_manifest import (  # noqa: E402
    MANIFEST_PATH,
    PROJECT_ROOT,
    load_model_records,
    resolve_manifest_path,
    sha256_file,
    validate_model_record,
)


def _copy_legacy_model(model_name: str, model_config: dict) -> bool:
    model_path = resolve_manifest_path(str(model_config["path"]))
    copied = False
    for legacy in model_config.get("legacy_paths") or []:
        legacy_path = resolve_manifest_path(str(legacy))
        if legacy_path.exists():
            model_path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(legacy_path, model_path)
            print(f"[legacy] {model_name}: copied {legacy_path} -> {model_path}")
            copied = True
            break

    for legacy_external in model_config.get("legacy_external_files") or []:
        source = resolve_manifest_path(str(legacy_external))
        if source.exists():
            target = model_path.parent / source.name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target)
            print(f"[legacy] {model_name}: copied external {source.name}")
            copied = True

    return copied


def _copy_zip_payload(archive_path: Path, model_path: Path) -> None:
    with tempfile.TemporaryDirectory() as tmp:
        extract_dir = Path(tmp) / "extract"
        extract_dir.mkdir(parents=True)
        with zipfile.ZipFile(archive_path) as zf:
            zf.extractall(extract_dir)

        onnx_files = sorted(extract_dir.rglob("*.onnx"), key=lambda item: item.stat().st_size, reverse=True)
        if not onnx_files:
            raise RuntimeError("Downloaded archive did not contain an .onnx file")

        model_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(onnx_files[0], model_path)

        for item in onnx_files[0].parent.iterdir():
            if item.is_file() and item != onnx_files[0]:
                shutil.copy2(item, model_path.parent / item.name)


def download_file(url: str, output_path: Path, retries: int = 3, timeout: int = 60) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = output_path.with_suffix(output_path.suffix + ".tmp")
    last_error: Exception | None = None

    for attempt in range(1, retries + 1):
        try:
            print(f"[download] Attempt {attempt}/{retries}: {url}")
            with urllib.request.urlopen(url, timeout=timeout) as response:
                with temp_path.open("wb") as file:
                    while True:
                        chunk = response.read(1024 * 1024)
                        if not chunk:
                            break
                        file.write(chunk)

            if url.lower().split("?")[0].endswith(".zip"):
                _copy_zip_payload(temp_path, output_path)
                temp_path.unlink(missing_ok=True)
            else:
                temp_path.replace(output_path)

            print(f"[download] Saved: {output_path}")
            return
        except Exception as exc:  # noqa: BLE001
            last_error = exc
            print(f"[download] Failed attempt {attempt}: {exc}")
            temp_path.unlink(missing_ok=True)
            time.sleep(2)

    raise RuntimeError(f"Download failed after {retries} attempts: {last_error}")


def validate_model(model_name: str, model_config: dict) -> bool:
    validation = validate_model_record(model_name, model_config)
    if validation.valid:
        print(f"[ok] {model_name}: {validation.path}")
        return True
    if validation.exists:
        print(f"[invalid] {model_name}: {validation.reason}")
    else:
        print(f"[missing] {model_name}: {validation.path}")
    return False


def main() -> int:
    parser = argparse.ArgumentParser(description="Download required AI enhancer models.")
    parser.add_argument("--force", action="store_true", help="Redownload existing models.")
    parser.add_argument("--required-only", action="store_true", help="Download required models only.")
    parser.add_argument("--retries", type=int, default=3, help="Download retry count.")
    args = parser.parse_args()

    if not MANIFEST_PATH.exists():
        print(f"[error] Manifest not found: {MANIFEST_PATH}")
        return 1

    models = load_model_records()
    if not models:
        print("[error] No models found in manifest.")
        return 1

    failed_required: list[str] = []
    downloaded: list[str] = []
    skipped: list[str] = []
    migrated: list[str] = []

    for model_name, model_config in models.items():
        is_required = bool(model_config.get("required", False))
        if args.required_only and not is_required:
            skipped.append(model_name)
            continue

        model_path = resolve_manifest_path(str(model_config.get("path") or ""))
        url = str(model_config.get("url") or "")

        if args.force and model_path.exists() and model_path.is_file():
            print(f"[force] Removing existing model: {model_path}")
            model_path.unlink()

        if validate_model(model_name, model_config) and not args.force:
            skipped.append(model_name)
            continue

        if not args.force and _copy_legacy_model(model_name, model_config):
            if validate_model(model_name, model_config):
                migrated.append(model_name)
                continue

        if not url or url.startswith("PUT_"):
            print(f"[error] Missing valid URL for model: {model_name}")
            if is_required:
                failed_required.append(model_name)
            continue

        try:
            download_file(url, model_path, retries=args.retries)
            validation = validate_model_record(model_name, model_config)
            if validation.valid:
                downloaded.append(model_name)
            else:
                print(f"[invalid] {model_name}: {validation.reason}")
                if is_required:
                    failed_required.append(model_name)
        except Exception as exc:  # noqa: BLE001
            print(f"[error] Failed to download {model_name}: {exc}")
            if is_required:
                failed_required.append(model_name)

    print("\n=== Model Download Summary ===")
    print(f"Downloaded: {downloaded}")
    print(f"Migrated: {migrated}")
    print(f"Skipped: {skipped}")
    print(f"Failed required: {failed_required}")

    if failed_required:
        print("\n[fatal] Required models are missing or invalid.")
        return 1

    print("\n[success] All required models are available.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
