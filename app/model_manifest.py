"""Model manifest loading, validation, and startup readiness helpers."""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any


def _project_root() -> Path:
    """Return the project root, handling both normal and PyInstaller frozen execution.

    When frozen:
    - sys._MEIPASS  → temp extraction dir (bundled .py/.so files, config, etc.)
    - sys.executable → the actual EXE path, e.g. dist/ImageEnchanter.exe
    Model files are bundled inside the EXE and extracted under _MEIPASS, so
    manifest paths resolve from that extraction directory at runtime.
    """
    import sys as _sys
    if getattr(_sys, "frozen", False) and hasattr(_sys, "_MEIPASS"):
        return Path(_sys._MEIPASS)
    return Path(__file__).resolve().parent.parent


def _meipass_root() -> Path | None:
    """Return sys._MEIPASS when frozen, else None."""
    import sys as _sys
    if getattr(_sys, "frozen", False) and hasattr(_sys, "_MEIPASS"):
        return Path(_sys._MEIPASS)
    return None


PROJECT_ROOT = _project_root()
# The manifest is bundled inside _MEIPASS when frozen, but lives at
# <project_root>/app/config/ during development.
_meipass = _meipass_root()
MANIFEST_PATH = (
    _meipass / "app" / "config" / "models_manifest.json"
    if _meipass is not None
    else PROJECT_ROOT / "app" / "config" / "models_manifest.json"
)


@dataclass(frozen=True)
class ModelValidation:
    model_id: str
    path: Path
    exists: bool
    valid: bool
    required: bool
    reason: str = ""


def load_manifest(path: Path = MANIFEST_PATH) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"Model manifest not found: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def load_model_records(path: Path = MANIFEST_PATH) -> dict[str, dict[str, Any]]:
    manifest = load_manifest(path)
    records = manifest.get("models") or {}
    if not isinstance(records, dict):
        raise ValueError("models_manifest.json must contain a 'models' object")
    return {str(model_id): dict(config) for model_id, config in records.items()}


def get_model_record(model_id: str) -> dict[str, Any] | None:
    return load_model_records().get(model_id)


def resolve_manifest_path(relative_path: str | Path) -> Path:
    path = Path(relative_path)
    if path.is_absolute():
        return path
    return (PROJECT_ROOT / path).resolve()


def sha256_file(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def _external_file_paths(model_path: Path, record: dict[str, Any]) -> list[Path]:
    result: list[Path] = []
    for item in record.get("external_data_files") or []:
        result.append(model_path.parent / str(item))
    return result


def validate_model_record(model_id: str, record: dict[str, Any]) -> ModelValidation:
    model_path = resolve_manifest_path(str(record.get("path") or ""))
    required = bool(record.get("required", False))

    if not str(record.get("path") or ""):
        return ModelValidation(model_id, model_path, True, True, required)

    if not model_path.exists():
        return ModelValidation(model_id, model_path, False, False, required, "missing")

    min_size = int(record.get("minimum_size_bytes") or 1)
    if model_path.stat().st_size < min_size:
        return ModelValidation(model_id, model_path, True, False, required, "file too small")

    external_min_size = int(record.get("external_minimum_size_bytes") or 1)
    for external_path in _external_file_paths(model_path, record):
        if not external_path.exists():
            return ModelValidation(
                model_id,
                model_path,
                True,
                False,
                required,
                f"missing external data file: {external_path.name}",
            )
        if external_path.stat().st_size < external_min_size:
            return ModelValidation(
                model_id,
                model_path,
                True,
                False,
                required,
                f"external data file too small: {external_path.name}",
            )

    expected_sha256 = str(record.get("sha256") or "").strip()
    if expected_sha256 and not expected_sha256.startswith("PUT_"):
        actual_sha256 = sha256_file(model_path)
        if actual_sha256.lower() != expected_sha256.lower():
            return ModelValidation(model_id, model_path, True, False, required, "sha256 mismatch")

    return ModelValidation(model_id, model_path, True, True, required)


def validate_models(required_only: bool = False) -> list[ModelValidation]:
    results: list[ModelValidation] = []
    for model_id, record in load_model_records().items():
        if required_only and not bool(record.get("required", False)):
            continue
        results.append(validate_model_record(model_id, record))
    return results


def missing_required_models() -> list[ModelValidation]:
    return [item for item in validate_models(required_only=True) if not item.valid]


def model_is_available(model_id: str) -> bool:
    record = get_model_record(model_id)
    if record is None:
        return False
    return validate_model_record(model_id, record).valid


def model_readiness_summary(required_only: bool = False) -> dict[str, dict[str, Any]]:
    summary: dict[str, dict[str, Any]] = {}
    records = load_model_records()
    for model_id, record in records.items():
        if required_only and not bool(record.get("required", False)):
            continue
        validation = validate_model_record(model_id, record)
        summary[model_id] = {
            "name": record.get("name") or model_id,
            "path": str(validation.path),
            "required": validation.required,
            "exists": validation.exists,
            "valid": validation.valid,
            "reason": validation.reason,
        }
    return summary


def _is_frozen() -> bool:
    """Return True when running inside a PyInstaller bundle."""
    return getattr(sys, "frozen", False) and hasattr(sys, "_MEIPASS")


def _run_download_inprocess(required_only: bool = True) -> bool:
    """Run the download logic in-process (used when frozen to avoid re-spawning the EXE)."""
    try:
        # Import here to avoid circular imports at module level
        from app.scripts.download_models import main as download_main  # type: ignore[import]
        import sys as _sys

        # Temporarily patch argv so argparse inside download_main sees the right flags
        _orig_argv = _sys.argv
        _sys.argv = ["download_models.py"] + (["--required-only"] if required_only else [])
        try:
            return_code = download_main()
        finally:
            _sys.argv = _orig_argv
        return return_code == 0
    except Exception as exc:  # noqa: BLE001
        print(f"[warn] In-process download failed: {exc}", file=sys.stderr)
        return False


def ensure_required_models(auto_download: bool = True) -> None:
    missing = missing_required_models()
    if not missing:
        return

    if auto_download:
        if _is_frozen():
            # When running as a PyInstaller bundle, sys.executable IS the bundle EXE.
            # Spawning it as a subprocess would re-extract the entire bundle into a new
            # temp dir, consuming hundreds of MB of RAM/page-file and causing a freeze.
            # Run the download logic in-process instead.
            success = _run_download_inprocess(required_only=True)
        else:
            script = PROJECT_ROOT / "app" / "scripts" / "download_models.py"
            result = subprocess.run(
                [sys.executable, str(script), "--required-only"],
                cwd=PROJECT_ROOT,
                capture_output=True,
                text=True,
            )
            if result.stdout:
                print(result.stdout)
            if result.stderr:
                print(result.stderr, file=sys.stderr)
            success = result.returncode == 0

        if success and not missing_required_models():
            return

    names = ", ".join(item.model_id for item in missing_required_models())
    raise RuntimeError(f"Required AI models are missing or invalid: {names}")
