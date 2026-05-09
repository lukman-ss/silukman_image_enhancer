"""File validation utilities for Image Enchanter.

Handles:
- Input format validation (JPEG, PNG, WEBP, BMP, TIFF only)
- Corrupted/unreadable file detection via PIL
- Export conflict resolution (OVERWRITE / SUFFIX / TIMESTAMP)
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from PIL import Image

from app.models import OverwriteMode

# Supported input extensions (lowercase)
SUPPORTED_EXTENSIONS: frozenset[str] = frozenset(
    {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tiff", ".tif"}
)

# Human-readable format list for error messages
_SUPPORTED_FORMATS_LABEL = "JPEG, PNG, WEBP, BMP, TIFF"


@dataclass
class ValidationResult:
    """Result of a file validation check."""

    is_valid: bool
    error_message: str | None = None
    # "unsupported_format" | "corrupted" | "not_found"
    error_type: str | None = None


class FileValidator:
    """Validates image files before they are added to the processing queue.

    Satisfies:
    - Req 17.1: Accept JPEG, PNG, WEBP, BMP, TIFF; reject others with clear error.
    - Req 17.2: Display clear error identifying unsupported format.
    - Req 17.3: Mark job as FAILED with descriptive error for corrupted files.
    """

    def validate_format(self, path: Path) -> ValidationResult:
        """Check whether the file extension is a supported image format.

        Args:
            path: Path to the image file.

        Returns:
            ValidationResult with is_valid=True if supported, or an error result
            with error_type="unsupported_format" if not.
        """
        ext = path.suffix.lower()
        if ext not in SUPPORTED_EXTENSIONS:
            return ValidationResult(
                is_valid=False,
                error_message=(
                    f"Format '{path.suffix}' tidak didukung. "
                    f"Format yang diterima: {_SUPPORTED_FORMATS_LABEL}"
                ),
                error_type="unsupported_format",
            )
        return ValidationResult(is_valid=True)

    def validate_readable(self, path: Path) -> ValidationResult:
        """Check whether the file can actually be opened and read by PIL.

        Opens the file with PIL and calls verify() to detect corruption.
        A second open is required after verify() because verify() exhausts
        the file stream.

        Args:
            path: Path to the image file.

        Returns:
            ValidationResult with is_valid=True if readable, or an error result
            with error_type="not_found" / "corrupted" otherwise.
        """
        if not path.exists():
            return ValidationResult(
                is_valid=False,
                error_message=f"File tidak ditemukan: {path}",
                error_type="not_found",
            )

        try:
            with Image.open(path) as img:
                img.verify()
        except FileNotFoundError:
            return ValidationResult(
                is_valid=False,
                error_message=f"File tidak ditemukan: {path}",
                error_type="not_found",
            )
        except Exception as exc:  # noqa: BLE001
            return ValidationResult(
                is_valid=False,
                error_message=(
                    f"File rusak atau tidak dapat dibaca: {path.name} "
                    f"({type(exc).__name__}: {exc})"
                ),
                error_type="corrupted",
            )

        return ValidationResult(is_valid=True)

    def validate(self, path: Path) -> ValidationResult:
        """Run full validation: format check first, then readability check.

        Args:
            path: Path to the image file.

        Returns:
            First failing ValidationResult, or a passing one if all checks pass.
        """
        format_result = self.validate_format(path)
        if not format_result.is_valid:
            return format_result
        return self.validate_readable(path)


# ---------------------------------------------------------------------------
# Export conflict resolution utility
# ---------------------------------------------------------------------------


def resolve_output_path(candidate: Path, overwrite_mode: OverwriteMode) -> Path:
    """Return a safe output path based on the configured OverwriteMode.

    Satisfies Req 12.7: never silently overwrite unless OVERWRITE mode is
    explicitly selected.

    Args:
        candidate: The initially desired output path.
        overwrite_mode: How to handle an existing file at *candidate*.

    Returns:
        - OVERWRITE: *candidate* as-is (caller will overwrite).
        - SUFFIX:    *candidate* with _1, _2, … appended until unique.
        - TIMESTAMP: *candidate* with a timestamp appended until unique.
    """
    if overwrite_mode == OverwriteMode.OVERWRITE:
        return candidate

    if not candidate.exists():
        return candidate

    if overwrite_mode == OverwriteMode.SUFFIX:
        return _unique_suffix_path(candidate)

    if overwrite_mode == OverwriteMode.TIMESTAMP:
        return _unique_timestamp_path(candidate)

    # Fallback — should not be reached with a valid OverwriteMode
    return _unique_suffix_path(candidate)


def _unique_suffix_path(candidate: Path) -> Path:
    """Append _1, _2, … to the stem until a non-existing path is found."""
    folder = candidate.parent
    stem = candidate.stem
    ext = candidate.suffix
    counter = 1
    while True:
        new_path = folder / f"{stem}_{counter}{ext}"
        if not new_path.exists():
            return new_path
        counter += 1


def _unique_timestamp_path(candidate: Path) -> Path:
    """Append a timestamp to the stem until a non-existing path is found."""
    folder = candidate.parent
    stem = candidate.stem
    ext = candidate.suffix
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    new_path = folder / f"{stem}_{timestamp}{ext}"
    if not new_path.exists():
        return new_path
    # Rare collision — fall back to suffix strategy
    return _unique_suffix_path(folder / f"{stem}_{timestamp}{ext}")
