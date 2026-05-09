"""Unit tests for FileValidator and resolve_output_path.

Covers:
- Req 17.1 / 17.2: format validation (supported accepted, unsupported rejected with clear message)
- Req 17.3: corrupted file detection
- Req 12.7: export conflict resolution (OVERWRITE / SUFFIX / TIMESTAMP)
"""
from __future__ import annotations

import io
from pathlib import Path

import pytest
from PIL import Image

from app.models import OverwriteMode
from utils.file_validator import (
    SUPPORTED_EXTENSIONS,
    FileValidator,
    ValidationResult,
    resolve_output_path,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_png(tmp_path: Path, name: str = "test.png") -> Path:
    """Create a minimal valid PNG file and return its path."""
    p = tmp_path / name
    img = Image.new("RGB", (4, 4), color=(255, 0, 0))
    img.save(p, format="PNG")
    return p


def _make_jpeg(tmp_path: Path, name: str = "test.jpg") -> Path:
    p = tmp_path / name
    img = Image.new("RGB", (4, 4), color=(0, 255, 0))
    img.save(p, format="JPEG")
    return p


def _make_corrupt(tmp_path: Path, name: str = "corrupt.png") -> Path:
    """Create a file with a valid extension but corrupt content."""
    p = tmp_path / name
    p.write_bytes(b"\x89PNG\r\n\x1a\n" + b"\x00" * 20)  # truncated PNG header
    return p


# ---------------------------------------------------------------------------
# FileValidator.validate_format
# ---------------------------------------------------------------------------


class TestValidateFormat:
    def setup_method(self):
        self.validator = FileValidator()

    @pytest.mark.parametrize(
        "filename",
        [
            "photo.jpg",
            "photo.jpeg",
            "photo.JPG",
            "photo.JPEG",
            "image.png",
            "image.PNG",
            "image.webp",
            "image.WEBP",
            "image.bmp",
            "image.BMP",
            "image.tiff",
            "image.tif",
            "image.TIFF",
            "image.TIF",
        ],
    )
    def test_supported_formats_accepted(self, filename):
        result = self.validator.validate_format(Path(filename))
        assert result.is_valid is True
        assert result.error_message is None
        assert result.error_type is None

    @pytest.mark.parametrize(
        "filename",
        [
            "file.gif",
            "file.svg",
            "file.pdf",
            "file.heic",
            "file.raw",
            "file.psd",
            "file.txt",
            "file.mp4",
            "file",  # no extension
        ],
    )
    def test_unsupported_formats_rejected(self, filename):
        result = self.validator.validate_format(Path(filename))
        assert result.is_valid is False
        assert result.error_type == "unsupported_format"
        assert result.error_message is not None

    def test_error_message_contains_extension(self):
        result = self.validator.validate_format(Path("photo.gif"))
        assert ".gif" in result.error_message

    def test_error_message_lists_supported_formats(self):
        result = self.validator.validate_format(Path("photo.gif"))
        for fmt in ("JPEG", "PNG", "WEBP", "BMP", "TIFF"):
            assert fmt in result.error_message

    def test_no_extension_rejected(self):
        result = self.validator.validate_format(Path("noextension"))
        assert result.is_valid is False
        assert result.error_type == "unsupported_format"


# ---------------------------------------------------------------------------
# FileValidator.validate_readable
# ---------------------------------------------------------------------------


class TestValidateReadable:
    def setup_method(self):
        self.validator = FileValidator()

    def test_valid_png_passes(self, tmp_path):
        p = _make_png(tmp_path)
        result = self.validator.validate_readable(p)
        assert result.is_valid is True

    def test_valid_jpeg_passes(self, tmp_path):
        p = _make_jpeg(tmp_path)
        result = self.validator.validate_readable(p)
        assert result.is_valid is True

    def test_missing_file_returns_not_found(self, tmp_path):
        p = tmp_path / "ghost.png"
        result = self.validator.validate_readable(p)
        assert result.is_valid is False
        assert result.error_type == "not_found"
        assert "tidak ditemukan" in result.error_message

    def test_corrupt_file_returns_corrupted(self, tmp_path):
        p = _make_corrupt(tmp_path)
        result = self.validator.validate_readable(p)
        assert result.is_valid is False
        assert result.error_type == "corrupted"
        assert p.name in result.error_message

    def test_corrupt_error_message_contains_exception_info(self, tmp_path):
        p = _make_corrupt(tmp_path)
        result = self.validator.validate_readable(p)
        # Message should include exception class name
        assert "Error" in result.error_message or "Exception" in result.error_message or "error" in result.error_message.lower()


# ---------------------------------------------------------------------------
# FileValidator.validate (combined)
# ---------------------------------------------------------------------------


class TestValidateCombined:
    def setup_method(self):
        self.validator = FileValidator()

    def test_valid_file_passes_all(self, tmp_path):
        p = _make_png(tmp_path)
        result = self.validator.validate(p)
        assert result.is_valid is True

    def test_unsupported_format_fails_before_readability(self, tmp_path):
        # Even if the file exists and is readable, wrong extension should fail first
        p = tmp_path / "image.gif"
        img = Image.new("RGB", (4, 4))
        img.save(p, format="GIF")
        result = self.validator.validate(p)
        assert result.is_valid is False
        assert result.error_type == "unsupported_format"

    def test_corrupt_file_with_valid_extension_fails_readability(self, tmp_path):
        p = _make_corrupt(tmp_path)
        result = self.validator.validate(p)
        assert result.is_valid is False
        assert result.error_type == "corrupted"

    def test_missing_file_with_valid_extension_fails_not_found(self, tmp_path):
        p = tmp_path / "missing.jpg"
        result = self.validator.validate(p)
        assert result.is_valid is False
        assert result.error_type == "not_found"


# ---------------------------------------------------------------------------
# resolve_output_path
# ---------------------------------------------------------------------------


class TestResolveOutputPath:
    def test_overwrite_returns_candidate_even_if_exists(self, tmp_path):
        p = tmp_path / "out.png"
        p.touch()
        result = resolve_output_path(p, OverwriteMode.OVERWRITE)
        assert result == p

    def test_overwrite_returns_candidate_if_not_exists(self, tmp_path):
        p = tmp_path / "out.png"
        result = resolve_output_path(p, OverwriteMode.OVERWRITE)
        assert result == p

    def test_suffix_returns_candidate_if_not_exists(self, tmp_path):
        p = tmp_path / "out.png"
        result = resolve_output_path(p, OverwriteMode.SUFFIX)
        assert result == p

    def test_suffix_appends_counter_when_exists(self, tmp_path):
        p = tmp_path / "out.png"
        p.touch()
        result = resolve_output_path(p, OverwriteMode.SUFFIX)
        assert result != p
        assert result.stem == "out_1"
        assert result.suffix == ".png"

    def test_suffix_increments_counter_until_unique(self, tmp_path):
        p = tmp_path / "out.png"
        p.touch()
        (tmp_path / "out_1.png").touch()
        (tmp_path / "out_2.png").touch()
        result = resolve_output_path(p, OverwriteMode.SUFFIX)
        assert result.stem == "out_3"

    def test_timestamp_returns_candidate_if_not_exists(self, tmp_path):
        p = tmp_path / "out.png"
        result = resolve_output_path(p, OverwriteMode.TIMESTAMP)
        assert result == p

    def test_timestamp_appends_timestamp_when_exists(self, tmp_path):
        p = tmp_path / "out.png"
        p.touch()
        result = resolve_output_path(p, OverwriteMode.TIMESTAMP)
        assert result != p
        assert result.suffix == ".png"
        # Stem should contain a timestamp-like pattern (digits)
        assert any(c.isdigit() for c in result.stem)

    def test_suffix_mode_never_overwrites_silently(self, tmp_path):
        """SUFFIX mode must never return a path that already exists."""
        p = tmp_path / "out.png"
        p.touch()
        result = resolve_output_path(p, OverwriteMode.SUFFIX)
        assert not result.exists()

    def test_timestamp_mode_never_overwrites_silently(self, tmp_path):
        """TIMESTAMP mode must never return a path that already exists."""
        p = tmp_path / "out.png"
        p.touch()
        result = resolve_output_path(p, OverwriteMode.TIMESTAMP)
        assert not result.exists()

    def test_all_modes_preserve_extension(self, tmp_path):
        for ext in (".png", ".jpg", ".webp"):
            p = tmp_path / f"out{ext}"
            p.touch()
            for mode in (OverwriteMode.SUFFIX, OverwriteMode.TIMESTAMP):
                result = resolve_output_path(p, mode)
                assert result.suffix == ext


# ---------------------------------------------------------------------------
# SUPPORTED_EXTENSIONS constant
# ---------------------------------------------------------------------------


def test_supported_extensions_contains_all_required():
    required = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tiff", ".tif"}
    assert required.issubset(SUPPORTED_EXTENSIONS)
