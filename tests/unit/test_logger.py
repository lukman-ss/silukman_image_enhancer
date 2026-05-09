"""Unit tests for Logger — task 9.3."""
from __future__ import annotations

import logging
import logging.handlers
from pathlib import Path

import pytest

from utils.logger import Logger, _LOGGER_NAME


def _make_isolated_logger(log_file: Path) -> Logger:
    """
    Create a Logger that writes to *log_file* with a fresh, isolated
    logging.Logger instance (avoids shared-handler pollution between tests).
    """
    # Remove all existing handlers from the shared logger name so each test
    # gets a clean slate pointing to its own tmp file.
    root = logging.getLogger(_LOGGER_NAME)
    for h in list(root.handlers):
        root.removeHandler(h)
        h.close()

    return Logger(log_path=log_file)


class TestLoggerFileCreation:
    def test_log_file_created_on_first_write(self, tmp_path: Path):
        log_file = tmp_path / "test.log"
        assert not log_file.exists()
        logger = _make_isolated_logger(log_file)
        logger.log_job_event("job-1", "started")
        assert log_file.exists()

    def test_get_log_file_path_returns_configured_path(self, tmp_path: Path):
        log_file = tmp_path / "my.log"
        logger = _make_isolated_logger(log_file)
        assert logger.get_log_file_path() == log_file


class TestRotatingFileHandler:
    def test_rotating_handler_is_configured(self, tmp_path: Path):
        log_file = tmp_path / "test.log"
        logger = _make_isolated_logger(log_file)
        internal = logger._logger
        rotating_handlers = [
            h for h in internal.handlers
            if isinstance(h, logging.handlers.RotatingFileHandler)
        ]
        assert len(rotating_handlers) >= 1

    def test_max_bytes_is_10mb(self, tmp_path: Path):
        log_file = tmp_path / "test.log"
        logger = _make_isolated_logger(log_file)
        handler = next(
            h for h in logger._logger.handlers
            if isinstance(h, logging.handlers.RotatingFileHandler)
        )
        assert handler.maxBytes == 10 * 1024 * 1024

    def test_backup_count_is_3(self, tmp_path: Path):
        log_file = tmp_path / "test.log"
        logger = _make_isolated_logger(log_file)
        handler = next(
            h for h in logger._logger.handlers
            if isinstance(h, logging.handlers.RotatingFileHandler)
        )
        assert handler.backupCount == 3


class TestLogError:
    def test_log_error_writes_all_required_fields(self, tmp_path: Path):
        log_file = tmp_path / "test.log"
        logger = _make_isolated_logger(log_file)
        logger.log_error(
            job_id="job-abc",
            filename="photo.jpg",
            error_type="RuntimeError",
            message="out of memory",
            backend="onnx_cpu",
            preset="Balanced",
        )
        content = log_file.read_text(encoding="utf-8")
        assert "job-abc" in content
        assert "photo.jpg" in content
        assert "RuntimeError" in content
        assert "out of memory" in content
        assert "onnx_cpu" in content
        assert "Balanced" in content

    def test_log_error_writes_at_error_level(self, tmp_path: Path):
        log_file = tmp_path / "test.log"
        logger = _make_isolated_logger(log_file)
        logger.log_error(
            job_id="j1",
            filename="f.jpg",
            error_type="IOError",
            message="disk full",
            backend="onnx_cpu",
            preset="Fast",
        )
        content = log_file.read_text(encoding="utf-8")
        assert "ERROR" in content


class TestLogBackendFallback:
    def test_log_backend_fallback_writes_original_fallback_reason(self, tmp_path: Path):
        log_file = tmp_path / "test.log"
        logger = _make_isolated_logger(log_file)
        logger.log_backend_fallback(
            original="pytorch_cuda",
            fallback="onnx_cpu",
            reason="CUDA out of memory",
        )
        content = log_file.read_text(encoding="utf-8")
        assert "pytorch_cuda" in content
        assert "onnx_cpu" in content
        assert "CUDA out of memory" in content

    def test_log_backend_fallback_writes_at_warning_level(self, tmp_path: Path):
        log_file = tmp_path / "test.log"
        logger = _make_isolated_logger(log_file)
        logger.log_backend_fallback("pytorch_cuda", "onnx_cpu", "test reason")
        content = log_file.read_text(encoding="utf-8")
        assert "WARNING" in content


class TestLogJobEvent:
    def test_log_job_event_writes_job_id_and_event(self, tmp_path: Path):
        log_file = tmp_path / "test.log"
        logger = _make_isolated_logger(log_file)
        logger.log_job_event("job-xyz", "completed")
        content = log_file.read_text(encoding="utf-8")
        assert "job-xyz" in content
        assert "completed" in content

    def test_log_job_event_writes_extra_context(self, tmp_path: Path):
        log_file = tmp_path / "test.log"
        logger = _make_isolated_logger(log_file)
        logger.log_job_event("job-1", "started", preset="Fast", scale=2)
        content = log_file.read_text(encoding="utf-8")
        assert "preset=Fast" in content
        assert "scale=2" in content

    def test_log_job_event_writes_at_info_level(self, tmp_path: Path):
        log_file = tmp_path / "test.log"
        logger = _make_isolated_logger(log_file)
        logger.log_job_event("job-1", "started")
        content = log_file.read_text(encoding="utf-8")
        assert "INFO" in content


class TestLogRotation:
    def test_log_rotates_when_size_exceeds_max(self, tmp_path: Path):
        """Write enough data to trigger rotation and verify backup file is created."""
        log_file = tmp_path / "test.log"
        # Use a tiny maxBytes to trigger rotation quickly
        logger = Logger(log_path=log_file)
        # Replace handler with tiny maxBytes for this test
        internal = logger._logger
        for h in list(internal.handlers):
            if isinstance(h, logging.handlers.RotatingFileHandler):
                internal.removeHandler(h)
                h.close()

        tiny_handler = logging.handlers.RotatingFileHandler(
            filename=log_file,
            maxBytes=200,
            backupCount=3,
            encoding="utf-8",
        )
        tiny_handler.setFormatter(logging.Formatter("[%(asctime)s] %(levelname)s %(message)s"))
        internal.addHandler(tiny_handler)

        # Write enough to trigger rotation
        for i in range(20):
            logger.log_job_event(f"job-{i:04d}", "completed", extra_data="x" * 30)

        # At least one backup file should exist
        backup = tmp_path / "test.log.1"
        assert backup.exists(), "Expected log rotation to create test.log.1"
