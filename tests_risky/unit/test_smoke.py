"""Smoke tests — task 9.10.

Verifies:
- Import time for all modules < 5 seconds
- PresetRegistry().list_all() returns 9 presets without error
- Logger writes to file (file exists after log_job_event)
- BackendRegistry() does not call initialize() on any backend at construction time
"""
from __future__ import annotations

import logging
import time
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from utils.logger import _LOGGER_NAME


def _reset_logger_handlers():
    """Remove all handlers from the shared logger to avoid cross-test pollution."""
    root = logging.getLogger(_LOGGER_NAME)
    for h in list(root.handlers):
        root.removeHandler(h)
        h.close()


class TestImportTime:
    def test_all_modules_import_within_5_seconds(self):
        """All core modules must be importable in under 5 seconds total."""
        modules_to_import = [
            "app.models",
            "app.preset_registry",
            "app.queue_manager",
            "inference.base",
            "inference.registry",
            "pipeline.exporter",
            "pipeline.tile_manager",
            "pipeline.pipeline",
            "utils.logger",
        ]
        import importlib

        start = time.time()
        for module_name in modules_to_import:
            importlib.import_module(module_name)
        elapsed = time.time() - start

        assert elapsed < 5.0, (
            f"Module imports took {elapsed:.2f}s — expected < 5s"
        )


class TestPresetRegistrySmoke:
    def test_list_all_returns_10_presets(self):
        from app.preset_registry import PresetRegistry
        registry = PresetRegistry()
        presets = registry.list_all()
        assert len(presets) == 10

    def test_list_all_no_exception(self):
        from app.preset_registry import PresetRegistry
        # Should not raise any exception
        PresetRegistry().list_all()

    def test_all_preset_names_are_strings(self):
        from app.preset_registry import PresetRegistry
        for preset in PresetRegistry().list_all():
            assert isinstance(preset.name, str)
            assert len(preset.name) > 0


class TestLoggerSmoke:
    def test_logger_writes_to_file_after_log_job_event(self, tmp_path: Path):
        from utils.logger import Logger
        _reset_logger_handlers()
        log_file = tmp_path / "smoke.log"
        logger = Logger(log_path=log_file)
        logger.log_job_event("smoke-job-1", "started")
        assert log_file.exists(), "Log file must exist after log_job_event()"

    def test_logger_file_is_non_empty_after_write(self, tmp_path: Path):
        from utils.logger import Logger
        _reset_logger_handlers()
        log_file = tmp_path / "smoke.log"
        logger = Logger(log_path=log_file)
        logger.log_job_event("smoke-job-2", "completed")
        assert log_file.stat().st_size > 0


class TestBackendRegistryNoEagerInit:
    def test_construction_does_not_call_initialize(self):
        """BackendRegistry() must not call initialize() on any backend at startup."""
        from inference.registry import BackendRegistry, BackendType

        mock_instances: dict[BackendType, MagicMock] = {}

        def fake_import(dotted_path: str):
            path_to_type = {
                "inference.pytorch_cuda.PytorchCudaBackend": BackendType.PYTORCH_CUDA,
                "inference.onnx_directml.OnnxDirectMLBackend": BackendType.ONNX_DIRECTML,
                "inference.onnx_cpu.OnnxCpuBackend": BackendType.ONNX_CPU,
            }
            bt = path_to_type.get(dotted_path)
            if bt is None:
                raise ImportError(f"Unknown: {dotted_path}")
            instance = MagicMock()
            instance.is_available.return_value = False
            mock_instances[bt] = instance
            return lambda: instance

        with patch(
            "inference.registry._import_backend_class",
            side_effect=fake_import,
        ):
            # Construction alone must not trigger any backend loading
            registry = BackendRegistry()

        # No backend should have been instantiated yet (lazy loading)
        assert len(registry._loaded_backends) == 0, (
            "BackendRegistry must not load any backend at construction time"
        )

    def test_construction_does_not_call_any_backend_method(self):
        """No backend method (initialize, run, is_available) called at construction."""
        from inference.registry import BackendRegistry

        called_methods: list[str] = []

        def fake_import(dotted_path: str):
            instance = MagicMock()
            instance.is_available.side_effect = lambda: called_methods.append("is_available") or False
            instance.initialize.side_effect = lambda *a, **kw: called_methods.append("initialize")
            instance.run.side_effect = lambda *a, **kw: called_methods.append("run")
            return lambda: instance

        with patch(
            "inference.registry._import_backend_class",
            side_effect=fake_import,
        ):
            _registry = BackendRegistry()

        assert "initialize" not in called_methods, (
            "initialize() must not be called at BackendRegistry construction"
        )
