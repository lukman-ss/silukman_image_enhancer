"""Unit tests for app.model_resolver — Task 1.4."""
from __future__ import annotations

import os
from unittest.mock import patch

import pytest

from app.model_resolver import (
    MODEL_MAP,
    ModelFileNotFoundError,
    ModelNotFoundError,
    resolve_model,
)


# ---------------------------------------------------------------------------
# MODEL_MAP structure
# ---------------------------------------------------------------------------


class TestModelMap:
    def test_contains_at_least_two_entries(self):
        assert len(MODEL_MAP) >= 2

    def test_contains_opencv_edsr_x2(self):
        assert "opencv_edsr_x2" in MODEL_MAP

    def test_contains_opencv_edsr_x4(self):
        assert "opencv_edsr_x4" in MODEL_MAP

    def test_opencv_edsr_x2_path(self):
        assert MODEL_MAP["opencv_edsr_x2"]["path"] == "app/models/onnx/edsr/opencv_edsr_x2.pb"

    def test_opencv_edsr_x4_path(self):
        assert MODEL_MAP["opencv_edsr_x4"]["path"] == "app/models/onnx/edsr/opencv_edsr_x4.pb"

    def test_each_entry_has_required_keys(self):
        required = {"path", "backend", "scale", "algorithm"}
        for model_id, config in MODEL_MAP.items():
            assert required.issubset(config.keys()), (
                f"Entry '{model_id}' missing keys: {required - config.keys()}"
            )


# ---------------------------------------------------------------------------
# resolve_model — valid model_id, file exists on disk
# ---------------------------------------------------------------------------


class TestResolveModelValid:
    """Tests that require the actual model files to be present on disk."""

    @pytest.fixture(autouse=True)
    def skip_if_models_missing(self):
        """Skip tests in this class if model files are not on disk."""
        missing = [
            mid
            for mid, cfg in MODEL_MAP.items()
            if not cfg.get("optional", False)
            if not os.path.exists(
                os.path.abspath(
                    os.path.join(
                        os.path.dirname(os.path.dirname(os.path.dirname(__file__))),
                        cfg["path"],
                    )
                )
            )
        ]
        if missing:
            pytest.skip(f"Model files not present on disk: {missing}")

    def test_returns_tuple_of_two(self):
        result = resolve_model("opencv_edsr_x2", scale=2, backend_type="opencv_sr")
        assert isinstance(result, tuple) and len(result) == 2

    def test_returns_absolute_path(self):
        path, _ = resolve_model("opencv_edsr_x2", scale=2, backend_type="opencv_sr")
        assert os.path.isabs(path)

    def test_returned_path_exists(self):
        path, _ = resolve_model("opencv_edsr_x2", scale=2, backend_type="opencv_sr")
        assert os.path.exists(path)

    def test_returned_config_matches_model_map(self):
        _, config = resolve_model("opencv_edsr_x2", scale=2, backend_type="opencv_sr")
        assert config is MODEL_MAP["opencv_edsr_x2"]

    def test_x4_returns_correct_config(self):
        path, config = resolve_model("opencv_edsr_x4", scale=4, backend_type="opencv_sr")
        assert config["scale"] == 4
        assert path.endswith("edsr_x4.pb")


# ---------------------------------------------------------------------------
# resolve_model — valid model_id, file exists (mocked)
# ---------------------------------------------------------------------------


class TestResolveModelValidMocked:
    """Same assertions as above but with os.path.exists mocked — always runs."""

    def test_returns_tuple_of_two(self):
        with patch("app.model_resolver.os.path.exists", return_value=True):
            result = resolve_model("opencv_edsr_x2", scale=2, backend_type="opencv_sr")
        assert isinstance(result, tuple) and len(result) == 2

    def test_returns_absolute_path(self):
        with patch("app.model_resolver.os.path.exists", return_value=True):
            path, _ = resolve_model("opencv_edsr_x2", scale=2, backend_type="opencv_sr")
        assert os.path.isabs(path)

    def test_returned_config_matches_model_map(self):
        with patch("app.model_resolver.os.path.exists", return_value=True):
            _, config = resolve_model("opencv_edsr_x2", scale=2, backend_type="opencv_sr")
        assert config is MODEL_MAP["opencv_edsr_x2"]

    def test_x4_config_scale_is_4(self):
        with patch("app.model_resolver.os.path.exists", return_value=True):
            _, config = resolve_model("opencv_edsr_x4", scale=4, backend_type="opencv_sr")
        assert config["scale"] == 4

    def test_path_ends_with_pb_extension(self):
        with patch("app.model_resolver.os.path.exists", return_value=True):
            path, _ = resolve_model("opencv_edsr_x2", scale=2, backend_type="opencv_sr")
        assert path.endswith(".pb")


# ---------------------------------------------------------------------------
# resolve_model — invalid model_id → ModelNotFoundError
# ---------------------------------------------------------------------------


class TestResolveModelNotFound:
    def test_unknown_id_raises_model_not_found_error(self):
        with pytest.raises(ModelNotFoundError):
            resolve_model("realesrgan_x4_plus", scale=4, backend_type="opencv_sr")

    def test_empty_string_raises_model_not_found_error(self):
        with pytest.raises(ModelNotFoundError):
            resolve_model("", scale=2, backend_type="opencv_sr")

    def test_error_message_contains_requested_id(self):
        bad_id = "nonexistent_model_xyz"
        with pytest.raises(ModelNotFoundError, match=bad_id):
            resolve_model(bad_id, scale=2, backend_type="opencv_sr")

    def test_error_message_lists_available_models(self):
        with pytest.raises(ModelNotFoundError, match="opencv_edsr_x2"):
            resolve_model("bad_model", scale=2, backend_type="opencv_sr")

    def test_case_sensitive_lookup(self):
        """model_id lookup is case-sensitive."""
        with pytest.raises(ModelNotFoundError):
            resolve_model("OpenCV_EDSR_X2", scale=2, backend_type="opencv_sr")


# ---------------------------------------------------------------------------
# resolve_model — file missing on disk → ModelFileNotFoundError
# ---------------------------------------------------------------------------


class TestResolveModelFileMissing:
    def test_missing_file_raises_model_file_not_found_error(self):
        with patch("app.model_resolver.os.path.exists", return_value=False):
            with pytest.raises(ModelFileNotFoundError):
                resolve_model("opencv_edsr_x2", scale=2, backend_type="opencv_sr")

    def test_error_message_contains_absolute_path(self):
        with patch("app.model_resolver.os.path.exists", return_value=False):
            with pytest.raises(ModelFileNotFoundError) as exc_info:
                resolve_model("opencv_edsr_x4", scale=4, backend_type="opencv_sr")
        assert os.path.isabs(exc_info.value.args[0].split(":")[1].strip().split(".")[0] + ".pb") or \
               "edsr_x4.pb" in exc_info.value.args[0]

    def test_error_message_is_actionable(self):
        """Error message should hint at how to fix the problem."""
        with patch("app.model_resolver.os.path.exists", return_value=False):
            with pytest.raises(ModelFileNotFoundError) as exc_info:
                resolve_model("opencv_edsr_x2", scale=2, backend_type="opencv_sr")
        # Should mention download_models.py or similar actionable hint
        assert "download_models" in exc_info.value.args[0]
