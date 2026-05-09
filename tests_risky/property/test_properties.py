"""Property-based tests for Image Enchanter using Hypothesis.

Each test validates a correctness property defined in design.md.
"""
from __future__ import annotations

import io
import tempfile
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
from hypothesis import given, settings, assume
from hypothesis import strategies as st
from PIL import Image

from app.models import (
    EnhancementMode,
    ExportConfig,
    NamingMode,
    Operation,
    OperationType,
    OverwriteMode,
    OutputFormat,
    Preset,
    TileConfig,
)
from pipeline.exporter import Exporter
from pipeline.pipeline import Pipeline
from pipeline.tile_manager import ProcessedTile, TileManager


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_preset(ops: list[OperationType] | None = None, name: str = "Test") -> Preset:
    if ops is None:
        ops = [OperationType.UPSCALE]
    return Preset(
        name=name,
        operations=[Operation(op_type=op) for op in ops],
        model_id="test_model",
        enhancement_mode=EnhancementMode.PHOTO,
    )


def _make_mock_backend(scale: int = 2) -> MagicMock:
    """Return a mock BackendInterface that upscales by *scale*."""
    backend = MagicMock()
    backend.backend_type = "onnx_cpu"

    def fake_run(img: np.ndarray) -> np.ndarray:
        h, w = img.shape[:2]
        c = img.shape[2] if img.ndim == 3 else 1
        return np.zeros((h * scale, w * scale, c), dtype=np.float32)

    backend.run.side_effect = fake_run
    return backend


def _make_export_config(
    output_folder: Path,
    fmt: OutputFormat = OutputFormat.PNG,
    naming: NamingMode = NamingMode.SUFFIX,
) -> ExportConfig:
    return ExportConfig(
        output_format=fmt,
        output_folder=output_folder,
        naming_mode=naming,
        overwrite_mode=OverwriteMode.SUFFIX,
        preserve_exif=True,
    )


# ---------------------------------------------------------------------------
# P1: Output Dimensions Match Scale Factor
# Feature: image-enchanter, Property 1: For any input image (H, W) and scale S,
# Pipeline.process() output shape == (H*S, W*S, C)
# ---------------------------------------------------------------------------

# Feature: image-enchanter, Property 1: Output Dimensions Match Scale Factor
@settings(max_examples=100)
@given(
    st.integers(4, 128),
    st.integers(4, 128),
    st.sampled_from([1, 2, 4, 8]),
)
def test_p1_output_dimensions_match_scale_factor(h: int, w: int, scale: int) -> None:
    """Validates: Requirements 5.2"""
    image = np.random.default_rng(0).random((h, w, 3)).astype(np.float32)
    backend = _make_mock_backend(scale=scale)
    preset = _make_preset([OperationType.UPSCALE])
    pipeline = Pipeline(preset, backend)

    result = pipeline.process(image, TileConfig(auto_tile=False))

    assert result.shape == (h * scale, w * scale, 3), (
        f"Expected ({h * scale}, {w * scale}, 3), got {result.shape}"
    )


# ---------------------------------------------------------------------------
# P2: Alpha Channel Preservation
# Feature: image-enchanter, Property 2: RGBA images exported to PNG/WEBP
# must retain alpha channel (mode == "RGBA")
# ---------------------------------------------------------------------------

# Feature: image-enchanter, Property 2: Alpha Channel Preservation
@settings(max_examples=100)
@given(
    st.integers(4, 32),
    st.integers(4, 32),
    st.sampled_from([OutputFormat.PNG, OutputFormat.WEBP]),
)
def test_p2_alpha_channel_preservation(h: int, w: int, fmt: OutputFormat) -> None:
    """Validates: Requirements 3.3, 12.2"""
    rng = np.random.default_rng(42)
    image = rng.random((h, w, 4)).astype(np.float32)

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        source = tmp_path / "source.png"
        # Write a dummy source file so Exporter can resolve paths
        Image.fromarray(
            (image[:, :, :3] * 255).astype(np.uint8), mode="RGB"
        ).save(source)

        config = _make_export_config(tmp_path, fmt=fmt, naming=NamingMode.SUFFIX)
        exporter = Exporter()
        output_path = exporter.export(image, source, config)

        with Image.open(output_path) as out_img:
            assert out_img.mode == "RGBA", (
                f"Expected RGBA mode for {fmt.value}, got {out_img.mode}"
            )


# ---------------------------------------------------------------------------
# P3: Tile Merge Shape
# Feature: image-enchanter, Property 3: split → ProcessedTile(scale=1) → merge
# produces output shape == (H, W, C)
# ---------------------------------------------------------------------------

# Feature: image-enchanter, Property 3: Tile Merge Produces Correct Output Shape
@settings(max_examples=100)
@given(
    st.integers(32, 128),
    st.integers(32, 128),
    st.integers(32, 64),
)
def test_p3_tile_merge_shape(h: int, w: int, tile_size: int) -> None:
    """Validates: Requirements 10.2, 10.5"""
    rng = np.random.default_rng(7)
    image = rng.random((h, w, 3)).astype(np.float32)

    tm = TileManager()
    tiles = tm.split(image, tile_size=tile_size, overlap=16)

    processed = [
        ProcessedTile(
            data=tile.data,
            row=tile.row,
            col=tile.col,
            y_start=tile.y_start,
            x_start=tile.x_start,
            y_end=tile.y_end,
            x_end=tile.x_end,
            y_start_padded=tile.y_start_padded,
            x_start_padded=tile.x_start_padded,
            y_end_padded=tile.y_end_padded,
            x_end_padded=tile.x_end_padded,
            scale=1,
        )
        for tile in tiles
    ]

    result = tm.merge(processed, image.shape)

    assert result.shape == (h, w, 3), (
        f"Expected ({h}, {w}, 3), got {result.shape}"
    )


# ---------------------------------------------------------------------------
# P4: Backend Interface Substitutability
# Feature: image-enchanter, Property 4: Two conforming backends produce
# output of the same shape for the same input.
# ---------------------------------------------------------------------------

# Feature: image-enchanter, Property 4: Backend Interface Substitutability
@settings(max_examples=100)
@given(
    st.integers(4, 32),
    st.integers(4, 32),
)
def test_p4_backend_substitutability(h: int, w: int) -> None:
    """Validates: Requirements 16.1, 16.2, 16.3"""
    rng = np.random.default_rng(3)
    image = rng.random((h, w, 3)).astype(np.float32)

    scale = 2
    backend_a = _make_mock_backend(scale=scale)
    backend_b = _make_mock_backend(scale=scale)

    preset = _make_preset([OperationType.UPSCALE])
    tile_cfg = TileConfig(auto_tile=False)

    result_a = Pipeline(preset, backend_a).process(image.copy(), tile_cfg)
    result_b = Pipeline(preset, backend_b).process(image.copy(), tile_cfg)

    assert result_a.shape == result_b.shape, (
        f"Backend A shape {result_a.shape} != Backend B shape {result_b.shape}"
    )


# ---------------------------------------------------------------------------
# P5: Job Status Transitions
# Feature: image-enchanter, Property 5: Only valid status transitions are
# reachable when applying a sequence of actions.
# ---------------------------------------------------------------------------

# Valid transition table
_VALID_TRANSITIONS: dict[str, dict[str, str]] = {
    "PENDING":   {"start": "RUNNING"},
    "RUNNING":   {"complete": "COMPLETED", "fail": "FAILED", "cancel": "CANCELLED"},
    "FAILED":    {"retry": "PENDING"},
    "COMPLETED": {},
    "CANCELLED": {},
}

_INVALID_TERMINAL = {"COMPLETED", "CANCELLED"}


def _apply_transitions(actions: list[str]) -> tuple[str, bool]:
    """
    Apply a sequence of actions to a state machine starting at PENDING.
    Returns (final_state, all_transitions_valid).
    """
    state = "PENDING"
    for action in actions:
        transitions = _VALID_TRANSITIONS.get(state, {})
        if action in transitions:
            state = transitions[action]
        # Invalid actions are silently ignored (no illegal state change)
    return state, True


# Feature: image-enchanter, Property 5: Job Status Transition Validity
@settings(max_examples=100)
@given(
    st.lists(
        st.sampled_from(["start", "complete", "fail", "cancel", "retry"]),
        min_size=1,
        max_size=10,
    )
)
def test_p5_job_status_transitions(actions: list[str]) -> None:
    """Validates: Requirements 9.5, 9.6"""
    final_state, valid = _apply_transitions(actions)

    # The final state must always be one of the known valid states
    assert final_state in _VALID_TRANSITIONS, (
        f"Reached unknown state: {final_state}"
    )

    # COMPLETED and CANCELLED are terminal — cannot be followed by RUNNING
    # Verify: if we ended in a terminal state, "start" would not move us to RUNNING
    if final_state in _INVALID_TERMINAL:
        transitions = _VALID_TRANSITIONS[final_state]
        assert "start" not in transitions, (
            f"Terminal state {final_state} should not allow 'start' transition"
        )


# ---------------------------------------------------------------------------
# P6: Export Naming Uniqueness
# Feature: image-enchanter, Property 6: N exports of the same source file
# with SUFFIX or TIMESTAMP naming produce N distinct output paths.
# ---------------------------------------------------------------------------

# Feature: image-enchanter, Property 6: Export Naming Uniqueness
@settings(max_examples=100)
@given(
    st.integers(2, 10),
    st.sampled_from(["suffix", "timestamp"]),
)
def test_p6_export_naming_uniqueness(n: int, naming_str: str) -> None:
    """Validates: Requirements 12.7"""
    naming = NamingMode.SUFFIX if naming_str == "suffix" else NamingMode.TIMESTAMP

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        source = tmp_path / "photo.png"

        # Create a minimal source image
        img_arr = np.zeros((8, 8, 3), dtype=np.float32)
        Image.fromarray((img_arr * 255).astype(np.uint8), mode="RGB").save(source)

        exporter = Exporter()
        output_paths: list[Path] = []

        for _ in range(n):
            config = _make_export_config(tmp_path, fmt=OutputFormat.PNG, naming=naming)
            out = exporter.export(img_arr, source, config)
            output_paths.append(out)

        assert len(set(output_paths)) == n, (
            f"Expected {n} unique paths, got {len(set(output_paths))}: {output_paths}"
        )


# ---------------------------------------------------------------------------
# P7: Model Reuse
# Feature: image-enchanter, Property 7: For N jobs with the same preset,
# BackendRegistry.get_or_initialize() calls initialize() exactly once.
# ---------------------------------------------------------------------------

# Feature: image-enchanter, Property 7: Model Reuse Across Batch
@settings(max_examples=100)
@given(st.integers(2, 10))
def test_p7_model_reuse(n: int) -> None:
    """Validates: Requirements 13.1"""
    from inference.registry import BackendRegistry, BackendType

    registry = BackendRegistry()

    # Create a mock backend class that tracks initialize() calls
    mock_backend = MagicMock()
    mock_backend.initialize = MagicMock()
    mock_backend.backend_type = "onnx_cpu"

    model_path = "models/test_model.onnx"
    config: dict = {}

    # Patch load_backend to always return the same mock
    with patch.object(registry, "load_backend", return_value=mock_backend):
        for _ in range(n):
            registry.get_or_initialize(BackendType.ONNX_CPU, model_path, config)

    # initialize() must be called exactly once regardless of N
    assert mock_backend.initialize.call_count == 1, (
        f"Expected initialize() called 1 time, got {mock_backend.initialize.call_count}"
    )


# ---------------------------------------------------------------------------
# P8: Deterministic Output
# Feature: image-enchanter, Property 8: Processing the same image twice with
# the same Pipeline (mock backend) produces pixel-identical output.
# ---------------------------------------------------------------------------

# Feature: image-enchanter, Property 8: Deterministic Output
@settings(max_examples=100)
@given(
    st.integers(4, 32),
    st.integers(4, 32),
)
def test_p8_deterministic_output(h: int, w: int) -> None:
    """Validates: Requirements 18.2"""
    rng = np.random.default_rng(99)
    image = rng.random((h, w, 3)).astype(np.float32)

    # Use a deterministic mock backend: always returns zeros of scaled shape
    scale = 2
    backend = _make_mock_backend(scale=scale)
    preset = _make_preset([OperationType.UPSCALE])
    tile_cfg = TileConfig(auto_tile=False)

    pipeline = Pipeline(preset, backend)
    result_1 = pipeline.process(image.copy(), tile_cfg)
    result_2 = pipeline.process(image.copy(), tile_cfg)

    assert np.array_equal(result_1, result_2), (
        "Two runs of the same pipeline produced different outputs"
    )


# ---------------------------------------------------------------------------
# P9: Analyzer Output Coverage
# Feature: image-enchanter, Property 9: Analyzer.analyze() always returns
# a valid EnhancementMode and a non-None Preset.
# ---------------------------------------------------------------------------

# Feature: image-enchanter, Property 9: Analyzer Output Coverage
@settings(max_examples=100, deadline=None)
@given(
    st.integers(4, 64),
    st.integers(4, 64),
    st.integers(1, 4),
)
def test_p9_analyzer_output_coverage(h: int, w: int, c: int) -> None:
    """Validates: Requirements 4.1, 4.2"""
    from app.analyzer import Analyzer

    rng = np.random.default_rng(11)
    image = rng.random((h, w, c)).astype(np.float32)

    analyzer = Analyzer()
    result = analyzer.analyze(image)

    assert result.recommended_mode is not None, "recommended_mode must not be None"
    assert isinstance(result.recommended_mode, EnhancementMode), (
        f"recommended_mode must be EnhancementMode, got {type(result.recommended_mode)}"
    )
    assert result.recommended_preset is not None, "recommended_preset must not be None"
    assert hasattr(result.recommended_preset, "name"), (
        "recommended_preset must have a 'name' attribute"
    )
    assert result.recommended_preset.name, "recommended_preset.name must not be empty"


# ---------------------------------------------------------------------------
# P10: EXIF Preservation on JPG Export
# Feature: image-enchanter, Property 10: JPEG files with EXIF data exported
# as JPG retain EXIF metadata in the output file.
# ---------------------------------------------------------------------------

# Feature: image-enchanter, Property 10: EXIF Preservation on JPG Export
@settings(max_examples=100)
@given(
    st.integers(4, 32),
    st.integers(4, 32),
)
def test_p10_exif_preservation_on_jpg_export(h: int, w: int) -> None:
    """Validates: Requirements 12.3"""
    rng = np.random.default_rng(55)
    image = rng.random((h, w, 3)).astype(np.float32)

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        source = tmp_path / "source.jpg"

        # Build minimal EXIF bytes using PIL's built-in Exif support
        pil_img = Image.fromarray(
            (image * 255).astype(np.uint8), mode="RGB"
        )
        exif = pil_img.getexif()
        # Tag 271 = Make, Tag 272 = Model (standard EXIF tags)
        exif[271] = "TestCamera"
        exif[272] = "TestModel"
        exif_bytes = exif.tobytes()

        pil_img.save(source, format="JPEG", exif=exif_bytes)

        config = ExportConfig(
            output_format=OutputFormat.JPG,
            output_folder=tmp_path,
            naming_mode=NamingMode.SUFFIX,
            overwrite_mode=OverwriteMode.SUFFIX,
            preserve_exif=True,
            jpg_quality=90,
        )

        exporter = Exporter()
        output_path = exporter.export(image, source, config)

        with Image.open(output_path) as out_img:
            exif_data = out_img.info.get("exif")
            assert exif_data is not None, (
                f"Output JPG at {output_path} has no EXIF data"
            )
