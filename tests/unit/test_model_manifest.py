"""Unit tests for the model manifest and readiness helpers."""
from __future__ import annotations

from app.model_manifest import load_model_records, model_readiness_summary


def test_manifest_contains_required_swinir_model():
    records = load_model_records()

    assert "swinir_realworld_x2_onnx" in records
    assert records["swinir_realworld_x2_onnx"]["required"] is True
    assert records["swinir_realworld_x2_onnx"]["path"].startswith("app/models/onnx/swinir/")


def test_manifest_uses_new_realesrgan_model_directory():
    records = load_model_records()

    path = records["realesrgan_general_x2_via_x4_onnx"]["path"]
    assert path == "app/models/onnx/realesrgan/realesrgan_general_x2_via_x4_onnx.onnx"


def test_model_readiness_summary_has_required_fields():
    summary = model_readiness_summary()
    item = summary["swinir_realworld_x2_onnx"]

    assert {"name", "path", "required", "exists", "valid", "reason"}.issubset(item)
