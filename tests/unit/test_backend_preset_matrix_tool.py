"""Unit tests for the backend x preset release matrix tool."""
from __future__ import annotations

from argparse import Namespace
from pathlib import Path
import sys

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from tools import backend_preset_matrix_test as matrix_tool


def test_labels_use_backend_letters_and_preset_numbers():
    assert matrix_tool._backend_labels(["opencv_sr", "onnx_cpu"]) == {
        "opencv_sr": "A",
        "onnx_cpu": "B",
    }
    assert matrix_tool._preset_labels(["Fast Upscale", "High Quality"]) == {
        "Fast Upscale": 1,
        "High Quality": 2,
    }


def test_result_status_marks_fallback_as_blocking():
    assert matrix_tool._result_status({"fallback_used": True}) == "FALLBACK"


def test_result_status_separates_expected_image_type_rejection():
    report = {
        "error": "Text Safe is only for text, documents, screenshots, or logos. Detected image type: general_photo."
    }

    assert matrix_tool._result_status(report) == "INCOMPATIBLE"


def test_conclusion_blocks_release_on_fail_or_fallback():
    results = [
        {"code": "A1", "backend": "opencv_sr", "preset": "Fast Upscale", "status": "PASS"},
        {"code": "A2", "backend": "opencv_sr", "preset": "High Quality", "status": "FALLBACK"},
    ]

    conclusion = matrix_tool._conclusions(results)

    assert conclusion["release_ready"] is False
    assert conclusion["blocking_count"] == 1
    assert conclusion["blocking_cells"][0]["code"] == "A2"


def test_run_matrix_writes_json_and_markdown_reports(tmp_path: Path, monkeypatch):
    source = tmp_path / "source.png"
    Image.fromarray(np.zeros((12, 12, 3), dtype=np.uint8)).save(source)

    def fake_enhance(args):
        output = Path(args.output)
        Image.fromarray(np.zeros((24, 24, 3), dtype=np.uint8)).save(output)
        return {
            "preset": args.preset,
            "backend": args.backend,
            "output": str(output),
            "fallback_used": False,
            "final_verdict": {
                "status": "completed_ai_strong",
                "can_publish_as_enhanced": True,
            },
            "comparison_to_bicubic": {
                "is_better_than_resize": True,
                "detail_gain_score": 1.0,
                "crop_comparison": {"average_detail_gain_score": 1.0},
            },
            "saved_file_validation": {"dimension_check_passed": True},
            "quality_score": {"enhancement_score": 7.0, "sharpness_score": 4.0},
            "model_requested": "auto",
            "model_actual": "test_model",
        }

    monkeypatch.setattr(matrix_tool, "enhance", fake_enhance)
    args = Namespace(
        input=str(source),
        output_dir=str(tmp_path / "matrix"),
        scale=2,
        backends="opencv_sr,onnx_cpu",
        presets="Fast Upscale,High Quality",
        max_input_side=0,
        full_size=True,
        strict_ai_mode=True,
    )

    report = matrix_tool.run_matrix(args)

    assert [item["code"] for item in report["results"]] == ["A1", "A2", "B1", "B2"]
    assert report["conclusion"]["release_ready"] is True
    assert Path(report["report_path"]).exists()
    markdown = Path(report["markdown_report_path"])
    assert markdown.exists()
    assert "A1 PASS" in markdown.read_text(encoding="utf-8")
