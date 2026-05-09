"""Unit tests for CLI compare tool."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image


@pytest.fixture
def temp_images(tmp_path):
    """Create temporary test images."""
    # Create before image (100x100)
    before = np.random.randint(0, 255, (100, 100, 3), dtype=np.uint8)
    before_path = tmp_path / "before.png"
    Image.fromarray(before).save(before_path)
    
    # Create after image (200x200) - scale 2
    after = np.random.randint(0, 255, (200, 200, 3), dtype=np.uint8)
    after_path = tmp_path / "after.png"
    Image.fromarray(after).save(after_path)
    
    return before_path, after_path


def test_compare_tool_basic_output(temp_images):
    """Test bahwa compare tool menghasilkan output yang benar."""
    before_path, after_path = temp_images
    
    # Run compare tool
    result = subprocess.run(
        [
            sys.executable,
            "tools/compare_images.py",
            str(before_path),
            str(after_path),
            "--scale", "2"
        ],
        capture_output=True,
        text=True
    )
    
    assert result.returncode == 0
    assert "Scale Pass:" in result.stdout
    assert "Sharpness Before:" in result.stdout
    assert "Noise Before:" in result.stdout
    assert "Enhancement Score:" in result.stdout
    assert "Verdict:" in result.stdout


def test_compare_tool_with_report(temp_images):
    """Test bahwa compare tool menyimpan JSON report."""
    before_path, after_path = temp_images
    
    # Run compare tool dengan --report
    result = subprocess.run(
        [
            sys.executable,
            "tools/compare_images.py",
            str(before_path),
            str(after_path),
            "--scale", "2",
            "--report"
        ],
        capture_output=True,
        text=True
    )
    
    assert result.returncode == 0
    
    # Check JSON report dibuat
    report_path = after_path.parent / f"{after_path.stem}_comparison_report.json"
    assert report_path.exists()
    
    # Validate JSON content
    with open(report_path) as f:
        report_data = json.load(f)
    
    assert "before" in report_data
    assert "after" in report_data
    assert "scale_factor" in report_data
    assert report_data["scale_factor"] == 2
    assert "dimensions" in report_data
    assert "scale_pass" in report_data
    assert "metrics" in report_data
    assert "quality_report" in report_data


def test_compare_tool_with_crops(temp_images):
    """Test bahwa compare tool mengekspor crop comparisons."""
    before_path, after_path = temp_images
    
    # Run compare tool dengan --crops
    result = subprocess.run(
        [
            sys.executable,
            "tools/compare_images.py",
            str(before_path),
            str(after_path),
            "--scale", "2",
            "--crops", "center,detail"
        ],
        capture_output=True,
        text=True
    )
    
    assert result.returncode == 0
    
    # Check crop comparisons dibuat
    crop_dir = after_path.parent / "crop_comparisons"
    assert crop_dir.exists()
    assert (crop_dir / "crop_comparison_center.png").exists()
    assert (crop_dir / "crop_comparison_detail.png").exists()


def test_compare_tool_scale_pass_yes(tmp_path):
    """Test Scale Pass: YES untuk dimensi yang benar."""
    # Create images dengan dimensi yang benar
    before = np.random.randint(0, 255, (100, 100, 3), dtype=np.uint8)
    before_path = tmp_path / "before.png"
    Image.fromarray(before).save(before_path)
    
    # After dengan scale 4 (400x400)
    after = np.random.randint(0, 255, (400, 400, 3), dtype=np.uint8)
    after_path = tmp_path / "after.png"
    Image.fromarray(after).save(after_path)
    
    result = subprocess.run(
        [
            sys.executable,
            "tools/compare_images.py",
            str(before_path),
            str(after_path),
            "--scale", "4"
        ],
        capture_output=True,
        text=True
    )
    
    assert result.returncode == 0
    assert "Scale Pass:        YES" in result.stdout


def test_compare_tool_scale_pass_no(tmp_path):
    """Test Scale Pass: NO untuk dimensi yang salah."""
    # Create images dengan dimensi yang salah
    before = np.random.randint(0, 255, (100, 100, 3), dtype=np.uint8)
    before_path = tmp_path / "before.png"
    Image.fromarray(before).save(before_path)
    
    # After dengan dimensi yang tidak sesuai scale 4
    after = np.random.randint(0, 255, (300, 300, 3), dtype=np.uint8)
    after_path = tmp_path / "after.png"
    Image.fromarray(after).save(after_path)
    
    result = subprocess.run(
        [
            sys.executable,
            "tools/compare_images.py",
            str(before_path),
            str(after_path),
            "--scale", "4"
        ],
        capture_output=True,
        text=True
    )
    
    assert result.returncode == 0
    assert "Scale Pass:        NO" in result.stdout


def test_compare_tool_missing_input_file():
    """Test error handling untuk file yang tidak ada."""
    result = subprocess.run(
        [
            sys.executable,
            "tools/compare_images.py",
            "nonexistent_before.png",
            "nonexistent_after.png",
            "--scale", "2"
        ],
        capture_output=True,
        text=True
    )
    
    assert result.returncode == 1
    assert "Error" in result.stderr


def test_compare_tool_invalid_crop_type(temp_images):
    """Test warning untuk crop type yang tidak dikenal."""
    before_path, after_path = temp_images
    
    result = subprocess.run(
        [
            sys.executable,
            "tools/compare_images.py",
            str(before_path),
            str(after_path),
            "--scale", "2",
            "--crops", "invalid_type"
        ],
        capture_output=True,
        text=True
    )
    
    assert result.returncode == 0
    assert "Warning: Unknown crop type" in result.stderr
