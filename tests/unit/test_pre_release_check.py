"""Unit tests for the pre-release build/deploy gate."""
from __future__ import annotations

import pytest

from tools.pre_release_check import _assert_matrix_release_ready, _remove_transient_matrix_markdown


def test_matrix_release_ready_accepts_no_blocking_cells():
    _assert_matrix_release_ready({
        "conclusion": {
            "blocking_count": 0,
            "totals": {"PASS": 45, "INCOMPATIBLE": 27, "SKIP": 24},
        }
    })


def test_matrix_release_ready_fails_on_blocking_cells():
    with pytest.raises(SystemExit, match="not release-ready"):
        _assert_matrix_release_ready({
            "conclusion": {
                "blocking_count": 1,
                "totals": {"PASS": 1, "FAIL": 1},
                "blocking_cells": [{"code": "A2"}],
            }
        })


def test_remove_transient_matrix_markdown(tmp_path):
    markdown = tmp_path / "backend_preset_matrix_report.md"
    markdown.write_text("temporary", encoding="utf-8")

    _remove_transient_matrix_markdown(tmp_path)

    assert not markdown.exists()
