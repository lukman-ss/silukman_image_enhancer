#!/usr/bin/env python3
"""Pre-build/pre-deploy gate for release-critical UI and matrix checks."""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MATRIX_INPUT = PROJECT_ROOT / "samples" / "input" / "silukman_test_001_portrait_input.jpg"
DEFAULT_MATRIX_OUTPUT_DIR = PROJECT_ROOT / "scratch_publish_matrix"


def _run_command(command: list[str], *, cwd: Path = PROJECT_ROOT) -> None:
    print(f"[pre-release] running: {' '.join(command)}", flush=True)
    subprocess.run(command, cwd=str(cwd), check=True)


def _load_matrix_report(output_dir: Path) -> dict:
    report_path = output_dir / "backend_preset_matrix_report.json"
    if not report_path.exists():
        raise FileNotFoundError(f"Matrix report not found: {report_path}")
    return json.loads(report_path.read_text(encoding="utf-8"))


def _assert_matrix_release_ready(report: dict) -> None:
    conclusion = report.get("conclusion") or {}
    blocking_count = int(conclusion.get("blocking_count") or 0)
    totals = conclusion.get("totals") or {}
    if blocking_count:
        blocking = conclusion.get("blocking_cells") or []
        cells = ", ".join(str(item.get("code")) for item in blocking[:10])
        raise SystemExit(
            "Backend-preset matrix is not release-ready: "
            f"blocking_count={blocking_count}, totals={totals}, cells={cells}"
        )
    print(
        "[pre-release] matrix ready: "
        f"totals={totals}, incompatible={conclusion.get('incompatible_count')}, "
        f"skipped={conclusion.get('skipped_count')}",
        flush=True,
    )


def _remove_transient_matrix_markdown(output_dir: Path) -> None:
    markdown_path = output_dir / "backend_preset_matrix_report.md"
    if markdown_path.exists():
        markdown_path.unlink()


def run_pre_release_checks(args: argparse.Namespace) -> None:
    python = sys.executable

    if not args.skip_component_widgets:
        _run_command([
            python,
            "-m",
            "pytest",
            "tests_risky/ui/test_component_widgets.py",
            "-q",
        ])

    if not args.skip_backend_preset_matrix:
        matrix_input = Path(args.matrix_input)
        if not matrix_input.is_absolute():
            matrix_input = PROJECT_ROOT / matrix_input
        matrix_output_dir = Path(args.matrix_output_dir)
        if not matrix_output_dir.is_absolute():
            matrix_output_dir = PROJECT_ROOT / matrix_output_dir

        command = [
            python,
            "tools/backend_preset_matrix_test.py",
            str(matrix_input),
            "--output-dir",
            str(matrix_output_dir),
            "--max-input-side",
            str(args.max_input_side),
            "--scale",
            str(args.scale),
        ]
        if args.matrix_backends:
            command.extend(["--backends", args.matrix_backends])
        if args.matrix_presets:
            command.extend(["--presets", args.matrix_presets])
        _run_command(command)
        _assert_matrix_release_ready(_load_matrix_report(matrix_output_dir))
        _remove_transient_matrix_markdown(matrix_output_dir)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run release-critical checks before build/deploy.",
    )
    parser.add_argument("--matrix-input", default=str(DEFAULT_MATRIX_INPUT))
    parser.add_argument("--matrix-output-dir", default=str(DEFAULT_MATRIX_OUTPUT_DIR))
    parser.add_argument("--matrix-backends", default="", help="Optional comma-separated backend subset.")
    parser.add_argument("--matrix-presets", default="", help="Optional comma-separated preset subset.")
    parser.add_argument("--max-input-side", type=int, default=128)
    parser.add_argument("--scale", type=int, default=2, choices=[2, 4])
    parser.add_argument("--skip-component-widgets", action="store_true")
    parser.add_argument("--skip-backend-preset-matrix", action="store_true")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    run_pre_release_checks(args)
    print("[pre-release] all checks passed", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
