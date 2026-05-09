#!/usr/bin/env python3
"""Run backend x preset checks one-by-one and write a release matrix report."""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from PIL import Image, ImageOps

sys.path.insert(0, str(Path(__file__).parent.parent))

from app.preset_registry import PresetRegistry  # noqa: E402
from enhance import enhance  # noqa: E402
from inference.registry import BackendType  # noqa: E402
from tools.preset_ab_test import _prepare_source, _save_bicubic_baseline  # noqa: E402


RUNNABLE_BACKENDS = {"auto", "opencv_sr", "onnx_directml", "onnx_cpu"}
DEFAULT_BACKENDS = tuple(backend.value for backend in BackendType)


def _split_csv(value: str) -> list[str]:
    items = [item.strip() for item in value.split(",") if item.strip()]
    return items


def _all_presets() -> list[str]:
    return [preset.name for preset in PresetRegistry().list_all()]


def _slug(value: str) -> str:
    text = re.sub(r"[^a-zA-Z0-9]+", "_", value.strip().lower()).strip("_")
    return text or "item"


def _backend_labels(backends: list[str]) -> dict[str, str]:
    return {backend: chr(ord("A") + index) for index, backend in enumerate(backends)}


def _preset_labels(presets: list[str]) -> dict[str, int]:
    return {preset: index + 1 for index, preset in enumerate(presets)}


def _result_status(report: dict[str, Any]) -> str:
    if report.get("skipped"):
        return "SKIP"
    if report.get("error"):
        error = str(report.get("error") or "")
        if (
            "not compatible with detected image type" in error
            or "Detected image type:" in error
            or " is only for " in error
        ):
            return "INCOMPATIBLE"
        return "FAIL"
    if report.get("fallback_used"):
        return "FALLBACK"

    final = report.get("final_verdict") or {}
    if final and not final.get("can_publish_as_enhanced", False):
        return "WEAK"

    saved = report.get("saved_file_validation") or {}
    if saved and saved.get("dimension_check_passed") is False:
        return "FAIL"

    return "PASS"


def _result_summary(code: str, backend: str, preset: str, report: dict[str, Any]) -> dict[str, Any]:
    final = report.get("final_verdict") or {}
    comparison = report.get("comparison_to_bicubic") or {}
    crop = comparison.get("crop_comparison") or {}
    quality = report.get("quality_score") or {}
    saved = report.get("saved_file_validation") or {}
    status = _result_status(report)
    return {
        "code": code,
        "backend": backend,
        "preset": preset,
        "status": status,
        "job_status": final.get("status") or report.get("status"),
        "publishable": bool(final.get("can_publish_as_enhanced", False)),
        "better_than_resize": bool(comparison.get("is_better_than_resize", False)),
        "dimension_ok": saved.get("dimension_check_passed"),
        "detail_gain_score": comparison.get("detail_gain_score"),
        "crop_detail_gain_score": crop.get("average_detail_gain_score"),
        "enhancement_score": quality.get("enhancement_score"),
        "sharpness_score": quality.get("sharpness_score"),
        "backend_used": report.get("backend"),
        "provider_used": report.get("provider_used"),
        "model_requested": report.get("model_requested"),
        "model_actual": report.get("model_actual"),
        "fallback_used": bool(report.get("fallback_used", False)),
        "fallback_reason": report.get("fallback_reason"),
        "output": report.get("output"),
        "error": report.get("error"),
        "skip_reason": report.get("skip_reason"),
    }


def _run_one(
    *,
    source: Path,
    output_dir: Path,
    scale: int,
    backend: str,
    preset: str,
    strict_ai_mode: bool,
) -> dict[str, Any]:
    if backend not in RUNNABLE_BACKENDS:
        return {
            "preset": preset,
            "backend": backend,
            "skipped": True,
            "skip_reason": "Backend is registered but not supported by enhance.py CLI runner.",
            "status": "skipped_backend_not_cli_supported",
        }

    output = output_dir / f"{source.stem}_{_slug(backend)}_{_slug(preset)}_x{scale}.png"
    report_path = output_dir / f"{source.stem}_{_slug(backend)}_{_slug(preset)}_x{scale}.report.json"
    run_args = SimpleNamespace(
        input=str(source),
        output=str(output),
        scale=scale,
        preset=preset,
        backend=backend,
        model="auto",
        report=str(report_path),
        debug=False,
        debug_dir="",
        processing_mode="ai_enhance",
        strict_ai_mode=strict_ai_mode,
    )
    try:
        return enhance(run_args)
    except Exception as exc:  # noqa: BLE001
        return {
            "preset": preset,
            "backend": backend,
            "output": str(output),
            "error": str(exc),
            "status": "failed_runtime_error",
        }


def _conclusions(results: list[dict[str, Any]]) -> dict[str, Any]:
    totals = Counter(item["status"] for item in results)
    by_backend = {}
    by_preset = {}

    for backend in dict.fromkeys(item["backend"] for item in results):
        backend_items = [item for item in results if item["backend"] == backend]
        counts = Counter(item["status"] for item in backend_items)
        by_backend[backend] = {
            "counts": dict(counts),
            "release_ready": counts.get("FAIL", 0) == 0 and counts.get("FALLBACK", 0) == 0,
        }

    for preset in dict.fromkeys(item["preset"] for item in results):
        preset_items = [item for item in results if item["preset"] == preset]
        counts = Counter(item["status"] for item in preset_items)
        by_preset[preset] = {
            "counts": dict(counts),
            "release_ready": counts.get("FAIL", 0) == 0 and counts.get("FALLBACK", 0) == 0,
        }

    blocking = [
        item
        for item in results
        if item["status"] in {"FAIL", "FALLBACK"}
    ]
    weak = [item for item in results if item["status"] == "WEAK"]
    skipped = [item for item in results if item["status"] == "SKIP"]
    incompatible = [item for item in results if item["status"] == "INCOMPATIBLE"]
    return {
        "totals": dict(totals),
        "blocking_count": len(blocking),
        "weak_count": len(weak),
        "skipped_count": len(skipped),
        "incompatible_count": len(incompatible),
        "release_ready": not blocking,
        "release_note": (
            "READY: no FAIL/FALLBACK cells in the backend-preset matrix."
            if not blocking
            else "NOT READY: resolve FAIL/FALLBACK cells before publishing."
        ),
        "by_backend": by_backend,
        "by_preset": by_preset,
        "blocking_cells": blocking,
        "weak_cells": weak,
        "skipped_cells": skipped,
        "incompatible_cells": incompatible,
    }


def _write_markdown_report(report: dict[str, Any], path: Path) -> None:
    backends: list[str] = report["backends"]
    presets: list[str] = report["presets"]
    backend_labels: dict[str, str] = report["backend_labels"]
    preset_labels: dict[str, int] = report["preset_labels"]
    results = {(item["backend"], item["preset"]): item for item in report["results"]}

    lines = [
        "# Backend x Preset Release Matrix",
        "",
        f"Input: `{report['input']}`",
        f"Working input: `{report['working_input']}`",
        f"Scale: `{report['scale_factor']}x`",
        f"Strict AI mode: `{report['strict_ai_mode']}`",
        "",
        "## Legend",
        "",
        "- `PASS`: run completed without resize fallback and passed publishability checks.",
        "- `WEAK`: run completed, but final verdict says it is not publishable/better than resize.",
        "- `FALLBACK`: run completed through resize/model fallback; review before publish.",
        "- `FAIL`: run crashed or failed validation.",
        "- `INCOMPATIBLE`: preset guard correctly rejected this image type.",
        "- `SKIP`: backend is registered but this CLI runner cannot execute it.",
        "",
        "## Backend Labels",
        "",
    ]
    lines.extend(f"- `{label}` = `{backend}`" for backend, label in backend_labels.items())
    lines.extend(["", "## Preset Labels", ""])
    lines.extend(f"- `{number}` = `{preset}`" for preset, number in preset_labels.items())
    lines.extend(["", "## Matrix", ""])

    header = ["Backend"] + [str(preset_labels[preset]) for preset in presets]
    lines.append("| " + " | ".join(header) + " |")
    lines.append("| " + " | ".join("---" for _ in header) + " |")
    for backend in backends:
        row = [f"{backend_labels[backend]} `{backend}`"]
        for preset in presets:
            item = results[(backend, preset)]
            row.append(f"{item['code']} {item['status']}")
        lines.append("| " + " | ".join(row) + " |")

    conclusion = report["conclusion"]
    lines.extend(
        [
            "",
            "## Conclusion",
            "",
            f"- Release status: **{conclusion['release_note']}**",
            f"- Totals: `{json.dumps(conclusion['totals'], sort_keys=True)}`",
            f"- Blocking cells: `{conclusion['blocking_count']}`",
            f"- Weak cells: `{conclusion['weak_count']}`",
            f"- Incompatible cells: `{conclusion['incompatible_count']}`",
            f"- Skipped cells: `{conclusion['skipped_count']}`",
        ]
    )
    if conclusion["blocking_cells"]:
        lines.extend(["", "### Blocking Cells", ""])
        for item in conclusion["blocking_cells"]:
            reason = item.get("error") or item.get("fallback_reason") or item.get("skip_reason") or ""
            lines.append(f"- `{item['code']}` `{item['backend']}` + `{item['preset']}`: {item['status']} {reason}")

    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_matrix(args: argparse.Namespace) -> dict[str, Any]:
    source = Path(args.input)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    presets = _split_csv(args.presets) if args.presets else _all_presets()
    backends = _split_csv(args.backends) if args.backends else list(DEFAULT_BACKENDS)
    backend_labels = _backend_labels(backends)
    preset_labels = _preset_labels(presets)

    working_source, preview_used = _prepare_source(
        source,
        output_dir,
        0 if args.full_size else args.max_input_side,
    )
    bicubic = _save_bicubic_baseline(working_source, output_dir, args.scale)

    results: list[dict[str, Any]] = []
    for backend in backends:
        for preset in presets:
            code = f"{backend_labels[backend]}{preset_labels[preset]}"
            raw_report = _run_one(
                source=working_source,
                output_dir=output_dir,
                scale=args.scale,
                backend=backend,
                preset=preset,
                strict_ai_mode=args.strict_ai_mode,
            )
            results.append(_result_summary(code, backend, preset, raw_report))

    report = {
        "input": str(source),
        "working_input": str(working_source),
        "preview_input_used": preview_used,
        "scale_factor": args.scale,
        "strict_ai_mode": args.strict_ai_mode,
        "backends": backends,
        "presets": presets,
        "backend_labels": backend_labels,
        "preset_labels": preset_labels,
        "bicubic_output": str(bicubic),
        "results": results,
        "conclusion": _conclusions(results),
    }

    report_path = output_dir / "backend_preset_matrix_report.json"
    markdown_path = output_dir / "backend_preset_matrix_report.md"
    report["report_path"] = str(report_path)
    report["markdown_report_path"] = str(markdown_path)
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    _write_markdown_report(report, markdown_path)
    return report


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run backend x preset release matrix checks.")
    parser.add_argument("input", help="Input image path")
    parser.add_argument("--output-dir", default="backend_preset_matrix_results")
    parser.add_argument("--scale", type=int, default=2, choices=[2, 4])
    parser.add_argument("--backends", default="", help="Comma-separated backends. Default: all registered backends.")
    parser.add_argument("--presets", default="", help="Comma-separated presets. Default: all presets.")
    parser.add_argument("--max-input-side", type=int, default=384)
    parser.add_argument("--full-size", action="store_true")
    parser.add_argument("--strict-ai-mode", dest="strict_ai_mode", action="store_true", default=True)
    parser.add_argument("--no-strict-ai-mode", dest="strict_ai_mode", action="store_false")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    report = run_matrix(args)
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
