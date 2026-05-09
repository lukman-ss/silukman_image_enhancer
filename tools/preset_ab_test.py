#!/usr/bin/env python3
"""Run a safe sequential preset A/B test for one image.

The tool is intentionally sequential and uses a preview-sized input by default
so development checks do not load every model against a full-resolution photo.
Pass --full-size when you explicitly want the expensive production run.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from PIL import Image, ImageDraw, ImageOps

sys.path.insert(0, str(Path(__file__).parent.parent))

from enhance import enhance  # noqa: E402


DEFAULT_PRESETS = (
    "Portrait Natural",
    "Balanced HD",
    "Strong Detail",
    "Product HD",
    "Compressed WhatsApp Repair",
)


def _split_presets(value: str) -> list[str]:
    presets = [item.strip() for item in value.split(",") if item.strip()]
    return presets or list(DEFAULT_PRESETS)


def _slug(value: str) -> str:
    text = re.sub(r"[^a-zA-Z0-9]+", "_", value.strip().lower()).strip("_")
    return text or "preset"


def _prepare_source(source: Path, work_dir: Path, max_input_side: int) -> tuple[Path, bool]:
    """Create a smaller working copy when the input is larger than max_input_side."""
    if max_input_side <= 0:
        return source, False

    with Image.open(source) as img:
        img = ImageOps.exif_transpose(img)
        width, height = img.size
        longest = max(width, height)
        if longest <= max_input_side:
            return source, False

        ratio = max_input_side / float(longest)
        resized_size = (max(1, int(width * ratio)), max(1, int(height * ratio)))
        resized = img.convert("RGB").resize(resized_size, Image.Resampling.LANCZOS)

    preview_path = work_dir / f"{source.stem}_ab_preview.jpg"
    resized.save(preview_path, quality=95, subsampling=0)
    return preview_path, True


def _save_bicubic_baseline(source: Path, output_dir: Path, scale: int) -> Path:
    with Image.open(source) as img:
        img = ImageOps.exif_transpose(img).convert("RGB")
        width, height = img.size
        resized = img.resize((width * scale, height * scale), Image.Resampling.BICUBIC)

    output = output_dir / f"{source.stem}_bicubic_x{scale}.png"
    resized.save(output)
    return output


def _score_report(report: dict[str, Any]) -> float:
    if report.get("error"):
        return -10000.0

    final = report.get("final_verdict") or {}
    comparison = report.get("comparison_to_bicubic") or {}
    crop = comparison.get("crop_comparison") or {}
    quality = report.get("quality_score") or {}
    saved = report.get("saved_file_validation") or {}

    score = 0.0
    if final.get("can_publish_as_enhanced"):
        score += 1000.0
    if comparison.get("is_better_than_resize"):
        score += 400.0
    if saved.get("dimension_check_passed") is False:
        score -= 500.0
    if report.get("fallback_used"):
        score -= 1000.0

    score += float(comparison.get("detail_gain_score") or 0.0) * 5.0
    score += float(crop.get("average_detail_gain_score") or 0.0) * 3.0
    score += float(quality.get("enhancement_score") or 0.0) * 12.0
    score += float(quality.get("sharpness_score") or 0.0) * 8.0

    status = str(final.get("status") or report.get("status") or "")
    if status == "completed_ai_not_better_than_resize":
        score -= 300.0
    if status == "completed_ai_weak":
        score -= 100.0
    return score


def _result_summary(preset: str, report: dict[str, Any]) -> dict[str, Any]:
    final = report.get("final_verdict") or {}
    comparison = report.get("comparison_to_bicubic") or {}
    quality = report.get("quality_score") or {}
    crop = comparison.get("crop_comparison") or {}
    return {
        "preset": preset,
        "output": report.get("output"),
        "status": final.get("status") or report.get("status"),
        "label": final.get("label"),
        "can_publish_as_enhanced": bool(final.get("can_publish_as_enhanced")),
        "is_better_than_resize": bool(comparison.get("is_better_than_resize")),
        "detail_gain_score": comparison.get("detail_gain_score"),
        "crop_detail_gain_score": crop.get("average_detail_gain_score"),
        "enhancement_score": quality.get("enhancement_score"),
        "sharpness_score": quality.get("sharpness_score"),
        "model_requested": report.get("model_requested"),
        "model_actual": report.get("model_actual"),
        "backend": report.get("backend"),
        "provider_used": report.get("provider_used"),
        "model_strategy": report.get("model_strategy"),
        "model_routing_reason": report.get("model_routing_reason"),
        "selection_score": round(_score_report(report), 4),
        "error": report.get("error"),
    }


def _best_reason(summary: dict[str, Any]) -> str:
    if summary.get("error"):
        return "All preset runs failed; inspect the error fields."
    if summary.get("can_publish_as_enhanced") and summary.get("is_better_than_resize"):
        return "Best publishable result: export valid and crop/global metrics beat bicubic resize."
    if not summary.get("is_better_than_resize"):
        return "Highest scoring run, but still not better than bicubic resize."
    return "Highest scoring valid AI run."


def _pick_best_result(results: list[dict[str, Any]]) -> dict[str, Any]:
    summaries = [_result_summary(item["preset"], item["report"]) for item in results]
    if not summaries:
        return {}
    best = max(summaries, key=lambda item: item["selection_score"])
    return {
        "preset": best.get("preset"),
        "model": best.get("model_actual"),
        "score": best.get("selection_score"),
        "status": best.get("status"),
        "is_better_than_resize": best.get("is_better_than_resize"),
        "detail_gain_score": best.get("detail_gain_score"),
        "output": best.get("output"),
        "reason": _best_reason(best),
    }


def _labelled_thumb(path: Path, label: str, size: tuple[int, int]) -> Image.Image:
    with Image.open(path) as img:
        img = ImageOps.exif_transpose(img).convert("RGB")
        thumb = ImageOps.contain(img, size, Image.Resampling.LANCZOS)

    tile = Image.new("RGB", (size[0], size[1] + 28), "white")
    x = (size[0] - thumb.width) // 2
    y = (size[1] - thumb.height) // 2
    tile.paste(thumb, (x, y))
    draw = ImageDraw.Draw(tile)
    draw.rectangle((0, size[1], tile.width, tile.height), fill=(245, 245, 245))
    draw.text((8, size[1] + 7), label[:34], fill=(20, 20, 20))
    return tile


def _create_comparison_sheet(
    source: Path,
    bicubic: Path,
    results: list[dict[str, Any]],
    output_dir: Path,
) -> Path:
    panels: list[tuple[Path, str]] = [(source, "Original"), (bicubic, "Bicubic")]
    for item in results:
        report = item["report"]
        output = report.get("output")
        if output and Path(output).exists():
            panels.append((Path(output), item["preset"]))

    thumb_size = (260, 260)
    columns = 3
    tiles = [_labelled_thumb(path, label, thumb_size) for path, label in panels]
    rows = max(1, (len(tiles) + columns - 1) // columns)
    cell_w, cell_h = tiles[0].size
    sheet = Image.new("RGB", (columns * cell_w, rows * cell_h), (230, 230, 230))
    for index, tile in enumerate(tiles):
        x = (index % columns) * cell_w
        y = (index // columns) * cell_h
        sheet.paste(tile, (x, y))

    output = output_dir / "preset_ab_comparison_sheet.jpg"
    sheet.save(output, quality=95, subsampling=0)
    return output


def _run_one_preset(args: argparse.Namespace, source: Path, output_dir: Path, preset: str) -> dict[str, Any]:
    output = output_dir / f"{source.stem}_{_slug(preset)}_x{args.scale}.png"
    report = output_dir / f"{source.stem}_{_slug(preset)}_x{args.scale}.report.json"
    run_args = SimpleNamespace(
        input=str(source),
        output=str(output),
        scale=args.scale,
        preset=preset,
        backend=args.backend,
        model="auto",
        report=str(report),
        debug=False,
        debug_dir="",
        processing_mode="ai_enhance",
        strict_ai_mode=args.strict_ai_mode,
    )
    try:
        data = enhance(run_args)
    except Exception as exc:  # noqa: BLE001
        data = {
            "preset": preset,
            "output": str(output),
            "error": str(exc),
            "status": "failed_runtime_error",
        }
    return {"preset": preset, "report": data}


def run_batch(args: argparse.Namespace) -> dict[str, Any]:
    source = Path(args.input)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    working_source, preview_used = _prepare_source(
        source,
        output_dir,
        0 if args.full_size else args.max_input_side,
    )
    bicubic = _save_bicubic_baseline(working_source, output_dir, args.scale)

    results = [
        _run_one_preset(args, working_source, output_dir, preset)
        for preset in _split_presets(args.presets)
    ]
    summaries = [_result_summary(item["preset"], item["report"]) for item in results]
    sheet = _create_comparison_sheet(working_source, bicubic, results, output_dir)

    report = {
        "input": str(source),
        "working_input": str(working_source),
        "preview_input_used": preview_used,
        "scale_factor": args.scale,
        "backend": args.backend,
        "presets": _split_presets(args.presets),
        "bicubic_output": str(bicubic),
        "comparison_sheet": str(sheet),
        "results": summaries,
        "best_result": _pick_best_result(results),
    }

    report_path = output_dir / "preset_ab_test_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    report["report_path"] = str(report_path)
    return report


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run safe sequential preset A/B comparisons.")
    parser.add_argument("input", help="Input image path")
    parser.add_argument("--output-dir", default="preset_ab_results")
    parser.add_argument("--scale", type=int, default=2, choices=[2, 4])
    parser.add_argument("--backend", default="auto", choices=["auto", "onnx_directml", "onnx_cpu", "opencv_sr"])
    parser.add_argument("--presets", default=",".join(DEFAULT_PRESETS))
    parser.add_argument(
        "--max-input-side",
        type=int,
        default=768,
        help="Resize only the A/B working copy when the input is larger than this.",
    )
    parser.add_argument("--full-size", action="store_true", help="Run on the original full-resolution image.")
    parser.add_argument("--strict-ai-mode", dest="strict_ai_mode", action="store_true", default=True)
    parser.add_argument("--no-strict-ai-mode", dest="strict_ai_mode", action="store_false")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    report = run_batch(args)
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
