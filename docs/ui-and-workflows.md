# UI and Workflows

The desktop UI is built with PySide6 and composed in `ui/main_window.py`.

## Main Panels

- `BatchPanel`: drag-and-drop queue, job list, per-job progress and status.
- `PreviewPanel`: before/after preview, crop selection, split view, zoom, and pan.
- `SettingsPanel`: backend, scale, processing mode, strict AI mode, preset, tiling, export format and naming.
- `EnhancementReportPanel`: model metadata, export validation, quality score, comparison score, and final verdict.
- `NotificationBar`: non-blocking warnings and status messages.

## Batch Flow

```text
Add files
  -> sync pending jobs with settings
  -> create pipeline per job
  -> run JobWorker in QThreadPool
  -> process image
  -> score quality
  -> export and validate
  -> update preview and report panel
```

## Auto Best Flow

When a job uses `Auto Best`, `ui/main_window.py` analyzes the image before model selection. The effective preset is replaced with the analyzer recommendation before routing.

This means reports may show an actual processing preset rather than `Auto Best` if the analyzer selected a concrete preset.

For portrait, selfie, and group-photo inputs, `Auto Best` resolves to portrait-safe routing first. It is designed to be fast: the current implementation uses analyzer routing plus `fast_max_input_side` rather than exhaustive full-image candidate rendering.

## Strict AI Mode

Strict AI mode prevents resize fallback from being treated as successful AI enhancement. When enabled, unavailable AI models or invalid backend/provider state should fail honestly instead of silently resizing.

## Statuses

Successful but nuanced statuses include:

- `completed_ai`
- `completed_ai_strong`
- `completed_ai_moderate`
- `completed_ai_weak`
- `completed_ai_not_better_than_resize`
- `completed_ai_cleaner_but_not_sharper`
- `completed_ai_beautify_only`
- `completed_ai_face_too_plastic`
- `completed_ai_failed_due_to_internal_downscale`
- `safe_resize_output`
- `completed_ai_model_fallback_used`
- `fallback_resize`

Failure statuses include:

- `failed_model_load`
- `failed_provider`
- `failed_export_validation`
- `failed_runtime_error`
- `cancelled`

## Preview Workflow

Preview work is handled by `app/preview_worker.py` and `ui/preview_panel.py`.

The design intent is to let users preview a smaller crop before committing to a full render. This is important because full-resolution AI enhancement may be slow on large images.

## Report Panel Behavior

`ui/enhancement_report_panel.py` translates report JSON into user-facing messages. It handles both older verdicts and new detailed verdicts such as `AI_PROCESSED_CLEANER_BUT_NOT_SHARPER`, `AI_ENHANCED_BEAUTIFY_ONLY`, and `AI_FACE_TOO_PLASTIC`.

When `AI_FACE_TOO_PLASTIC` appears, the UI explains that AI processing and export succeeded, but portrait quality is not safe because the face appears too smooth or artificial when zoomed.
