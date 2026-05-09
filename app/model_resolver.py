"""Resolve enhancement models and keep resize-only fallbacks honest."""
from __future__ import annotations

import logging
import os

from app.models import ProcessingMode
from app.model_registry import (
    ModelSpec,
    get_model_specs,
    model_file_exists,
    resolve_model_path,
)

logger = logging.getLogger(__name__)


class ModelNotFoundError(Exception):
    """Raised when a model id is not registered."""


class ModelFileNotFoundError(Exception):
    """Raised when an explicitly requested model file is missing."""


class AIModelUnavailableError(Exception):
    """Raised when strict AI processing cannot use a real enhancement model."""


class BackendProviderError(AIModelUnavailableError):
    """Raised when the selected acceleration provider cannot be used."""


BACKEND_PRIORITY: tuple[str, ...] = (
    "onnx_directml",
    "ncnn_vulkan",
    "onnx_cuda",
    "opencv_sr",
    "onnx_cpu",
    "resize",
)


_SPECS: dict[str, ModelSpec] = get_model_specs()

# Compatibility surface used by the existing tests and UI code.
MODEL_MAP: dict[str, dict] = {
    model_id: spec.to_config(spec.backend[0] if spec.backend else "")
    for model_id, spec in _SPECS.items()
}


def _available_model_ids() -> str:
    return ", ".join(sorted(_SPECS))


def _spec_or_raise(model_id: str) -> ModelSpec:
    try:
        return _SPECS[model_id]
    except KeyError:
        raise ModelNotFoundError(
            f"Model '{model_id}' tidak ditemukan. Model tersedia: {_available_model_ids()}"
        ) from None


def _fallback_id(scale: int) -> str:
    return f"directml_resize_fallback_x{scale}"


def resize_fallback_allowed(
    processing_mode: ProcessingMode | str | None,
    strict_ai_mode: bool = True,
) -> bool:
    """Return whether resize may be used without failing the job."""
    mode = _coerce_processing_mode(processing_mode)
    if mode in {ProcessingMode.RESIZE_ONLY, ProcessingMode.PREVIEW}:
        return True
    return not strict_ai_mode


def _coerce_processing_mode(processing_mode: ProcessingMode | str | None) -> ProcessingMode:
    if isinstance(processing_mode, ProcessingMode):
        return processing_mode
    if isinstance(processing_mode, str):
        try:
            return ProcessingMode(processing_mode)
        except ValueError:
            return ProcessingMode.AI_ENHANCE
    return ProcessingMode.AI_ENHANCE


def _strict_failure_message() -> str:
    return "AI enhancer model failed. Resize fallback disabled for High Quality."


def _opencv_id(model_id: str, scale: int) -> str:
    if model_id.startswith("opencv_fast_x"):
        return f"opencv_fast_x{scale}"
    return f"opencv_edsr_x{scale}"


def _find_installed_real_model(
    *,
    scale: int,
    backend_type: str,
    image_type: str = "photo",
    allow_opencv: bool = True,
) -> ModelSpec | None:
    """Find an installed real SR model for a backend, preferring Real-ESRGAN."""
    preferred_algorithms = ("realesrgan", "swinir", "edsr", "bsrgan", "realcugan")

    candidates = [
        spec
        for spec in _SPECS.values()
        if spec.scale == scale
        and spec.is_real_enhancer
        and spec.type == "super_resolution"
        and backend_type in spec.backend
        and (allow_opencv or backend_type != "opencv_sr")
        and model_file_exists(spec)
        and (spec.input_type in (image_type, "generic", "photo") or image_type == "auto")
    ]
    candidates.sort(
        key=lambda item: (
            preferred_algorithms.index(item.algorithm)
            if item.algorithm in preferred_algorithms
            else len(preferred_algorithms),
            item.id,
        )
    )
    return candidates[0] if candidates else None


def _find_any_installed_real_model(
    *,
    scale: int,
    image_type: str = "photo",
    excluded_backends: set[str] | None = None,
) -> tuple[ModelSpec, str] | None:
    """Find a real enhancer on any installed backend, used before failing strict AI."""
    excluded = excluded_backends or set()
    for backend_type in BACKEND_PRIORITY:
        if backend_type in excluded or backend_type == "resize":
            continue
        if backend_type in {"ncnn_vulkan", "onnx_cuda"}:
            continue
        spec = _find_installed_real_model(
            scale=scale,
            backend_type=backend_type,
            image_type=image_type,
            allow_opencv=True,
        )
        if spec is not None:
            return spec, backend_type
    return None


def _unique(items: list[str]) -> list[str]:
    seen: set[str] = set()
    result: list[str] = []
    for item in items:
        if item and item not in seen:
            seen.add(item)
            result.append(item)
    return result


def _preset_candidate_ids(preset: object | None, requested_model: str) -> list[str]:
    candidates = []
    if preset is not None:
        raw_candidates = getattr(preset, "model_candidates", None)
        if isinstance(raw_candidates, list):
            candidates.extend(str(item) for item in raw_candidates)
    if requested_model != "auto":
        candidates.insert(0, requested_model)
    return _unique(candidates)


def _backend_order_for_candidate(
    spec: ModelSpec,
    *,
    selected_backend: str,
    preferred_backend: str | None,
) -> list[str]:
    choices: list[str] = []
    if preferred_backend and preferred_backend in spec.backend:
        choices.append(preferred_backend)
    if selected_backend != "auto" and selected_backend in spec.backend:
        choices.append(selected_backend)
    for backend_type in BACKEND_PRIORITY:
        if backend_type in spec.backend and backend_type != "resize":
            choices.append(backend_type)
    for backend_type in spec.backend:
        if backend_type != "resize":
            choices.append(str(backend_type))
    return _unique(choices)


def _scale_adapter_for_candidate(
    preset: object | None,
    spec: ModelSpec,
    requested_scale: int,
) -> dict | None:
    """Return scale-adapter metadata when a preset may adapt a native x4 model."""
    if preset is None or not bool(getattr(preset, "allow_scale_adapter", False)):
        return None
    if spec.scale <= requested_scale:
        return None
    if spec.scale != 4 or requested_scale != 2:
        return None
    return {
        "used": True,
        "model_native_scale": spec.scale,
        "requested_scale": requested_scale,
        "final_scale": requested_scale,
        "downscale_method": "lanczos",
    }


def _select_preset_strategy_model(
    *,
    preset: object | None,
    requested_model: str,
    selected_backend: str,
    scale: int,
) -> tuple[ModelSpec, str, str, list[str], dict | None] | None:
    """Select from a preset-specific candidate chain before generic fallback."""
    candidate_ids = _preset_candidate_ids(preset, requested_model)
    if preset is None or not candidate_ids:
        return None

    preset_name = str(getattr(preset, "name", "Preset"))
    allow_model_fallback = bool(getattr(preset, "allow_model_fallback", True))
    preferred_backend = getattr(preset, "preferred_backend", None)
    preferred_backend = str(preferred_backend) if preferred_backend else None
    strategy = str(getattr(preset, "model_strategy", "") or "preset-model-routing")
    skipped: list[str] = []
    missing_models: list[str] = []

    for index, candidate_id in enumerate(candidate_ids):
        try:
            spec = _spec_or_raise(candidate_id)
        except ModelNotFoundError:
            skipped.append(f"{candidate_id}: not registered")
            if index == 0 and not allow_model_fallback:
                raise AIModelUnavailableError(
                    f"Preset '{preset_name}' requires model '{candidate_id}', but it is not registered."
                )
            continue
        scale_adapter = None
        if spec.scale != scale:
            scale_adapter = _scale_adapter_for_candidate(preset, spec, scale)
        if spec.scale != scale and scale_adapter is None:
            skipped.append(f"{candidate_id}: scale {spec.scale}x != requested {scale}x")
            if index == 0 and not allow_model_fallback:
                raise AIModelUnavailableError(
                    f"Preset '{preset_name}' requires '{candidate_id}' at {spec.scale}x. "
                    f"Requested scale is {scale}x and model fallback is disabled."
                )
            continue
        if not spec.is_real_enhancer or spec.type != "super_resolution":
            skipped.append(f"{candidate_id}: not a real SR model")
            if index == 0 and not allow_model_fallback:
                raise AIModelUnavailableError(
                    f"Preset '{preset_name}' requires a real SR model, but '{candidate_id}' is not one."
                )
            continue
        if spec.path and not model_file_exists(spec):
            skipped.append(f"{candidate_id}: model file missing")
            missing_models.append(candidate_id)
            if index == 0 and not allow_model_fallback:
                raise AIModelUnavailableError(
                    f"Preset '{preset_name}' requires missing model '{candidate_id}'. "
                    "Run: python app/scripts/download_models.py --required-only"
                )
            continue

        for backend_type in _backend_order_for_candidate(
            spec,
            selected_backend=selected_backend,
            preferred_backend=preferred_backend,
        ):
            if backend_type in {"ncnn_vulkan", "onnx_cuda"}:
                continue
            reason = (
                f"Preset '{preset_name}' routed to '{spec.id}' on '{backend_type}' "
                f"using strategy '{strategy}'."
            )
            if scale_adapter is not None:
                reason += (
                    f" Native {spec.scale}x model will be adapted to requested "
                    f"{scale}x output with Lanczos downscale."
                )
            if skipped:
                reason += " Skipped candidates: " + "; ".join(skipped[:4]) + "."
            return spec, backend_type, reason, missing_models, scale_adapter

        skipped.append(f"{candidate_id}: no supported backend")
        if index == 0 and not allow_model_fallback:
            raise AIModelUnavailableError(
                f"Preset '{preset_name}' requires '{candidate_id}', but no supported backend is available."
            )

    logger.warning(
        "[MODEL ROUTER] No preset candidate usable for preset=%s scale=%sx. Skipped: %s",
        preset_name,
        scale,
        "; ".join(skipped) if skipped else "none",
    )
    return None


def select_model(
    image=None,
    preset=None,
    backend: str = "auto",
    scale: int = 2,
    model: str = "auto",
    image_type: str = "photo",
    processing_mode: ProcessingMode | str | None = None,
    strict_ai_mode: bool = True,
    allow_fallback: bool | None = None,
) -> tuple[str, str, dict]:
    """Select a real enhancer first, using resize only as an explicit fallback.

    Returns ``(model_path, backend_type, config)``. The returned config always
    includes ``model_type``, ``is_real_enhancer``, and ``fallback``.
    """
    del image  # Reserved for future analyzer-driven selection.

    mode = _coerce_processing_mode(processing_mode)
    fallback_ok = resize_fallback_allowed(mode, strict_ai_mode) if allow_fallback is None else allow_fallback

    requested_model = model
    if requested_model == "auto" and preset is not None:
        requested_model = getattr(preset, "model_id", "auto")

    backend_order = (
        [backend]
        if backend != "auto"
        else [item for item in BACKEND_PRIORITY if item != "resize"]
    )

    # Enhanced logging for model selection decision tree
    logger.info("[MODEL SELECTION] Starting model selection process")
    logger.info("[MODEL SELECTION] Parameters: backend=%s, scale=%sx, model=%s, image_type=%s, mode=%s",
                backend, scale, requested_model, image_type, mode.value)
    logger.info("[MODEL SELECTION] Fallback allowed: %s, Strict AI mode: %s", fallback_ok, strict_ai_mode)

    preset_choice = _select_preset_strategy_model(
        preset=preset,
        requested_model=requested_model,
        selected_backend=backend,
        scale=scale,
    )
    if preset_choice is not None:
        spec, backend_type, reason, missing_models, scale_adapter = preset_choice
        return _resolved(
            spec,
            backend_type,
            fallback_used=False,
            fallback_reason=reason if (spec.id != requested_model or backend_type != backend) else None,
            requested_model=requested_model,
            processing_mode=mode,
            strict_ai_mode=strict_ai_mode,
            model_strategy=str(getattr(preset, "model_strategy", "") or ""),
            model_candidates=_preset_candidate_ids(preset, requested_model),
            model_routing_reason=reason,
            missing_models=missing_models,
            scale_adapter=scale_adapter,
        )
    
    # If requested model is opencv-specific but backend is not opencv_sr, find alternative.
    # We preserve the original requested_model name so that _resolved() can correctly
    # detect the model switch and set ai_model_switched / model_switch_type.
    original_requested_model = requested_model  # always keep the user's original request
    if requested_model != "auto" and backend != "auto" and backend != "opencv_sr":
        try:
            requested_spec = _spec_or_raise(requested_model)
            if "opencv_sr" in requested_spec.backend and backend not in requested_spec.backend:
                logger.warning(
                    f"[MODEL SELECTION] Model '{requested_model}' is OpenCV-only but backend '{backend}' selected."
                )
                logger.warning(f"[MODEL SELECTION] Model '{requested_model}' supports backends: {requested_spec.backend}")
                logger.warning(f"[MODEL SELECTION] Looking for alternative model for {backend}...")
                
                # Find alternative model for the selected backend
                alt_spec = _find_installed_real_model(
                    scale=scale,
                    backend_type=backend,
                    image_type=image_type,
                    allow_opencv=False,
                )
                if alt_spec:
                    logger.info(f"[MODEL SELECTION] Found alternative model: {alt_spec.id} for backend {backend}")
                    logger.info(f"[MODEL SELECTION] Alternative model algorithm: {alt_spec.algorithm}, scale: {alt_spec.scale}x")
                    # Use the alternative model for resolution, but keep original_requested_model
                    # so _resolved() can detect the switch correctly.
                    return _resolved(
                        alt_spec,
                        backend,
                        fallback_used=False,
                        fallback_reason=(
                            f"Model '{original_requested_model}' is OpenCV-only and not compatible with "
                            f"backend '{backend}'. Switched to '{alt_spec.id}' (AI model, {backend} backend)."
                        ),
                        requested_model=original_requested_model,
                        processing_mode=mode,
                        strict_ai_mode=strict_ai_mode,
                    )
                else:
                    logger.warning(f"[MODEL SELECTION] No alternative model found for {backend}, will try fallback")
                    logger.warning(f"[MODEL SELECTION] Available models for {backend} at {scale}x:")
                    for model_id, spec in _SPECS.items():
                        if spec.scale == scale and backend in spec.backend:
                            logger.warning(f"[MODEL SELECTION]   - {model_id}: exists={model_file_exists(spec)}")
        except ModelNotFoundError:
            logger.warning(f"[MODEL SELECTION] Requested model '{requested_model}' not found in registry")
            pass

    if requested_model != "auto":
        logger.info(f"[MODEL SELECTION] Attempting to use requested model: {requested_model}")
        try:
            requested_spec = _spec_or_raise(requested_model)
            logger.info(f"[MODEL SELECTION] Requested model found in registry")
            logger.info(f"[MODEL SELECTION] Model details: algorithm={requested_spec.algorithm}, scale={requested_spec.scale}x, backends={requested_spec.backend}")
        except ModelNotFoundError:
            logger.error(f"[MODEL SELECTION] Requested model '{requested_model}' not found in registry")
            logger.error(f"[MODEL SELECTION] Available models: {_available_model_ids()}")
            requested_spec = None
        if requested_spec is not None:
            for backend_type in backend_order:
                logger.debug(f"[MODEL SELECTION] Checking backend: {backend_type}")
                if backend_type not in requested_spec.backend:
                    logger.debug(f"[MODEL SELECTION] Backend {backend_type} not supported by model {requested_model}")
                    logger.debug(f"[MODEL SELECTION] Model supports: {requested_spec.backend}")
                    continue
                if requested_spec.scale != scale:
                    logger.debug(f"[MODEL SELECTION] Scale mismatch: model={requested_spec.scale}x, requested={scale}x")
                    continue
                if requested_spec.path and not model_file_exists(requested_spec):
                    logger.warning(f"[MODEL SELECTION] Model file not found: {requested_spec.path}")
                    continue
                if not requested_spec.is_real_enhancer and not fallback_ok:
                    logger.error(f"[MODEL SELECTION] Model is not a real enhancer and fallback not allowed")
                    raise AIModelUnavailableError(_strict_failure_message())
                
                logger.info(f"[MODEL SELECTION] Successfully matched requested model with backend {backend_type}")
                return _resolved(
                    requested_spec,
                    backend_type,
                    fallback_used=requested_spec.fallback and mode != ProcessingMode.RESIZE_ONLY,
                    requested_model=requested_model,
                    processing_mode=mode,
                    strict_ai_mode=strict_ai_mode,
                )

    logger.info("[MODEL SELECTION] Requested model not found or set to 'auto', searching for installed models")
    for backend_type in backend_order:
        logger.debug(f"[MODEL SELECTION] Trying backend: {backend_type}")
        if backend_type in {"ncnn_vulkan", "onnx_cuda"}:
            logger.debug(f"[MODEL SELECTION] Skipping unsupported backend: {backend_type}")
            continue
        if backend_type == "opencv_sr":
            spec = _find_installed_real_model(
                scale=scale,
                backend_type=backend_type,
                image_type=image_type,
            )
        elif backend_type in {"onnx_directml", "onnx_cpu"}:
            spec = _find_installed_real_model(
                scale=scale,
                backend_type=backend_type,
                image_type=image_type,
                allow_opencv=False,
            )
        else:
            spec = None
        
        if spec is not None:
            logger.info(f"[MODEL SELECTION] Found installed model: {spec.id} for backend {backend_type}")
            logger.info(f"[MODEL SELECTION] Model details: algorithm={spec.algorithm}, scale={spec.scale}x, type={spec.type}")
            return _resolved(
                spec,
                backend_type,
                fallback_used=False,
                requested_model=requested_model,
                processing_mode=mode,
                strict_ai_mode=strict_ai_mode,
            )
        else:
            logger.debug(f"[MODEL SELECTION] No installed model found for backend {backend_type} at scale {scale}x")

    logger.warning("[MODEL SELECTION] No installed model found in preferred backends")
    
    if not fallback_ok:
        logger.info("[MODEL SELECTION] Fallback not allowed, searching for real model on alternative backends")
        real_fallback = _find_any_installed_real_model(
            scale=scale,
            image_type=image_type,
            excluded_backends=set(backend_order),
        )
        if real_fallback is not None:
            spec, real_backend = real_fallback
            logger.warning(
                "[MODEL SELECTION] Selected backend '%s' has no installed real model; using real model '%s' on '%s'.",
                backend,
                spec.id,
                real_backend,
            )
            logger.info(f"[MODEL SELECTION] Alternative backend model: algorithm={spec.algorithm}, scale={spec.scale}x")
            return _resolved(
                spec,
                real_backend,
                fallback_used=False,
                fallback_reason=(
                    f"Selected backend {backend} has no installed real model; "
                    f"used {real_backend} real AI model instead."
                ),
                requested_model=requested_model,
                processing_mode=mode,
                strict_ai_mode=strict_ai_mode,
            )

        logger.error("[MODEL SELECTION] No real AI model available for any backend")
        logger.error(
            "[STATUS] failed_model_unavailable: no real model for backend=%s scale=%sx requested=%s",
            backend,
            scale,
            requested_model,
        )
        logger.error("[ERROR] Available models for scale %sx:", scale)
        for model_id, spec in _SPECS.items():
            if spec.scale == scale and backend in spec.backend:
                exists = model_file_exists(spec)
                logger.error(f"[ERROR]   {model_id}: is_real={spec.is_real_enhancer}, exists={exists}, path={spec.path}")
        logger.error("[ERROR] Requested model '%s' is not available for backend '%s'", requested_model, backend)
        logger.error("[ERROR] Please select 'OpenCV SR' backend for presets using EDSR models")
        logger.error("[ERROR] Or install Real-ESRGAN/SwinIR models for DirectML backend")
        raise AIModelUnavailableError(_strict_failure_message())

    logger.warning("[MODEL SELECTION] Using resize fallback (no AI enhancement)")
    fallback_backend = "onnx_cpu" if backend == "auto" else backend
    if fallback_backend not in {"onnx_directml", "onnx_cpu"}:
        logger.warning(f"[MODEL SELECTION] Backend {fallback_backend} not suitable for fallback, using onnx_cpu")
        fallback_backend = "onnx_cpu"
    fallback = _spec_or_raise(_fallback_id(scale))
    logger.info(f"[MODEL SELECTION] Fallback model: {fallback.id} on backend {fallback_backend}")
    return _resolved(
        fallback,
        fallback_backend,
        fallback_used=mode != ProcessingMode.RESIZE_ONLY,
        fallback_reason="AI model failed to load",
        requested_model=requested_model,
        processing_mode=mode,
        strict_ai_mode=strict_ai_mode,
    )


def _resolved(
    spec: ModelSpec,
    backend_type: str,
    fallback_used: bool | None = None,
    fallback_reason: str | None = None,
    requested_model: str | None = None,
    processing_mode: ProcessingMode | str | None = None,
    strict_ai_mode: bool = True,
    model_strategy: str = "",
    model_candidates: list[str] | None = None,
    model_routing_reason: str | None = None,
    missing_models: list[str] | None = None,
    scale_adapter: dict | None = None,
) -> tuple[str, str, dict]:
    config = spec.to_config(backend_type)
    if scale_adapter:
        requested_scale = int(scale_adapter.get("requested_scale") or spec.scale)
        config["native_scale"] = spec.scale
        config["model_native_scale"] = spec.scale
        config["requested_scale"] = requested_scale
        config["output_scale"] = requested_scale
        config["scale_adapter"] = dict(scale_adapter)
    else:
        config["native_scale"] = spec.scale
        config["model_native_scale"] = spec.scale
        config["requested_scale"] = int(config.get("output_scale") or spec.scale)
        config["scale_adapter"] = {
            "used": False,
            "model_native_scale": spec.scale,
            "requested_scale": int(config.get("output_scale") or spec.scale),
            "final_scale": int(config.get("output_scale") or spec.scale),
            "downscale_method": None,
        }
    if fallback_used is not None:
        config["fallback"] = fallback_used
    
    model_requested = requested_model or spec.id
    model_actual = spec.id
    
    config["model_requested"] = model_requested
    config["model_actual"] = model_actual
    config["fallback_reason"] = fallback_reason
    config["processing_mode"] = _coerce_processing_mode(processing_mode).value
    config["strict_ai_mode"] = strict_ai_mode
    config["model_strategy"] = model_strategy
    config["model_candidates"] = model_candidates or []
    config["model_routing_reason"] = model_routing_reason
    config["missing_models"] = missing_models or []
    config["download_attempted"] = False
    config["download_success"] = False
    config["download_failed_reason"] = None
    
    # Determine model_switch_type: distinguish AI model switch from resize fallback
    model_switch_type = None
    ai_model_switched = False
    if model_requested != model_actual:
        if spec.is_real_enhancer:
            # AI model changed but still using AI
            model_switch_type = "ai_model_switch"
            ai_model_switched = True
            if not fallback_reason:
                # Generate detailed explanation for AI model switch
                fallback_reason = (
                    f"Model switched from '{model_requested}' to '{model_actual}' "
                    f"(both are AI models, using {backend_type} backend)"
                )
        else:
            # Resize fallback is used (no AI)
            model_switch_type = "resize_fallback"
            ai_model_switched = False
            if not fallback_reason:
                fallback_reason = "AI model unavailable, using resize fallback"
    
    config["model_switch_type"] = model_switch_type
    config["ai_model_switched"] = ai_model_switched
    config["model_fallback_used"] = bool(model_switch_type == "ai_model_switch")
    config["model_fallback_reason"] = fallback_reason if model_switch_type == "ai_model_switch" else None
    config["fallback_reason"] = fallback_reason
    
    model_path = resolve_model_path(spec.path)
    
    # Enhanced logging for model selection decisions
    logger.info("[MODEL SELECTION] ========================================")
    logger.info("[MODEL] Requested model: %s", model_requested)
    logger.info("[MODEL] Actual model: %s", model_actual)
    logger.info("[MODEL] Backend: %s", backend_type)
    logger.info("[MODEL] Full path: %s", model_path or "<none>")
    logger.info("[MODEL] File exists: %s", bool(not spec.path or os.path.exists(model_path)))
    logger.info("[RESULT] Real enhancer: %s", spec.is_real_enhancer)
    logger.info("[RESULT] Fallback used: %s", bool(config.get("fallback", False)))
    logger.info("[RESULT] Model switch type: %s", model_switch_type or "none")
    logger.info("[RESULT] AI model switched: %s", ai_model_switched)
    
    # Log detailed explanation when model switch occurs
    if model_requested != model_actual:
        logger.warning("[MODEL SWITCH] Model changed from requested to actual")
        logger.warning("[MODEL SWITCH] Reason: %s", fallback_reason or "No reason provided")
        if model_switch_type == "ai_model_switch":
            logger.warning("[MODEL SWITCH] Type: AI model switch (still using AI enhancement)")
        elif model_switch_type == "resize_fallback":
            logger.warning("[MODEL SWITCH] Type: Resize fallback (no AI enhancement)")
    
    logger.info("[MODEL SELECTION] ========================================")
    
    return model_path, backend_type, config


def resolve_model(
    model_id: str,
    scale: int,
    backend_type: str,
    allow_fallback: bool = True,
    processing_mode: ProcessingMode | str | None = None,
    strict_ai_mode: bool = True,
) -> tuple[str, dict]:
    """Lookup a model for the requested backend and scale.

    Existing callers pass OpenCV model ids even when the user selected DirectML.
    This resolver now tries real backend-compatible models first and only then
    selects ``directml_resize_fallback_x*`` with ``is_real_enhancer=False``.
    """
    logger.info("[MODEL RESOLUTION] Starting model resolution")
    logger.info("[MODEL RESOLUTION] Parameters: model_id=%s, scale=%sx, backend=%s", model_id, scale, backend_type)
    
    if model_id not in _SPECS and model_id != "auto":
        logger.error("[MODEL RESOLUTION] Model '%s' not found in registry", model_id)
        _spec_or_raise(model_id)

    mode = _coerce_processing_mode(processing_mode)
    fallback_ok = resize_fallback_allowed(mode, strict_ai_mode) if allow_fallback is None else allow_fallback

    logger.info("[MODEL RESOLUTION] Processing mode: %s, Fallback allowed: %s", mode.value, fallback_ok)

    selected_id = model_id
    fallback_reason: str | None = None
    fallback_used: bool | None = None

    if mode == ProcessingMode.RESIZE_ONLY:
        logger.info("[MODEL RESOLUTION] Resize-only mode, selecting resize model")
        if backend_type in {"onnx_directml", "onnx_cpu"}:
            selected_id = _fallback_id(scale)
            fallback_used = False
            logger.info(f"[MODEL RESOLUTION] Selected resize model: {selected_id}")
        elif backend_type == "opencv_sr":
            selected_id = f"opencv_fast_x{scale}"
            fallback_used = False
            logger.info(f"[MODEL RESOLUTION] Selected OpenCV resize model: {selected_id}")
    if backend_type == "opencv_sr":
        if mode != ProcessingMode.RESIZE_ONLY:
            selected_id = _opencv_id(model_id, scale)
            logger.info(f"[MODEL RESOLUTION] OpenCV backend, selected model: {selected_id}")
    elif backend_type in {"onnx_directml", "onnx_cpu"}:
        if mode != ProcessingMode.RESIZE_ONLY:
            logger.info("[MODEL RESOLUTION] Searching for real ONNX SR model")
            # Prefer a real ONNX SR model if one is installed. Without installed
            # Real-ESRGAN/SwinIR weights, strict AI mode must fail instead of
            # silently falling back to resize.
            real_spec = _find_installed_real_model(
                scale=scale,
                backend_type=backend_type,
                image_type="photo",
                allow_opencv=False,
            )
            if real_spec is not None:
                selected_id = real_spec.id
                fallback_used = False
                logger.info(f"[MODEL RESOLUTION] Found real ONNX model: {selected_id}")
                logger.info(f"[MODEL RESOLUTION] Model details: algorithm={real_spec.algorithm}, type={real_spec.type}")
            elif fallback_ok:
                selected_id = _fallback_id(scale)
                fallback_used = True
                fallback_reason = "AI model failed to load"
                logger.warning(f"[MODEL RESOLUTION] No real ONNX model found, using resize fallback: {selected_id}")
            else:
                logger.warning("[MODEL RESOLUTION] No real ONNX model found, searching alternative backends")
                real_fallback = _find_any_installed_real_model(
                    scale=scale,
                    image_type="photo",
                    excluded_backends={backend_type},
                )
                if real_fallback is not None:
                    spec, real_backend = real_fallback
                    logger.warning(
                        "[MODEL RESOLUTION] Selected backend '%s' has no installed real model; using real model '%s' on '%s'.",
                        backend_type,
                        spec.id,
                        real_backend,
                    )
                    logger.info(f"[MODEL RESOLUTION] Alternative model: algorithm={spec.algorithm}, scale={spec.scale}x")
                    model_path, _backend, config = _resolved(
                        spec,
                        real_backend,
                        fallback_used=False,
                        fallback_reason=(
                            f"Selected backend {backend_type} has no installed real model; "
                            f"used {real_backend} real AI model instead."
                        ),
                        requested_model=model_id,
                        processing_mode=mode,
                        strict_ai_mode=strict_ai_mode,
                    )
                    return model_path, config
                else:
                    logger.error("[MODEL RESOLUTION] No real AI model available")
                    logger.error(
                        "[ERROR] Failed to load AI model: no installed real ONNX model for %s %sx",
                        backend_type,
                        scale,
                    )
                    logger.error("[FALLBACK] Disabled because Strict AI Mode is ON")
                    logger.error("[STATUS] failed_model_unavailable")
                    raise AIModelUnavailableError(_strict_failure_message())

    spec = _spec_or_raise(selected_id)
    logger.info(f"[MODEL RESOLUTION] Selected model: {selected_id}")
    logger.info(f"[MODEL RESOLUTION] Model supports backends: {spec.backend}")
    
    if backend_type not in spec.backend:
        logger.error(f"[MODEL RESOLUTION] Backend mismatch: {backend_type} not in {spec.backend}")
        raise ModelNotFoundError(
            f"Model '{selected_id}' tidak mendukung backend '{backend_type}'. "
            f"Backend model: {', '.join(spec.backend)}"
        )

    model_path = resolve_model_path(spec.path)
    if spec.path and not os.path.exists(model_path):
        logger.error(f"[MODEL RESOLUTION] Model file not found: {model_path}")
        message = (
            f"AI model file not found: {model_path}"
            if spec.is_real_enhancer
            else f"File model tidak ditemukan: {model_path}"
        )
        if spec.is_real_enhancer and not fallback_ok:
            logger.error("[ERROR] Failed to load AI model")
            logger.error("[ERROR] Model path: %s", model_path)
            logger.error("[FALLBACK] Disabled because Strict AI Mode is ON")
            logger.error("[STATUS] failed_model_unavailable")
            raise AIModelUnavailableError(message)
        raise ModelFileNotFoundError(
            f"{message}. Install model asli atau jalankan download_models.py untuk mengunduh model."
        )

    if backend_type == MODEL_MAP.get(selected_id, {}).get("backend"):
        config = MODEL_MAP[selected_id]
    else:
        config = spec.to_config(backend_type)
    
    if fallback_used is not None:
        config["fallback"] = fallback_used
    
    model_requested = model_id
    model_actual = selected_id
    
    config["model_requested"] = model_requested
    config["model_actual"] = model_actual
    config["fallback_reason"] = fallback_reason
    config["processing_mode"] = mode.value
    config["strict_ai_mode"] = strict_ai_mode
    
    # Determine model_switch_type: distinguish AI model switch from resize fallback
    model_switch_type = None
    ai_model_switched = False
    if model_requested != model_actual:
        if spec.is_real_enhancer:
            # AI model changed but still using AI
            model_switch_type = "ai_model_switch"
            ai_model_switched = True
            if not fallback_reason:
                # Generate detailed explanation for AI model switch
                fallback_reason = (
                    f"Model switched from '{model_requested}' to '{model_actual}' "
                    f"(both are AI models, using {backend_type} backend)"
                )
        else:
            # Resize fallback is used (no AI)
            model_switch_type = "resize_fallback"
            ai_model_switched = False
            if not fallback_reason:
                fallback_reason = "AI model unavailable, using resize fallback"
    
    config["model_switch_type"] = model_switch_type
    config["ai_model_switched"] = ai_model_switched
    config["fallback_reason"] = fallback_reason
    
    if mode != ProcessingMode.RESIZE_ONLY and not spec.is_real_enhancer and not fallback_ok:
        logger.error("[MODEL RESOLUTION] Non-AI model selected but fallback not allowed")
        raise AIModelUnavailableError(_strict_failure_message())
    
    # Enhanced logging for final resolution
    logger.info("[MODEL RESOLUTION] ========================================")
    logger.info("[MODEL] Requested model: %s", model_requested)
    logger.info("[MODEL] Actual model: %s", model_actual)
    logger.info("[MODEL] Backend: %s", backend_type)
    logger.info("[MODEL] Full path: %s", model_path or "<none>")
    logger.info("[MODEL] File exists: %s", bool(not spec.path or os.path.exists(model_path)))
    logger.info("[RESULT] Real enhancer: %s", spec.is_real_enhancer)
    logger.info("[RESULT] Fallback used: %s", bool(config.get("fallback", False)))
    logger.info("[RESULT] Model switch type: %s", model_switch_type or "none")
    logger.info("[RESULT] AI model switched: %s", ai_model_switched)
    
    # Log detailed explanation when model switch occurs
    if model_requested != model_actual:
        logger.warning("[MODEL SWITCH] Model changed from requested to actual")
        logger.warning("[MODEL SWITCH] Reason: %s", fallback_reason or "No reason provided")
        if model_switch_type == "ai_model_switch":
            logger.warning("[MODEL SWITCH] Type: AI model switch (still using AI enhancement)")
        elif model_switch_type == "resize_fallback":
            logger.warning("[MODEL SWITCH] Type: Resize fallback (no AI enhancement)")
    
    logger.info("[MODEL RESOLUTION] ========================================")
    
    return model_path, config
