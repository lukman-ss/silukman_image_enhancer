import logging
from typing import Dict, Any, List
from pathlib import Path
import psutil

from app.models import ResearchOptions
from app.model_registry import get_model_specs, ModelSpec
from app.model_manifest import get_model_record, validate_model_record

logger = logging.getLogger(__name__)

class ResearchPreflightError(Exception):
    """Raised when strict preflight constraints are violated."""
    pass

class StrictPreflightValidator:
    """
    Validates fixed-model assumptions before benchmark execution.
    If --strict-model is enabled, violations will abort the benchmark run.
    """
    def __init__(self, options: ResearchOptions):
        self.options = options
        self.specs = get_model_specs()
        
    def validate_model_availability(self, requested_model: str) -> None:
        """Ensures model exists, is .onnx, and checksum matches."""
        if requested_model not in self.specs:
            if self.options.strict_model:
                raise ResearchPreflightError(f"Model '{requested_model}' not found in registry.")
            return

        spec = self.specs[requested_model]
        
        # If it's a structural fallback or simple resize, it might not have a path
        if not spec.path:
            return
            
        record = get_model_record(requested_model)
        if not record:
            if self.options.strict_model:
                raise ResearchPreflightError(f"Model manifest record missing for '{requested_model}'.")
            return
            
        validation = validate_model_record(requested_model, record)
        if not validation.valid:
            if self.options.strict_model:
                raise ResearchPreflightError(
                    f"Checksum validation failed for '{requested_model}'. "
                    f"Expected: {record.sha256}, Status: {validation.status}"
                )

        if not spec.path.endswith(".onnx"):
            if self.options.strict_model:
                raise ResearchPreflightError(f"Model '{requested_model}' is not an ONNX format ({spec.path}).")

    def validate_backend_compatibility(self, requested_backend: str) -> None:
        """Ensures requested execution provider is available in ONNX Runtime."""
        try:
            import onnxruntime as ort
        except ImportError:
            if self.options.strict_model:
                raise ResearchPreflightError("ONNX Runtime is not installed. Cannot validate backend.")
            return
            
        available_providers = ort.get_available_providers()
        # Very basic check: DirectML maps to DmlExecutionProvider, CUDA to CUDAExecutionProvider
        provider_map = {
            "dml": "DmlExecutionProvider",
            "cuda": "CUDAExecutionProvider",
            "cpu": "CPUExecutionProvider"
        }
        
        expected_provider = provider_map.get(requested_backend.lower())
        if expected_provider and expected_provider not in available_providers:
            if self.options.strict_model:
                raise ResearchPreflightError(
                    f"Requested backend '{requested_backend}' requires {expected_provider}, "
                    f"which is not available. Available: {available_providers}"
                )

    def estimate_hardware(self) -> None:
        """Estimates if minimum RAM is met (e.g., > 2GB free)."""
        mem = psutil.virtual_memory()
        free_gb = mem.available / (1024 ** 3)
        if free_gb < 2.0:
            logger.warning(f"Low RAM detected: {free_gb:.2f} GB available.")
            # We only warn, as failing on RAM might be too aggressive for diverse dev machines,
            # but we could fail if requested.

    def run_all(self, requested_model: str, requested_backend: str) -> None:
        """Runs all strict validations."""
        if not self.options.strict_model:
            return
            
        # Ignore "auto" since auto means it will resolve later.
        # But for strict fixed-model, requested_model should NOT be "auto" ideally.
        # However, the user allows "Auto Best dengan quality gate", so auto is allowed, 
        # but if it resolves to something, the runtime guard will check it.
        if requested_model != "auto":
            self.validate_model_availability(requested_model)
            
        if requested_backend != "auto":
            self.validate_backend_compatibility(requested_backend)
            
        self.estimate_hardware()
