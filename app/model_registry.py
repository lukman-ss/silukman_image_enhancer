"""Model registry helpers for real enhancers and resize-only fallbacks."""
from __future__ import annotations

import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path


def _get_project_root() -> Path:
    """Get project root, handling both development and frozen executable modes."""
    if getattr(sys, "frozen", False):
        # When frozen, use _MEIPASS (PyInstaller extraction dir)
        meipass = getattr(sys, "_MEIPASS", "")
        if meipass:
            return Path(meipass)
        # Fallback to executable directory
        return Path(os.path.dirname(sys.executable))
    # Development mode: use file location
    return Path(__file__).resolve().parent.parent


PROJECT_ROOT = _get_project_root()
REGISTRY_PATH = PROJECT_ROOT / "models" / "model_registry.json"
MANIFEST_PATH = PROJECT_ROOT / "app" / "config" / "models_manifest.json"


@dataclass(frozen=True)
class ModelSpec:
    id: str
    name: str
    type: str
    scale: int
    path: str
    backend: tuple[str, ...]
    input_type: str
    supports_face: bool
    is_real_enhancer: bool
    algorithm: str = ""
    fast_resize: bool = False
    fallback: bool = False
    input_layout: str = "nchw"
    output_layout: str = "auto"
    channel_order: str = "rgb"
    pre_downscale: float = 1.0
    output_scale: int = 0
    tile_pad_multiple: int = 1
    preferred_tile_size: int = 512
    preferred_overlap: int = 32
    post_sharpen_strength: float = 0.0
    post_sharpen_radius: float = 0.9
    validate_warmup: bool = False
    optional: bool = False

    @classmethod
    def from_dict(cls, data: dict) -> "ModelSpec":
        backends = data.get("backend") or data.get("backends") or []
        if isinstance(backends, str):
            backends = [backends]
        return cls(
            id=str(data["id"]),
            name=str(data.get("name") or data["id"]),
            type=str(data.get("type") or "unknown"),
            scale=int(data.get("scale") or 1),
            path=str(data.get("path") or ""),
            backend=tuple(str(item) for item in backends),
            input_type=str(data.get("input_type") or "generic"),
            supports_face=bool(data.get("supports_face", False)),
            is_real_enhancer=bool(data.get("is_real_enhancer", False)),
            algorithm=str(data.get("algorithm") or ""),
            fast_resize=bool(data.get("fast_resize", False)),
            fallback=bool(data.get("fallback", False)),
            input_layout=str(data.get("input_layout") or "nchw"),
            output_layout=str(data.get("output_layout") or "auto"),
            channel_order=str(data.get("channel_order") or "rgb"),
            pre_downscale=float(data.get("pre_downscale") or 1.0),
            output_scale=int(data.get("output_scale") or 0),
            tile_pad_multiple=int(data.get("tile_pad_multiple") or 1),
            preferred_tile_size=int(data.get("preferred_tile_size") or 512),
            preferred_overlap=int(data.get("preferred_overlap") or 32),
            post_sharpen_strength=float(data.get("post_sharpen_strength") or 0.0),
            post_sharpen_radius=float(data.get("post_sharpen_radius") or 0.9),
            validate_warmup=bool(data.get("validate_warmup", False)),
            optional=bool(data.get("optional", not bool(data.get("required", False)))),
        )

    def to_config(self, backend_type: str | None = None) -> dict:
        selected_backend = backend_type if backend_type in self.backend else (
            self.backend[0] if self.backend else ""
        )
        return {
            "model_id": self.id,
            "name": self.name,
            "path": self.path,
            "backend": selected_backend,
            "backends": list(self.backend),
            "scale": self.scale,
            "algorithm": self.algorithm,
            "model_type": self.type,
            "input_type": self.input_type,
            "supports_face": self.supports_face,
            "is_real_enhancer": self.is_real_enhancer,
            "fast_resize": self.fast_resize,
            "fallback": self.fallback,
            "input_layout": self.input_layout,
            "output_layout": self.output_layout,
            "channel_order": self.channel_order,
            "pre_downscale": self.pre_downscale,
            "output_scale": self.output_scale,
            "tile_pad_multiple": self.tile_pad_multiple,
            "preferred_tile_size": self.preferred_tile_size,
            "preferred_overlap": self.preferred_overlap,
            "post_sharpen_strength": self.post_sharpen_strength,
            "post_sharpen_radius": self.post_sharpen_radius,
            "validate_warmup": self.validate_warmup,
            "optional": self.optional,
        }


def _load_manifest_specs(manifest_path: Path = MANIFEST_PATH) -> list[ModelSpec]:
    with manifest_path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    records = data.get("models") or {}
    if not isinstance(records, dict):
        raise ValueError("models_manifest.json must contain a 'models' object")
    specs = []
    for model_id, record in records.items():
        item = dict(record)
        item["id"] = str(model_id)
        specs.append(ModelSpec.from_dict(item))
    return specs


def load_model_specs(registry_path: Path = REGISTRY_PATH) -> list[ModelSpec]:
    """Load model specs from the JSON registry file."""
    import logging
    logger = logging.getLogger(__name__)
    
    try:
        if MANIFEST_PATH.exists():
            logger.info("Loading model manifest from: %s", MANIFEST_PATH)
            specs = _load_manifest_specs(MANIFEST_PATH)
            logger.info("Loaded %d model specs from manifest", len(specs))
            return specs

        logger.info(f"Loading model registry from: {registry_path}")
        logger.info(f"Registry exists: {registry_path.exists()}")
        logger.info(f"Frozen mode: {getattr(sys, 'frozen', False)}")
        if getattr(sys, "frozen", False):
            logger.info(f"_MEIPASS: {getattr(sys, '_MEIPASS', 'NOT SET')}")
            logger.info(f"Executable dir: {os.path.dirname(sys.executable)}")
        
        with registry_path.open("r", encoding="utf-8") as f:
            data = json.load(f)
        
        specs = [ModelSpec.from_dict(item) for item in data.get("models", [])]
        logger.info(f"Loaded {len(specs)} model specs")
        return specs
    except Exception as e:
        logger.error(f"Failed to load model registry: {e}")
        logger.error(f"Attempted path: {registry_path}")
        raise


def get_model_specs() -> dict[str, ModelSpec]:
    """Return registry specs indexed by model id."""
    return {spec.id: spec for spec in load_model_specs()}


def resolve_model_path(relative_path: str) -> str:
    """Resolve a model path using project, cwd, and frozen-app locations."""
    if not relative_path:
        return ""

    # Priority order for frozen executables:
    # 1. _MEIPASS (PyInstaller temp extraction dir) - highest priority for bundled files
    # 2. Executable directory (for external models placed next to .exe)
    # 3. Current working directory
    # 4. Project root (development mode)
    
    roots = []
    
    # When frozen, check _MEIPASS first (bundled resources)
    if getattr(sys, "frozen", False):
        meipass = getattr(sys, "_MEIPASS", "")
        if meipass:
            roots.append(Path(meipass))
        # Then check next to executable
        roots.append(Path(os.path.dirname(sys.executable)))
    
    # Always check current working directory
    roots.append(Path.cwd())
    
    # Finally check project root (for development)
    roots.append(PROJECT_ROOT)
    
    for root in roots:
        if root is None:
            continue
        candidate = (root / relative_path).resolve()
        if candidate.exists():
            return str(candidate)
    
    # If not found, return the most likely path for error messages
    if getattr(sys, "frozen", False) and getattr(sys, "_MEIPASS", ""):
        return str((Path(sys._MEIPASS) / relative_path).resolve())
    return str((PROJECT_ROOT / relative_path).resolve())


def model_file_exists(spec: ModelSpec) -> bool:
    """Return True for file-backed models only when the file is present."""
    if not spec.path:
        return True
    try:
        from app.model_manifest import get_model_record, validate_model_record

        record = get_model_record(spec.id)
        if record is not None:
            return validate_model_record(spec.id, record).valid
    except Exception:
        pass
    return Path(resolve_model_path(spec.path)).exists()
