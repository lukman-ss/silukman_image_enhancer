"""Integration tests for enhancement pipeline - prevents regression."""
import sys
import os
from pathlib import Path
import tempfile
import shutil
import pytest
import numpy as np
from PIL import Image

# Add project root to path
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

from app.preset_registry import PresetRegistry
from app.model_resolver import resolve_model
from app.models import ProcessingMode
from pipeline.pipeline import Pipeline


@pytest.fixture
def test_image():
    """Create a test image (100x100 RGB)."""
    img_array = np.random.randint(0, 255, (100, 100, 3), dtype=np.uint8)
    img = Image.fromarray(img_array, mode='RGB')
    
    with tempfile.NamedTemporaryFile(suffix='.png', delete=False) as f:
        img.save(f.name)
        yield Path(f.name)
    
    # Cleanup
    if Path(f.name).exists():
        Path(f.name).unlink()


@pytest.fixture
def output_dir():
    """Create temporary output directory."""
    temp_dir = tempfile.mkdtemp()
    yield Path(temp_dir)
    # Cleanup
    if Path(temp_dir).exists():
        shutil.rmtree(temp_dir)


class TestEnhancementPipeline:
    """Test enhancement pipeline with all presets."""
    
    def test_opencv_backend_available(self):
        """Test that OpenCV backend is available."""
        from inference.opencv_sr import OpenCVSRBackend
        
        backend = OpenCVSRBackend()
        assert backend.is_available(), "OpenCV DNN SuperRes not available"
    
    def test_model_registry_loaded(self):
        """Test that model registry loads successfully."""
        from app.model_registry import get_model_specs
        
        specs = get_model_specs()
        assert len(specs) > 0, "No models in registry"
        
        # Check for required models
        assert "opencv_edsr_x2" in specs, "opencv_edsr_x2 not in registry"
        assert "opencv_edsr_x4" in specs, "opencv_edsr_x4 not in registry"
    
    def test_model_files_exist(self):
        """Test that model files exist."""
        from app.model_registry import get_model_specs, model_file_exists
        
        specs = get_model_specs()
        
        for model_id, spec in specs.items():
            if getattr(spec, "optional", False) and not model_file_exists(spec):
                continue
            if spec.is_real_enhancer and spec.path:
                assert model_file_exists(spec), f"Model file missing: {model_id} ({spec.path})"
    
    def test_preset_registry_loaded(self):
        """Test that preset registry loads successfully."""
        registry = PresetRegistry()
        presets = registry.list_all()
        
        assert len(presets) >= 10, f"Expected at least 10 presets, got {len(presets)}"
        
        # Check for key presets
        preset_names = [p.name for p in presets]
        assert "High Quality" in preset_names, "High Quality preset missing"
        assert "Fast Upscale" in preset_names, "Fast Upscale preset missing"
    
    @pytest.mark.parametrize("preset_name", [
        "Fast Upscale",
        "Photo Detail",
        "High Quality",
        "Text Safe",
        "Anime Clean",
        "Photo Natural",
        "Compressed Recovery",
        "Portrait Natural",
        "Old Photo Gentle",
        "Transparent Asset",
    ])
    def test_preset_model_resolution(self, preset_name):
        """Test that each preset can resolve its model."""
        registry = PresetRegistry()
        preset = registry.get(preset_name)
        
        # Test model resolution
        model_path, config = resolve_model(
            preset.model_id,
            scale=2,
            backend_type="opencv_sr",
            allow_fallback=True,
            processing_mode=ProcessingMode.AI_ENHANCE,
            strict_ai_mode=False
        )
        
        assert model_path is not None, f"Model path is None for {preset_name}"
        assert config is not None, f"Config is None for {preset_name}"
        assert config.get("model_id"), f"No model_id in config for {preset_name}"
    
    @pytest.mark.slow
    def test_fast_upscale_preset(self, test_image, output_dir):
        """Test Fast Upscale preset (fastest, good for CI)."""
        registry = PresetRegistry()
        preset = registry.get("Fast Upscale")
        
        # Resolve model
        model_path, config = resolve_model(
            preset.model_id,
            scale=2,
            backend_type="opencv_sr",
            allow_fallback=True,
            processing_mode=ProcessingMode.AI_ENHANCE,
            strict_ai_mode=False
        )
        
        # Create backend
        from inference.opencv_sr import OpenCVSRBackend
        backend = OpenCVSRBackend()
        backend.initialize(model_path, {**config, "scale": 2})
        
        # Create pipeline
        pipeline = Pipeline(preset, backend)
        
        # Load image
        img = Image.open(test_image)
        
        # Process
        result = pipeline.process(img)
        
        # Verify result
        assert result is not None, "Pipeline returned None"
        assert isinstance(result, Image.Image), "Result is not a PIL Image"
        assert result.size[0] == img.size[0] * 2, "Width not scaled correctly"
        assert result.size[1] == img.size[1] * 2, "Height not scaled correctly"
        
        # Save result
        output_path = output_dir / "fast_upscale_result.png"
        result.save(output_path)
        assert output_path.exists(), "Output file not created"
    
    @pytest.mark.slow
    def test_high_quality_preset(self, test_image, output_dir):
        """Test High Quality preset (the one that was failing)."""
        registry = PresetRegistry()
        preset = registry.get("High Quality")
        
        # Resolve model
        model_path, config = resolve_model(
            preset.model_id,
            scale=4,
            backend_type="opencv_sr",
            allow_fallback=False,  # Strict mode
            processing_mode=ProcessingMode.AI_ENHANCE,
            strict_ai_mode=True
        )
        
        # Verify real enhancer is used
        assert config.get("is_real_enhancer"), "High Quality should use real enhancer"
        assert not config.get("fallback"), "High Quality should not use fallback"
        
        # Create backend
        from inference.opencv_sr import OpenCVSRBackend
        backend = OpenCVSRBackend()
        backend.initialize(model_path, {**config, "scale": 4})
        
        # Verify backend properties
        assert backend.is_real_enhancer, "Backend should be real enhancer"
        assert not backend.fallback_used, "Backend should not use fallback"
        
        # Create pipeline
        pipeline = Pipeline(preset, backend)
        
        # Load image
        img = Image.open(test_image)
        
        # Process
        result = pipeline.process(img)
        
        # Verify result
        assert result is not None, "Pipeline returned None"
        assert isinstance(result, Image.Image), "Result is not a PIL Image"
        assert result.size[0] == img.size[0] * 4, "Width not scaled correctly"
        assert result.size[1] == img.size[1] * 4, "Height not scaled correctly"
        
        # Save result
        output_path = output_dir / "high_quality_result.png"
        result.save(output_path)
        assert output_path.exists(), "Output file not created"
    
    def test_model_path_resolution_frozen_mode(self):
        """Test that model path resolution works in frozen mode simulation."""
        import sys
        from app.model_registry import resolve_model_path
        
        # Simulate frozen mode
        original_frozen = getattr(sys, 'frozen', False)
        original_meipass = getattr(sys, '_MEIPASS', None)
        
        try:
            sys.frozen = True
            sys._MEIPASS = str(project_root)
            
            # Test path resolution
            path = resolve_model_path("models/edsr_x2.pb")
            
            # Should find the model
            assert Path(path).exists(), f"Model not found in frozen mode: {path}"
            
        finally:
            # Restore original values
            if original_frozen:
                sys.frozen = original_frozen
            else:
                delattr(sys, 'frozen')
            
            if original_meipass:
                sys._MEIPASS = original_meipass
            elif hasattr(sys, '_MEIPASS'):
                delattr(sys, '_MEIPASS')


class TestModelLoading:
    """Test model loading and initialization."""
    
    def test_opencv_edsr_x2_loading(self):
        """Test loading opencv_edsr_x2 model."""
        from inference.opencv_sr import OpenCVSRBackend
        from app.model_resolver import resolve_model
        
        model_path, config = resolve_model(
            "opencv_edsr_x2",
            scale=2,
            backend_type="opencv_sr"
        )
        
        backend = OpenCVSRBackend()
        backend.initialize(model_path, config)
        
        assert backend.model_id == "opencv_edsr_x2"
        assert backend.is_real_enhancer
        assert not backend.fallback_used
    
    def test_opencv_edsr_x4_loading(self):
        """Test loading opencv_edsr_x4 model (High Quality preset)."""
        from inference.opencv_sr import OpenCVSRBackend
        from app.model_resolver import resolve_model
        
        model_path, config = resolve_model(
            "opencv_edsr_x4",
            scale=4,
            backend_type="opencv_sr"
        )
        
        backend = OpenCVSRBackend()
        backend.initialize(model_path, config)
        
        assert backend.model_id == "opencv_edsr_x4"
        assert backend.is_real_enhancer
        assert not backend.fallback_used


if __name__ == "__main__":
    # Run tests
    pytest.main([__file__, "-v", "-s"])
