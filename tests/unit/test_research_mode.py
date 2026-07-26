import pytest
import numpy as np
from pathlib import Path

from app.models import Preset, Operation, OperationType, EnhancementMode, TileConfig, ResearchOptions, ExportConfig, NamingMode, OutputFormat, OverwriteMode
from pipeline.pipeline import Pipeline
from pipeline.exporter import Exporter

class MockBackend:
    backend_type = "mock_backend"
    provider_used = "cpu"
    scale = 2
    native_scale = 2
    output_scale = 2
    is_real_enhancer = True
    fallback_used = False
    
    def run(self, image: np.ndarray) -> np.ndarray:
        return np.repeat(np.repeat(image, 2, axis=0), 2, axis=1)

@pytest.fixture
def dummy_image():
    np.random.seed(42)
    return np.random.rand(16, 16, 3).astype(np.float32)

@pytest.fixture
def mock_preset():
    return Preset(
        name="test_preset",
        operations=[Operation(OperationType.UPSCALE)],
        model_id="mock_model",
        enhancement_mode=EnhancementMode.PHOTO,
        face_safe=False
    )

def test_research_options_disable_postprocessing(dummy_image, mock_preset, monkeypatch):
    # If we disable post-processing, the _apply_mode_specific_postprocess should return image as-is.
    # To test this, we can mock _apply_mode_specific_postprocess to raise an exception,
    # but the logic itself just skips. Let's trace it by overriding a sub-function or just
    # checking the artifacts if we had a mock that modifies the image.
    
    # Let's mock _apply_mode_specific_postprocess in Pipeline to modify the image if it runs.
    original_post = Pipeline._apply_mode_specific_postprocess
    
    def mock_postprocess(self, img):
        if self.research_options and self.research_options.enabled and self.research_options.disable_postprocessing:
            return img
        # modify image
        return img * 0.5
        
    monkeypatch.setattr(Pipeline, "_apply_mode_specific_postprocess", mock_postprocess)
    
    ro_enabled = ResearchOptions(enabled=True, disable_postprocessing=True)
    p_enabled = Pipeline(mock_preset, MockBackend(), research_options=ro_enabled)
    art_enabled = p_enabled.process_with_artifacts(dummy_image, TileConfig(auto_tile=False))
    
    # Without postprocessing, final output data should just be the upscale
    # Note: face_safe might also do something, let's just check the max value
    assert np.max(art_enabled.final_user_output.data) > 0.6  # It wasn't multiplied by 0.5
    
    ro_disabled = ResearchOptions(enabled=True, disable_postprocessing=False)
    p_disabled = Pipeline(mock_preset, MockBackend(), research_options=ro_disabled)
    art_disabled = p_disabled.process_with_artifacts(dummy_image, TileConfig(auto_tile=False))
    
    assert np.max(art_disabled.final_user_output.data) <= 0.55 # It WAS multiplied by 0.5

def test_exporter_research_mode_strict_paths(tmp_path, dummy_image, mock_preset):
    ro = ResearchOptions(
        enabled=True,
        experiment_id="test_exp",
        run_id="run_001",
        output_root=tmp_path / "research_outputs"
    )
    
    p = Pipeline(mock_preset, MockBackend(), research_options=ro)
    artifacts = p.process_with_artifacts(dummy_image, TileConfig(auto_tile=False))
    
    exporter = Exporter()
    config = ExportConfig(
        output_format=OutputFormat.PNG,
        output_folder=tmp_path, # Should be overridden
        naming_mode=NamingMode.CUSTOM_PATTERN,
        custom_pattern="dummy",
        overwrite_mode=OverwriteMode.OVERWRITE,
    )
    
    from PIL import Image as PILImage
    source_path = tmp_path / "test_source.png"
    PILImage.fromarray((dummy_image * 255).astype(np.uint8)).save(source_path)
    
    # Save artifacts implicitly true if research mode
    out_path = exporter.export(
        artifacts.final_user_output.data,
        source_path,
        config,
        enhancement_meta={"scale_factor": 2},
        pipeline_artifacts=artifacts,
        save_research_artifacts=True,
        research_options=ro
    )
    
    # Verify strict folder structure
    exp_dir = tmp_path / "research_outputs" / "test_exp" / "run_001"
    assert out_path == exp_dir / "final" / "test_source_final.png"
    assert out_path.exists()
    
    assert (exp_dir / "input" / "test_source_input_image.png").exists()
    assert (exp_dir / "raw_model" / "test_source_raw_model_output.png").exists()
    assert (exp_dir / "final" / "test_source_final_user_output.png").exists()
    assert (exp_dir / "reports" / "test_source_report.json").exists()
    
    # Test file exists error (no silent overwrite)
    with pytest.raises(FileExistsError):
        exporter.export(
            dummy_image,
            source_path,
            config,
            enhancement_meta={"scale_factor": 2},
            pipeline_artifacts=artifacts,
            research_options=ro
        )
