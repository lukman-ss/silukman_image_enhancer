import pytest
import numpy as np
from pathlib import Path
from dataclasses import asdict

from app.models import Preset, Operation, OperationType, EnhancementMode, TileConfig
from pipeline.pipeline import Pipeline
from pipeline.exporter import Exporter
from app.models import ExportConfig, NamingMode, OutputFormat, OverwriteMode

class MockBackend:
    backend_type = "mock_backend"
    provider_used = "cpu"
    scale = 2
    native_scale = 2
    output_scale = 2
    is_real_enhancer = True
    fallback_used = False
    
    def run(self, image: np.ndarray) -> np.ndarray:
        # Mock upscaling by simply repeating pixels to simulate 2x scale
        return np.repeat(np.repeat(image, 2, axis=0), 2, axis=1)

@pytest.fixture
def dummy_image():
    # 16x16 RGB image, float32 [0, 1]
    np.random.seed(42)
    return np.random.rand(16, 16, 3).astype(np.float32)

@pytest.fixture
def mock_preset():
    return Preset(
        name="test_preset",
        operations=[Operation(OperationType.UPSCALE)],
        model_id="mock_model",
        enhancement_mode=EnhancementMode.PHOTO,
    )

def test_pipeline_artifacts_population(dummy_image, mock_preset):
    pipeline = Pipeline(mock_preset, MockBackend())
    
    # Run the refactored method
    artifacts = pipeline.process_with_artifacts(dummy_image, TileConfig(auto_tile=False))
    
    # Verify lineage
    assert artifacts.lineage.model_used == "mock_model"
    assert artifacts.lineage.backend == "mock_backend"
    assert artifacts.lineage.scale_requested == 2
    
    # Verify artifacts
    assert artifacts.input_image is not None
    assert artifacts.input_image.data.shape == (16, 16, 3)
    
    assert artifacts.raw_model_output is not None
    assert artifacts.raw_model_output.data.shape == (32, 32, 3)
    
    assert artifacts.final_user_output is not None
    assert artifacts.final_user_output.data.shape == (32, 32, 3)
    
    # Verify original process() still works identically
    result_legacy = pipeline.process(dummy_image, TileConfig(auto_tile=False))
    np.testing.assert_array_equal(result_legacy, artifacts.final_user_output.data)

def test_exporter_with_artifacts(tmp_path, dummy_image, mock_preset):
    pipeline = Pipeline(mock_preset, MockBackend())
    artifacts = pipeline.process_with_artifacts(dummy_image, TileConfig(auto_tile=False))
    
    exporter = Exporter()
    config = ExportConfig(
        output_format=OutputFormat.PNG,
        output_folder=tmp_path,
        naming_mode=NamingMode.CUSTOM_PATTERN,
        custom_pattern="test_output",
        overwrite_mode=OverwriteMode.OVERWRITE,
    )
    
    # Create dummy source
    from PIL import Image as PILImage
    source_path = tmp_path / "source.png"
    PILImage.fromarray((dummy_image * 255).astype(np.uint8)).save(source_path)
    
    # Export WITHOUT saving research artifacts
    meta_for_report = {"scale_factor": 2, "preset": "test"}
    output_path = exporter.export(
        artifacts.final_user_output.data,
        source_path,
        config,
        enhancement_meta=meta_for_report,
        pipeline_artifacts=artifacts,
        save_research_artifacts=False
    )
    
    assert output_path.exists()
    assert Path(str(output_path) + ".report.json").exists()
    
    # Verify artifact dir does NOT exist
    artifact_dir = tmp_path / "test_output_artifacts"
    assert not artifact_dir.exists()
    
    # Export WITH saving research artifacts
    config.custom_pattern = "test_output_with_artifacts"
    output_path_2 = exporter.export(
        artifacts.final_user_output.data,
        source_path,
        config,
        enhancement_meta=meta_for_report,
        pipeline_artifacts=artifacts,
        save_research_artifacts=True
    )
    
    artifact_dir_2 = tmp_path / "test_output_with_artifacts_artifacts"
    assert artifact_dir_2.exists()
    
    # We expect input_image, raw_model_output, final_user_output to be saved
    assert (artifact_dir_2 / "input_image.png").exists()
    assert (artifact_dir_2 / "raw_model_output.png").exists()
    assert (artifact_dir_2 / "final_user_output.png").exists()
