import json
import pytest
import argparse
from pathlib import Path

from app.preset_registry import PresetRegistry
from app.models import Preset, Operation, OperationType, EnhancementMode, ResearchOptions
from research.scripts.run_benchmark import run_preflight, execute_run, generate_csv_summary
from inference.base import BackendInterface

class MockBackendForTest(BackendInterface):
    backend_type = "mock_backend"
    provider_used = "cpu"
    scale = 2
    native_scale = 2
    output_scale = 2
    is_real_enhancer = True
    fallback_used = False

    def __init__(self, model_id="mock", scale=2):
        self.model_id = model_id
        self.scale = scale

    def run(self, image):
        return image

@pytest.fixture
def setup_mock_preset(monkeypatch):
    preset = Preset(
        name="mock_preset",
        operations=[Operation(OperationType.UPSCALE)],
        model_id="mock_model",
        enhancement_mode=EnhancementMode.PHOTO,
        face_safe=False
    )
    # Mock PresetRegistry().get
    def mock_get(self, name):
        if name == "mock_preset":
            return preset
        return None
        
    monkeypatch.setattr(PresetRegistry, "get", mock_get)
    yield "mock_preset"

def test_preflight_valid(setup_mock_preset):
    ro = ResearchOptions(strict_model=False)
    run_preflight("mock_preset", "onnx_cpu", ro, "test_key")

def test_preflight_invalid_preset():
    ro = ResearchOptions(strict_model=False)
    with pytest.raises(KeyError, match="Preset 'invalid' not found."):
        run_preflight("invalid", "onnx_cpu", ro, "test_key")

# For the execute run, we just want to ensure it handles failures gracefully without crashing.
# But execute_run requires images and everything, which might be hard to mock perfectly.
# We'll just test that it writes a failed JSON if preflight fails.
def test_execute_run_failure_creates_report(tmp_path):
    image_record = {
        "image_id": "img1",
        "input_path": "samples/input/fake.png",
        "category": "photo",
        "degradation_type": "blur"
    }
    config = {
        "experiment_id": "test_fail",
        "research_options": {
            "output_root": tmp_path
        }
    }
    
    args = argparse.Namespace(dry_run=False, resume=False)
    
    # This will fail preflight because 'invalid_preset' doesn't exist
    # execute_run shouldn't throw an exception, it should write a failed report
    execute_run(
        image_record=image_record,
        preset_id="invalid_preset",
        backend_id="onnx_cpu",
        model_id="auto",
        scale=2,
        run_key="fail1",
        config=config,
        args=args,
        config_hash="abc"
    )
    
    # Check that failed report was created
    report_file = tmp_path / "test_fail" / "run_fail1" / "reports" / "fail1_report.json"
    assert report_file.exists(), "Failed report was not created"
    
    data = json.loads(report_file.read_text())
    assert data["decisions"]["production_gate_verdict"] == "FAIL"
    assert "Preset 'invalid_preset' not found." in data["decisions"]["fallback_reason"]
    assert "Preset 'invalid_preset' not found." in data["metrics"]["final_user_output"]["error"]

