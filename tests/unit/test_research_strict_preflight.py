import pytest
from unittest.mock import patch, MagicMock

from app.models import ResearchOptions
from research.scripts.preflight import StrictPreflightValidator, ResearchPreflightError
from app.model_registry import ModelSpec

def test_missing_model_strict():
    options = ResearchOptions(strict_model=True)
    validator = StrictPreflightValidator(options)
    
    with pytest.raises(ResearchPreflightError, match="not found in registry"):
        validator.validate_model_availability("nonexistent_model_123")

def test_missing_model_not_strict():
    options = ResearchOptions(strict_model=False)
    validator = StrictPreflightValidator(options)
    
    # Should not raise
    validator.validate_model_availability("nonexistent_model_123")

@patch('research.scripts.preflight.get_model_record')
def test_missing_manifest_record_strict(mock_get_record):
    mock_get_record.return_value = None
    options = ResearchOptions(strict_model=True)
    validator = StrictPreflightValidator(options)
    
    # Mock a spec
    spec = ModelSpec(id="fake_id", name="fake", type="sr", scale=2, path="fake.onnx", backend=("onnx_cpu",), input_type="photo", supports_face=False, is_real_enhancer=True)
    validator.specs = {"fake_id": spec}
    
    with pytest.raises(ResearchPreflightError, match="Model manifest record missing"):
        validator.validate_model_availability("fake_id")

@patch('research.scripts.preflight.validate_model_record')
@patch('research.scripts.preflight.get_model_record')
def test_checksum_failed_strict(mock_get_record, mock_validate):
    mock_get_record.return_value = MagicMock(sha256="expected123")
    mock_validate.return_value = MagicMock(valid=False, status="checksum_mismatch")
    
    options = ResearchOptions(strict_model=True)
    validator = StrictPreflightValidator(options)
    spec = ModelSpec(id="fake_id", name="fake", type="sr", scale=2, path="fake.onnx", backend=("onnx_cpu",), input_type="photo", supports_face=False, is_real_enhancer=True)
    validator.specs = {"fake_id": spec}
    
    with pytest.raises(ResearchPreflightError, match="Checksum validation failed"):
        validator.validate_model_availability("fake_id")

@patch('research.scripts.preflight.validate_model_record')
@patch('research.scripts.preflight.get_model_record')
def test_not_onnx_format_strict(mock_get_record, mock_validate):
    mock_get_record.return_value = MagicMock(sha256="expected123")
    mock_validate.return_value = MagicMock(valid=True)
    
    options = ResearchOptions(strict_model=True)
    validator = StrictPreflightValidator(options)
    # Give it a .pb path instead of .onnx
    spec = ModelSpec(id="fake_id", name="fake", type="sr", scale=2, path="fake.pb", backend=("onnx_cpu",), input_type="photo", supports_face=False, is_real_enhancer=True)
    validator.specs = {"fake_id": spec}
    
    with pytest.raises(ResearchPreflightError, match="is not an ONNX format"):
        validator.validate_model_availability("fake_id")

def test_backend_compatibility_unsupported():
    options = ResearchOptions(strict_model=True)
    validator = StrictPreflightValidator(options)
    
    # Mocking onnxruntime
    with patch.dict('sys.modules', {'onnxruntime': MagicMock(get_available_providers=lambda: ['CPUExecutionProvider'])}):
        with pytest.raises(ResearchPreflightError, match="requires CUDAExecutionProvider"):
            validator.validate_backend_compatibility("cuda")

def test_backend_compatibility_supported():
    options = ResearchOptions(strict_model=True)
    validator = StrictPreflightValidator(options)
    
    with patch.dict('sys.modules', {'onnxruntime': MagicMock(get_available_providers=lambda: ['CUDAExecutionProvider', 'CPUExecutionProvider'])}):
        # Should pass
        validator.validate_backend_compatibility("cuda")
        validator.validate_backend_compatibility("cpu")
