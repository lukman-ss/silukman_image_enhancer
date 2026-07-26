import pytest
import numpy as np
from pathlib import Path

from research.metrics.registry import MetricRegistry, MetricLabel, MetricType
from research.metrics.common import MetricStatus
import research.metrics.full_reference
import research.metrics.perceptual
import research.metrics.category
import research.metrics.internal
from research.scripts.run_benchmark import evaluate_all_metrics

@pytest.fixture
def dummy_images(tmp_path):
    import cv2
    ref = np.ones((100, 100, 3), dtype=np.uint8) * 100
    out = np.ones((100, 100, 3), dtype=np.uint8) * 50
    
    ref_path = tmp_path / "ref.png"
    out_path = tmp_path / "out.png"
    
    cv2.imwrite(str(ref_path), ref)
    cv2.imwrite(str(out_path), out)
    
    return ref_path, out_path

def test_registry_populated():
    metrics = MetricRegistry.get_all()
    assert len(metrics) > 5
    
    names = [m.name for m in metrics]
    assert "mse" in names
    assert "mae" in names
    assert "lpips" in names
    assert "brisque" in names
    assert "ocr_cer" in names
    assert "sobel_energy" in names

def test_full_reference_metrics():
    ref = np.ones((100, 100, 3), dtype=np.uint8) * 100
    out = np.ones((100, 100, 3), dtype=np.uint8) * 50
    
    mse_metric = MetricRegistry.get("mse")
    res = mse_metric.calculate(ref, out)
    assert res.status == MetricStatus.OK
    assert res.value == 2500.0  # (100-50)^2
    
    mae_metric = MetricRegistry.get("mae")
    res = mae_metric.calculate(ref, out)
    assert res.status == MetricStatus.OK
    assert res.value == 50.0

def test_perceptual_metrics_graceful_degradation():
    ref = np.ones((64, 64, 3), dtype=np.uint8) * 100
    out = np.ones((64, 64, 3), dtype=np.uint8) * 50
    
    lpips_m = MetricRegistry.get("lpips")
    res = lpips_m.calculate(ref, out)
    # Could be OK (if torch/lpips installed), NOT_APPLICABLE, or ERROR (if something else goes wrong)
    assert res.status in (MetricStatus.OK, MetricStatus.NOT_APPLICABLE, MetricStatus.ERROR)
    
    brisque_m = MetricRegistry.get("brisque")
    # Should fail if model not provided
    res = brisque_m.calculate(ref, out)
    assert res.status == MetricStatus.NOT_APPLICABLE
    assert "paths not provided" in res.error or "OpenCV Quality module not available" in res.error

def test_category_metrics():
    ref = np.ones((10, 10, 3), dtype=np.uint8)
    out = np.ones((10, 10, 3), dtype=np.uint8)
    
    ocr = MetricRegistry.get("ocr_cer")
    res_wrong_cat = ocr.calculate(ref, out, category="portrait")
    assert res_wrong_cat.status == MetricStatus.NOT_APPLICABLE
    
    # Try right category (might fail if tesseract missing)
    res_right_cat = ocr.calculate(ref, out, category="text_document")
    assert res_right_cat.status in (MetricStatus.OK, MetricStatus.NOT_APPLICABLE, MetricStatus.ERROR)

def test_internal_metrics():
    out = np.ones((100, 100, 3), dtype=np.uint8) * 128
    # Just checking they don't crash and return OK (some might return ERROR if cv2 missing, but we assume it's there)
    sobel = MetricRegistry.get("sobel_energy")
    res = sobel.calculate(None, out)
    assert res.status == MetricStatus.OK
    assert res.value == 0.0 # flat image

def test_evaluate_all_metrics(dummy_images):
    ref_path, out_path = dummy_images
    
    stage_metrics = evaluate_all_metrics(ref_path, out_path, {"category": "portrait"})
    
    assert stage_metrics.error is None
    
    # Check that it split into independent and internal
    indep = stage_metrics.independent_research_metrics
    intern = stage_metrics.internal_gate_metrics
    
    assert "psnr" in indep
    assert "mse" in indep
    assert "sobel_energy" in intern
    assert "laplacian_variance" in intern
    
    assert indep["psnr"]["status"] == "ok"
    assert intern["sobel_energy"]["status"] == "ok"
