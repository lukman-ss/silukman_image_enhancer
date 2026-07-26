import pytest
import numpy as np
from research.metrics.common import MetricStatus, MetricError
from research.metrics.psnr import calculate_psnr
from research.metrics.ssim import calculate_ssim

@pytest.fixture
def identical_rgb():
    img = np.random.randint(0, 256, (100, 100, 3), dtype=np.uint8)
    return img.copy(), img.copy()

@pytest.fixture
def different_rgb():
    img1 = np.ones((100, 100, 3), dtype=np.uint8) * 100
    img2 = np.ones((100, 100, 3), dtype=np.uint8) * 50
    return img1, img2

@pytest.fixture
def grayscale_imgs():
    img1 = np.ones((100, 100), dtype=np.uint8) * 100
    img2 = np.ones((100, 100), dtype=np.uint8) * 50
    return img1, img2

@pytest.fixture
def rgba_imgs():
    img1 = np.ones((100, 100, 4), dtype=np.uint8) * 100
    img2 = np.ones((100, 100, 4), dtype=np.uint8) * 50
    # Make alpha identical
    img1[:, :, 3] = 255
    img2[:, :, 3] = 255
    return img1, img2
    
@pytest.fixture
def dim_mismatch():
    img1 = np.ones((100, 100, 3), dtype=np.uint8)
    img2 = np.ones((50, 50, 3), dtype=np.uint8)
    return img1, img2

def test_identical_rgb(identical_rgb):
    img1, img2 = identical_rgb
    
    psnr_res = calculate_psnr(img1, img2)
    assert psnr_res.status == MetricStatus.OK
    assert psnr_res.value == float('inf')
    
    ssim_res = calculate_ssim(img1, img2)
    assert ssim_res.status == MetricStatus.OK
    assert ssim_res.value == 1.0

def test_different_rgb(different_rgb):
    img1, img2 = different_rgb
    
    psnr_res = calculate_psnr(img1, img2)
    assert psnr_res.status == MetricStatus.OK
    assert psnr_res.value < float('inf')
    assert psnr_res.value > 0
    
    ssim_res = calculate_ssim(img1, img2)
    assert ssim_res.status == MetricStatus.OK
    assert ssim_res.value < 1.0

def test_grayscale(grayscale_imgs):
    img1, img2 = grayscale_imgs
    
    psnr_res = calculate_psnr(img1, img2)
    assert psnr_res.status == MetricStatus.OK
    assert psnr_res.value > 0
    
    ssim_res = calculate_ssim(img1, img2)
    assert ssim_res.status == MetricStatus.OK

def test_rgba_with_alpha_evaluation(rgba_imgs):
    img1, img2 = rgba_imgs
    
    # Evaluate alpha = False
    psnr_res1 = calculate_psnr(img1, img2, evaluate_alpha=False)
    assert psnr_res1.status == MetricStatus.OK
    assert "alpha_psnr" not in psnr_res1.parameters
    
    # Evaluate alpha = True
    psnr_res2 = calculate_psnr(img1, img2, evaluate_alpha=True)
    assert psnr_res2.status == MetricStatus.OK
    assert "alpha_psnr" in psnr_res2.parameters
    assert psnr_res2.parameters["alpha_psnr"] == float('inf') # Because alpha was identical

def test_dimension_mismatch(dim_mismatch):
    img1, img2 = dim_mismatch
    
    # Should throw error and return ERROR status with message
    psnr_res = calculate_psnr(img1, img2, allow_alignment=False)
    assert psnr_res.status == MetricStatus.ERROR
    assert "Dimension mismatch" in psnr_res.error
    assert psnr_res.value is None

def test_invalid_image():
    psnr_res = calculate_psnr("not_an_image", None)
    assert psnr_res.status == MetricStatus.ERROR
    assert "Inputs must be numpy arrays" in psnr_res.error

def test_border_shaving():
    # Create identical images except on the border
    img1 = np.ones((100, 100, 3), dtype=np.uint8) * 100
    img2 = np.ones((100, 100, 3), dtype=np.uint8) * 100
    
    # Corrupt border
    img2[0:5, :, :] = 0
    
    # Without shave, PSNR is not inf
    psnr_res_no_shave = calculate_psnr(img1, img2, shave_pixels=0)
    assert psnr_res_no_shave.status == MetricStatus.OK
    assert psnr_res_no_shave.value != float('inf')
    
    # With shave >= 5, PSNR should be inf (identical)
    psnr_res_shave = calculate_psnr(img1, img2, shave_pixels=5)
    assert psnr_res_shave.status == MetricStatus.OK
    assert psnr_res_shave.value == float('inf')

def test_known_numeric_fixture():
    # Calculate PSNR for known flat matrices
    # MSE of (100 - 50)^2 = 2500
    # MAX_I = 255
    # PSNR = 10 * log10(255^2 / 2500) = 10 * log10(65025 / 2500) = 10 * log10(26.01) ~= 14.1514 dB
    img1 = np.ones((10, 10, 3), dtype=np.uint8) * 100
    img2 = np.ones((10, 10, 3), dtype=np.uint8) * 50
    
    psnr_res = calculate_psnr(img1, img2, data_range=255)
    assert psnr_res.status == MetricStatus.OK
    assert abs(psnr_res.value - 14.1514) < 0.001
