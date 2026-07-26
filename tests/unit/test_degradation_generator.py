import pytest
import json
import numpy as np
from pathlib import Path
import subprocess
import shutil
from PIL import Image

def create_mock_hr_image(path: Path, has_alpha: bool = False):
    path.parent.mkdir(parents=True, exist_ok=True)
    mode = "RGBA" if has_alpha else "RGB"
    # Create a simple pattern for test
    arr = np.zeros((100, 100, 4 if has_alpha else 3), dtype=np.uint8)
    arr[20:80, 20:80, 0] = 255
    arr[40:60, 40:60, 1] = 255
    if has_alpha:
        arr[:, :, 3] = 255
        arr[0:50, 0:50, 3] = 128  # semi-transparent
    
    Image.fromarray(arr, mode=mode).save(path)

@pytest.fixture
def temp_dataset_env(tmp_path):
    hr_path = tmp_path / "source_images" / "test_img.png"
    hr_alpha_path = tmp_path / "source_images" / "test_alpha.png"
    create_mock_hr_image(hr_path, has_alpha=False)
    create_mock_hr_image(hr_alpha_path, has_alpha=True)
    
    config = {
        "items": [
            {
                "image_id": "img1",
                "hr_source": str(hr_path),
                "scale": 2,
                "degradation": "gaussian_noise",
                "degradation_parameters": {"std": 0.05},
                "seed": 42
            },
            {
                "image_id": "img2",
                "hr_source": str(hr_alpha_path),
                "scale": 2,
                "degradation": "jpeg",
                "degradation_parameters": {"quality": 80},
                "seed": 100
            }
        ]
    }
    
    config_path = tmp_path / "degradation_config.json"
    with open(config_path, "w") as f:
        json.dump(config, f)
        
    return tmp_path, config_path, hr_path

def test_degradation_generator_determinism(temp_dataset_env):
    tmp_path, config_path, hr_path = temp_dataset_env
    script_path = Path(__file__).resolve().parent.parent.parent / "research" / "scripts" / "generate_degraded_dataset.py"
    
    dataset_name = "test_dataset_1"
    
    # Run once
    cmd1 = ["python", str(script_path), "--config", str(config_path), "--dataset-name", dataset_name, "--output-dir", str(tmp_path / "research" / "datasets")]
    subprocess.run(cmd1, capture_output=True, text=True, check=True, cwd=str(tmp_path))
    
    manifest1 = tmp_path / "research" / "datasets" / dataset_name / "manifest.csv"
    assert manifest1.exists()
    
    import pandas as pd
    df1 = pd.read_csv(manifest1)
    checksum_1 = df1[df1["image_id"] == "img1"].iloc[0]["LR_checksum"]
    
    # Clean up and run again to verify determinism
    shutil.rmtree(tmp_path / "research" / "datasets" / dataset_name)
    
    subprocess.run(cmd1, capture_output=True, text=True, check=True, cwd=str(tmp_path))
    df2 = pd.read_csv(manifest1)
    checksum_2 = df2[df2["image_id"] == "img1"].iloc[0]["LR_checksum"]
    
    assert checksum_1 == checksum_2, "Degradation is not deterministic!"
    
def test_degradation_generator_force_override(temp_dataset_env):
    tmp_path, config_path, hr_path = temp_dataset_env
    script_path = Path(__file__).resolve().parent.parent.parent / "research" / "scripts" / "generate_degraded_dataset.py"
    
    dataset_name = "test_dataset_force"
    cmd = ["python", str(script_path), "--config", str(config_path), "--dataset-name", dataset_name, "--output-dir", str(tmp_path / "research" / "datasets")]
    subprocess.run(cmd, capture_output=True, text=True, check=True, cwd=str(tmp_path))
    
    # Run without force should fail to overwrite
    res = subprocess.run(cmd, capture_output=True, text=True, cwd=str(tmp_path))
    assert "already exists" in res.stderr
    
    # Run with force should succeed
    cmd_force = cmd + ["--force"]
    res_force = subprocess.run(cmd_force, capture_output=True, text=True, check=True, cwd=str(tmp_path))
    assert "generated successfully" in res_force.stderr
    
def test_degradation_generator_alpha_handling(temp_dataset_env):
    tmp_path, config_path, hr_path = temp_dataset_env
    script_path = Path(__file__).resolve().parent.parent.parent / "research" / "scripts" / "generate_degraded_dataset.py"
    
    dataset_name = "test_dataset_alpha"
    cmd = ["python", str(script_path), "--config", str(config_path), "--dataset-name", dataset_name, "--output-dir", str(tmp_path / "research" / "datasets")]
    subprocess.run(cmd, capture_output=True, text=True, check=True, cwd=str(tmp_path))
    
    lr_dir = tmp_path / "research" / "datasets" / dataset_name / "lr"
    img2_path = lr_dir / "img2.jpg"
    assert img2_path.exists()
    
    # Check that image can be opened and has 3 channels (JPEG strips alpha)
    with Image.open(img2_path) as img:
        arr = np.array(img)
        assert arr.shape == (50, 50, 3) # scale 2 -> 100/2 = 50
        
def test_degradation_generator_dimensions(temp_dataset_env):
    tmp_path, config_path, hr_path = temp_dataset_env
    script_path = Path(__file__).resolve().parent.parent.parent / "research" / "scripts" / "generate_degraded_dataset.py"
    
    dataset_name = "test_dataset_dims"
    cmd = ["python", str(script_path), "--config", str(config_path), "--dataset-name", dataset_name, "--output-dir", str(tmp_path / "research" / "datasets")]
    subprocess.run(cmd, capture_output=True, text=True, check=True, cwd=str(tmp_path))
    
    import pandas as pd
    manifest = tmp_path / "research" / "datasets" / dataset_name / "manifest.csv"
    df = pd.read_csv(manifest)
    
    row = df[df["image_id"] == "img1"].iloc[0]
    assert row["width"] == 50
    assert row["height"] == 50
