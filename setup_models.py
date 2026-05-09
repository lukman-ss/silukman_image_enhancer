"""Setup script untuk download dan setup model ONNX."""
import urllib.request
import os
from pathlib import Path
import sys


def download_with_progress(url: str, output_path: Path):
    """Download file dengan progress bar."""
    print(f"Downloading: {output_path.name}")
    print(f"From: {url}")
    
    def progress(count, block_size, total_size):
        percent = min(100, int(count * block_size * 100 / total_size))
        bar_length = 50
        filled = int(bar_length * percent / 100)
        bar = '█' * filled + '-' * (bar_length - filled)
        mb_downloaded = count * block_size / (1024 * 1024)
        mb_total = total_size / (1024 * 1024)
        print(f'\r[{bar}] {percent}% ({mb_downloaded:.1f}/{mb_total:.1f} MB)', end='', flush=True)
    
    try:
        urllib.request.urlretrieve(url, output_path, progress)
        print(f'\n✓ Download complete: {output_path}')
        return True
    except Exception as e:
        print(f'\n✗ Download failed: {e}')
        return False


def create_simple_onnx_model():
    """Create a simple ONNX model for testing (bicubic upscaling)."""
    try:
        import torch
        import torch.nn as nn
        import torch.onnx
        
        class BicubicUpscale(nn.Module):
            def __init__(self, scale=2):
                super().__init__()
                self.scale = scale
            
            def forward(self, x):
                # x shape: (N, C, H, W)
                return nn.functional.interpolate(
                    x, 
                    scale_factor=self.scale, 
                    mode='bicubic',
                    align_corners=False
                )
        
        # Create model
        model = BicubicUpscale(scale=2)
        model.eval()
        
        # Export to ONNX
        dummy_input = torch.randn(1, 3, 64, 64)
        output_path = Path("models/bicubic_x2.onnx")
        
        torch.onnx.export(
            model,
            dummy_input,
            output_path,
            export_params=True,
            opset_version=11,
            do_constant_folding=True,
            input_names=['input'],
            output_names=['output'],
            dynamic_axes={
                'input': {0: 'batch', 2: 'height', 3: 'width'},
                'output': {0: 'batch', 2: 'height', 3: 'width'}
            }
        )
        
        print(f"✓ Created simple ONNX model: {output_path}")
        return True
        
    except ImportError:
        print("✗ PyTorch not installed, skipping ONNX model creation")
        return False
    except Exception as e:
        print(f"✗ Failed to create ONNX model: {e}")
        return False


def main():
    """Setup models untuk Image Enchanter."""
    print("=" * 70)
    print("Image Enchanter - Model Setup")
    print("=" * 70)
    print()
    
    # Create models directory
    models_dir = Path("models")
    models_dir.mkdir(exist_ok=True)
    print(f"✓ Models directory: {models_dir.absolute()}")
    print()
    
    # Option 1: Create simple ONNX model
    print("Option 1: Create simple bicubic upscaling ONNX model")
    print("-" * 70)
    if create_simple_onnx_model():
        print("✓ Simple model created successfully")
    else:
        print("! Skipping simple model creation")
    print()
    
    # Option 2: Download pre-trained ONNX models
    print("Option 2: Download pre-trained ONNX models")
    print("-" * 70)
    print()
    print("Available models:")
    print("1. EDSR x2 (OpenCV) - ~1.5MB - Good quality, fast")
    print("2. ESPCN x2 (OpenCV) - ~100KB - Lightweight, very fast")
    print("3. Skip download (use bicubic only)")
    print()
    
    choice = input("Select option (1-3): ").strip()
    
    if choice == "1":
        # EDSR model
        url = "https://github.com/Saafke/EDSR_Tensorflow/raw/master/models/EDSR_x2.pb"
        output = models_dir / "edsr_x2.pb"
        download_with_progress(url, output)
    elif choice == "2":
        # ESPCN model
        url = "https://github.com/fannymonori/TF-ESPCN/raw/master/export/ESPCN_x2.pb"
        output = models_dir / "espcn_x2.pb"
        download_with_progress(url, output)
    else:
        print("Skipping download, will use bicubic upscaling")
    
    print()
    print("=" * 70)
    print("Setup Complete!")
    print("=" * 70)
    print()
    print("Models available in:", models_dir.absolute())
    print()
    print("Next steps:")
    print("1. Models are ready to use")
    print("2. Application will use available models automatically")
    print("3. If no models found, bicubic upscaling will be used as fallback")
    print()


if __name__ == "__main__":
    main()
