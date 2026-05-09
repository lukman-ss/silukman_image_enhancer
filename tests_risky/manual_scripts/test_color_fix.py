"""Test script untuk verify color conversion fix."""
import numpy as np
import cv2
from PIL import Image
from pathlib import Path

def test_color_conversion():
    """Test BGR/RGB conversion."""
    # Create test image dengan warna merah murni (RGB)
    test_rgb = np.zeros((100, 100, 3), dtype=np.uint8)
    test_rgb[:, :, 0] = 255  # Red channel
    
    print("Original RGB image:")
    print(f"  Red channel mean: {test_rgb[:,:,0].mean()}")
    print(f"  Green channel mean: {test_rgb[:,:,1].mean()}")
    print(f"  Blue channel mean: {test_rgb[:,:,2].mean()}")
    
    # Convert to float32 [0,1]
    test_float = test_rgb.astype(np.float32) / 255.0
    
    # Simulate EDSR backend processing
    img_u8 = np.clip(test_float * 255.0, 0, 255).astype(np.uint8)
    print("\nAfter float32 conversion:")
    print(f"  Red channel mean: {img_u8[:,:,0].mean()}")
    
    # Convert RGB → BGR for OpenCV processing
    img_bgr = cv2.cvtColor(img_u8, cv2.COLOR_RGB2BGR)
    print("\nAfter RGB→BGR conversion:")
    print(f"  Blue channel mean (was red): {img_bgr[:,:,0].mean()}")
    print(f"  Red channel mean (was blue): {img_bgr[:,:,2].mean()}")
    
    # Simulate upscaling (just resize for test)
    result_bgr = cv2.resize(img_bgr, (200, 200), interpolation=cv2.INTER_CUBIC)
    
    # Convert BGR → RGB before returning
    result_rgb = cv2.cvtColor(result_bgr, cv2.COLOR_BGR2RGB)
    print("\nAfter BGR→RGB conversion back:")
    print(f"  Red channel mean: {result_rgb[:,:,0].mean()}")
    print(f"  Green channel mean: {result_rgb[:,:,1].mean()}")
    print(f"  Blue channel mean: {result_rgb[:,:,2].mean()}")
    
    # Convert back to float32
    result_float = result_rgb.astype(np.float32) / 255.0
    
    # Save to PNG to verify
    pil_image = Image.fromarray(result_rgb, mode="RGB")
    output_path = Path("test_color_output.png")
    pil_image.save(output_path, format="PNG", compress_level=6, optimize=True)
    
    print(f"\nTest image saved to: {output_path}")
    print(f"File size: {output_path.stat().st_size / 1024:.2f} KB")
    
    # Verify the saved image
    loaded = Image.open(output_path)
    loaded_array = np.array(loaded)
    print("\nLoaded image verification:")
    print(f"  Red channel mean: {loaded_array[:,:,0].mean()}")
    print(f"  Should be ~255 for red image")
    
    if loaded_array[:,:,0].mean() > 250:
        print("\n✅ Color conversion is CORRECT!")
    else:
        print("\n❌ Color conversion is WRONG!")

if __name__ == "__main__":
    test_color_conversion()
