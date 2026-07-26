import pytest
import numpy as np
from app.analyzer import Analyzer

def create_scanned_document():
    # White background (1.0) with black horizontal and vertical strokes (0.0)
    img = np.ones((500, 500, 3), dtype=np.float32)
    # Add horizontal lines
    for i in range(50, 450, 40):
        img[i:i+5, 50:450, :] = 0.0
    # Add a title
    img[20:30, 200:300, :] = 0.0
    return img

def create_ui_screenshot():
    # 16:9 aspect ratio, dark theme background
    img = np.full((1920, 1080, 3), 0.1, dtype=np.float32)
    # Add some white text blocks
    for i in range(100, 1800, 100):
        img[i:i+10, 100:900, :] = 0.9
    # Add a sidebar
    img[:, :200, :] = 0.15
    return img

def create_logo_with_alpha():
    # 500x500 RGBA, transparent background, solid blue text
    img = np.zeros((500, 500, 4), dtype=np.float32)
    # Add blue "text"
    img[200:300, 100:400, :3] = [0.0, 0.0, 1.0]
    img[200:300, 100:400, 3] = 1.0  # Opaque in text
    return img

def create_architecture_photo():
    # Natural photo with many lines, but complex colors and gradients
    np.random.seed(42)
    img = np.random.rand(500, 500, 3).astype(np.float32) * 0.5 + 0.2
    # Add strong horizontal/vertical lines (like a brick wall)
    for i in range(0, 500, 20):
        img[i:i+2, :, :] = 0.1
    for j in range(0, 500, 40):
        img[:, j:j+2, :] = 0.1
    return img

def create_anime_with_text():
    # Flat colors, clean edges
    img = np.full((500, 500, 3), 0.8, dtype=np.float32)
    # Draw character (flat color)
    img[100:400, 100:400, :] = [0.2, 0.6, 0.9]
    # Draw text overlay
    img[450:480, 50:450, :] = 0.0
    return img

def create_blank_document():
    return np.ones((500, 500, 3), dtype=np.float32)

class TestTextClassification:
    def setup_method(self):
        self.analyzer = Analyzer()

    def test_scanned_document(self):
        img = create_scanned_document()
        cat = self.analyzer._classify_image_type(img)
        assert cat == "text", f"Expected text, got {cat}"

    def test_ui_screenshot(self):
        img = create_ui_screenshot()
        cat = self.analyzer._classify_image_type(img)
        assert cat == "text", f"Expected text, got {cat}"

    def test_logo_with_alpha(self):
        img = create_logo_with_alpha()
        cat = self.analyzer._classify_image_type(img)
        assert cat == "text", f"Expected text, got {cat}"

    def test_architecture_photo_rejection(self):
        img = create_architecture_photo()
        cat = self.analyzer._classify_image_type(img)
        # Should not be text despite high edge density and H/V strokes
        assert cat != "text", f"Architecture photo misclassified as {cat}"
        assert cat == "photo", f"Expected photo, got {cat}"

    def test_blank_document(self):
        img = create_blank_document()
        cat = self.analyzer._classify_image_type(img)
        # Usually blank documents have 0 edges, they will be photo or anime (flat)
        assert cat in ["photo", "anime"]
