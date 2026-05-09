"""Test script to verify model loading in both development and frozen modes."""
import sys
import os
from pathlib import Path


def test_model_registry():
    """Test that model registry can be loaded."""
    print("=" * 80)
    print("TEST 1: Model Registry Loading")
    print("=" * 80)
    
    try:
        from app.model_registry import get_model_specs, resolve_model_path, PROJECT_ROOT
        
        print(f"✓ Model registry module imported successfully")
        print(f"  PROJECT_ROOT: {PROJECT_ROOT}")
        print(f"  Frozen mode: {getattr(sys, 'frozen', False)}")
        
        if getattr(sys, "frozen", False):
            print(f"  _MEIPASS: {getattr(sys, '_MEIPASS', 'NOT SET')}")
        
        specs = get_model_specs()
        print(f"✓ Loaded {len(specs)} model specs")
        
        for model_id, spec in specs.items():
            if spec.path:
                resolved_path = resolve_model_path(spec.path)
                exists = Path(resolved_path).exists()
                status = "✓ EXISTS" if exists else "✗ MISSING"
                enhancer = "REAL" if spec.is_real_enhancer else "FALLBACK"
                print(f"  {status} {model_id:35s} {enhancer:8s} {resolved_path}")
            else:
                print(f"  ✓ NO FILE {model_id:35s} FALLBACK (no file needed)")
        
        return True
    except Exception as e:
        print(f"✗ FAILED: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_opencv_backend():
    """Test that OpenCV backend can be initialized."""
    print()
    print("=" * 80)
    print("TEST 2: OpenCV Backend Initialization")
    print("=" * 80)
    
    try:
        from inference.opencv_sr import OpenCVSRBackend
        from app.model_resolver import resolve_model
        
        print("✓ OpenCV backend module imported successfully")
        
        backend = OpenCVSRBackend()
        print(f"✓ Backend instance created")
        print(f"  Available: {backend.is_available()}")
        
        if not backend.is_available():
            print("  ⚠ OpenCV DNN SuperRes not available (need opencv-contrib-python)")
            return True  # Not a failure, just not installed
        
        # Test with opencv_edsr_x2
        print()
        print("Testing opencv_edsr_x2 model:")
        model_path, config = resolve_model("opencv_edsr_x2", scale=2, backend_type="opencv_sr")
        print(f"  Model path: {model_path}")
        print(f"  Path exists: {Path(model_path).exists()}")
        print(f"  Config: {config}")
        
        if Path(model_path).exists():
            backend.initialize(model_path, config)
            print(f"✓ Backend initialized successfully")
            print(f"  Model ID: {backend.model_id}")
            print(f"  Real enhancer: {backend.is_real_enhancer}")
            print(f"  Fallback used: {backend.fallback_used}")
        else:
            print(f"✗ Model file not found: {model_path}")
            return False
        
        return True
    except Exception as e:
        print(f"✗ FAILED: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_preset_models():
    """Test that all preset models can be resolved."""
    print()
    print("=" * 80)
    print("TEST 3: Preset Model Resolution")
    print("=" * 80)
    
    try:
        from app.preset_registry import PresetRegistry
        from app.model_resolver import resolve_model
        
        registry = PresetRegistry()
        presets = registry.list_all()
        
        print(f"✓ Found {len(presets)} presets")
        print()
        
        all_ok = True
        for preset in presets:
            print(f"Testing preset: {preset.name}")
            print(f"  Model ID: {preset.model_id}")
            
            try:
                model_path, config = resolve_model(
                    preset.model_id,
                    scale=2,  # Default scale for testing
                    backend_type="opencv_sr",
                    allow_fallback=True
                )
                
                exists = Path(model_path).exists() if model_path else True
                is_real = config.get("is_real_enhancer", False)
                fallback = config.get("fallback", False)
                
                if exists:
                    status = "✓ OK"
                    if fallback:
                        status += " (fallback)"
                    elif is_real:
                        status += " (real enhancer)"
                else:
                    status = "✗ MISSING"
                    all_ok = False
                
                print(f"  {status}")
                print(f"  Path: {model_path}")
            except Exception as e:
                print(f"  ✗ ERROR: {e}")
                all_ok = False
            
            print()
        
        return all_ok
    except Exception as e:
        print(f"✗ FAILED: {e}")
        import traceback
        traceback.print_exc()
        return False


def main():
    """Run all tests."""
    print()
    print("╔" + "=" * 78 + "╗")
    print("║" + " " * 20 + "MODEL LOADING TEST SUITE" + " " * 34 + "║")
    print("╚" + "=" * 78 + "╝")
    print()
    
    results = []
    
    # Test 1: Model Registry
    results.append(("Model Registry Loading", test_model_registry()))
    
    # Test 2: OpenCV Backend
    results.append(("OpenCV Backend Init", test_opencv_backend()))
    
    # Test 3: Preset Models
    results.append(("Preset Model Resolution", test_preset_models()))
    
    # Summary
    print()
    print("=" * 80)
    print("TEST SUMMARY")
    print("=" * 80)
    
    passed = sum(1 for _, result in results if result)
    total = len(results)
    
    for name, result in results:
        status = "✓ PASSED" if result else "✗ FAILED"
        print(f"{status:10s} {name}")
    
    print()
    print(f"Results: {passed}/{total} tests passed")
    
    if passed == total:
        print()
        print("╔" + "=" * 78 + "╗")
        print("║" + " " * 25 + "ALL TESTS PASSED ✓" + " " * 35 + "║")
        print("╚" + "=" * 78 + "╝")
        return 0
    else:
        print()
        print("╔" + "=" * 78 + "╗")
        print("║" + " " * 25 + "SOME TESTS FAILED ✗" + " " * 34 + "║")
        print("╚" + "=" * 78 + "╝")
        return 1


if __name__ == "__main__":
    sys.exit(main())
