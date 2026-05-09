"""Diagnostic script to verify PyInstaller bundle contents."""
import sys
import os
from pathlib import Path


def main():
    print("=" * 80)
    print("IMAGE ENCHANTER BUNDLE VERIFICATION")
    print("=" * 80)
    print()
    
    # Check if running in frozen mode
    frozen = getattr(sys, "frozen", False)
    print(f"Frozen mode: {frozen}")
    
    if frozen:
        meipass = getattr(sys, "_MEIPASS", "")
        print(f"_MEIPASS: {meipass}")
        print(f"Executable: {sys.executable}")
        print(f"Executable dir: {os.path.dirname(sys.executable)}")
        print()
        
        # Check for model files in _MEIPASS
        if meipass:
            models_dir = Path(meipass) / "models"
            print(f"Models directory: {models_dir}")
            print(f"Models directory exists: {models_dir.exists()}")
            print()
            
            if models_dir.exists():
                print("Contents of models directory:")
                for item in sorted(models_dir.iterdir()):
                    size = item.stat().st_size if item.is_file() else 0
                    print(f"  {item.name:40s} {size:>12,} bytes")
                print()
            
            # Check for model registry
            registry = models_dir / "model_registry.json"
            print(f"Model registry: {registry}")
            print(f"Registry exists: {registry.exists()}")
            
            if registry.exists():
                import json
                with open(registry, "r") as f:
                    data = json.load(f)
                print(f"Registry contains {len(data.get('models', []))} models")
                print()
                print("Registered models:")
                for model in data.get("models", []):
                    model_id = model.get("id", "unknown")
                    model_path = model.get("path", "")
                    is_real = model.get("is_real_enhancer", False)
                    
                    if model_path:
                        full_path = models_dir.parent / model_path
                        exists = full_path.exists()
                        size = full_path.stat().st_size if exists else 0
                        status = "✓ EXISTS" if exists else "✗ MISSING"
                    else:
                        status = "✓ NO FILE NEEDED"
                        size = 0
                    
                    enhancer_type = "REAL ENHANCER" if is_real else "FALLBACK"
                    print(f"  {model_id:35s} {enhancer_type:15s} {status:15s} {size:>12,} bytes")
    else:
        print("Running in development mode")
        print(f"Current directory: {os.getcwd()}")
        print(f"Script location: {Path(__file__).parent}")
    
    print()
    print("=" * 80)
    print("VERIFICATION COMPLETE")
    print("=" * 80)


if __name__ == "__main__":
    main()
