# Build and Packaging

Packaging is handled by PyInstaller through `image_enchanter.spec`.

## Build Command

Run the release gate before building:

```powershell
python tools\pre_release_check.py
```

This gate runs:

- Component/widget checks from `tests_risky/ui/test_component_widgets.py`.
- Backend-preset matrix verification from `tools/backend_preset_matrix_test.py`.
- Matrix conclusion validation, failing the build if any `FAIL` or `FALLBACK` cells exist.

Recommended clean build environment:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt -r requirements-gpu.txt pyinstaller==6.20.0
.\.venv\Scripts\python.exe -m pip install --force-reinstall "onnxruntime-directml>=1.24.4"
```

The final reinstall matters because `onnxruntime` and
`onnxruntime-directml` share the same import namespace. DirectML should report
`DmlExecutionProvider` before building.

Then build:

```powershell
.\.venv\Scripts\pyinstaller.exe image_enchanter.spec --clean
```

Expected primary output:

```text
dist/ImageEnchanter.exe
```

## Build Inputs

The spec includes:

- Application packages: `app`, `inference`, `pipeline`, `ui`, `utils`.
- Runtime config files from `app/config`, including `models_manifest.json`, `presets.json`, and `preset_compatibility.json`.
- Real enhancement model files under `app/models/onnx`.
- Legacy fallback metadata and resize models under `models`.
- OpenCV Haar cascade data used by face detection.
- PySide6, OpenCV, ONNX Runtime, Pillow, NumPy, psutil.
- Runtime hook `pyi_rth_app.py`.

The project uses a single-file executable style in the current documented build flow.
Model files are intentionally inside the EXE, so `dist/` should contain only
`ImageEnchanter.exe` after a clean build.

## Runtime Hook

`pyi_rth_app.py` helps the bundled executable resolve app paths correctly when PyInstaller extracts files to a temporary runtime directory.

Model manifest resolution in frozen mode uses `sys._MEIPASS`, because the model
files are bundled inside the one-file executable and extracted at runtime.

## Bundle Verification

After building:

```powershell
python verify_bundle.py
```

Also verify the one-file archive contains the routing and face-detection assets:

```powershell
pyi-archive_viewer dist\ImageEnchanter.exe -l | Select-String -Pattern "presets.json|preset_compatibility.json|models_manifest.json|haarcascade_frontalface_default.xml"
```

Expected entries:

```text
app\config\models_manifest.json
app\config\preset_compatibility.json
app\config\presets.json
cv2\data\haarcascade_frontalface_default.xml
```

## Common Build Artifacts

- `build/`: PyInstaller intermediate build output.
- `dist/`: latest executable output.
- `build_postsharpen/`, `dist_postsharpen/`, `dist_fresh/`: local build variants.

## Dependencies

Core dependencies from `pyproject.toml` and `requirements.txt`:

- PySide6
- onnxruntime
- Pillow
- opencv-contrib-python
- numpy
- psutil

GPU extras:

- torch
- onnxruntime-directml

Developer dependencies:

- pytest
- pytest-qt
- hypothesis
- pytest-cov

## Release Checklist

- Run safe unit tests.
- Run the pre-release gate: `python tools\pre_release_check.py`.
- Verify model manifest and required models.
- Confirm DirectML provider:
  ```powershell
  .\.venv\Scripts\python.exe -c "import onnxruntime as ort; print(ort.get_available_providers())"
  ```
- Build with PyInstaller.
- Run `verify_bundle.py`.
- Launch `dist/ImageEnchanter.exe`.
- Process at least one sample image.
- Inspect output file dimensions and `.report.json`.
- For portrait samples, confirm `.report.json` does not show the stale route `High Quality -> realesrgan_general_x2_via_x4_onnx`.
- Expected portrait-safe route after the packaging fix: `detected_image_type: portrait`, `model_actual: swinir_realworld_x2_onnx`, and `face_safe_pipeline_used: true`.
