# -*- mode: python ; coding: utf-8 -*-
"""
PyInstaller spec for Image Enchanter.
Build: pyinstaller image_enchanter.spec --clean
"""

import os

from PyInstaller.utils.hooks import collect_data_files, collect_submodules

block_cipher = None

pyside6_datas = collect_data_files("PySide6")
cv2_datas = collect_data_files("cv2", includes=["data/*.xml"])

# App config files must be bundled so model_manifest.py can find them at runtime.
app_config_datas = [
    (os.path.join("app", "config", filename), "app/config")
    for filename in os.listdir(os.path.join("app", "config"))
    if filename.endswith(".json")
]

# Model files are bundled inside the single EXE. The runtime manifest points at
# app/models/..., so the packaged layout must match those paths.
model_datas = []
for root, _dirs, files in os.walk(os.path.join("app", "models")):
    for filename in files:
        src = os.path.join(root, filename)
        model_datas.append((src, root))

legacy_model_datas = [
    ("models/model_registry.json", "models"),
    ("models/directml_resize_x2.onnx", "models"),
    ("models/directml_resize_x4.onnx", "models"),
]
model_datas += [item for item in legacy_model_datas if os.path.exists(item[0])]

# Verify model files exist before building.
print("\n" + "=" * 80)
print("VERIFYING MODEL FILES FOR BUNDLING")
print("=" * 80)
for src, dest in model_datas:
    exists = os.path.exists(src)
    size = os.path.getsize(src) if exists else 0
    status = "FOUND" if exists else "MISSING"
    print(f"{status:10s} {src:40s} -> {dest:10s} ({size:>12,} bytes)")
print("=" * 80 + "\n")

# Collect all submodules from our flat packages.
hidden = []
for pkg in ("app", "inference", "pipeline", "ui", "utils"):
    hidden += collect_submodules(pkg)

hidden += [
    "inference.base",
    "inference.opencv_sr",
    "inference.registry",
    "inference.onnx_sr",
    "inference.onnx_cpu",
    "inference.onnx_directml",
    "inference.pytorch_cuda",
    "PIL",
    "PIL.Image",
    "PIL.JpegImagePlugin",
    "PIL.PngImagePlugin",
    "PIL.WebPImagePlugin",
    "PIL.BmpImagePlugin",
    "PIL.TiffImagePlugin",
    "numpy",
    "psutil",
    "onnxruntime",
    "cv2",
    "cv2.dnn_superres",
    "logging.handlers",
]

a = Analysis(
    ["main.py"],
    pathex=["."],
    binaries=[],
    datas=pyside6_datas + cv2_datas + app_config_datas + model_datas,
    hiddenimports=hidden,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=["pyi_rth_app.py"],
    excludes=["torch", "pytest", "hypothesis", "tkinter", "_tkinter"],
    win_no_prefer_redirects=False,
    win_private_assemblies=False,
    cipher=block_cipher,
    noarchive=False,
)

pyz = PYZ(a.pure, a.zipped_data, cipher=block_cipher)

exe = EXE(
    pyz,
    a.scripts,
    a.binaries,
    a.zipfiles,
    a.datas,
    [],
    name="ImageEnchanter",
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    upx_exclude=[],
    runtime_tmpdir=None,
    console=False,  # no console window
    disable_windowed_traceback=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
    icon=None,
)
