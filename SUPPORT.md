# Support

## Getting Help

There are several ways to get support for Silukman Image Enhancer:

### 📖 Read the Documentation First

Before opening an issue, please check the documentation:

| Document | Description |
|----------|-------------|
| [README.md](README.md) | Quick start, installation, and usage |
| [docs/troubleshooting.md](docs/troubleshooting.md) | Common errors, missing models, provider issues |
| [docs/presets-and-routing.md](docs/presets-and-routing.md) | How preset routing and quality gating works |
| [docs/models-and-inference.md](docs/models-and-inference.md) | Model setup, DirectML, ONNX runtime |
| [docs/reproducibility.md](docs/reproducibility.md) | Reproducing benchmark results |
| [docs/testing.md](docs/testing.md) | Running tests and diagnosing failures |

### 🐛 Bug Reports

If you found a bug, open a [GitHub Issue](https://github.com/lukman-ss/silukman_image_enhancer/issues) with:

- Your OS version and Python version
- Steps to reliably reproduce the problem
- Expected vs actual behavior
- Relevant error output or logs (redact any personal file paths)

### 💡 Feature Requests

Have an idea for an improvement? Open a [GitHub Issue](https://github.com/lukman-ss/silukman_image_enhancer/issues) with the label `enhancement` and describe:

- The use case you are trying to solve
- Your proposed approach (optional)

### 🔒 Security Vulnerabilities

**Do not open a public issue for security vulnerabilities.** Instead, follow the process described in [SECURITY.md](SECURITY.md).

### 💬 Discussions

For general questions, research discussions, or sharing results, use [GitHub Discussions](https://github.com/lukman-ss/silukman_image_enhancer/discussions).

---

## Common Issues & Quick Fixes

### Missing model files

```powershell
# Re-download required models
python app/scripts/download_models.py --required-only
```

### DirectML / GPU not detected

```powershell
# Check available ONNX Runtime providers
python -c "import onnxruntime as ort; print(ort.get_available_providers())"

# Install DirectML support
pip install onnxruntime-directml
```

### Application crashes on startup (bundled EXE)

```powershell
# Verify the bundle integrity
python verify_bundle.py
```

### Benchmark produces only baseline results (AI not running)

This is expected behavior when:
- No compatible GPU/DirectML provider is detected
- The quality gate rejects the AI output as not better than bicubic

See [docs/pipeline-quality-export.md](docs/pipeline-quality-export.md) for details on how the quality gate works.

---

## Scope of Support

This is an open-source project maintained on a best-effort basis. Response times are not guaranteed. Priority is given to:

1. Reproducibility issues that affect the research artifact validity
2. Critical bugs in the core pipeline
3. Documentation improvements

General usage questions may receive slower responses.
