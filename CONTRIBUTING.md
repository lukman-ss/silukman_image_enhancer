# Contributing to Silukman Image Enhancer

Thank you for your interest in contributing! This document describes how to set up a development environment, the project's conventions, and how to submit changes.

---

## Table of Contents

- [Getting Started](#getting-started)
- [Development Setup](#development-setup)
- [Project Structure](#project-structure)
- [How to Contribute](#how-to-contribute)
- [Code Style](#code-style)
- [Testing](#testing)
- [Submitting a Pull Request](#submitting-a-pull-request)
- [Reporting Bugs](#reporting-bugs)
- [Feature Requests](#feature-requests)

---

## Getting Started

1. **Fork** the repository on GitHub.
2. **Clone** your fork locally:
   ```powershell
   git clone https://github.com/<your-username>/silukman_image_enhancer.git
   cd silukman_image_enhancer
   ```
3. Add the upstream remote:
   ```powershell
   git remote add upstream https://github.com/lukman-ss/silukman_image_enhancer.git
   ```

---

## Development Setup

### Requirements

- Python 3.10–3.12
- Windows 10/11 (for DirectML GPU support; CPU-only mode works cross-platform)
- Git

### Installation

```powershell
# Create virtual environment
python -m venv .venv
.\.venv\Scripts\activate

# Install all dependencies including dev tools
pip install -r requirements.txt -r requirements-dev.txt

# (Optional) GPU acceleration via DirectML
pip install -r requirements-gpu.txt

# Download required model files
python app/scripts/download_models.py --required-only
```

### Verify Setup

```powershell
# Run the unit test suite
pytest tests/unit -v

# Launch the desktop UI
python main.py
```

---

## Project Structure

```
silukman_image_enhancer/
├── app/               # Core application logic (routing, scoring, models)
├── inference/         # Backend inference engines (ONNX, OpenCV DNN, PyTorch)
├── pipeline/          # Enhancement pipeline, exporter, validator
├── ui/                # PyQt6 desktop interface components
├── utils/             # Shared utilities (logging, file validation)
├── tools/             # Diagnostic CLI tools and A/B test scripts
├── experiments/       # Research benchmark scripts, reports, and metrics
│   └── scripts/       # Benchmark runners (run_benchmark.py, compute_metrics.py, etc.)
├── samples/           # Input and reference images for benchmarks
├── docs/              # Full technical documentation
├── tests/             # Fast unit tests (safe to run on any machine)
└── tests_risky/       # Integration/property tests (require GPU/models)
```

---

## How to Contribute

### Types of Contributions Welcome

| Type | Notes |
|------|-------|
| 🐛 Bug fixes | Always welcome — please include a test if possible |
| 📖 Documentation | Improvements to `docs/`, inline docstrings, or `README.md` |
| 🧪 New benchmark scripts | Add to `experiments/scripts/` |
| 🔧 New inference backends | Add under `inference/` following `base.py` interface |
| 🖼️ New presets | Define in `app/preset_registry.py` with routing rules |
| ✅ New unit tests | Add to `tests/unit/` |

### What to Avoid

- Do **not** commit large binary files (model weights > 50 MB) unless discussed in an issue first.
- Do **not** commit generated output images, scratch directories, or local logs.
- Do **not** hardcode absolute paths to local directories.

---

## Code Style

- **Python version**: 3.10+ compatible syntax
- **Type annotations**: Use type hints on all public functions and methods
- **Docstrings**: Google-style docstrings for modules, classes, and public functions
- **Formatting**: PEP 8 compliant. We recommend `ruff` or `flake8`:
  ```powershell
  pip install ruff
  ruff check .
  ```
- **Import order**: Standard library → third-party → local imports (separated by blank lines)
- **No magic numbers**: Use named constants or config entries

---

## Testing

### Running Tests

```powershell
# Unit tests (fast, no GPU needed)
pytest tests/unit -v

# Integration tests (require models + Windows GPU)
pytest tests_risky/integration -v

# Coverage report
pytest tests/unit --cov=app --cov=inference --cov=pipeline --cov-report=term-missing
```

### Writing Tests

- Unit tests go in `tests/unit/test_<module_name>.py`
- Tests must not depend on real model files being present — mock them
- Integration tests that require actual inference go in `tests_risky/`
- Name test functions as `test_<what>_<condition>_<expected_result>`

---

## Submitting a Pull Request

1. Create a feature branch from `main`:
   ```powershell
   git checkout -b feat/your-feature-name
   ```
2. Make your changes with clear, atomic commits:
   ```
   feat: add LANCZOS4 baseline option to generate_baseline.py
   fix: handle missing reference image in run_benchmark.py
   docs: clarify quality gate threshold in pipeline-quality-export.md
   ```
3. Ensure tests pass:
   ```powershell
   pytest tests/unit -v
   ```
4. Push your branch and open a Pull Request against `main`.
5. Fill in the PR template describing what changed and why.

### PR Checklist

- [ ] My changes are scoped to one concern
- [ ] I have added or updated tests where applicable
- [ ] I have updated documentation if behavior changed
- [ ] No hardcoded paths, credentials, or local-machine-specific values
- [ ] `git status` shows no unintended files staged

---

## Reporting Bugs

Open a [GitHub Issue](https://github.com/lukman-ss/silukman_image_enhancer/issues/new?template=bug_report.md) with:

- Your OS and Python version
- Steps to reproduce
- Expected vs actual behavior
- Relevant logs or error output (redact any personal paths)

---

## Feature Requests

Open a [GitHub Issue](https://github.com/lukman-ss/silukman_image_enhancer/issues/new?template=feature_request.md) describing:

- The problem you are trying to solve
- Your proposed solution or approach
- Any relevant prior art or references

---

## Code of Conduct

By participating in this project, you agree to abide by our [Code of Conduct](CODE_OF_CONDUCT.md).
