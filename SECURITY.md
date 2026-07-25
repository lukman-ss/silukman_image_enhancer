# Security Policy

## Supported Versions

The following versions of Silukman Image Enhancer currently receive security updates:

| Version | Supported          |
| ------- | ------------------ |
| 1.1.x   | ✅ Active support  |
| 1.0.x   | ⚠️ Critical fixes only |
| < 1.0   | ❌ No longer supported |

## Scope

Silukman Image Enhancer is a **local-first, offline desktop application**. It does not transmit data to external servers, does not accept network connections, and does not handle user authentication or credentials in normal operation.

Security concerns relevant to this project include:

- **Malicious model files**: ONNX/PB model files loaded from untrusted sources could potentially contain crafted tensor operations.
- **Path traversal**: File path handling in CLI arguments or batch processing.
- **Dependency vulnerabilities**: Third-party packages (ONNX Runtime, Pillow, NumPy, PyQt6, etc.) with known CVEs.
- **PyInstaller bundle integrity**: Bundled executable tampered after distribution.

## Reporting a Vulnerability

If you discover a security vulnerability, **please do not open a public GitHub issue**.

### How to Report

1. **GitHub Private Security Advisory** (preferred):
   Go to [Security → Advisories → New draft security advisory](https://github.com/lukman-ss/silukman_image_enhancer/security/advisories/new) and submit a private report.

2. **Email** (alternative):
   Send details to the maintainer via the email listed on the [GitHub profile](https://github.com/lukman-ss).

### What to Include

Please provide as much of the following as possible:

- A description of the vulnerability and its potential impact
- Steps to reproduce (proof of concept if available)
- The version or commit hash affected
- Any suggested mitigation or fix

### Response Timeline

| Stage | Target |
|-------|--------|
| Acknowledgment | Within **3 business days** |
| Initial assessment | Within **7 business days** |
| Fix or mitigation | Within **30 days** for critical issues |
| Public disclosure | After fix is released and users have time to update |

## Third-Party Dependencies

This project relies on several third-party libraries. Known CVEs in dependencies should be reported upstream to those projects. We monitor dependency security via:

- [`pip-audit`](https://pypi.org/project/pip-audit/) for Python package vulnerabilities
- GitHub Dependabot alerts (enabled on this repository)

To check your local installation:

```bash
pip install pip-audit
pip-audit -r requirements.txt
```

## Model File Integrity

Pre-bundled ONNX and PB model files included in this repository are sourced from well-known, publicly audited open-source model zoos (Real-ESRGAN, SwinIR, OpenCV DNN). Their SHA checksums can be verified via `models/metadata.yaml`.

Do **not** replace model files with untrusted sources, as malformed model weights can cause unexpected behavior during inference.
