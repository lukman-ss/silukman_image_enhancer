# Software Artifact Declaration: Silukman Image Enhancer

This artifact represents a client-side, local-first image enhancement software pipeline. It incorporates automated preset routing, backend/model selection, overlapping tiled inference, face-safe region masking, quality delta calculation, and gated export validation.

## Artifact Metadata

- **Software Name**: Silukman Image Enhancer
- **Operating System**: Microsoft Windows 10 / 11 (64-bit)
- **Programming Language**: Python 3.10+
- **Primary AI Frameworks**: ONNX Runtime (CPU & DirectML Execution Provider), OpenCV DNN module.
- **Verification License**: MIT License
- **Scientific Claim**: 
  "Silukman Image Enhancer is a local-first image enhancement pipeline with preset routing, backend/model selection, quality-gated export validation, fallback prevention, and transparent baseline-aware reporting."

## System Capabilities

1. **Local-First Executions**: Runs models offline, eliminating external API latency and cloud privacy risks.
2. **Quality Gated Exporter**: Evaluates sharpness, edge density, and texture variance of the enhanced image against standard bicubic baseline at export time.
3. **Safe Resize Fallback**: Automatically overwrites low-quality AI outputs or unsafe portrait results with clean bicubic resizes to prevent hallucinated details from saving to disk.
4. **Anti-Plastic Face Guard**: Detects skin smoothing ratios and texture loss on faces, blocking distorted GAN-based details.

## Hardware Resource Requirements

| Component | Minimum Specification | Recommended Specification |
| :--- | :--- | :--- |
| **CPU** | Dual-core x64 Processor | 8-core modern x64 Processor |
| **GPU** | Integrated Graphics (Intel/AMD) | Dedicated NVIDIA RTX / AMD Radeon (DirectX 12) |
| **RAM** | 8 GB | 16 GB or higher |
| **VRAM** | N/A (Shared RAM) | 4 GB Dedicated Video RAM or higher |

## Repository Layout and Map

- `app/`: Primary application source packages (resolvers, analyzers, registry, queues).
- `pipeline/`: Image processing steps (overlap tiling, face detection, exporter, validator).
- `inference/`: Provider wrappers (DirectML GPU, CPU, OpenCV SR).
- `ui/`: Desktop graphical user interface built with PySide6.
- `docs/`: System documentation index, troubleshooting, and reproducibility instructions.
- `paper/`: Preprint research draft.
- `experiments/`: Dataset manifest, summary results, benchmark scripts, and sample reports.
- `tools/`: Development diagnostics and pre-release check scripts.
