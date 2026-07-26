# Software Artifact Declaration: Silukman Image Enhancer

<!--
  Metadata source: paper/metadata.yaml
  DO NOT edit title, version, author, DOI, or repository URL here independently.
  Run paper/validate_metadata.py to verify consistency across all files.
-->

This artifact represents a client-side, local-first image enhancement software pipeline. It incorporates automated preset routing, backend/model selection, overlapping tiled inference, face-safe region masking, quality delta calculation, and gated export validation.

## Artifact Metadata

| Field | Value |
|---|---|
| **Software Name** | Silukman Image Enhancer |
| **Version** | v1.1.1 |
| **Release Date** | 2026-07-25 |
| **Author** | Lukman, Lukman |
| **ORCID** | *(not yet registered — see [orcid.org/register](https://orcid.org/register))* |
| **Affiliation** | *(not listed)* |
| **License** | MIT |
| **Repository** | <https://github.com/lukman-ss/silukman_image_enhancer> |
| **Archived Version** | <https://zenodo.org/records/21543303> |
| **Zenodo DOI** | [10.5281/zenodo.21543303](https://doi.org/10.5281/zenodo.21543303) |
| **Preprint DOI** | *(not yet submitted — placeholder until published)* |
| **Operating System** | Microsoft Windows 10 / 11 (64-bit) |
| **Programming Language** | Python 3.10+ |
| **Primary AI Frameworks** | ONNX Runtime 1.24.4 (CPU & DirectML), OpenCV DNN |

## Scientific Claim

> "Silukman Image Enhancer is a local-first image enhancement pipeline with preset routing, backend/model selection, quality-gated export validation, fallback prevention, and transparent baseline-aware reporting."

This is a description of software architecture and engineering behaviour, not a performance claim. No claim is made that the pipeline consistently outperforms standard interpolation baselines. See `paper/preprint.md` Section 7 for preliminary evaluation results.

## System Capabilities

1. **Local-First Execution**: Runs models offline, eliminating external API latency and cloud privacy risks.
2. **Quality-Gated Exporter**: Evaluates sharpness, edge density, and texture variance of the enhanced image against a standard bicubic baseline at export time using heuristic spatial metrics.
3. **Safe Resize Fallback**: Automatically overwrites low-quality AI outputs or unsafe portrait results with clean bicubic resizes to prevent hallucinated details from saving to disk.
4. **Anti-Plastic Face Guard**: Detects skin smoothing ratios and texture loss on faces, blocking distorted GAN-based details.

## Hardware Resource Requirements

| Component | Minimum Specification | Recommended Specification |
| :--- | :--- | :--- |
| **CPU** | Dual-core x64 Processor | 8-core modern x64 Processor |
| **GPU** | Integrated Graphics (Intel/AMD) | Dedicated NVIDIA RTX / AMD Radeon (DirectX 12) |
| **RAM** | 8 GB | 16 GB or higher |
| **VRAM** | N/A (Shared RAM) | 4 GB Dedicated Video RAM or higher |

## Repository Layout

- `app/`: Primary application source packages (resolvers, analyzers, registry, queues).
- `pipeline/`: Image processing steps (overlap tiling, face detection, exporter, validator).
- `inference/`: Provider wrappers (DirectML GPU, CPU, OpenCV SR).
- `ui/`: Desktop graphical user interface built with PySide6.
- `docs/`: System documentation index, troubleshooting, and reproducibility instructions.
- `paper/`: Preprint research draft, references, metadata, and validation scripts.
- `experiments/`: Dataset manifest, summary results, benchmark scripts, and sample reports.
- `tools/`: Development diagnostics and pre-release check scripts.

## Citation

If you use this software, please cite:

```
Lukman, L. (2026). Silukman Image Enhancer: A Local-First Image Enhancement Pipeline
with Safety-Aware Fallback and Quality-Gated Export Validation (Version v1.1.1)
[Computer software]. Zenodo. https://doi.org/10.5281/zenodo.21543303
```

Or use the `CITATION.cff` file in the repository root.
