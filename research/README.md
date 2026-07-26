# Silukman Image Enhancer: Research & Reproducibility

This directory contains the reproducibility package for the Silukman Image Enhancer project. It includes documentation, configurations, and an orchestrator script to reproduce the benchmark results, statistical analyses, and paper assets.

## Directory Structure

- `scripts/`: Contains the main orchestrator (`reproduce.py`) and asset generators.
- `configs/`: Configuration files for different benchmark scenarios (e.g., `pilot_x2.yaml`).
- `analysis/`: Scripts for statistical analysis (`statistics.py`).
- `results/`: Output directory for generated CSVs, tables, and figures.
- `REPRODUCIBILITY.md`: Comprehensive step-by-step guide to reproducing the environment and results.
- `DATASET_CARD.md`: Details about dataset provenance, preparation, and licenses.
- `MODEL_CARD_REFERENCES.md`: Information on model acquisition, licenses, and checksums.
- `ENVIRONMENT.md`: Specifications of the required software and hardware environment.
- `EXPERIMENT_CHECKLIST.md`: Pre-flight checklist for researchers.

## Quick Start

To run the pilot reproduction pipeline:
```powershell
python research/scripts/reproduce.py --config research/configs/pilot_x2.yaml
```
*Note: By default, the orchestrator will not download datasets or models without explicit permission flags.*
