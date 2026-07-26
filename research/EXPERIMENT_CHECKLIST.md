# Experiment Checklist

Before running the full reproduction orchestrator (`reproduce.py`), ensure the following checklist is complete.

## 1. System & Environment
- [ ] OS is Windows 10/11 64-bit.
- [ ] Python 3.10 is active.
- [ ] `requirements.txt` and `requirements-gpu.txt` are installed.
- [ ] GPU drivers are up-to-date (DirectX 12 / DirectML compatible).

## 2. Models
- [ ] Models downloaded and located in `app/models/`.
- [ ] `MODEL_CARD_REFERENCES.md` reviewed for license compliance.

## 3. Dataset
- [ ] HR reference images placed in `experiments/datasets/hr/`.
- [ ] LR degradation script (`experiments/scripts/generate_baseline.py`) executed.
- [ ] `experiments/dataset_manifest.csv` populated and verified.
- [ ] `DATASET_CARD.md` reviewed for provenance and licenses.

## 4. Execution
- [ ] Configure `research/configs/pilot_x2.yaml` (or equivalent config).
- [ ] Verify `allow_download: false` in config unless explicitly authorized.
- [ ] Run the orchestrator: `python research/scripts/reproduce.py --config research/configs/pilot_x2.yaml`

## 5. Reporting
- [ ] Check `research/results/` for CSV files.
- [ ] Check `paper/generated/tables/` and `paper/generated/figures/` for compiled assets.
- [ ] Generate PDF using Pandoc.
