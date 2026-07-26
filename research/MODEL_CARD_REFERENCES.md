# Model Card & References

The Silukman Image Enhancer does not train its own models. It utilizes publicly available, pre-trained ONNX models.

## Model Acquisition
Models are not bundled with the repository due to file size constraints.
Use the built-in downloader:
```powershell
python app/scripts/download_models.py --required-only
```
*Note: Automated reproducible scripts will NOT download models unless the `--allow-download` flag is explicitly provided.*

## Models Used

| Architecture | Variant | Expected SHA256 Checksum | License | Reference |
| :--- | :--- | :--- | :--- | :--- |
| **Real-ESRGAN** | realesrgan-x4plus | `3a5bc3d84f86d11e89a5382bc1df3e0e8e9dc2a1b94b0f3408a6e812d45c55c0` | BSD-3-Clause | Wang et al., 2021 |
| **Real-ESRGAN** | realesrgan-x4plus-anime | `91a8e1b6540d5885c4a520e7d5cfbcf5d0b93e4efbfdc18c1763a1e4d9c7923f` | BSD-3-Clause | Wang et al., 2021 |
| **SwinIR** | swinir-real-sr-x4 | `c5db0e9c7a2bb43f87a8b60058b88d40788647087efba462e7db54b032d8ffcd` | Apache 2.0 | Liang et al., 2021 |
| **EDSR** | edsr-x4 | `8f57dc6beec0cb9f3f9f4a9b69fc482f50b4453b34dbef7e01d368e7d8258e74` | BSD-3-Clause | Lim et al., 2017 |

## Model Licenses
Users are responsible for verifying that the model licenses permit their intended use case. The ONNX models downloaded via the script are subject to the terms set by their original creators.
