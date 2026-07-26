# Environment Specification

To ensure exact reproducibility of the execution performance and benchmark metrics, the hardware and software environment used in the original run is documented below.

## Software Environment
- **Operating System**: Microsoft Windows 10 / 11 (64-bit)
- **Python Version**: 3.10.x
- **ONNX Runtime**: 1.24.4 (DirectML Execution Provider)
- **Computer Vision**: OpenCV 4.9.0
- **Image Processing**: Pillow (PIL)

## Python Dependencies (Lock)
For exact replication, use the following core dependencies:
```
onnxruntime-directml==1.24.4
opencv-python==4.9.0.80
Pillow>=10.0.0
numpy>=1.24.0
pandas>=2.0.0
scipy>=1.10.0
matplotlib>=3.7.0
seaborn>=0.12.0
```
*Note: `skimage` was absent in the original preliminary evaluation, resulting in missing SSIM metrics. If SSIM is desired, install `scikit-image`.*

## Hardware Baseline
The baseline preliminary results were generated on the following hardware:
- **CPU**: AMD Ryzen 5 / Intel Core i5 (6 cores or higher)
- **RAM**: 16 GB DDR4
- **GPU**: NVIDIA RTX 3060 12GB
- **Storage**: NVMe Gen3 SSD

Deviations in hardware (especially using CPU-only or integrated graphics) will heavily affect the results in the `backend_performance` and `quality_runtime_tradeoff` tables.
