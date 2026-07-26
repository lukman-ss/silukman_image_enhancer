# Dataset Card

This dataset card describes the datasets used for evaluating the Silukman Image Enhancer pipeline.

## Dataset Preparation
The benchmark relies on high-resolution (HR) ground-truth images.
1. Create a directory: `experiments/datasets/hr/`
2. Place pristine reference images in this directory.
3. Update `experiments/dataset_manifest.csv` with the image metadata.

## Controlled Degradation
To evaluate super-resolution, we synthetically degrade HR images to create Low-Resolution (LR) inputs.
- **Downsampling**: Bicubic interpolation with anti-aliasing.
- **Compression**: JPEG compression (quality 70-90) to simulate social media artifacts.
- **Noise**: Additive Gaussian noise (sigma 2-5).

Run `experiments/scripts/generate_baseline.py` to create the controlled LR inputs.

## Dataset Licenses
All test images used in the preliminary internal evaluation are classified as "Synthetic AI-generated sample for internal testing; publication license pending review."
If using public datasets (e.g., Set5, Set14, DIV2K), researchers must adhere to their respective licenses. Do not distribute copyrighted images without permission.
