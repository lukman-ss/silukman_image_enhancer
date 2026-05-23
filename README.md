# Image Enchanter

A local-first desktop image enhancement application for Windows. It enhances photos, product images, text/screenshots, anime/illustrations, transparent assets, and compressed social/chat images without cloud processing.

## Quick Start

### Installation

1. Clone the repository.
2. Create and activate a virtual environment:
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\activate
   ```
3. Install dependencies:
   ```powershell
   pip install -r requirements.txt -r requirements-gpu.txt
   ```
4. Download the required AI models:
   ```powershell
   python app/scripts/download_models.py --required-only
   ```

### Running the Application

- **Desktop UI**:
  ```powershell
  python main.py
  ```
- **CLI Enhancer**:
  ```powershell
  python enhance.py <input_image_path> --output <output_image_path> --scale 2 --preset "Balanced HD"
  ```

## Documentation

Comprehensive documentation is available in the [docs/](docs/README.md) directory:

### Core Documentation
- **[Project Overview](docs/project-overview.md)**: Product scope, supported workflows, and limits.
- **[Repository Map](docs/repository-map.md)**: Folder and file layout by responsibility.
- **[Architecture](docs/architecture.md)**: System design and components integration.

### Runtime & Advanced Features
- **[Presets and Routing](docs/presets-and-routing.md)**: Configuration of enhancement presets, routing rules, and speed caps.
- **[Models and Inference](docs/models-and-inference.md)**: Model manifest, execution providers (DirectML, CPU, CUDA), and scale adapters.
- **[Pipeline, Quality, and Export](docs/pipeline-quality-export.md)**: Detail-recovery quality metrics, tiling, and export validations.
- **[UI and Workflows](docs/ui-and-workflows.md)**: Desktop panels, queue processing, and crop comparison views.

### Operations & Diagnostics
- **[CLI and Tools](docs/cli-and-tools.md)**: Details on standalone runner commands and diagnostic utilities.
- **[Testing](docs/testing.md)**: Test suites (unit vs. risky tests) and regression checks.
- **[Build and Packaging](docs/build-and-packaging.md)**: Building a single-file executable using PyInstaller.
- **[Troubleshooting](docs/troubleshooting.md)**: Common failure points, model downloads, and report analysis.
- **[Technical Change History](docs/technical-change-history.md)**: Consolidated development logs and architectural evolution notes.
