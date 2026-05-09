# Tasks: Image Enchanter — Critical Fixes

## Task List

- [x] 1 Buat ModelResolver (`app/model_resolver.py`)
  - [x] 1.1 Definisikan `ModelNotFoundError` dan `ModelFileNotFoundError`
  - [x] 1.2 Definisikan `MODEL_MAP` dengan entri `opencv_edsr_x2` dan `opencv_edsr_x4`
  - [x] 1.3 Implementasikan `resolve_model(model_id, scale, backend_type) -> tuple[str, dict]`
  - [x] 1.4 Tulis unit tests di `tests/unit/test_model_resolver.py`

- [x] 2 Perbaiki OpenCVSRBackend (`inference/opencv_sr.py`)
  - [x] 2.1 Ubah `initialize()` agar menggunakan `model_path` dari parameter (bukan hardcoded)
  - [x] 2.2 Tambahkan validasi `os.path.exists(model_path)` sebelum load model
  - [x] 2.3 Tambahkan `DimensionMismatchError` dan validasi dimensi output di `run()`
  - [x] 2.4 Tulis unit tests di `tests/unit/test_opencv_sr_backend.py`

- [x] 3 Perbarui BackendRegistry (`inference/registry.py`)
  - [x] 3.1 Tambahkan `BackendType.OPENCV_SR = "opencv_sr"` ke enum
  - [x] 3.2 Tambahkan `OpenCVSRBackend` ke `_BACKEND_CLASS_MAP`
  - [x] 3.3 Perbarui `FALLBACK_CHAIN` menjadi `[PYTORCH_CUDA, ONNX_DIRECTML, OPENCV_SR, ONNX_CPU]`
  - [x] 3.4 Implementasikan `get_backend_capabilities() -> dict` dengan `BACKEND_CAPABILITIES` matrix
  - [x] 3.5 Implementasikan `validate_model_format(model_path, backend_type)` dengan `IncompatibleModelFormatError`
  - [x] 3.6 Perbarui unit tests di `tests/unit/test_backend_registry.py`

- [x] 4 Perbaiki color space di Pipeline (`pipeline/pipeline.py`)
  - [x] 4.1 Perbaiki `_apply_denoise()`: tambahkan RGB→BGR sebelum `fastNlMeansDenoisingColored`, BGR→RGB sesudah
  - [x] 4.2 Perbaiki `_apply_color_cleanup()`: ganti `COLOR_BGR2LAB` + `COLOR_LAB2BGR` dengan `COLOR_RGB2LAB` + `COLOR_LAB2RGB`
  - [x] 4.3 Perbaiki `_apply_edge_enhancement()`: ganti `COLOR_BGR2GRAY` dengan `COLOR_RGB2GRAY`
  - [x] 4.4 Tambahkan fungsi `split_alpha(image) -> tuple[np.ndarray, np.ndarray]`
  - [x] 4.5 Tambahkan fungsi `merge_alpha(rgb, alpha) -> np.ndarray`
  - [x] 4.6 Integrasikan alpha handling di `_process_image()` untuk input RGBA
  - [x] 4.7 Tambahkan handler `OperationType.FACE_ENHANCE` ke `_OP_HANDLERS`
  - [x] 4.8 Tulis unit tests di `tests/unit/test_pipeline_dimensions.py`

- [x] 5 Buat EnhancementValidator (`pipeline/enhancement_validator.py`)
  - [x] 5.1 Implementasikan `validate_enhancement(input_image, output_image, scale_factor, operation_summary) -> dict`
  - [x] 5.2 Tambahkan pengecekan dimensi: `scale_factor > 1` tapi output dimensions == input dimensions → status FAILED
  - [x] 5.3 Tambahkan pengecekan pixel diff, sharpness, noise, dan color delta
  - [x] 5.4 Tulis unit tests

- [x] 6 Buat QualityScorer (`app/quality_scorer.py`)
  - [x] 6.1 Implementasikan `QualityScorer.score(before, after, scale_factor) -> QualityReport`
  - [x] 6.2 Implementasikan Tenengrad sharpness scoring (dinormalisasi per resolusi)
  - [x] 6.3 Implementasikan MAD noise estimator pada high-frequency residual Gaussian blur
  - [x] 6.4 Implementasikan block boundary artifact detection (boundary diff vs non-boundary diff)
  - [x] 6.5 Implementasikan color delta scoring
  - [x] 6.6 Implementasikan verdict assignment sesuai threshold spec
  - [x] 6.7 Tulis unit tests di `tests/unit/test_quality_scorer.py`

- [x] 7 Perbarui Models (`app/models.py`)
  - [x] 7.1 Tambahkan `OperationType.FACE_ENHANCE = "face_enhance"` ke enum
  - [x] 7.2 Tambahkan `QualityReport` dataclass

- [x] 8 Buat FaceEnhancer (`pipeline/face_enhancer.py`)
  - [x] 8.1 Implementasikan `FaceEnhancer.enhance(image) -> np.ndarray`
  - [x] 8.2 Implementasikan `_create_feathered_mask(shape, face_rects) -> np.ndarray`
  - [x] 8.3 Integrasikan dengan `FaceDetector` yang sudah ada

- [x] 9 Perbarui PresetRegistry (`app/preset_registry.py`)
  - [x] 9.1 Ganti semua `model_id` fiktif dengan `opencv_edsr_x2` atau `opencv_edsr_x4`
  - [x] 9.2 Tambahkan preset `"Portrait Natural"` dengan operasi DENOISE + UPSCALE + FACE_ENHANCE + COLOR_CLEANUP + SHARPEN light
  - [x] 9.3 Rename preset `"Fast"` → `"Fast Upscale"`, `"Balanced"` → `"Photo Detail"`, `"Restore Compressed"` → `"Compressed Recovery"`
  - [x] 9.4 Perbarui unit tests di `tests/unit/test_preset_registry.py`

- [x] 10 Perbaiki TileManager (`pipeline/tile_manager.py`)
  - [x] 10.1 Tambahkan assertion validasi dimensi output setelah `merge()`: `assert result.shape == (H*scale, W*scale, C)`
  - [x] 10.2 Implementasikan `SAVE_TILE_DEBUG` mode: simpan tiles ke folder debug jika env var aktif
  - [x] 10.3 Perbarui unit tests di `tests/unit/test_tile_manager.py`

- [x] 11 Perbarui Exporter (`pipeline/exporter.py`)
  - [x] 11.1 Tambahkan parameter `quality_report` dan `enhancement_meta` ke `export()`
  - [x] 11.2 Implementasikan `_write_sidecar_json()` dengan semua required fields
  - [x] 11.3 Tambahkan try/except di `export()` untuk sidecar JSON (gagal → warning, bukan exception)
  - [x] 11.4 Perbarui unit tests di `tests/unit/test_exporter.py`

- [x] 12 Perbaiki Analyzer (`app/analyzer.py`)
  - [x] 12.1 Ganti `_compute_noise_level()` dengan MAD estimator pada high-frequency residual
  - [x] 12.2 Perbarui `_compute_blur_level()` dengan Tenengrad/Sobel energy, normalisasi per resolusi
  - [x] 12.3 Perbarui `_compute_artifact_level()` dengan block boundary diff vs non-boundary diff
  - [x] 12.4 Perbarui `_classify_image_type()` dengan saturation flatness, edge clean ratio, gradient smoothness
  - [x] 12.5 Perbarui `_detect_thin_text()` dengan edge density + connected component ratio
  - [x] 12.6 Tulis unit tests di `tests/unit/test_analyzer.py`

- [x] 13 Buat CLI Compare Tool (`tools/compare_images.py`)
  - [x] 13.1 Implementasikan argparse CLI dengan argumen `before`, `after`, `--scale`, `--report`, `--crops`
  - [x] 13.2 Integrasikan dengan `QualityScorer` untuk semua metrik
  - [x] 13.3 Implementasikan output format: Scale Pass, Sharpness Before/After, Noise Before/After, Enhancement Score, Verdict
  - [x] 13.4 Implementasikan opsi `--crops` untuk ekspor crop comparison

- [x] 14 Tulis Property-Based Tests (`tests/property/test_critical_fixes_properties.py`)
  - [x] 14.1 P1: `resolve_model` selalu return path yang exists untuk valid model_id
  - [x] 14.2 P2: `resolve_model` raise `ModelNotFoundError` untuk semua ID tidak dikenal
  - [x] 14.3 P3: OpenCVSR output shape == `(H*scale, W*scale, C)` untuk semua `(H, W)` valid
  - [x] 14.4 P4: RGB channel order preserved setelah semua pipeline operations
  - [x] 14.5 P5: `split_alpha` + `merge_alpha` = identity untuk alpha channel
  - [x] 14.6 P6: `scale_factor > 1` + same dimensions → `FAILED_FAKE_ENHANCEMENT`
  - [x] 14.7 P7: `validate_enhancement` dengan dimensi salah → `status == "FAILED"`
  - [x] 14.8 P8: successful export → sidecar JSON exists dengan semua required fields

- [x] 15 Tulis Integration Tests
  - [x] 15.1 `tests/integration/test_end_to_end_opencv_sr.py`: JPEG → OpenCVSR → output PNG + sidecar JSON
  - [x] 15.2 `tests/integration/test_batch_resilience.py`: batch dengan satu file corrupt tidak menghentikan batch
  - [x] 15.3 `tests/integration/test_backend_fallback.py`: mock GPU failure → fallback ke OPENCV_SR

- [x] 16 Perbarui UI
  - [x] 16.1 Buat `EnhancementReportPanel` widget yang menampilkan semua field QualityReport
  - [x] 16.2 Tambahkan warning banner untuk verdict `FAILED_FAKE_ENHANCEMENT`
  - [x] 16.3 Tambahkan zoom levels (100%/200%/400%/fit) ke `ui/preview_panel.py`
  - [x] 16.4 Tambahkan mode split before-after dan side-by-side dengan synchronized pan
