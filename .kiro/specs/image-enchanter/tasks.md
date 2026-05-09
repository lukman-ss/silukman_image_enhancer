# Tasks: Image Enchanter

## Task List

- [x] 1. Project Setup and Core Infrastructure
  - [x] 1.1 Initialize Python project structure dengan layout modular (ui/, app/, inference/, pipeline/, utils/)
  - [x] 1.2 Setup pyproject.toml / requirements.txt dengan semua dependencies (PySide6, onnxruntime, torch, Pillow, OpenCV, NumPy, hypothesis, pytest, pytest-qt)
  - [x] 1.3 Buat BackendInterface abstract base class dengan method: initialize, run, unload, is_available, backend_type
  - [x] 1.4 Buat data models: Job, JobStatus, EnhancementMode, Preset, Operation, ExportConfig, AnalysisResult, MemoryEstimate, TileConfig
  - [x] 1.5 Setup Logger dengan RotatingFileHandler (10MB limit, 3 file retention), thread-safe logging
  - [x] 1.6 Buat PresetRegistry dengan 9 built-in presets: Fast, Balanced, High Quality, Text Safe, Anime Clean, Photo Natural, Restore Compressed, Old Photo Gentle, Transparent Asset

- [x] 2. Inference Backends
  - [x] 2.1 Implementasi OnnxCpuBackend yang mengimplementasikan BackendInterface menggunakan onnxruntime (CPU provider)
  - [x] 2.2 Implementasi OnnxDirectMLBackend yang mengimplementasikan BackendInterface menggunakan onnxruntime (DirectML provider)
  - [x] 2.3 Implementasi PytorchCudaBackend yang mengimplementasikan BackendInterface menggunakan torch CUDA
  - [x] 2.4 Buat BackendRegistry dengan: detect_available_backends(), load_backend(), fallback_chain (CUDA → DirectML → CPU)
  - [x] 2.5 Implementasi lazy loading: backend hanya di-load saat pertama kali dibutuhkan, bukan saat startup
  - [x] 2.6 Implementasi model reuse: model yang sama tidak di-reload untuk batch jobs dengan preset yang sama

- [x] 3. Image Pipeline
  - [x] 3.1 Implementasi Pipeline class yang mengeksekusi operasi dalam urutan: denoise → deblur → artifact_reduction → upscale → sharpen → edge_enhancement
  - [x] 3.2 Implementasi TileManager: split() dengan overlap, merge() dengan blending (minimum 16px overlap), estimate_memory()
  - [x] 3.3 Implementasi FaceDetector menggunakan OpenCV atau model ringan, dengan graceful fallback jika gagal
  - [x] 3.4 Implementasi Analyzer: evaluasi noise level, blur level, JPEG artifact level, image type, face presence, thin text presence
  - [x] 3.5 Implementasi Exporter: support PNG/JPG/WEBP, preserve alpha channel, preserve EXIF metadata, semua naming modes

- [x] 4. Queue and Application Layer
  - [x] 4.1 Implementasi QueueManager sebagai QObject dengan signals: job_progress, job_completed, job_failed, batch_progress
  - [x] 4.2 Implementasi job execution via QThreadPool dengan JobWorker (tidak memblokir UI thread)
  - [x] 4.3 Implementasi queue actions: retry failed job, clear completed, stop after current, cancel selected job
  - [x] 4.4 Implementasi queue state persistence (JSON) dan restore saat app restart
  - [x] 4.5 Implementasi resource estimation sebelum processing: RAM, VRAM, output file size, warning jika > 80% threshold
  - [x] 4.6 Implementasi backend fallback: GPU failure → log → notify user → switch ke CPU, retry job

- [x] 5. UI Layer (PySide6)
  - [x] 5.1 Buat MainWindow dengan layout utama: toolbar, batch panel, preview panel, settings panel, status bar
  - [x] 5.2 Implementasi BatchPanel: drag-and-drop file/folder, queue table dengan per-job status dan progress, queue action buttons
  - [x] 5.3 Implementasi PreviewPanel: crop rectangle selection, before/after split view, zoom 100%/200%/400%, pan navigation
  - [x] 5.4 Implementasi SettingsPanel: backend selection, scale factor, enhancement mode, preset selection, tile config, export config
  - [x] 5.5 Implementasi progress updates: progress bar dan job status diupdate minimal setiap 2 detik via Qt signals
  - [x] 5.6 Implementasi "View Log" button yang membuka log file di default text editor
  - [x] 5.7 Implementasi non-blocking warning/notification untuk: GPU fallback, resource threshold exceeded, 8x scale warning
  - [x] 5.8 Implementasi Analyzer result display: tampilkan recommended mode dan preset sebelum processing dimulai

- [x] 6. Preview Region Processing
  - [x] 6.1 Implementasi PreviewWorker yang memproses hanya crop region yang dipilih user di worker thread
  - [x] 6.2 Implementasi re-processing otomatis saat preset berubah dengan preview region aktif
  - [x] 6.3 Pastikan preview processing selesai dalam < 5 detik untuk gambar hingga 4MP pada hardware minimum

- [x] 7. File Format and Validation
  - [x] 7.1 Implementasi file format validation: terima JPEG, PNG, WEBP, BMP, TIFF; tolak format lain dengan pesan error jelas
  - [x] 7.2 Implementasi corrupted file detection: tangkap exception saat membaca file, mark job sebagai FAILED dengan pesan deskriptif
  - [x] 7.3 Implementasi export conflict handling: OVERWRITE / SUFFIX / TIMESTAMP mode, tidak pernah silent overwrite kecuali OVERWRITE mode aktif

- [x] 8. Property-Based Tests
  - [x] 8.1 Tulis property test untuk P1 (Output Dimensions): generate random (H, W) dan scale factor, verifikasi output shape = (H*S, W*S)
  - [x] 8.2 Tulis property test untuk P2 (Alpha Channel Preservation): generate random RGBA images, verifikasi alpha channel di output PNG/WEBP
  - [x] 8.3 Tulis property test untuk P3 (Tile Merge Shape): generate random images dan tile sizes, verifikasi output shape setelah merge
  - [x] 8.4 Tulis property test untuk P4 (Backend Substitutability): mock dua backend, verifikasi output shape konsisten
  - [x] 8.5 Tulis property test untuk P5 (Job Status Transitions): generate random job sequences, verifikasi hanya transisi valid
  - [x] 8.6 Tulis property test untuk P6 (Export Naming Uniqueness): generate batch N jobs, verifikasi semua output path unik
  - [x] 8.7 Tulis property test untuk P7 (Model Reuse): generate batch N jobs same preset, verifikasi initialize() dipanggil 1x
  - [x] 8.8 Tulis property test untuk P8 (Deterministic Output): process same image twice, verifikasi output pixel-identical
  - [x] 8.9 Tulis property test untuk P9 (Analyzer Completeness): generate random images, verifikasi AnalysisResult tidak null
  - [x] 8.10 Tulis property test untuk P10 (EXIF Preservation): generate JPEG dengan random EXIF, verifikasi EXIF di output

- [x] 9. Unit and Integration Tests
  - [x] 9.1 Tulis unit tests untuk BackendRegistry: hardware detection, fallback chain, dynamic loading
  - [x] 9.2 Tulis unit tests untuk PresetRegistry: semua 9 preset tersedia, valid, dan memiliki operasi yang benar
  - [x] 9.3 Tulis unit tests untuk Logger: log rotation, field completeness pada error log, GPU fallback log
  - [x] 9.4 Tulis unit tests untuk Exporter: semua format output, alpha channel, EXIF, naming modes
  - [x] 9.5 Tulis unit tests untuk TileManager: split/merge round-trip, overlap enforcement
  - [x] 9.6 Tulis integration test: end-to-end single job (JPEG → ONNX CPU → output file)
  - [x] 9.7 Tulis integration test: batch dengan satu file corrupt, verifikasi 2 berhasil dan 1 failed tanpa menghentikan batch
  - [x] 9.8 Tulis integration test: GPU backend fallback ke CPU dengan mock
  - [x] 9.9 Tulis UI tests (pytest-qt): progress update timing, drag-and-drop, cancel job, UI responsiveness saat batch berjalan
  - [x] 9.10 Tulis smoke tests: app startup < 5 detik, semua preset dapat dimuat, logger menulis ke file, model tidak di-load saat startup
