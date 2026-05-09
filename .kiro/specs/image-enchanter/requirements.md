# Requirements Document

## Introduction

Image Enchanter adalah aplikasi desktop lokal berbasis AI untuk meningkatkan kualitas gambar — upscale resolusi, denoise, deblur, dan artifact recovery — tanpa bergantung ke cloud. Aplikasi berjalan sepenuhnya offline di Windows 10/11, mendukung CPU dan GPU, dan dirancang untuk user non-teknis maupun profesional yang membutuhkan hasil konsisten untuk berbagai tipe gambar: foto, anime, screenshot/UI, gambar JPEG pecah, logo transparan, dan aset social media.

Stack utama: Python 3.11+, PySide6, ONNX Runtime (CPU/DirectML), PyTorch CUDA, Pillow, OpenCV, NumPy.

---

## Glossary

- **App**: Aplikasi desktop Image Enchanter secara keseluruhan
- **Analyzer**: Modul yang menganalisis gambar input untuk menentukan pipeline enhancement terbaik secara otomatis
- **Pipeline**: Rangkaian proses enhancement yang diterapkan pada satu gambar (denoise → upscale → sharpen, dll.)
- **Preset**: Konfigurasi pipeline yang sudah dikurasi dan diberi nama (Fast, Balanced, High Quality, dll.)
- **Backend**: Modul inference engine yang menjalankan model AI (ONNX CPU, ONNX DirectML, PyTorch CUDA)
- **Job**: Satu unit pekerjaan enhancement untuk satu file gambar dalam antrian batch
- **Queue**: Sistem antrian yang mengelola daftar Job yang akan diproses
- **Preview_Region**: Area crop yang dipilih user untuk preview cepat sebelum full render
- **Tile**: Potongan kecil gambar yang diproses secara terpisah untuk menghemat RAM/VRAM
- **Enhancement_Mode**: Kategori tipe gambar yang menentukan strategi pipeline (Photo, Anime, Text/UI, Old Photo, Compressed Recovery, Transparent PNG)
- **Scale_Factor**: Faktor perbesaran resolusi output (1x, 2x, 4x, 8x)
- **Logger**: Modul pencatatan semua aktivitas, error, dan warning ke file log
- **Exporter**: Modul yang menyimpan hasil enhancement ke format output yang dipilih user
- **Face_Detector**: Modul deteksi wajah untuk prioritas enhancement area wajah
- **Alpha_Channel**: Kanal transparansi pada file PNG/WEBP

---

## Requirements

### Requirement 1: Local-Only Processing

**User Story:** As a user, I want all image processing to happen entirely on my local machine, so that my private images are never uploaded to any server.

#### Acceptance Criteria

1. THE App SHALL process all images without sending any data to external servers or network endpoints.
2. THE App SHALL function fully without an active internet connection after initial installation.
3. IF a network request is attempted by any internal module, THEN THE App SHALL block the request and log a warning via the Logger.

---

### Requirement 2: Hardware Backend Selection

**User Story:** As a user, I want the app to automatically detect and use my GPU if available, with a reliable CPU fallback, so that I get the best performance my hardware can provide.

#### Acceptance Criteria

1. WHEN the App starts, THE Backend SHALL detect available hardware (CPU, NVIDIA CUDA GPU, DirectML-compatible GPU).
2. THE App SHALL support at least three Backend modes: ONNX CPU, ONNX DirectML (Windows GPU), and PyTorch CUDA (NVIDIA).
3. WHERE a user selects a specific Backend manually, THE App SHALL use that Backend for all subsequent Jobs.
4. IF the selected GPU Backend fails to initialize or encounters a runtime error, THEN THE App SHALL automatically fall back to ONNX CPU Backend and notify the user via a non-blocking warning message.
5. IF a GPU Backend fails mid-Job, THEN THE App SHALL retry the Job using the CPU Backend and log the failure via the Logger.

---

### Requirement 3: Image Enhancement Modes

**User Story:** As a user, I want to choose an enhancement mode that matches my image type, so that the result is optimized for photos, anime, screenshots, or other specific content.

#### Acceptance Criteria

1. THE App SHALL provide the following Enhancement_Modes: Photo, Anime/Illustration, Text/UI/Screenshot, Old Photo Restore, Compressed Image Recovery, and Transparent PNG/Logo.
2. WHEN a user selects Text/UI/Screenshot mode, THE Pipeline SHALL preserve sharpness of text characters and prevent character bleeding or melting artifacts.
3. WHEN a user selects Transparent PNG/Logo mode, THE Pipeline SHALL preserve the Alpha_Channel and prevent white or black halo artifacts on object edges.
4. WHEN a user selects Compressed Image Recovery mode, THE Pipeline SHALL apply artifact cleanup before upscaling, followed by detail recovery.
5. WHEN a user selects Old Photo Restore mode, THE Pipeline SHALL apply gentle noise reduction and detail recovery without aggressive sharpening.
6. WHEN a user selects Anime/Illustration mode, THE Pipeline SHALL preserve clean lines and flat color regions without introducing photorealistic texture.

---

### Requirement 4: Smart Auto Mode (Analyzer)

**User Story:** As a user, I want the app to automatically choose the best enhancement pipeline for my image, so that I don't need to manually configure settings for each file.

#### Acceptance Criteria

1. WHEN a user selects Auto Mode, THE Analyzer SHALL analyze the input image and select the most appropriate Enhancement_Mode and Preset.
2. THE Analyzer SHALL evaluate the following image properties: noise level, blur level, JPEG compression artifact level, image type (photo/anime/text), presence of faces, and presence of thin text.
3. WHEN the Analyzer completes analysis, THE App SHALL display the selected Enhancement_Mode and Preset to the user before processing begins.
4. WHERE a user overrides the Analyzer's selection, THE App SHALL use the user's manual selection instead.

---

### Requirement 5: Upscaling and Scale Factor

**User Story:** As a user, I want to upscale my images by 2x or 4x (and optionally 1x or 8x), so that I can get higher resolution output suitable for printing or display.

#### Acceptance Criteria

1. THE App SHALL support Scale_Factor values of 1x, 2x, 4x, and 8x.
2. WHEN a user selects a Scale_Factor, THE Pipeline SHALL produce an output image with dimensions equal to the input dimensions multiplied by the Scale_Factor.
3. THE App SHALL support Scale_Factor 2x and 4x as the primary MVP targets with full Preset coverage.
4. WHEN Scale_Factor 8x is selected, THE App SHALL display a warning estimating RAM/VRAM usage and output file size before processing.

---

### Requirement 6: Enhancement Operations

**User Story:** As a user, I want to apply specific enhancement operations like denoise, sharpen, deblur, and artifact reduction, so that I can fix specific quality issues in my images.

#### Acceptance Criteria

1. THE App SHALL support the following enhancement operations: denoise (light/medium/strong), sharpen detail, deblur (light), JPEG artifact reduction, edge enhancement, texture recovery, and color cleanup.
2. WHEN a user selects a Preset, THE App SHALL apply the enhancement operations defined in that Preset's Pipeline configuration.
3. THE App SHALL provide the following built-in Presets: Fast, Balanced, High Quality, Text Safe, Anime Clean, Photo Natural, Restore Compressed, Old Photo Gentle, and Transparent Asset.
4. WHERE a user constructs a Hybrid Pipeline manually, THE App SHALL allow combining operations in the following order: denoise → deblur → artifact reduction → upscale → sharpen → edge enhancement.

---

### Requirement 7: Face Priority Enhancement

**User Story:** As a user, I want the app to detect faces in my photos and apply enhanced processing to face regions, so that portraits look natural and detailed without over-processing.

#### Acceptance Criteria

1. WHEN Photo mode or Auto Mode is active and a face is detected by the Face_Detector, THE Pipeline SHALL apply additional detail enhancement to the detected face region.
2. THE Face_Detector SHALL detect human faces in the input image before the main Pipeline runs.
3. WHEN the Face_Detector detects one or more faces, THE App SHALL apply natural face enhancement without beautification filters or skin smoothing.
4. IF the Face_Detector fails or produces no detections, THEN THE Pipeline SHALL continue with the standard Photo mode Pipeline without interruption.

---

### Requirement 8: Preview Region Processing

**User Story:** As a user, I want to select a crop region and preview the enhancement result quickly before running the full render, so that I can compare presets and settings without waiting for the full image to process.

#### Acceptance Criteria

1. THE App SHALL allow a user to select a Preview_Region by drawing a crop rectangle on the input image.
2. WHEN a Preview_Region is selected, THE App SHALL process only that region using the current Preset and display the result in under 5 seconds for images up to 4MP on supported hardware.
3. THE App SHALL display a Before/After split view comparing the original and enhanced Preview_Region side by side.
4. WHEN a user changes the Preset while a Preview_Region is active, THE App SHALL re-process the Preview_Region with the new Preset.
5. THE App SHALL support zoom levels of 100%, 200%, and 400% in the preview panel.
6. THE App SHALL support pan navigation within the preview panel when the image exceeds the panel bounds.

---

### Requirement 9: Batch Processing

**User Story:** As a user, I want to process multiple images at once with a single preset configuration, so that I can efficiently enhance large collections of images without manual intervention.

#### Acceptance Criteria

1. THE App SHALL accept multiple image files via drag-and-drop onto the batch queue panel.
2. THE App SHALL accept a folder path as input and add all supported image files within that folder to the Queue.
3. WHEN a batch is started, THE Queue SHALL process Jobs sequentially or in parallel based on available hardware resources.
4. THE App SHALL display per-file progress and overall batch progress as percentage values updated at least every 2 seconds.
5. IF a single Job fails, THEN THE Queue SHALL mark that Job as failed, log the error via the Logger, and continue processing the remaining Jobs without stopping the batch.
6. THE App SHALL support the following Queue actions: retry failed Job, clear completed Jobs, stop after current Job, and cancel selected Job.
7. WHEN a batch is interrupted (app crash or user stop), THE App SHALL persist Queue state so the user can resume from the last incomplete Job on next launch.
8. THE App SHALL support applying a single Preset to all Jobs in a batch, or assigning individual Presets per Job.

---

### Requirement 10: Tile Processing for Large Files

**User Story:** As a user, I want the app to safely process large images on hardware with limited RAM or VRAM, so that the app doesn't crash or run out of memory on big files.

#### Acceptance Criteria

1. WHEN an image exceeds the available RAM or VRAM threshold for the selected Backend, THE App SHALL automatically split the image into Tiles and process each Tile sequentially.
2. THE App SHALL reassemble processed Tiles into a seamless output image without visible seam artifacts.
3. THE App SHALL allow the user to manually configure Tile size (in pixels) in the settings panel.
4. WHEN Auto Tile mode is active, THE App SHALL estimate required memory before processing and select an appropriate Tile size automatically.
5. IF Tile processing produces visible seam artifacts, THEN THE App SHALL apply a blending overlap between adjacent Tiles of at least 16 pixels.

---

### Requirement 11: Resource Estimation and Safety Warnings

**User Story:** As a user, I want the app to warn me before processing if the operation might exceed my hardware limits, so that I can adjust settings before running out of memory.

#### Acceptance Criteria

1. BEFORE processing begins, THE App SHALL estimate and display the expected RAM usage, VRAM usage (if GPU is selected), and output file size.
2. WHEN estimated resource usage exceeds 80% of available RAM or VRAM, THE App SHALL display a warning and suggest enabling Auto Tile mode or reducing Scale_Factor.
3. THE App SHALL display the estimated output file size in the export settings panel before the user confirms export.

---

### Requirement 12: Export and Output Settings

**User Story:** As a user, I want to export enhanced images in my preferred format with control over naming and output location, so that the output fits my workflow.

#### Acceptance Criteria

1. THE Exporter SHALL support output formats: PNG, JPG, and WEBP.
2. WHEN exporting a PNG or WEBP file that contains an Alpha_Channel, THE Exporter SHALL preserve the Alpha_Channel in the output file.
3. WHEN exporting a JPG file, THE Exporter SHALL preserve the original EXIF metadata from the input file.
4. THE App SHALL support the following output naming modes: original name with suffix, original name with timestamp, and custom name pattern.
5. THE App SHALL allow the user to set a custom output folder separate from the input folder.
6. THE App SHALL support saving export settings as a named output Preset for reuse across sessions.
7. IF the output file path already exists, THEN THE Exporter SHALL apply the configured overwrite/suffix/timestamp mode without silently overwriting files unless overwrite mode is explicitly selected.

---

### Requirement 13: Model Loading Optimization

**User Story:** As a user, I want the app to load AI models efficiently so that batch processing is fast and the app doesn't reload models unnecessarily between files.

#### Acceptance Criteria

1. WHEN processing multiple Jobs with the same Preset and Backend, THE App SHALL load the required AI model once and reuse it for all Jobs in the batch without reloading.
2. WHEN a user switches to a different Preset that requires a different model, THE App SHALL unload the previous model and load the new model before processing the next Job.
3. THE App SHALL display model loading status in the UI during the loading phase.
4. WHEN the App starts, THE App SHALL NOT pre-load all models; models SHALL be loaded on-demand when first needed.

---

### Requirement 14: Logging and Error Reporting

**User Story:** As a user and developer, I want all errors and processing events to be logged clearly, so that I can diagnose issues and understand what happened during a batch run.

#### Acceptance Criteria

1. THE Logger SHALL write all processing events, warnings, and errors to a persistent log file on disk.
2. WHEN an error occurs during a Job, THE Logger SHALL record the file name, error type, error message, Backend used, Preset used, and timestamp.
3. THE App SHALL display user-facing error messages in plain language without exposing raw stack traces in the main UI.
4. THE App SHALL provide a "View Log" button that opens the current log file in the system's default text editor.
5. THE Logger SHALL rotate log files when the log file size exceeds 10MB, retaining the last 3 log files.
6. WHEN a GPU fallback occurs, THE Logger SHALL record the original Backend, the fallback Backend, and the reason for fallback.

---

### Requirement 15: UI Responsiveness and Stability

**User Story:** As a user, I want the app UI to remain responsive during processing, so that I can monitor progress, cancel jobs, and interact with the app without it freezing.

#### Acceptance Criteria

1. WHILE a batch is processing, THE App SHALL keep the main UI thread responsive and not block user interaction.
2. WHILE a batch is processing, THE App SHALL update the progress bar and Job status at least every 2 seconds.
3. IF a single Job fails, THEN THE App SHALL continue processing remaining Jobs without freezing or crashing the UI.
4. THE App SHALL complete startup and display the main window within 5 seconds on hardware meeting minimum specifications (4-core CPU, 8GB RAM, SSD).
5. WHILE processing is active, THE App SHALL allow the user to add new Jobs to the Queue without interrupting current processing.

---

### Requirement 16: Modular Backend Architecture

**User Story:** As a developer, I want each inference backend to be implemented as a replaceable module, so that new backends can be added or existing ones swapped without modifying the UI or pipeline logic.

#### Acceptance Criteria

1. THE App SHALL implement each Backend (ONNX CPU, ONNX DirectML, PyTorch CUDA) as a separate module conforming to a common Backend interface.
2. THE Pipeline SHALL interact with Backends only through the defined Backend interface, with no direct dependency on backend-specific implementation details.
3. WHEN a new Backend module is added that conforms to the Backend interface, THE App SHALL be able to use it without changes to the Pipeline or UI code.
4. THE App SHALL load Backend modules dynamically at runtime based on available hardware and user selection.

---

### Requirement 17: Supported Input Formats

**User Story:** As a user, I want to open common image formats in the app, so that I don't need to convert files before enhancing them.

#### Acceptance Criteria

1. THE App SHALL accept the following input formats: JPEG, PNG, WEBP, BMP, and TIFF.
2. WHEN an unsupported file format is dropped into the Queue, THE App SHALL display a clear error message identifying the unsupported format and skip that file.
3. WHEN a corrupted or unreadable image file is added to the Queue, THE App SHALL mark that Job as failed with a descriptive error message and continue processing other Jobs.

---

### Requirement 18: Output Consistency Across Batch

**User Story:** As a user, I want all images processed in the same batch with the same preset to have consistent enhancement quality, so that my output collection looks uniform.

#### Acceptance Criteria

1. WHEN multiple Jobs are processed with the same Preset and Backend, THE App SHALL produce output with consistent enhancement characteristics across all Jobs.
2. THE App SHALL use deterministic model inference (fixed random seed where applicable) to ensure reproducible output for the same input and Preset combination.
