# Design Document: Image Enchanter

## Overview

Image Enchanter adalah aplikasi desktop lokal berbasis AI untuk meningkatkan kualitas gambar. Aplikasi berjalan sepenuhnya offline di Windows 10/11, mendukung CPU dan GPU, dan dirancang untuk user non-teknis maupun profesional.

Arsitektur dirancang modular dengan empat lapisan utama yang terpisah secara tegas:

```
UI Layer (PySide6)
    ↓ signals/slots
Application Layer (Orchestrator, Queue Manager, Analyzer)
    ↓ interface calls
Inference Layer (Backend Interface → ONNX CPU / ONNX DirectML / PyTorch CUDA)
    ↓ numpy arrays
Image Pipeline (Tile Manager, Exporter, Logger)
```

Setiap lapisan hanya bergantung ke lapisan di bawahnya, tidak pernah sebaliknya.

---

## Architecture

### Layered Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                        UI Layer                             │
│  MainWindow │ PreviewPanel │ BatchPanel │ SettingsPanel     │
│  (PySide6 QMainWindow + QWidget components)                 │
└──────────────────────┬──────────────────────────────────────┘
                       │ Qt Signals / Slots (thread-safe)
┌──────────────────────▼──────────────────────────────────────┐
│                   Application Layer                         │
│  AppController │ QueueManager │ Analyzer │ PresetRegistry   │
│  (Python classes, runs on worker threads via QThreadPool)   │
└──────────────────────┬──────────────────────────────────────┘
                       │ BackendInterface (abstract)
┌──────────────────────▼──────────────────────────────────────┐
│                   Inference Layer                           │
│  OnnxCpuBackend │ OnnxDirectMLBackend │ PytorchCudaBackend  │
│  (each implements BackendInterface, loaded dynamically)     │
└──────────────────────┬──────────────────────────────────────┘
                       │ numpy.ndarray (float32, HWC)
┌──────────────────────▼──────────────────────────────────────┐
│                   Image Pipeline                            │
│  TileManager │ Exporter │ Logger │ FaceDetector             │
│  (Pillow, OpenCV, NumPy — pure CPU utilities)               │
└─────────────────────────────────────────────────────────────┘
```

### Threading Model

UI thread harus tidak pernah diblokir. Semua operasi berat berjalan di worker thread:

```
Main Thread (Qt Event Loop)
    │
    ├── QThreadPool
    │       ├── JobWorker (per Job dalam Queue)
    │       ├── PreviewWorker (preview region processing)
    │       └── AnalyzerWorker (auto mode analysis)
    │
    └── Qt Signals → UI updates (thread-safe via queued connection)
```

Komunikasi dari worker ke UI menggunakan Qt signals dengan `Qt.QueuedConnection` agar thread-safe.

### Backend Loading Strategy

Backend dimuat secara dinamis saat pertama kali dibutuhkan (lazy loading):

```
BackendRegistry
    ├── detect_available_backends() → list[BackendType]
    ├── load_backend(BackendType) → BackendInterface
    └── fallback_chain: [CUDA → DirectML → CPU]
```

---

## Components and Interfaces

### BackendInterface (Abstract Base Class)

```python
from abc import ABC, abstractmethod
import numpy as np

class BackendInterface(ABC):
    """
    Kontrak yang harus diimplementasikan oleh setiap inference backend.
    Pipeline hanya berinteraksi melalui interface ini.
    """

    @abstractmethod
    def initialize(self, model_path: str, config: dict) -> None:
        """Load model ke memory. Dipanggil sekali per model."""
        ...

    @abstractmethod
    def run(self, input_array: np.ndarray) -> np.ndarray:
        """
        Jalankan inference.
        Input: float32 numpy array, shape (H, W, C), range [0, 1]
        Output: float32 numpy array, shape (H*scale, W*scale, C), range [0, 1]
        """
        ...

    @abstractmethod
    def unload(self) -> None:
        """Bebaskan model dari memory (RAM/VRAM)."""
        ...

    @abstractmethod
    def is_available(self) -> bool:
        """Cek apakah backend ini bisa diinisialisasi di hardware saat ini."""
        ...

    @property
    @abstractmethod
    def backend_type(self) -> str:
        """Identifier backend: 'onnx_cpu' | 'onnx_directml' | 'pytorch_cuda'"""
        ...
```

### Pipeline

```python
class Pipeline:
    """
    Mengorkestrasi urutan operasi enhancement pada satu gambar.
    Berinteraksi dengan backend hanya melalui BackendInterface.
    """

    def __init__(self, preset: Preset, backend: BackendInterface):
        self.preset = preset
        self.backend = backend

    def process(self, image: np.ndarray, tile_config: TileConfig) -> np.ndarray:
        """
        Jalankan pipeline sesuai urutan operasi dalam preset:
        denoise → deblur → artifact_reduction → upscale → sharpen → edge_enhancement
        """
        ...
```

### QueueManager

```python
class QueueManager(QObject):
    """
    Mengelola antrian Job dan mengeksekusinya via QThreadPool.
    Memancarkan signals untuk update UI.
    """
    job_progress = Signal(str, int)       # job_id, percent
    job_completed = Signal(str)           # job_id
    job_failed = Signal(str, str)         # job_id, error_message
    batch_progress = Signal(int, int)     # completed, total

    def add_job(self, job: Job) -> None: ...
    def start_batch(self) -> None: ...
    def stop_after_current(self) -> None: ...
    def cancel_job(self, job_id: str) -> None: ...
    def retry_job(self, job_id: str) -> None: ...
    def persist_state(self) -> None: ...
    def restore_state(self) -> None: ...
```

### Analyzer

```python
class Analyzer:
    """
    Menganalisis gambar input untuk menentukan Enhancement_Mode dan Preset terbaik.
    Berjalan di worker thread, tidak memblokir UI.
    """

    def analyze(self, image: np.ndarray) -> AnalysisResult:
        """
        Evaluasi: noise level, blur level, JPEG artifact level,
        image type (photo/anime/text), presence of faces, thin text.
        Return: recommended Enhancement_Mode dan Preset.
        """
        ...
```

### TileManager

```python
class TileManager:
    """
    Memecah gambar besar menjadi tiles, memproses tiap tile,
    lalu menyatukan kembali dengan overlap blending.
    """

    def split(self, image: np.ndarray, tile_size: int, overlap: int = 16) -> list[Tile]: ...
    def merge(self, tiles: list[ProcessedTile], original_shape: tuple) -> np.ndarray: ...
    def estimate_memory(self, image_shape: tuple, scale: int, backend: str) -> MemoryEstimate: ...
```

### Logger

```python
class Logger:
    """
    Menulis semua event, warning, dan error ke file log dengan rotasi otomatis.
    Thread-safe menggunakan Python logging dengan RotatingFileHandler.
    """

    def log_job_event(self, job_id: str, event: str, **context) -> None: ...
    def log_backend_fallback(self, original: str, fallback: str, reason: str) -> None: ...
    def log_error(self, job_id: str, filename: str, error_type: str,
                  message: str, backend: str, preset: str) -> None: ...
```

### Exporter

```python
class Exporter:
    """
    Menyimpan hasil enhancement ke format output yang dipilih user.
    Menangani alpha channel, EXIF metadata, dan naming mode.
    """

    def export(self, image: np.ndarray, source_path: Path,
               config: ExportConfig) -> Path: ...
```

---

## Data Models

### Job

```python
@dataclass
class Job:
    job_id: str                    # UUID
    source_path: Path
    preset: Preset
    scale_factor: int              # 1, 2, 4, 8
    enhancement_mode: EnhancementMode
    status: JobStatus              # PENDING | RUNNING | COMPLETED | FAILED | CANCELLED
    error_message: str | None = None
    output_path: Path | None = None
    created_at: datetime = field(default_factory=datetime.now)
```

### JobStatus

```python
class JobStatus(Enum):
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"
```

### EnhancementMode

```python
class EnhancementMode(Enum):
    PHOTO = "photo"
    ANIME = "anime"
    TEXT_UI = "text_ui"
    OLD_PHOTO = "old_photo"
    COMPRESSED_RECOVERY = "compressed_recovery"
    TRANSPARENT_PNG = "transparent_png"
    AUTO = "auto"
```

### Preset

```python
@dataclass
class Preset:
    name: str                          # "Fast", "Balanced", "High Quality", dll
    operations: list[Operation]        # urutan operasi pipeline
    model_id: str                      # identifier model AI yang digunakan
    enhancement_mode: EnhancementMode
    description: str = ""

    # Built-in presets:
    # Fast, Balanced, High Quality, Text Safe, Anime Clean,
    # Photo Natural, Restore Compressed, Old Photo Gentle, Transparent Asset
```

### Operation

```python
@dataclass
class Operation:
    op_type: OperationType             # DENOISE | DEBLUR | ARTIFACT_REDUCTION |
                                       # UPSCALE | SHARPEN | EDGE_ENHANCEMENT |
                                       # TEXTURE_RECOVERY | COLOR_CLEANUP
    strength: float = 1.0              # 0.0 - 1.0
    params: dict = field(default_factory=dict)
```

### ExportConfig

```python
@dataclass
class ExportConfig:
    output_format: OutputFormat        # PNG | JPG | WEBP
    output_folder: Path
    naming_mode: NamingMode            # SUFFIX | TIMESTAMP | CUSTOM_PATTERN
    custom_pattern: str = "{name}_enhanced"
    overwrite_mode: OverwriteMode      # OVERWRITE | SUFFIX | TIMESTAMP
    jpg_quality: int = 90
    preserve_exif: bool = True
```

### AnalysisResult

```python
@dataclass
class AnalysisResult:
    recommended_mode: EnhancementMode
    recommended_preset: Preset
    noise_level: float                 # 0.0 - 1.0
    blur_level: float                  # 0.0 - 1.0
    artifact_level: float              # 0.0 - 1.0
    has_faces: bool
    has_thin_text: bool
    image_type: str                    # "photo" | "anime" | "text"
```

### MemoryEstimate

```python
@dataclass
class MemoryEstimate:
    estimated_ram_mb: float
    estimated_vram_mb: float
    estimated_output_size_mb: float
    exceeds_threshold: bool
    recommendation: str
```

### TileConfig

```python
@dataclass
class TileConfig:
    auto_tile: bool = True
    tile_size: int = 512               # pixels, manual override
    overlap: int = 16                  # pixels, minimum untuk blending
```

---

## Correctness Properties

*A property is a characteristic or behavior that should hold true across all valid executions of a system — essentially, a formal statement about what the system should do. Properties serve as the bridge between human-readable specifications and machine-verifiable correctness guarantees.*

### Property 1: Output Dimensions Match Scale Factor

*For any* input image with dimensions (H, W) and any Scale_Factor S ∈ {1, 2, 4, 8}, the output image produced by the Pipeline SHALL have dimensions (H×S, W×S).

**Validates: Requirements 5.2**

---

### Property 2: Alpha Channel Preservation

*For any* input image that contains an Alpha_Channel (RGBA or LA), after processing through the Transparent PNG/Logo pipeline and exporting to PNG or WEBP, the output image SHALL contain an Alpha_Channel with the same shape as the input alpha channel (scaled by Scale_Factor).

**Validates: Requirements 3.3, 12.2**

---

### Property 3: Tile Merge Produces Correct Output Shape

*For any* image split into tiles with any tile size and overlap ≥ 16 pixels, merging the processed tiles SHALL produce an output image with dimensions equal to (H×scale, W×scale) — identical to processing the full image without tiling.

**Validates: Requirements 10.2, 10.5**

---

### Property 4: Backend Interface Substitutability

*For any* valid input array and any two Backend implementations (B1, B2) that both conform to BackendInterface, the Pipeline SHALL produce output of the same shape when using B1 or B2 with the same model and preset.

**Validates: Requirements 16.1, 16.2, 16.3**

---

### Property 5: Job Status Transition Validity

*For any* Job, the status SHALL only transition through valid paths: PENDING → RUNNING → COMPLETED | FAILED | CANCELLED. A Job in COMPLETED or CANCELLED state SHALL NOT transition to RUNNING without an explicit retry action.

**Validates: Requirements 9.5, 9.6**

---

### Property 6: Export Naming Uniqueness

*For any* batch of N jobs exported with SUFFIX or TIMESTAMP naming mode, all N output file paths SHALL be distinct — no two jobs SHALL produce the same output path.

**Validates: Requirements 12.7**

---

### Property 7: Model Reuse Across Batch

*For any* batch of N jobs using the same Preset and Backend, the model SHALL be loaded exactly once and reused for all N jobs — the `initialize()` method on BackendInterface SHALL be called exactly once.

**Validates: Requirements 13.1**

---

### Property 8: Deterministic Output

*For any* input image processed twice with the same Preset, Backend, and Scale_Factor (with fixed random seed), the two output images SHALL be pixel-identical.

**Validates: Requirements 18.2**

---

### Property 9: Analyzer Output Coverage

*For any* input image passed to the Analyzer, the result SHALL always contain a valid EnhancementMode (not null) and a valid Preset (not null) — the Analyzer SHALL never return an incomplete AnalysisResult.

**Validates: Requirements 4.1, 4.2**

---

### Property 10: EXIF Preservation on JPG Export

*For any* input JPEG file with EXIF metadata, after processing and exporting as JPG, the output file SHALL contain EXIF metadata with the same fields as the original input.

**Validates: Requirements 12.3**

---

## Error Handling

### Backend Failure Fallback

```
GPU Backend fails to initialize
    → Log warning: original backend, reason
    → Notify user via non-blocking toast/status bar message
    → Automatically switch to ONNX CPU Backend
    → Continue processing

GPU Backend fails mid-Job
    → Log error: job_id, filename, backend, error_type, timestamp
    → Retry Job using CPU Backend
    → If CPU also fails → mark Job as FAILED, continue batch
```

### Job Failure Isolation

```
Single Job fails
    → Mark Job.status = FAILED
    → Log: filename, error_type, message, backend, preset, timestamp
    → Emit job_failed signal → UI shows error per-row
    → Continue processing remaining Jobs
    → Batch does NOT stop
```

### File Validation

```
Unsupported format dropped
    → Display clear error: "Format {ext} tidak didukung. Format yang diterima: JPEG, PNG, WEBP, BMP, TIFF"
    → Skip file, do not add to Queue

Corrupted/unreadable file
    → Mark Job as FAILED immediately
    → Log descriptive error
    → Continue batch
```

### Memory Safety

```
Before processing starts
    → TileManager.estimate_memory(image_shape, scale, backend)
    → If estimated > 80% available RAM/VRAM:
        → Show warning dialog with suggestion
        → Suggest: enable Auto Tile, reduce Scale_Factor
    → If Scale_Factor == 8:
        → Always show warning with estimated RAM, VRAM, output size
```

### Network Block

```
Any outbound network request detected
    → Block request
    → Log warning via Logger
    → No data leaves the machine
```

### Export Conflict

```
Output path already exists
    → Apply configured OverwriteMode:
        OVERWRITE: overwrite silently (only if explicitly selected)
        SUFFIX: append _1, _2, ... until unique
        TIMESTAMP: append timestamp suffix
    → Never silently overwrite unless OVERWRITE mode is active
```

### Log Rotation

```
Log file size > 10MB
    → Rotate: rename current log, start new log
    → Retain last 3 log files
    → Implemented via Python logging.handlers.RotatingFileHandler
```

---

## Testing Strategy

### Dual Testing Approach

Testing menggunakan dua pendekatan komplementer:

1. **Unit tests** — verifikasi contoh spesifik, edge case, dan kondisi error
2. **Property-based tests** — verifikasi properti universal di seluruh input space

Library yang digunakan:
- **pytest** — test runner utama
- **hypothesis** — property-based testing (Python)
- **pytest-qt** — testing PySide6 components
- **unittest.mock** — mocking backend dan external dependencies

### Property-Based Tests

Setiap property test dikonfigurasi minimum **100 iterasi** via Hypothesis `@settings(max_examples=100)`.

Setiap test diberi tag komentar dengan format:
`# Feature: image-enchanter, Property {N}: {property_text}`

| Property | Test Target | Strategy |
|----------|-------------|----------|
| P1: Output dimensions | `Pipeline.process()` | Generate random (H, W) dan scale factor, verifikasi output shape |
| P2: Alpha channel preservation | `Pipeline.process()` + `Exporter.export()` | Generate RGBA images, verifikasi alpha channel di output |
| P3: Tile merge shape | `TileManager.split()` + `TileManager.merge()` | Generate random images dan tile sizes, verifikasi output shape |
| P4: Backend substitutability | `Pipeline.process()` dengan mock backends | Generate random arrays, verifikasi output shape konsisten |
| P5: Job status transitions | `QueueManager` state machine | Generate random job sequences, verifikasi hanya transisi valid |
| P6: Export naming uniqueness | `Exporter.export()` | Generate batch N jobs, verifikasi semua path unik |
| P7: Model reuse | `BackendInterface.initialize()` call count | Generate batch N jobs same preset, verifikasi initialize dipanggil 1x |
| P8: Deterministic output | `Pipeline.process()` dua kali | Generate random images, verifikasi output pixel-identical |
| P9: Analyzer completeness | `Analyzer.analyze()` | Generate random images, verifikasi result tidak null |
| P10: EXIF preservation | `Exporter.export()` | Generate JPEG dengan random EXIF, verifikasi EXIF di output |

### Unit Tests

Unit tests fokus pada:

- **Backend initialization**: setiap backend berhasil init dan unload
- **Preset registry**: semua 9 built-in preset tersedia dan valid
- **File format validation**: format didukung diterima, format tidak didukung ditolak dengan pesan jelas
- **Memory estimation**: estimasi RAM/VRAM menghasilkan nilai positif dan warning threshold benar
- **Queue persistence**: state Queue tersimpan dan dapat di-restore
- **Logger rotation**: log dirotasi saat > 10MB, 3 file terakhir dipertahankan
- **Fallback chain**: GPU failure memicu fallback ke CPU dengan log yang benar

### Integration Tests

Integration tests (1-3 contoh per skenario):

- **End-to-end single job**: satu file JPEG diproses dengan preset "Fast" menggunakan ONNX CPU, output tersimpan dengan benar
- **Batch queue**: 3 file diproses secara batch, satu file sengaja corrupt, verifikasi 2 berhasil dan 1 failed tanpa menghentikan batch
- **Preview region**: region crop diproses dan hasilnya ditampilkan dalam < 5 detik (pada hardware minimum)
- **Backend fallback**: DirectML backend di-mock untuk gagal, verifikasi fallback ke CPU dan notifikasi user

### UI Tests (pytest-qt)

- **Progress update**: progress bar diupdate minimal setiap 2 detik selama processing
- **UI responsiveness**: main window tetap responsif (tidak freeze) saat batch berjalan
- **Drag-and-drop**: file yang di-drop ke batch panel masuk ke Queue
- **Cancel job**: job yang di-cancel tidak diproses lebih lanjut

### Smoke Tests

- App startup dalam < 5 detik pada hardware minimum
- Semua 9 built-in preset dapat dimuat tanpa error
- Logger berhasil menulis ke file log saat startup
- "View Log" button membuka file log di text editor default
