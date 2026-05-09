# Design Document: Image Enchanter — Critical Fixes

**Spec:** `image-enchanter-critical-fixes`
**Workflow:** Requirements-First
**Status:** Draft

---

## 1. Overview

Image Enchanter saat ini memiliki struktur yang lengkap secara arsitektur, namun output enhancement yang dihasilkan belum nyata. Akar masalahnya ada di tiga area utama:

1. **Model palsu** — `preset_registry.py` menggunakan `model_id` fiktif (`realesrgan_x4_plus`, `waifu2x_anime_x4`, dll.) yang file modelnya tidak ada di disk. Satu-satunya model yang tersedia adalah `edsr_x2.pb` dan `edsr_x4.pb`.
2. **Bug color space** — `pipeline.py` menggunakan `cv2.COLOR_BGR2*` padahal input dari PIL adalah RGB, menyebabkan pergeseran warna sistematis pada semua output.
3. **Tidak ada validasi output** — tidak ada mekanisme untuk mendeteksi bahwa enhancement yang terjadi adalah nyata (bukan sekadar konversi format).

Critical fixes ini mengatasi ketiga masalah tersebut sekaligus menambahkan komponen baru untuk verifikasi kualitas, face-aware enhancement, alpha channel handling, tile debug, sidecar JSON, dan CLI compare tool.

### Ringkasan Perubahan

| Kategori | Komponen | Jenis Perubahan |
|----------|----------|-----------------|
| Model | `app/model_resolver.py` | **Baru** — pemetaan model_id ke path disk |
| Kualitas | `app/quality_scorer.py` | **Baru** — scoring kualitas multi-metrik |
| Validasi | `pipeline/enhancement_validator.py` | **Baru** — deteksi fake enhancement |
| Wajah | `pipeline/face_enhancer.py` | **Baru** — face-aware enhancement |
| CLI | `tools/compare_images.py` | **Baru** — compare tool CLI |
| Backend | `inference/registry.py` | **Modifikasi** — tambah OPENCV_SR |
| Backend | `inference/opencv_sr.py` | **Perbaikan** — gunakan model_path parameter |
| Pipeline | `pipeline/pipeline.py` | **Perbaikan** — fix color space BGR→RGB |
| Pipeline | `pipeline/tile_manager.py` | **Perbaikan** — validasi dimensi + debug mode |
| Analyzer | `app/analyzer.py` | **Perbaikan** — metrik lebih akurat |
| Model | `app/models.py` | **Modifikasi** — tambah FACE_ENHANCE, QualityReport |
| Preset | `app/preset_registry.py` | **Modifikasi** — model_id valid + preset baru |
| Export | `pipeline/exporter.py` | **Modifikasi** — sidecar JSON |
| UI | `ui/main_window.py`, `ui/preview_panel.py` | **Modifikasi** — Enhancement_Report_Panel |

---

## 2. Architecture Changes

### State Saat Ini (Bermasalah)

```
PIL Image (RGB)
    │
    ▼
Pipeline._process_image()
    │
    ├── _apply_denoise()     ← BUG: fastNlMeansDenoisingColored tanpa RGB→BGR
    ├── _apply_color_cleanup() ← BUG: cv2.COLOR_BGR2LAB pada input RGB
    ├── _apply_edge_enhancement() ← BUG: cv2.COLOR_BGR2GRAY pada input RGB
    │
    ▼
backend.run()
    │
    └── OpenCVSRBackend.initialize() ← BUG: abaikan model_path, pakai hardcoded path
        └── readModel("edsr_x2.pb")  ← BUG: path relatif, tidak validasi exists
    │
    ▼
Exporter.export()
    └── (tidak ada sidecar JSON)
    └── (tidak ada validasi output)
```

### State Target (Setelah Fix)

```
PIL Image (RGB)
    │
    ▼
ModelResolver.resolve_model(model_id, scale, backend_type)
    └── Validasi MODEL_MAP + file exists di disk
    │
    ▼
BackendRegistry.get_or_initialize(OPENCV_SR, model_path, config)
    └── FALLBACK_CHAIN: [PYTORCH_CUDA, ONNX_DIRECTML, OPENCV_SR, ONNX_CPU]
    └── validate_model_format(model_path, backend_type)
    │
    ▼
Pipeline._process_image()
    │
    ├── split_alpha(image) → (rgb, alpha)  [jika RGBA]
    ├── _apply_denoise()     ← FIX: RGB→BGR→RGB wrapping
    ├── _apply_color_cleanup() ← FIX: COLOR_RGB2LAB + COLOR_LAB2RGB
    ├── _apply_edge_enhancement() ← FIX: COLOR_RGB2GRAY
    ├── _apply_face_enhance()  ← BARU: FaceEnhancer dengan feathered mask
    ├── backend.run()          ← FIX: OpenCVSRBackend pakai model_path
    └── merge_alpha(rgb, alpha) [jika RGBA]
    │
    ▼
EnhancementValidator.validate_enhancement(input, output, scale_factor)
    └── Cek dimensi, pixel diff, sharpness, noise, color delta
    │
    ▼
QualityScorer.score(before, after, scale_factor) → QualityReport
    └── Tenengrad sharpness, MAD noise, block artifact, color delta
    └── Verdict: FAILED_FAKE_ENHANCEMENT | WEAK | ACCEPTABLE | GOOD | EXCELLENT
    │
    ▼
Exporter.export()
    ├── Simpan gambar output
    └── Tulis {output}.report.json (sidecar JSON)
```

### Diagram Dependensi Komponen Baru

```
app/model_resolver.py
    ├── digunakan oleh: app/preset_registry.py (validasi model_id)
    ├── digunakan oleh: inference/registry.py (resolve sebelum initialize)
    └── digunakan oleh: pipeline/pipeline.py (via registry)

app/quality_scorer.py
    ├── digunakan oleh: pipeline/enhancement_validator.py
    ├── digunakan oleh: pipeline/exporter.py (sidecar JSON)
    └── digunakan oleh: tools/compare_images.py

pipeline/enhancement_validator.py
    ├── digunakan oleh: pipeline/pipeline.py (post-processing validation)
    └── digunakan oleh: app/queue_manager.py (job result validation)

pipeline/face_enhancer.py
    ├── digunakan oleh: pipeline/pipeline.py (FACE_ENHANCE operation)
    └── bergantung pada: pipeline/face_detector.py (existing)

tools/compare_images.py
    └── bergantung pada: app/quality_scorer.py
```

---

## 2. Architecture Changes (lanjutan)

### Fallback Chain Baru

```
PYTORCH_CUDA (GPU NVIDIA)
    │ gagal/tidak tersedia
    ▼
ONNX_DIRECTML (GPU Windows/AMD)
    │ gagal/tidak tersedia
    ▼
OPENCV_SR (CPU, model .pb) ← BARU di posisi ketiga
    │ gagal/tidak tersedia
    ▼
ONNX_CPU (CPU, model .onnx)
```

**Rationale:** OPENCV_SR ditempatkan sebelum ONNX_CPU karena:
- Model `.pb` (EDSR) sudah tersedia di disk
- Tidak memerlukan download model tambahan
- Kualitas EDSR lebih baik dari ONNX generic untuk upscaling

---

## 3. Components and Interfaces

### 3.1 ModelResolver (`app/model_resolver.py`) — BARU

Modul terpusat yang memetakan `model_id` ke path file model yang benar-benar tersedia di disk. Menggantikan pola model_id fiktif yang selama ini digunakan di preset_registry.

```python
class ModelNotFoundError(Exception): ...
class ModelFileNotFoundError(Exception): ...

# Pemetaan model_id → (path, config)
MODEL_MAP = {
    "opencv_edsr_x2": {
        "path": "models/edsr_x2.pb",
        "backend": "opencv_sr",
        "scale": 2,
        "algorithm": "edsr"
    },
    "opencv_edsr_x4": {
        "path": "models/edsr_x4.pb",
        "backend": "opencv_sr",
        "scale": 4,
        "algorithm": "edsr"
    },
}

def resolve_model(model_id: str, scale: int, backend_type: str) -> tuple[str, dict]:
    """
    Lookup MODEL_MAP, validasi file exists, return (model_path, config).
    
    Raises:
        ModelNotFoundError: jika model_id tidak ada di MODEL_MAP
        ModelFileNotFoundError: jika file model tidak ditemukan di disk
    """
    ...
```

**Keputusan desain:** MODEL_MAP menggunakan path relatif terhadap root project. Validasi `os.path.exists()` dilakukan sebelum return sehingga caller tidak perlu menangani FileNotFoundError dari backend.

---

### 3.2 OpenCVSRBackend (`inference/opencv_sr.py`) — PERBAIKAN

Perbaikan utama: gunakan `model_path` dari parameter (bukan hardcoded), validasi file exists sebelum load, dan verifikasi dimensi output setelah run.

```python
def initialize(self, model_path: str, config: dict) -> None:
    """
    Validasi path exists, load model dari model_path, set scale dari config.
    
    Raises:
        FileNotFoundError: jika model_path tidak ada di disk
    """
    ...

def run(self, input_array: np.ndarray) -> np.ndarray:
    """
    Jalankan SR. Validasi output dimensions == (H*scale, W*scale, C).
    
    Raises:
        DimensionMismatchError: jika output dimensions tidak sesuai scale
    """
    ...
```

**Perubahan dari implementasi lama:** `initialize()` sebelumnya mengabaikan `model_path` dan menggunakan path hardcoded `"edsr_x2.pb"`. Sekarang wajib menggunakan parameter yang diberikan.

---

### 3.3 BackendRegistry (`inference/registry.py`) — MODIFIKASI

Penambahan `BackendType.OPENCV_SR`, pembaruan `FALLBACK_CHAIN`, dan penambahan `Backend_Capability_Matrix`.

```python
class BackendType(Enum):
    OPENCV_SR = "opencv_sr"       # BARU — posisi ketiga dalam fallback
    ONNX_CPU = "onnx_cpu"
    ONNX_DIRECTML = "onnx_directml"
    PYTORCH_CUDA = "pytorch_cuda"

# Urutan prioritas: GPU NVIDIA → GPU Windows → CPU OpenCV → CPU ONNX
FALLBACK_CHAIN = [PYTORCH_CUDA, ONNX_DIRECTML, OPENCV_SR, ONNX_CPU]

def get_backend_capabilities() -> dict:
    """Return Backend_Capability_Matrix untuk semua backend."""
    ...

def validate_model_format(model_path: str, backend_type: BackendType) -> None:
    """
    Validasi format model kompatibel dengan backend.
    
    Raises:
        IncompatibleModelFormatError: jika format tidak didukung backend
    """
    ...
```

---

### 3.4 QualityScorer (`app/quality_scorer.py`) — BARU

Menghasilkan laporan skor kualitas multi-metrik sebelum dan sesudah enhancement. Tidak bergantung pada SSIM saja — menggunakan kombinasi Tenengrad, MAD, block boundary, dan color delta.

```python
@dataclass
class QualityReport:
    detail_score: float       # 0-10
    sharpness_score: float    # 0-10
    noise_score: float        # 0-10
    artifact_score: float     # 0-10
    naturalness_score: float  # 0-10
    color_score: float        # 0-10
    enhancement_score: float  # 0-10, agregasi final
    verdict: str              # FAILED_FAKE_ENHANCEMENT | WEAK | ACCEPTABLE | GOOD | EXCELLENT
    notes: list[str]

class QualityScorer:
    def score(self, before: np.ndarray, after: np.ndarray, scale_factor: int) -> QualityReport:
        """
        Hitung skor kualitas menggunakan:
        - Tenengrad sharpness (energi gradien Sobel, dinormalisasi per resolusi)
        - MAD noise estimator pada high-frequency residual Gaussian blur
        - Block boundary artifact detection (boundary diff vs non-boundary diff)
        - Color delta (pergeseran warna antara input dan output)
        - Dimension correctness check (output == input * scale_factor)
        
        Verdict assignment:
        - FAILED_FAKE_ENHANCEMENT: dimensi tidak sesuai atau tidak ada perubahan nyata
        - WEAK: enhancement_score < 0.2
        - ACCEPTABLE: enhancement_score 0.2–0.4
        - GOOD: enhancement_score 0.4–0.7
        - EXCELLENT: enhancement_score > 0.7
        """
        ...
```

---

### 3.5 EnhancementValidator (`pipeline/enhancement_validator.py`) — BARU

Validasi post-processing yang memastikan output benar-benar mengalami peningkatan kualitas, bukan sekadar konversi format.

```python
def validate_enhancement(
    input_image: np.ndarray,
    output_image: np.ndarray,
    scale_factor: int,
    operation_summary: str
) -> dict:
    """
    Return dict:
    {
        "dimension_pass": bool,
        "enhancement_pass": bool,
        "sharpness_ok": bool,
        "noise_ok": bool,
        "color_ok": bool,
        "status": "PASSED" | "FAILED",
        "reason": str
    }
    
    Kondisi FAILED:
    - scale_factor > 1 tetapi output dimensions == input dimensions
    - Tidak ada perubahan konten piksel yang terukur
    - Sharpness output lebih rendah dari input secara signifikan
    - Noise output meningkat ekstrem
    - Color shift ekstrem
    """
    ...
```

---

### 3.6 FaceEnhancer (`pipeline/face_enhancer.py`) — BARU

Enhancement area wajah yang natural menggunakan feathered mask untuk menghindari oversharpen.

```python
class FaceEnhancer:
    def enhance(self, image: np.ndarray) -> np.ndarray:
        """
        1. Deteksi face regions menggunakan FaceDetector
        2. Buat feathered mask untuk setiap region wajah
        3. Apply mild enhancement pada face region (sharpen ringan, local contrast)
        4. Blend ke output dengan alpha halus menggunakan feathered mask
        
        Returns:
            Gambar dengan face region yang di-enhance secara natural
        """
        ...

    def _create_feathered_mask(
        self, shape: tuple, face_rects: list
    ) -> np.ndarray:
        """
        Buat mask float32 dengan nilai 1.0 di tengah wajah dan
        taper ke 0.0 di tepi dengan radius feathering proporsional
        terhadap ukuran wajah (min 10% dari dimensi wajah).
        """
        ...
```

---

### 3.7 Pipeline (`pipeline/pipeline.py`) — PERBAIKAN COLOR SPACE

Semua operasi OpenCV harus konsisten menggunakan RGB sebagai format internal, karena input dari PIL adalah RGB.

**Perubahan yang diperlukan:**

| Fungsi | Bug Lama | Fix Baru |
|--------|----------|----------|
| `_apply_denoise` | Langsung pass RGB ke `fastNlMeansDenoisingColored` | RGB→BGR sebelum, BGR→RGB sesudah |
| `_apply_color_cleanup` | `COLOR_BGR2LAB` + `COLOR_LAB2BGR` | `COLOR_RGB2LAB` + `COLOR_LAB2RGB` |
| `_apply_edge_enhancement` | `COLOR_BGR2GRAY` | `COLOR_RGB2GRAY` |

**Fungsi baru yang ditambahkan:**

```python
def split_alpha(image: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Pisahkan channel RGB dan Alpha dari RGBA image."""
    ...

def merge_alpha(rgb: np.ndarray, alpha: np.ndarray) -> np.ndarray:
    """Gabungkan channel RGB dan Alpha menjadi RGBA image."""
    ...
```

**Handler baru untuk `OperationType.FACE_ENHANCE`** ditambahkan ke `_OP_HANDLERS` dispatch table.

---

### 3.8 TileManager (`pipeline/tile_manager.py`) — PERBAIKAN

Penambahan validasi dimensi output dan mode debug untuk inspeksi tile individual.

**Perubahan pada `merge()`:**
```python
# Setelah merge selesai, validasi dimensi
assert result.shape == (orig_h * scale, orig_w * scale, channels), \
    f"Tile merge dimension mismatch: expected {(orig_h*scale, orig_w*scale, channels)}, got {result.shape}"
```

**SAVE_TILE_DEBUG mode:**
```python
import os
if os.environ.get("SAVE_TILE_DEBUG") == "1":
    # Simpan setiap tile ke folder debug/tiles_{timestamp}/
    # Format: tile_r{row}_c{col}_before.png dan tile_r{row}_c{col}_after.png
    ...
```

---

### 3.9 Exporter (`pipeline/exporter.py`) — MODIFIKASI

Setelah export berhasil, tulis sidecar JSON dengan metadata lengkap enhancement.

**Perubahan pada `export()`:**
```python
def export(self, image, source_path, config, quality_report=None, enhancement_meta=None) -> Path:
    # ... existing export logic ...
    output_path = self._save(...)
    
    # Tulis sidecar JSON (non-blocking — gagal tidak menggagalkan export)
    try:
        self._write_sidecar_json(output_path, source_path, config, quality_report, enhancement_meta)
    except Exception as exc:
        logger.warning("Gagal menulis sidecar JSON: %s. Export gambar tetap berhasil.", exc)
    
    return output_path

def _write_sidecar_json(self, output_path, source_path, config, quality_report, meta) -> None:
    """
    Tulis {output_path}.report.json dengan field:
    - source, output, scale_factor, preset, backend, model
    - input_size (width x height), output_size (width x height)
    - quality_score (dari QualityReport)
    """
    ...
```

---

### 3.10 Analyzer (`app/analyzer.py`) — PERBAIKAN

Perbaikan metrik untuk menghasilkan analisis yang lebih akurat.

| Method | Implementasi Lama | Implementasi Baru |
|--------|-------------------|-------------------|
| `_compute_noise_level` | `std(Laplacian)` | MAD estimator pada high-frequency residual Gaussian blur |
| `_compute_blur_level` | `var(Laplacian)` saja | Tambah Tenengrad/Sobel energy, normalisasi per resolusi |
| `_compute_artifact_level` | Rata-rata diff pada interval 8px | Bandingkan block boundary diff vs non-boundary diff |
| `_classify_image_type` | Unique color ratio + edge density | Tambah saturation flatness, edge clean ratio, gradient smoothness |
| `_detect_thin_text` | Morphology-only pada binary image | Edge density + connected component ratio |

---

### 3.11 PresetRegistry (`app/preset_registry.py`) — MODIFIKASI

Semua `model_id` diperbarui ke entri yang valid di MODEL_MAP. Preset baru `"Portrait Natural"` ditambahkan.

| Preset | model_id Lama | model_id Baru | Operasi |
|--------|---------------|---------------|---------|
| Fast Upscale | `realesrgan_x2_fast` | `opencv_edsr_x2` | UPSCALE only |
| Photo Natural | `realesrgan_x4_photo` | `opencv_edsr_x4` | DENOISE light + UPSCALE + COLOR_CLEANUP |
| Photo Detail | `realesrgan_x4_plus` | `opencv_edsr_x4` | Full pipeline |
| Compressed Recovery | `realesrgan_x4_compressed` | `opencv_edsr_x4` | ARTIFACT_REDUCTION + UPSCALE |
| Portrait Natural | *(baru)* | `opencv_edsr_x4` | DENOISE + UPSCALE + FACE_ENHANCE + COLOR_CLEANUP + SHARPEN light |
| Text Safe | `esrgan_text_x4` | `opencv_edsr_x4` | ARTIFACT_REDUCTION + UPSCALE + SHARPEN strong |
| Anime Clean | `waifu2x_anime_x4` | `opencv_edsr_x4` | DENOISE light + UPSCALE + EDGE_ENHANCEMENT |
| Old Photo Gentle | `realesrgan_x4_old` | `opencv_edsr_x4` | DENOISE light + UPSCALE + TEXTURE_RECOVERY |
| Transparent Asset | `realesrgan_x4_alpha` | `opencv_edsr_x4` | UPSCALE + EDGE_ENHANCEMENT (dengan alpha handling) |

---

### 3.12 Models (`app/models.py`) — MODIFIKASI

Penambahan dua item:

```python
class OperationType(Enum):
    # ... existing values ...
    FACE_ENHANCE = "face_enhance"  # BARU

@dataclass
class QualityReport:
    detail_score: float
    sharpness_score: float
    noise_score: float
    artifact_score: float
    naturalness_score: float
    color_score: float
    enhancement_score: float
    verdict: str
    notes: list[str]
```

---

### 3.13 UI Enhancement Report Panel (`ui/`) — MODIFIKASI

**`EnhancementReportPanel`** — widget baru yang ditambahkan ke `ui/main_window.py` atau file terpisah `ui/enhancement_report_panel.py`.

Informasi yang ditampilkan:
- Input size / Output size / Scale factor
- Backend yang digunakan / Model yang digunakan / Preset yang digunakan
- Processing time
- Semua skor dari QualityReport (detail, sharpness, noise, artifact, naturalness, color, enhancement)
- Verdict dengan warna indikator (merah untuk FAILED, kuning untuk WEAK, hijau untuk GOOD/EXCELLENT)
- **Warning banner** jika verdict == `FAILED_FAKE_ENHANCEMENT`

**Preview Panel** — penambahan zoom dan compare mode:
- Zoom levels: 100% / 200% / 400% / fit-to-window
- Mode: split before-after / side-by-side
- Synchronized pan antara panel before dan after secara real-time

---

### 3.14 CLI Compare Tool (`tools/compare_images.py`) — BARU

```python
# Usage:
#   python tools/compare_images.py input.jpg output.jpg --scale 4
#   python tools/compare_images.py input.jpg output.jpg --scale 4 --report
#   python tools/compare_images.py input.jpg output.jpg --scale 4 --crops face,center,detail
#
# Output contoh:
#   Scale Pass:        YES
#   Sharpness Before:  2.34  |  After: 6.78
#   Noise Before:      0.45  |  After: 0.21
#   Enhancement Score: 0.62
#   Verdict:           GOOD
```

Menggunakan `QualityScorer` untuk semua perhitungan metrik. Opsi `--crops` mengekspor crop comparison ke folder output.

---

## 4. Data Models

### QualityReport (tambahan ke `app/models.py`)

```python
@dataclass
class QualityReport:
    detail_score: float       # 0-10: skor detail tekstur
    sharpness_score: float    # 0-10: Tenengrad energy, dinormalisasi per resolusi
    noise_score: float        # 0-10: MAD estimator pada high-frequency residual
    artifact_score: float     # 0-10: block boundary diff vs non-boundary diff
    naturalness_score: float  # 0-10: naturalness perceptual
    color_score: float        # 0-10: color delta antara input dan output
    enhancement_score: float  # 0-10: agregasi final (weighted combination)
    verdict: str              # FAILED_FAKE_ENHANCEMENT | WEAK | ACCEPTABLE | GOOD | EXCELLENT
    notes: list[str]          # catatan tambahan (misal: "Dimensi output tidak sesuai scale factor")
```

### Backend Capability Matrix

```python
BACKEND_CAPABILITIES = {
    "opencv_sr": {
        "supports_rgb": True,
        "supports_rgba": False,      # alpha harus di-split sebelum processing
        "supports_scale": [2, 4],
        "supports_gpu": False,
        "model_formats": [".pb"],
    },
    "onnx_cpu": {
        "supports_rgb": True,
        "supports_rgba": False,
        "supports_scale": [2, 4],
        "supports_gpu": False,
        "model_formats": [".onnx"],
    },
    "onnx_directml": {
        "supports_rgb": True,
        "supports_rgba": False,
        "supports_scale": [2, 4],
        "supports_gpu": True,
        "model_formats": [".onnx"],
    },
    "pytorch_cuda": {
        "supports_rgb": True,
        "supports_rgba": False,
        "supports_scale": [2, 4],
        "supports_gpu": True,
        "model_formats": [".pt", ".pth", ".torchscript"],
    },
}
```

### Sidecar JSON Schema

```json
{
    "source": "/path/to/input.jpg",
    "output": "/path/to/output_enhanced.png",
    "scale_factor": 4,
    "preset": "Photo Natural",
    "backend": "opencv_sr",
    "model": "opencv_edsr_x4",
    "input_size": {"width": 512, "height": 768},
    "output_size": {"width": 2048, "height": 3072},
    "quality_score": {
        "detail_score": 7.2,
        "sharpness_score": 6.8,
        "noise_score": 8.1,
        "artifact_score": 7.5,
        "naturalness_score": 6.9,
        "color_score": 9.0,
        "enhancement_score": 7.4,
        "verdict": "GOOD",
        "notes": []
    }
}
```

### MODEL_MAP Structure

```python
MODEL_MAP: dict[str, dict] = {
    "opencv_edsr_x2": {
        "path": "models/edsr_x2.pb",
        "backend": "opencv_sr",
        "scale": 2,
        "algorithm": "edsr"
    },
    "opencv_edsr_x4": {
        "path": "models/edsr_x4.pb",
        "backend": "opencv_sr",
        "scale": 4,
        "algorithm": "edsr"
    },
}
```

---

## 5. Correctness Properties

*A property is a characteristic or behavior that should hold true across all valid executions of a system — essentially, a formal statement about what the system should do. Properties serve as the bridge between human-readable specifications and machine-verifiable correctness guarantees.*

Berdasarkan prework analysis terhadap acceptance criteria, berikut adalah properties yang dapat diverifikasi secara otomatis menggunakan property-based testing (Hypothesis).

**Property Reflection:** Setelah review, beberapa properties yang redundan telah digabungkan:
- Property dimensi output (2.3 dan 11.1) digabung menjadi satu property yang lebih umum karena keduanya menguji invariant yang sama: `output.shape == (H*scale, W*scale, C)`
- Property fake enhancement (5.7 dan 6.8) digabung karena keduanya menguji kondisi yang sama: dimensi tidak naik saat scale_factor > 1

---

### Property 1: Model Resolution Selalu Mengembalikan Path Valid

*For any* valid `model_id` yang terdaftar di MODEL_MAP, `resolve_model()` SHALL mengembalikan path yang benar-benar ada di disk.

**Validates: Requirements 1.1, 1.4**

---

### Property 2: Model Resolution Gagal untuk ID Tidak Dikenal

*For any* string yang tidak terdaftar di MODEL_MAP, `resolve_model()` SHALL raise `ModelNotFoundError`.

**Validates: Requirements 1.3**

---

### Property 3: Dimensi Output Sesuai Scale Factor

*For any* input image dengan shape `(H, W, C)` dan scale factor `S`, `OpenCVSRBackend.run()` SHALL menghasilkan output dengan shape tepat `(H*S, W*S, C)`.

**Validates: Requirements 2.3, 11.1**

---

### Property 4: RGB Channel Order Dipertahankan

*For any* input RGB image yang diproses melalui pipeline, semua operasi SHALL mempertahankan urutan channel RGB — output SHALL memiliki urutan channel yang sama dengan input.

**Validates: Requirements 4.1, 4.3**

---

### Property 5: Alpha Channel Round-Trip

*For any* RGBA input image, `split_alpha()` diikuti `merge_alpha()` SHALL menghasilkan image dengan nilai alpha channel yang identik dengan input.

**Validates: Requirements 4.4, 10.1, 10.4**

---

### Property 6: Fake Enhancement Terdeteksi

*For any* input di mana dimensi output sama dengan dimensi input tetapi `scale_factor > 1`, `QualityScorer.score()` SHALL mengembalikan `verdict == "FAILED_FAKE_ENHANCEMENT"`.

**Validates: Requirements 5.7, 6.8, 14.1, 14.3**

---

### Property 7: Enhancement Validator Mendeteksi Dimensi Salah

*For any* `scale_factor > 1`, jika dimensi output sama dengan dimensi input, `validate_enhancement()` SHALL mengembalikan `status == "FAILED"`.

**Validates: Requirements 5.2, 5.7**

---

### Property 8: Sidecar JSON Selalu Dibuat pada Export Berhasil

*For any* export yang berhasil, file `.report.json` SHALL ada di `{output_path}.report.json` dengan semua required fields (`source`, `output`, `scale_factor`, `preset`, `backend`, `model`, `input_size`, `output_size`, `quality_score`).

**Validates: Requirements 12.1, 12.2**

---

## 6. Error Handling

### ModelNotFoundError

```
resolve_model("realesrgan_x4_plus", scale=4, backend_type="opencv_sr")
    → raise ModelNotFoundError(
        "Model 'realesrgan_x4_plus' tidak ditemukan. "
        "Model tersedia: opencv_edsr_x2, opencv_edsr_x4"
      )
```

**Penanganan di caller:** `PresetRegistry` harus memvalidasi semua `model_id` saat startup. `Pipeline` harus menangkap error ini dan meneruskannya sebagai `Job.error_message`.

---

### ModelFileNotFoundError

```
resolve_model("opencv_edsr_x4", scale=4, backend_type="opencv_sr")
    # File models/edsr_x4.pb tidak ada di disk
    → raise ModelFileNotFoundError(
        "File model tidak ditemukan: /absolute/path/to/models/edsr_x4.pb. "
        "Jalankan download_models.py untuk mengunduh model."
      )
```

**Penanganan di caller:** Tampilkan pesan error yang actionable di UI dengan instruksi cara mengunduh model.

---

### DimensionMismatchError

```
OpenCVSRBackend.run(input_array)
    # Backend menghasilkan (512, 512, 3) padahal expected (1024, 1024, 3)
    → raise DimensionMismatchError(
        "Output dimension mismatch: expected (1024, 1024, 3), got (512, 512, 3). "
        "Scale factor: 2"
      )
```

**Penanganan di caller:** `Pipeline` menangkap error ini, set `Job.status = FAILED`, log error detail.

---

### IncompatibleModelFormatError

```
validate_model_format("models/edsr_x4.pb", BackendType.ONNX_CPU)
    → raise IncompatibleModelFormatError(
        "Format '.pb' tidak didukung oleh backend 'onnx_cpu'. "
        "Format yang didukung: ['.onnx']. "
        "Gunakan backend 'opencv_sr' untuk model .pb."
      )
```

**Penanganan di caller:** `BackendRegistry.get_or_initialize()` menangkap error ini dan mencoba backend berikutnya dalam fallback chain jika format tidak kompatibel.

---

### Sidecar JSON Write Failure

```
Exporter._write_sidecar_json() gagal (permission denied, disk full, dll.)
    → logger.warning(
        "Gagal menulis sidecar JSON: %s. Export gambar tetap berhasil.", path
      )
    → Tidak raise exception
    → Export gambar utama tetap sukses dan return output_path
```

**Prinsip:** Sidecar JSON adalah metadata opsional. Kegagalan menulis metadata tidak boleh menggagalkan operasi utama (export gambar).

---

### Fake Enhancement Detected

```
EnhancementValidator.validate_enhancement(input, output, scale_factor=4)
    # output.shape == input.shape (tidak ada upscaling)
    → return {
        "dimension_pass": False,
        "enhancement_pass": False,
        "sharpness_ok": True,
        "noise_ok": True,
        "color_ok": True,
        "status": "FAILED",
        "reason": "Enhancement failed: output dimension did not increase according to scale factor"
      }

# Di queue_manager / pipeline:
    → Job.status = JobStatus.FAILED
    → Job.error_message = "Enhancement failed: output dimension did not increase according to scale factor"
    → logger.error("Fake enhancement detected untuk job %s", job.job_id)
    → UI menampilkan error per-row di BatchPanel dengan pesan yang jelas
```

---

### Prinsip Umum Error Handling

Mengikuti konvensi project (`error-handling.md`):
1. **Fail fast** — validasi di awal (model_path, format) sebelum operasi mahal
2. **Pesan yang actionable** — setiap error message menyebutkan apa yang salah dan cara memperbaikinya
3. **Graceful degradation** — kegagalan komponen non-kritis (sidecar JSON, debug tiles) tidak menghentikan operasi utama
4. **Logging konsisten** — semua error di-log dengan level yang tepat (ERROR untuk kegagalan job, WARNING untuk kegagalan non-kritis)

---

## 7. Testing Strategy

### Pendekatan Dual Testing

Strategi testing menggunakan dua pendekatan komplementer:
- **Unit tests** — verifikasi contoh spesifik, edge cases, dan kondisi error
- **Property-based tests** — verifikasi properties universal menggunakan Hypothesis (minimum 100 iterasi per property)

### Unit Tests (`tests/unit/`)

| File | Test Cases |
|------|-----------|
| `test_model_resolver.py` | valid model_id returns (path, config); invalid model_id raises ModelNotFoundError; file missing raises ModelFileNotFoundError; MODEL_MAP berisi minimal 2 entri |
| `test_opencv_sr_backend.py` | initialize menggunakan model_path dari parameter (bukan hardcoded); output dimensions correct untuk scale 2 dan 4; path tidak ada raises FileNotFoundError; DimensionMismatchError jika output salah |
| `test_pipeline_dimensions.py` | RGB channel order dipertahankan setelah denoise; RGB channel order dipertahankan setelah color_cleanup; RGB channel order dipertahankan setelah edge_enhancement; alpha split/merge round-trip; FACE_ENHANCE operation tidak crash |
| `test_tile_manager.py` | 512×512 scale 2 → 1024×1024; 512×512 scale 4 → 2048×2048; odd dimensions handled; SAVE_TILE_DEBUG mode menyimpan tiles ke folder debug |
| `test_quality_scorer.py` | output dimensi sama + scale_factor > 1 → FAILED_FAKE_ENHANCEMENT; output dimensi benar → dimension_pass True; over-sharpen penalty menurunkan naturalness_score; verdict thresholds sesuai spec |
| `test_exporter.py` | sidecar JSON dibuat setelah export berhasil; sidecar JSON berisi semua required fields; kegagalan tulis sidecar JSON tidak menggagalkan export; path sidecar JSON == output_path + ".report.json" |
| `test_analyzer.py` | MAD noise estimator lebih akurat dari std Laplacian untuk gambar noisy; Tenengrad blur detection; block boundary artifact detection vs non-boundary; thin text detection menggunakan edge density + connected component |
| `test_backend_registry.py` | BackendType.OPENCV_SR terdefinisi; FALLBACK_CHAIN berisi OPENCV_SR di posisi ketiga; validate_model_format raises IncompatibleModelFormatError untuk format salah; get_backend_capabilities() return dict lengkap |

### Property-Based Tests (`tests/property/`)

Library: **Hypothesis** (sudah ada di `requirements-dev.txt`)
Konfigurasi: minimum `@settings(max_examples=100)` per property test.

| Property | Tag | Validates |
|----------|-----|-----------|
| P1: resolve_model selalu return path yang exists untuk valid model_id | `Feature: image-enchanter-critical-fixes, Property 1` | Req 1.1, 1.4 |
| P2: resolve_model raise ModelNotFoundError untuk semua ID tidak dikenal | `Feature: image-enchanter-critical-fixes, Property 2` | Req 1.3 |
| P3: OpenCVSR output shape == (H*scale, W*scale, C) untuk semua (H, W) valid | `Feature: image-enchanter-critical-fixes, Property 3` | Req 2.3, 11.1 |
| P4: RGB channel order preserved setelah semua pipeline operations | `Feature: image-enchanter-critical-fixes, Property 4` | Req 4.1, 4.3 |
| P5: split_alpha + merge_alpha = identity untuk alpha channel | `Feature: image-enchanter-critical-fixes, Property 5` | Req 4.4, 10.1 |
| P6: scale_factor > 1 + same dimensions → FAILED_FAKE_ENHANCEMENT | `Feature: image-enchanter-critical-fixes, Property 6` | Req 5.7, 6.8 |
| P7: validate_enhancement dengan dimensi salah → status FAILED | `Feature: image-enchanter-critical-fixes, Property 7` | Req 5.2, 5.7 |
| P8: successful export → sidecar JSON exists dengan semua required fields | `Feature: image-enchanter-critical-fixes, Property 8` | Req 12.1, 12.2 |

### Integration Tests (`tests/integration/`)

| Test | Skenario |
|------|----------|
| `test_end_to_end_opencv_sr.py` | JPEG input → OpenCVSR backend → output PNG dengan sidecar JSON; verifikasi dimensi output benar |
| `test_batch_resilience.py` | Batch dengan satu file corrupt; verifikasi batch tidak berhenti, job lain tetap diproses |
| `test_backend_fallback.py` | Mock GPU failure → verifikasi fallback ke OPENCV_SR → verifikasi output tetap dihasilkan |
| `test_alpha_channel_e2e.py` | PNG transparan → pipeline → output PNG; verifikasi tidak ada halo putih/hitam |

### Acceptance Tests (End-to-End)

| # | Input | Expected Output | Cara Verifikasi |
|---|-------|-----------------|-----------------|
| 1 | 1536×2048 scale 2 | 3072×4096 | Unit test dimensi |
| 2 | 1536×2048 scale 4 | 6144×8192 | Unit test dimensi |
| 3 | Any valid enhancement | Scale Pass: YES | CLI `compare_images.py` |
| 4 | Any valid enhancement | Verdict ≥ ACCEPTABLE | QualityScorer output |

### Konfigurasi Property Tests

```python
from hypothesis import given, settings, strategies as st

@settings(max_examples=100)
@given(
    h=st.integers(min_value=32, max_value=256),
    w=st.integers(min_value=32, max_value=256),
)
def test_p3_output_dimensions(h, w):
    """
    Feature: image-enchanter-critical-fixes, Property 3:
    OpenCVSR output shape == (H*scale, W*scale, C) untuk semua (H, W) valid
    """
    ...
```

---

## 8. Dependencies

### `requirements.txt` (minimal wajib)

```
numpy
pillow
opencv-contrib-python
PySide6
psutil
onnxruntime
```

**Catatan:** `opencv-contrib-python` (bukan `opencv-python`) diperlukan untuk `cv2.dnn_superres` yang digunakan oleh `OpenCVSRBackend`.

### `requirements-gpu.txt` (opsional GPU)

```
onnxruntime-directml
torch
torchvision
lpips
pyiqa
```

### `requirements-dev.txt` (development & testing)

```
pytest
hypothesis
pytest-qt
pytest-cov
```

---

## 9. Folder Structure

```
image-enchanter/
├── app/
│   ├── analyzer.py              (modifikasi: MAD noise, Tenengrad blur, improved classifier)
│   ├── models.py                (modifikasi: FACE_ENHANCE, QualityReport)
│   ├── model_resolver.py        (BARU: MODEL_MAP, resolve_model, ModelNotFoundError)
│   ├── preset_registry.py       (modifikasi: model_id valid, preset Portrait Natural)
│   ├── quality_scorer.py        (BARU: QualityScorer, QualityReport scoring)
│   ├── preview_worker.py
│   ├── queue_manager.py
│   └── __init__.py
├── inference/
│   ├── base.py
│   ├── registry.py              (modifikasi: OPENCV_SR enum, FALLBACK_CHAIN, capabilities)
│   ├── opencv_sr.py             (perbaikan: model_path param, dimension validation)
│   ├── onnx_cpu.py
│   ├── onnx_directml.py
│   ├── pytorch_cuda.py
│   └── __init__.py
├── pipeline/
│   ├── pipeline.py              (perbaikan: RGB/BGR fix, alpha handling, face_enhance op)
│   ├── tile_manager.py          (perbaikan: dimension assertion, SAVE_TILE_DEBUG)
│   ├── exporter.py              (modifikasi: sidecar JSON)
│   ├── face_detector.py         (existing)
│   ├── face_enhancer.py         (BARU: FaceEnhancer, feathered mask)
│   ├── enhancement_validator.py (BARU: validate_enhancement)
│   └── __init__.py
├── tools/
│   └── compare_images.py        (BARU: CLI compare tool)
├── tests/
│   ├── unit/
│   │   ├── test_model_resolver.py
│   │   ├── test_opencv_sr_backend.py
│   │   ├── test_pipeline_dimensions.py
│   │   ├── test_tile_manager.py
│   │   ├── test_quality_scorer.py
│   │   ├── test_exporter.py
│   │   ├── test_analyzer.py
│   │   ├── test_backend_registry.py
│   │   └── ... (existing tests)
│   ├── integration/
│   │   ├── test_end_to_end_opencv_sr.py
│   │   ├── test_batch_resilience.py
│   │   ├── test_backend_fallback.py
│   │   ├── test_alpha_channel_e2e.py
│   │   └── test_integration.py  (existing)
│   ├── property/
│   │   ├── test_critical_fixes_properties.py  (BARU: P1-P8)
│   │   ├── test_properties.py   (existing)
│   │   └── test_cpu_deadlock_bugfix.py (existing)
│   └── ui/
│       ├── test_enhancement_report_panel.py  (BARU)
│       └── test_ui.py           (existing)
├── models/
│   ├── edsr_x2.pb               (existing)
│   └── edsr_x4.pb               (existing)
├── ui/
│   ├── main_window.py           (modifikasi: tambah EnhancementReportPanel)
│   ├── preview_panel.py         (modifikasi: zoom levels, split/side-by-side, sync pan)
│   ├── batch_panel.py
│   ├── notification_bar.py
│   ├── settings_panel.py
│   └── __init__.py
├── utils/
│   ├── file_validator.py
│   ├── logger.py
│   └── __init__.py
├── main.py
├── requirements.txt
├── requirements-gpu.txt
└── requirements-dev.txt
```

---
