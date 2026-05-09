# Fake Enhancement Integration Fix - Bugfix Design

## Overview

Image Enchanter saat ini menghasilkan **fake enhancement** — output dimensi tidak berubah meskipun scale factor diterapkan, dan metadata sidecar JSON semua null. Bug ini terjadi karena integrasi end-to-end antara `JobWorker`, `Pipeline`, `QualityScorer`, dan `Exporter` tidak lengkap. Meskipun komponen individual sudah diimplementasi dalam spec `image-enchanter-critical-fixes`, mereka tidak terhubung dengan benar dalam job execution flow.

Strategi fix: tambahkan validasi dimensi hard setelah pipeline, panggil QualityScorer sebelum export, bangun enhancement metadata, dan kirim semua parameter ke exporter. Jika fake enhancement terdeteksi (dimensi tidak berubah padahal scale > 1), job harus FAILED.

## Glossary

- **Bug_Condition (C)**: Kondisi yang memicu bug — output dimensi sama dengan input padahal scale_factor > 1
- **Property (P)**: Perilaku yang diharapkan — output dimensi harus sesuai scale_factor (width × scale, height × scale)
- **Preservation**: Perilaku existing yang harus tetap berfungsi — export gambar, backend fallback, batch processing, tile processing
- **JobWorker**: Class di `app/queue_manager.py` yang mengeksekusi satu job dalam worker thread
- **Pipeline**: Class di `pipeline/pipeline.py` yang menjalankan operasi enhancement (denoise, upscale, sharpen, dll)
- **QualityScorer**: Class di `app/quality_scorer.py` yang menghitung quality report dengan multi-metric scoring
- **Exporter**: Class di `pipeline/exporter.py` yang menyimpan hasil enhancement ke disk dengan sidecar JSON
- **enhancement_meta**: Dict dengan keys: scale_factor, preset, backend, model, input_size, output_size
- **quality_report**: Instance QualityReport dengan scores dan verdict dari QualityScorer

## Bug Details

### Bug Condition

Bug manifests ketika job selesai diproses dan menghasilkan output dengan dimensi yang sama dengan input padahal scale_factor > 1. `JobWorker._execute()` tidak memanggil QualityScorer, tidak membangun enhancement_meta, tidak memvalidasi dimensi output, dan tidak mengirim metadata ke exporter.

**Formal Specification:**
```
FUNCTION isBugCondition(job, input_image, output_image)
  INPUT: job of type Job, input_image of type np.ndarray, output_image of type np.ndarray
  OUTPUT: boolean
  
  RETURN job.scale_factor > 1
         AND output_image.shape[0] == input_image.shape[0]
         AND output_image.shape[1] == input_image.shape[1]
END FUNCTION
```

### Examples

- **Input 907×2048, scale 4x**: Expected output 3628×8192, actual output 907×2048 (fake enhancement)
- **Input 907×2048, scale 2x**: Expected output 1814×4096, actual output 907×2048 (fake enhancement)
- **Input 500×500, scale 4x**: Expected output 2000×2000, actual output 500×500 (fake enhancement)
- **Input 1920×1080, scale 1x**: Expected output 1920×1080, actual output 1920×1080 (valid — scale 1x tidak perlu upscale)

## Expected Behavior

### Preservation Requirements

**Unchanged Behaviors:**
- Export gambar ke disk harus tetap berhasil untuk output yang valid
- Backend fallback GPU → CPU harus tetap berfungsi saat GPU gagal
- Batch processing harus tetap melanjutkan job lain saat satu job gagal
- Tile processing untuk gambar besar harus tetap berfungsi dengan benar
- Alpha channel handling untuk RGBA images harus tetap berfungsi
- Resource warning untuk scale 8x atau memory threshold harus tetap muncul
- Job status signals (job_progress, job_completed, job_failed) harus tetap emit dengan benar

**Scope:**
Semua job dengan output valid (dimensi sesuai scale_factor) harus tetap berhasil tanpa perubahan behavior. Hanya job dengan fake enhancement (dimensi tidak berubah padahal scale > 1) yang harus FAILED.

## Hypothesized Root Cause

Berdasarkan code review `app/queue_manager.py`, root cause adalah:

1. **QualityScorer Tidak Dipanggil**: `JobWorker._execute()` tidak memanggil `QualityScorer().score()` setelah pipeline selesai, sehingga tidak ada quality_report yang dihasilkan.

2. **Metadata Tidak Dibangun**: `JobWorker._execute()` tidak membuat dict `enhancement_meta` dengan informasi scale_factor, preset, backend, model, input_size, output_size.

3. **Parameter Tidak Dikirim ke Exporter**: `exporter.export()` dipanggil tanpa parameter `quality_report` dan `enhancement_meta`, sehingga sidecar JSON tidak mendapat data.

4. **Validasi Dimensi Tidak Ada**: Tidak ada validasi yang memeriksa apakah `result_np.shape` sesuai dengan `image_np.shape * scale_factor` setelah pipeline.

5. **Backend Mungkin Tidak Upscale**: Pipeline mungkin tidak benar-benar menjalankan upscale operation, atau backend tidak menerima scale factor yang benar.

## Correctness Properties

Property 1: Bug Condition - Output Dimensi Harus Sesuai Scale Factor

_For any_ job dengan scale_factor > 1, setelah pipeline selesai memproses gambar, output dimensi SHALL sama dengan input dimensi dikali scale_factor (output_height == input_height × scale_factor AND output_width == input_width × scale_factor). Jika tidak, job SHALL FAILED dengan error message yang jelas.

**Validates: Requirements 2.1, 2.2, 2.3, 2.10, 2.11**

Property 2: Preservation - Export dan Batch Processing Tetap Berfungsi

_For any_ job dengan output valid (dimensi sesuai scale_factor), sistem SHALL tetap berhasil export gambar, emit signals dengan benar, dan melanjutkan batch processing tanpa perubahan behavior dari sebelumnya.

**Validates: Requirements 3.1, 3.2, 3.3, 3.4, 3.5, 3.6, 3.7, 3.8, 3.9, 3.10, 3.11, 3.12**

## Fix Implementation

### Changes Required

Asumsi root cause analysis benar, perubahan yang diperlukan:

**File**: `app/queue_manager.py`

**Function**: `JobWorker._execute()`

**Specific Changes**:

1. **Tambahkan Logging Scale Factor**: Setelah baca gambar, log scale_factor untuk tracing
   ```python
   logger.info("Processing job %s: scale_factor=%d, input_shape=%s", 
               job.job_id, job.scale_factor, image_np.shape)
   ```

2. **Validasi Dimensi Output Setelah Pipeline**: Setelah `pipeline.process()`, validasi dimensi output
   ```python
   result_np = pipeline.process(image_np, self.tile_config)
   
   # Hard validation: dimensi output harus sesuai scale_factor
   expected_h = image_np.shape[0] * job.scale_factor
   expected_w = image_np.shape[1] * job.scale_factor
   
   if result_np.shape[0] != expected_h or result_np.shape[1] != expected_w:
       raise RuntimeError(
           f"Fake enhancement detected: expected output {expected_h}×{expected_w}, "
           f"got {result_np.shape[0]}×{result_np.shape[1]}. "
           f"Backend may not be applying scale factor correctly."
       )
   ```

3. **Panggil QualityScorer Sebelum Export**: Setelah validasi dimensi, panggil QualityScorer
   ```python
   from app.quality_scorer import QualityScorer
   
   quality_report = QualityScorer().score(
       before=image_np,
       after=result_np,
       scale_factor=job.scale_factor,
   )
   
   # Jika QualityScorer mendeteksi fake enhancement, gagalkan job
   if quality_report.verdict == "FAILED_FAKE_ENHANCEMENT":
       raise RuntimeError(
           f"Quality check failed: {quality_report.verdict}. "
           f"Notes: {', '.join(quality_report.notes)}"
       )
   ```

4. **Bangun Enhancement Metadata**: Setelah QualityScorer, bangun dict enhancement_meta
   ```python
   enhancement_meta = {
       "scale_factor": job.scale_factor,
       "preset": job.preset.name,
       "backend": getattr(pipeline.backend, "backend_type", None),
       "model": job.preset.model_id if hasattr(job.preset, "model_id") else None,
       "input_size": {
           "width": int(image_np.shape[1]),
           "height": int(image_np.shape[0])
       },
       "output_size": {
           "width": int(result_np.shape[1]),
           "height": int(result_np.shape[0])
       },
   }
   ```

5. **Kirim Metadata ke Exporter**: Saat panggil `exporter.export()`, kirim quality_report dan enhancement_meta
   ```python
   output_path = exporter.export(
       result_np,
       job.source_path,
       self.export_config,
       quality_report=quality_report,
       enhancement_meta=enhancement_meta,
   )
   ```

6. **Update Progress Emit**: Emit progress 70% setelah QualityScorer, 80% sebelum export
   ```python
   self.queue_manager.job_progress.emit(job.job_id, 70)  # After quality check
   # ... export ...
   self.queue_manager.job_progress.emit(job.job_id, 80)  # After export
   ```

## Testing Strategy

### Validation Approach

Testing strategy mengikuti two-phase approach: pertama, surface counterexamples yang mendemonstrasikan bug pada unfixed code, kemudian verify fix bekerja dengan benar dan preserve existing behavior.

### Exploratory Bug Condition Checking

**Goal**: Surface counterexamples yang mendemonstrasikan bug SEBELUM implement fix. Confirm atau refute root cause analysis.

**Test Plan**: Buat test yang memproses gambar dengan scale factor > 1 dan assert bahwa output dimensi sesuai. Run test pada UNFIXED code untuk observe failures dan understand root cause.

**Test Cases**:
1. **Scale 4x Test**: Process gambar 907×2048 dengan scale 4x, assert output 3628×8192 (will fail on unfixed code)
2. **Scale 2x Test**: Process gambar 907×2048 dengan scale 2x, assert output 1814×4096 (will fail on unfixed code)
3. **Metadata Null Test**: Process gambar dan check sidecar JSON, assert metadata tidak null (will fail on unfixed code)
4. **QualityScorer Called Test**: Mock QualityScorer dan verify dipanggil dengan parameters yang benar (will fail on unfixed code)

**Expected Counterexamples**:
- Output dimensi sama dengan input padahal scale > 1
- Sidecar JSON semua field null
- QualityScorer tidak dipanggil
- Possible causes: metadata tidak dibangun, QualityScorer tidak dipanggil, validasi dimensi tidak ada

### Fix Checking

**Goal**: Verify bahwa untuk semua inputs dengan scale_factor > 1, fixed function menghasilkan output dengan dimensi yang benar.

**Pseudocode:**
```
FOR ALL job WHERE job.scale_factor > 1 DO
  input_image := read_image(job.source_path)
  output_image := process_job_fixed(job, input_image)
  
  expected_h := input_image.height * job.scale_factor
  expected_w := input_image.width * job.scale_factor
  
  ASSERT output_image.height == expected_h
  ASSERT output_image.width == expected_w
  ASSERT sidecar_json.scale_factor == job.scale_factor
  ASSERT sidecar_json.quality_score IS NOT NULL
END FOR
```

### Preservation Checking

**Goal**: Verify bahwa untuk semua jobs dengan output valid, fixed function menghasilkan behavior yang sama dengan original function.

**Pseudocode:**
```
FOR ALL job WHERE output_is_valid(job) DO
  ASSERT export_succeeds(job)
  ASSERT signals_emitted_correctly(job)
  ASSERT batch_continues_on_failure(job)
  ASSERT backend_fallback_works(job)
END FOR
```

**Testing Approach**: Property-based testing recommended untuk preservation checking karena:
- Generates many test cases automatically across input domain
- Catches edge cases yang manual unit tests mungkin miss
- Provides strong guarantees bahwa behavior unchanged untuk all valid outputs

**Test Plan**: Observe behavior pada UNFIXED code untuk valid outputs, kemudian write property-based tests capturing behavior tersebut.

**Test Cases**:
1. **Export Success Preservation**: Verify export gambar tetap berhasil untuk output valid
2. **Signal Emission Preservation**: Verify job_progress, job_completed, job_failed signals tetap emit dengan benar
3. **Batch Processing Preservation**: Verify batch tetap lanjut saat satu job gagal
4. **Backend Fallback Preservation**: Verify GPU → CPU fallback tetap berfungsi
5. **Tile Processing Preservation**: Verify tile split/merge tetap berfungsi untuk gambar besar
6. **Alpha Channel Preservation**: Verify RGBA handling tetap berfungsi

### Unit Tests

- Test validasi dimensi dengan berbagai scale factors (1x, 2x, 4x, 8x)
- Test QualityScorer dipanggil dengan parameters yang benar
- Test enhancement_meta dibangun dengan semua fields yang benar
- Test exporter menerima quality_report dan enhancement_meta
- Test job FAILED saat fake enhancement terdeteksi
- Test sidecar JSON terisi dengan benar (tidak ada null)

### Property-Based Tests

- Generate random images dengan berbagai dimensi dan scale factors, verify output dimensi selalu benar
- Generate random job configurations, verify metadata selalu lengkap di sidecar JSON
- Generate random backend types, verify backend info terisi dengan benar
- Test preservation: generate random valid outputs, verify export dan signals tetap berfungsi

### Integration Tests

- Test end-to-end flow: add job → start batch → verify output dimensi dan sidecar JSON
- Test fake enhancement detection: force fake output → verify job FAILED dengan error message yang jelas
- Test QualityScorer integration: verify quality_score terisi di sidecar JSON
- Test backend fallback dengan fake enhancement: verify fallback tetap berfungsi dan metadata tetap lengkap
