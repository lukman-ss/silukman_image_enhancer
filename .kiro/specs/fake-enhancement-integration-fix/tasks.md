# Fake Enhancement Integration Fix - Implementation Tasks

## Phase 1: Exploratory Bug Condition Checking

### Task 1.1: Write Exploratory Test for Dimension Validation
**Description**: Buat test yang memproses gambar dengan scale 4x dan assert output dimensi sesuai. Run pada unfixed code untuk surface counterexample.

**Acceptance Criteria**:
- Test file: `tests/integration/test_fake_enhancement_bugfix.py`
- Test function: `test_scale_4x_dimension_validation_unfixed()`
- Test memproses gambar 907×2048 dengan scale 4x
- Assert output dimensi 3628×8192
- Test HARUS FAIL pada unfixed code (mendemonstrasikan bug)

**Implementation Notes**:
- Gunakan fixture image atau generate synthetic image 907×2048
- Setup job dengan scale_factor=4
- Call `JobWorker._execute()` atau equivalent
- Assert `result_np.shape == (3628, 8192, 3)`
- Expected failure: AssertionError karena dimensi tidak berubah

---

### Task 1.2: Write Exploratory Test for Metadata Null
**Description**: Buat test yang memproses gambar dan check sidecar JSON, assert metadata tidak null. Run pada unfixed code untuk surface counterexample.

**Acceptance Criteria**:
- Test function: `test_metadata_not_null_unfixed()`
- Test memproses gambar dan generate sidecar JSON
- Assert `sidecar_json["scale_factor"]` tidak null
- Assert `sidecar_json["quality_score"]` tidak null
- Test HARUS FAIL pada unfixed code

**Implementation Notes**:
- Process job sampai selesai
- Read sidecar JSON dari output path
- Assert semua field metadata tidak null
- Expected failure: AssertionError karena semua field null

---

### Task 1.3: Write Exploratory Test for QualityScorer Called
**Description**: Buat test yang mock QualityScorer dan verify dipanggil dengan parameters yang benar. Run pada unfixed code untuk surface counterexample.

**Acceptance Criteria**:
- Test function: `test_quality_scorer_called_unfixed()`
- Mock `QualityScorer.score()`
- Process job
- Assert `QualityScorer.score()` dipanggil dengan `before`, `after`, `scale_factor`
- Test HARUS FAIL pada unfixed code

**Implementation Notes**:
- Use `unittest.mock.patch` atau `pytest-mock`
- Mock `app.quality_scorer.QualityScorer.score`
- Verify call count dan arguments
- Expected failure: AssertionError karena tidak dipanggil

---

## Phase 2: Fix Implementation

### Task 2.1: Add Dimension Validation After Pipeline
**Description**: Tambahkan validasi hard setelah `pipeline.process()` untuk memastikan output dimensi sesuai scale_factor.

**Acceptance Criteria**:
- File: `app/queue_manager.py`
- Function: `JobWorker._execute()`
- Setelah `result_np = pipeline.process(image_np, self.tile_config)`
- Calculate `expected_h = image_np.shape[0] * job.scale_factor`
- Calculate `expected_w = image_np.shape[1] * job.scale_factor`
- Raise `RuntimeError` jika dimensi tidak sesuai dengan message yang jelas

**Implementation Notes**:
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

---

### Task 2.2: Call QualityScorer Before Export
**Description**: Panggil `QualityScorer().score()` setelah validasi dimensi untuk generate quality report.

**Acceptance Criteria**:
- Import `QualityScorer` dari `app.quality_scorer`
- Call `QualityScorer().score(before=image_np, after=result_np, scale_factor=job.scale_factor)`
- Store result dalam variable `quality_report`
- Raise `RuntimeError` jika `quality_report.verdict == "FAILED_FAKE_ENHANCEMENT"`

**Implementation Notes**:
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

---

### Task 2.3: Build Enhancement Metadata
**Description**: Bangun dict `enhancement_meta` dengan semua informasi yang diperlukan untuk sidecar JSON.

**Acceptance Criteria**:
- Create dict dengan keys: `scale_factor`, `preset`, `backend`, `model`, `input_size`, `output_size`
- `input_size` dan `output_size` adalah dict dengan keys `width` dan `height`
- Semua values harus valid (tidak null)

**Implementation Notes**:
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

---

### Task 2.4: Pass Metadata to Exporter
**Description**: Update call ke `exporter.export()` untuk mengirim `quality_report` dan `enhancement_meta`.

**Acceptance Criteria**:
- Update `exporter.export()` call
- Pass parameter `quality_report=quality_report`
- Pass parameter `enhancement_meta=enhancement_meta`
- Verify exporter signature sudah support parameters ini (sudah ada dari spec sebelumnya)

**Implementation Notes**:
```python
output_path = exporter.export(
    result_np,
    job.source_path,
    self.export_config,
    quality_report=quality_report,
    enhancement_meta=enhancement_meta,
)
```

---

### Task 2.5: Add Logging for Scale Factor Tracing
**Description**: Tambahkan logging setelah baca gambar untuk trace scale_factor dan input dimensions.

**Acceptance Criteria**:
- Log level: INFO
- Log message mencakup: job_id, scale_factor, input_shape
- Log sebelum call `pipeline.process()`

**Implementation Notes**:
```python
logger.info(
    "Processing job %s: scale_factor=%d, input_shape=%s",
    job.job_id,
    job.scale_factor,
    image_np.shape,
)
```

---

### Task 2.6: Update Progress Emit Points
**Description**: Update emit points untuk job_progress agar lebih akurat dengan flow baru.

**Acceptance Criteria**:
- Emit 10% setelah baca gambar (existing)
- Emit 70% setelah QualityScorer
- Emit 80% setelah export (existing, update dari 80% ke setelah export)
- Emit 100% saat job completed (existing)

**Implementation Notes**:
```python
# After read image
self.queue_manager.job_progress.emit(job.job_id, 10)

# After pipeline
result_np = pipeline.process(image_np, self.tile_config)

# After validation and quality check
quality_report = QualityScorer().score(...)
self.queue_manager.job_progress.emit(job.job_id, 70)

# After export
output_path = exporter.export(...)
self.queue_manager.job_progress.emit(job.job_id, 80)
```

---

## Phase 3: Fix Verification Tests

### Task 3.1: Update Exploratory Tests to Pass on Fixed Code
**Description**: Run exploratory tests dari Phase 1 pada fixed code dan verify semuanya PASS.

**Acceptance Criteria**:
- `test_scale_4x_dimension_validation_unfixed()` PASS pada fixed code
- `test_metadata_not_null_unfixed()` PASS pada fixed code
- `test_quality_scorer_called_unfixed()` PASS pada fixed code
- Rename tests untuk remove `_unfixed` suffix

**Implementation Notes**:
- Run `pytest tests/integration/test_fake_enhancement_bugfix.py`
- Verify semua tests PASS
- Rename functions untuk reflect bahwa ini adalah fix verification tests

---

### Task 3.2: Write Unit Test for Dimension Validation Logic
**Description**: Buat unit test yang specifically test validasi dimensi logic dengan berbagai scale factors.

**Acceptance Criteria**:
- Test file: `tests/unit/test_dimension_validation.py`
- Test scale 1x (no validation error)
- Test scale 2x dengan correct dimensions (no error)
- Test scale 4x dengan correct dimensions (no error)
- Test scale 4x dengan incorrect dimensions (RuntimeError raised)

**Implementation Notes**:
- Mock pipeline untuk return output dengan dimensi yang controlled
- Test bahwa RuntimeError raised dengan message yang benar
- Test bahwa valid dimensions tidak raise error

---

### Task 3.3: Write Unit Test for QualityScorer Integration
**Description**: Buat unit test yang verify QualityScorer dipanggil dengan parameters yang benar dan verdict dihandle.

**Acceptance Criteria**:
- Test QualityScorer.score() dipanggil dengan before, after, scale_factor
- Test RuntimeError raised jika verdict == "FAILED_FAKE_ENHANCEMENT"
- Test job continues jika verdict != "FAILED_FAKE_ENHANCEMENT"

**Implementation Notes**:
- Mock QualityScorer.score() untuk return different verdicts
- Verify error handling logic
- Verify quality_report passed ke exporter

---

### Task 3.4: Write Unit Test for Enhancement Metadata Building
**Description**: Buat unit test yang verify enhancement_meta dibangun dengan semua fields yang benar.

**Acceptance Criteria**:
- Test semua keys ada: scale_factor, preset, backend, model, input_size, output_size
- Test input_size dan output_size adalah dict dengan width dan height
- Test values tidak null
- Test dimensions calculated correctly dari numpy array shape

**Implementation Notes**:
- Create mock job, pipeline, image arrays
- Call metadata building logic
- Assert semua fields terisi dengan benar

---

### Task 3.5: Write Integration Test for End-to-End Flow
**Description**: Buat integration test yang test full flow dari add job sampai verify output dan sidecar JSON.

**Acceptance Criteria**:
- Test file: `tests/integration/test_fake_enhancement_integration.py`
- Test function: `test_end_to_end_valid_enhancement()`
- Create job dengan scale 4x
- Process job
- Verify output file exists
- Verify output dimensions correct
- Verify sidecar JSON exists dan semua fields terisi

**Implementation Notes**:
- Use real image file atau synthetic image
- Setup QueueManager, Pipeline, Exporter
- Run full job execution
- Read output file dan sidecar JSON
- Assert semua expectations

---

### Task 3.6: Write Integration Test for Fake Enhancement Detection
**Description**: Buat integration test yang force fake enhancement dan verify job FAILED dengan error message yang jelas.

**Acceptance Criteria**:
- Test function: `test_fake_enhancement_detection()`
- Mock pipeline untuk return output dengan dimensi yang sama dengan input
- Process job
- Verify job status == FAILED
- Verify error_message contains "Fake enhancement detected"

**Implementation Notes**:
- Mock `pipeline.process()` untuk return input tanpa upscale
- Verify RuntimeError raised dan caught oleh JobWorker
- Verify job marked as FAILED dengan error message yang benar

---

## Phase 4: Preservation Tests

### Task 4.1: Write Property-Based Test for Valid Output Preservation
**Description**: Buat property-based test yang generate random valid outputs dan verify export tetap berhasil.

**Acceptance Criteria**:
- Test file: `tests/property/test_fake_enhancement_preservation.py`
- Use Hypothesis untuk generate random images dan scale factors
- For all valid outputs (dimensions correct), verify export succeeds
- Verify signals emitted correctly

**Implementation Notes**:
```python
from hypothesis import given, strategies as st
import numpy as np

@given(
    height=st.integers(min_value=100, max_value=1000),
    width=st.integers(min_value=100, max_value=1000),
    scale=st.sampled_from([1, 2, 4]),
)
def test_valid_output_export_succeeds(height, width, scale):
    # Generate input image
    input_image = np.random.rand(height, width, 3).astype(np.float32)
    
    # Mock pipeline to return correctly scaled output
    output_image = np.random.rand(height * scale, width * scale, 3).astype(np.float32)
    
    # Process job
    # Verify export succeeds
    # Verify signals emitted
```

---

### Task 4.2: Write Test for Backend Fallback Preservation
**Description**: Buat test yang verify backend fallback GPU → CPU tetap berfungsi dengan metadata lengkap.

**Acceptance Criteria**:
- Test function: `test_backend_fallback_with_metadata()`
- Mock GPU backend untuk raise exception
- Verify fallback ke CPU backend
- Verify job succeeds dengan CPU backend
- Verify metadata includes correct backend info
- Verify sidecar JSON terisi dengan benar

**Implementation Notes**:
- Setup job dengan GPU backend dan CPU fallback
- Mock GPU backend.run() untuk raise exception
- Verify JobWorker catches dan retry dengan CPU
- Verify enhancement_meta["backend"] == "onnx_cpu"

---

### Task 4.3: Write Test for Batch Processing Preservation
**Description**: Buat test yang verify batch processing tetap lanjut saat satu job gagal karena fake enhancement.

**Acceptance Criteria**:
- Test function: `test_batch_continues_on_fake_enhancement()`
- Create batch dengan 3 jobs: 1 valid, 1 fake enhancement, 1 valid
- Process batch
- Verify job 1 COMPLETED
- Verify job 2 FAILED (fake enhancement)
- Verify job 3 COMPLETED (batch tidak berhenti)

**Implementation Notes**:
- Setup QueueManager dengan 3 jobs
- Mock pipeline untuk job 2 return fake output
- Start batch
- Verify batch_progress signal emitted correctly
- Verify completed_count == 3 (all processed)

---

### Task 4.4: Write Test for Tile Processing Preservation
**Description**: Buat test yang verify tile processing untuk gambar besar tetap berfungsi dengan dimensi yang benar.

**Acceptance Criteria**:
- Test function: `test_tile_processing_with_dimension_validation()`
- Create large image (e.g., 4000×4000)
- Enable auto_tile
- Process dengan scale 2x
- Verify output dimensions 8000×8000
- Verify sidecar JSON terisi dengan benar

**Implementation Notes**:
- Use TileConfig dengan auto_tile=True
- Process large image
- Verify tile split/merge tidak break dimension validation
- Verify metadata reflects correct dimensions

---

### Task 4.5: Write Test for Alpha Channel Preservation
**Description**: Buat test yang verify RGBA image handling tetap berfungsi dengan metadata lengkap.

**Acceptance Criteria**:
- Test function: `test_rgba_handling_with_metadata()`
- Create RGBA image (4 channels)
- Process dengan scale 2x
- Verify output RGBA dengan dimensions correct
- Verify alpha channel preserved
- Verify sidecar JSON terisi dengan benar

**Implementation Notes**:
- Generate synthetic RGBA image
- Process job
- Verify output shape == (height*2, width*2, 4)
- Verify alpha channel tidak hilang
- Verify metadata correct

---

## Phase 5: Documentation and Cleanup

### Task 5.1: Update JobWorker Docstring
**Description**: Update docstring untuk `JobWorker._execute()` untuk document new behavior.

**Acceptance Criteria**:
- Docstring mentions dimension validation
- Docstring mentions QualityScorer integration
- Docstring mentions metadata building
- Docstring mentions fake enhancement detection

**Implementation Notes**:
```python
def _execute(self, job: Job, pipeline: "Pipeline") -> None:
    """Jalankan pipeline dan export untuk satu job.
    
    Flow:
    1. Read image dari source_path
    2. Check resources (memory estimation)
    3. Process image dengan pipeline
    4. Validate output dimensions (raise RuntimeError jika fake enhancement)
    5. Call QualityScorer untuk generate quality report
    6. Build enhancement metadata
    7. Export dengan quality_report dan enhancement_meta
    8. Mark job as COMPLETED
    
    Raises:
        RuntimeError: Jika output dimensions tidak sesuai scale_factor (fake enhancement)
        RuntimeError: Jika QualityScorer verdict == "FAILED_FAKE_ENHANCEMENT"
    """
```

---

### Task 5.2: Add Logging for Quality Report
**Description**: Tambahkan logging untuk quality report verdict dan enhancement_score.

**Acceptance Criteria**:
- Log level: INFO
- Log setelah QualityScorer dipanggil
- Log mencakup: job_id, verdict, enhancement_score

**Implementation Notes**:
```python
logger.info(
    "Quality check job %s: verdict=%s, enhancement_score=%.2f",
    job.job_id,
    quality_report.verdict,
    quality_report.enhancement_score,
)
```

---

### Task 5.3: Update Error Handling for Fake Enhancement
**Description**: Ensure error handling untuk fake enhancement detection clear dan informative.

**Acceptance Criteria**:
- RuntimeError message jelas dan actionable
- Error logged dengan context yang cukup
- Job marked as FAILED dengan error_message yang benar
- User notification via job_failed signal

**Implementation Notes**:
- Error message sudah ada di Task 2.1 dan 2.2
- Verify error caught oleh `JobWorker.run()` dan handled correctly
- Verify `_mark_failed()` dipanggil dengan error message yang benar

---

---

## Phase 6: Post-Implementation Critical Fixes

### Context
Setelah implementasi awal, testing menemukan 3 masalah kritis:
- **Report/File Mismatch**: Report JSON claim output 2880×6496 tapi file aktual 907×2048
- **QualityScorer Verdict Terlalu Longgar**: detail_score=0 dan sharpness_score=0 masih verdict "GOOD"
- **Backend Name Inconsistency**: Report memakai "edsr_opencv" tapi seharusnya "opencv_sr"

### Task 6.1: Validate Actual Saved File After Export
**Description**: Setelah exporter.export() selesai, buka ulang file output dari disk dan validasi dimensi aktual match dengan expected dimensions.

**Acceptance Criteria**:
- File: `app/queue_manager.py`
- Function: `JobWorker._execute()`
- Setelah `output_path = exporter.export(...)`, buka file dengan PIL
- Validasi `actual_image.size == (expected_w, expected_h)`
- Raise RuntimeError jika mismatch antara expected dan actual saved file dimensions

**Implementation Notes**:
```python
from PIL import Image

output_path = exporter.export(
    result_np,
    job.source_path,
    self.export_config,
    quality_report=quality_report,
    enhancement_meta=enhancement_meta,
)

# Validate actual saved file dimensions
with Image.open(output_path) as actual_image:
    actual_w, actual_h = actual_image.size
    expected_w = image_np.shape[1] * job.scale_factor
    expected_h = image_np.shape[0] * job.scale_factor
    
    if actual_w != expected_w or actual_h != expected_h:
        raise RuntimeError(
            f"Saved file dimension mismatch: expected {expected_w}×{expected_h}, "
            f"but saved file is {actual_w}×{actual_h}. "
            f"Export may have corrupted the output."
        )
```

---

### Task 6.2: Build Report From Actual Saved File
**Description**: Jangan tulis output_size hanya dari result_np.shape. Setelah file tersimpan, ambil ukuran dari file output aktual untuk report final.

**Acceptance Criteria**:
- File: `app/queue_manager.py`
- Function: `JobWorker._execute()`
- Setelah validasi file dari Task 6.1, rebuild `enhancement_meta["output_size"]` dari actual saved file
- Report final harus memakai actual saved size, bukan hanya dari numpy array shape

**Implementation Notes**:
```python
# After file validation in Task 6.1
with Image.open(output_path) as actual_image:
    actual_w, actual_h = actual_image.size
    
    # Rebuild output_size from actual saved file
    enhancement_meta["output_size"] = {
        "width": actual_w,
        "height": actual_h
    }

# If exporter already wrote sidecar JSON, update it with correct dimensions
# Or ensure exporter is called AFTER this correction
```

**Alternative Approach**: Move metadata building AFTER export dan file validation, sehingga enhancement_meta langsung dibangun dari actual saved file.

---

### Task 6.3: Fix QualityScorer Verdict Gating
**Description**: Tambahkan hard gating di QualityScorer: jika detail_score ≤ 1.0 AND sharpness_score ≤ 1.0, verdict harus "WEAK". Untuk scale_factor > 1, jika detail_score = 0 AND sharpness_score = 0, verdict tidak boleh "GOOD".

**Acceptance Criteria**:
- File: `app/quality_scorer.py`
- Function: `QualityScorer._apply_quality_gating()` atau equivalent
- Tambahkan gating logic sebelum verdict final
- Jika `detail_score <= 1.0 AND sharpness_score <= 1.0`, override verdict ke "WEAK"
- Jika `scale_factor > 1 AND detail_score == 0 AND sharpness_score == 0`, verdict tidak boleh "GOOD"
- Jangan biarkan naturalness_score dan color_score override verdict kalau tidak ada detail recovery

**Implementation Notes**:
```python
def _apply_quality_gating(self, scores: dict, scale_factor: int) -> str:
    """Apply hard gating rules untuk verdict."""
    detail_score = scores.get("detail_score", 0)
    sharpness_score = scores.get("sharpness_score", 0)
    
    # Hard gating: no detail recovery AND no sharpness improvement = WEAK
    if detail_score <= 1.0 and sharpness_score <= 1.0:
        return "WEAK"
    
    # For upscaling, zero detail AND zero sharpness = not acceptable
    if scale_factor > 1 and detail_score == 0 and sharpness_score == 0:
        return "WEAK"
    
    # Continue with existing verdict logic...
    # (naturalness and color cannot override if no enhancement detected)
```

---

### Task 6.4: Backend Name Standardization
**Description**: Standarkan backend name ke "opencv_sr" (bukan "edsr_opencv") untuk konsisten dengan registry.

**Acceptance Criteria**:
- File: `inference/opencv_sr.py`
- Class: `OpenCVSuperResBackend`
- Attribute: `backend_type` atau `name`
- Set value ke `"opencv_sr"` untuk konsisten dengan registry
- Verify semua references memakai nama yang konsisten

**Implementation Notes**:
```python
class OpenCVSuperResBackend(InferenceBackend):
    """OpenCV DNN Super Resolution backend."""
    
    backend_type = "opencv_sr"  # Standardized name
    
    # ... rest of implementation
```

**Verification**:
- Check `inference/registry.py` untuk ensure registry key match
- Check `app/queue_manager.py` untuk ensure metadata building memakai nama yang benar
- Check tests untuk update expected backend name

---

### Task 6.5: Add Actual File Validation Test
**Description**: Buat test yang verify report output_size match dengan actual saved file dimensions.

**Acceptance Criteria**:
- Test file: `tests/integration/test_fake_enhancement_bugfix.py`
- Test function: `test_report_matches_actual_saved_file()`
- Process job sampai selesai
- Read sidecar JSON
- Open actual saved file dengan PIL
- Assert `sidecar_json["output_size"]["width"] == actual_image.width`
- Assert `sidecar_json["output_size"]["height"] == actual_image.height`

**Implementation Notes**:
```python
def test_report_matches_actual_saved_file():
    """Verify report JSON output_size matches actual saved file dimensions."""
    # Setup job dengan scale 2x
    job = create_test_job(scale_factor=2)
    
    # Process job
    output_path = process_job(job)
    
    # Read sidecar JSON
    sidecar_path = output_path + ".report.json"
    with open(sidecar_path) as f:
        report = json.load(f)
    
    # Open actual saved file
    with Image.open(output_path) as img:
        actual_w, actual_h = img.size
    
    # Assert match
    assert report["output_size"]["width"] == actual_w
    assert report["output_size"]["height"] == actual_h
```

---

### Task 6.6: Add Scoring Gate Test
**Description**: Buat test yang verify detail_score=0 + sharpness_score=0 tidak bisa verdict "GOOD".

**Acceptance Criteria**:
- Test file: `tests/unit/test_quality_scorer_gating.py`
- Test function: `test_zero_scores_cannot_be_good()`
- Mock scores dengan detail_score=0, sharpness_score=0
- Call `_apply_quality_gating()`
- Assert verdict != "GOOD"
- Assert verdict == "WEAK"

**Implementation Notes**:
```python
def test_zero_scores_cannot_be_good():
    """Verify zero detail and sharpness scores result in WEAK verdict."""
    scorer = QualityScorer()
    
    scores = {
        "detail_score": 0.0,
        "sharpness_score": 0.0,
        "naturalness_score": 8.0,  # High naturalness shouldn't override
        "color_score": 8.0,         # High color shouldn't override
    }
    
    verdict = scorer._apply_quality_gating(scores, scale_factor=2)
    
    assert verdict == "WEAK", "Zero enhancement scores should result in WEAK verdict"
    assert verdict != "GOOD", "Zero enhancement scores cannot be GOOD"
```

---

### Task 6.7: Add Test for Low Score Gating
**Description**: Buat test yang verify detail_score ≤ 1.0 AND sharpness_score ≤ 1.0 menghasilkan verdict "WEAK".

**Acceptance Criteria**:
- Test file: `tests/unit/test_quality_scorer_gating.py`
- Test function: `test_low_scores_gated_to_weak()`
- Test berbagai kombinasi low scores (0.5, 1.0, 0.8)
- Assert semua menghasilkan verdict "WEAK"

**Implementation Notes**:
```python
@pytest.mark.parametrize("detail,sharpness", [
    (0.5, 0.5),
    (1.0, 1.0),
    (0.8, 1.0),
    (1.0, 0.8),
])
def test_low_scores_gated_to_weak(detail, sharpness):
    """Verify low detail and sharpness scores are gated to WEAK."""
    scorer = QualityScorer()
    
    scores = {
        "detail_score": detail,
        "sharpness_score": sharpness,
        "naturalness_score": 9.0,
        "color_score": 9.0,
    }
    
    verdict = scorer._apply_quality_gating(scores, scale_factor=4)
    
    assert verdict == "WEAK", f"Scores {detail}/{sharpness} should be WEAK"
```

---

### Task 6.8: Integration Test for All Phase 6 Fixes
**Description**: Buat integration test yang verify semua Phase 6 fixes bekerja bersama dalam end-to-end flow.

**Acceptance Criteria**:
- Test file: `tests/integration/test_phase6_integration.py`
- Test function: `test_phase6_all_fixes_integrated()`
- Process job dengan scale 2x
- Verify actual saved file dimensions correct
- Verify report JSON matches actual file
- Verify backend name is "opencv_sr"
- Verify verdict gating works (low scores → WEAK)

**Implementation Notes**:
```python
def test_phase6_all_fixes_integrated():
    """Integration test for all Phase 6 fixes."""
    # Create test image 907×2048
    input_image = create_test_image(907, 2048)
    
    # Process with scale 2x
    job = create_job(input_image, scale_factor=2)
    output_path = process_job(job)
    
    # 1. Verify actual saved file dimensions
    with Image.open(output_path) as img:
        assert img.size == (1814, 4096), "Actual file dimensions incorrect"
    
    # 2. Verify report matches actual file
    with open(output_path + ".report.json") as f:
        report = json.load(f)
    
    assert report["output_size"]["width"] == 1814
    assert report["output_size"]["height"] == 4096
    
    # 3. Verify backend name standardized
    assert report["backend"] == "opencv_sr"
    
    # 4. Verify verdict gating (if scores are low)
    if report["quality_score"]["detail_score"] <= 1.0:
        assert report["quality_score"]["verdict"] == "WEAK"
```

---

## Done Criteria

Bugfix dianggap selesai jika:

1. **Dimension Validation**: Input 907×2048 scale 4x → output 3628×8192 (verified by tests)
2. **Dimension Validation**: Input 907×2048 scale 2x → output 1814×4096 (verified by tests)
3. **Fake Enhancement Detection**: Output dengan dimensi sama → job FAILED dengan error message jelas
4. **Metadata Complete**: Sidecar JSON tidak ada null pada fields: scale_factor, preset, backend, model, input_size, output_size
5. **Quality Score Present**: Sidecar JSON field quality_score terisi dengan semua metrics
6. **QualityScorer Called**: QualityScorer.score() dipanggil untuk setiap job (verified by tests)
7. **Export Preservation**: Export gambar tetap berhasil untuk output valid
8. **Backend Fallback Preservation**: GPU → CPU fallback tetap berfungsi dengan metadata lengkap
9. **Batch Processing Preservation**: Batch tetap lanjut saat satu job gagal
10. **Tile Processing Preservation**: Tile processing untuk gambar besar tetap berfungsi dengan dimensi correct
11. **All Tests Pass**: Semua exploratory, unit, integration, dan property-based tests PASS

### Phase 6 Additional Done Criteria:

12. **Actual File Validation**: File output aktual benar-benar 2x atau 4x (verified by opening saved file with PIL)
13. **Report/File Match**: Report JSON output_size sama dengan ukuran file output aktual (no mismatch)
14. **Dimension Mismatch Detection**: Output dimensi sama dengan input → FAILED (tidak boleh lolos)
15. **Scoring Gate**: detail_score=0 dan sharpness_score=0 → verdict tidak boleh "GOOD", harus "WEAK"
16. **Backend Name Consistency**: Backend name konsisten "opencv_sr" di semua tempat (registry, report, logs)
17. **Visual Verification**: Visual crop 200-400% menunjukkan detail lebih baik (manual verification recommended)
18. **Phase 6 Tests Pass**: Semua tests di Phase 6 (Tasks 6.5, 6.6, 6.7, 6.8) PASS
